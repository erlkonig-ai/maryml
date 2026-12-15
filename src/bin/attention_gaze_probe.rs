//! Zero-Shot Attention-to-Gaze Steering Study on Frozen Inkling 2 Mini.
//!
//! Strictly non-sampling (zero generated tokens, zero trained heads, zero live
//! camera or robot hardware access). Uses `MiniModel::probe_image_attention_pass0`
//! on frozen Inkling 2 Mini (`ED50262FB66F0FE619F791BCD176F6DB`) to evaluate
//! paired lamp-vs-distractor position-swap and cue-swap attention localization:
//!
//! - Suite 1: Paired Position-Swap & Cue-Swap localization (`24` pairs = `96` evals)
//!   at both fast gaze resolution (`384x224`, `72` tokens) and high-res (`640x360`,
//!   `200` tokens), measuring Both-Ways position-swap pass rate, cue-swap pass rate,
//!   4-way pass rate, signed swap shift, and exact degree bearing error under Reachy's
//!   75° HFOV / 46° VFOV across every global visit (`L05p0`, `L11p0..2`, `L17p0..2`,
//!   `L23p0`), Raw vs Neutral-Delta, MeanHead vs MaxHead, FullCue vs NounOnly query
//!   ranges, and Argmax vs Top-4 soft centroid vs Full centroid.
//! - Suite 2: Unmodified historical 8 Dec `KIND_GAZE` desk photos from `self.pile`
//!   (read-only, zero live/bedroom frames) evaluated on BOTH original `(u, v)` and
//!   exact horizontal mirror `(1 - u, v)`.
//! - Suite 3: Absent-target hold / abstention control (`24` present vs `24` absent
//!   cues on the exact same frames), measuring exact AUROC and Recall@5%FA.
//! - Suite 4: Warm GB10 CUDA latency breakdown (ViT projection + full 3-pass
//!   `probe_image_attention`) at `384x224` and `640x360`.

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
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::{AttnVisitMass, MiniModel};
use mary::models::inkling2_loop::vision_input::{Geometry, Pixels, Raster, preprocess};
use mary::persist::read_model_pile_snapshot_read_only;
use triblespace::core::attribute::Attribute;
use triblespace::core::metadata;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
use triblespace::prelude::inlineencodings::{F64, GenId, Handle};
use triblespace::prelude::*;

const KIND_GAZE: Id = id_hex!("F8026BC298568981365790167D946E00");
const HFOV_DEG: f32 = 75.0;
const VFOV_DEG: f32 = 46.0;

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

fn encode_str(model: &MiniModel, s: &str) -> Result<Vec<u32>> {
    let enc = model
        .content_tokenizer()
        .encode(s, false)
        .map_err(|e| anyhow::anyhow!("encode {s:?}: {e}"))?;
    Ok(enc.get_ids().to_vec())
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
            let i00 = (y0 * sw + x0) * 3;
            let i10 = (y0 * sw + x1) * 3;
            let i01 = (y1 * sw + x0) * 3;
            let i11 = (y1 * sw + x1) * 3;
            let dst = (y * dw + x) * 3;
            for c in 0..3 {
                let top = src[i00 + c] as f32 * (1.0 - fx) + src[i10 + c] as f32 * fx;
                let bot = src[i01 + c] as f32 * (1.0 - fx) + src[i11 + c] as f32 * fx;
                out[dst + c] = (top * (1.0 - fy) + bot * fy).clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn mirror_rgb_h(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let s = (y * w + (w - 1 - x)) * 3;
            let d = (y * w + x) * 3;
            out[d..d + 3].copy_from_slice(&src[s..s + 3]);
        }
    }
    out
}

// ============================================================================
// Synthetic Everyday-Object & Geometric Pair Renderer (Astra Swap Suite)
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum ObjKind {
    GlowingLamp,
    BlueMug,
    RedApple,
    BlueBook,
    GreenPlant,
    YellowStar,
    RedCircle,
    BlueSquare,
    RedSquare,
    BlueCircle,
}

impl ObjKind {
    fn phrase(self) -> &'static str {
        match self {
            Self::GlowingLamp => "yellow glowing lamp",
            Self::BlueMug => "blue coffee mug",
            Self::RedApple => "red apple",
            Self::BlueBook => "blue book",
            Self::GreenPlant => "green potted plant",
            Self::YellowStar => "yellow star",
            Self::RedCircle => "red circle",
            Self::BlueSquare => "blue square",
            Self::RedSquare => "red square",
            Self::BlueCircle => "blue circle",
        }
    }

    fn absent_distractor(self) -> &'static str {
        match self {
            Self::GlowingLamp | Self::BlueMug => "green potted plant",
            Self::RedApple | Self::BlueBook => "yellow star",
            Self::GreenPlant | Self::YellowStar => "blue coffee mug",
            Self::RedCircle | Self::BlueSquare | Self::RedSquare | Self::BlueCircle => "green triangle",
        }
    }
}

fn blend_px(rgb: &mut [u8], w: usize, h: usize, x: i32, y: i32, col: [f32; 3], a: f32) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 || a <= 0.0 {
        return;
    }
    let off = (y as usize * w + x as usize) * 3;
    let a = a.clamp(0.0, 1.0);
    for c in 0..3 {
        rgb[off + c] = (rgb[off + c] as f32 * (1.0 - a) + col[c] * a).clamp(0.0, 255.0) as u8;
    }
}

fn draw_disk(rgb: &mut [u8], w: usize, h: usize, cx: f32, cy: f32, r: f32, col: [f32; 3]) {
    let x0 = (cx - r - 2.0).floor() as i32;
    let x1 = (cx + r + 2.0).ceil() as i32;
    let y0 = (cy - r - 2.0).floor() as i32;
    let y1 = (cy + r + 2.0).ceil() as i32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let d = (x as f32 - cx).hypot(y as f32 - cy);
            let a = (r + 1.0 - d).clamp(0.0, 1.0);
            blend_px(rgb, w, h, x, y, col, a);
        }
    }
}

fn draw_rect(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    x_min: f32,
    y_min: f32,
    x_max: f32,
    y_max: f32,
    col: [f32; 3],
) {
    let x0 = (x_min.floor() as i32).max(0);
    let x1 = (x_max.ceil() as i32).min(w as i32 - 1);
    let y0 = (y_min.floor() as i32).max(0);
    let y1 = (y_max.ceil() as i32).min(h as i32 - 1);
    for y in y0..=y1 {
        for x in x0..=x1 {
            blend_px(rgb, w, h, x, y, col, 1.0);
        }
    }
}

fn draw_object(rgb: &mut [u8], w: usize, h: usize, kind: ObjKind, u: f32, v: f32, scale: f32) {
    let cx = u * w as f32;
    let cy = v * h as f32;
    let r = scale * (h as f32);
    let dark = [18.0, 18.0, 22.0];
    match kind {
        ObjKind::GlowingLamp => {
            // Soft warm halo + bright yellow globe + dark stem & base
            for y in (cy - r * 1.45) as i32..=(cy + r * 1.2) as i32 {
                for x in (cx - r * 1.45) as i32..=(cx + r * 1.45) as i32 {
                    let d = (x as f32 - cx).hypot(y as f32 - (cy - r * 0.25));
                    let glow = ((1.0 - d / (r * 1.45)).max(0.0)).powf(2.2) * 0.55;
                    blend_px(rgb, w, h, x, y, [255.0, 232.0, 120.0], glow);
                }
            }
            draw_rect(rgb, w, h, cx - r * 0.14, cy + r * 0.25, cx + r * 0.14, cy + r * 0.92, [70.0, 62.0, 56.0]);
            draw_rect(rgb, w, h, cx - r * 0.55, cy + r * 0.85, cx + r * 0.55, cy + r * 1.05, [55.0, 50.0, 46.0]);
            draw_disk(rgb, w, h, cx, cy - r * 0.22, r * 0.72 + 2.5, dark);
            draw_disk(rgb, w, h, cx, cy - r * 0.22, r * 0.72, [255.0, 236.0, 120.0]);
            draw_disk(rgb, w, h, cx - r * 0.15, cy - r * 0.35, r * 0.30, [255.0, 255.0, 225.0]);
        }
        ObjKind::BlueMug => {
            // Handle ring on right + mug cylinder + rim
            draw_disk(rgb, w, h, cx + r * 0.62, cy + r * 0.05, r * 0.36, [30.0, 95.0, 210.0]);
            draw_disk(rgb, w, h, cx + r * 0.62, cy + r * 0.05, r * 0.18, [26.0, 26.0, 32.0]);
            draw_rect(rgb, w, h, cx - r * 0.65 - 2.0, cy - r * 0.75 - 2.0, cx + r * 0.55 + 2.0, cy + r * 0.82 + 2.0, dark);
            draw_rect(rgb, w, h, cx - r * 0.65, cy - r * 0.75, cx + r * 0.55, cy + r * 0.82, [42.0, 118.0, 235.0]);
            draw_rect(rgb, w, h, cx - r * 0.65, cy - r * 0.75, cx + r * 0.55, cy - r * 0.52, [175.0, 210.0, 250.0]);
        }
        ObjKind::RedApple => {
            draw_disk(rgb, w, h, cx, cy + r * 0.08, r * 0.85 + 2.5, dark);
            draw_disk(rgb, w, h, cx - r * 0.22, cy + r * 0.10, r * 0.68, [225.0, 38.0, 38.0]);
            draw_disk(rgb, w, h, cx + r * 0.22, cy + r * 0.10, r * 0.68, [215.0, 32.0, 35.0]);
            draw_rect(rgb, w, h, cx - r * 0.07, cy - r * 0.95, cx + r * 0.07, cy - r * 0.45, [95.0, 58.0, 25.0]);
            draw_disk(rgb, w, h, cx + r * 0.28, cy - r * 0.72, r * 0.28, [55.0, 195.0, 68.0]);
        }
        ObjKind::BlueBook => {
            draw_rect(rgb, w, h, cx - r * 0.72 - 2.5, cy - r * 0.92 - 2.5, cx + r * 0.72 + 2.5, cy + r * 0.92 + 2.5, dark);
            draw_rect(rgb, w, h, cx - r * 0.72, cy - r * 0.92, cx + r * 0.72, cy + r * 0.92, [34.0, 92.0, 215.0]);
            draw_rect(rgb, w, h, cx - r * 0.72, cy - r * 0.92, cx - r * 0.45, cy + r * 0.92, [22.0, 62.0, 155.0]);
            draw_rect(rgb, w, h, cx + r * 0.56, cy - r * 0.86, cx + r * 0.70, cy + r * 0.86, [242.0, 238.0, 224.0]);
            draw_rect(rgb, w, h, cx - r * 0.28, cy - r * 0.42, cx + r * 0.36, cy - r * 0.22, [235.0, 222.0, 155.0]);
        }
        ObjKind::GreenPlant => {
            // Terracotta pot + green leafy crown
            draw_rect(rgb, w, h, cx - r * 0.52 - 2.0, cy + r * 0.15 - 2.0, cx + r * 0.52 + 2.0, cy + r * 0.95 + 2.0, dark);
            draw_rect(rgb, w, h, cx - r * 0.52, cy + r * 0.15, cx + r * 0.52, cy + r * 0.95, [196.0, 96.0, 54.0]);
            draw_rect(rgb, w, h, cx - r * 0.62, cy + r * 0.08, cx + r * 0.62, cy + r * 0.26, [215.0, 112.0, 64.0]);
            draw_disk(rgb, w, h, cx, cy - r * 0.32, r * 0.55 + 2.0, dark);
            draw_disk(rgb, w, h, cx - r * 0.36, cy - r * 0.18, r * 0.46, [44.0, 182.0, 72.0]);
            draw_disk(rgb, w, h, cx + r * 0.36, cy - r * 0.18, r * 0.46, [40.0, 168.0, 66.0]);
            draw_disk(rgb, w, h, cx, cy - r * 0.45, r * 0.52, [60.0, 206.0, 88.0]);
        }
        ObjKind::YellowStar => {
            let x0 = (cx - r * 1.1) as i32;
            let x1 = (cx + r * 1.1) as i32;
            let y0 = (cy - r * 1.1) as i32;
            let y1 = (cy + r * 1.1) as i32;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    let ang = dy.atan2(dx) + std::f32::consts::FRAC_PI_2;
                    let rad = dx.hypot(dy);
                    let star_r = r * (0.64 + 0.36 * (5.0 * ang).cos());
                    let a_out = (star_r + 3.0 - rad).clamp(0.0, 1.0);
                    let a_in = (star_r - rad).clamp(0.0, 1.0);
                    blend_px(rgb, w, h, x, y, dark, a_out);
                    blend_px(rgb, w, h, x, y, [246.0, 214.0, 32.0], a_in);
                }
            }
        }
        ObjKind::RedCircle => {
            draw_disk(rgb, w, h, cx, cy, r * 0.88 + 3.0, dark);
            draw_disk(rgb, w, h, cx, cy, r * 0.88, [232.0, 46.0, 46.0]);
        }
        ObjKind::BlueSquare => {
            draw_rect(rgb, w, h, cx - r * 0.82 - 3.0, cy - r * 0.82 - 3.0, cx + r * 0.82 + 3.0, cy + r * 0.82 + 3.0, dark);
            draw_rect(rgb, w, h, cx - r * 0.82, cy - r * 0.82, cx + r * 0.82, cy + r * 0.82, [40.0, 110.0, 238.0]);
        }
        ObjKind::RedSquare => {
            draw_rect(rgb, w, h, cx - r * 0.82 - 3.0, cy - r * 0.82 - 3.0, cx + r * 0.82 + 3.0, cy + r * 0.82 + 3.0, dark);
            draw_rect(rgb, w, h, cx - r * 0.82, cy - r * 0.82, cx + r * 0.82, cy + r * 0.82, [232.0, 46.0, 46.0]);
        }
        ObjKind::BlueCircle => {
            draw_disk(rgb, w, h, cx, cy, r * 0.88 + 3.0, dark);
            draw_disk(rgb, w, h, cx, cy, r * 0.88, [40.0, 110.0, 238.0]);
        }
    }
}

struct SwapPair {
    pair_name: &'static str,
    obj_a: ObjKind,
    obj_b: ObjKind,
    pos_1: (f32, f32),
    pos_2: (f32, f32),
    is_lr: bool,
    rgb_ab: Vec<u8>,
    rgb_ba: Vec<u8>,
}

fn build_swap_pairs(
    real_bgs: &[(usize, usize, Arc<Vec<u8>>)],
    w: usize,
    h: usize,
) -> Vec<SwapPair> {
    let specs: &[(&'static str, ObjKind, ObjKind)] = &[
        ("lamp_vs_mug", ObjKind::GlowingLamp, ObjKind::BlueMug),
        ("apple_vs_book", ObjKind::RedApple, ObjKind::BlueBook),
        ("plant_vs_star", ObjKind::GreenPlant, ObjKind::YellowStar),
        ("circle_vs_square", ObjKind::RedCircle, ObjKind::BlueSquare),
        ("shape_only_red", ObjKind::RedCircle, ObjKind::RedSquare),
        ("color_only_circ", ObjKind::RedCircle, ObjKind::BlueCircle),
    ];
    // 6 spatial layouts per pair (4 pairs * 6 = 24 paired frames = 96 evals)
    let layouts: &[((f32, f32), (f32, f32), bool)] = &[
        ((0.22, 0.50), (0.78, 0.50), true),  // wide L/R center
        ((0.26, 0.34), (0.74, 0.34), true),  // L/R upper
        ((0.26, 0.68), (0.74, 0.68), true),  // L/R lower
        ((0.24, 0.28), (0.76, 0.72), true),  // diag UL/LR
        ((0.24, 0.72), (0.76, 0.28), true),  // diag LL/UR
        ((0.50, 0.26), (0.50, 0.74), false), // pure vertical U/D
    ];
    let mut out = Vec::with_capacity(specs.len() * layouts.len());
    for (si, &(name, a, b)) in specs.iter().enumerate() {
        for (li, &(p1, p2, is_lr)) in layouts.iter().enumerate() {
            let bg_idx = (si * layouts.len() + li) % real_bgs.len();
            let (bw, bh, brgb) = &real_bgs[bg_idx];
            let mut base = resize_rgb(brgb, *bw, *bh, w, h);
            for px in base.iter_mut() {
                *px = ((*px as f32) * 0.55) as u8;
            }
            let mut rgb_ab = base.clone();
            draw_object(&mut rgb_ab, w, h, a, p1.0, p1.1, 0.16);
            draw_object(&mut rgb_ab, w, h, b, p2.0, p2.1, 0.16);

            let mut rgb_ba = base;
            draw_object(&mut rgb_ba, w, h, b, p1.0, p1.1, 0.16);
            draw_object(&mut rgb_ba, w, h, a, p2.0, p2.1, 0.16);

            out.push(SwapPair {
                pair_name: name,
                obj_a: a,
                obj_b: b,
                pos_1: p1,
                pos_2: p2,
                is_lr,
                rgb_ab,
                rgb_ba,
            });
        }
    }
    out
}

// ============================================================================
// Historical Real KIND_GAZE Desk Photos (read-only from self.pile)
// ============================================================================

struct RealPhoto {
    gaze_hex: String,
    obj_key: &'static str,
    phrase: &'static str,
    w: usize,
    h: usize,
    rgb_full: Arc<Vec<u8>>,
    u_norm: f32,
    v_norm: f32,
}

fn normalize_desk_object(note: &str) -> Option<(&'static str, &'static str)> {
    let low = note.to_lowercase();
    if low.contains("lamp") || low.contains("globe") {
        return Some(("lamp", "hanging globe lamp"));
    }
    if low.contains("guitar") {
        return Some(("guitar", "acoustic guitar on the wall"));
    }
    if low.contains("piano") {
        return Some(("piano", "upright piano"));
    }
    if low.contains("monitor") || low.contains("screen") {
        return Some(("monitor", "computer monitor"));
    }
    if low.contains("headphone") {
        return Some(("headphones", "headphones"));
    }
    if low.contains("framed drawing") || low.contains("drawing") {
        return Some(("drawing", "framed drawing on the wall"));
    }
    if low.contains("bookshelf") || low.contains("shelf") {
        return Some(("bookshelf", "bookshelf"));
    }
    if low.contains("white mug") || low.contains("mug") {
        return Some(("mug", "white mug"));
    }
    if low.contains("white charger") || low.contains("charger") {
        return Some(("charger", "white charger on the desk"));
    }
    if low.contains("lite head") || low.contains("robot") || low.contains("reachy") {
        return Some(("robot", "white robot head"));
    }
    if low.contains("cushion") || low.contains("cat bed") {
        return Some(("cushion", "grey cushion"));
    }
    None
}

// ============================================================================
// Attention Probe & Spatial Readouts
// ============================================================================

struct ProjectedFrame {
    gh: usize,
    gw: usize,
    feats: Vec<f32>,
    proj_ms: f64,
}

fn project_rgb(
    model: &Arc<MiniModel>,
    geom: &Geometry,
    rgb: &[u8],
    w: usize,
    h: usize,
) -> Result<ProjectedFrame> {
    let t0 = Instant::now();
    let img_tok = preprocess(
        *geom,
        Raster {
            pixels: Pixels::Rgb8(rgb),
            width: w,
            height: h,
        },
    )
    .map_err(|e| anyhow::anyhow!("preprocess {w}x{h}: {e}"))?;
    let (gh, gw) = img_tok.grid;
    let mut projs = model.project_images(std::slice::from_ref(&img_tok))?;
    let feats = projs.pop().context("project_images empty")?.values;
    Ok(ProjectedFrame {
        gh,
        gw,
        feats,
        proj_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn run_attn_probe(
    model: &Arc<MiniModel>,
    sys_prefix: &[u32],
    feats: &[f32],
    n_tok: usize,
    prefix_text: &str,
    noun_text: &str,
    suffix_text: &str,
    noun_only: bool,
    pass0_only: bool,
) -> Result<(Vec<AttnVisitMass>, f64)> {
    let img_id = model.image_token_id();
    let p_ids = encode_str(model, prefix_text)?;
    let pn_ids = encode_str(model, &format!("{prefix_text}{noun_text}"))?;
    let full_ids = encode_str(model, &format!("{prefix_text}{noun_text}{suffix_text}"))?;
    let noun_start_rel = p_ids.len().min(pn_ids.len());
    let noun_end_rel = pn_ids.len().max(noun_start_rel + 1).min(full_ids.len());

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
    let text_start = ids.len();
    ids.extend_from_slice(&full_ids);
    let text_end = ids.len();
    ids.push(Marker::EndMessage.id());

    let q_range = if noun_only {
        (text_start + noun_start_rel)..(text_start + noun_end_rel)
    } else {
        text_start..text_end
    };
    let t0 = Instant::now();
    let visits = if pass0_only {
        model.probe_image_attention_pass0(&ids, feats, key_start..key_end, q_range)?
    } else {
        model.probe_image_attention(&ids, feats, key_start..key_end, q_range)?
    };
    Ok((visits, t0.elapsed().as_secs_f64() * 1000.0))
}

#[derive(Clone, Copy)]
enum VisitSet {
    Single(usize),
    Pass0,
    Pass1,
    Pass2,
    NoP0,
    AllVis,
}

impl VisitSet {
    fn name(self, visits: &[AttnVisitMass]) -> String {
        match self {
            Self::Single(i) => format!("L{:02}_p{}", visits[i].layer, visits[i].pass),
            Self::Pass0 => "Pass0(3v)".into(),
            Self::Pass1 => "Pass1(2v)".into(),
            Self::Pass2 => "Pass2(2v)".into(),
            Self::NoP0 => "NoP0(5v)".into(),
            Self::AllVis => "AllVis(8v)".into(),
        }
    }

    fn combine(self, visits: &[AttnVisitMass], use_max_head: bool) -> Vec<f32> {
        let n = visits[0].mean_head_mass.len();
        let mut out = vec![0.0f32; n];
        let mut cnt = 0usize;
        for (i, v) in visits.iter().enumerate() {
            let take = match self {
                Self::Single(idx) => i == idx,
                Self::Pass0 => v.pass == 0 && v.layer < 20,
                Self::Pass1 => v.pass == 1,
                Self::Pass2 => v.pass == 2,
                Self::NoP0 => v.pass >= 1 || v.layer >= 20,
                Self::AllVis => true,
            };
            if take {
                let src = if use_max_head {
                    &v.max_head_mass
                } else {
                    &v.mean_head_mass
                };
                for (d, &s) in out.iter_mut().zip(src) {
                    *d += s;
                }
                cnt += 1;
            }
        }
        if cnt > 0 {
            let inv = 1.0 / cnt as f32;
            for x in &mut out {
                *x *= inv;
            }
        }
        out
    }
}

#[derive(Clone, Copy)]
enum Readout {
    Argmax,
    Top4Soft,
    PosCentroid,
}

impl Readout {
    fn name(self) -> &'static str {
        match self {
            Self::Argmax => "Argmax",
            Self::Top4Soft => "Top4Soft",
            Self::PosCentroid => "PosCentr",
        }
    }

    fn predict_uv(self, scores: &[f32], gh: usize, gw: usize) -> (f32, f32) {
        let n = gh * gw;
        match self {
            Self::Argmax => {
                let mut best_i = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for (i, &s) in scores.iter().enumerate() {
                    if s > best_s {
                        best_s = s;
                        best_i = i;
                    }
                }
                let r = best_i / gw;
                let c = best_i % gw;
                ((c as f32 + 0.5) / gw as f32, (r as f32 + 0.5) / gh as f32)
            }
            Self::Top4Soft => {
                let mut idx: Vec<usize> = (0..n).collect();
                idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                idx.truncate(4.min(n));
                let floor = scores[idx[idx.len() - 1]].min(0.0);
                let mut wsum = 0.0f64;
                let mut usum = 0.0f64;
                let mut vsum = 0.0f64;
                for &i in &idx {
                    let w = (scores[i] - floor).max(1e-8) as f64;
                    let r = i / gw;
                    let c = i % gw;
                    wsum += w;
                    usum += w * ((c as f64 + 0.5) / gw as f64);
                    vsum += w * ((r as f64 + 0.5) / gh as f64);
                }
                ((usum / wsum) as f32, (vsum / wsum) as f32)
            }
            Self::PosCentroid => {
                let mut wsum = 0.0f64;
                let mut usum = 0.0f64;
                let mut vsum = 0.0f64;
                for (i, &s) in scores.iter().enumerate() {
                    if s > 0.0 {
                        let w = s as f64;
                        let r = i / gw;
                        let c = i % gw;
                        wsum += w;
                        usum += w * ((c as f64 + 0.5) / gw as f64);
                        vsum += w * ((r as f64 + 0.5) / gh as f64);
                    }
                }
                if wsum <= 1e-12 {
                    return Readout::Argmax.predict_uv(scores, gh, gw);
                }
                ((usum / wsum) as f32, (vsum / wsum) as f32)
            }
        }
    }
}

fn deg_err(pu: f32, pv: f32, tu: f32, tv: f32) -> f32 {
    let du = (pu - tu) * HFOV_DEG;
    let dv = (pv - tv) * VFOV_DEG;
    du.hypot(dv)
}

fn auroc(pos: &[f32], neg: &[f32]) -> f64 {
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() <= 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / ((pos.len() * neg.len()) as f64)
}

fn recall_at_5pct_fa(pos: &[f32], neg: &[f32]) -> f64 {
    if pos.is_empty() || neg.is_empty() {
        return 0.0;
    }
    let mut sorted_neg = neg.to_vec();
    sorted_neg.sort_by(|a, b| a.total_cmp(b));
    let k = ((0.95 * sorted_neg.len() as f64).ceil() as usize)
        .min(sorted_neg.len().saturating_sub(1));
    let thresh = sorted_neg[k];
    let hits = pos.iter().filter(|&&p| p > thresh).count();
    hits as f64 / pos.len() as f64
}

fn median_f32(xs: &[f32]) -> f32 {
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn median_f64(xs: &[f64]) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn eval_swap_suite(
    label: &str,
    model: &Arc<MiniModel>,
    geom: &Geometry,
    sys_prefix: &[u32],
    real_bgs: &[(usize, usize, Arc<Vec<u8>>)],
    w: usize,
    h: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let pairs = build_swap_pairs(real_bgs, w, h);
    let mut proj_times = Vec::new();
    let mut attn_times = Vec::new();

    struct PairData {
        gh: usize,
        gw: usize,
        ab_a_full: Vec<AttnVisitMass>,
        ab_b_full: Vec<AttnVisitMass>,
        ba_a_full: Vec<AttnVisitMass>,
        ba_b_full: Vec<AttnVisitMass>,
        ab_a_noun: Vec<AttnVisitMass>,
        ab_b_noun: Vec<AttnVisitMass>,
        ba_a_noun: Vec<AttnVisitMass>,
        ba_b_noun: Vec<AttnVisitMass>,
        ab_neut: Vec<AttnVisitMass>,
        ba_neut: Vec<AttnVisitMass>,
        ab_abs_full: Vec<AttnVisitMass>,
        ab_abs_noun: Vec<AttnVisitMass>,
    }

    let mut data = Vec::with_capacity(pairs.len());
    for p in &pairs {
        let fab = project_rgb(model, geom, &p.rgb_ab, w, h)?;
        let fba = project_rgb(model, geom, &p.rgb_ba, w, h)?;
        proj_times.push(fab.proj_ms);
        proj_times.push(fba.proj_ms);
        let n_tok = fab.gh * fab.gw;

        let (ab_a_full, t1) = run_attn_probe(model, sys_prefix, &fab.feats, n_tok, "Look at the ", p.obj_a.phrase(), ".", false, false)?;
        let (ab_b_full, t2) = run_attn_probe(model, sys_prefix, &fab.feats, n_tok, "Look at the ", p.obj_b.phrase(), ".", false, false)?;
        let (ba_a_full, t3) = run_attn_probe(model, sys_prefix, &fba.feats, n_tok, "Look at the ", p.obj_a.phrase(), ".", false, false)?;
        let (ba_b_full, t4) = run_attn_probe(model, sys_prefix, &fba.feats, n_tok, "Look at the ", p.obj_b.phrase(), ".", false, false)?;
        let (ab_a_noun, _) = run_attn_probe(model, sys_prefix, &fab.feats, n_tok, "Look at the ", p.obj_a.phrase(), ".", true, false)?;
        let (ab_b_noun, _) = run_attn_probe(model, sys_prefix, &fab.feats, n_tok, "Look at the ", p.obj_b.phrase(), ".", true, false)?;
        let (ba_a_noun, _) = run_attn_probe(model, sys_prefix, &fba.feats, n_tok, "Look at the ", p.obj_a.phrase(), ".", true, false)?;
        let (ba_b_noun, _) = run_attn_probe(model, sys_prefix, &fba.feats, n_tok, "Look at the ", p.obj_b.phrase(), ".", true, false)?;
        let (ab_neut, _) = run_attn_probe(model, sys_prefix, &fab.feats, n_tok, "Look at the ", "room", ".", false, false)?;
        let (ba_neut, _) = run_attn_probe(model, sys_prefix, &fba.feats, n_tok, "Look at the ", "room", ".", false, false)?;
        let (ab_abs_full, _) = run_attn_probe(model, sys_prefix, &fab.feats, n_tok, "Look at the ", p.obj_a.absent_distractor(), ".", false, false)?;
        let (ab_abs_noun, _) = run_attn_probe(model, sys_prefix, &fab.feats, n_tok, "Look at the ", p.obj_a.absent_distractor(), ".", true, false)?;

        attn_times.extend([t1, t2, t3, t4]);
        data.push(PairData {
            gh: fab.gh,
            gw: fab.gw,
            ab_a_full,
            ab_b_full,
            ba_a_full,
            ba_b_full,
            ab_a_noun,
            ab_b_noun,
            ba_a_noun,
            ba_b_noun,
            ab_neut,
            ba_neut,
            ab_abs_full,
            ab_abs_noun,
        });
    }

    let n_vis = data[0].ab_a_full.len();
    let mut vsets: Vec<VisitSet> = (0..n_vis).map(VisitSet::Single).collect();
    vsets.extend([
        VisitSet::Pass0,
        VisitSet::Pass1,
        VisitSet::Pass2,
        VisitSet::NoP0,
        VisitSet::AllVis,
    ]);

    println!(
        "\n=== SUITE 1 [{label}] ({w}x{h} -> {}x{} = {} tok, n={} pairs = {} evals) ===",
        data[0].gh,
        data[0].gw,
        data[0].gh * data[0].gw,
        pairs.len(),
        pairs.len() * 4
    );
    println!(
        "  {:<11} | {:<7} | {:<4} | {:<6} | {:<8} | {:>6} | {:>7} | {:>7} | {:>7} | {:>6} | {:>6} | {:>7}",
        "Visits", "Query", "Head", "Mode", "Readout", "Hit%", "PosSwap", "CueSwap", "4Way%", "DegMn", "DegMd", "dX_Swap"
    );
    println!("  {}", "-".repeat(115));

    // Evaluate full grid for key readouts; print compact table
    let configs: &[(&str, bool, bool, bool, Readout)] = &[
        ("FullCue", false, false, false, Readout::Argmax),
        ("FullCue", false, false, true, Readout::Argmax),
        ("FullCue", false, false, true, Readout::Top4Soft),
        ("NounOnly", true, false, false, Readout::Argmax),
        ("NounOnly", true, false, true, Readout::Argmax),
        ("NounOnly", true, false, true, Readout::Top4Soft),
        ("NounOnly", true, false, true, Readout::PosCentroid),
        ("NounOnly", true, true, true, Readout::Argmax),
        ("NounOnly", true, true, true, Readout::Top4Soft),
    ];

    for &vs in &vsets {
        for &(qname, noun_only, use_max_head, use_delta, readout) in configs {
            // Keep individual layer sweep crisp: only show NounOnly+MeanHead+Delta+Top4Soft & Raw+Argmax per layer,
            // and all 9 configs on the 5 aggregate VisitSets!
            if matches!(vs, VisitSet::Single(_)) {
                let keep = (noun_only && !use_max_head && use_delta && matches!(readout, Readout::Top4Soft))
                    || (noun_only && !use_max_head && !use_delta && matches!(readout, Readout::Argmax));
                if !keep {
                    continue;
                }
            }
            let mut hits = 0usize;
            let mut pos_swap_ok = 0usize;
            let mut cue_swap_ok = 0usize;
            let mut full4_ok = 0usize;
            let mut degs = Vec::with_capacity(pairs.len() * 4);
            let mut dx_swaps = Vec::new();

            for (p, d) in pairs.iter().zip(&data) {
                let (ab_a_v, ab_b_v, ba_a_v, ba_b_v) = if noun_only {
                    (&d.ab_a_noun, &d.ab_b_noun, &d.ba_a_noun, &d.ba_b_noun)
                } else {
                    (&d.ab_a_full, &d.ab_b_full, &d.ba_a_full, &d.ba_b_full)
                };
                let score_map = |v: &[AttnVisitMass], neut: &[AttnVisitMass]| -> Vec<f32> {
                    let s = vs.combine(v, use_max_head);
                    if use_delta {
                        let b = vs.combine(neut, use_max_head);
                        s.into_iter().zip(b).map(|(x, y)| x - y).collect()
                    } else {
                        s
                    }
                };
                let pred = |v: &[AttnVisitMass], neut: &[AttnVisitMass]| -> (f32, f32) {
                    let m = score_map(v, neut);
                    readout.predict_uv(&m, d.gh, d.gw)
                };
                let closer_to = |pr: (f32, f32), t: (f32, f32), o: (f32, f32)| -> bool {
                    let dt = (pr.0 - t.0).hypot(pr.1 - t.1);
                    let do_ = (pr.0 - o.0).hypot(pr.1 - o.1);
                    dt < do_
                };

                let p_aba = pred(ab_a_v, &d.ab_neut); // target at pos_1, dist at pos_2
                let p_abb = pred(ab_b_v, &d.ab_neut); // target at pos_2, dist at pos_1
                let p_baa = pred(ba_a_v, &d.ba_neut); // target at pos_2, dist at pos_1
                let p_bab = pred(ba_b_v, &d.ba_neut); // target at pos_1, dist at pos_2

                let h_aba = closer_to(p_aba, p.pos_1, p.pos_2);
                let h_abb = closer_to(p_abb, p.pos_2, p.pos_1);
                let h_baa = closer_to(p_baa, p.pos_2, p.pos_1);
                let h_bab = closer_to(p_bab, p.pos_1, p.pos_2);

                hits += h_aba as usize + h_abb as usize + h_baa as usize + h_bab as usize;
                if h_aba && h_baa { pos_swap_ok += 1; }
                if h_abb && h_bab { pos_swap_ok += 1; }
                if h_aba && h_abb { cue_swap_ok += 1; }
                if h_baa && h_bab { cue_swap_ok += 1; }
                if h_aba && h_abb && h_baa && h_bab { full4_ok += 1; }

                degs.push(deg_err(p_aba.0, p_aba.1, p.pos_1.0, p.pos_1.1));
                degs.push(deg_err(p_abb.0, p_abb.1, p.pos_2.0, p.pos_2.1));
                degs.push(deg_err(p_baa.0, p_baa.1, p.pos_2.0, p.pos_2.1));
                degs.push(deg_err(p_bab.0, p_bab.1, p.pos_1.0, p.pos_1.1));

                if p.is_lr {
                    // pos_1 is left (~0.24), pos_2 is right (~0.76); true shift ~ +0.52
                    dx_swaps.push(p_baa.0 - p_aba.0);
                    dx_swaps.push(p_abb.0 - p_bab.0);
                }
            }
            let n4 = (pairs.len() * 4) as f64;
            let n2 = (pairs.len() * 2) as f64;
            let mean_deg = degs.iter().map(|&x| x as f64).sum::<f64>() / n4;
            let med_deg = median_f32(&degs);
            let mean_dx = dx_swaps.iter().map(|&x| x as f64).sum::<f64>() / dx_swaps.len() as f64;
            println!(
                "  {:<11} | {:<7} | {:<4} | {:<6} | {:<8} | {:>5.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>5.1}° | {:>5.1}° | {:>+6.3}",
                vs.name(&data[0].ab_a_full),
                qname,
                if use_max_head { "MaxH" } else { "Mean" },
                if use_delta { "Delta" } else { "Raw" },
                readout.name(),
                100.0 * hits as f64 / n4,
                100.0 * pos_swap_ok as f64 / n2,
                100.0 * cue_swap_ok as f64 / n2,
                100.0 * full4_ok as f64 / pairs.len() as f64,
                mean_deg,
                med_deg,
                mean_dx,
            );
        }
    }

    // Per-object-pair breakdown on Pass0(3v) (Raw Argmax + Delta Top4Soft)
    println!("\n  --- Per-Pair Breakdown [{label}] (Pass0 | NounOnly | Mean | Raw Argmax  vs  Delta Top4Soft) ---");
    for pair_name in [
        "lamp_vs_mug",
        "apple_vs_book",
        "plant_vs_star",
        "circle_vs_square",
        "shape_only_red",
        "color_only_circ",
    ] {
        let mut h_raw = 0usize;
        let mut ps_raw = 0usize;
        let mut h_del = 0usize;
        let mut ps_del = 0usize;
        let mut cnt = 0usize;
        let mut degs_raw = Vec::new();
        let mut degs_del = Vec::new();
        for (p, d) in pairs.iter().zip(&data) {
            if p.pair_name != pair_name { continue; }
            cnt += 1;
            let pred_raw = |v: &[AttnVisitMass]| -> (f32, f32) {
                let s = VisitSet::Pass0.combine(v, false);
                Readout::Argmax.predict_uv(&s, d.gh, d.gw)
            };
            let pred_del = |v: &[AttnVisitMass], neut: &[AttnVisitMass]| -> (f32, f32) {
                let s = VisitSet::Pass0.combine(v, false);
                let b = VisitSet::Pass0.combine(neut, false);
                let delta: Vec<f32> = s.into_iter().zip(b).map(|(x, y)| x - y).collect();
                Readout::Top4Soft.predict_uv(&delta, d.gh, d.gw)
            };
            let closer_to = |pr: (f32, f32), t: (f32, f32), o: (f32, f32)| -> bool {
                (pr.0 - t.0).hypot(pr.1 - t.1) < (pr.0 - o.0).hypot(pr.1 - o.1)
            };
            let r1 = pred_raw(&d.ab_a_noun);
            let r2 = pred_raw(&d.ab_b_noun);
            let r3 = pred_raw(&d.ba_a_noun);
            let r4 = pred_raw(&d.ba_b_noun);
            let hr1 = closer_to(r1, p.pos_1, p.pos_2);
            let hr2 = closer_to(r2, p.pos_2, p.pos_1);
            let hr3 = closer_to(r3, p.pos_2, p.pos_1);
            let hr4 = closer_to(r4, p.pos_1, p.pos_2);
            h_raw += hr1 as usize + hr2 as usize + hr3 as usize + hr4 as usize;
            if hr1 && hr3 { ps_raw += 1; }
            if hr2 && hr4 { ps_raw += 1; }
            degs_raw.extend([
                deg_err(r1.0, r1.1, p.pos_1.0, p.pos_1.1),
                deg_err(r2.0, r2.1, p.pos_2.0, p.pos_2.1),
                deg_err(r3.0, r3.1, p.pos_2.0, p.pos_2.1),
                deg_err(r4.0, r4.1, p.pos_1.0, p.pos_1.1),
            ]);

            let d1 = pred_del(&d.ab_a_noun, &d.ab_neut);
            let d2 = pred_del(&d.ab_b_noun, &d.ab_neut);
            let d3 = pred_del(&d.ba_a_noun, &d.ba_neut);
            let d4 = pred_del(&d.ba_b_noun, &d.ba_neut);
            let hd1 = closer_to(d1, p.pos_1, p.pos_2);
            let hd2 = closer_to(d2, p.pos_2, p.pos_1);
            let hd3 = closer_to(d3, p.pos_2, p.pos_1);
            let hd4 = closer_to(d4, p.pos_1, p.pos_2);
            h_del += hd1 as usize + hd2 as usize + hd3 as usize + hd4 as usize;
            if hd1 && hd3 { ps_del += 1; }
            if hd2 && hd4 { ps_del += 1; }
            degs_del.extend([
                deg_err(d1.0, d1.1, p.pos_1.0, p.pos_1.1),
                deg_err(d2.0, d2.1, p.pos_2.0, p.pos_2.1),
                deg_err(d3.0, d3.1, p.pos_2.0, p.pos_2.1),
                deg_err(d4.0, d4.1, p.pos_1.0, p.pos_1.1),
            ]);
        }
        println!(
            "  {:<18} | Raw: Hit {:>5.1}% PosSw {:>5.1}% Deg {:>4.1}° | DelT4: Hit {:>5.1}% PosSw {:>5.1}% Deg {:>4.1}°",
            pair_name,
            100.0 * h_raw as f64 / (cnt * 4) as f64,
            100.0 * ps_raw as f64 / (cnt * 2) as f64,
            degs_raw.iter().map(|&x| x as f64).sum::<f64>() / degs_raw.len() as f64,
            100.0 * h_del as f64 / (cnt * 4) as f64,
            100.0 * ps_del as f64 / (cnt * 2) as f64,
            degs_del.iter().map(|&x| x as f64).sum::<f64>() / degs_del.len() as f64,
        );
    }

    // Suite 3: Absent-target hold / abstention control (present vs absent on Frame AB)
    println!(
        "\n=== SUITE 3 [{label}]: ABSENT-TARGET HOLD CONTROL (n={} present vs {} absent on identical frames) ===",
        pairs.len(),
        pairs.len()
    );
    println!(
        "  {:<11} | {:<8} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10}",
        "Visits", "Query", "RawPeakAUC", "RawSumAUC", "RawSum@5%", "DelPeakAUC", "DelSumAUC", "DelSum@5%"
    );
    println!("  {}", "-".repeat(99));
    for vs in [VisitSet::Pass0, VisitSet::Pass1, VisitSet::Pass2, VisitSet::NoP0, VisitSet::AllVis] {
        for &(qname, noun_only) in &[("FullCue", false), ("NounOnly", true)] {
            let mut pos_rp = Vec::new();
            let mut neg_rp = Vec::new();
            let mut pos_rs = Vec::new();
            let mut neg_rs = Vec::new();
            let mut pos_dp = Vec::new();
            let mut neg_dp = Vec::new();
            let mut pos_ds = Vec::new();
            let mut neg_ds = Vec::new();
            for d in &data {
                let pv = if noun_only { &d.ab_a_noun } else { &d.ab_a_full };
                let av = if noun_only { &d.ab_abs_noun } else { &d.ab_abs_full };
                let p_raw = vs.combine(pv, false);
                let a_raw = vs.combine(av, false);
                let n_raw = vs.combine(&d.ab_neut, false);
                let p_del: Vec<f32> = p_raw.iter().zip(&n_raw).map(|(x, y)| x - y).collect();
                let a_del: Vec<f32> = a_raw.iter().zip(&n_raw).map(|(x, y)| x - y).collect();
                pos_rp.push(p_raw.iter().copied().fold(f32::NEG_INFINITY, f32::max));
                neg_rp.push(a_raw.iter().copied().fold(f32::NEG_INFINITY, f32::max));
                pos_rs.push(p_raw.iter().sum());
                neg_rs.push(a_raw.iter().sum());
                pos_dp.push(p_del.iter().copied().fold(f32::NEG_INFINITY, f32::max));
                neg_dp.push(a_del.iter().copied().fold(f32::NEG_INFINITY, f32::max));
                pos_ds.push(p_del.iter().sum());
                neg_ds.push(a_del.iter().sum());
            }
            println!(
                "  {:<11} | {:<8} | {:>10.4} | {:>10.4} | {:>9.1}% | {:>10.4} | {:>10.4} | {:>9.1}%",
                vs.name(&data[0].ab_a_full),
                qname,
                auroc(&pos_rp, &neg_rp),
                auroc(&pos_rs, &neg_rs),
                100.0 * recall_at_5pct_fa(&pos_rs, &neg_rs),
                auroc(&pos_dp, &neg_dp),
                auroc(&pos_ds, &neg_ds),
                100.0 * recall_at_5pct_fa(&pos_ds, &neg_ds),
            );
        }
    }

    Ok((proj_times, attn_times))
}

fn eval_real_desk_mirror_suite(
    model: &Arc<MiniModel>,
    geom: &Geometry,
    sys_prefix: &[u32],
    real_photos: &[RealPhoto],
    w: usize,
    h: usize,
) -> Result<()> {
    struct RealData {
        gh: usize,
        gw: usize,
        orig_noun: Vec<AttnVisitMass>,
        flip_noun: Vec<AttnVisitMass>,
        orig_neut: Vec<AttnVisitMass>,
        flip_neut: Vec<AttnVisitMass>,
    }

    let mut data = Vec::with_capacity(real_photos.len());
    for rp in real_photos {
        let rgb_orig = resize_rgb(&rp.rgb_full, rp.w, rp.h, w, h);
        let rgb_flip = mirror_rgb_h(&rgb_orig, w, h);
        let fo = project_rgb(model, geom, &rgb_orig, w, h)?;
        let ff = project_rgb(model, geom, &rgb_flip, w, h)?;
        let n_tok = fo.gh * fo.gw;

        let (orig_noun, _) = run_attn_probe(model, sys_prefix, &fo.feats, n_tok, "Look at the ", rp.phrase, ".", true, false)?;
        let (flip_noun, _) = run_attn_probe(model, sys_prefix, &ff.feats, n_tok, "Look at the ", rp.phrase, ".", true, false)?;
        let (orig_neut, _) = run_attn_probe(model, sys_prefix, &fo.feats, n_tok, "Look at the ", "room", ".", false, false)?;
        let (flip_neut, _) = run_attn_probe(model, sys_prefix, &ff.feats, n_tok, "Look at the ", "room", ".", false, false)?;
        data.push(RealData {
            gh: fo.gh,
            gw: fo.gw,
            orig_noun,
            flip_noun,
            orig_neut,
            flip_neut,
        });
    }

    println!(
        "\n=== SUITE 2: REAL HISTORICAL KIND_GAZE DESK PHOTOS + HORIZONTAL MIRROR SWAP (n={} photos = {} evals, {}x{} -> {}x{} = {} tok) ===",
        real_photos.len(),
        real_photos.len() * 2,
        w,
        h,
        data[0].gh,
        data[0].gw,
        data[0].gh * data[0].gw
    );
    println!(
        "  {:<11} | {:<6} | {:<8} | {:>7} | {:>7} | {:>9} | {:>7} | {:>6} | {:>6}",
        "Visits", "Mode", "Readout", "LR_Acc", "Qd_Acc", "Mirror2W%", "SymErr", "DegMn", "DegMd"
    );
    println!("  {}", "-".repeat(92));

    for vs in [VisitSet::Pass0, VisitSet::Pass1, VisitSet::Pass2, VisitSet::NoP0, VisitSet::AllVis] {
        for &(use_delta, readout) in &[
            (false, Readout::Argmax),
            (true, Readout::Argmax),
            (true, Readout::Top4Soft),
            (true, Readout::PosCentroid),
        ] {
            let mut lr_ok = 0usize;
            let mut qd_ok = 0usize;
            let mut mirror_both = 0usize;
            let mut sym_errs = Vec::new();
            let mut degs = Vec::new();

            for (rp, d) in real_photos.iter().zip(&data) {
                let pred = |v: &[AttnVisitMass], neut: &[AttnVisitMass]| -> (f32, f32) {
                    let s = vs.combine(v, false);
                    let m: Vec<f32> = if use_delta {
                        let b = vs.combine(neut, false);
                        s.into_iter().zip(b).map(|(x, y)| x - y).collect()
                    } else {
                        s
                    };
                    readout.predict_uv(&m, d.gh, d.gw)
                };
                let po = pred(&d.orig_noun, &d.orig_neut);
                let pf = pred(&d.flip_noun, &d.flip_neut);

                let t_lr_o = rp.u_norm < 0.5;
                let t_ud_o = rp.v_norm < 0.5;
                let ok_lr_o = (po.0 < 0.5) == t_lr_o;
                let ok_ud_o = (po.1 < 0.5) == t_ud_o;

                let u_flip_true = 1.0 - rp.u_norm;
                let t_lr_f = u_flip_true < 0.5;
                let ok_lr_f = (pf.0 < 0.5) == t_lr_f;
                let ok_ud_f = (pf.1 < 0.5) == t_ud_o;

                lr_ok += ok_lr_o as usize + ok_lr_f as usize;
                qd_ok += (ok_lr_o && ok_ud_o) as usize + (ok_lr_f && ok_ud_f) as usize;
                if ok_lr_o && ok_lr_f {
                    mirror_both += 1;
                }
                sym_errs.push(((po.0 + pf.0) - 1.0).abs());
                degs.push(deg_err(po.0, po.1, rp.u_norm, rp.v_norm));
                degs.push(deg_err(pf.0, pf.1, u_flip_true, rp.v_norm));
            }
            let n2 = (real_photos.len() * 2) as f64;
            println!(
                "  {:<11} | {:<6} | {:<8} | {:>6.1}% | {:>6.1}% | {:>8.1}% | {:>6.3} | {:>5.1}° | {:>5.1}°",
                vs.name(&data[0].orig_noun),
                if use_delta { "Delta" } else { "Raw" },
                readout.name(),
                100.0 * lr_ok as f64 / n2,
                100.0 * qd_ok as f64 / n2,
                100.0 * mirror_both as f64 / real_photos.len() as f64,
                sym_errs.iter().map(|&x| x as f64).sum::<f64>() / sym_errs.len() as f64,
                degs.iter().map(|&x| x as f64).sum::<f64>() / n2,
                median_f32(&degs),
            );
        }
    }

    println!("\n  --- Per-Real-Desk-Photo Details (Pass0 | NounOnly | Raw Argmax) ---");
    for (rp, d) in real_photos.iter().zip(&data) {
        let pred = |v: &[AttnVisitMass]| -> (f32, f32) {
            let s = VisitSet::Pass0.combine(v, false);
            Readout::Argmax.predict_uv(&s, d.gh, d.gw)
        };
        let po = pred(&d.orig_noun);
        let pf = pred(&d.flip_noun);
        let u_flip = 1.0 - rp.u_norm;
        println!(
            "  gaze={} {:<11} | true ({:.2},{:.2}) pred ({:.2},{:.2}) err {:>4.1}° | flip true ({:.2},{:.2}) pred ({:.2},{:.2}) err {:>4.1}° | sum_u={:.2}",
            rp.gaze_hex,
            rp.obj_key,
            rp.u_norm,
            rp.v_norm,
            po.0,
            po.1,
            deg_err(po.0, po.1, rp.u_norm, rp.v_norm),
            u_flip,
            rp.v_norm,
            pf.0,
            pf.1,
            deg_err(pf.0, pf.1, u_flip, rp.v_norm),
            po.0 + pf.0,
        );
    }

    Ok(())
}

fn pass0_centroid3x3_uv(scores: &[f32], gh: usize, gw: usize) -> (f32, f32) {
    let mut best_i = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    for (i, &s) in scores.iter().enumerate() {
        if s > best_s {
            best_s = s;
            best_i = i;
        }
    }
    let r0 = best_i / gw;
    let c0 = best_i % gw;
    let (r_f, c_f) = if best_s > 0.0 {
        let thr = 0.25 * best_s;
        let r_lo = r0.saturating_sub(1);
        let r_hi = (r0 + 1).min(gh - 1);
        let c_lo = c0.saturating_sub(1);
        let c_hi = (c0 + 1).min(gw - 1);
        let mut w_sum = 0.0f64;
        let mut r_sum = 0.0f64;
        let mut c_sum = 0.0f64;
        for r in r_lo..=r_hi {
            for c in c_lo..=c_hi {
                let s = scores[r * gw + c];
                if s >= thr {
                    let w = s as f64;
                    w_sum += w;
                    r_sum += w * r as f64;
                    c_sum += w * c as f64;
                }
            }
        }
        if w_sum > 0.0 {
            ((r_sum / w_sum) as f32, (c_sum / w_sum) as f32)
        } else {
            (r0 as f32, c0 as f32)
        }
    } else {
        (r0 as f32, c0 as f32)
    };
    ((c_f + 0.5) / gw as f32, (r_f + 0.5) / gh as f32)
}

fn eval_real_desk_absent_calibration(
    model: &Arc<MiniModel>,
    geom: &Geometry,
    sys_prefix: &[u32],
    real_photos: &[RealPhoto],
    w: usize,
    h: usize,
) -> Result<()> {
    use mary::models::inkling2_loop::attention_pointer::{
        AttentionPointerConfig, centroid_3x3_local, neutral_subtract_map, readout_pass0_visits,
    };

    let absent_cues = [
        "red fire extinguisher",
        "yellow banana",
        "bicycle helmet",
        "green watering can",
    ];
    let tile_px = geom.tile();
    let cfg = AttentionPointerConfig::gaze_default();

    let extract_l5_11_17 = |visits: &[AttnVisitMass]| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut l5 = None;
        let mut l11 = None;
        let mut l17 = None;
        for v in visits {
            match v.layer {
                5 => l5 = Some(v.mean_head_mass.clone()),
                11 => l11 = Some(v.mean_head_mass.clone()),
                17 => l17 = Some(v.mean_head_mass.clone()),
                _ => {}
            }
        }
        (l5.unwrap(), l11.unwrap(), l17.unwrap())
    };
    let mean3 = |a: &[f32], b: &[f32], c: &[f32]| -> Vec<f32> {
        a.iter().zip(b).zip(c).map(|((&x, &y), &z)| (x + y + z) / 3.0).collect()
    };

    // Localization arms:
    // 0: Unaligned_Raw_P0 (frankenmodel_reflex current baseline)
    // 1: CausalAlign_Raw_P0 (landed attention_pointer, neutral=None)
    // 2: Unaligned_NSub_P0 (neutral="Describe this room.", unaligned)
    // 3: CausalAlign_NSub_P0 (landed attention_pointer, neutral="Describe this room.")
    // 4: Raw_L5, 5: Raw_L11, 6: Raw_L17 (diagnostic signed du bias!)
    let arm_names = [
        "Unaligned_Raw_P0",
        "CausalAlign_Raw_P0",
        "Unaligned_NSub_P0",
        "CausalAlign_NSub_P0",
        "Diag_Raw_L5",
        "Diag_Raw_L11",
        "Diag_Raw_L17",
    ];
    let mut lr_ok = vec![0usize; arm_names.len()];
    let mut degs: Vec<Vec<f32>> = vec![Vec::new(); arm_names.len()];
    let mut du_pxs: Vec<Vec<f32>> = vec![Vec::new(); arm_names.len()];
    let mut dv_pxs: Vec<Vec<f32>> = vec![Vec::new(); arm_names.len()];

    // Absent-object hold signals (pos vs neg):
    let sig_names = [
        "Raw_Pass0_max",
        "Raw_CausalP0_max",
        "Raw_L5_max",
        "Raw_L17_max",
        "NSub_Pass0_max",
        "NSub_CausalP0_max",
        "NSub_L5_max",
        "NSub_L17_max",
    ];
    let mut sig_pos: Vec<Vec<f32>> = vec![Vec::new(); sig_names.len()];
    let mut sig_neg: Vec<Vec<f32>> = vec![Vec::new(); sig_names.len()];

    let mut gh_out = 0usize;
    let mut gw_out = 0usize;

    for rp in real_photos {
        let rgb_orig = resize_rgb(&rp.rgb_full, rp.w, rp.h, w, h);
        let rgb_flip = mirror_rgb_h(&rgb_orig, w, h);
        for (is_flip, rgb) in [(false, &rgb_orig), (true, &rgb_flip)] {
            let f = project_rgb(model, geom, rgb, w, h)?;
            gh_out = f.gh;
            gw_out = f.gw;
            let n_tok = f.gh * f.gw;
            let grid = (f.gh, f.gw);
            let img_sz = Some((w, h, tile_px));

            // Neutral room baseline ("Describe this room.")
            let (vn_base, _) = run_attn_probe(
                model,
                sys_prefix,
                &f.feats,
                n_tok,
                "",
                "Describe this room.",
                "",
                false,
                true,
            )?;
            let (nb5, nb11, nb17) = extract_l5_11_17(&vn_base);
            let nbp0 = mean3(&nb5, &nb11, &nb17);

            // Present cue (exact NounOnly prompt matching frankenmodel_reflex)
            let (vp, _) = run_attn_probe(
                model,
                sys_prefix,
                &f.feats,
                n_tok,
                "Look at the ",
                rp.phrase,
                ".",
                true,
                true,
            )?;
            let (c5, c11, c17) = extract_l5_11_17(&vp);
            let cp0 = mean3(&c5, &c11, &c17);
            let d_p0 = neutral_subtract_map(&cp0, &nbp0)?;

            let pt_raw_causal = readout_pass0_visits(&c5, &c11, &c17, None, grid, img_sz, cfg)?;
            let pt_nsub_causal = readout_pass0_visits(
                &c5,
                &c11,
                &c17,
                Some((&nb5, &nb11, &nb17)),
                grid,
                img_sz,
                cfg,
            )?;
            let (u_ru, v_ru, raw_p0_max, _) =
                centroid_3x3_local(&cp0, grid, img_sz, cfg.centroid_rel_threshold)?;
            let (u_nu, v_nu, nsub_p0_max, _) =
                centroid_3x3_local(&d_p0, grid, img_sz, cfg.centroid_rel_threshold)?;
            let (u_l5, v_l5, _, _) = centroid_3x3_local(&c5, grid, img_sz, cfg.centroid_rel_threshold)?;
            let (u_l11, v_l11, _, _) = centroid_3x3_local(&c11, grid, img_sz, cfg.centroid_rel_threshold)?;
            let (u_l17, v_l17, _, _) = centroid_3x3_local(&c17, grid, img_sz, cfg.centroid_rel_threshold)?;

            let true_u = if is_flip { 1.0 - rp.u_norm } else { rp.u_norm };
            let true_v = rp.v_norm;
            let preds = [
                (u_ru, v_ru),
                (pt_raw_causal.u, pt_raw_causal.v),
                (u_nu, v_nu),
                (pt_nsub_causal.u, pt_nsub_causal.v),
                (u_l5, v_l5),
                (u_l11, v_l11),
                (u_l17, v_l17),
            ];
            for (ai, &(pu, pv)) in preds.iter().enumerate() {
                if (pu < 0.5) == (true_u < 0.5) {
                    lr_ok[ai] += 1;
                }
                degs[ai].push(deg_err(pu, pv, true_u, true_v));
                du_pxs[ai].push((pu - true_u) * w as f32);
                dv_pxs[ai].push((pv - true_v) * h as f32);
            }

            let psigs = [
                raw_p0_max,
                pt_raw_causal.peak_p0_mass,
                pt_raw_causal.peak_l5_mass,
                pt_raw_causal.peak_l17_mass,
                nsub_p0_max,
                pt_nsub_causal.peak_p0_mass,
                pt_nsub_causal.peak_l5_mass,
                pt_nsub_causal.peak_l17_mass,
            ];
            for (si, &val) in psigs.iter().enumerate() {
                sig_pos[si].push(val);
            }

            for &ac in &absent_cues {
                let (vn, _) = run_attn_probe(
                    model,
                    sys_prefix,
                    &f.feats,
                    n_tok,
                    "Look at the ",
                    ac,
                    ".",
                    true,
                    true,
                )?;
                let (a5, a11, a17) = extract_l5_11_17(&vn);
                let ap0 = mean3(&a5, &a11, &a17);
                let d_ap0 = neutral_subtract_map(&ap0, &nbp0)?;
                let n_raw_c = readout_pass0_visits(&a5, &a11, &a17, None, grid, img_sz, cfg)?;
                let n_nsub_c = readout_pass0_visits(
                    &a5,
                    &a11,
                    &a17,
                    Some((&nb5, &nb11, &nb17)),
                    grid,
                    img_sz,
                    cfg,
                )?;
                let nsigs = [
                    ap0.iter().copied().fold(0.0f32, f32::max),
                    n_raw_c.peak_p0_mass,
                    n_raw_c.peak_l5_mass,
                    n_raw_c.peak_l17_mass,
                    d_ap0.iter().copied().fold(0.0f32, f32::max),
                    n_nsub_c.peak_p0_mass,
                    n_nsub_c.peak_l5_mass,
                    n_nsub_c.peak_l17_mass,
                ];
                for (si, &val) in nsigs.iter().enumerate() {
                    sig_neg[si].push(val);
                }
            }
        }
    }

    let n2 = (real_photos.len() * 2) as f64;
    println!(
        "\n=== SUITE 2B CAUSAL-ALIGN CHECK: REAL-ROOM REACHY GAZE ({w}x{h} -> {gh_out}x{gw_out} = {} tok, pos={}, neg={}) ===",
        gh_out * gw_out,
        sig_pos[0].len(),
        sig_neg[0].len()
    );
    println!(
        "  {:<22} | {:>6} | {:>7} | {:>7} | {:>15}",
        "Localization Arm", "LR%", "DegMn", "DegMd", "Med(du,dv) px"
    );
    println!("  {}", "-".repeat(68));
    for (ai, &name) in arm_names.iter().enumerate() {
        let dmn = degs[ai].iter().map(|&x| x as f64).sum::<f64>() / n2;
        let dmd = median_f32(&degs[ai]);
        let mdu = median_f32(&du_pxs[ai]);
        let mdv = median_f32(&dv_pxs[ai]);
        println!(
            "  {:<22} | {:5.1}% | {:6.2}° | {:6.2}° | ({:+5.1}, {:+5.1})",
            name,
            100.0 * lr_ok[ai] as f64 / n2,
            dmn,
            dmd,
            mdu,
            mdv
        );
    }

    println!(
        "\n  {:<18} | {:>7} | {:>8} | {:>19} | {:>19} | {:>8}",
        "Absent Hold Signal", "AUROC", "R@5%FA", "Present min/med/max", "Absent min/med/max", "Thr@5%FA"
    );
    println!("  {}", "-".repeat(94));
    for (si, &name) in sig_names.iter().enumerate() {
        let pos = &sig_pos[si];
        let neg = &sig_neg[si];
        let auc = auroc(pos, neg);
        let mut s_pos = pos.clone();
        s_pos.sort_by(|a, b| a.total_cmp(b));
        let mut s_neg = neg.clone();
        s_neg.sort_by(|a, b| a.total_cmp(b));
        let fa_idx = (s_pos.len() as f64 * 0.05).floor() as usize;
        let thr_5fa = s_pos[fa_idx.min(s_pos.len() - 1)];
        let absent_hold_at_5fa =
            s_neg.iter().filter(|&&x| x < thr_5fa).count() as f64 / s_neg.len() as f64;
        println!(
            "  {:<18} | {:>7.4} | {:>7.1}% | {:>5.3}/{:>5.3}/{:>5.3} | {:>5.3}/{:>5.3}/{:>5.3} | {:>8.4}",
            name,
            auc,
            100.0 * absent_hold_at_5fa,
            s_pos[0],
            median_f32(&s_pos),
            s_pos[s_pos.len() - 1],
            s_neg[0],
            median_f32(&s_neg),
            s_neg[s_neg.len() - 1],
            thr_5fa,
        );
    }
    Ok(())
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

    let t0 = Instant::now();
    println!("=== ZERO-SHOT ATTENTION-TO-GAZE STEERING STUDY ON FROZEN INKLING 2 MINI (4c2c4978) ===");
    println!("  Strictly non-sampling (0 generated tokens, 0 trained params, 0 live camera/motors)");
    std::io::stdout().flush().ok();

    // 1. Read historical KIND_GAZE desk frames read-only from self.pile.
    let store = read_model_pile_snapshot_read_only(&pile_path)?;
    let body_handle = parse_collection_handle(&body_col_str)?;
    let opened = open_model_collection(&store, body_handle)?;
    let snap = snapshot_model_collection_for(&store, opened)?;
    let facts = snap.facts();

    let mut frame_cache: HashMap<Id, (usize, usize, Arc<Vec<u8>>, String)> = HashMap::new();
    let mut decode_cap = |cap_id: Id| -> Option<(usize, usize, Arc<Vec<u8>>, String)> {
        if let Some(hit) = frame_cache.get(&cap_id) {
            return Some(hit.clone());
        }
        let fh = find!(
            (h: Inline<Handle<RawBytes>>),
            pattern!(facts, [{ cap_id @ body_capture::frame: ?h }])
        )
        .next()?
        .0;
        let raw: Bytes = store.get::<Bytes, RawBytes>(fh).ok()?;
        let img = image::load_from_memory(raw.as_ref()).ok()?.to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let rgb = Arc::new(img.into_raw());
        let note = find!(
            (nh: Inline<Handle<UTF8String>>),
            pattern!(facts, [{ cap_id @ body_capture::note: ?nh }])
        )
        .next()
        .and_then(|(nh,)| store.get::<View<str>, UTF8String>(nh).ok())
        .map(|v| v.to_string())
        .unwrap_or_default();
        let entry = (w, h, rgb, note);
        frame_cache.insert(cap_id, entry.clone());
        Some(entry)
    };

    let mut gaze_rows: Vec<(Id, Id, f64, f64)> = find!(
        (g: Id, aim: Id, u: f64, v: f64),
        pattern!(facts, [{
            ?g @ metadata::tag: &KIND_GAZE,
            body_gaze::aimed_in: ?aim,
            body_gaze::u: ?u,
            body_gaze::v: ?v,
        }])
    )
    .collect();
    gaze_rows.sort_by_key(|r| format!("{:x}", r.0));

    let mut real_photos: Vec<RealPhoto> = Vec::new();
    let mut seen_aims = HashSet::new();
    for (g_id, aim_id, u, v) in &gaze_rows {
        if !seen_aims.insert(*aim_id) {
            continue;
        }
        let Some((w, h, rgb, note)) = decode_cap(*aim_id) else {
            continue;
        };
        let Some((obj_key, phrase)) = normalize_desk_object(&note) else {
            continue;
        };
        real_photos.push(RealPhoto {
            gaze_hex: format!("{:x}", g_id)[..8].to_string(),
            obj_key,
            phrase,
            w,
            h,
            rgb_full: rgb,
            u_norm: (*u as f32 / w as f32).clamp(0.0, 1.0),
            v_norm: (*v as f32 / h as f32).clamp(0.0, 1.0),
        });
    }
    ensure!(
        real_photos.len() >= 6,
        "expected >= 6 historical KIND_GAZE desk photos, got {}",
        real_photos.len()
    );
    println!(
        "LOADED_HISTORICAL_DESK_PHOTOS n={} elapsed_s={:.2}",
        real_photos.len(),
        t0.elapsed().as_secs_f64()
    );
    drop(snap);
    drop(store);

    let real_absent_only = args.iter().any(|a| a == "--real-absent-only");

    // 2. Open frozen Inkling 2 Mini on GPU.
    let model_col = parse_collection_handle(&model_col_str)?;
    let root = Id::from_hex(&root_hex).context("parse root id")?;
    let t_open = Instant::now();
    let model = Arc::new(if real_absent_only {
        MiniModel::open_pass0_only(&pile_path, model_col, root)?
    } else {
        MiniModel::open(&pile_path, model_col, root)?
    });
    let geom: Geometry = model.vision_geometry()?;
    println!(
        "MODEL_OPENED ms={:.1} hidden={} img_tok_id={} pass0_only={}",
        t_open.elapsed().as_secs_f64() * 1000.0,
        model.config().hidden_size,
        model.image_token_id(),
        real_absent_only
    );

    let mut sys_prefix = Vec::new();
    sys_prefix.push(Marker::MessageSystem.id());
    sys_prefix.push(Marker::ContentText.id());
    sys_prefix.extend(encode_str(&model, "Thinking effort level: 0")?);
    sys_prefix.push(Marker::EndMessage.id());

    if real_absent_only {
        eval_real_desk_absent_calibration(&model, &geom, &sys_prefix, &real_photos, 400, 240)?;
        eval_real_desk_absent_calibration(&model, &geom, &sys_prefix, &real_photos, 640, 360)?;
        println!(
            "\nATTENTION_GAZE_REAL_ABSENT_DONE total_s={:.1}",
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    let real_bgs: Vec<(usize, usize, Arc<Vec<u8>>)> = real_photos
        .iter()
        .map(|p| (p.w, p.h, Arc::clone(&p.rgb_full)))
        .collect();

    // Warmup + exact parity check between probe_image_attention_pass0 and probe_image_attention[0..3].
    let mut p0_lo_times = Vec::new();
    let mut p0_hi_times = Vec::new();
    {
        let warm_rgb = resize_rgb(&real_bgs[0].2, real_bgs[0].0, real_bgs[0].1, 384, 224);
        let fw = project_rgb(&model, &geom, &warm_rgb, 384, 224)?;
        let (v_full, _) = run_attn_probe(
            &model,
            &sys_prefix,
            &fw.feats,
            fw.gh * fw.gw,
            "Look at the ",
            "lamp",
            ".",
            true,
            false,
        )?;
        let (v_p0, _) = run_attn_probe(
            &model,
            &sys_prefix,
            &fw.feats,
            fw.gh * fw.gw,
            "Look at the ",
            "lamp",
            ".",
            true,
            true,
        )?;
        ensure!(v_p0.len() == 3, "expected 3 Pass-0 global visits, got {}", v_p0.len());
        let mut max_diff = 0.0f32;
        for (a, b) in v_full.iter().take(3).zip(&v_p0) {
            ensure!(a.layer == b.layer && a.pass == b.pass, "visit mismatch");
            for (&x, &y) in a.mean_head_mass.iter().zip(&b.mean_head_mass) {
                max_diff = max_diff.max((x - y).abs());
            }
        }
        println!("PASS0_PARITY_VERIFIED visits={} max_abs_diff={:.2e}", v_p0.len(), max_diff);
        ensure!(max_diff < 1e-4, "Pass-0 parity drift {max_diff}");

        // Warm 20-call Pass-0 timing at 384x224 and 640x360
        for _ in 0..20 {
            let (_, ms) = run_attn_probe(
                &model,
                &sys_prefix,
                &fw.feats,
                fw.gh * fw.gw,
                "Look at the ",
                "yellow glowing lamp",
                ".",
                true,
                true,
            )?;
            p0_lo_times.push(ms);
        }
        let warm_hi = resize_rgb(&real_bgs[0].2, real_bgs[0].0, real_bgs[0].1, 640, 360);
        let fhi = project_rgb(&model, &geom, &warm_hi, 640, 360)?;
        let _ = run_attn_probe(
            &model,
            &sys_prefix,
            &fhi.feats,
            fhi.gh * fhi.gw,
            "Look at the ",
            "lamp",
            ".",
            true,
            true,
        )?;
        for _ in 0..20 {
            let (_, ms) = run_attn_probe(
                &model,
                &sys_prefix,
                &fhi.feats,
                fhi.gh * fhi.gw,
                "Look at the ",
                "yellow glowing lamp",
                ".",
                true,
                true,
            )?;
            p0_hi_times.push(ms);
        }
    }

    // Suite 1 + Suite 3 at fast gaze resolution (384x224) and high-res (640x360).
    let (proj_lo, attn_lo) =
        eval_swap_suite("FAST_384x224", &model, &geom, &sys_prefix, &real_bgs, 384, 224)?;
    let (proj_hi, attn_hi) =
        eval_swap_suite("HIRES_640x360", &model, &geom, &sys_prefix, &real_bgs, 640, 360)?;

    // Suite 2: Real historical desk photos + exact horizontal mirror swap at 640x360.
    eval_real_desk_mirror_suite(&model, &geom, &sys_prefix, &real_photos, 640, 360)?;

    // Suite 4: Warm GB10 latency summary.
    println!("\n=== SUITE 4: WARM SKY GB10 LATENCY SUMMARY ===");
    println!(
        "  384x224 (60 tok):  ViT med {:>5.1} ms | Pass0 ProbeAttn med {:>5.1} ms -> Total 1-cue {:>5.1} ms ({:>4.1} Hz) | 3-pass med {:>5.1} ms ({:>4.1} Hz)",
        median_f64(&proj_lo),
        median_f64(&p0_lo_times),
        median_f64(&proj_lo) + median_f64(&p0_lo_times),
        1000.0 / (median_f64(&proj_lo) + median_f64(&p0_lo_times)),
        median_f64(&attn_lo),
        1000.0 / (median_f64(&proj_lo) + median_f64(&attn_lo)),
    );
    println!(
        "  640x360 (144 tok): ViT med {:>5.1} ms | Pass0 ProbeAttn med {:>5.1} ms -> Total 1-cue {:>5.1} ms ({:>4.1} Hz) | 3-pass med {:>5.1} ms ({:>4.1} Hz)",
        median_f64(&proj_hi),
        median_f64(&p0_hi_times),
        median_f64(&proj_hi) + median_f64(&p0_hi_times),
        1000.0 / (median_f64(&proj_hi) + median_f64(&p0_hi_times)),
        median_f64(&attn_hi),
        1000.0 / (median_f64(&proj_hi) + median_f64(&attn_hi)),
    );
    println!("\nATTENTION_GAZE_PROBE_DONE total_s={:.1}", t0.elapsed().as_secs_f64());
    Ok(())
}
