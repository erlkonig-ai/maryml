//! Horizon `4c2c4978` + `82065a08` + `16e4791c`:
//! Offline Real-Room Exposure/TV-Glow vs Motion Calibration (10-fold Leave-One-Photo-Out per Sol `4b7c2ba8`)
//! AND Pisib's Gradual Off-Centre Entrance `HOLD_ATTN -> ACT` Delay/Miss Audit (`66e79649`)
//! on frozen `MiniModel::open_pass0_only` at `frankenmodel_reflex`'s `400x240` (`6x10`) resolution.
//!
//! Strictly non-sampling, zero extra model weights, zero live robot hardware.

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
use mary::models::inkling2_loop::attention_pointer::{
    AttentionPointerConfig, readout_pass0_visits,
};
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::MiniModel;
use mary::models::inkling2_loop::video_stream::patch_cosine_distances;
use mary::models::inkling2_loop::vision_input::{Geometry, Pixels, Raster, preprocess};
use mary::persist::read_model_pile_snapshot_read_only;
use triblespace::core::attribute::Attribute;
use triblespace::core::metadata;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
use triblespace::prelude::inlineencodings::{F64, GenId, Handle};
use triblespace::prelude::*;

const KIND_GAZE: Id = id_hex!("F8026BC298568981365790167D946E00");
const BODY_COL: &str = "blake3:7e4125dea3f76494d05dc3df7b99a8c060a1ed6bf46967272984059e585a6a80";
const MODEL_COL: &str = "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7";
const MINI_ROOT: &str = "ED50262FB66F0FE619F791BCD176F6DB";
const W: usize = 400;
const H: usize = 240;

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

struct RealPhoto {
    gaze_hex: String,
    obj_key: &'static str,
    phrase: &'static str,
    rgb_400: Vec<u8>,
    u_norm: f32,
    v_norm: f32,
}

fn normalize_desk_object(note: &str) -> Option<(&'static str, &'static str)> {
    let low = note.to_lowercase();
    if low.contains("lamp") || low.contains("globe") { return Some(("lamp", "hanging globe lamp")); }
    if low.contains("guitar") { return Some(("guitar", "acoustic guitar on the wall")); }
    if low.contains("piano") { return Some(("piano", "upright piano")); }
    if low.contains("monitor") || low.contains("screen") { return Some(("monitor", "computer monitor")); }
    if low.contains("headphone") { return Some(("headphones", "headphones")); }
    if low.contains("framed drawing") || low.contains("drawing") { return Some(("drawing", "framed drawing on the wall")); }
    if low.contains("bookshelf") || low.contains("shelf") { return Some(("bookshelf", "bookshelf")); }
    if low.contains("white mug") || low.contains("mug") { return Some(("mug", "white mug")); }
    if low.contains("white charger") || low.contains("charger") { return Some(("charger", "white charger on the desk")); }
    if low.contains("lite head") || low.contains("robot") || low.contains("reachy") { return Some(("robot", "white robot head")); }
    if low.contains("cushion") || low.contains("cat bed") { return Some(("cushion", "grey cushion")); }
    None
}

fn resize_rgb_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5;
        let y0 = (fy.floor() as isize).clamp(0, sh as isize - 1) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5;
            let x0 = (fx.floor() as isize).clamp(0, sw as isize - 1) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (fx - x0 as f32).clamp(0.0, 1.0);
            for c in 0..3 {
                let p00 = src[(y0 * sw + x0) * 3 + c] as f32;
                let p10 = src[(y0 * sw + x1) * 3 + c] as f32;
                let p01 = src[(y1 * sw + x0) * 3 + c] as f32;
                let p11 = src[(y1 * sw + x1) * 3 + c] as f32;
                let v = (p00 * (1.0 - wx) + p10 * wx) * (1.0 - wy)
                    + (p01 * (1.0 - wx) + p11 * wx) * wy;
                dst[(y * dw + x) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15)) }
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f32(&mut self) -> f32 { ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32) }
    fn gauss(&mut self) -> f32 {
        let u1 = self.f32().max(1e-7);
        let u2 = self.f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

fn scale_exposure(rgb: &[u8], gain: f32) -> Vec<u8> {
    rgb.iter().map(|&b| (b as f32 * gain).round().clamp(0.0, 255.0) as u8).collect()
}

fn add_noise(rgb: &[u8], sigma: f32, rng: &mut Rng) -> Vec<u8> {
    rgb.iter().map(|&b| (b as f32 + sigma * rng.gauss()).round().clamp(0.0, 255.0) as u8).collect()
}

fn jpeg_roundtrip(rgb: &[u8], w: usize, h: usize, quality: u8) -> Result<Vec<u8>> {
    let mut enc = Vec::new();
    let mut je = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut enc, quality);
    je.encode(rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8)?;
    Ok(image::load_from_memory_with_format(&enc, image::ImageFormat::Jpeg)?.to_rgb8().into_raw())
}

fn glow_ramp(rgb: &[u8], w: usize, h: usize, dx_amp: f32, dy_amp: f32) -> Vec<u8> {
    let mut out = vec![0u8; rgb.len()];
    for y in 0..h {
        let ny = (y as f32 / (h - 1) as f32) * 2.0 - 1.0;
        for x in 0..w {
            let nx = (x as f32 / (w - 1) as f32) * 2.0 - 1.0;
            let g = (1.0 + dx_amp * nx + dy_amp * ny).max(0.2);
            let i = (y * w + x) * 3;
            for c in 0..3 {
                out[i + c] = (rgb[i + c] as f32 * g).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn shift_pan_x(rgb: &[u8], w: usize, h: usize, dx: isize) -> Vec<u8> {
    let mut out = vec![0u8; rgb.len()];
    for y in 0..h {
        for x in 0..w {
            let sx = (x as isize - dx).clamp(0, w as isize - 1) as usize;
            let di = (y * w + x) * 3;
            let si = (y * w + sx) * 3;
            out[di..di + 3].copy_from_slice(&rgb[si..si + 3]);
        }
    }
    out
}

/// Overlay a `box_sz x box_sz` textured high-contrast patch (warm glowing lamp-like target)
/// at center `(cx, cy)` with `uncover_px` pixels revealed from the left/right edge of the occluder!
fn paste_shifted_box(
    base: &[u8],
    w: usize,
    h: usize,
    cx: usize,
    cy: usize,
    half: usize,
    dx_move: isize,
) -> Vec<u8> {
    let mut out = base.to_vec();
    let x0 = cx.saturating_sub(half);
    let x1 = (cx + half).min(w);
    let y0 = cy.saturating_sub(half);
    let y1 = (cy + half).min(h);
    // Neutralize old box with border-mean color, paste shifted box at cx + dx_move
    let mut bg = [0u64; 3];
    let mut cnt = 0u64;
    for x in x0..x1 {
        let yi = y0.saturating_sub(2);
        let i = (yi * w + x) * 3;
        for c in 0..3 { bg[c] += base[i + c] as u64; }
        cnt += 1;
    }
    let fill = [
        (bg[0] / cnt.max(1)) as u8,
        (bg[1] / cnt.max(1)) as u8,
        (bg[2] / cnt.max(1)) as u8,
    ];
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 3;
            out[i..i + 3].copy_from_slice(&fill);
        }
    }
    for y in y0..y1 {
        for x in x0..x1 {
            let nx = x as isize + dx_move;
            if nx >= 0 && (nx as usize) < w {
                let di = (y * w + nx as usize) * 3;
                let si = (y * w + x) * 3;
                out[di..di + 3].copy_from_slice(&base[si..si + 3]);
            }
        }
    }
    out
}

/// Paint an opaque soft-matched curtain over the target box `[x0..x1, y0..y1]`,
/// leaving only `uncover_px` pixels uncovered from its inner edge (Pisib `66e79649` gradual entrance!).
fn gradual_uncover_box(
    src: &[u8],
    w: usize,
    h: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    uncover_px: usize,
) -> Vec<u8> {
    let mut out = src.to_vec();
    // Sample local surrounding border color so the occluder blends cleanly into the room
    let mut acc = [0u64; 3];
    let mut cnt = 0u64;
    let by = y0.saturating_sub(3);
    for x in x0..x1 {
        let i = (by * w + x) * 3;
        for c in 0..3 { acc[c] += src[i + c] as u64; }
        cnt += 1;
    }
    let fill = [
        (acc[0] / cnt.max(1)) as u8,
        (acc[1] / cnt.max(1)) as u8,
        (acc[2] / cnt.max(1)) as u8,
    ];
    // Occlude `[x0 + uncover_px .. x1]` so uncovering grows from x0 rightward by `uncover_px` pixels
    let occ_start = (x0 + uncover_px).min(x1);
    for y in y0..y1 {
        for x in occ_start..x1 {
            let i = (y * w + x) * 3;
            out[i..i + 3].copy_from_slice(&fill);
        }
    }
    out
}

fn project(model: &Arc<MiniModel>, geom: &Geometry, rgb: &[u8]) -> Result<(Vec<f32>, (usize, usize), usize, f64)> {
    let t0 = Instant::now();
    let im = preprocess(*geom, Raster { width: W, height: H, pixels: Pixels::Rgb8(rgb) })
        .map_err(|e| anyhow::anyhow!(e))?;
    let grid = im.grid;
    let mut projs = model.project_images(std::slice::from_ref(&im))?;
    let p = projs.pop().context("project_images empty")?;
    Ok((p.values, grid, p.width, t0.elapsed().as_secs_f64() * 1000.0))
}

fn pass0_score(
    model: &Arc<MiniModel>,
    geom: &Geometry,
    sys_prefix: &[u32],
    feats: &[f32],
    grid: (usize, usize),
    phrase: &str,
) -> Result<(f32, f32, f32, f32, f64)> {
    let t0 = Instant::now();
    let img_id = model.image_token_id();
    let p_ids = model.content_tokenizer().encode("Look at the ", false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
    let pn_ids = model.content_tokenizer().encode(format!("Look at the {phrase}").as_str(), false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
    let full_ids = model.content_tokenizer().encode(format!("Look at the {phrase}.").as_str(), false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
    let ns = p_ids.len().min(pn_ids.len());
    let ne = pn_ids.len().max(ns + 1).min(full_ids.len());

    let n_tok = grid.0 * grid.1;
    let mut ids = Vec::with_capacity(sys_prefix.len() + n_tok + full_ids.len() + 8);
    ids.extend_from_slice(sys_prefix);
    ids.push(Marker::MessageUser.id());
    ids.push(Marker::ContentImage.id());
    let ks = ids.len();
    ids.extend(std::iter::repeat_n(img_id, n_tok));
    let ke = ids.len();
    ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id());
    ids.push(Marker::ContentText.id());
    let ts = ids.len();
    ids.extend_from_slice(&full_ids);
    ids.push(Marker::EndMessage.id());

    let visits = model.probe_image_attention_pass0(&ids, feats, ks..ke, (ts + ns)..(ts + ne))?;
    let (mut l5, mut l11, mut l17) = (None, None, None);
    for v in &visits {
        match v.layer {
            5 => l5 = Some(v.mean_head_mass.as_slice()),
            11 => l11 = Some(v.mean_head_mass.as_slice()),
            17 => l17 = Some(v.mean_head_mass.as_slice()),
            _ => {}
        }
    }
    let pt = readout_pass0_visits(
        l5.context("missing L5")?,
        l11.context("missing L11")?,
        l17.context("missing L17")?,
        None,
        grid,
        Some((W, H, geom.tile())),
        AttentionPointerConfig::gaze_default(),
    )?;
    Ok((pt.u, pt.v, pt.total_p0_mass, pt.peak_p0_mass, t0.elapsed().as_secs_f64() * 1000.0))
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

fn summary_stats(xs: &[f32]) -> (f32, f32, f32, f32) {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    let min = s[0];
    let med = s[n / 2];
    let p95 = s[((n - 1) as f32 * 0.95).round() as usize];
    let max = s[n - 1];
    (min, med, p95, max)
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let pile_path = PathBuf::from("/home/liora/.local/share/triblespace/custody/self.pile");
    println!("=== FRANKENMODEL_REFLEX NOVELTY GATE CALIBRATION (400x240, 6x10) + PISIB GRADUAL-ENTRANCE AUDIT ===");
    let _ = std::io::stdout().flush();

    // 1. Load unmodified historical 8 Dec KIND_GAZE desk photos (read-only)
    let store = read_model_pile_snapshot_read_only(&pile_path)?;
    let opened = open_model_collection(&store, parse_collection_handle(BODY_COL)?)?;
    let snap = snapshot_model_collection_for(&store, opened)?;
    let facts = snap.facts();
    let mut frame_cache: HashMap<Id, (usize, usize, Arc<Vec<u8>>, String)> = HashMap::new();
    let mut decode_cap = |cap_id: Id| -> Option<(usize, usize, Arc<Vec<u8>>, String)> {
        if let Some(hit) = frame_cache.get(&cap_id) { return Some(hit.clone()); }
        let fh = find!((h: Inline<Handle<RawBytes>>), pattern!(facts, [{ cap_id @ body_capture::frame: ?h }])).next()?.0;
        let raw: Bytes = store.get::<Bytes, RawBytes>(fh).ok()?;
        let img = image::load_from_memory(raw.as_ref()).ok()?.to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let rgb = Arc::new(img.into_raw());
        let note = find!((nh: Inline<Handle<UTF8String>>), pattern!(facts, [{ cap_id @ body_capture::note: ?nh }]))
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
        pattern!(facts, [{ ?g @ metadata::tag: &KIND_GAZE, body_gaze::aimed_in: ?aim, body_gaze::u: ?u, body_gaze::v: ?v }])
    ).collect();
    gaze_rows.sort_by_key(|r| format!("{:x}", r.0));
    let mut photos = Vec::new();
    let mut seen_aims = HashSet::new();
    for (g_id, aim_id, u, v) in &gaze_rows {
        if !seen_aims.insert(*aim_id) { continue; }
        let Some((w, h, rgb, note)) = decode_cap(*aim_id) else { continue; };
        let Some((obj_key, phrase)) = normalize_desk_object(&note) else { continue; };
        photos.push(RealPhoto {
            gaze_hex: format!("{:x}", g_id)[..8].to_string(),
            obj_key,
            phrase,
            rgb_400: resize_rgb_bilinear(&rgb, w, h, W, H),
            u_norm: (*u as f32 / w as f32).clamp(0.0, 1.0),
            v_norm: (*v as f32 / h as f32).clamp(0.0, 1.0),
        });
    }
    drop(snap);
    drop(store);
    ensure!(photos.len() >= 10, "expected >=10 real KIND_GAZE desk photos, got {}", photos.len());
    println!("  LOADED_REAL_DESK_PHOTOS n={}", photos.len());

    // 2. Open Pass-0-only Mini on GPU + warmup
    let model = Arc::new(MiniModel::open_pass0_only(
        &pile_path,
        parse_collection_handle(MODEL_COL)?,
        Id::from_hex(MINI_ROOT).context("parse MINI_ROOT")?,
    )?);
    let geom = model.vision_geometry()?;
    let mut sys_prefix = Vec::new();
    sys_prefix.push(Marker::MessageSystem.id());
    sys_prefix.push(Marker::ContentText.id());
    sys_prefix.extend(model.content_tokenizer().encode("Thinking effort level: 0", false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids());
    sys_prefix.push(Marker::EndMessage.id());

    // Warmup 2 ticks
    for _ in 0..2 {
        let (f, g, _, _) = project(&model, &geom, &photos[0].rgb_400)?;
        let _ = pass0_score(&model, &geom, &sys_prefix, &f, g, photos[0].phrase)?;
    }

    // =========================================================================
    // PART A: 10-FOLD LEAVE-ONE-PHOTO-OUT EXPOSURE/GLOW vs MOTION CALIBRATION
    // =========================================================================
    println!("\n============================================================================================");
    println!("PART A: REAL-DESK EXPOSURE/TV-GLOW DISTRACTORS vs REAL MOTION (400x240, 6x10 = 60 patches)");
    println!("============================================================================================");
    let mut rng = Rng::new(20261216);
    let mut dist_by_cat: HashMap<&'static str, Vec<f32>> = HashMap::new();
    let mut mean_by_cat: HashMap<&'static str, Vec<f32>> = HashMap::new();
    let mut per_photo_neg: Vec<Vec<f32>> = vec![Vec::new(); photos.len()];
    let mut per_photo_pos_small: Vec<Vec<f32>> = vec![Vec::new(); photos.len()]; // >= 2 deg pan or >= 10px local move
    let mut per_photo_pos_med: Vec<Vec<f32>> = vec![Vec::new(); photos.len()];   // >= 4 deg pan or >= 20px local move
    let mut proj_times = Vec::new();
    let mut p0_times = Vec::new();

    for (pi, ph) in photos.iter().enumerate() {
        let (ref_f, grid, hidden, pms) = project(&model, &geom, &ph.rgb_400)?;
        proj_times.push(pms);
        let (_, _, _, _, p0ms) = pass0_score(&model, &geom, &sys_prefix, &ref_f, grid, ph.phrase)?;
        p0_times.push(p0ms);

        let mut eval_var = |cat: &'static str, rgb: &[u8], kind: u8| -> Result<()> {
            let (cur_f, _, _, ms) = project(&model, &geom, rgb)?;
            proj_times.push(ms);
            let (_, mc, xc) = patch_cosine_distances(&ref_f, &cur_f, hidden)?;
            dist_by_cat.entry(cat).or_default().push(xc);
            mean_by_cat.entry(cat).or_default().push(mc);
            match kind {
                0 => per_photo_neg[pi].push(xc),
                1 => per_photo_pos_small[pi].push(xc),
                2 => {
                    per_photo_pos_small[pi].push(xc);
                    per_photo_pos_med[pi].push(xc);
                }
                _ => {}
            }
            Ok(())
        };

        // Static distractors (kind = 0)
        eval_var("Static_JPEG_Q85", &jpeg_roundtrip(&ph.rgb_400, W, H, 85)?, 0)?;
        eval_var("Static_Noise_s4", &add_noise(&ph.rgb_400, 4.0, &mut rng), 0)?;
        eval_var("Static_Noise_s8", &add_noise(&ph.rgb_400, 8.0, &mut rng), 0)?;
        eval_var("Static_Exp_0.60x", &scale_exposure(&ph.rgb_400, 0.60), 0)?;
        eval_var("Static_Exp_0.75x", &scale_exposure(&ph.rgb_400, 0.75), 0)?;
        eval_var("Static_Exp_1.35x", &scale_exposure(&ph.rgb_400, 1.35), 0)?;
        eval_var("Static_Exp_1.60x", &scale_exposure(&ph.rgb_400, 1.60), 0)?;
        eval_var("Static_Glow_LR25", &glow_ramp(&ph.rgb_400, W, H, 0.25, 0.0), 0)?;
        eval_var("Static_Glow_RL25", &glow_ramp(&ph.rgb_400, W, H, -0.25, 0.0), 0)?;
        eval_var("Static_Glow_TB25", &glow_ramp(&ph.rgb_400, W, H, 0.0, 0.25), 0)?;
        eval_var("Static_Glow_BT25", &glow_ramp(&ph.rgb_400, W, H, 0.0, -0.25), 0)?;

        // Real camera/head pan shifts (75 deg HFOV over 400 px -> 5.33 px/deg)
        eval_var("Motion_Pan_1deg(5px)", &shift_pan_x(&ph.rgb_400, W, H, 5), 3)?;
        eval_var("Motion_Pan_2deg(11px)", &shift_pan_x(&ph.rgb_400, W, H, 11), 1)?;
        eval_var("Motion_Pan_4deg(21px)", &shift_pan_x(&ph.rgb_400, W, H, 21), 2)?;
        eval_var("Motion_Pan_8deg(43px)", &shift_pan_x(&ph.rgb_400, W, H, 43), 2)?;
        eval_var("Motion_Pan_15deg(80px)", &shift_pan_x(&ph.rgb_400, W, H, 80), 2)?;

        // Local 48x48 object shift around target center
        let cx = ((ph.u_norm * W as f32).round() as usize).clamp(32, W - 32);
        let cy = ((ph.v_norm * H as f32).round() as usize).clamp(32, H - 32);
        let dir: isize = if cx < W / 2 { 1 } else { -1 };
        eval_var("Motion_Obj_10px", &paste_shifted_box(&ph.rgb_400, W, H, cx, cy, 24, dir * 10), 1)?;
        eval_var("Motion_Obj_20px", &paste_shifted_box(&ph.rgb_400, W, H, cx, cy, 24, dir * 20), 2)?;
        eval_var("Motion_Obj_40px", &paste_shifted_box(&ph.rgb_400, W, H, cx, cy, 24, dir * 40), 2)?;
    }

    let order = [
        "Static_JPEG_Q85", "Static_Noise_s4", "Static_Noise_s8",
        "Static_Exp_0.60x", "Static_Exp_0.75x", "Static_Exp_1.35x", "Static_Exp_1.60x",
        "Static_Glow_LR25", "Static_Glow_RL25", "Static_Glow_TB25", "Static_Glow_BT25",
        "Motion_Pan_1deg(5px)", "Motion_Pan_2deg(11px)", "Motion_Pan_4deg(21px)",
        "Motion_Pan_8deg(43px)", "Motion_Pan_15deg(80px)",
        "Motion_Obj_10px", "Motion_Obj_20px", "Motion_Obj_40px",
    ];
    println!("  category               | max_cos (min / med / p95 / max)      | mean_cos (med / max)");
    for cat in order {
        let (mn, md, p95, mx) = summary_stats(&dist_by_cat[cat]);
        let (_, mmd, _, mmx) = summary_stats(&mean_by_cat[cat]);
        println!("  {:<22} | {:.4} / {:.4} / {:.4} / {:.4} | {:.4} / {:.4}", cat, mn, md, p95, mx, mmd, mmx);
    }

    // Grouped 10-fold Leave-One-Photo-Out CV (keeping all perturbations of each photo strictly together!)
    for &(lbl, pos_by_p) in &[("Small+Med (>=2deg / >=10px)", &per_photo_pos_small), ("Med (>=4deg / >=20px)", &per_photo_pos_med)] {
        let (mut lopo_fa, mut lopo_neg, mut lopo_hit, mut lopo_pos) = (0usize, 0usize, 0usize, 0usize);
        let mut fold_thrs = Vec::new();
        for hold in 0..photos.len() {
            let mut tr_neg = Vec::new();
            let mut tr_pos = Vec::new();
            for j in 0..photos.len() {
                if j == hold { continue; }
                tr_neg.extend_from_slice(&per_photo_neg[j]);
                tr_pos.extend_from_slice(&pos_by_p[j]);
            }
            let max_neg = tr_neg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut ps = tr_pos.clone();
            ps.sort_by(|a, b| a.total_cmp(b));
            let p10_pos = ps[((ps.len() - 1) as f32 * 0.10).round() as usize];
            let thr = 0.5 * (max_neg + p10_pos);
            fold_thrs.push(thr);
            for &x in &per_photo_neg[hold] { lopo_neg += 1; if x >= thr { lopo_fa += 1; } }
            for &x in &pos_by_p[hold] { lopo_pos += 1; if x >= thr { lopo_hit += 1; } }
        }
        let all_neg: Vec<f32> = per_photo_neg.iter().flatten().copied().collect();
        let all_pos: Vec<f32> = pos_by_p.iter().flatten().copied().collect();
        let (tmin, tmed, _, tmax) = summary_stats(&fold_thrs);
        println!(
            "\n  LOPO_10FOLD [{lbl}]: Pooled_AUROC={:.4} | LOPO_Static_FA={}/{} ({:.1}%) | LOPO_Motion_Hit={}/{} ({:.1}%) | thr_folds=[{:.4}..{:.4}] (med={:.4})",
            auroc(&all_pos, &all_neg), lopo_fa, lopo_neg, 100.0 * lopo_fa as f32 / lopo_neg as f32,
            lopo_hit, lopo_pos, 100.0 * lopo_hit as f32 / lopo_pos as f32, tmin, tmax, tmed
        );
    }

    let (_, proj_med, _, _) = summary_stats(&proj_times.iter().map(|&v| v as f32).collect::<Vec<_>>());
    let (_, p0_med, _, _) = summary_stats(&p0_times.iter().map(|&v| v as f32).collect::<Vec<_>>());
    println!(
        "\n  WARM_LATENCY (400x240, 6x10): ViT_only med={:.1} ms | Pass0_only med={:.1} ms | Total={:.1} ms | Speedup_on_HOLD_STATIC={:.2}x",
        proj_med, p0_med, proj_med + p0_med, (proj_med + p0_med) / proj_med
    );

    // =========================================================================
    // PART B: PISIB'S GRADUAL OFF-CENTRE ENTRANCE TEST (`66e79649` / SOL `4b7c2ba8`)
    //   Start in HOLD_ATTN (target occluded, 0 px visible), uncover 4..64 px step by step
    //   under the exact same cue; measure exact ungated vs novelty-gated turn frame & delay!
    // =========================================================================
    println!("\n============================================================================================");
    println!("PART B: PISIB GRADUAL OFF-CENTRE ENTRANCE TEST (HOLD_ATTN -> ACT, 0..64 px uncover)");
    println!("============================================================================================");
    let steps = [0usize, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64];
    let cand_thrs = [0.12f32, 0.16, 0.20, 0.25, 0.35, 0.53];
    // Use `attn_min_peak = 0.065` (400x240 aligned 5%-FA boundary from 2ce51bee)
    let thr_peak = 0.065f32;
    struct EntTrace {
        name: String,
        k_ungated: Option<usize>,
        feats_by_step: Vec<Vec<f32>>,
        hidden: usize,
        dists: Vec<f32>,
        peaks: Vec<f32>,
    }
    let mut traces = Vec::new();
    for ph in &photos {
        if (ph.u_norm - 0.5).abs() < 0.08 { continue; } // off-centre targets per Pisib
        let cx = ((ph.u_norm * W as f32).round() as usize).clamp(36, W - 36);
        let cy = ((ph.v_norm * H as f32).round() as usize).clamp(36, H - 36);
        let x0 = cx - 32;
        let x1 = cx + 32;
        let y0 = cy - 32;
        let y1 = cy + 32;

        let f0_rgb = gradual_uncover_box(&ph.rgb_400, W, H, x0, x1, y0, y1, 0);
        let (ref_f, grid, hidden, _) = project(&model, &geom, &f0_rgb)?;
        let (_, _, _, pk0, _) = pass0_score(&model, &geom, &sys_prefix, &ref_f, grid, ph.phrase)?;
        if pk0 >= thr_peak {
            println!("  [skip {} ({}) — occluded start already above thr_peak: pk0={:.4}]", ph.gaze_hex, ph.obj_key, pk0);
            continue;
        }
        let mut feats_by_step = Vec::with_capacity(steps.len());
        let mut dists = Vec::with_capacity(steps.len());
        let mut peaks = Vec::with_capacity(steps.len());
        let mut k_ungated = None;
        for (si, &unc) in steps.iter().enumerate() {
            let rgb = gradual_uncover_box(&ph.rgb_400, W, H, x0, x1, y0, y1, unc);
            let (cur_f, _, _, _) = project(&model, &geom, &rgb)?;
            let (_, _, max_d) = patch_cosine_distances(&ref_f, &cur_f, hidden)?;
            let (_, _, _, pk, _) = pass0_score(&model, &geom, &sys_prefix, &cur_f, grid, ph.phrase)?;
            feats_by_step.push(cur_f);
            dists.push(max_d);
            peaks.push(pk);
            if k_ungated.is_none() && pk >= thr_peak {
                k_ungated = Some(si);
            }
        }
        println!(
            "  ENTRANCE {} ({:<10}) u={:.2} | pk0={:.4} -> pk64={:.4} | k_ungated={:?} (px={}) | d@k_un={:.4} max_d64={:.4}",
            ph.gaze_hex, ph.obj_key, ph.u_norm, pk0, peaks.last().copied().unwrap_or(0.0),
            k_ungated,
            k_ungated.map(|k| steps[k]).unwrap_or(999),
            k_ungated.map(|k| dists[k]).unwrap_or(0.0),
            dists.last().copied().unwrap_or(0.0)
        );
        traces.push(EntTrace { name: format!("{}({})", ph.gaze_hex, ph.obj_key), k_ungated, feats_by_step, hidden, dists, peaks });
    }

    let all_neg: Vec<f32> = per_photo_neg.iter().flatten().copied().collect();
    println!("\n  --- THRESHOLD SWEEP: STATIC FA vs EXACT PISIB ENTRANCE DELAY/MISSES ---");
    for &thr in &cand_thrs {
        let fa = all_neg.iter().filter(|&&x| x >= thr).count();
        let mut active = 0usize;
        let mut missed = 0usize;
        let mut delays = Vec::new();
        for tr in &traces {
            let Some(ku) = tr.k_ungated else { continue; };
            active += 1;
            // Exact NoveltyGate state machine: ref starts at step 0 (HOLD_ATTN), never mutates on HoldStatic,
            // and updates to step `si` only when `max_cos_dist >= thr` wakes Pass-0.
            let mut k_gated = None;
            let mut cur_ref_idx = 0usize;
            for si in 1..steps.len() {
                let (_, _, max_d) = patch_cosine_distances(&tr.feats_by_step[cur_ref_idx], &tr.feats_by_step[si], tr.hidden)?;
                if max_d >= thr {
                    if tr.peaks[si] >= thr_peak {
                        k_gated = Some(si);
                        break;
                    } else {
                        cur_ref_idx = si;
                    }
                }
            }
            match k_gated {
                Some(kg) => delays.push((tr.name.as_str(), kg as isize - ku as isize)),
                None => missed += 1,
            }
        }
        println!(
            "  thr={:.2} | Static_Distractor_FA={:3}/{} ({:4.1}%) | Active_Entrances={} Missed={} Delays(steps)={:?}",
            thr, fa, all_neg.len(), 100.0 * fa as f32 / all_neg.len() as f32, active, missed, delays
        );
    }

    println!("\nREFLEX_NOVELTY_CALIB_OK total_s={:.1}", t0.elapsed().as_secs_f64());
    Ok(())
}
