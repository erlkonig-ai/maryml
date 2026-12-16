//! Horizon `4c2c4978` + Goal `63ce11db`: Cross-Domain Zero-Shot Transfer of `Real7` UI Grounding
//! Super-Heads (`L11_h01`, `UI_Top6`, fixed strictly on UI screenshots) onto:
//!   Part A: 10 unmodified real historical 8 Dec `KIND_GAZE` Reachy desk photos (read-only from
//!           `self.pile`, `640x360`, horizontal mirror swap `n=20` + `40` absent indoor objects),
//!           testing BOTH Single-Pass Raw (`frankenmodel_reflex` runtime, zero neutral pass) and
//!           Neutral-Subtracted modes, with Sol's `(0.5,0.5)` centre control and Pisib's off-centre
//!           subset (`|u_norm - 0.5| >= 0.08`) beside the exact landed `readout_pass0_visits`.
//!   Part B: Matched bilinear `Fov2x_640->1280` head-to-head against the exact landed
//!           `readout_pass0_visits` (`mary 9ba1725b` / `d83dd911`) on `Real7`.
//!
//! Strictly non-sampling (zero generated tokens, zero new weights, `MiniModel::open_pass0_only`,
//! zero extra FLOPs via landed `AttnVisitMass::per_head_mass`).

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use anybytes::{Bytes, View};
use image::RgbImage;
use mary::model_collection::{open_model_collection, parse_collection_handle, snapshot_model_collection_for};
use mary::models::inkling2_loop::attention_pointer::{
    AttentionPointerConfig, centroid_3x3_local, compute_foveal_crop, crop_and_zoom_rgb8,
    map_foveal_point, neutral_subtract_map, readout_pass0_visits, shift_causal_lag_1,
};
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::{AttnVisitMass, MiniModel};
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use mary::persist::read_model_pile_snapshot_read_only;
use serde::Deserialize;
use triblespace::core::metadata;
use triblespace::core::repo::BlobStoreGet;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
use triblespace::prelude::inlineencodings::{F64, GenId, Handle};
use triblespace::prelude::*;

const KIND_GAZE: Id = id_hex!("F8026BC298568981365790167D946E00");
const HFOV_DEG: f32 = 75.0;
const VFOV_DEG: f32 = 46.0;
const N_HEADS: usize = 48; // L5 (0..16), L11 (16..32), L17 (32..48)

fn pinned_foreign<S: triblespace::core::inline::InlineEncoding>(id: Id) -> Attribute<S> {
    Attribute::<S>::from_fragment_unchecked(triblespace::core::trible::Fragment::rooted(id, TribleSet::new()))
}
mod body_capture {
    use super::*;
    #[allow(non_upper_case_globals)]
    pub static frame: LazyLock<Attribute<Handle<RawBytes>>> =
        LazyLock::new(|| pinned_foreign(id_hex!("FC033C3E4E74105D83E8C44004AD8EB7")));
    #[allow(non_upper_case_globals)]
    pub static note: LazyLock<Attribute<Handle<UTF8String>>> =
        LazyLock::new(|| pinned_foreign(id_hex!("4E12AEBAB07830F8EEEF997957EA27D4")));
}
mod body_gaze {
    use super::*;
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

#[derive(Deserialize)]
struct Manifest { screens: Vec<ScreenSpec> }
#[derive(Deserialize)]
struct ScreenSpec { id: String, file: String, targets: Vec<TargetSpec>, absent: Vec<AbsentSpec> }
#[derive(Deserialize)]
struct TargetSpec { name: String, cat: String, cue: String, bbox: [f32; 4] }
#[derive(Deserialize)]
struct AbsentSpec { name: String, cue: String }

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

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

fn resize_rgb_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * (sh as f32 / dh as f32) - 0.5;
        let y0 = (fy.floor().max(0.0) as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * (sw as f32 / dw as f32) - 0.5;
            let x0 = (fx.floor().max(0.0) as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (fx - x0 as f32).clamp(0.0, 1.0);
            for c in 0..3 {
                let p00 = src[(y0 * sw + x0) * 3 + c] as f32;
                let p10 = src[(y0 * sw + x1) * 3 + c] as f32;
                let p01 = src[(y1 * sw + x0) * 3 + c] as f32;
                let p11 = src[(y1 * sw + x1) * 3 + c] as f32;
                let v = (p00 * (1.0 - wx) + p10 * wx) * (1.0 - wy) + (p01 * (1.0 - wx) + p11 * wx) * wy;
                out[(y * dw + x) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn aspect_resize_bilinear(img: &RgbImage, max_side: usize) -> (Vec<u8>, usize, usize) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let long = w.max(h);
    if long <= max_side {
        return (img.as_raw().clone(), w, h);
    }
    let scale = max_side as f64 / long as f64;
    let nw = ((w as f64 * scale).round() as usize).max(1);
    let nh = ((h as f64 * scale).round() as usize).max(1);
    (resize_rgb_bilinear(img.as_raw(), w, h, nw, nh), nw, nh)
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

fn project_rgb(model: &Arc<MiniModel>, rgb: &[u8], w: usize, h: usize) -> Result<(Vec<f32>, (usize, usize), usize)> {
    let geom = model.vision_geometry()?;
    let toks = preprocess(geom, Raster { width: w, height: h, pixels: Pixels::Rgb8(rgb) }).map_err(|e| anyhow!("{e}"))?;
    let grid = toks.grid;
    let mut projs = model.project_images(std::slice::from_ref(&toks))?;
    Ok((projs.pop().unwrap().values, grid, geom.tile()))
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

fn extract_layer_means(visits: &[AttnVisitMass]) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let (mut l5, mut l11, mut l17) = (None, None, None);
    for v in visits {
        match v.layer {
            5 => l5 = Some(v.mean_head_mass.clone()),
            11 => l11 = Some(v.mean_head_mass.clone()),
            17 => l17 = Some(v.mean_head_mass.clone()),
            _ => {}
        }
    }
    Ok((
        l5.ok_or_else(|| anyhow!("missing L5 visit"))?,
        l11.ok_or_else(|| anyhow!("missing L11 visit"))?,
        l17.ok_or_else(|| anyhow!("missing L17 visit"))?,
    ))
}

fn extract_48_aligned(visits: &[AttnVisitMass], neut: Option<&[AttnVisitMass]>) -> Result<Vec<Vec<f32>>> {
    let mut out = vec![Vec::new(); N_HEADS];
    for (idx, v) in visits.iter().enumerate() {
        let (base, shift) = match v.layer {
            5 => (0, true),
            11 => (16, true),
            17 => (32, false),
            _ => continue,
        };
        for h in 0..16 {
            let m = if let Some(ns) = neut {
                neutral_subtract_map(&v.per_head_mass[h], &ns[idx].per_head_mass[h])?
            } else {
                v.per_head_mass[h].clone()
            };
            out[base + h] = if shift { shift_causal_lag_1(&m) } else { m };
        }
    }
    Ok(out)
}

fn head_name(idx: usize) -> String {
    let (ly, h) = match idx / 16 { 0 => (5, idx % 16), 1 => (11, idx % 16), _ => (17, idx % 16) };
    format!("L{ly:02}_h{h:02}")
}

#[derive(Clone, Copy)]
enum MapRule {
    LandedComp25_50_25,
    L05Mean,
    L11Mean,
    Single(usize),
    Subset(&'static [usize]),
}

impl MapRule {
    fn build(&self, heads48: &[Vec<f32>]) -> Vec<f32> {
        let n = heads48[0].len();
        let mut out = vec![0.0f32; n];
        match *self {
            MapRule::LandedComp25_50_25 => {
                for h in 0..16 { for i in 0..n { out[i] += (0.25 / 16.0) * heads48[h][i]; } }
                for h in 16..32 { for i in 0..n { out[i] += (0.50 / 16.0) * heads48[h][i]; } }
                for h in 32..48 { for i in 0..n { out[i] += (0.25 / 16.0) * heads48[h][i]; } }
            }
            MapRule::L05Mean => {
                for h in 0..16 { for i in 0..n { out[i] += (1.0 / 16.0) * heads48[h][i]; } }
            }
            MapRule::L11Mean => {
                for h in 16..32 { for i in 0..n { out[i] += (1.0 / 16.0) * heads48[h][i]; } }
            }
            MapRule::Single(h) => out.copy_from_slice(&heads48[h]),
            MapRule::Subset(hs) => {
                let inv = 1.0 / hs.len() as f32;
                for &h in hs { for i in 0..n { out[i] += heads48[h][i] * inv; } }
            }
        }
        out
    }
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

fn auroc_and_fa90(pos: &[f32], neg: &[f32]) -> (f32, f32) {
    if pos.is_empty() || neg.is_empty() { return (0.5, 1.0); }
    let mut wins = 0.0f64;
    for &p in pos { for &n in neg { if p > n { wins += 1.0; } else if p == n { wins += 0.5; } } }
    let auc = (wins / (pos.len() as f64 * neg.len() as f64)) as f32;
    let mut sp = pos.to_vec();
    sp.sort_by(|a, b| a.total_cmp(b));
    let thr90 = sp[((sp.len() as f32 * 0.10).floor() as usize).min(sp.len() - 1)];
    let fa90 = neg.iter().filter(|&&x| x >= thr90).count() as f32 / neg.len() as f32;
    (auc, fa90)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").unwrap_or_else(|| "/home/liora/.local/share/triblespace/custody/self.pile".into()));
    let manifest_path = PathBuf::from(arg(&args, "--manifest").unwrap_or_else(|| "/home/liora/lanes/ui-real-app-eval-20261215/manifest.json".into()));
    let model_col = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let body_col = arg(&args, "--body-collection").unwrap_or_else(|| "blake3:7e4125dea3f76494d05dc3df7b99a8c060a1ed6bf46967272984059e585a6a80".into());
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

    // 1. Read historical 8 Dec KIND_GAZE desk photos read-only from self.pile BEFORE loading model
    let store = read_model_pile_snapshot_read_only(&pile)?;
    let b_opened = open_model_collection(&store, parse_collection_handle(&body_col)?)?;
    let b_snap = snapshot_model_collection_for(&store, b_opened)?;
    let facts = b_snap.facts();
    let mut frame_cache: HashMap<Id, (usize, usize, Arc<Vec<u8>>, String)> = HashMap::new();
    let mut decode_cap = |cap_id: Id| -> Option<(usize, usize, Arc<Vec<u8>>, String)> {
        if let Some(hit) = frame_cache.get(&cap_id) { return Some(hit.clone()); }
        let fh = find!((h: Inline<Handle<RawBytes>>), pattern!(facts, [{ cap_id @ body_capture::frame: ?h }])).next()?.0;
        let raw: Bytes = store.get::<Bytes, RawBytes>(fh).ok()?;
        let img = match image::load_from_memory(raw.as_ref()) {
            Ok(i) => i.to_rgb8(),
            Err(e) => {
                eprintln!("WARN decode_cap {:x} ({} bytes): {e}", cap_id, raw.len());
                return None;
            }
        };
        let (w, h) = (img.width() as usize, img.height() as usize);
        let rgb = Arc::new(img.into_raw());
        let note = find!((nh: Inline<Handle<UTF8String>>), pattern!(facts, [{ cap_id @ body_capture::note: ?nh }]))
            .next()
            .and_then(|(nh,)| store.get::<View<str>, UTF8String>(nh).ok())
            .map(|v| v.to_string())
            .unwrap_or_default();
        let e = (w, h, rgb, note);
        frame_cache.insert(cap_id, e.clone());
        Some(e)
    };
    let mut gaze_rows: Vec<(Id, Id, f64, f64)> = find!(
        (g: Id, aim: Id, u: f64, v: f64),
        pattern!(facts, [{ ?g @ metadata::tag: &KIND_GAZE, body_gaze::aimed_in: ?aim, body_gaze::u: ?u, body_gaze::v: ?v }])
    ).collect();
    gaze_rows.sort_by_key(|r| format!("{:x}", r.0));
    let mut real_photos = Vec::new();
    let mut seen = HashSet::new();
    for (g_id, aim_id, u, v) in &gaze_rows {
        if !seen.insert(*aim_id) { continue; }
        let Some((w, h, rgb, note)) = decode_cap(*aim_id) else { continue; };
        let Some((obj_key, phrase)) = normalize_desk_object(&note) else { continue; };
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
    ensure!(real_photos.len() >= 6, "expected >=6 desk photos");
    drop(b_snap);
    drop(b_opened);
    let model_handle = parse_collection_handle(&model_col)?;
    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_from_store(store, model_handle, root)?);
    println!("LOADED_PASS0_AND_DESK_PHOTOS n_desk={} ms={:.1}", real_photos.len(), t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    // Fixed UI-selected head sets from Real7 (`dffc80d7`, ZERO desk photos seen!):
    // L11_h01 = 17, L11_h00 = 16, L11_h07 = 23, L11_h02 = 18, L05_h13 = 13, L17_h03 = 35
    static UI_TOP2: [usize; 2] = [17, 16];
    static UI_TOP6: [usize; 6] = [17, 16, 23, 18, 13, 35];
    static UI_ABS_TOP4: [usize; 4] = [16, 14, 13, 42]; // L11_h00, L05_h14, L05_h13, L17_h10

    // =========================================================================
    // PART A: ZERO-SHOT CROSS-DOMAIN TRANSFER (UI Heads -> 10 Real Reachy Desk Photos @ 640x360)
    // =========================================================================
    let (dw, dh) = (640usize, 360usize);
    let absent_cues = ["red fire extinguisher", "yellow banana", "bicycle helmet", "green watering can"];
    struct DeskEval {
        rp_idx: usize,
        grid: (usize, usize),
        tile_px: usize,
        vo: Vec<AttnVisitMass>,
        vf: Vec<AttnVisitMass>,
        neut_o: Vec<AttnVisitMass>,
        neut_f: Vec<AttnVisitMass>,
        va_list: Vec<Vec<AttnVisitMass>>,
        orig_raw48: Vec<Vec<f32>>,
        flip_raw48: Vec<Vec<f32>>,
        abs_raw48: Vec<Vec<Vec<f32>>>,
        orig_sub48: Vec<Vec<f32>>,
        flip_sub48: Vec<Vec<f32>>,
        abs_sub48: Vec<Vec<Vec<f32>>>,
    }
    let mut desk_evals = Vec::new();
    for (idx, rp) in real_photos.iter().enumerate() {
        let rgb_o = resize_rgb_bilinear(&rp.rgb_full, rp.w, rp.h, dw, dh);
        let rgb_f = mirror_rgb_h(&rgb_o, dw, dh);
        let (fo, grid, tile_px) = project_rgb(&model, &rgb_o, dw, dh)?;
        let (ff, _, _) = project_rgb(&model, &rgb_f, dw, dh)?;
        let n_tok = grid.0 * grid.1;
        let neut_o = run_pass0_visits(&model, &fo, n_tok, "Describe this room.")?;
        let neut_f = run_pass0_visits(&model, &ff, n_tok, "Describe this room.")?;
        let p_pos = format!("Locate the {} in this room.", rp.phrase);
        let vo = run_pass0_visits(&model, &fo, n_tok, &p_pos)?;
        let vf = run_pass0_visits(&model, &ff, n_tok, &p_pos)?;
        let orig_raw48 = extract_48_aligned(&vo, None)?;
        let flip_raw48 = extract_48_aligned(&vf, None)?;
        let orig_sub48 = extract_48_aligned(&vo, Some(&neut_o))?;
        let flip_sub48 = extract_48_aligned(&vf, Some(&neut_f))?;
        let mut va_list = Vec::new();
        let mut abs_raw48 = Vec::new();
        let mut abs_sub48 = Vec::new();
        for ac in &absent_cues {
            let va = run_pass0_visits(&model, &fo, n_tok, &format!("Locate the {ac} in this room."))?;
            abs_raw48.push(extract_48_aligned(&va, None)?);
            abs_sub48.push(extract_48_aligned(&va, Some(&neut_o))?);
            va_list.push(va);
        }
        desk_evals.push(DeskEval {
            rp_idx: idx, grid, tile_px, vo, vf, neut_o, neut_f, va_list,
            orig_raw48, flip_raw48, abs_raw48, orig_sub48, flip_sub48, abs_sub48,
        });
    }

    let n_evals = real_photos.len() * 2;
    let n_p = real_photos.len();
    let off_mask: Vec<bool> = real_photos.iter().map(|rp| (rp.u_norm - 0.5).abs() >= 0.08).collect();
    let n_off = off_mask.iter().filter(|&&b| b).count();

    println!("\n==========================================================================================================");
    println!("PART A: ZERO-SHOT CROSS-DOMAIN TRANSFER (UI Heads -> {n_p} Real 8 Dec KIND_GAZE Reachy Desk Photos @ 640x360; off-centre |u-0.5|>=0.08: {n_off}/{n_p}, pos={n_p} vs neg={})", n_p * 4);
    println!("==========================================================================================================");

    // Helper scoring any (uo, vo, pko, uf, vf, abs_pks) closure identically across controls, exact landed readout, and head rules
    let score_desk = |preds: &[(f32, f32, f32, f32, f32, Vec<f32>)]| -> (usize, usize, usize, usize, f32, f32, f32, f32, f32, f32) {
        let (mut lr_ok, mut qd_ok, mut mir_2w, mut mir_2w_off) = (0, 0, 0, 0);
        let (mut sym_errs, mut degs, mut degs_off, mut pos_pks, mut neg_pks) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (idx, &(uo, vo, pko, uf, vf, ref apks)) in preds.iter().enumerate() {
            let rp = &real_photos[idx];
            let ok_o = (uo < 0.5) == (rp.u_norm < 0.5);
            let ok_f = (uf < 0.5) == ((1.0 - rp.u_norm) < 0.5);
            if ok_o { lr_ok += 1; }
            if ok_f { lr_ok += 1; }
            if ok_o && ((vo < 0.5) == (rp.v_norm < 0.5)) { qd_ok += 1; }
            if ok_f && ((vf < 0.5) == (rp.v_norm < 0.5)) { qd_ok += 1; }
            if ok_o && ok_f {
                mir_2w += 1;
                if off_mask[idx] { mir_2w_off += 1; }
            }
            sym_errs.push((uo + uf - 1.0).abs());
            let do_deg = (((uo - rp.u_norm) * HFOV_DEG).powi(2) + ((vo - rp.v_norm) * VFOV_DEG).powi(2)).sqrt();
            let df_deg = (((uf - (1.0 - rp.u_norm)) * HFOV_DEG).powi(2) + ((vf - rp.v_norm) * VFOV_DEG).powi(2)).sqrt();
            degs.push(do_deg);
            degs.push(df_deg);
            if off_mask[idx] {
                degs_off.push(do_deg);
                degs_off.push(df_deg);
            }
            pos_pks.push(pko);
            neg_pks.extend_from_slice(apks);
        }
        let mean_sym = sym_errs.iter().sum::<f32>() / sym_errs.len() as f32;
        let mean_deg = degs.iter().sum::<f32>() / degs.len() as f32;
        let med_deg = median(degs);
        let med_deg_off = median(degs_off);
        let (auc, fa90) = auroc_and_fa90(&pos_pks, &neg_pks);
        (lr_ok, qd_ok, mir_2w, mir_2w_off, mean_sym, mean_deg, med_deg, med_deg_off, auc, fa90)
    };

    // Exact centre-only mirror control (Sol d05d07e2 + Pisib 4c2e528d) evaluated through the exact same scorer!
    {
        let cpreds: Vec<_> = (0..n_p).map(|_| (0.5f32, 0.5f32, 0.0f32, 0.5f32, 0.5f32, vec![0.0f32; 4])).collect();
        let (lr, qd, m2, m2o, sym, dmn, dmd, dmdo, auc, fa90) = score_desk(&cpreds);
        println!(
            "  {:<28} | LR={:2}/{n_evals} ({:5.1}%) Qd={:2}/{n_evals} Mir2W={:2}/{n_p} Off={:2}/{n_off} | Sym={:.3} DegMn={:4.1} DegMd={:4.1} OffMd={:4.1} | AbsAUC={:.4} FA@90R={:5.1}%",
            "CenterCtrl(0.5,0.5) [S+P]", lr, 100.0 * lr as f32 / n_evals as f32, qd, m2, m2o, sym, dmn, dmd, dmdo, auc, 100.0 * fa90
        );
    }

    for (mode_lbl, use_neut) in [
        ("MODE 1: SINGLE-PASS RAW (exact frankenmodel_reflex runtime, 0 neutral pass, gaze_default=0.25)", false),
        ("MODE 2: NEUTRAL-SUBTRACTED (same cue-minus-neutral Pass-0 as UI, gaze_default=0.25)", true),
    ] {
        println!("\n  --- {mode_lbl} ---");
        let cfg = AttentionPointerConfig::gaze_default();
        // Exact landed readout_pass0_visits baseline
        {
            let mut preds = Vec::with_capacity(n_p);
            for de in &desk_evals {
                let (o5, o11, o17) = extract_layer_means(&de.vo)?;
                let (f5, f11, f17) = extract_layer_means(&de.vf)?;
                let (no5, no11, no17) = extract_layer_means(&de.neut_o)?;
                let (nf5, nf11, nf17) = extract_layer_means(&de.neut_f)?;
                let n_o = if use_neut { Some((no5.as_slice(), no11.as_slice(), no17.as_slice())) } else { None };
                let n_f = if use_neut { Some((nf5.as_slice(), nf11.as_slice(), nf17.as_slice())) } else { None };
                let po = readout_pass0_visits(&o5, &o11, &o17, n_o, de.grid, Some((dw, dh, de.tile_px)), cfg)?;
                let pf = readout_pass0_visits(&f5, &f11, &f17, n_f, de.grid, Some((dw, dh, de.tile_px)), cfg)?;
                let mut apks = Vec::new();
                for va in &de.va_list {
                    let (a5, a11, a17) = extract_layer_means(va)?;
                    let pa = readout_pass0_visits(&a5, &a11, &a17, n_o, de.grid, Some((dw, dh, de.tile_px)), cfg)?;
                    apks.push(pa.peak_p0_mass);
                }
                preds.push((po.u, po.v, po.peak_p0_mass, pf.u, pf.v, apks));
            }
            let (lr, qd, m2, m2o, sym, dmn, dmd, dmdo, auc, fa90) = score_desk(&preds);
            println!(
                "  {:<28} | LR={:2}/{n_evals} ({:5.1}%) Qd={:2}/{n_evals} Mir2W={:2}/{n_p} Off={:2}/{n_off} | Sym={:.3} DegMn={:4.1} DegMd={:4.1} OffMd={:4.1} | AbsAUC={:.4} FA@90R={:5.1}%",
                "EXACT_LANDED readout_pass0", lr, 100.0 * lr as f32 / n_evals as f32, qd, m2, m2o, sym, dmn, dmd, dmdo, auc, 100.0 * fa90
            );
        }

        let eval_rule = |rule: MapRule| -> (usize, usize, usize, usize, f32, f32, f32, f32, f32, f32) {
            let mut preds = Vec::with_capacity(n_p);
            for de in &desk_evals {
                let (oh, fh, ah_list) = if use_neut {
                    (&de.orig_sub48, &de.flip_sub48, &de.abs_sub48)
                } else {
                    (&de.orig_raw48, &de.flip_raw48, &de.abs_raw48)
                };
                let mo = rule.build(oh);
                let mf = rule.build(fh);
                let (uo, vo, pko, _) = centroid_3x3_local(&mo, de.grid, Some((dw, dh, de.tile_px)), cfg.centroid_rel_threshold).unwrap();
                let (uf, vf, _, _) = centroid_3x3_local(&mf, de.grid, Some((dw, dh, de.tile_px)), cfg.centroid_rel_threshold).unwrap();
                let apks: Vec<f32> = ah_list.iter().map(|ah| {
                    let ma = rule.build(ah);
                    ma.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                }).collect();
                preds.push((uo, vo, pko, uf, vf, apks));
            }
            score_desk(&preds)
        };

        for (lbl, rule) in [
            ("L05_mean(16) [Abs]", MapRule::L05Mean),
            ("L11_mean(16)", MapRule::L11Mean),
            ("ZERO-SHOT L11_h01 (UI#1)", MapRule::Single(17)),
            ("ZERO-SHOT UI_Top2", MapRule::Subset(&UI_TOP2)),
            ("ZERO-SHOT UI_Top6", MapRule::Subset(&UI_TOP6)),
            ("ZERO-SHOT UI_AbsTop4", MapRule::Subset(&UI_ABS_TOP4)),
        ] {
            let (lr, qd, m2, m2o, sym, dmn, dmd, dmdo, auc, fa90) = eval_rule(rule);
            println!(
                "  {:<28} | LR={:2}/{n_evals} ({:5.1}%) Qd={:2}/{n_evals} Mir2W={:2}/{n_p} Off={:2}/{n_off} | Sym={:.3} DegMn={:4.1} DegMd={:4.1} OffMd={:4.1} | AbsAUC={:.4} FA@90R={:5.1}%",
                lbl, lr, 100.0 * lr as f32 / n_evals as f32, qd, m2, m2o, sym, dmn, dmd, dmdo, auc, 100.0 * fa90
            );
        }

        // Rank all 48 individual heads directly on Real Desk Photos
        let mut desk_single: Vec<(usize, usize, usize, f32, f32, f32)> = (0..N_HEADS)
            .map(|h| {
                let (lr, _, _, m2o, _, dmn, dmd, _, auc, _) = eval_rule(MapRule::Single(h));
                (h, lr, m2o, dmd, dmn, auc)
            })
            .collect();
        desk_single.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.3.total_cmp(&b.3)));
        println!("    Top-8 Single Heads on Real 3D Desk ({})", if use_neut { "NeutralSub" } else { "SinglePassRaw" });
        for &(h, lr, m2o, dmd, dmn, auc) in desk_single.iter().take(8) {
            println!("      {} | LR={:2}/{n_evals} ({:5.1}%) OffMir={:2}/{n_off} DegMd={:4.1} DegMn={:4.1} | AbsAUC={:.4}", head_name(h), lr, 100.0 * lr as f32 / n_evals as f32, m2o, dmd, dmn, auc);
        }
    }

    // =========================================================================
    // PART B: MATCHED BILINEAR Fov2x_640->1280 HEAD-TO-HEAD ON Real7
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("PART B: MATCHED BILINEAR Fov2x_640->1280 HEAD-TO-HEAD ON Real7 (exact landed readout_pass0_visits + bilinear crop)");
    println!("==========================================================================================================");
    let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;
    let base_dir = manifest_path.parent().unwrap().to_path_buf();
    let ui_cfg = AttentionPointerConfig::ui_default();

    // Arm 0 = Exact landed readout_pass0_visits, Arm 1 = Single L11_h01, Arm 2 = UI_Top6
    let arm_labels = ["EXACT_LANDED_readout", "Single_L11_h01", "UI_Top6"];
    let mut s1_hits = [0usize; 3];
    let mut s2_hits = [0usize; 3];
    let mut s2_cov = [0usize; 3];
    let mut s1_ctrs: [Vec<f32>; 3] = Default::default();
    let mut s2_ctrs: [Vec<f32>; 3] = Default::default();
    let mut per_scr_s2 = [[0usize; 7]; 3];

    let eval_arm_point = |ai: usize, visits: &[AttnVisitMass], neut: &[AttnVisitMass], grid: (usize, usize), img_sz: (usize, usize, usize)| -> Result<(f32, f32)> {
        if ai == 0 {
            let (l5, l11, l17) = extract_layer_means(visits)?;
            let (n5, n11, n17) = extract_layer_means(neut)?;
            let pt = readout_pass0_visits(&l5, &l11, &l17, Some((&n5, &n11, &n17)), grid, Some(img_sz), ui_cfg)?;
            Ok((pt.u, pt.v))
        } else {
            let h48 = extract_48_aligned(visits, Some(neut))?;
            let m = if ai == 1 { MapRule::Single(17).build(&h48) } else { MapRule::Subset(&UI_TOP6).build(&h48) };
            let (u, v, _, _) = centroid_3x3_local(&m, grid, Some(img_sz), ui_cfg.centroid_rel_threshold)?;
            Ok((u, v))
        }
    };

    for (si, scr) in manifest.screens.iter().enumerate() {
        let orig = image::open(base_dir.join(&scr.file))?.to_rgb8();
        let (ow, oh) = (orig.width() as usize, orig.height() as usize);
        let (rgb1280, w1, h1) = aspect_resize_bilinear(&orig, 1280);
        let (f1, g1, t1) = project_rgb(&model, &rgb1280, w1, h1)?;
        let n1 = g1.0 * g1.1;
        let neut1 = run_pass0_visits(&model, &f1, n1, "Describe this screen.")?;

        for tgt in &scr.targets {
            let prompt = format!("Locate {} on this screen.", tgt.cue);
            let v1 = run_pass0_visits(&model, &f1, n1, &prompt)?;
            let cx_t = 0.5 * (tgt.bbox[0] + tgt.bbox[2]);
            let cy_t = 0.5 * (tgt.bbox[1] + tgt.bbox[3]);

            for ai in 0..3 {
                let (u1, v1_c) = eval_arm_point(ai, &v1, &neut1, g1, (w1, h1, t1))?;
                let (px1, py1) = (u1 * ow as f32, v1_c * oh as f32);
                if edge_dist(px1, py1, tgt.bbox) == 0.0 { s1_hits[ai] += 1; }
                s1_ctrs[ai].push(((px1 - cx_t).powi(2) + (py1 - cy_t).powi(2)).sqrt());

                // Exact landed bilinear Fov2x_640->1280 crop around this arm's Stage-1 peak!
                let crop = compute_foveal_crop(ow, oh, u1, v1_c, 640, 360)?;
                if cx_t >= crop.x0 as f32 && cx_t <= (crop.x0 + crop.width) as f32 && cy_t >= crop.y0 as f32 && cy_t <= (crop.y0 + crop.height) as f32 {
                    s2_cov[ai] += 1;
                }
                let zoomed = crop_and_zoom_rgb8(orig.as_raw(), ow, oh, crop, 1280, 720)?;
                let (f2, g2, t2) = project_rgb(&model, &zoomed, 1280, 720)?;
                let n2 = g2.0 * g2.1;
                let neut2 = run_pass0_visits(&model, &f2, n2, "Describe this screen.")?;
                let v2 = run_pass0_visits(&model, &f2, n2, &prompt)?;
                let (u2_l, v2_l) = eval_arm_point(ai, &v2, &neut2, g2, (1280, 720, t2))?;
                let (u2, v2_g) = map_foveal_point(crop, ow, oh, u2_l, v2_l)?;
                let (px2, py2) = (u2 * ow as f32, v2_g * oh as f32);
                if edge_dist(px2, py2, tgt.bbox) == 0.0 {
                    s2_hits[ai] += 1;
                    per_scr_s2[ai][si] += 1;
                }
                s2_ctrs[ai].push(((px2 - cx_t).powi(2) + (py2 - cy_t).powi(2)).sqrt());
            }
        }
    }

    for ai in 0..3 {
        let lbl = arm_labels[ai];
        let deltas: Vec<String> = (0..7).map(|si| format!("s{}:{:+}", si, per_scr_s2[ai][si] as isize - per_scr_s2[0][si] as isize)).collect();
        println!(
            "  {:<22} | Stage1(1280): {:2}/75 ({:5.1}%) Med={:4.1}px | Fov2x(640->1280 bil): {:2}/75 ({:5.1}%) cov={:2}/75 hit|cov={:5.1}% Med={:4.1}px | ΔvsLanded: {}",
            lbl,
            s1_hits[ai], 100.0 * s1_hits[ai] as f32 / 75.0, median(s1_ctrs[ai].clone()),
            s2_hits[ai], 100.0 * s2_hits[ai] as f32 / 75.0,
            s2_cov[ai], 100.0 * s2_hits[ai] as f32 / s2_cov[ai].max(1) as f32,
            median(s2_ctrs[ai].clone()),
            deltas.join(" "),
        );
    }

    println!("\nUI_DESK_SUPERHEAD_TRANSFER_OK");
    Ok(())
}
