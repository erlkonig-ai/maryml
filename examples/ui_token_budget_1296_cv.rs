//! Goal `63ce11db`: Hard-Budget Constant-Token Single-Pass Pass-0 (`grid.0 * grid.1 <= 1,296`,
//! `~1920x1080` for 16:9, scaled directly from native PNG rasters with zero `1280` pre-downscale)
//! 10-fold grouped out-of-sample CV presence calibration + Pisib's (`8346158f`) zero-refit
//! `peak * (n_tok / 576)^p` check against frozen `1280` cutoffs + full per-target paired
//! peak-vs-centroid rows (Astra `73cca118`, `b3372a5a`; Sol `7e5d7e38`, `8e798bce`).
//!
//! Strictly `MiniModel::open_pass0_only`, zero extra weights, zero sampled tokens.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attention_pointer::{
    AttentionPointerConfig, DEFAULT_DUAL_PRESENCE_L5, DEFAULT_DUAL_PRESENCE_L11_H01,
    FovealCropRect, crop_and_zoom_rgb8, readout_pass0_visits_with_head,
};
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::{AttnVisitMass, MiniModel};
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use serde::Deserialize;
use triblespace::prelude::Id;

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

#[derive(Deserialize)]
struct MenuScreen {
    name: String,
    png: String,
    targets: Vec<V2Target>,
    absents: Vec<V2Absent>,
}

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

/// Sol (`8e798bce`) hard-budget aspect-preserving scaler: maximizes scale over integer row counts
/// `r` with `c = target_tokens / r` so `ceil(h/tile) * ceil(w/tile) <= target_tokens` strictly!
fn target_dims_hard_budget(
    orig_w: usize,
    orig_h: usize,
    tile_px: usize,
    target_tokens: usize,
) -> (usize, usize) {
    let mut best_scale = 0.0f64;
    let mut best_dims = (tile_px, tile_px);
    for r in 1..=target_tokens {
        let c = target_tokens / r;
        if c == 0 {
            continue;
        }
        let max_h = (r * tile_px) as f64;
        let max_w = (c * tile_px) as f64;
        let s = (max_w / orig_w as f64).min(max_h / orig_h as f64).min(2.0);
        if s > best_scale {
            let w = ((orig_w as f64 * s).floor() as usize).clamp(1, c * tile_px);
            let h = ((orig_h as f64 * s).floor() as usize).clamp(1, r * tile_px);
            if w.div_ceil(tile_px) * h.div_ceil(tile_px) <= target_tokens {
                best_scale = s;
                best_dims = (w, h);
            }
        }
    }
    best_dims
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

fn split_maps(visits: &[AttnVisitMass], n_tok: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    let mut l5 = None;
    let mut l11 = None;
    let mut h01 = None;
    let mut l17 = None;
    for v in visits {
        ensure!(v.mean_head_mass.len() == n_tok);
        match v.layer {
            5 => l5 = Some(v.mean_head_mass.clone()),
            11 => {
                l11 = Some(v.mean_head_mass.clone());
                h01 = Some(v.per_head_mass.get(1).ok_or_else(|| anyhow!("missing L11_h01"))?.clone());
            }
            17 => l17 = Some(v.mean_head_mass.clone()),
            _ => {}
        }
    }
    Ok((
        l5.ok_or_else(|| anyhow!("missing L5"))?,
        l11.ok_or_else(|| anyhow!("missing L11"))?,
        h01.ok_or_else(|| anyhow!("missing L11_h01"))?,
        l17.ok_or_else(|| anyhow!("missing L17"))?,
    ))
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
enum MissKind {
    Hit,
    WrongAdj,
    WrongFar,
    Gap,
    Out,
}

fn fmt_mk(m: MissKind) -> &'static str {
    match m {
        MissKind::Hit => "HIT",
        MissKind::WrongAdj => "WAdj",
        MissKind::WrongFar => "WFar",
        MissKind::Gap => "Gap",
        MissKind::Out => "Out",
    }
}

/// Checks sibling boxes on ALL suites (including `Real7`, per Sol `7e5d7e38` & Astra `d32a745d`).
fn classify_pt(px: f32, py: f32, slot: usize, all_btns: &[[f32; 4]], is_strip: bool) -> MissKind {
    if inside_bbox(px, py, all_btns[slot]) {
        return MissKind::Hit;
    }
    for (s, &b) in all_btns.iter().enumerate() {
        if s != slot && inside_bbox(px, py, b) {
            return if is_strip && s.abs_diff(slot) == 1 {
                MissKind::WrongAdj
            } else {
                MissKind::WrongFar
            };
        }
    }
    if is_strip {
        let xmin = all_btns.iter().map(|b| b[0]).fold(f32::INFINITY, f32::min);
        let xmax = all_btns.iter().map(|b| b[2]).fold(f32::NEG_INFINITY, f32::max);
        let ymin = all_btns.iter().map(|b| b[1]).fold(f32::INFINITY, f32::min);
        let ymax = all_btns.iter().map(|b| b[3]).fold(f32::NEG_INFINITY, f32::max);
        if px >= xmin && px <= xmax && py >= ymin && py <= ymax {
            return MissKind::Gap;
        }
    }
    MissKind::Out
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
enum Fam {
    Real7,
    Toolbar8,
    Packed8,
    MenuBar2,
}

#[derive(Clone)]
struct PosRow {
    fam: Fam,
    fold: usize,
    screen: String,
    key: String,
    n_tok: usize,
    px: f32,
    py: f32,
    pk_px: f32,
    pk_py: f32,
    ctr: f32,
    mk: MissKind,
    pk_hit: bool,
    l5: f32,
    h01: f32,
    q_ms: f32,
}

#[derive(Clone)]
struct NegRow {
    fam: Fam,
    fold: usize,
    screen: String,
    key: String,
    n_tok: usize,
    l5: f32,
    h01: f32,
}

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

fn fit_dual_thr(train_pos: &[&PosRow], train_neg: &[&NegRow], max_fa: usize) -> (f32, f32) {
    let mut l5_c: Vec<f32> = train_neg.iter().map(|r| r.l5).chain(train_pos.iter().map(|r| r.l5)).collect();
    let mut h_c: Vec<f32> = train_neg.iter().map(|r| r.h01).chain(train_pos.iter().map(|r| r.h01)).collect();
    l5_c.push(1.0);
    h_c.push(1.0);
    l5_c.sort_by(|a, b| a.total_cmp(b));
    l5_c.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
    h_c.sort_by(|a, b| a.total_cmp(b));
    h_c.dedup_by(|a, b| (*a - *b).abs() < 1e-4);

    let mut best = (1.0f32, 1.0f32);
    let mut best_ghit = 0usize;
    let mut best_fa = usize::MAX;
    for &c5 in &l5_c {
        let t5 = c5 + 1e-6;
        for &ch in &h_c {
            let th = ch + 1e-6;
            let fa = train_neg.iter().filter(|r| r.l5 >= t5 || r.h01 >= th).count();
            if fa <= max_fa {
                let ghit = train_pos
                    .iter()
                    .filter(|r| r.mk == MissKind::Hit && (r.l5 >= t5 || r.h01 >= th))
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

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("MARY_PILE").ok()).ok_or_else(|| anyhow!("pass --pile"))?);
    let real7_path = PathBuf::from(arg(&args, "--real7-manifest").ok_or_else(|| anyhow!("pass --real7-manifest"))?);
    let v2_path = PathBuf::from(arg(&args, "--v2-manifest").ok_or_else(|| anyhow!("pass --v2-manifest"))?);
    let menu_path = PathBuf::from(arg(&args, "--menubar-manifest").ok_or_else(|| anyhow!("pass --menubar-manifest"))?);
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    let geom = model.vision_geometry()?;
    let tile_px = geom.tile();
    println!("MINI_PASS0_OPENED ms={:.1} tile_px={tile_px}", t0.elapsed().as_secs_f64() * 1e3);

    let neutral = "Describe this screen.";
    let cfg_cent = AttentionPointerConfig::ui_default();
    let cfg_peak = AttentionPointerConfig { centroid_rel_threshold: 1.0, ..AttentionPointerConfig::ui_default() };
    let target_tokens = 1296usize;

    let mut pos_rows: Vec<PosRow> = Vec::new();
    let mut neg_rows: Vec<NegRow> = Vec::new();
    let mut resize_ms_fam: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut base_incl_ms_fam: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut fresh_1q_ms_fam: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    println!("\n--- Screen Grid Allocations (Hard Budget <= {target_tokens} tokens, Direct Native Pixels) ---");
    let mut run_screen = |fam: Fam, fold: usize, screen_name: &str, png_path: &PathBuf, is_strip: bool, all_btns: &[[f32; 4]], pos_items: &[(String, String)], neg_items: &[(String, String)]| -> Result<()> {
        let orig = image::open(png_path)?.to_rgb8();
        let (ow, oh) = orig.dimensions();
        let (rw, rh) = target_dims_hard_budget(ow as usize, oh as usize, tile_px, target_tokens);
        let full_crop = FovealCropRect { x0: 0, y0: 0, width: ow as usize, height: oh as usize };

        // True end-to-end fresh-screen timer starts BEFORE resize (Sol 7e5d7e38, 8e798bce)!
        let t_fresh = Instant::now();
        let scaled = if rw == ow as usize && rh == oh as usize {
            orig.into_raw()
        } else {
            crop_and_zoom_rgb8(orig.as_raw(), ow as usize, oh as usize, full_crop, rw, rh)?
        };
        let r_ms = t_fresh.elapsed().as_secs_f32() * 1e3;

        let toks = preprocess(geom, Raster { width: rw, height: rh, pixels: Pixels::Rgb8(&scaled) })
            .map_err(|e| anyhow!("{e}"))?;
        let grid = toks.grid;
        let n_tok = grid.0 * grid.1;
        ensure!(n_tok <= target_tokens, "screen {screen_name} exceeded hard budget: {n_tok} > {target_tokens}");
        let mut projs = model.project_images(std::slice::from_ref(&toks))?;
        let feats = projs.pop().ok_or_else(|| anyhow!("empty proj"))?.values;
        let neut_v = run_pass0_visits(&model, &feats, n_tok, neutral)?;
        let (n5, n11, nh01, n17) = split_maps(&neut_v, n_tok)?;
        let b_incl_ms = t_fresh.elapsed().as_secs_f32() * 1e3;

        let fi = match fam { Fam::Real7 => 0, Fam::Toolbar8 => 1, Fam::Packed8 => 2, Fam::MenuBar2 => 3 };
        resize_ms_fam[fi].push(r_ms);
        base_incl_ms_fam[fi].push(b_incl_ms);
        println!("  GRID {:<10} {:<24} orig={}x{} -> scaled={}x{} grid={:?} tok={n_tok} resize={r_ms:.1}ms base_incl={b_incl_ms:.1}ms", format!("{fam:?}"), screen_name, ow, oh, rw, rh, grid);

        for (slot, (key, prompt)) in pos_items.iter().enumerate() {
            let tq = Instant::now();
            let visits = run_pass0_visits(&model, &feats, n_tok, prompt)?;
            let (m5, m11, mh01, m17) = split_maps(&visits, n_tok)?;
            // Strict paired comparison on ONE single set of maps (Astra 73cca118)!
            let pt = readout_pass0_visits_with_head(
                &m5, &m11, &m17, Some(&mh01),
                Some((&n5, &n11, &n17)), Some(&nh01),
                grid, Some((rw, rh, tile_px)), cfg_cent,
            )?;
            let q_ms = tq.elapsed().as_secs_f32() * 1e3;
            if slot == 0 {
                fresh_1q_ms_fam[fi].push(t_fresh.elapsed().as_secs_f32() * 1e3);
            }
            let pk = readout_pass0_visits_with_head(
                &m5, &m11, &m17, Some(&mh01),
                Some((&n5, &n11, &n17)), Some(&nh01),
                grid, Some((rw, rh, tile_px)), cfg_peak,
            )?;
            let px = pt.u * ow as f32;
            let py = pt.v * oh as f32;
            let pk_px = pk.u * ow as f32;
            let pk_py = pk.v * oh as f32;
            pos_rows.push(PosRow {
                fam,
                fold,
                screen: screen_name.to_string(),
                key: key.clone(),
                n_tok,
                px,
                py,
                pk_px,
                pk_py,
                ctr: ctr_dist(px, py, all_btns[slot]),
                mk: classify_pt(px, py, slot, all_btns, is_strip),
                pk_hit: inside_bbox(pk_px, pk_py, all_btns[slot]),
                l5: pt.peak_l5_mass,
                h01: pt.peak_l11_h01_mass,
                q_ms,
            });
        }
        for (key, prompt) in neg_items {
            let visits = run_pass0_visits(&model, &feats, n_tok, prompt)?;
            let (m5, m11, mh01, m17) = split_maps(&visits, n_tok)?;
            let pt = readout_pass0_visits_with_head(
                &m5, &m11, &m17, Some(&mh01),
                Some((&n5, &n11, &n17)), Some(&nh01),
                grid, Some((rw, rh, tile_px)), cfg_cent,
            )?;
            neg_rows.push(NegRow {
                fam,
                fold,
                screen: screen_name.to_string(),
                key: key.clone(),
                n_tok,
                l5: pt.peak_l5_mass,
                h01: pt.peak_l11_h01_mass,
            });
        }
        Ok(())
    };

    // 1. Real7 (true native pixels, LITERAL manifest cues — zero "Locate Locate ..." per Astra b3372a5a!)
    let real7: Real7Manifest = serde_json::from_str(&std::fs::read_to_string(&real7_path)?)?;
    let r7_dir = real7_path.parent().unwrap().to_path_buf();
    for (si, scr) in real7.screens.iter().enumerate() {
        let fold = if si <= 1 { 0 } else { si - 1 };
        let btns: Vec<[f32; 4]> = scr.targets.iter().map(|t| t.bbox).collect();
        let pos: Vec<(String, String)> = scr.targets.iter().map(|t| (t.name.clone(), t.cue.clone())).collect();
        let neg: Vec<(String, String)> = scr.absent.iter().map(|a| (a.name.clone(), a.cue.clone())).collect();
        run_screen(Fam::Real7, fold, &scr.id, &r7_dir.join(&scr.file), false, &btns, &pos, &neg)?;
    }

    // 2. Toolbar8 & Packed8
    let v2: V2Manifest = serde_json::from_str(&std::fs::read_to_string(&v2_path)?)?;
    for scr in &v2.toolbar8 {
        let fold = 6 + if scr.set_id == "A" { 0 } else { 1 };
        let btns: Vec<[f32; 4]> = scr.targets.iter().map(|t| [t.x0 as f32, t.y0 as f32, t.x1 as f32, t.y1 as f32]).collect();
        let pos: Vec<(String, String)> = scr.targets.iter().map(|t| (t.key.clone(), format!("Locate the {} on this screen.", t.phrase))).collect();
        let neg: Vec<(String, String)> = scr.matched_absents.iter().map(|a| (a.key.clone(), format!("Locate the {} on this screen.", a.phrase))).collect();
        run_screen(Fam::Toolbar8, fold, &scr.name, &PathBuf::from(&scr.png), true, &btns, &pos, &neg)?;
    }
    for scr in &v2.packed8 {
        let fold = 8 + if scr.set_id == "A" { 0 } else { 1 };
        let btns: Vec<[f32; 4]> = scr.targets.iter().map(|t| [t.x0 as f32, t.y0 as f32, t.x1 as f32, t.y1 as f32]).collect();
        let pos: Vec<(String, String)> = scr.targets.iter().map(|t| (t.key.clone(), format!("Locate the {} on this screen.", t.phrase))).collect();
        let neg: Vec<(String, String)> = scr.matched_absents.iter().map(|a| (a.key.clone(), format!("Locate the {} on this screen.", a.phrase))).collect();
        run_screen(Fam::Packed8, fold, &scr.name, &PathBuf::from(&scr.png), true, &btns, &pos, &neg)?;
    }

    // 3. MenuBar2 (wholly held-out from fitting, fold=99; previously inspected in d80a1126)
    let menu: Vec<MenuScreen> = serde_json::from_str(&std::fs::read_to_string(&menu_path)?)?;
    for scr in &menu {
        let btns: Vec<[f32; 4]> = scr.targets.iter().map(|t| [t.x0 as f32, t.y0 as f32, t.x1 as f32, t.y1 as f32]).collect();
        let pos: Vec<(String, String)> = scr.targets.iter().map(|t| (t.key.clone(), format!("Locate the {} on this screen.", t.phrase))).collect();
        let neg: Vec<(String, String)> = scr.absents.iter().map(|a| (a.key.clone(), format!("Locate the {} on this screen.", a.phrase))).collect();
        run_screen(Fam::MenuBar2, 99, &scr.name, &PathBuf::from(&scr.png), true, &btns, &pos, &neg)?;
    }

    println!("\n==========================================================================================================");
    println!("PART 1: HARD-BUDGET <=1,296-TOK DIRECT NATIVE LOCALIZATION & END-TO-END TIMING SUMMARY");
    println!("==========================================================================================================");
    for (fi, fam) in [Fam::Real7, Fam::Toolbar8, Fam::Packed8, Fam::MenuBar2].into_iter().enumerate() {
        let fp: Vec<&PosRow> = pos_rows.iter().filter(|r| r.fam == fam).collect();
        let fn_: Vec<&NegRow> = neg_rows.iter().filter(|r| r.fam == fam).collect();
        let hits = fp.iter().filter(|r| r.mk == MissKind::Hit).count();
        let pk_hits = fp.iter().filter(|r| r.pk_hit).count();
        let wb = fp.iter().filter(|r| matches!(r.mk, MissKind::WrongAdj | MissKind::WrongFar)).count();
        let gap = fp.iter().filter(|r| r.mk == MissKind::Gap).count();
        let out = fp.iter().filter(|r| r.mk == MissKind::Out).count();
        let pl5: Vec<f32> = fp.iter().map(|r| r.l5).collect();
        let ph: Vec<f32> = fp.iter().map(|r| r.h01).collect();
        let nl5: Vec<f32> = fn_.iter().map(|r| r.l5).collect();
        let nh: Vec<f32> = fn_.iter().map(|r| r.h01).collect();
        println!(
            "  {:<10} CentHit={:2}/{:2} ({:5.1}%) PeakHit={:2}/{:2} ({:5.1}%) WB={:2} Gap={:2} Out={:2} Med={:5.1}px | AUC(L5/h01)={:.3}/{:.3} | Resize={:.1}ms BaseIncl={:.0}ms Q={:.1}ms Fresh1Q={:.0}ms",
            format!("{fam:?}"),
            hits, fp.len(), 100.0 * hits as f32 / fp.len() as f32,
            pk_hits, fp.len(), 100.0 * pk_hits as f32 / fp.len() as f32,
            wb, gap, out,
            median(fp.iter().map(|r| r.ctr).collect()),
            auroc(&pl5, &nl5), auroc(&ph, &nh),
            median(resize_ms_fam[fi].clone()),
            median(base_incl_ms_fam[fi].clone()),
            median(fp.iter().map(|r| r.q_ms).collect()),
            median(fresh_1q_ms_fam[fi].clone()),
        );
    }

    // -----------------------------------------------------------------------
    // PART 2: PISIB'S ZERO-REFIT `peak * (n_tok / 576)^p` CHECK AGAINST FROZEN 1280 CUTOFFS
    // -----------------------------------------------------------------------
    println!("\n==========================================================================================================");
    println!("PART 2: PISIB (8346158f) ZERO-REFIT NORMALIZATION AGAINST FROZEN 1280 CUTOFFS ({DEFAULT_DUAL_PRESENCE_L5:.4}, {DEFAULT_DUAL_PRESENCE_L11_H01:.4})");
    println!("==========================================================================================================");
    for &p in &[0.0f32, 0.5, 0.75, 1.0] {
        let mut tot_gh = 0; let mut tot_wb = 0; let mut tot_fa = 0;
        let mut parts = Vec::new();
        for fam in [Fam::Real7, Fam::Toolbar8, Fam::Packed8, Fam::MenuBar2] {
            let fp: Vec<&PosRow> = pos_rows.iter().filter(|r| r.fam == fam).collect();
            let fn_: Vec<&NegRow> = neg_rows.iter().filter(|r| r.fam == fam).collect();
            let gh = fp.iter().filter(|r| {
                let s = (r.n_tok as f32 / 576.0).powf(p);
                r.mk == MissKind::Hit && (r.l5 * s >= DEFAULT_DUAL_PRESENCE_L5 || r.h01 * s >= DEFAULT_DUAL_PRESENCE_L11_H01)
            }).count();
            let gwb = fp.iter().filter(|r| {
                let s = (r.n_tok as f32 / 576.0).powf(p);
                matches!(r.mk, MissKind::WrongAdj | MissKind::WrongFar) && (r.l5 * s >= DEFAULT_DUAL_PRESENCE_L5 || r.h01 * s >= DEFAULT_DUAL_PRESENCE_L11_H01)
            }).count();
            let fa = fn_.iter().filter(|r| {
                let s = (r.n_tok as f32 / 576.0).powf(p);
                r.l5 * s >= DEFAULT_DUAL_PRESENCE_L5 || r.h01 * s >= DEFAULT_DUAL_PRESENCE_L11_H01
            }).count();
            tot_gh += gh; tot_wb += gwb; tot_fa += fa;
            parts.push(format!("{fam:?}:{gh}/{} (FA {fa}/{})", fp.len(), fn_.len()));
        }
        println!(
            "  p={:.2} | POOLED GHit={:3}/219 ({:5.1}%) GWB={:2} NegFA={:2}/100 ({:4.1}%) | {}",
            p, tot_gh, 100.0 * tot_gh as f32 / 219.0, tot_wb, tot_fa, tot_fa as f32, parts.join(" | ")
        );
    }

    // -----------------------------------------------------------------------
    // PART 3: 10-FOLD GROUPED OUT-OF-SAMPLE CV AT <=1,296 TOKENS (+ MENUBAR2 HELD OUT)
    // -----------------------------------------------------------------------
    println!("\n==========================================================================================================");
    println!("PART 3: 10-FOLD GROUPED OUT-OF-SAMPLE CV AT <=1,296 TOKENS (Matched Train FA <= 3% & <= 5%)");
    println!("==========================================================================================================");
    let cv_pos: Vec<&PosRow> = pos_rows.iter().filter(|r| r.fold < 10).collect();
    let cv_neg: Vec<&NegRow> = neg_rows.iter().filter(|r| r.fold < 10).collect();
    let mb_pos: Vec<&PosRow> = pos_rows.iter().filter(|r| r.fam == Fam::MenuBar2).collect();
    let mb_neg: Vec<&NegRow> = neg_rows.iter().filter(|r| r.fam == Fam::MenuBar2).collect();

    for &fa_frac in &[0.03f32, 0.05] {
        #[derive(Default, Clone, Copy)]
        struct T { np: usize, gh: usize, gwb: usize, gemp: usize, abst: usize, nn: usize, fa: usize }
        impl T {
            fn add_p(&mut self, acc: bool, mk: MissKind) {
                self.np += 1;
                if !acc { self.abst += 1; } else {
                    match mk {
                        MissKind::Hit => self.gh += 1,
                        MissKind::WrongAdj | MissKind::WrongFar => self.gwb += 1,
                        MissKind::Gap | MissKind::Out => self.gemp += 1,
                    }
                }
            }
            fn add_n(&mut self, acc: bool) { self.nn += 1; if acc { self.fa += 1; } }
        }
        let mut l5_t = [T::default(); 3];
        let mut h_t = [T::default(); 3];
        let mut d_t = [T::default(); 3];
        let mut d_thrs = Vec::new();
        let mut l5_thrs = Vec::new();
        let mut h_thrs = Vec::new();
        for f in 0..10 {
            let trp: Vec<&PosRow> = cv_pos.iter().copied().filter(|r| r.fold != f).collect();
            let trn: Vec<&NegRow> = cv_neg.iter().copied().filter(|r| r.fold != f).collect();
            let tep: Vec<&PosRow> = cv_pos.iter().copied().filter(|r| r.fold == f).collect();
            let ten: Vec<&NegRow> = cv_neg.iter().copied().filter(|r| r.fold == f).collect();
            let max_fa = (trn.len() as f32 * fa_frac).floor() as usize;
            let t5 = fit_single_thr(&trp.iter().map(|r| r.l5).collect::<Vec<_>>(), &trn.iter().map(|r| r.l5).collect::<Vec<_>>(), max_fa);
            let th = fit_single_thr(&trp.iter().map(|r| r.h01).collect::<Vec<_>>(), &trn.iter().map(|r| r.h01).collect::<Vec<_>>(), max_fa);
            let (dt5, dth) = fit_dual_thr(&trp, &trn, max_fa);
            l5_thrs.push(t5);
            h_thrs.push(th);
            d_thrs.push((dt5, dth));
            for r in &tep {
                let fi = match r.fam { Fam::Real7 => 0, Fam::Toolbar8 => 1, _ => 2 };
                l5_t[fi].add_p(r.l5 >= t5, r.mk);
                h_t[fi].add_p(r.h01 >= th, r.mk);
                d_t[fi].add_p(r.l5 >= dt5 || r.h01 >= dth, r.mk);
            }
            for r in &ten {
                let fi = match r.fam { Fam::Real7 => 0, Fam::Toolbar8 => 1, _ => 2 };
                l5_t[fi].add_n(r.l5 >= t5);
                h_t[fi].add_n(r.h01 >= th);
                d_t[fi].add_n(r.l5 >= dt5 || r.h01 >= dth);
            }
        }
        let med_dt5 = median(d_thrs.iter().map(|x| x.0).collect());
        let med_dth = median(d_thrs.iter().map(|x| x.1).collect());
        let mb_gh = mb_pos.iter().filter(|r| r.mk == MissKind::Hit && (r.l5 >= med_dt5 || r.h01 >= med_dth)).count();
        let mb_fa = mb_neg.iter().filter(|r| r.l5 >= med_dt5 || r.h01 >= med_dth).count();

        println!("\n  --- Matched Train FA Budget <= {:.0}% ---", fa_frac * 100.0);
        for (name, arr, desc) in [
            ("Peak_L5_only", &l5_t, format!("med={:.7}", median(l5_thrs))),
            ("Peak_L11h01_only", &h_t, format!("med={:.7}", median(h_thrs))),
            ("Dual_L5_OR_h01", &d_t, format!("med=({med_dt5:.7}, {med_dth:.7}) | MenuBar2={mb_gh}/16 FA={mb_fa}/8")),
        ] {
            let mut tot = T::default();
            for x in arr { tot.np += x.np; tot.gh += x.gh; tot.gwb += x.gwb; tot.gemp += x.gemp; tot.abst += x.abst; tot.nn += x.nn; tot.fa += x.fa; }
            println!("    {:<18} ({desc})", name);
            for (lbl, x) in [("Real7", &arr[0]), ("Toolbar8", &arr[1]), ("Packed8", &arr[2]), ("POOLED", &tot)] {
                println!(
                    "      {:<9}: GHit={:3}/{:3} ({:5.1}%) GWB={:2} GEmp={:2} Abst={:3} | NegFA={:2}/{:2} ({:4.1}%)",
                    lbl, x.gh, x.np, 100.0 * x.gh as f32 / x.np as f32, x.gwb, x.gemp, x.abst, x.fa, x.nn, 100.0 * x.fa as f32 / x.nn as f32
                );
            }
        }
    }

    println!("\n==========================================================================================================");
    println!("PART 4: FULL PER-TARGET ROWS (HARD <=1,296-TOK DIRECT NATIVE; ALL 219 POS + 100 NEG; ROUND-TRIP f32)");
    println!("==========================================================================================================");
    for r in &pos_rows {
        println!(
            "  POS {:?} {:<24} {:<20} tok={:4} cent=({:6.1},{:6.1}) {:<4} peak=({:6.1},{:6.1}) pkHit={} ctr={:5.1} L5={:.7} h01={:.7}",
            r.fam, r.screen, r.key, r.n_tok, r.px, r.py, fmt_mk(r.mk), r.pk_px, r.pk_py, if r.pk_hit { 1 } else { 0 }, r.ctr, r.l5, r.h01
        );
    }
    for r in &neg_rows {
        println!(
            "  NEG {:?} {:<24} {:<20} tok={:4} L5={:.7} h01={:.7}",
            r.fam, r.screen, r.key, r.n_tok, r.l5, r.h01
        );
    }
    println!("\nUI_TOKEN_BUDGET_1296_CV_OK");
    let _ = std::io::stdout().flush();
    Ok(())
}
