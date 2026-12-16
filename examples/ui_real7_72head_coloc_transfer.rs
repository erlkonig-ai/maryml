//! Goal `63ce11db`: Zero-Shot Transfer of Colocated `L5` & Frozen 6-Head Polarity Cluster
//! to Real Full-Screen Apps (`Real7`, `75P/28A`) + `IconOnly` (`24P/12A`) at Production
//! `<= 1,296`-Token Single-Pass Budget — plus Full 72-Head Census (`h00..h23` x `L05/L11/L17`)
//! Closing the `h16..h23` Scope Gap from `ae417674` (incl. `04_erlkonig_macos_dialog` Blank Inputs).
//!
//! Strictly non-sampling (`MiniModel::open_pass0_only`, zero generated tokens, zero new weights).

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attention_pointer::{
    AttentionPointerConfig, DEFAULT_UI_TARGET_TOKENS, PresenceGate, centroid_3x3_local,
    decide_ui_click, neutral_subtract_map, readout_pass0_visits_with_head, shift_causal_lag_1,
};
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::MiniModel;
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
    #[allow(dead_code)]
    name: String,
    cue: String,
}

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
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
    let n = xs.len();
    if n % 2 == 1 { xs[n / 2] } else { 0.5 * (xs[n / 2 - 1] + xs[n / 2]) }
}

fn auroc(pos: &[f32], neg: &[f32]) -> f64 {
    if pos.is_empty() || neg.is_empty() { return f64::NAN; }
    let mut wins = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n { wins += 1.0; } else if p == n { wins += 0.5; }
        }
    }
    wins / ((pos.len() * neg.len()) as f64)
}

fn zero_fa_recall(pos: &[f32], neg: &[f32]) -> usize {
    let max_n = neg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    pos.iter().filter(|&&p| p > max_n).count()
}

fn fa_at_90r(pos: &[f32], neg: &[f32]) -> f64 {
    if pos.is_empty() || neg.is_empty() { return f64::NAN; }
    let mut sp = pos.to_vec();
    sp.sort_by(|a, b| b.total_cmp(a));
    let k = ((pos.len() as f64 * 0.90).ceil() as usize).clamp(1, pos.len());
    let thr = sp[k - 1];
    let fa = neg.iter().filter(|&&n| n >= thr).count();
    100.0 * fa as f64 / neg.len() as f64
}

fn exact_2d_ceilings(pos: &[(f32, f32)], neg: &[(f32, f32)]) -> (usize, usize) {
    let max_nx = neg.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
    let max_ny = neg.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
    let or_hits = pos.iter().filter(|&&(x, y)| x > max_nx || y > max_ny).count();
    let mono_hits = pos.iter().filter(|&&(x, y)| !neg.iter().any(|&(nx, ny)| nx >= x && ny >= y)).count();
    (or_hits, mono_hits)
}

fn coloc_3x3_max(map: &[f32], grid: (usize, usize), u: f32, v: f32) -> f32 {
    let (rows, cols) = grid;
    let c0 = (u * cols as f32).floor().clamp(0.0, (cols - 1) as f32) as isize;
    let r0 = (v * rows as f32).floor().clamp(0.0, (rows - 1) as f32) as isize;
    let mut best = 0.0f32;
    for dr in -1..=1 {
        let r = r0 + dr;
        if r < 0 || r >= rows as isize { continue; }
        for dc in -1..=1 {
            let c = c0 + dc;
            if c < 0 || c >= cols as isize { continue; }
            best = best.max(map[(r as usize) * cols + (c as usize)]);
        }
    }
    best
}

struct Pass0All {
    l5_mean: Vec<f32>,
    l11_mean: Vec<f32>,
    l11_h01: Vec<f32>,
    l17_mean: Vec<f32>,
    heads: Vec<(usize, usize, Vec<f32>)>,
}

fn run_pass0_all(model: &Arc<MiniModel>, feats: &[f32], n_tok: usize, prompt: &str) -> Result<Pass0All> {
    let tok = model.content_tokenizer();
    let sys_ids = tok.encode("Thinking effort level: 0", false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    let q_ids = tok.encode(prompt, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    let img_id = model.image_token_id();
    let mut ids = Vec::with_capacity(sys_ids.len() + n_tok + q_ids.len() + 12);
    ids.push(Marker::MessageSystem.id()); ids.push(Marker::ContentText.id()); ids.extend_from_slice(&sys_ids); ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id()); ids.push(Marker::ContentImage.id());
    let ks = ids.len(); ids.extend(std::iter::repeat_n(img_id, n_tok)); let ke = ids.len();
    ids.push(Marker::EndMessage.id()); ids.push(Marker::MessageUser.id()); ids.push(Marker::ContentText.id());
    let qs = ids.len(); ids.extend_from_slice(&q_ids); let qe = ids.len(); ids.push(Marker::EndMessage.id());
    let visits = model.probe_image_attention_pass0(&ids, feats, ks..ke, qs..qe)?;
    let (mut l5, mut l11, mut h01, mut l17) = (None, None, None, None);
    let mut heads = Vec::new();
    for v in &visits {
        if !matches!(v.layer, 5 | 11 | 17) { continue; }
        match v.layer {
            5 => l5 = Some(v.mean_head_mass.clone()),
            11 => { l11 = Some(v.mean_head_mass.clone()); h01 = Some(v.per_head_mass[1].clone()); }
            17 => l17 = Some(v.mean_head_mass.clone()),
            _ => {}
        }
        for (h, m) in v.per_head_mass.iter().enumerate() { heads.push((v.layer, h, m.clone())); }
    }
    heads.sort_by_key(|(l, h, _)| (*l, *h));
    Ok(Pass0All { l5_mean: l5.unwrap(), l11_mean: l11.unwrap(), l11_h01: h01.unwrap(), l17_mean: l17.unwrap(), heads })
}

struct EvalRow {
    dataset: &'static str, // "Real7" or "IconOnly"
    name: String,
    cat: String,
    present: bool,
    pair_key: usize,
    swap_i: usize,
    // Baseline hits & center errors
    cp0_hit: bool,
    cp0_ctr: f32,
    cp0_def_acc: bool,
    cp0_str_acc: bool,
    h01_hit: bool,
    h01_ctr: f32,
    top6_hit: bool,
    top6_ctr: f32,
    // Presence scores (global vs colocated)
    glob_l5: f32,
    glob_h01: f32,
    coloc_l5_cp0: f32,
    coloc_l5_h01: f32,
    top6_coloc_cp0: f32,
    top6_coloc_h01: f32,
    top6_coloc_top6: f32,
    // Per-head hits, ctr errors, global peaks, colocated at CP0
    head_hit: Vec<bool>,
    head_ctr: Vec<f32>,
    head_glob: Vec<f32>,
    head_coloc_cp0: Vec<f32>,
}

fn eval_one(
    dataset: &'static str,
    name: String,
    cat: String,
    present: bool,
    bbox: [f32; 4],
    ow: f32,
    oh: f32,
    pair_key: usize,
    swap_i: usize,
    base: &mary::models::inkling2_loop::attention_pointer::Pass0NeutralBaseline,
    neut_all: &Pass0All,
    cue_all: &Pass0All,
    frozen_top6_idx: &[usize],
) -> Result<EvalRow> {
    let cfg_cp0 = AttentionPointerConfig::ui_default();
    let cfg_h01 = AttentionPointerConfig::ui_icon_default();
    let gate_def = PresenceGate::dual_default();
    let gate_str = PresenceGate::dual_strict();

    let pt_cp0 = readout_pass0_visits_with_head(
        &cue_all.l5_mean, &cue_all.l11_mean, &cue_all.l17_mean, Some(&cue_all.l11_h01),
        Some((&base.l5_map, &base.l11_map, &base.l17_map)), Some(&base.l11_h01_map),
        base.grid, Some((base.image_width, base.image_height, base.tile_px)), cfg_cp0,
    )?;
    let pt_h01 = readout_pass0_visits_with_head(
        &cue_all.l5_mean, &cue_all.l11_mean, &cue_all.l17_mean, Some(&cue_all.l11_h01),
        Some((&base.l5_map, &base.l11_map, &base.l17_map)), Some(&base.l11_h01_map),
        base.grid, Some((base.image_width, base.image_height, base.tile_px)), cfg_h01,
    )?;

    let cx = 0.5 * (bbox[0] + bbox[2]);
    let cy = 0.5 * (bbox[1] + bbox[3]);
    let score_uv = |u: f32, v: f32| -> (bool, f32) {
        if !present { return (false, 0.0); }
        let px = u * ow;
        let py = v * oh;
        (edge_dist(px, py, bbox) <= 10.0, ((px - cx).powi(2) + (py - cy).powi(2)).sqrt())
    };
    let (cp0_hit, cp0_ctr) = score_uv(pt_cp0.u, pt_cp0.v);
    let (h01_hit, h01_ctr) = score_uv(pt_h01.u, pt_h01.v);

    let l5_sh = shift_causal_lag_1(&neutral_subtract_map(&cue_all.l5_mean, &base.l5_map)?);
    let coloc_l5_cp0 = coloc_3x3_max(&l5_sh, base.grid, pt_cp0.u, pt_cp0.v);
    let coloc_l5_h01 = coloc_3x3_max(&l5_sh, base.grid, pt_h01.u, pt_h01.v);

    let n_heads = cue_all.heads.len();
    let n_tok = base.grid.0 * base.grid.1;
    let mut aligned_all = Vec::with_capacity(n_heads);
    let mut head_hit = Vec::with_capacity(n_heads);
    let mut head_ctr = Vec::with_capacity(n_heads);
    let mut head_glob = Vec::with_capacity(n_heads);
    let mut head_coloc_cp0 = Vec::with_capacity(n_heads);

    for h in 0..n_heads {
        let (layer, _, ref cm) = cue_all.heads[h];
        let (_, _, ref nm) = neut_all.heads[h];
        let sub = neutral_subtract_map(cm, nm)?;
        let al = if layer < 17 { shift_causal_lag_1(&sub) } else { sub };
        let (u, v, gmax, _) = centroid_3x3_local(&al, base.grid, Some((base.image_width, base.image_height, base.tile_px)), 0.40)?;
        let (hh, hc) = score_uv(u, v);
        head_hit.push(hh);
        head_ctr.push(hc);
        head_glob.push(gmax);
        head_coloc_cp0.push(coloc_3x3_max(&al, base.grid, pt_cp0.u, pt_cp0.v));
        aligned_all.push(al);
    }

    // Frozen Top-6 mean map
    let mut top6_map = vec![0.0f32; n_tok];
    for &hi in frozen_top6_idx {
        for i in 0..n_tok { top6_map[i] += aligned_all[hi][i] / (frozen_top6_idx.len() as f32); }
    }
    let (u6, v6, _, _) = centroid_3x3_local(&top6_map, base.grid, Some((base.image_width, base.image_height, base.tile_px)), 0.40)?;
    let (top6_hit, top6_ctr) = score_uv(u6, v6);

    let mean_coloc = |u: f32, v: f32| -> f32 {
        frozen_top6_idx.iter().map(|&hi| coloc_3x3_max(&aligned_all[hi], base.grid, u, v)).sum::<f32>() / (frozen_top6_idx.len() as f32)
    };
    let top6_coloc_cp0 = mean_coloc(pt_cp0.u, pt_cp0.v);
    let top6_coloc_h01 = mean_coloc(pt_h01.u, pt_h01.v);
    let top6_coloc_top6 = mean_coloc(u6, v6);

    Ok(EvalRow {
        dataset, name, cat, present, pair_key, swap_i,
        cp0_hit, cp0_ctr,
        cp0_def_acc: decide_ui_click(pt_cp0, gate_def)?.accepted,
        cp0_str_acc: decide_ui_click(pt_cp0, gate_str)?.accepted,
        h01_hit, h01_ctr, top6_hit, top6_ctr,
        glob_l5: pt_cp0.peak_l5_mass,
        glob_h01: pt_cp0.peak_l11_h01_mass,
        coloc_l5_cp0, coloc_l5_h01,
        top6_coloc_cp0, top6_coloc_h01, top6_coloc_top6,
        head_hit, head_ctr, head_glob, head_coloc_cp0,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("MARY_PILE").ok()).ok_or_else(|| anyhow!("pass --pile or MARY_PILE"))?);
    let manifest_path = PathBuf::from(arg(&args, "--manifest").ok_or_else(|| anyhow!("pass --manifest"))?);
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

    let _cuda_warmup = burn::tensor::Tensor::<burn::backend::Cuda, 1>::zeros([1], &Default::default());
    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    let neutral = "Describe this screen.";
    let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;
    let base_dir = manifest_path.parent().unwrap().to_path_buf();

    let frozen_top6_spec: [(usize, usize); 6] = [(5, 13), (5, 14), (5, 20), (11, 0), (11, 1), (11, 7)];
    let mut head_meta: Vec<(usize, usize)> = Vec::new();
    let mut frozen_top6_idx: Vec<usize> = Vec::new();
    let mut rows: Vec<EvalRow> = Vec::new();

    // 1. Real7 at production DEFAULT_UI_TARGET_TOKENS = 1,296 single-pass budget
    for scr in &manifest.screens {
        let orig = image::open(base_dir.join(&scr.file))?.to_rgb8();
        let (ow, oh) = orig.dimensions();
        let base = model.pass0_screen_baseline_rgb8(orig.as_raw(), ow as usize, oh as usize, DEFAULT_UI_TARGET_TOKENS, neutral)?;
        let n_tok = base.grid.0 * base.grid.1;
        let neut_all = run_pass0_all(&model, &base.feats, n_tok, neutral)?;
        if head_meta.is_empty() {
            head_meta = neut_all.heads.iter().map(|(l, h, _)| (*l, *h)).collect();
            for &(fl, fh) in &frozen_top6_spec {
                let idx = head_meta.iter().position(|&(l, h)| l == fl && h == fh).ok_or_else(|| anyhow!("missing L{fl}_h{fh}"))?;
                frozen_top6_idx.push(idx);
            }
            println!("DISCOVERED_PASS0_HEADS count={} frozen_top6_idx={:?}", head_meta.len(), frozen_top6_idx);
        }
        ensure!(neut_all.heads.len() == head_meta.len());
        println!("  [Real7] {:<28} orig={}x{} -> grid={:?} ({n_tok} tok)", scr.id, ow, oh, base.grid);

        for tgt in &scr.targets {
            let prompt = format!("Locate {} on this screen.", tgt.cue);
            let cue_all = run_pass0_all(&model, &base.feats, n_tok, &prompt)?;
            rows.push(eval_one(
                "Real7", format!("{}/{}", scr.id, tgt.name), tgt.cat.clone(), true, tgt.bbox,
                ow as f32, oh as f32, 0, 0, &base, &neut_all, &cue_all, &frozen_top6_idx,
            )?);
        }
        for ab in &scr.absent {
            let prompt = format!("Locate {} on this screen.", ab.cue);
            let cue_all = run_pass0_all(&model, &base.feats, n_tok, &prompt)?;
            rows.push(eval_one(
                "Real7", format!("{}/ABS:{}", scr.id, ab.name), "Absent".into(), false, [0.0; 4],
                ow as f32, oh as f32, 0, 0, &base, &neut_all, &cue_all, &frozen_top6_idx,
            )?);
        }
    }

    // 2. IconOnly (24 paired swaps + 12 absent) at production DEFAULT_UI_TARGET_TOKENS = 1,296
    let icon_slots: [(Rect, Rect); 6] = [
        (Rect { x: 278, y: 200, w: 54, h: 54 }, Rect { x: 1160, y: 620, w: 54, h: 54 }),
        (Rect { x: 1160, y: 6, w: 50, h: 48 }, Rect { x: 278, y: 620, w: 54, h: 54 }),
        (Rect { x: 840, y: 200, w: 54, h: 54 }, Rect { x: 64, y: 540, w: 54, h: 54 }),
        (Rect { x: 984, y: 280, w: 54, h: 54 }, Rect { x: 278, y: 410, w: 54, h: 54 }),
        (Rect { x: 840, y: 620, w: 54, h: 54 }, Rect { x: 64, y: 6, w: 50, h: 48 }),
        (Rect { x: 984, y: 580, w: 54, h: 54 }, Rect { x: 840, y: 410, w: 54, h: 54 }),
    ];
    let icon_pairs: [(IconKind, &str, IconKind, &str, &str); 6] = [
        (IconKind::Search, "the magnifying glass search icon", IconKind::Gear, "the gear settings icon", "the trash can delete icon"),
        (IconKind::Bell, "the bell notification icon", IconKind::Envelope, "the envelope mail icon", "the star favorite icon"),
        (IconKind::Trash, "the trash can delete icon", IconKind::Plus, "the plus add button icon", "the house home icon"),
        (IconKind::Home, "the house home icon", IconKind::Star, "the star favorite icon", "the bell notification icon"),
        (IconKind::Search, "the magnifying glass search icon", IconKind::Envelope, "the envelope mail icon", "the gear settings icon"),
        (IconKind::Gear, "the gear settings icon", IconKind::Trash, "the trash can delete icon", "the plus add button icon"),
    ];
    for (pi, &(ka, ca, kb, cb, cabs)) in icon_pairs.iter().enumerate() {
        let (ra, rb) = icon_slots[pi];
        for swap_i in 0..2usize {
            let (ba, bb) = if swap_i == 0 { (ra, rb) } else { (rb, ra) };
            let mut rgb = render_desktop_shell(pi * 2 + swap_i);
            draw_icon_button(&mut rgb, ba, ka);
            draw_icon_button(&mut rgb, bb, kb);
            let base = model.pass0_screen_baseline_rgb8(&rgb, SCR_W, SCR_H, DEFAULT_UI_TARGET_TOKENS, neutral)?;
            let n_tok = base.grid.0 * base.grid.1;
            let neut_all = run_pass0_all(&model, &base.feats, n_tok, neutral)?;
            for (qi, (cue, bbox)) in [(ca, ba.bbox()), (cb, bb.bbox())].into_iter().enumerate() {
                let prompt = format!("Locate {cue} on this screen.");
                let cue_all = run_pass0_all(&model, &base.feats, n_tok, &prompt)?;
                rows.push(eval_one(
                    "IconOnly", format!("p{pi}_s{swap_i}_q{qi}"), "Icon".into(), true, bbox,
                    SCR_W as f32, SCR_H as f32, pi * 2 + qi, swap_i, &base, &neut_all, &cue_all, &frozen_top6_idx,
                )?);
            }
            let prompt = format!("Locate {cabs} on this screen.");
            let cue_all = run_pass0_all(&model, &base.feats, n_tok, &prompt)?;
            rows.push(eval_one(
                "IconOnly", format!("p{pi}_s{swap_i}_abs"), "Absent".into(), false, [0.0; 4],
                SCR_W as f32, SCR_H as f32, pi * 2, swap_i, &base, &neut_all, &cue_all, &frozen_top6_idx,
            )?);
        }
    }

    // =========================================================================
    // REPORT 1: ZERO-SHOT TRANSFER OF COLOC_L5 & FROZEN TOP-6 ON Real7 & IconOnly
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("SECTION 1: ZERO-SHOT TRANSFER TO Real7 (75P/28A) & IconOnly (24P/12A) AT <=1,296 TOKENS");
    println!("==========================================================================================================");
    for ds in ["Real7", "IconOnly"] {
        let sub: Vec<&EvalRow> = rows.iter().filter(|r| r.dataset == ds).collect();
        let pos: Vec<&EvalRow> = sub.iter().copied().filter(|r| r.present).collect();
        let abs: Vec<&EvalRow> = sub.iter().copied().filter(|r| !r.present).collect();
        let np = pos.len();
        let na = abs.len();

        let cp0_h = pos.iter().filter(|r| r.cp0_hit).count();
        let cp0_m = median(pos.iter().map(|r| r.cp0_ctr).collect());
        let h01_h = pos.iter().filter(|r| r.h01_hit).count();
        let h01_m = median(pos.iter().map(|r| r.h01_ctr).collect());
        let t6_h = pos.iter().filter(|r| r.top6_hit).count();
        let t6_m = median(pos.iter().map(|r| r.top6_ctr).collect());

        let sw2w = |f: &dyn Fn(&EvalRow) -> bool| -> usize {
            let mut ok = vec![[false; 2]; 12];
            for r in &pos { ok[r.pair_key][r.swap_i] = f(r); }
            ok.iter().filter(|p| p[0] && p[1]).count()
        };
        let extra_loc = |f: &dyn Fn(&EvalRow) -> bool| -> String {
            if ds == "IconOnly" { format!(" Sw2W={:2}/12", sw2w(f)) } else { String::new() }
        };

        println!("\n  [{ds}] Localization (nP={np}, nA={na}):");
        println!("    CausalPass0 (ui_default) : {cp0_h:2}/{np} ({:5.1}%) Med={cp0_m:5.1}px{} | dual_def ok={:2}/{np} absFA={:2}/{na} | dual_str ok={:2}/{np} absFA={:2}/{na}",
            100.0 * cp0_h as f64 / np as f64, extra_loc(&|r| r.cp0_hit),
            pos.iter().filter(|r| r.cp0_hit && r.cp0_def_acc).count(), abs.iter().filter(|r| r.cp0_def_acc).count(),
            pos.iter().filter(|r| r.cp0_hit && r.cp0_str_acc).count(), abs.iter().filter(|r| r.cp0_str_acc).count());
        println!("    IconHeadL11H01 (single)  : {h01_h:2}/{np} ({:5.1}%) Med={h01_m:5.1}px{}",
            100.0 * h01_h as f64 / np as f64, extra_loc(&|r| r.h01_hit));
        println!("    Frozen Top-6 (zero-shot) : {t6_h:2}/{np} ({:5.1}%) Med={t6_m:5.1}px{}",
            100.0 * t6_h as f64 / np as f64, extra_loc(&|r| r.top6_hit));

        println!("  [{ds}] Presence Gating (PA = Present vs Absent; HA = Correct-Hit vs Wrong+Absent):");
        let gate_line = |label: &str, f: &dyn Fn(&EvalRow) -> f32, is_hit: &dyn Fn(&EvalRow) -> bool| {
            let pa_p: Vec<f32> = pos.iter().map(|r| f(r)).collect();
            let pa_n: Vec<f32> = abs.iter().map(|r| f(r)).collect();
            let ha_p: Vec<f32> = sub.iter().filter(|r| r.present && is_hit(r)).map(|r| f(r)).collect();
            let ha_n: Vec<f32> = sub.iter().filter(|r| !(r.present && is_hit(r))).map(|r| f(r)).collect();
            println!(
                "    {label:<32} | PA: AUC={:.4} FA@90R={:5.1}% 0FA={:2}/{np} | HA: AUC={:.4} 0FA={:2}/{np}",
                auroc(&pa_p, &pa_n), fa_at_90r(&pa_p, &pa_n), zero_fa_recall(&pa_p, &pa_n),
                auroc(&ha_p, &ha_n), zero_fa_recall(&ha_p, &ha_n),
            );
        };
        gate_line("Glob_L5 (prod peak_l5_mass)", &|r| r.glob_l5, &|r| r.cp0_hit);
        gate_line("Coloc_L5 @ CP0 (3x3)", &|r| r.coloc_l5_cp0, &|r| r.cp0_hit);
        gate_line("Coloc_L5 @ H01 (3x3)", &|r| r.coloc_l5_h01, &|r| r.h01_hit);
        gate_line("Glob_h01 (L11_h01)", &|r| r.glob_h01, &|r| r.cp0_hit);
        gate_line("Frozen Top-6 Coloc @ CP0", &|r| r.top6_coloc_cp0, &|r| r.cp0_hit);
        gate_line("Frozen Top-6 Coloc @ H01", &|r| r.top6_coloc_h01, &|r| r.h01_hit);
        gate_line("Frozen Top-6 Coloc @ Top6", &|r| r.top6_coloc_top6, &|r| r.top6_hit);

        // 2D ceilings (Glob_L5, Glob_h01) vs (Coloc_L5, Glob_h01) vs (Top6_Coloc, Glob_h01) on HA
        for (tag, fx, fy, is_hit) in [
            ("CP0 + (Glob_L5, Glob_h01)", &(|r: &EvalRow| r.glob_l5) as &dyn Fn(&EvalRow) -> f32, &(|r: &EvalRow| r.glob_h01) as &dyn Fn(&EvalRow) -> f32, &(|r: &EvalRow| r.cp0_hit) as &dyn Fn(&EvalRow) -> bool),
            ("CP0 + (Coloc_L5, Glob_h01)", &|r| r.coloc_l5_cp0, &|r| r.glob_h01, &|r| r.cp0_hit),
            ("CP0 + (Top6_Coloc, Glob_h01)", &|r| r.top6_coloc_cp0, &|r| r.glob_h01, &|r| r.cp0_hit),
        ] {
            let p2: Vec<(f32, f32)> = sub.iter().filter(|r| r.present && is_hit(r)).map(|r| (fx(r), fy(r))).collect();
            let n2: Vec<(f32, f32)> = sub.iter().filter(|r| !(r.present && is_hit(r))).map(|r| (fx(r), fy(r))).collect();
            let (orc, moc) = exact_2d_ceilings(&p2, &n2);
            println!("      2D HA ceiling {tag:<30}: OR={orc:2}/{np} | Mono={moc:2}/{np}");
        }
    }

    // =========================================================================
    // REPORT 2: FULL 72-HEAD CENSUS (CLOSING h16..h23 GAP FROM ae417674)
    // =========================================================================
    let n_heads = head_meta.len();
    let hname = |h: usize| format!("L{:02}_h{:02}", head_meta[h].0, head_meta[h].1);
    let r7_pos: Vec<&EvalRow> = rows.iter().filter(|r| r.dataset == "Real7" && r.present).collect();
    let r7_abs: Vec<&EvalRow> = rows.iter().filter(|r| r.dataset == "Real7" && !r.present).collect();
    let ic_pos: Vec<&EvalRow> = rows.iter().filter(|r| r.dataset == "IconOnly" && r.present).collect();
    let ic_abs: Vec<&EvalRow> = rows.iter().filter(|r| r.dataset == "IconOnly" && !r.present).collect();

    println!("\n==========================================================================================================");
    println!("SECTION 2: FULL 72-HEAD CENSUS ON Real7 & IconOnly (TOP-12 OVERALL + ALL 24 NEW h16..h23 HEADS)");
    println!("==========================================================================================================");
    let mut ranked: Vec<(usize, usize, f32, f64, f64, usize, usize, f64)> = Vec::new();
    for h in 0..n_heads {
        let r7_h = r7_pos.iter().filter(|r| r.head_hit[h]).count();
        let r7_m = median(r7_pos.iter().map(|r| r.head_ctr[h]).collect());
        let r7_g_auc = auroc(
            &r7_pos.iter().map(|r| r.head_glob[h]).collect::<Vec<_>>(),
            &r7_abs.iter().map(|r| r.head_glob[h]).collect::<Vec<_>>(),
        );
        let r7_c_auc = auroc(
            &r7_pos.iter().map(|r| r.head_coloc_cp0[h]).collect::<Vec<_>>(),
            &r7_abs.iter().map(|r| r.head_coloc_cp0[h]).collect::<Vec<_>>(),
        );
        let ic_h = ic_pos.iter().filter(|r| r.head_hit[h]).count();
        let mut sw = vec![[false; 2]; 12];
        for r in &ic_pos { sw[r.pair_key][r.swap_i] = r.head_hit[h]; }
        let ic_sw = sw.iter().filter(|p| p[0] && p[1]).count();
        let ic_auc = auroc(
            &ic_pos.iter().map(|r| r.head_glob[h]).collect::<Vec<_>>(),
            &ic_abs.iter().map(|r| r.head_glob[h]).collect::<Vec<_>>(),
        );
        ranked.push((h, r7_h, r7_m, r7_g_auc, r7_c_auc, ic_h, ic_sw, ic_auc));
    }

    let mut by_loc = ranked.clone();
    by_loc.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.total_cmp(&b.2)));
    println!("  --- Top-12 Single Heads on Real7 by LocHit (out of ALL 72 heads) ---");
    for &(h, rh, rm, rga, rca, ih, isw, ia) in by_loc.iter().take(12) {
        let tag = if head_meta[h].1 >= 16 { " [NEW h16..23]" } else { "" };
        println!("    {:<8} | Real7: {:2}/75 ({:5.1}%) Med={:5.1}px GlbAUC={rga:.4} ColocAUC={rca:.4} | IconOnly: {:2}/24 Sw2W={:2}/12 AUC={ia:.4}{tag}",
            hname(h), rh, 100.0 * rh as f64 / 75.0, rm, ih, isw);
    }

    let mut by_auc = ranked.clone();
    by_auc.sort_by(|a, b| b.4.total_cmp(&a.4));
    println!("\n  --- Top-12 Single Heads on Real7 by ColocAUC@CP0 (out of ALL 72 heads) ---");
    for &(h, rh, rm, rga, rca, ih, isw, ia) in by_auc.iter().take(12) {
        let tag = if head_meta[h].1 >= 16 { " [NEW h16..23]" } else { "" };
        println!("    {:<8} | ColocAUC={rca:.4} GlbAUC={rga:.4} | Real7: {:2}/75 Med={:5.1}px | IconOnly: {:2}/24 Sw2W={:2}/12 AUC={ia:.4}{tag}",
            hname(h), rh, rm, ih, isw);
    }

    println!("\n  --- All 24 Previously Uninspected Heads (h16..h23 across L05, L11, L17) ---");
    for &(h, rh, rm, rga, rca, ih, isw, ia) in ranked.iter().filter(|x| head_meta[x.0].1 >= 16) {
        println!("    {:<8} | Real7: {:2}/75 ({:5.1}%) Med={:5.1}px GlbAUC={rga:.4} ColocAUC={rca:.4} | IconOnly: {:2}/24 Sw2W={:2}/12 AUC={ia:.4}",
            hname(h), rh, 100.0 * rh as f64 / 75.0, rm, ih, isw);
    }

    // 3. Blank unlabeled input audit across ALL 72 heads on 04_erlkonig_macos_dialog
    println!("\n==========================================================================================================");
    println!("SECTION 3: BLANK UNLABELED INPUT AUDIT (04_erlkonig_macos_dialog) ACROSS ALL {n_heads} PASS-0 HEADS");
    println!("==========================================================================================================");
    for r in r7_pos.iter().filter(|r| r.name.contains("04_erlkonig_macos_dialog") && r.cat == "Input") {
        let hits: Vec<String> = (0..n_heads).filter(|&h| r.head_hit[h]).map(&hname).collect();
        println!("  {} -> {}/{n_heads} heads hit box: {:?}", r.name, hits.len(), hits);
    }

    println!("\nUI_REAL7_72HEAD_COLOC_TRANSFER_OK");
    Ok(())
}
