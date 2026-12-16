//! Part 1: Neutral-Subtracted Causal-Aligned 2x-Zoomed Foveal Pass-0 UI Grounding Probe (Goal `63ce11db`).
//!
//! Strictly non-sampling (0 generated tokens, 0 extra weights, `MiniModel::open_pass0_only`,
//! zero live screen/input control). Tests directly on the landed `mary 795d6457` `attention_pointer`
//! API whether cropping around Stage-1's causal-aligned Pass-0 peak and upscaling `2x`
//! (`480x320 -> 960x640` or `640x360 -> 1280x720`, cutting native patch stride `40 -> 20 px`!)
//! fixes the `7/12` patch-stride misses on the 7 unmodified real GORBIE/Erlkönig/Firefox screens
//! (`manifest.json`, N = 75 targets + 28 absent negatives) — contrasted against a matched 1:1
//! unzoomed crop control (`Fov1x_480`).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use image::imageops::FilterType;
use image::RgbImage;
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attention_pointer::{AttentionPointerConfig, Pass0NeutralBaseline};
use mary::models::inkling2_loop::session::MiniModel;
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use serde::Deserialize;
use triblespace::prelude::Id;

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
    covered: bool,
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

fn crop_and_zoom(
    img: &RgbImage,
    cx: f32,
    cy: f32,
    crop_w: u32,
    crop_h: u32,
    out_w: u32,
    out_h: u32,
) -> (RgbImage, u32, u32, u32, u32) {
    let (sw, sh) = img.dimensions();
    let cw = crop_w.min(sw);
    let ch = crop_h.min(sh);
    let x0 = ((cx - cw as f32 * 0.5).round() as i64).clamp(0, (sw - cw) as i64) as u32;
    let y0 = ((cy - ch as f32 * 0.5).round() as i64).clamp(0, (sh - ch) as i64) as u32;
    let sub = image::imageops::crop_imm(img, x0, y0, cw, ch).to_image();
    let resized = if cw == out_w && ch == out_h {
        sub
    } else {
        image::imageops::resize(&sub, out_w, out_h, FilterType::CatmullRom)
    };
    (resized, x0, y0, cw, ch)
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

fn build_baseline(model: &Arc<MiniModel>, img: &RgbImage, neutral: &str) -> Result<Pass0NeutralBaseline> {
    let geom = model.vision_geometry()?;
    let (w, h) = img.dimensions();
    let raster = Raster { width: w as usize, height: h as usize, pixels: Pixels::Rgb8(img.as_raw()) };
    let toks = preprocess(geom, raster).map_err(|e| anyhow!("{e}"))?;
    model.pass0_neutral_baseline(&toks, w as usize, h as usize, neutral)
}

fn make_res(screen: &str, t: &TargetSpec, px: f32, py: f32, covered: bool) -> Res {
    let ed = edge_dist(px, py, t.bbox);
    let cx = 0.5 * (t.bbox[0] + t.bbox[2]);
    let cy = 0.5 * (t.bbox[1] + t.bbox[3]);
    let dx = px - cx;
    let dy = py - cy;
    Res {
        screen: screen.to_string(),
        name: t.name.clone(),
        cat: t.cat.clone(),
        bbox: t.bbox,
        pred: [px, py],
        hit: ed == 0.0,
        near12: ed <= 12.0,
        covered,
        edge_err: ed,
        ctr_err: (dx * dx + dy * dy).sqrt(),
        dx,
        dy,
    }
}

fn summarize(label: &str, rs: &[Res], print_misses: bool) {
    let n = rs.len();
    let hits = rs.iter().filter(|r| r.hit).count();
    let n12 = rs.iter().filter(|r| r.near12).count();
    let cov = rs.iter().filter(|r| r.covered).count();
    let hit_cov = rs.iter().filter(|r| r.covered && r.hit).count();
    let med_ctr = median(rs.iter().map(|r| r.ctr_err).collect());
    let inliers: Vec<&Res> = rs.iter().filter(|r| r.edge_err <= 80.0).collect();
    let med_dx = median(inliers.iter().map(|r| r.dx).collect());
    let med_dy = median(inliers.iter().map(|r| r.dy).collect());
    println!(
        "  {:<28} | {:2}/{:2} ({:5.1}%) | {:2}/{:2} ({:5.1}%) | cov={:2}/{:2} hit|cov={:2}/{:2} ({:5.1}%) | {:5.1}px | ({:+5.1},{:+5.1})",
        label, hits, n, 100.0 * hits as f32 / n as f32,
        n12, n, 100.0 * n12 as f32 / n as f32,
        cov, n, hit_cov, cov, 100.0 * hit_cov as f32 / cov.max(1) as f32,
        med_ctr, med_dx, med_dy
    );
    let mut by_cat: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for r in rs {
        let e = by_cat.entry(&r.cat).or_default();
        e.1 += 1;
        if r.hit { e.0 += 1; }
    }
    print!("    CATS:");
    for (k, (h, tot)) in by_cat {
        print!("  {k}={h}/{tot}({:.0}%)", 100.0 * h as f32 / tot as f32);
    }
    println!();
    if print_misses {
        for r in rs.iter().filter(|r| !r.hit) {
            println!(
                "    MISS {:<26} {:<18} [{}] pred=({:.0},{:.0}) bbox=[{:.0},{:.0},{:.0},{:.0}] edge={:.1}px ctr={:.1}px",
                r.screen, r.name, r.cat, r.pred[0], r.pred[1], r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3], r.edge_err, r.ctr_err
            );
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").unwrap_or_else(|| "/home/liora/liora/self.pile".into()));
    let manifest_path = PathBuf::from(arg(&args, "--manifest").ok_or_else(|| anyhow!("--manifest required"))?);
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;

    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into()))
        .ok_or_else(|| anyhow!("bad root"))?;

    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root).context("open_pass0_only")?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    let neutral = "Describe this screen.";
    let cfg = AttentionPointerConfig::ui_default();

    let mut res_s1 = Vec::new();
    let mut res_fov1x = Vec::new();
    let mut res_fov2x_480 = Vec::new();
    let mut res_fov2x_640 = Vec::new();
    let mut res_fov2x_480_t60 = Vec::new();

    let mut pos_l5_s1 = Vec::new();
    let mut neg_l5_s1 = Vec::new();
    let mut pos_l5_f2x = Vec::new();
    let mut neg_l5_f2x = Vec::new();

    let mut ms_s1_tot = 0.0f64;
    let mut ms_f2x480_tot = 0.0f64;
    let mut ms_f2x640_tot = 0.0f64;

    for scr in &manifest.screens {
        let orig = image::open(&scr.file)?.to_rgb8();
        let (orig_w, orig_h) = orig.dimensions();
        let (img1280, w1280, h1280) = aspect_resize_rgb(&orig, 1280);
        let base1280 = build_baseline(&model, &img1280, neutral)?;
        println!(
            "\nSCREEN {} (orig {}x{}, s1 {}x{}, grid {:?}, targets={}, absent={})",
            scr.id, orig_w, orig_h, w1280, h1280, base1280.grid, scr.targets.len(), scr.absent.len()
        );
        let _ = std::io::stdout().flush();

        let run_foveal = |cx: f32, cy: f32, cw: u32, ch: u32, ow: u32, oh: u32, cue: &str, c: AttentionPointerConfig, bbox: Option<[f32; 4]>| -> Result<(f32, f32, f32, bool, f64)> {
            let tf = Instant::now();
            let (crop_img, x0, y0, acw, ach) = crop_and_zoom(&orig, cx, cy, cw, ch, ow, oh);
            let b_crop = build_baseline(&model, &crop_img, neutral)?;
            let pt = model.pass0_point_with_baseline(&b_crop, cue, c)?;
            let fx = (x0 as f32 + pt.u * acw as f32).min((orig_w - 1) as f32);
            let fy = (y0 as f32 + pt.v * ach as f32).min((orig_h - 1) as f32);
            let covered = bbox.map_or(true, |b| {
                let tcx = 0.5 * (b[0] + b[2]);
                let tcy = 0.5 * (b[1] + b[3]);
                tcx >= x0 as f32 && tcx <= (x0 + acw) as f32 && tcy >= y0 as f32 && tcy <= (y0 + ach) as f32
            });
            Ok((fx, fy, pt.peak_l5_mass, covered, tf.elapsed().as_secs_f64() * 1e3))
        };

        for t in &scr.targets {
            let ts = Instant::now();
            let pt1 = model.pass0_point_with_baseline(&base1280, &t.cue, cfg)?;
            ms_s1_tot += ts.elapsed().as_secs_f64() * 1e3;
            let x1 = (pt1.u * orig_w as f32).min((orig_w - 1) as f32);
            let y1 = (pt1.v * orig_h as f32).min((orig_h - 1) as f32);
            pos_l5_s1.push(pt1.peak_l5_mass);
            res_s1.push(make_res(&scr.id, t, x1, y1, true));

            // Control: 1x native 480x320 crop (same 40 px stride)
            let (fx1, fy1, _, cov1, _) = run_foveal(x1, y1, 480, 320, 480, 320, &t.cue, cfg, Some(t.bbox))?;
            res_fov1x.push(make_res(&scr.id, t, fx1, fy1, cov1));

            // 2x zoom: 480x320 -> 960x640 (20 px native stride!)
            let (fx2, fy2, l5_2, cov2, dt2) = run_foveal(x1, y1, 480, 320, 960, 640, &t.cue, cfg, Some(t.bbox))?;
            ms_f2x480_tot += dt2;
            pos_l5_f2x.push(l5_2);
            res_fov2x_480.push(make_res(&scr.id, t, fx2, fy2, cov2));

            // 2x zoom with tighter t60 centroid
            let mut cfg_t60 = cfg;
            cfg_t60.centroid_rel_threshold = 0.60;
            let (fx2t, fy2t, _, cov2t, _) = run_foveal(x1, y1, 480, 320, 960, 640, &t.cue, cfg_t60, Some(t.bbox))?;
            res_fov2x_480_t60.push(make_res(&scr.id, t, fx2t, fy2t, cov2t));

            // 2x zoom wider context: 640x360 -> 1280x720 (20 px native stride!)
            let (fx3, fy3, _, cov3, dt3) = run_foveal(x1, y1, 640, 360, 1280, 720, &t.cue, cfg, Some(t.bbox))?;
            ms_f2x640_tot += dt3;
            res_fov2x_640.push(make_res(&scr.id, t, fx3, fy3, cov3));
        }

        for a in &scr.absent {
            let pt1 = model.pass0_point_with_baseline(&base1280, &a.cue, cfg)?;
            neg_l5_s1.push(pt1.peak_l5_mass);
            let x1 = (pt1.u * orig_w as f32).min((orig_w - 1) as f32);
            let y1 = (pt1.v * orig_h as f32).min((orig_h - 1) as f32);
            let (_, _, l5_2, _, _) = run_foveal(x1, y1, 480, 320, 960, 640, &a.cue, cfg, None)?;
            neg_l5_f2x.push(l5_2);
        }
    }

    let n = res_s1.len() as f64;
    println!("\n================================================================================");
    println!("PART 1: 2x-ZOOMED CAUSAL-ALIGNED FOVEAL PASS-0 (7 REAL SCREENS, N=75 + 28 ABSENT)");
    println!("================================================================================");
    println!("  Arm                          |      BBoxHit |     Near12px |   MedCtr | Inlier(dx,dy)");
    println!("  --------------------------------------------------------------------------------------");
    summarize("Stage1_1280 (landed base)", &res_s1, false);
    summarize("Fov1x_480 (1:1 crop ctrl)", &res_fov1x, false);
    summarize("Fov2x_480->960 (t40, 20px)", &res_fov2x_480, true);
    summarize("Fov2x_480->960 (t60, 20px)", &res_fov2x_480_t60, false);
    summarize("Fov2x_640->1280 (t40, 20px)", &res_fov2x_640, true);

    let (fa_s1, thr_s1) = fa_at_90r(&pos_l5_s1, &neg_l5_s1);
    let (fa_f2, thr_f2) = fa_at_90r(&pos_l5_f2x, &neg_l5_f2x);
    println!("\n  ABSENT-TARGET HOLD GATE (Peak_L5):");
    println!("    Stage1_1280  AbsAUC={:.4}  FA@90R={:5.1}% (thr={thr_s1:.4})", auroc(&pos_l5_s1, &neg_l5_s1), 100.0 * fa_s1);
    println!("    Fov2x_480    AbsAUC={:.4}  FA@90R={:5.1}% (thr={thr_f2:.4})", auroc(&pos_l5_f2x, &neg_l5_f2x), 100.0 * fa_f2);
    println!(
        "\n  MEAN LATENCY / QUERY: Stage1={:.1}ms | Fov2x_480(crop+ViT+2xP0)={:.1}ms | Fov2x_640={:.1}ms",
        ms_s1_tot / n, ms_f2x480_tot / n, ms_f2x640_tot / n
    );
    println!("\nUI_FOVEAL2X_PROBE_OK");
    Ok(())
}
