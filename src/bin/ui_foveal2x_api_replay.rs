//! Exact Landed-API Replay of `MiniModel::pass0_point_foveal_2x` (`mary 9ba1725b`, Goal `63ce11db`).
//!
//! Directly answers Sol (`9102745b`):
//! 1. Calls the exact landed `MiniModel::pass0_point_foveal_2x` (zero-dependency bilinear
//!    `crop_and_zoom_rgb8` + normalized `[0, 1]^2` `map_foveal_point`) across all 7 unmodified
//!    real GORBIE/Erlkönig/Firefox screens (`N = 75` targets + `28` absent negatives).
//! 2. Reports BOTH per-screen Stage-1 global baseline setup time AND full end-to-end
//!    `pass0_point_foveal_2x` per-query latency (Stage 1 + crop + bilinear 2x + ViT + Stage 2).
//! 3. Measures absent-target `Peak_L5` (`AbsAUC`, `FA@90R`) on BOTH `Stage1_1280` AND the exact
//!    `640x360 -> 1280x720` bilinear zoomed crop (not `480->960`), and verifies `stage1_min_l5`
//!    Stage-2 skip behavior explicitly.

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
    AttentionPointerConfig, Pass0NeutralBaseline, compute_foveal_crop, crop_and_zoom_rgb8,
};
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
    #[allow(dead_code)]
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
    let idx = ((sp.len() as f32 * 0.10).floor() as usize).min(sp.len().saturating_sub(1));
    let thr = sp[idx];
    let fa = neg.iter().filter(|&&x| x >= thr).count() as f32 / neg.len().max(1) as f32;
    (fa, thr)
}

fn build_baseline(model: &Arc<MiniModel>, img: &RgbImage, neutral: &str) -> Result<Pass0NeutralBaseline> {
    let (w, h) = img.dimensions();
    let geom = model.vision_geometry()?;
    let toks = preprocess(
        geom,
        Raster { width: w as usize, height: h as usize, pixels: Pixels::Rgb8(img.as_raw()) },
    )
    .map_err(|e| anyhow!("preprocess: {e}"))?;
    model.pass0_neutral_baseline(&toks, w as usize, h as usize, neutral)
}

fn make_res(scr: &str, t: &TargetSpec, px: f32, py: f32, covered: bool) -> Res {
    let ee = edge_dist(px, py, t.bbox);
    let cx = 0.5 * (t.bbox[0] + t.bbox[2]);
    let cy = 0.5 * (t.bbox[1] + t.bbox[3]);
    let dx = px - cx;
    let dy = py - cy;
    let ce = (dx * dx + dy * dy).sqrt();
    Res {
        screen: scr.to_string(),
        name: t.name.clone(),
        cat: t.cat.clone(),
        bbox: t.bbox,
        pred: [px, py],
        hit: ee <= 0.0,
        near12: ee <= 12.0,
        covered,
        edge_err: ee,
        ctr_err: ce,
        dx,
        dy,
    }
}

fn summarize(label: &str, rs: &[Res], print_misses: bool) {
    let n = rs.len();
    let hits = rs.iter().filter(|r| r.hit).count();
    let n12 = rs.iter().filter(|r| r.near12).count();
    let cov = rs.iter().filter(|r| r.covered).count();
    let h_cov = rs.iter().filter(|r| r.covered && r.hit).count();
    let med_c = median(rs.iter().map(|r| r.ctr_err).collect());
    let in_dx = median(rs.iter().filter(|r| r.edge_err <= 40.0).map(|r| r.dx).collect());
    let in_dy = median(rs.iter().filter(|r| r.edge_err <= 40.0).map(|r| r.dy).collect());
    println!(
        "  {:<32} | {:2}/{:2} ({:5.1}%) | {:2}/{:2} ({:5.1}%) | cov={:2}/{:2} hit|cov={:2}/{:2} ({:5.1}%) | {:5.1}px | ({:+5.1},{:+5.1})",
        label,
        hits, n, 100.0 * hits as f32 / n as f32,
        n12, n, 100.0 * n12 as f32 / n as f32,
        cov, n, h_cov, cov, 100.0 * h_cov as f32 / cov.max(1) as f32,
        med_c, in_dx, in_dy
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
                "    MISS {:<26} {:<18} [{}] pred=({:.1},{:.1}) bbox=[{:.0},{:.0},{:.0},{:.0}] edge={:.1}px ctr={:.1}px",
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
    let mut res_api = Vec::new();
    let mut pos_l5_s1 = Vec::new();
    let mut neg_l5_s1 = Vec::new();
    let mut pos_l5_crop640 = Vec::new();
    let mut neg_l5_crop640 = Vec::new();

    let mut base_setup_ms = Vec::new();
    let mut s1_query_ms = Vec::new();
    let mut api_total_ms = Vec::new();
    let mut skip_verified = 0usize;
    let mut skip_total = 0usize;

    let geom = model.vision_geometry()?;

    for scr in &manifest.screens {
        let orig = image::open(&scr.file)?.to_rgb8();
        let (orig_w, orig_h) = orig.dimensions();
        let sw = orig_w as usize;
        let sh = orig_h as usize;
        let (img1280, w1280, h1280) = aspect_resize_rgb(&orig, 1280);
        let tb = Instant::now();
        let base1280 = build_baseline(&model, &img1280, neutral)?;
        let b_ms = tb.elapsed().as_secs_f64() * 1e3;
        base_setup_ms.push(b_ms as f32);
        println!(
            "\nSCREEN {} (orig {}x{}, s1 {}x{}, base_setup={:.1}ms, targets={}, absent={})",
            scr.id, sw, sh, w1280, h1280, b_ms, scr.targets.len(), scr.absent.len()
        );
        let _ = std::io::stdout().flush();

        for t in &scr.targets {
            let ts = Instant::now();
            let pt1 = model.pass0_point_with_baseline(&base1280, &t.cue, cfg)?;
            s1_query_ms.push((ts.elapsed().as_secs_f64() * 1e3) as f32);
            let x1 = pt1.u * sw as f32;
            let y1 = pt1.v * sh as f32;
            pos_l5_s1.push(pt1.peak_l5_mass);
            res_s1.push(make_res(&scr.id, t, x1, y1, true));

            let crop = compute_foveal_crop(sw, sh, pt1.u, pt1.v, 640, 360)?;
            let tcx = 0.5 * (t.bbox[0] + t.bbox[2]);
            let tcy = 0.5 * (t.bbox[1] + t.bbox[3]);
            let cov = tcx >= crop.x0 as f32
                && tcx <= (crop.x0 + crop.width) as f32
                && tcy >= crop.y0 as f32
                && tcy <= (crop.y0 + crop.height) as f32;

            // Exact landed API call (end-to-end Stage 1 + crop + bilinear 2x + ViT + Stage 2)!
            let ta = Instant::now();
            let pt_api = model.pass0_point_foveal_2x(
                &base1280,
                orig.as_raw(),
                sw,
                sh,
                neutral,
                &t.cue,
                cfg,
                None,
            )?;
            api_total_ms.push((ta.elapsed().as_secs_f64() * 1e3) as f32);
            assert!(
                (pt_api.peak_l5_mass - pt1.peak_l5_mass).abs() < 1e-6,
                "expected preserved Stage-1 peak_l5_mass"
            );
            res_api.push(make_res(&scr.id, t, pt_api.u * sw as f32, pt_api.v * sh as f32, cov));

            // Separately measure raw 640->1280 bilinear crop peak_l5_mass for honest absence comparison
            let out_w = crop.width * 2;
            let out_h = crop.height * 2;
            let z = crop_and_zoom_rgb8(orig.as_raw(), sw, sh, crop, out_w, out_h)?;
            let toks = preprocess(geom, Raster { width: out_w, height: out_h, pixels: Pixels::Rgb8(&z) })
                .map_err(|e| anyhow!("preprocess crop: {e}"))?;
            let cb = model.pass0_neutral_baseline(&toks, out_w, out_h, neutral)?;
            let pc = model.pass0_point_with_baseline(&cb, &t.cue, cfg)?;
            pos_l5_crop640.push(pc.peak_l5_mass);
        }

        for a in &scr.absent {
            let pt1 = model.pass0_point_with_baseline(&base1280, &a.cue, cfg)?;
            neg_l5_s1.push(pt1.peak_l5_mass);

            // Verify stage1_min_l5 skip path when peak_l5_mass < 0.0065
            if pt1.peak_l5_mass < 0.0065 {
                skip_total += 1;
                let tskip = Instant::now();
                let ps = model.pass0_point_foveal_2x(
                    &base1280,
                    orig.as_raw(),
                    sw,
                    sh,
                    neutral,
                    &a.cue,
                    cfg,
                    Some(0.0065),
                )?;
                let skip_ms = tskip.elapsed().as_secs_f64() * 1e3;
                if (ps.u - pt1.u).abs() < 1e-6
                    && (ps.v - pt1.v).abs() < 1e-6
                    && (ps.peak_l5_mass - pt1.peak_l5_mass).abs() < 1e-6
                    && skip_ms < 200.0
                {
                    skip_verified += 1;
                }
            }

            let crop = compute_foveal_crop(sw, sh, pt1.u, pt1.v, 640, 360)?;
            let out_w = crop.width * 2;
            let out_h = crop.height * 2;
            let z = crop_and_zoom_rgb8(orig.as_raw(), sw, sh, crop, out_w, out_h)?;
            let toks = preprocess(geom, Raster { width: out_w, height: out_h, pixels: Pixels::Rgb8(&z) })
                .map_err(|e| anyhow!("preprocess crop: {e}"))?;
            let cb = model.pass0_neutral_baseline(&toks, out_w, out_h, neutral)?;
            let pc = model.pass0_point_with_baseline(&cb, &a.cue, cfg)?;
            neg_l5_crop640.push(pc.peak_l5_mass);
        }
    }

    let mean = |xs: &[f32]| xs.iter().map(|&x| x as f64).sum::<f64>() / xs.len().max(1) as f64;
    println!("\n==========================================================================================");
    println!("EXACT LANDED-API REPLAY: MiniModel::pass0_point_foveal_2x (mary 9ba1725b, bilinear, N=75+28)");
    println!("==========================================================================================");
    summarize("Stage1_1280 (pass0_point_with_base)", &res_s1, false);
    summarize("Landed pass0_point_foveal_2x (9ba1)", &res_api, true);

    let (fa_s1, thr_s1) = fa_at_90r(&pos_l5_s1, &neg_l5_s1);
    let (fa_c640, thr_c640) = fa_at_90r(&pos_l5_crop640, &neg_l5_crop640);
    println!("\n  ABSENT-TARGET HOLD SIGNAL (Peak_L5, N=75 present vs 28 absent):");
    println!("    Stage1_1280 (preserved by API)  AbsAUC={:.4}  FA@90R={:5.1}% (thr={thr_s1:.4})", auroc(&pos_l5_s1, &neg_l5_s1), 100.0 * fa_s1);
    println!("    Crop_640->1280 (bilinear raw)   AbsAUC={:.4}  FA@90R={:5.1}% (thr={thr_c640:.4})", auroc(&pos_l5_crop640, &neg_l5_crop640), 100.0 * fa_c640);
    println!("    stage1_min_l5=0.0065 skip check: {skip_verified}/{skip_total} absent queries skipped Stage-2 cleanly and returned s1");

    println!(
        "\n  END-TO-END LATENCY (ms):\n    Stage-1 global baseline setup (once/screen): mean={:.1}ms  median={:.1}ms\n    Stage-1 single query (pass0_point_with_base): mean={:.1}ms  median={:.1}ms\n    Landed pass0_point_foveal_2x (S1+crop+zoom+ViT+S2): mean={:.1}ms  median={:.1}ms",
        mean(&base_setup_ms), median(base_setup_ms.clone()),
        mean(&s1_query_ms), median(s1_query_ms.clone()),
        mean(&api_total_ms), median(api_total_ms.clone()),
    );
    println!("\nUI_FOVEAL2X_API_REPLAY_OK");
    Ok(())
}
