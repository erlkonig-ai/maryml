//! Real-App & Real-Browser Evaluation of Landed `mary::models::inkling2_loop::attention_pointer` (Goal `63ce11db`).
//!
//! Calls the exact landed production API (`MiniModel::pass0_neutral_baseline` +
//! `MiniModel::pass0_point_with_baseline`, `mary 283e40aa`) on unmodified production
//! GORBIE / Erlkönig screenshots and headless-Firefox `1280x720` browser pages
//! (zero extra weights, zero training, strictly zero sampled tokens, zero live input).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use image::imageops::FilterType;
use image::{Rgb, RgbImage};
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attention_pointer::{
    AttentionPointerConfig, Pass0NeutralBaseline,
};
use mary::models::inkling2_loop::session::MiniModel;
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use serde::{Deserialize, Serialize};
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
    bbox: [f32; 4], // [x0, y0, x1, y1] in original image pixels
}

#[derive(Deserialize)]
struct AbsentSpec {
    name: String,
    cue: String,
}

#[derive(Clone, Serialize)]
struct TargetResult {
    screen: String,
    name: String,
    cat: String,
    cue: String,
    bbox: [f32; 4],
    pred_px: [f32; 2],
    hit: bool,
    near12: bool,
    edge_err_px: f32,
    center_err_px: f32,
    peak_p0: f32,
    peak_l17: f32,
    ms: f64,
}

#[derive(Clone, Serialize)]
struct AbsentResult {
    screen: String,
    name: String,
    cue: String,
    pred_px: [f32; 2],
    peak_p0: f32,
    peak_l17: f32,
    ms: f64,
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
    let resized = image::imageops::resize(img, nw, nh, FilterType::CatmullRom);
    (resized, nw as usize, nh as usize)
}

fn edge_dist(px: f32, py: f32, b: [f32; 4]) -> f32 {
    let dx = if px < b[0] {
        b[0] - px
    } else if px > b[2] {
        px - b[2]
    } else {
        0.0
    };
    let dy = if py < b[1] {
        b[1] - py
    } else if py > b[3] {
        py - b[3]
    } else {
        0.0
    };
    (dx * dx + dy * dy).sqrt()
}

fn center_dist(px: f32, py: f32, b: [f32; 4]) -> f32 {
    let cx = 0.5 * (b[0] + b[2]);
    let cy = 0.5 * (b[1] + b[3]);
    ((px - cx).powi(2) + (py - cy).powi(2)).sqrt()
}

fn median(mut xs: Vec<f32>) -> f32 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn auroc(pos: &[f32], neg: &[f32]) -> f32 {
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n {
                wins += 1.0;
            } else if p == n {
                wins += 0.5;
            }
        }
    }
    (wins / (pos.len() as f64 * neg.len() as f64)) as f32
}

fn fa_at_90r(pos: &[f32], neg: &[f32]) -> (f32, f32) {
    if pos.is_empty() || neg.is_empty() {
        return (1.0, 0.0);
    }
    let mut sp = pos.to_vec();
    sp.sort_by(|a, b| a.total_cmp(b));
    // Threshold where at least 90% of positives are >= thr
    let idx = ((sp.len() as f64 * 0.10).floor() as usize).min(sp.len() - 1);
    let thr = sp[idx];
    let fa = neg.iter().filter(|&&n| n >= thr).count() as f32 / neg.len() as f32;
    (fa, thr)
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
                if y >= 0 && y < h as i32 {
                    img.put_pixel(x as u32, y as u32, col);
                }
            }
        }
        for y in y0..=y1 {
            for x in [x0 + t, x1 - t] {
                if x >= 0 && x < w as i32 {
                    img.put_pixel(x as u32, y as u32, col);
                }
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
                let xx = x + dx;
                let yy = y + dy;
                if xx >= 0 && xx < w as i32 && yy >= 0 && yy < h as i32 {
                    img.put_pixel(xx as u32, yy as u32, col);
                }
            }
        }
    }
}

fn draw_crosshair(img: &mut RgbImage, px: f32, py: f32, col: Rgb<u8>) {
    let (w, h) = img.dimensions();
    let cx = px.round() as i32;
    let cy = py.round() as i32;
    for d in -10..=10 {
        for t in -1..=1 {
            let x1 = cx + d;
            let y1 = cy + t;
            if x1 >= 0 && x1 < w as i32 && y1 >= 0 && y1 < h as i32 {
                img.put_pixel(x1 as u32, y1 as u32, col);
            }
            let x2 = cx + t;
            let y2 = cy + d;
            if x2 >= 0 && x2 < w as i32 && y2 >= 0 && y2 < h as i32 {
                img.put_pixel(x2 as u32, y2 as u32, col);
            }
        }
    }
}

fn summarize_arm(name: &str, targets: &[TargetResult], absents: &[AbsentResult]) {
    let n = targets.len();
    let hits = targets.iter().filter(|r| r.hit).count();
    let near = targets.iter().filter(|r| r.near12).count();
    let med_c = median(targets.iter().map(|r| r.center_err_px).collect());
    let med_e = median(targets.iter().map(|r| r.edge_err_px).collect());
    let med_ms = median(targets.iter().map(|r| r.ms as f32).collect());
    let pos_p0: Vec<f32> = targets.iter().map(|r| r.peak_p0).collect();
    let neg_p0: Vec<f32> = absents.iter().map(|r| r.peak_p0).collect();
    let auc = auroc(&pos_p0, &neg_p0);
    let (fa90, thr90) = fa_at_90r(&pos_p0, &neg_p0);

    println!(
        "\n=== ARM {name} (N_present={n}, N_absent={}) ===",
        absents.len()
    );
    println!(
        "  OVERALL: BBoxHit={hits}/{n} ({:.1}%)  Near12px={near}/{n} ({:.1}%)  MedCenterErr={med_c:.1}px  MedEdgeErr={med_e:.1}px  MedMs={med_ms:.1}ms  P0AbsAUC={auc:.4}  FA@90R={:.1}% (thr={thr90:.4})",
        100.0 * hits as f64 / n as f64,
        100.0 * near as f64 / n as f64,
        100.0 * fa90 as f64
    );

    let mut by_cat: BTreeMap<&str, Vec<&TargetResult>> = BTreeMap::new();
    for r in targets {
        by_cat.entry(r.cat.as_str()).or_default().push(r);
    }
    println!("  BY_CATEGORY:");
    for (cat, rs) in &by_cat {
        let ch = rs.iter().filter(|r| r.hit).count();
        let cn = rs.iter().filter(|r| r.near12).count();
        let mc = median(rs.iter().map(|r| r.center_err_px).collect());
        println!(
            "    {:12}  BBoxHit={:2}/{:2} ({:5.1}%)  Near12={:2}/{:2} ({:5.1}%)  MedCtr={:5.1}px",
            cat,
            ch,
            rs.len(),
            100.0 * ch as f64 / rs.len() as f64,
            cn,
            rs.len(),
            100.0 * cn as f64 / rs.len() as f64,
            mc
        );
    }

    let mut by_scr: BTreeMap<&str, Vec<&TargetResult>> = BTreeMap::new();
    for r in targets {
        by_scr.entry(r.screen.as_str()).or_default().push(r);
    }
    println!("  BY_SCREEN:");
    for (scr, rs) in &by_scr {
        let sh = rs.iter().filter(|r| r.hit).count();
        let sn = rs.iter().filter(|r| r.near12).count();
        let mc = median(rs.iter().map(|r| r.center_err_px).collect());
        let sc_pos: Vec<f32> = rs.iter().map(|r| r.peak_p0).collect();
        let sc_neg: Vec<f32> = absents
            .iter()
            .filter(|a| a.screen == *scr)
            .map(|a| a.peak_p0)
            .collect();
        let sauc = auroc(&sc_pos, &sc_neg);
        println!(
            "    {:28}  BBoxHit={:2}/{:2} ({:5.1}%)  Near12={:2}/{:2} ({:5.1}%)  MedCtr={:5.1}px  AbsAUC={:.4}",
            scr,
            sh,
            rs.len(),
            100.0 * sh as f64 / rs.len() as f64,
            sn,
            rs.len(),
            100.0 * sn as f64 / rs.len() as f64,
            mc,
            sauc
        );
    }

    println!("  MISSES:");
    for r in targets.iter().filter(|r| !r.hit) {
        println!(
            "    MISS {:26} {:18} [{}] pred=({:.0},{:.0}) bbox=[{:.0},{:.0},{:.0},{:.0}] edge={:.1}px ctr={:.1}px p0={:.4} l17={:.4}",
            r.screen,
            r.name,
            r.cat,
            r.pred_px[0],
            r.pred_px[1],
            r.bbox[0],
            r.bbox[1],
            r.bbox[2],
            r.bbox[3],
            r.edge_err_px,
            r.center_err_px,
            r.peak_p0,
            r.peak_l17
        );
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(
        arg(&args, "--pile")
            .or_else(|| std::env::var("PILE").ok())
            .context("pass --pile <path>")?,
    );
    let manifest_path = PathBuf::from(arg(&args, "--manifest").context("pass --manifest <json>")?);
    let out_dir = PathBuf::from(arg(&args, "--out-dir").context("pass --out-dir <dir>")?);
    std::fs::create_dir_all(&out_dir)?;

    let model_col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex =
        arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());

    let manifest: Manifest =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;

    println!("=== REAL-APP & REAL-BROWSER EVALUATION OF LANDED `attention_pointer` (63ce11db) ===");
    println!("  Strictly non-sampling (0 generated tokens, 0 extra weights, open_pass0_only 18/48 visits)");
    println!("  Using exact landed MiniModel::pass0_neutral_baseline + pass0_point_with_baseline (mary 283e40aa)");

    let model_col = parse_collection_handle(&model_col_str)?;
    let root = Id::from_hex(&root_hex).context("parse root id")?;
    let t_open = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile_path, model_col, root)?);
    let geom = model.vision_geometry()?;
    println!(
        "MINI_PASS0_OPENED ms={:.1} tile_px={}",
        t_open.elapsed().as_secs_f64() * 1000.0,
        geom.tile()
    );

    let cfg_nsub = AttentionPointerConfig::ui_default();
    let cfg_nosub = AttentionPointerConfig {
        centroid_rel_threshold: 0.60,
        prefer_l17_with_baseline: false,
    };

    let mut res_960_t = Vec::new();
    let mut res_960_a = Vec::new();
    let mut res_1280_t = Vec::new();
    let mut res_1280_a = Vec::new();
    let mut res_nosub_t = Vec::new();
    let mut res_nosub_a = Vec::new();

    for sc in &manifest.screens {
        let orig = image::open(&sc.file)
            .with_context(|| format!("open {}", sc.file))?
            .to_rgb8();
        let (ow, oh) = orig.dimensions();

        for &max_side in &[960u32, 1280u32] {
            let (resized, rw, rh) = aspect_resize_rgb(&orig, max_side);
            let tok = preprocess(
                geom,
                Raster {
                    width: rw,
                    height: rh,
                    pixels: Pixels::Rgb8(resized.as_raw()),
                },
            )
            .map_err(|e| anyhow::anyhow!("preprocess {}: {e}", sc.id))?;
            let t_base = Instant::now();
            let base =
                model.pass0_neutral_baseline(&tok, rw, rh, "Describe this screen.")?;
            let base_ms = t_base.elapsed().as_secs_f64() * 1000.0;
            println!(
                "SCREEN {} orig={}x{} proc={}x{} grid={:?} ({} tok) baseline_ms={:.1}",
                sc.id,
                ow,
                oh,
                rw,
                rh,
                base.grid,
                base.grid.0 * base.grid.1,
                base_ms
            );

            let zero_base = if max_side == 1280 {
                let n = base.grid.0 * base.grid.1;
                Some(Pass0NeutralBaseline {
                    grid: base.grid,
                    image_width: base.image_width,
                    image_height: base.image_height,
                    tile_px: base.tile_px,
                    feats: base.feats.clone(),
                    p0_mean_map: vec![0.0; n],
                    l17_map: vec![0.0; n],
                })
            } else {
                None
            };

            let mut vis = if max_side == 1280 {
                Some(orig.clone())
            } else {
                None
            };

            for t in &sc.targets {
                let tq = Instant::now();
                let pt = model.pass0_point_with_baseline(&base, &t.cue, cfg_nsub)?;
                let ms = tq.elapsed().as_secs_f64() * 1000.0;
                let px = pt.u * ow as f32;
                let py = pt.v * oh as f32;
                let e_err = edge_dist(px, py, t.bbox);
                let c_err = center_dist(px, py, t.bbox);
                let hit = e_err <= 0.0;
                let near12 = e_err <= 12.0;
                let tr = TargetResult {
                    screen: sc.id.clone(),
                    name: t.name.clone(),
                    cat: t.cat.clone(),
                    cue: t.cue.clone(),
                    bbox: t.bbox,
                    pred_px: [px, py],
                    hit,
                    near12,
                    edge_err_px: e_err,
                    center_err_px: c_err,
                    peak_p0: pt.peak_p0_mass,
                    peak_l17: pt.peak_l17_mass,
                    ms,
                };
                if max_side == 960 {
                    res_960_t.push(tr);
                } else {
                    if let Some(ref mut vimg) = vis {
                        draw_rect(vimg, t.bbox, Rgb([0, 200, 60]), 2);
                        if hit {
                            draw_crosshair(vimg, px, py, Rgb([0, 210, 255]));
                        } else {
                            let cx = 0.5 * (t.bbox[0] + t.bbox[2]);
                            let cy = 0.5 * (t.bbox[1] + t.bbox[3]);
                            draw_line(vimg, px, py, cx, cy, Rgb([255, 40, 200]));
                            draw_crosshair(vimg, px, py, Rgb([255, 40, 200]));
                        }
                    }
                    res_1280_t.push(tr);
                }

                if let Some(ref zb) = zero_base {
                    let tq0 = Instant::now();
                    let pt0 = model.pass0_point_with_baseline(zb, &t.cue, cfg_nosub)?;
                    let ms0 = tq0.elapsed().as_secs_f64() * 1000.0;
                    let px0 = pt0.u * ow as f32;
                    let py0 = pt0.v * oh as f32;
                    let e0 = edge_dist(px0, py0, t.bbox);
                    let c0 = center_dist(px0, py0, t.bbox);
                    res_nosub_t.push(TargetResult {
                        screen: sc.id.clone(),
                        name: t.name.clone(),
                        cat: t.cat.clone(),
                        cue: t.cue.clone(),
                        bbox: t.bbox,
                        pred_px: [px0, py0],
                        hit: e0 <= 0.0,
                        near12: e0 <= 12.0,
                        edge_err_px: e0,
                        center_err_px: c0,
                        peak_p0: pt0.peak_p0_mass,
                        peak_l17: pt0.peak_l17_mass,
                        ms: ms0,
                    });
                }
            }

            if let Some(vimg) = vis {
                vimg.save(out_dir.join(format!("pred_1280_{}.png", sc.id)))?;
            }

            for a in &sc.absent {
                let tq = Instant::now();
                let pt = model.pass0_point_with_baseline(&base, &a.cue, cfg_nsub)?;
                let ms = tq.elapsed().as_secs_f64() * 1000.0;
                let ar = AbsentResult {
                    screen: sc.id.clone(),
                    name: a.name.clone(),
                    cue: a.cue.clone(),
                    pred_px: [pt.u * ow as f32, pt.v * oh as f32],
                    peak_p0: pt.peak_p0_mass,
                    peak_l17: pt.peak_l17_mass,
                    ms,
                };
                if max_side == 960 {
                    res_960_a.push(ar);
                } else {
                    res_1280_a.push(ar);
                }

                if let Some(ref zb) = zero_base {
                    let tq0 = Instant::now();
                    let pt0 = model.pass0_point_with_baseline(zb, &a.cue, cfg_nosub)?;
                    let ms0 = tq0.elapsed().as_secs_f64() * 1000.0;
                    res_nosub_a.push(AbsentResult {
                        screen: sc.id.clone(),
                        name: a.name.clone(),
                        cue: a.cue.clone(),
                        pred_px: [pt0.u * ow as f32, pt0.v * oh as f32],
                        peak_p0: pt0.peak_p0_mass,
                        peak_l17: pt0.peak_l17_mass,
                        ms: ms0,
                    });
                }
            }
        }
    }

    summarize_arm("NoSub_1280 (raw Pass0(3v))", &res_nosub_t, &res_nosub_a);
    summarize_arm("NSub_960 (landed ui_default)", &res_960_t, &res_960_a);
    summarize_arm("NSub_1280 (landed ui_default)", &res_1280_t, &res_1280_a);

    #[derive(Serialize)]
    struct Dump {
        nosub_1280_targets: Vec<TargetResult>,
        nosub_1280_absents: Vec<AbsentResult>,
        nsub_960_targets: Vec<TargetResult>,
        nsub_960_absents: Vec<AbsentResult>,
        nsub_1280_targets: Vec<TargetResult>,
        nsub_1280_absents: Vec<AbsentResult>,
    }
    let dump = Dump {
        nosub_1280_targets: res_nosub_t,
        nosub_1280_absents: res_nosub_a,
        nsub_960_targets: res_960_t,
        nsub_960_absents: res_960_a,
        nsub_1280_targets: res_1280_t,
        nsub_1280_absents: res_1280_a,
    };
    std::fs::write(out_dir.join("results.json"), serde_json::to_string_pretty(&dump)?)?;
    println!("\nREAL_APP_EVAL_OK");
    Ok(())
}
