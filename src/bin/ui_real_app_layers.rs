//! Real-App & Real-Browser Per-Layer Pass-0 Ablation (`L5 p0`, `L11 p0`, `L17 p0`, `Pass0(3v)`)
//! for `mary::models::inkling2_loop::attention_pointer` (Goal `63ce11db`).
//!
//! Strictly non-sampling (0 generated tokens, 0 extra weights, `open_pass0_only` 18/48 visits,
//! zero live input). Extracts all 3 Pass-0 visits from the exact same forward pass per query so
//! every layer comparison is 100% matched.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use image::imageops::FilterType;
use image::{Rgb, RgbImage};
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attention_pointer::{
    AttentionPointerConfig, centroid_3x3_local, neutral_subtract_map,
};
use mary::models::inkling2_loop::chat::Marker;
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
    bbox: [f32; 4],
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
    bbox: [f32; 4],
    pred_px: [f32; 2],
    hit: bool,
    near12: bool,
    edge_err_px: f32,
    center_err_px: f32,
    dx_px: f32,
    dy_px: f32,
    peak: f32,
}

#[derive(Clone, Serialize)]
struct AbsentResult {
    screen: String,
    name: String,
    peak: f32,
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
    let mut sp = pos.to_vec();
    sp.sort_by(|a, b| a.total_cmp(b));
    let idx = ((sp.len() as f64 * 0.10).floor() as usize).min(sp.len() - 1);
    let thr = sp[idx];
    let fa = neg.iter().filter(|&&n| n >= thr).count() as f32 / neg.len() as f32;
    (fa, thr)
}

fn run_visits(
    model: &Arc<MiniModel>,
    feats: &[f32],
    n_tok: usize,
    prompt_text: &str,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let sys_ids = model
        .content_tokenizer()
        .encode("Thinking effort level: 0", false)
        .map_err(|e| anyhow!("encode sys: {e}"))?
        .get_ids()
        .to_vec();
    let q_ids = model
        .content_tokenizer()
        .encode(prompt_text, false)
        .map_err(|e| anyhow!("encode q: {e}"))?
        .get_ids()
        .to_vec();
    let img_id = model.image_token_id();
    let mut ids = Vec::with_capacity(sys_ids.len() + n_tok + q_ids.len() + 10);
    ids.push(Marker::MessageSystem.id());
    ids.push(Marker::ContentText.id());
    ids.extend_from_slice(&sys_ids);
    ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id());
    ids.push(Marker::ContentImage.id());
    let ks = ids.len();
    ids.extend(std::iter::repeat_n(img_id, n_tok));
    let ke = ids.len();
    ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id());
    ids.push(Marker::ContentText.id());
    let qs = ids.len();
    ids.extend_from_slice(&q_ids);
    let qe = ids.len();
    ids.push(Marker::EndMessage.id());

    let visits = model.probe_image_attention_pass0(&ids, feats, ks..ke, qs..qe)?;
    let mut l5 = None;
    let mut l11 = None;
    let mut l17 = None;
    for v in visits {
        match v.layer {
            5 => l5 = Some(v.mean_head_mass),
            11 => l11 = Some(v.mean_head_mass),
            17 => l17 = Some(v.mean_head_mass),
            _ => {}
        }
    }
    Ok((
        l5.ok_or_else(|| anyhow!("missing L5 p0"))?,
        l11.ok_or_else(|| anyhow!("missing L11 p0"))?,
        l17.ok_or_else(|| anyhow!("missing L17 p0"))?,
    ))
}

fn mean2(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(&x, &y)| 0.5 * (x + y)).collect()
}

fn mean3(a: &[f32], b: &[f32], c: &[f32]) -> Vec<f32> {
    a.iter()
        .zip(b)
        .zip(c)
        .map(|((&x, &y), &z)| (x + y + z) / 3.0)
        .collect()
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

fn summarize(name: &str, targets: &[TargetResult], absents: &[AbsentResult], print_misses: bool) {
    let n = targets.len();
    let hits = targets.iter().filter(|r| r.hit).count();
    let near = targets.iter().filter(|r| r.near12).count();
    let med_c = median(targets.iter().map(|r| r.center_err_px).collect());
    let inlier_dx = median(
        targets
            .iter()
            .filter(|r| r.edge_err_px < 80.0)
            .map(|r| r.dx_px)
            .collect(),
    );
    let inlier_dy = median(
        targets
            .iter()
            .filter(|r| r.edge_err_px < 80.0)
            .map(|r| r.dy_px)
            .collect(),
    );
    let pos: Vec<f32> = targets.iter().map(|r| r.peak).collect();
    let neg: Vec<f32> = absents.iter().map(|r| r.peak).collect();
    let auc = auroc(&pos, &neg);
    let (fa90, thr90) = fa_at_90r(&pos, &neg);

    println!(
        "\n=== {name} (N={n}, A={}) ===",
        absents.len()
    );
    println!(
        "  OVERALL: BBoxHit={hits}/{n} ({:.1}%)  Near12={near}/{n} ({:.1}%)  MedCtr={med_c:.1}px  InlierMed(dx,dy)=({inlier_dx:+.1},{inlier_dy:+.1})  AbsAUC={auc:.4}  FA@90R={:.1}% (thr={thr90:.4})",
        100.0 * hits as f64 / n as f64,
        100.0 * near as f64 / n as f64,
        100.0 * fa90 as f64
    );

    let mut by_cat: BTreeMap<&str, Vec<&TargetResult>> = BTreeMap::new();
    for r in targets {
        by_cat.entry(r.cat.as_str()).or_default().push(r);
    }
    print!("  CATS:");
    for (cat, rs) in &by_cat {
        let ch = rs.iter().filter(|r| r.hit).count();
        print!("  {}={}/{}({:.0}%)", cat, ch, rs.len(), 100.0 * ch as f64 / rs.len() as f64);
    }
    println!();

    let mut by_scr: BTreeMap<&str, Vec<&TargetResult>> = BTreeMap::new();
    for r in targets {
        by_scr.entry(r.screen.as_str()).or_default().push(r);
    }
    for (scr, rs) in &by_scr {
        let sh = rs.iter().filter(|r| r.hit).count();
        let sn = rs.iter().filter(|r| r.near12).count();
        let mc = median(rs.iter().map(|r| r.center_err_px).collect());
        println!(
            "    {:28} BBoxHit={:2}/{:2} ({:5.1}%)  Near12={:2}/{:2} ({:5.1}%)  MedCtr={:5.1}px",
            scr,
            sh,
            rs.len(),
            100.0 * sh as f64 / rs.len() as f64,
            sn,
            rs.len(),
            100.0 * sn as f64 / rs.len() as f64,
            mc
        );
    }

    if print_misses {
        println!("  MISSES:");
        for r in targets.iter().filter(|r| !r.hit) {
            println!(
                "    MISS {:26} {:18} [{}] pred=({:.0},{:.0}) bbox=[{:.0},{:.0},{:.0},{:.0}] edge={:.1}px ctr={:.1}px peak={:.4}",
                r.screen, r.name, r.cat, r.pred_px[0], r.pred_px[1],
                r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3],
                r.edge_err_px, r.center_err_px, r.peak
            );
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(
        arg(&args, "--pile")
            .or_else(|| std::env::var("PILE").ok())
            .context("pass --pile")?,
    );
    let manifest_path = PathBuf::from(arg(&args, "--manifest").context("pass --manifest")?);
    let out_dir = PathBuf::from(arg(&args, "--out-dir").context("pass --out-dir")?);
    std::fs::create_dir_all(&out_dir)?;

    let model_col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex =
        arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let manifest: Manifest =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;

    println!("=== REAL-APP PER-LAYER PASS-0 ABLATION (L5 / L11 / L17 / P0(3v) / L11+L17, max_side=1280) ===");
    println!("  Strictly non-sampling (0 generated tokens, 0 extra weights, open_pass0_only 18/48 visits)");

    let model_col = parse_collection_handle(&model_col_str)?;
    let root = Id::from_hex(&root_hex).context("parse root id")?;
    let t_open = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile_path, model_col, root)?);
    let geom = model.vision_geometry()?;
    let tile_px = geom.tile();
    println!("MINI_PASS0_OPENED ms={:.1} tile_px={tile_px}", t_open.elapsed().as_secs_f64() * 1000.0);

    let arm_names = [
        "NSub_L5_t60",
        "NSub_L11_t60",
        "NSub_L17_t60",
        "NSub_L11+L17_t60",
        "NSub_P0(3v)_t60",
        "NSub_P0(3v)_t40",
        "NSub_P0(3v)_t25",
        "NSub_L5+L11_t60",
        "NSub_L11_t40",
    ];
    let mut t_res: Vec<Vec<TargetResult>> = vec![Vec::new(); arm_names.len()];
    let mut a_res: Vec<Vec<AbsentResult>> = vec![Vec::new(); arm_names.len()];

    for sc in &manifest.screens {
        let orig = image::open(&sc.file)?.to_rgb8();
        let (ow, oh) = orig.dimensions();
        let (resized, rw, rh) = aspect_resize_rgb(&orig, 1280);
        let tok = preprocess(
            geom,
            Raster {
                width: rw,
                height: rh,
                pixels: Pixels::Rgb8(resized.as_raw()),
            },
        )
        .map_err(|e| anyhow!("preprocess: {e}"))?;
        ensure!(geom.grid(rw, rh) == tok.grid, "grid mismatch");
        let mut projs = model.project_images(std::slice::from_ref(&tok))?;
        let feats = projs.pop().context("empty projs")?.values;
        let n_tok = tok.grid.0 * tok.grid.1;

        let (n5, n11, n17) = run_visits(&model, &feats, n_tok, "Describe this screen.")?;
        let np0 = mean3(&n5, &n11, &n17);
        let n11_17 = mean2(&n11, &n17);
        let n5_11 = mean2(&n5, &n11);

        let mut vis_p0 = orig.clone();
        let mut vis_l11 = orig.clone();

        for t in &sc.targets {
            let (c5, c11, c17) = run_visits(&model, &feats, n_tok, &t.cue)?;
            let cp0 = mean3(&c5, &c11, &c17);
            let c11_17 = mean2(&c11, &c17);
            let c5_11 = mean2(&c5, &c11);

            let d5 = neutral_subtract_map(&c5, &n5)?;
            let d11 = neutral_subtract_map(&c11, &n11)?;
            let d17 = neutral_subtract_map(&c17, &n17)?;
            let dp0 = neutral_subtract_map(&cp0, &np0)?;
            let d11_17 = neutral_subtract_map(&c11_17, &n11_17)?;
            let d5_11 = neutral_subtract_map(&c5_11, &n5_11)?;

            let maps: [(&[f32], f32); 9] = [
                (&d5, 0.60),
                (&d11, 0.60),
                (&d17, 0.60),
                (&d11_17, 0.60),
                (&dp0, 0.60),
                (&dp0, 0.40),
                (&dp0, 0.25),
                (&d5_11, 0.60),
                (&d11, 0.40),
            ];
            let cx = 0.5 * (t.bbox[0] + t.bbox[2]);
            let cy = 0.5 * (t.bbox[1] + t.bbox[3]);

            for (ai, &(m, thr)) in maps.iter().enumerate() {
                let (u, v, peak, _) =
                    centroid_3x3_local(m, tok.grid, Some((rw, rh, tile_px)), thr)?;
                let px = u * ow as f32;
                let py = v * oh as f32;
                let e_err = edge_dist(px, py, t.bbox);
                let c_err = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
                let hit = e_err <= 0.0;
                t_res[ai].push(TargetResult {
                    screen: sc.id.clone(),
                    name: t.name.clone(),
                    cat: t.cat.clone(),
                    bbox: t.bbox,
                    pred_px: [px, py],
                    hit,
                    near12: e_err <= 12.0,
                    edge_err_px: e_err,
                    center_err_px: c_err,
                    dx_px: px - cx,
                    dy_px: py - cy,
                    peak,
                });
                if ai == 4 {
                    draw_rect(&mut vis_p0, t.bbox, Rgb([0, 200, 60]), 2);
                    if hit {
                        draw_crosshair(&mut vis_p0, px, py, Rgb([0, 210, 255]));
                    } else {
                        draw_line(&mut vis_p0, px, py, cx, cy, Rgb([255, 40, 200]));
                        draw_crosshair(&mut vis_p0, px, py, Rgb([255, 40, 200]));
                    }
                }
                if ai == 1 {
                    draw_rect(&mut vis_l11, t.bbox, Rgb([0, 200, 60]), 2);
                    if hit {
                        draw_crosshair(&mut vis_l11, px, py, Rgb([0, 210, 255]));
                    } else {
                        draw_line(&mut vis_l11, px, py, cx, cy, Rgb([255, 40, 200]));
                        draw_crosshair(&mut vis_l11, px, py, Rgb([255, 40, 200]));
                    }
                }
            }
        }
        vis_p0.save(out_dir.join(format!("pred_p0_1280_{}.png", sc.id)))?;
        vis_l11.save(out_dir.join(format!("pred_l11_1280_{}.png", sc.id)))?;

        for a in &sc.absent {
            let (c5, c11, c17) = run_visits(&model, &feats, n_tok, &a.cue)?;
            let cp0 = mean3(&c5, &c11, &c17);
            let c11_17 = mean2(&c11, &c17);
            let c5_11 = mean2(&c5, &c11);

            let d5 = neutral_subtract_map(&c5, &n5)?;
            let d11 = neutral_subtract_map(&c11, &n11)?;
            let d17 = neutral_subtract_map(&c17, &n17)?;
            let dp0 = neutral_subtract_map(&cp0, &np0)?;
            let d11_17 = neutral_subtract_map(&c11_17, &n11_17)?;
            let d5_11 = neutral_subtract_map(&c5_11, &n5_11)?;

            let maps: [&[f32]; 9] = [&d5, &d11, &d17, &d11_17, &dp0, &dp0, &dp0, &d5_11, &d11];
            for (ai, &m) in maps.iter().enumerate() {
                let peak = m.iter().copied().fold(0.0f32, f32::max);
                a_res[ai].push(AbsentResult {
                    screen: sc.id.clone(),
                    name: a.name.clone(),
                    peak,
                });
            }
        }
    }

    let _ = AttentionPointerConfig::ui_default();
    for (ai, &name) in arm_names.iter().enumerate() {
        let show_misses = ai == 1 || ai == 4 || ai == 2;
        summarize(name, &t_res[ai], &a_res[ai], show_misses);
    }
    println!("\nREAL_APP_LAYERS_OK");
    Ok(())
}
