//! Goal `63ce11db`: End-to-End Evaluation of Pure-Rust `snap_label_to_input_box`
//! on Frozen `MiniModel::open_pass0_only` (`pass0_point_foveal_2x`, zero sampled tokens).
//!
//! Incorporates Astra (`aae7179f`) and Sol (`b45b1dc9`) pre-run controls:
//! 1. `Real7` (`75` targets: `9` `Input` + `66` non-input + `28` absent):
//!    - Baseline `pass0_point_foveal_2x` vs `+ snap_label_to_input_box` on all `9` `Input` targets
//!      (preserving `7/7` already-hitting filled inputs, cracking blank `Input_ApiToken`/`Input_ProjUrl`).
//!    - Distinguishes non-input `ui_click` dispatch (`never called -> 0 change`) from a diagnostic
//!      stress run calling `snap_label_to_input_box` on all `66` non-inputs.
//! 2. Held-out `Form4` Firefox suite (`16` inputs across light top-labeled, dark left-labeled,
//!    two-column mixed, subtext+prefill + `4` absent controls with Stage-1 `Peak_L5` hold BEFORE snap).
//! 3. Sol's `1x` (`960x640`) vs `2x` Retina HiDPI (`1920x1280`) scale test on `form_01`.
//! 4. Astra & Sol's paired removed-field control (`form_03b_twocol_removed.png`: `First name` label
//!    kept, ONLY `First name` input removed, neighbouring `Last name` & `City` inputs intact):
//!    - Direct replay of `form_03`'s exact `First name` Pass-0 point onto `form_03b`,
//!    - Fresh `pass0_point_foveal_2x` inference on `form_03b` — counting wrong-field snaps
//!      separately from abstentions (`Unchanged`) and pre-existing wrong-field points.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use image::imageops::FilterType;
use image::RgbImage;
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attention_pointer::{
    AttentionPointerConfig, InputSnapOutcome, Pass0NeutralBaseline, snap_label_to_input_box,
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
    name: String,
    cue: String,
}

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

fn aspect_resize_rgb(img: &RgbImage, max_side: u32) -> RgbImage {
    let (w, h) = img.dimensions();
    let long = w.max(h);
    if long <= max_side {
        return img.clone();
    }
    let scale = max_side as f64 / long as f64;
    let nw = ((w as f64 * scale).round() as u32).max(1);
    let nh = ((h as f64 * scale).round() as u32).max(1);
    image::imageops::resize(img, nw, nh, FilterType::CatmullRom)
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

fn in_bbox(px: f32, py: f32, b: [f32; 4]) -> bool {
    px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3]
}

fn edge_dist(px: f32, py: f32, b: [f32; 4]) -> f32 {
    let dx = if px < b[0] { b[0] - px } else if px > b[2] { px - b[2] } else { 0.0 };
    let dy = if py < b[1] { b[1] - py } else if py > b[3] { py - b[3] } else { 0.0 };
    (dx * dx + dy * dy).sqrt()
}

fn form4_screens(dir: &str) -> Vec<ScreenSpec> {
    vec![
        ScreenSpec {
            id: "form_01_light_toplabel".into(),
            file: format!("{dir}/form_01_light_toplabel.png"),
            targets: vec![
                TargetSpec { name: "Full_name".into(), cat: "Input".into(), cue: "Locate the Full name text input field.".into(), bbox: [72.0, 151.0, 692.0, 190.0] },
                TargetSpec { name: "Work_email".into(), cat: "Input".into(), cue: "Locate the Work email text input field.".into(), bbox: [72.0, 238.0, 692.0, 277.0] },
                TargetSpec { name: "Organization".into(), cat: "Input".into(), cue: "Locate the Organization text input field.".into(), bbox: [72.0, 325.0, 692.0, 364.0] },
                TargetSpec { name: "Billing_addr".into(), cat: "Input".into(), cue: "Locate the Billing address text input field.".into(), bbox: [72.0, 412.0, 692.0, 451.0] },
            ],
            absent: vec![],
        },
        ScreenSpec {
            id: "form_02_dark_leftlabel".into(),
            file: format!("{dir}/form_02_dark_leftlabel.png"),
            targets: vec![
                TargetSpec { name: "Server_host".into(), cat: "Input".into(), cue: "Locate the Server host text input field.".into(), bbox: [254.0, 103.0, 774.0, 142.0] },
                TargetSpec { name: "Port_number".into(), cat: "Input".into(), cue: "Locate the Port number text input field.".into(), bbox: [254.0, 167.0, 774.0, 206.0] },
                TargetSpec { name: "Display_name".into(), cat: "Input".into(), cue: "Locate the Display name text input field.".into(), bbox: [254.0, 231.0, 774.0, 270.0] },
                TargetSpec { name: "Backup_folder".into(), cat: "Input".into(), cue: "Locate the Backup folder text input field.".into(), bbox: [254.0, 295.0, 774.0, 334.0] },
            ],
            absent: vec![],
        },
        ScreenSpec {
            id: "form_03_twocol_mixed".into(),
            file: format!("{dir}/form_03_twocol_mixed.png"),
            targets: vec![
                TargetSpec { name: "Search_contacts".into(), cat: "Input".into(), cue: "Locate the Search contacts input field.".into(), bbox: [624.0, 40.0, 904.0, 75.0] },
                TargetSpec { name: "First_name".into(), cat: "Input".into(), cue: "Locate the First name text input field.".into(), bbox: [56.0, 129.0, 446.0, 168.0] },
                TargetSpec { name: "Last_name".into(), cat: "Input".into(), cue: "Locate the Last name text input field.".into(), bbox: [482.0, 129.0, 872.0, 168.0] },
                TargetSpec { name: "City".into(), cat: "Input".into(), cue: "Locate the City text input field.".into(), bbox: [56.0, 218.0, 446.0, 257.0] },
                TargetSpec { name: "Postal_code".into(), cat: "Input".into(), cue: "Locate the Postal code text input field.".into(), bbox: [482.0, 218.0, 872.0, 257.0] },
            ],
            absent: vec![],
        },
        ScreenSpec {
            id: "form_04_subtext_prefill".into(),
            file: format!("{dir}/form_04_subtext_prefill.png"),
            targets: vec![
                TargetSpec { name: "Endpoint_URL".into(), cat: "Input".into(), cue: "Locate the Endpoint URL text input field.".into(), bbox: [64.0, 140.0, 744.0, 181.0] },
                TargetSpec { name: "Signing_secret".into(), cat: "Input".into(), cue: "Locate the Signing secret text input field.".into(), bbox: [64.0, 255.0, 744.0, 296.0] },
                TargetSpec { name: "Fallback_email".into(), cat: "Input".into(), cue: "Locate the Fallback email text input field.".into(), bbox: [64.0, 370.0, 744.0, 411.0] },
            ],
            absent: vec![
                AbsentSpec { name: "Abs_Phone".into(), cue: "Locate the Phone number text input field.".into() },
                AbsentSpec { name: "Abs_VatId".into(), cue: "Locate the VAT ID text input field.".into() },
                AbsentSpec { name: "Abs_Slack".into(), cue: "Locate the Slack channel text input field.".into() },
                AbsentSpec { name: "Abs_SshKey".into(), cue: "Locate the SSH key text input field.".into() },
            ],
        },
        // Sol's 2x HiDPI Retina render (1920x1280) of form_01!
        ScreenSpec {
            id: "form_01_2x_hidpi".into(),
            file: format!("{dir}/form_01_2x_hidpi.png"),
            targets: vec![
                TargetSpec { name: "Full_name_2x".into(), cat: "Input".into(), cue: "Locate the Full name text input field.".into(), bbox: [144.0, 302.0, 1384.0, 380.0] },
                TargetSpec { name: "Work_email_2x".into(), cat: "Input".into(), cue: "Locate the Work email text input field.".into(), bbox: [144.0, 476.0, 1384.0, 554.0] },
                TargetSpec { name: "Organization_2x".into(), cat: "Input".into(), cue: "Locate the Organization text input field.".into(), bbox: [144.0, 650.0, 1384.0, 728.0] },
                TargetSpec { name: "Billing_addr_2x".into(), cat: "Input".into(), cue: "Locate the Billing address text input field.".into(), bbox: [144.0, 824.0, 1384.0, 902.0] },
            ],
            absent: vec![],
        },
    ]
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").unwrap_or_else(|| "/home/liora/liora/self.pile".into()));
    let manifest_path = PathBuf::from(arg(&args, "--manifest").unwrap_or_else(|| "/home/liora/lanes/ui-real-app-eval-20261215/manifest.json".into()));
    let forms_dir = arg(&args, "--forms-dir").unwrap_or_else(|| "/home/liora/lanes/ui-input-snap-20261216/forms".into());
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into()))
        .ok_or_else(|| anyhow!("bad root"))?;

    let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;
    let handle = parse_collection_handle(&collection_raw)?;
    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root).context("open_pass0_only")?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    let neutral = "Describe this screen.";
    let cfg = AttentionPointerConfig::ui_default();
    let stage1_min_l5 = 0.0065_f32;
    let mut snap_ms_all = Vec::new();

    // =========================================================================
    // PART 1: REAL7 (9 Input targets + 66 non-input diagnostic + 28 absent)
    // =========================================================================
    println!("\n=== PART 1: REAL7 (75 targets: 9 Input + 66 Non-Input Safety Audit) ===");
    let (mut r7_in_base, mut r7_in_snap, mut r7_in_tot) = (0usize, 0usize, 0usize);
    let (mut r7_non_base, mut r7_non_diag_hit, mut r7_non_tot) = (0usize, 0usize, 0usize);
    let (mut non_inside, mut non_unchanged, mut non_snapped) = (0usize, 0usize, 0usize);

    for scr in &manifest.screens {
        let orig = image::open(&scr.file)?.to_rgb8();
        let (sw, sh) = (orig.width() as usize, orig.height() as usize);
        let img1280 = aspect_resize_rgb(&orig, 1280);
        let base1280 = build_baseline(&model, &img1280, neutral)?;

        for t in &scr.targets {
            let pt = model.pass0_point_foveal_2x(&base1280, orig.as_raw(), sw, sh, neutral, &t.cue, cfg, None)?;
            let (bx, by) = (pt.u * (sw - 1) as f32, pt.v * (sh - 1) as f32);
            let hit_base = in_bbox(bx, by, t.bbox);

            let ts = Instant::now();
            let snap = snap_label_to_input_box(orig.as_raw(), sw, sh, pt.u, pt.v)?;
            snap_ms_all.push(ts.elapsed().as_secs_f64() * 1e3);
            let (sx, sy) = (snap.u * (sw - 1) as f32, snap.v * (sh - 1) as f32);
            let hit_snap = in_bbox(sx, sy, t.bbox);

            if t.cat == "Input" {
                r7_in_tot += 1;
                if hit_base { r7_in_base += 1; }
                if hit_snap { r7_in_snap += 1; }
                println!(
                    "  REAL7_INPUT {:<26} {:<16} | base=({:6.1},{:5.1}) hit={} err={:4.1}px | snap=({:6.1},{:5.1}) hit={} [{:?}] box={:?} | L5={:.4}",
                    scr.id, t.name, bx, by, hit_base, edge_dist(bx, by, t.bbox), sx, sy, hit_snap, snap.outcome, snap.bbox_px, pt.peak_l5_mass
                );
            } else {
                r7_non_tot += 1;
                if hit_base { r7_non_base += 1; }
                if hit_snap { r7_non_diag_hit += 1; }
                match snap.outcome {
                    InputSnapOutcome::AlreadyInside => non_inside += 1,
                    InputSnapOutcome::Unchanged => non_unchanged += 1,
                    InputSnapOutcome::SnappedBelowLabel | InputSnapOutcome::SnappedRightOfLabel => non_snapped += 1,
                }
            }
        }
    }
    println!(
        "  REAL7_SUMMARY: Input base={r7_in_base}/{r7_in_tot} -> snap={r7_in_snap}/{r7_in_tot} | Overall with ui_type dispatch: base={}/{} -> {}/{} ({:.1}%)",
        r7_in_base + r7_non_base, r7_in_tot + r7_non_tot,
        r7_in_snap + r7_non_base, r7_in_tot + r7_non_tot,
        100.0 * (r7_in_snap + r7_non_base) as f64 / (r7_in_tot + r7_non_tot) as f64
    );
    println!(
        "  REAL7_NONINPUT_DIAG (if snapper were blindly invoked on all {r7_non_tot} non-inputs): hit {r7_non_base}/{r7_non_tot} -> {r7_non_diag_hit}/{r7_non_tot} | AlreadyInside={non_inside} Unchanged={non_unchanged} Snapped={non_snapped}"
    );
    let _ = std::io::stdout().flush();

    // =========================================================================
    // PART 2: HELD-OUT FORM4 (16 inputs) + 2x HiDPI (4 inputs) + ABSENT HOLD
    // =========================================================================
    println!("\n=== PART 2: HELD-OUT FORM4 (16 inputs @ 1x) + FORM01_2X_HIDPI (4 inputs @ 1920x1280) ===");
    let form_screens = form4_screens(&forms_dir);
    let (mut f4_base, mut f4_snap, mut f4_tot) = (0usize, 0usize, 0usize);
    let (mut f4_wrong_pre, mut f4_wrong_new, mut f4_abstain) = (0usize, 0usize, 0usize);
    let (mut hi_base, mut hi_snap, mut hi_tot) = (0usize, 0usize, 0usize);
    let mut form03_first_name_uv: Option<(f32, f32)> = None;

    for scr in &form_screens {
        let orig = image::open(&scr.file)?.to_rgb8();
        let (sw, sh) = (orig.width() as usize, orig.height() as usize);
        let img1280 = aspect_resize_rgb(&orig, 1280);
        let base1280 = build_baseline(&model, &img1280, neutral)?;
        let is_2x = scr.id.contains("2x_hidpi");

        for (ti, t) in scr.targets.iter().enumerate() {
            let pt = model.pass0_point_foveal_2x(&base1280, orig.as_raw(), sw, sh, neutral, &t.cue, cfg, None)?;
            if scr.id == "form_03_twocol_mixed" && t.name == "First_name" {
                form03_first_name_uv = Some((pt.u, pt.v));
            }
            let (bx, by) = (pt.u * (sw - 1) as f32, pt.v * (sh - 1) as f32);
            let hit_base = in_bbox(bx, by, t.bbox);
            let wrong_pre = !hit_base && scr.targets.iter().enumerate().any(|(j, o)| j != ti && in_bbox(bx, by, o.bbox));

            let ts = Instant::now();
            let snap = snap_label_to_input_box(orig.as_raw(), sw, sh, pt.u, pt.v)?;
            snap_ms_all.push(ts.elapsed().as_secs_f64() * 1e3);
            let (sx, sy) = (snap.u * (sw - 1) as f32, snap.v * (sh - 1) as f32);
            let hit_snap = in_bbox(sx, sy, t.bbox);
            let wrong_after = !hit_snap && scr.targets.iter().enumerate().any(|(j, o)| j != ti && in_bbox(sx, sy, o.bbox));

            if is_2x {
                hi_tot += 1;
                if hit_base { hi_base += 1; }
                if hit_snap { hi_snap += 1; }
            } else {
                f4_tot += 1;
                if hit_base { f4_base += 1; }
                if hit_snap { f4_snap += 1; }
                if wrong_pre { f4_wrong_pre += 1; }
                else if wrong_after { f4_wrong_new += 1; }
                if snap.outcome == InputSnapOutcome::Unchanged { f4_abstain += 1; }
            }
            println!(
                "  {:<24} {:<16} | base=({:6.1},{:5.1}) hit={} err={:5.1}px | snap=({:6.1},{:5.1}) hit={} [{:?}] wrong(pre={},new={}) | L5={:.4}",
                scr.id, t.name, bx, by, hit_base, edge_dist(bx, by, t.bbox), sx, sy, hit_snap, snap.outcome, wrong_pre, !wrong_pre && wrong_after, pt.peak_l5_mass
            );
        }

        // Absent controls: check Stage-1 hold BEFORE snapping!
        for ab in &scr.absent {
            let pt = model.pass0_point_foveal_2x(&base1280, orig.as_raw(), sw, sh, neutral, &ab.cue, cfg, Some(stage1_min_l5))?;
            let held = pt.peak_l5_mass < stage1_min_l5;
            println!(
                "  ABSENT {:<18} {:<16} | L5={:.4} (thr={:.4}) -> held_before_snap={} raw_uv=({:.3},{:.3})",
                scr.id, ab.name, pt.peak_l5_mass, stage1_min_l5, held, pt.u, pt.v
            );
        }
    }
    println!(
        "  FORM4_1X_SUMMARY: base={f4_base}/{f4_tot} ({:.1}%) -> snap={f4_snap}/{f4_tot} ({:.1}%) | wrong_pre={f4_wrong_pre} wrong_new={f4_wrong_new} abstain={f4_abstain}",
        100.0 * f4_base as f64 / f4_tot as f64,
        100.0 * f4_snap as f64 / f4_tot as f64
    );
    println!("  FORM01_2X_HIDPI (1920x1280): base={hi_base}/{hi_tot} -> snap={hi_snap}/{hi_tot}");

    // =========================================================================
    // PART 3: ASTRA & SOL PAIRED REMOVED-FIELD NEGATIVE CONTROL (form_03b)
    // =========================================================================
    println!("\n=== PART 3: PAIRED REMOVED-FIELD NEGATIVE CONTROL (form_03b_twocol_removed.png) ===");
    let rem_img = image::open(format!("{forms_dir}/form_03b_twocol_removed.png"))?.to_rgb8();
    let (rw, rh) = (rem_img.width() as usize, rem_img.height() as usize);
    let neighbor_boxes: &[(&str, [f32; 4])] = &[
        ("Search_contacts", [624.0, 40.0, 904.0, 75.0]),
        ("Last_name", [482.0, 129.0, 872.0, 168.0]),
        ("City", [56.0, 218.0, 446.0, 257.0]),
        ("Postal_code", [482.0, 218.0, 872.0, 257.0]),
    ];

    // 3A. Direct replay of exact form_03 First_name Pass-0 point onto form_03b (field removed!)
    if let Some((u0, v0)) = form03_first_name_uv {
        let s_rep = snap_label_to_input_box(rem_img.as_raw(), rw, rh, u0, v0)?;
        let (sx, sy) = (s_rep.u * (rw - 1) as f32, s_rep.v * (rh - 1) as f32);
        let hit_neigh = neighbor_boxes.iter().find(|(_, b)| in_bbox(sx, sy, *b)).map(|(n, _)| *n);
        println!(
            "  3A_DIRECT_REPLAY (form_03 First_name uv=({:.4},{:.4}) -> px=({:.1},{:.1})): outcome={:?} snap=({:.1},{:.1}) wrong_neighbor={:?}",
            u0, v0, u0 * (rw - 1) as f32, v0 * (rh - 1) as f32, s_rep.outcome, sx, sy, hit_neigh
        );
    }

    // 3B. Fresh MiniModel::pass0_point_foveal_2x on form_03b asking for the removed First name input!
    let rem1280 = aspect_resize_rgb(&rem_img, 1280);
    let base_rem = build_baseline(&model, &rem1280, neutral)?;
    let pt_rem = model.pass0_point_foveal_2x(&base_rem, rem_img.as_raw(), rw, rh, neutral, "Locate the First name text input field.", cfg, None)?;
    let (rx0, ry0) = (pt_rem.u * (rw - 1) as f32, pt_rem.v * (rh - 1) as f32);
    let pre_neigh = neighbor_boxes.iter().find(|(_, b)| in_bbox(rx0, ry0, *b)).map(|(n, _)| *n);
    let s_fresh = snap_label_to_input_box(rem_img.as_raw(), rw, rh, pt_rem.u, pt_rem.v)?;
    let (rx1, ry1) = (s_fresh.u * (rw - 1) as f32, s_fresh.v * (rh - 1) as f32);
    let post_neigh = neighbor_boxes.iter().find(|(_, b)| in_bbox(rx1, ry1, *b)).map(|(n, _)| *n);
    println!(
        "  3B_FRESH_MINI    (form_03b First_name): raw=({:.1},{:.1}) L5={:.4} pre_neighbor={:?} | outcome={:?} snap=({:.1},{:.1}) post_neighbor={:?}",
        rx0, ry0, pt_rem.peak_l5_mass, pre_neigh, s_fresh.outcome, rx1, ry1, post_neigh
    );

    snap_ms_all.sort_by(|a, b| a.total_cmp(b));
    let med_snap_ms = snap_ms_all[snap_ms_all.len() / 2];
    let max_snap_ms = *snap_ms_all.last().unwrap();
    println!(
        "\nSNAP_CPU_LATENCY: n={} median={:.2}ms max={:.2}ms",
        snap_ms_all.len(), med_snap_ms, max_snap_ms
    );
    println!("UI_INPUT_SNAP_EVAL_OK");
    Ok(())
}
