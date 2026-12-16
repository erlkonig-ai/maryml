//! Goal `63ce11db`: Single-Pass Full-Screen High-Res Pass-0 (`1920x1080` @ `26.7 px` stride,
//! `2560x1440` @ `20.0 px` stride) vs Landed 2-Stage `Fov2x` (`MiniModel::pass0_point_foveal_2x`,
//! `mary 4a72218c`), zero extra weights, strictly zero sampled tokens (`MiniModel::open_pass0_only`).
//!
//! Tests whether full-screen single-pass `1.5x` / `2.0x` dissolves:
//! 1. `ToolbarPacked8`'s `24/64` Stage-1 `CropExcl` bottleneck (`28x28` @ `38 px` pitch + `+20 px` twins),
//! 2. `Toolbar8`'s `9/64` Stage-2 `y0=0` `row=0` top-edge sink,
//! 3. `MenuBar2`'s real top-edge `y=1..23 px` macOS-style menu bar (text + monochrome icons),
//! while matching or beating `Fov2x` on `Real7` (`75+28`) and measuring exact `baseline_ms` +
//! `query_ms` latency and presence AUROC (`Peak_L5` & `Peak_L11h01`) at each resolution.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow};
use image::imageops::FilterType;
use image::RgbImage;
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attention_pointer::{
    AttentionPoint, AttentionPointerConfig, FovealCropRect, Stage1PresenceGate, crop_and_zoom_rgb8,
};
use mary::models::inkling2_loop::session::MiniModel;
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use serde::Deserialize;
use triblespace::prelude::Id;

#[derive(Deserialize)]
struct Real7Manifest {
    screens: Vec<Real7Screen>,
}
#[derive(Deserialize)]
struct Real7Screen {
    #[allow(dead_code)]
    id: String,
    file: String,
    targets: Vec<Real7Target>,
    absent: Vec<Real7Absent>,
}
#[derive(Deserialize)]
struct Real7Target {
    #[allow(dead_code)]
    name: String,
    cue: String,
    bbox: [f32; 4],
}
#[derive(Deserialize)]
struct Real7Absent {
    cue: String,
}

#[derive(Deserialize)]
struct V2Manifest {
    toolbar8: Vec<V2Screen>,
    packed8: Vec<V2Screen>,
}
#[derive(Deserialize)]
struct V2Screen {
    #[allow(dead_code)]
    name: String,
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
    phrase: String,
}

#[derive(Deserialize)]
struct MenuScreen {
    #[allow(dead_code)]
    name: String,
    png: String,
    targets: Vec<V2Target>,
    absents: Vec<V2Absent>,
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

fn classify_pt(px: f32, py: f32, slot: usize, all_btns: &[[f32; 4]], is_strip: bool) -> MissKind {
    if inside_bbox(px, py, all_btns[slot]) {
        return MissKind::Hit;
    }
    if is_strip {
        for (s, &b) in all_btns.iter().enumerate() {
            if s != slot && inside_bbox(px, py, b) {
                return if s.abs_diff(slot) == 1 { MissKind::WrongAdj } else { MissKind::WrongFar };
            }
        }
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

struct ArmStats {
    name: &'static str,
    hits: usize,
    wadj: usize,
    wfar: usize,
    gap: usize,
    out: usize,
    ctrs: Vec<f32>,
    pos_l5: Vec<f32>,
    pos_h01: Vec<f32>,
    neg_l5: Vec<f32>,
    neg_h01: Vec<f32>,
    dual_ghit: usize,
    dual_gwb: usize,
    dual_neg_fa: usize,
    base_ms: Vec<f32>,
    query_ms: Vec<f32>,
}

impl ArmStats {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            hits: 0, wadj: 0, wfar: 0, gap: 0, out: 0,
            ctrs: Vec::new(),
            pos_l5: Vec::new(), pos_h01: Vec::new(),
            neg_l5: Vec::new(), neg_h01: Vec::new(),
            dual_ghit: 0, dual_gwb: 0, dual_neg_fa: 0,
            base_ms: Vec::new(), query_ms: Vec::new(),
        }
    }
    fn record_pos(&mut self, pt: AttentionPoint, ow: f32, oh: f32, slot: usize, all_btns: &[[f32; 4]], is_strip: bool, q_ms: f32) {
        let px = pt.u * ow;
        let py = pt.v * oh;
        let mk = classify_pt(px, py, slot, all_btns, is_strip);
        match mk {
            MissKind::Hit => self.hits += 1,
            MissKind::WrongAdj => self.wadj += 1,
            MissKind::WrongFar => self.wfar += 1,
            MissKind::Gap => self.gap += 1,
            MissKind::Out => self.out += 1,
        }
        self.ctrs.push(ctr_dist(px, py, all_btns[slot]));
        self.pos_l5.push(pt.peak_l5_mass);
        self.pos_h01.push(pt.peak_l11_h01_mass);
        let dual = Stage1PresenceGate::dual_default();
        if dual.is_present(&pt) {
            if mk == MissKind::Hit { self.dual_ghit += 1; }
            if matches!(mk, MissKind::WrongAdj | MissKind::WrongFar) { self.dual_gwb += 1; }
        }
        self.query_ms.push(q_ms);
    }
    fn record_neg(&mut self, pt: AttentionPoint) {
        self.neg_l5.push(pt.peak_l5_mass);
        self.neg_h01.push(pt.peak_l11_h01_mass);
        if Stage1PresenceGate::dual_default().is_present(&pt) {
            self.dual_neg_fa += 1;
        }
    }
    fn print(&self) {
        let n = self.ctrs.len();
        let nn = self.neg_l5.len();
        let b_med = median(self.base_ms.clone());
        let q_med = median(self.query_ms.clone());
        let e2e8 = b_med + 8.0 * q_med;
        println!(
            "  {:<18} Hit={:2}/{:2} ({:5.1}%) WAdj={:2} WFar={:2} Gap={:2} Out={:2} Med={:5.1}px | AUC(L5/h01)={:.3}/{:.3} | DualDef GHit={:2}/{:2} GWB={:2} FA={:2}/{:2} | Base={:5.0}ms Q={:5.1}ms 8Q={:6.0}ms",
            self.name,
            self.hits, n, 100.0 * self.hits as f32 / n.max(1) as f32,
            self.wadj, self.wfar, self.gap, self.out,
            median(self.ctrs.clone()),
            auroc(&self.pos_l5, &self.neg_l5),
            auroc(&self.pos_h01, &self.neg_h01),
            self.dual_ghit, n, self.dual_gwb, self.dual_neg_fa, nn,
            b_med, q_med, e2e8,
        );
    }
}

struct SuiteScreen {
    rgb_1280: Vec<u8>,
    rw: usize,
    rh: usize,
    ow: f32,
    oh: f32,
    is_strip: bool,
    all_btns: Vec<[f32; 4]>,
    pos_prompts: Vec<String>,
    neg_prompts: Vec<String>,
}

fn eval_suite(model: &Arc<MiniModel>, title: &str, screens: &[SuiteScreen]) -> Result<()> {
    println!("\n================================================================================================================================");
    println!("{title}");
    println!("================================================================================================================================");
    let neutral = "Describe this screen.";
    let geom = model.vision_geometry()?;
    let cfg_c = AttentionPointerConfig::ui_default();
    let cfg_h = AttentionPointerConfig::ui_icon_default();

    let mut s_1280_c = ArmStats::new("Full1x_1280_P0");
    let mut s_1280_h = ArmStats::new("Full1x_1280_h01");
    let mut s_1920_c = ArmStats::new("Full1.5x_1920_P0");
    let mut s_1920_h = ArmStats::new("Full1.5x_1920_h01");
    let mut s_2560_c = ArmStats::new("Full2x_2560_P0");
    let mut s_2560_h = ArmStats::new("Full2x_2560_h01");
    let mut s_f2_c = ArmStats::new("Fov2x_Landed_P0");
    let mut s_f2_h = ArmStats::new("Fov2x_h01_Both");

    for scr in screens {
        let rw = scr.rw;
        let rh = scr.rh;
        let full_crop = FovealCropRect { x0: 0, y0: 0, width: rw, height: rh };

        // 1x baseline (rw x rh, <= 1280)
        let tb1 = Instant::now();
        let tok1 = preprocess(geom, Raster { width: rw, height: rh, pixels: Pixels::Rgb8(&scr.rgb_1280) })
            .map_err(|e| anyhow!("{e}"))?;
        let base1 = model.pass0_neutral_baseline(&tok1, rw, rh, neutral)?;
        let ms_b1 = tb1.elapsed().as_secs_f32() * 1e3;
        s_1280_c.base_ms.push(ms_b1);
        s_1280_h.base_ms.push(ms_b1);
        s_f2_c.base_ms.push(ms_b1);
        s_f2_h.base_ms.push(ms_b1);

        // 1.5x full-screen baseline (rw*3/2 x rh*3/2)
        let w15 = (rw * 3) / 2;
        let h15 = (rh * 3) / 2;
        let rgb15 = crop_and_zoom_rgb8(&scr.rgb_1280, rw, rh, full_crop, w15, h15)?;
        let tb15 = Instant::now();
        let tok15 = preprocess(geom, Raster { width: w15, height: h15, pixels: Pixels::Rgb8(&rgb15) })
            .map_err(|e| anyhow!("{e}"))?;
        let base15 = model.pass0_neutral_baseline(&tok15, w15, h15, neutral)?;
        let ms_b15 = tb15.elapsed().as_secs_f32() * 1e3;
        s_1920_c.base_ms.push(ms_b15);
        s_1920_h.base_ms.push(ms_b15);

        // 2.0x full-screen baseline (rw*2 x rh*2, exact 20 px stride over whole screen!)
        let w20 = rw * 2;
        let h20 = rh * 2;
        let rgb20 = crop_and_zoom_rgb8(&scr.rgb_1280, rw, rh, full_crop, w20, h20)?;
        let tb20 = Instant::now();
        let tok20 = preprocess(geom, Raster { width: w20, height: h20, pixels: Pixels::Rgb8(&rgb20) })
            .map_err(|e| anyhow!("{e}"))?;
        let base20 = model.pass0_neutral_baseline(&tok20, w20, h20, neutral)?;
        let ms_b20 = tb20.elapsed().as_secs_f32() * 1e3;
        s_2560_c.base_ms.push(ms_b20);
        s_2560_h.base_ms.push(ms_b20);

        for (slot, prompt) in scr.pos_prompts.iter().enumerate() {
            let t = Instant::now();
            let p1c = model.pass0_point_with_baseline(&base1, prompt, cfg_c)?;
            let m1c = t.elapsed().as_secs_f32() * 1e3;
            s_1280_c.record_pos(p1c, scr.ow, scr.oh, slot, &scr.all_btns, scr.is_strip, m1c);

            let t = Instant::now();
            let p1h = model.pass0_point_with_baseline(&base1, prompt, cfg_h)?;
            let m1h = t.elapsed().as_secs_f32() * 1e3;
            s_1280_h.record_pos(p1h, scr.ow, scr.oh, slot, &scr.all_btns, scr.is_strip, m1h);

            let t = Instant::now();
            let p15c = model.pass0_point_with_baseline(&base15, prompt, cfg_c)?;
            let m15c = t.elapsed().as_secs_f32() * 1e3;
            s_1920_c.record_pos(p15c, scr.ow, scr.oh, slot, &scr.all_btns, scr.is_strip, m15c);

            let t = Instant::now();
            let p15h = model.pass0_point_with_baseline(&base15, prompt, cfg_h)?;
            let m15h = t.elapsed().as_secs_f32() * 1e3;
            s_1920_h.record_pos(p15h, scr.ow, scr.oh, slot, &scr.all_btns, scr.is_strip, m15h);

            let t = Instant::now();
            let p20c = model.pass0_point_with_baseline(&base20, prompt, cfg_c)?;
            let m20c = t.elapsed().as_secs_f32() * 1e3;
            s_2560_c.record_pos(p20c, scr.ow, scr.oh, slot, &scr.all_btns, scr.is_strip, m20c);

            let t = Instant::now();
            let p20h = model.pass0_point_with_baseline(&base20, prompt, cfg_h)?;
            let m20h = t.elapsed().as_secs_f32() * 1e3;
            s_2560_h.record_pos(p20h, scr.ow, scr.oh, slot, &scr.all_btns, scr.is_strip, m20h);

            let t = Instant::now();
            let pf2c = model.pass0_point_foveal_2x(&base1, &scr.rgb_1280, rw, rh, neutral, prompt, cfg_c, Stage1PresenceGate::None)?;
            let mf2c = t.elapsed().as_secs_f32() * 1e3;
            s_f2_c.record_pos(pf2c, scr.ow, scr.oh, slot, &scr.all_btns, scr.is_strip, mf2c);

            let t = Instant::now();
            let pf2h = model.pass0_point_foveal_2x(&base1, &scr.rgb_1280, rw, rh, neutral, prompt, cfg_h, Stage1PresenceGate::None)?;
            let mf2h = t.elapsed().as_secs_f32() * 1e3;
            s_f2_h.record_pos(pf2h, scr.ow, scr.oh, slot, &scr.all_btns, scr.is_strip, mf2h);
        }

        for prompt in &scr.neg_prompts {
            let p1 = model.pass0_point_with_baseline(&base1, prompt, cfg_c)?;
            s_1280_c.record_neg(p1);
            s_1280_h.record_neg(p1);
            s_f2_c.record_neg(p1);
            s_f2_h.record_neg(p1);

            let p15 = model.pass0_point_with_baseline(&base15, prompt, cfg_c)?;
            s_1920_c.record_neg(p15);
            s_1920_h.record_neg(p15);

            let p20 = model.pass0_point_with_baseline(&base20, prompt, cfg_c)?;
            s_2560_c.record_neg(p20);
            s_2560_h.record_neg(p20);
        }
    }

    for s in [&s_1280_c, &s_1280_h, &s_1920_c, &s_1920_h, &s_2560_c, &s_2560_h, &s_f2_c, &s_f2_h] {
        s.print();
    }
    let _ = std::io::stdout().flush();
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("MARY_PILE").ok()).ok_or_else(|| anyhow!("pass --pile or MARY_PILE"))?);
    let real7_path = PathBuf::from(arg(&args, "--real7-manifest").ok_or_else(|| anyhow!("pass --real7-manifest"))?);
    let v2_path = PathBuf::from(arg(&args, "--v2-manifest").ok_or_else(|| anyhow!("pass --v2-manifest"))?);
    let menu_path = PathBuf::from(arg(&args, "--menubar-manifest").ok_or_else(|| anyhow!("pass --menubar-manifest"))?);
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);

    // Build SuiteScreen lists
    let real7: Real7Manifest = serde_json::from_str(&std::fs::read_to_string(&real7_path)?)?;
    let r7_dir = real7_path.parent().unwrap().to_path_buf();
    let mut r7_screens = Vec::new();
    for scr in &real7.screens {
        let orig = image::open(r7_dir.join(&scr.file))?.to_rgb8();
        let (ow, oh) = orig.dimensions();
        let (img1280, rw, rh) = aspect_resize_rgb(&orig, 1280);
        r7_screens.push(SuiteScreen {
            rgb_1280: img1280.into_raw(),
            rw, rh, ow: ow as f32, oh: oh as f32,
            is_strip: false,
            all_btns: scr.targets.iter().map(|t| t.bbox).collect(),
            pos_prompts: scr.targets.iter().map(|t| format!("Locate {} on this screen.", t.cue)).collect(),
            neg_prompts: scr.absent.iter().map(|a| format!("Locate {} on this screen.", a.cue)).collect(),
        });
    }

    let v2: V2Manifest = serde_json::from_str(&std::fs::read_to_string(&v2_path)?)?;
    let load_v2 = |list: &[V2Screen]| -> Result<Vec<SuiteScreen>> {
        let mut out = Vec::new();
        for scr in list {
            let img = image::open(&scr.png)?.to_rgb8();
            let (w, h) = img.dimensions();
            out.push(SuiteScreen {
                rgb_1280: img.into_raw(),
                rw: w as usize, rh: h as usize, ow: w as f32, oh: h as f32,
                is_strip: true,
                all_btns: scr.targets.iter().map(|t| [t.x0 as f32, t.y0 as f32, t.x1 as f32, t.y1 as f32]).collect(),
                pos_prompts: scr.targets.iter().map(|t| format!("Locate the {} on this screen.", t.phrase)).collect(),
                neg_prompts: scr.matched_absents.iter().map(|a| format!("Locate the {} on this screen.", a.phrase)).collect(),
            });
        }
        Ok(out)
    };
    let tb8_screens = load_v2(&v2.toolbar8)?;
    let pk8_screens = load_v2(&v2.packed8)?;

    let menu_raw: Vec<MenuScreen> = serde_json::from_str(&std::fs::read_to_string(&menu_path)?)?;
    let mut mb_screens = Vec::new();
    for scr in &menu_raw {
        let img = image::open(&scr.png)?.to_rgb8();
        let (w, h) = img.dimensions();
        mb_screens.push(SuiteScreen {
            rgb_1280: img.into_raw(),
            rw: w as usize, rh: h as usize, ow: w as f32, oh: h as f32,
            is_strip: true,
            all_btns: scr.targets.iter().map(|t| [t.x0 as f32, t.y0 as f32, t.x1 as f32, t.y1 as f32]).collect(),
            pos_prompts: scr.targets.iter().map(|t| format!("Locate the {} on this screen.", t.phrase)).collect(),
            neg_prompts: scr.absents.iter().map(|a| format!("Locate the {} on this screen.", a.phrase)).collect(),
        });
    }

    eval_suite(&model, "PART A: REAL7 (7 real GORBIE/Erlkonig/Firefox screens, 75 pos + 28 abs)", &r7_screens)?;
    eval_suite(&model, "PART B: TOOLBAR8 (Theme+Phrase-Balanced 44x44 SVG, 64 pos + 32 matched neg)", &tb8_screens)?;
    eval_suite(&model, "PART C: TOOLBAR_PACKED8 (Shifted-Twin 28x28 @ 38px pitch, 64 pos + 32 matched neg)", &pk8_screens)?;
    eval_suite(&model, "PART D: MENUBAR2 (Top-Edge y=1..23px macOS Menu Bar: 5 text + 3 icons x 2 themes = 16 pos + 8 abs)", &mb_screens)?;

    println!("\nUI_FULLRES_VS_FOVEAL_EVAL_OK");
    Ok(())
}
