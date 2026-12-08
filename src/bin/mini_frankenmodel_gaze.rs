//! Visuomotor cued-gaze qualification for the Inkling 2 Mini -> SmolVLA
//! Frankenmodel (`818a33c2`, per Astra `ad33b1c4` and `pisib-patod` `f92cac3d`).
//!
//! ZERO explicit pixel coordinates are passed to the action head — only raw
//! 320x200 RGB images (two colored circles: red & blue) through Inkling 2 Mini's
//! `VisionTower` + `MiniSession::append_with_images_tapped` + pure text cue
//! ("Look at the red/blue circle.") + current head pose `s_0` -> smooth 50-step
//! (1.0 s @ 50 Hz) minimum-jerk Reachy gaze trajectory under `pisib-patod`'s
//! measured desk-head gains (890 px/rad yaw, 765 px/rad pitch at 1280x720,
//! scaled to 222.5 / 212.5 px/rad at 320x200). ZERO sampling!
//!
//! Submodes:
//!   --mode extract  Run real Inkling 2 Mini VisionTower + looped core on 256
//!                   train scenes (512 queries) + 128 held-out opposite-side
//!                   paired scenes (256 queries) + 32 pre-Mini tile-shuffled
//!                   control pairs (64 queries), saving Pass 0 and Pass 2 taps.
//!   --mode train    Train 3 controlled arms (Blind hidden=0, Pass 0 shallow,
//!                   Pass 2 full) and evaluate paired opposite-side cue reversal,
//!                   first-yaw-sign flip, fresh-frame pixel distance reduction,
//!                   angular pointing error, jerk, and intact-vs-shuffled control.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use burn::backend::Autodiff;
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::{Distribution, TensorData};
use mary::models::inkling::seam::Bk as Inner;
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::schedule::CacheId;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession, Rows, TapPoints};
use mary::models::inkling2_loop::vision_input::{ImageTokens, Pixels, Raster, preprocess};
use mary::models::smolvla::denoiser::ExpertDenoiser;
use mary::models::smolvla::graft::{
    GraftActionHead, GraftConfig, flow_matching_smooth_loss, masked_denoise_masks,
};
use mary::models::smolvla::layers::ExpertLayer;
use mary::models::smolvla::projections::Linear;
use mary::nn::weight_loader::{SingleFileLoader, WeightLoader};
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

type B = Autodiff<Inner>;

const MAGIC: &[u8; 8] = b"MFRG0001";
const IMG_W: usize = 320;
const IMG_H: usize = 200;
const LP_MAX: usize = 56;
const HIDDEN: usize = 2304;
const CHUNK: usize = 50;
const ADIM: usize = 9;
const ACT_DIM: usize = 32;

// pisib-patod's measured desk-Reachy gains (wiki:f92cac3d) at 1280x720 scaled to 320x200:
// yaw: +890 px/rad (positive yaw turns head left -> scene moves right, so target u > cx needs dyaw < 0)
// pitch: -765 px/rad (positive pitch tilts head down -> scene moves up, so target v > cy needs dpitch > 0)
const YAW_PX_PER_RAD: f32 = 890.0 * (IMG_W as f32 / 1280.0); // 222.5
const PITCH_PX_PER_RAD: f32 = 765.0 * (IMG_H as f32 / 720.0); // 212.5

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

fn parse_collection_handle(s: &str) -> Result<CollectionHandle> {
    let hex_str = s.strip_prefix("blake3:").unwrap_or(s);
    ensure!(hex_str.len() == 64, "collection handle must be 64 hex chars");
    let mut raw = [0u8; 32];
    for i in 0..32 {
        raw[i] = u8::from_str_radix(&hex_str[i * 2..i * 2 + 2], 16)?;
    }
    Ok(CollectionHandle::new(raw))
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn u01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.u01()
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.u01().max(1e-7);
        let u2 = self.u01();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

#[derive(Clone, Copy)]
struct Scene {
    ur: f32,
    vr: f32,
    rr: f32,
    ub: f32,
    vb: f32,
    rb: f32,
    bg: [f32; 3],
    grad: [f32; 2],
    s0: [f32; ADIM],
}

fn gen_scene(rng: &mut Rng, opposite_sides: bool) -> Scene {
    let (ur, ub) = if opposite_sides {
        let left = rng.uniform(32.0, 120.0);
        let right = rng.uniform(200.0, 288.0);
        if rng.range(2) == 0 {
            (left, right)
        } else {
            (right, left)
        }
    } else {
        loop {
            let a = rng.uniform(32.0, 288.0);
            let b = rng.uniform(32.0, 288.0);
            if (a - b).abs() >= 64.0 {
                break (a, b);
            }
        }
    };
    let vr = rng.uniform(28.0, 172.0);
    let vb = rng.uniform(28.0, 172.0);
    let rr = rng.uniform(14.0, 22.0);
    let rb = rng.uniform(14.0, 22.0);
    let bg = [
        rng.uniform(45.0, 95.0),
        rng.uniform(45.0, 95.0),
        rng.uniform(45.0, 95.0),
    ];
    let grad = [rng.uniform(-18.0, 18.0), rng.uniform(-18.0, 18.0)];
    let mut s0 = [0.0f32; ADIM];
    s0[3] = rng.uniform(-0.04, 0.04); // roll
    s0[4] = rng.uniform(-0.15, 0.15); // pitch
    s0[5] = rng.uniform(-0.25, 0.25); // yaw
    s0[7] = rng.uniform(-0.15, 0.15); // ant_l
    s0[8] = rng.uniform(-0.15, 0.15); // ant_r
    Scene {
        ur,
        vr,
        rr,
        ub,
        vb,
        rb,
        bg,
        grad,
        s0,
    }
}

fn render_scene_rgb(sc: &Scene) -> Vec<u8> {
    let mut rgb = vec![0u8; IMG_W * IMG_H * 3];
    for y in 0..IMG_H {
        let yf = y as f32;
        let yn = (yf / IMG_H as f32) - 0.5;
        for x in 0..IMG_W {
            let xf = x as f32;
            let xn = (xf / IMG_W as f32) - 0.5;
            let mut r = sc.bg[0] + sc.grad[0] * xn + sc.grad[1] * yn;
            let mut g = sc.bg[1] + sc.grad[0] * xn + sc.grad[1] * yn;
            let mut b = sc.bg[2] + sc.grad[0] * xn + sc.grad[1] * yn;

            let dr = ((xf - sc.ur).powi(2) + (yf - sc.vr).powi(2)).sqrt();
            if dr <= sc.rr + 1.0 {
                let w = (sc.rr + 1.0 - dr).clamp(0.0, 1.0);
                r = r * (1.0 - w) + 232.0 * w;
                g = g * (1.0 - w) + 34.0 * w;
                b = b * (1.0 - w) + 34.0 * w;
            }
            let db = ((xf - sc.ub).powi(2) + (yf - sc.vb).powi(2)).sqrt();
            if db <= sc.rb + 1.0 {
                let w = (sc.rb + 1.0 - db).clamp(0.0, 1.0);
                r = r * (1.0 - w) + 36.0 * w;
                g = g * (1.0 - w) + 78.0 * w;
                b = b * (1.0 - w) + 236.0 * w;
            }
            let off = (y * IMG_W + x) * 3;
            rgb[off] = r.clamp(0.0, 255.0) as u8;
            rgb[off + 1] = g.clamp(0.0, 255.0) as u8;
            rgb[off + 2] = b.clamp(0.0, 255.0) as u8;
        }
    }
    rgb
}

/// Spatially permute the 40x40 image tiles BEFORE VisionTower (exact same pixel
/// values & color histogram, spatial coordinates destroyed!).
fn shuffle_image_tokens(img: &ImageTokens, seed: u64) -> ImageTokens {
    let n_tok = img.tokens();
    let per = img.pixel_values.len() / n_tok;
    let mut perm: Vec<usize> = (0..n_tok).collect();
    let mut rng = Rng::new(seed);
    for i in (1..n_tok).rev() {
        let j = rng.range(i + 1);
        perm.swap(i, j);
    }
    let mut out = vec![0.0f32; img.pixel_values.len()];
    for (dst_i, &src_i) in perm.iter().enumerate() {
        out[dst_i * per..(dst_i + 1) * per]
            .copy_from_slice(&img.pixel_values[src_i * per..(src_i + 1) * per]);
    }
    ImageTokens {
        geometry: img.geometry,
        grid: img.grid,
        pixel_values: out,
    }
}

fn target_delta_pitch_yaw(u: f32, v: f32) -> (f32, f32) {
    let dx = u - (IMG_W as f32) * 0.5;
    let dy = v - (IMG_H as f32) * 0.5;
    let dpitch = dy / PITCH_PX_PER_RAD;
    let dyaw = -dx / YAW_PX_PER_RAD;
    (dpitch, dyaw)
}

fn min_jerk_trajectory(s0: [f32; ADIM], dpitch: f32, dyaw: f32) -> [f32; CHUNK * ADIM] {
    let mut a = [0.0f32; CHUNK * ADIM];
    for step in 0..CHUNK {
        let tau = step as f32 / (CHUNK - 1) as f32;
        let m = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau));
        let off = step * ADIM;
        a[off..off + ADIM].copy_from_slice(&s0);
        a[off + 4] = s0[4] + m * dpitch;
        a[off + 5] = s0[5] + m * dyaw;
    }
    a
}

fn write_u32(w: &mut impl Write, v: u32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn write_f32_slice(w: &mut impl Write, xs: &[f32]) -> Result<()> {
    for &x in xs {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}
fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_f32_vec(r: &mut impl Read, n: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

// Split codes: 0 = train, 1 = held_intact (128 pairs = 256), 2 = held_shuffled (32 pairs = 64)
struct SampleRec {
    split: u32,
    pair_id: u32,
    cue_is_blue: u32,
    valid_len: usize,
    cued_u: f32,
    cued_v: f32,
    other_u: f32,
    other_v: f32,
    s0: [f32; ADIM],
    dpitch: f32,
    dyaw: f32,
    actions: Vec<f32>, // [CHUNK * ADIM]
}

fn run_extract(args: &[String]) -> Result<()> {
    let pile_path = PathBuf::from(arg(args, "--pile").context("--pile required")?);
    let col_str = arg(args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let out_path = PathBuf::from(arg(args, "--out").context("--out required")?);

    let n_train_scenes = 256usize;
    let n_held_scenes = 128usize;
    let n_shuf_scenes = 32usize;

    let mut rng = Rng::new(0x6A2E_2026_1208);
    let train_scenes: Vec<Scene> = (0..n_train_scenes).map(|_| gen_scene(&mut rng, false)).collect();
    let held_scenes: Vec<Scene> = (0..n_held_scenes).map(|_| gen_scene(&mut rng, true)).collect();

    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    let geom = model.vision_geometry()?;
    let img_tok_id = model.image_token_id();
    println!(
        "Inkling 2 Mini bound in {:.2}s (hidden={}, img_tok_id={img_tok_id}, tile={})",
        t_open.elapsed().as_secs_f64(),
        model.config().hidden_size,
        geom.tile()
    );
    ensure!(model.config().hidden_size == HIDDEN);

    let tap_points = TapPoints::after_visits(
        model.config(),
        &[
            CacheId { layer: 17, pass: 0 },
            CacheId { layer: 17, pass: 2 },
        ],
    )?;
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tok = model.tokenizer();

    let red_tail: Vec<u32> = tok
        .encode(" Look at the red circle.", false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let blue_tail: Vec<u32> = tok
        .encode(" Look at the blue circle.", false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    println!(
        "Cue token lengths: red={} blue={} (img_tokens=40, LP_MAX={LP_MAX})",
        red_tail.len(),
        blue_tail.len()
    );

    let total_samples = (n_train_scenes + n_held_scenes + n_shuf_scenes) * 2;
    let mut meta_out: Vec<SampleRec> = Vec::with_capacity(total_samples);
    let mut feats_p0: Vec<f32> = vec![0.0; total_samples * LP_MAX * HIDDEN];
    let mut feats_p2: Vec<f32> = vec![0.0; total_samples * LP_MAX * HIDDEN];

    let t_ext = Instant::now();
    let mut run_one = |split: u32,
                       pair_id: u32,
                       sc: &Scene,
                       img_tokens: &ImageTokens,
                       cue_blue: bool|
     -> Result<()> {
        let n_img = img_tokens.tokens();
        let tail = if cue_blue { &blue_tail } else { &red_tail };
        let mut ids = Vec::with_capacity(n_img + tail.len());
        ids.resize(n_img, img_tok_id);
        ids.extend_from_slice(tail);
        ensure!(ids.len() <= LP_MAX, "prompt {} > LP_MAX {LP_MAX}", ids.len());

        session.reset();
        let (_lg, taps) = session.append_with_images_tapped(
            &ids,
            std::slice::from_ref(img_tokens),
            Rows::Last,
            &tap_points,
        )?;
        let lp = ids.len();
        let idx = meta_out.len();
        let off = idx * LP_MAX * HIDDEN;
        let v0: Vec<f32> = taps[0].clone().into_data().convert::<f32>().to_vec().unwrap();
        let v2: Vec<f32> = taps[1].clone().into_data().convert::<f32>().to_vec().unwrap();
        ensure!(v0.iter().all(|x| x.is_finite()) && v2.iter().all(|x| x.is_finite()));
        feats_p0[off..off + lp * HIDDEN].copy_from_slice(&v0);
        feats_p2[off..off + lp * HIDDEN].copy_from_slice(&v2);

        let (cu, cv, ou, ov) = if cue_blue {
            (sc.ub, sc.vb, sc.ur, sc.vr)
        } else {
            (sc.ur, sc.vr, sc.ub, sc.vb)
        };
        let (dpitch, dyaw) = target_delta_pitch_yaw(cu, cv);
        let actions = min_jerk_trajectory(sc.s0, dpitch, dyaw).to_vec();
        meta_out.push(SampleRec {
            split,
            pair_id,
            cue_is_blue: u32::from(cue_blue),
            valid_len: lp,
            cued_u: cu,
            cued_v: cv,
            other_u: ou,
            other_v: ov,
            s0: sc.s0,
            dpitch,
            dyaw,
            actions,
        });
        if meta_out.len() == 1 || meta_out.len() % 100 == 0 || meta_out.len() == total_samples {
            println!(
                "  extracted [{:>3}/{total_samples}] split={split} lp={lp} ({:.1}s elapsed)",
                meta_out.len(),
                t_ext.elapsed().as_secs_f64()
            );
        }
        Ok(())
    };

    for (i, sc) in train_scenes.iter().enumerate() {
        let rgb = render_scene_rgb(sc);
        let im = preprocess(
            geom,
            Raster {
                width: IMG_W,
                height: IMG_H,
                pixels: Pixels::Rgb8(&rgb),
            },
        )
        .map_err(|e| anyhow::anyhow!(e))?;
        run_one(0, i as u32, sc, &im, false)?;
        run_one(0, i as u32, sc, &im, true)?;
    }
    for (i, sc) in held_scenes.iter().enumerate() {
        let rgb = render_scene_rgb(sc);
        let im = preprocess(
            geom,
            Raster {
                width: IMG_W,
                height: IMG_H,
                pixels: Pixels::Rgb8(&rgb),
            },
        )
        .map_err(|e| anyhow::anyhow!(e))?;
        run_one(1, i as u32, sc, &im, false)?;
        run_one(1, i as u32, sc, &im, true)?;
        if i < n_shuf_scenes {
            let shuf = shuffle_image_tokens(&im, 0x540F_0001 + i as u64);
            run_one(2, i as u32, sc, &shuf, false)?;
            run_one(2, i as u32, sc, &shuf, true)?;
        }
    }

    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p)?;
    }
    let mut w = BufWriter::new(File::create(&out_path)?);
    w.write_all(MAGIC)?;
    write_u32(&mut w, meta_out.len() as u32)?;
    write_u32(&mut w, LP_MAX as u32)?;
    write_u32(&mut w, HIDDEN as u32)?;
    write_u32(&mut w, CHUNK as u32)?;
    write_u32(&mut w, ADIM as u32)?;
    for s in &meta_out {
        write_u32(&mut w, s.split)?;
        write_u32(&mut w, s.pair_id)?;
        write_u32(&mut w, s.cue_is_blue)?;
        write_u32(&mut w, s.valid_len as u32)?;
        write_f32_slice(&mut w, &[s.cued_u, s.cued_v, s.other_u, s.other_v, s.dpitch, s.dyaw])?;
        write_f32_slice(&mut w, &s.s0)?;
        write_f32_slice(&mut w, &s.actions)?;
    }
    // Store features as f16 (half) to keep dataset file compact (~360 MiB instead of 720 MiB)
    for &x in &feats_p0 {
        w.write_all(&half::bf16::from_f32(x).to_le_bytes())?;
    }
    for &x in &feats_p2 {
        w.write_all(&half::bf16::from_f32(x).to_le_bytes())?;
    }
    w.flush()?;
    let sz = fs::metadata(&out_path)?.len();
    println!(
        "GAZE_EXTRACT_OK samples={} bytes={} ({:.1} MiB) elapsed={:.1}s",
        meta_out.len(),
        sz,
        sz as f64 / (1024.0 * 1024.0),
        t_ext.elapsed().as_secs_f64()
    );
    Ok(())
}

struct GazeDataset {
    lp_max: usize,
    hidden: usize,
    chunk: usize,
    samples: Vec<SampleRec>,
    feats_p0: Vec<f32>,
    feats_p2: Vec<f32>,
}

fn load_gaze_dataset(path: &Path) -> Result<GazeDataset> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    ensure!(&magic == MAGIC, "bad gaze dataset magic");
    let n = read_u32(&mut r)? as usize;
    let lp_max = read_u32(&mut r)? as usize;
    let hidden = read_u32(&mut r)? as usize;
    let chunk = read_u32(&mut r)? as usize;
    let adim = read_u32(&mut r)? as usize;
    ensure!(adim == ADIM);

    let mut samples = Vec::with_capacity(n);
    for _ in 0..n {
        let split = read_u32(&mut r)?;
        let pair_id = read_u32(&mut r)?;
        let cue_is_blue = read_u32(&mut r)?;
        let valid_len = read_u32(&mut r)? as usize;
        let scalars = read_f32_vec(&mut r, 6)?;
        let s0_v = read_f32_vec(&mut r, ADIM)?;
        let actions = read_f32_vec(&mut r, chunk * ADIM)?;
        let mut s0 = [0.0f32; ADIM];
        s0.copy_from_slice(&s0_v);
        samples.push(SampleRec {
            split,
            pair_id,
            cue_is_blue,
            valid_len,
            cued_u: scalars[0],
            cued_v: scalars[1],
            other_u: scalars[2],
            other_v: scalars[3],
            s0,
            dpitch: scalars[4],
            dyaw: scalars[5],
            actions,
        });
    }
    let flen = n * lp_max * hidden;
    let read_bf16_vec = |r: &mut BufReader<File>, cnt: usize| -> Result<Vec<f32>> {
        let mut bytes = vec![0u8; cnt * 2];
        r.read_exact(&mut bytes)?;
        Ok(bytes
            .chunks_exact(2)
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect())
    };
    let feats_p0 = read_bf16_vec(&mut r, flen)?;
    let feats_p2 = read_bf16_vec(&mut r, flen)?;
    Ok(GazeDataset {
        lp_max,
        hidden,
        chunk,
        samples,
        feats_p0,
        feats_p2,
    })
}

struct AdamState {
    m: Tensor<Inner, 2>,
    v: Tensor<Inner, 2>,
}
struct AdamW {
    b1: f32,
    b2: f32,
    eps: f32,
    wd: f32,
    step: usize,
    st: HashMap<String, AdamState>,
}
impl AdamW {
    fn new(wd: f32) -> Self {
        Self {
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
            wd,
            step: 0,
            st: HashMap::new(),
        }
    }
    fn step_param(
        &mut self,
        key: &str,
        lr: f32,
        p: Tensor<Inner, 2>,
        g: Tensor<Inner, 2>,
    ) -> Tensor<Inner, 2> {
        let s = self.st.entry(key.into()).or_insert_with(|| {
            let (sh, d) = (p.dims(), p.device());
            AdamState {
                m: Tensor::zeros(sh, &d),
                v: Tensor::zeros(sh, &d),
            }
        });
        s.m = s.m.clone() * self.b1 + g.clone() * (1.0 - self.b1);
        s.v = s.v.clone() * self.b2 + g.clone() * g * (1.0 - self.b2);
        let t = self.step as f32 + 1.0;
        let mh = s.m.clone() / (1.0 - self.b1.powf(t));
        let vh = s.v.clone() / (1.0 - self.b2.powf(t));
        let upd = mh / (vh.sqrt() + self.eps) + p.clone() * self.wd;
        p - upd * lr
    }
}

struct Lora {
    a: Tensor<B, 2>,
    b: Tensor<B, 2>,
    scale: f64,
}
impl Lora {
    fn new(inf: usize, outf: usize, r: usize, alpha: f32, dev: &CudaDevice) -> Self {
        let bound = (1.0 / inf as f64).sqrt();
        let a = Tensor::<B, 2>::random([r, inf], Distribution::Uniform(-bound, bound), dev)
            .require_grad();
        let b = Tensor::<B, 2>::zeros([outf, r], dev).require_grad();
        Self {
            a,
            b,
            scale: alpha as f64 / r as f64,
        }
    }
    fn delta(&self) -> Tensor<B, 2> {
        self.b.clone().matmul(self.a.clone()).mul_scalar(self.scale)
    }
    fn delta_inner(&self) -> Tensor<Inner, 2> {
        self.b
            .clone()
            .inner()
            .matmul(self.a.clone().inner())
            .mul_scalar(self.scale)
    }
}

struct GazeMetrics {
    mean_err_deg: f64,
    med_err_deg: f64,
    hit_5deg_pct: f64,
    hit_3deg_pct: f64,
    closer_to_cued_pct: f64,
    first_yaw_sign_pct: f64,
    px_before_mean: f64,
    px_after_mean: f64,
    px_reduced_pct: f64,
    pair_rev_both_ok: usize,
    pair_rev_total: usize,
    pair_5deg_both_ok: usize,
    jerk_rad: f64,
}

fn eval_gaze_split(
    ds: &GazeDataset,
    idxs: &[usize],
    preds_delta: &[Vec<f32>], // [N][chunk * ADIM] predicted delta from s0
) -> GazeMetrics {
    let mut errs_deg = Vec::with_capacity(idxs.len());
    let mut hit5 = 0usize;
    let mut hit3 = 0usize;
    let mut closer = 0usize;
    let mut first_yaw_ok = 0usize;
    let mut px_bef_sum = 0.0f64;
    let mut px_aft_sum = 0.0f64;
    let mut px_red = 0usize;
    let mut jerk_sq = 0.0f64;
    let mut jerk_cnt = 0.0f64;

    // Pair tracking by pair_id: (red_rec, blue_rec)
    let mut by_pair: HashMap<u32, [Option<(f32, f32, bool, bool)>; 2]> = HashMap::new();

    for (pi, &si) in idxs.iter().enumerate() {
        let s = &ds.samples[si];
        let pd = &preds_delta[pi];
        let last = (ds.chunk - 1) * ADIM;
        let pred_dp = pd[last + 4];
        let pred_dy = pd[last + 5];
        let early_dy = pd[15 * ADIM + 5]; // 300 ms first yaw correction

        let err_rad = ((pred_dp - s.dpitch).powi(2) + (pred_dy - s.dyaw).powi(2)).sqrt();
        let err_deg = (err_rad as f64).to_degrees();
        errs_deg.push(err_deg);
        if err_deg <= 5.0 {
            hit5 += 1;
        }
        if err_deg <= 3.0 {
            hit3 += 1;
        }
        if early_dy.signum() == s.dyaw.signum() && early_dy.abs() > 1e-4 {
            first_yaw_ok += 1;
        }

        // Fresh-frame pixel distance to image center after executing (pred_dp, pred_dy)
        let cx = IMG_W as f32 * 0.5;
        let cy = IMG_H as f32 * 0.5;
        let bef_dx = s.cued_u - cx;
        let bef_dy = s.cued_v - cy;
        let bef_dist = (bef_dx * bef_dx + bef_dy * bef_dy).sqrt() as f64;
        // Positive yaw turns left -> target shifts right (+dyaw * YAW_PX_PER_RAD)
        // Positive pitch tilts down -> target shifts up (-dpitch * PITCH_PX_PER_RAD)
        let aft_dx = bef_dx + pred_dy * YAW_PX_PER_RAD;
        let aft_dy = bef_dy - pred_dp * PITCH_PX_PER_RAD;
        let aft_dist = (aft_dx * aft_dx + aft_dy * aft_dy).sqrt() as f64;
        px_bef_sum += bef_dist;
        px_aft_sum += aft_dist;
        let reduced = aft_dist < bef_dist;
        if reduced {
            px_red += 1;
        }

        // Closer to cued target than distractor target
        let (other_dp, other_dy) = target_delta_pitch_yaw(s.other_u, s.other_v);
        let dist_other = ((pred_dp - other_dp).powi(2) + (pred_dy - other_dy).powi(2)).sqrt();
        if err_rad < dist_other {
            closer += 1;
        }

        // Pair record
        let entry = by_pair.entry(s.pair_id).or_insert([None, None]);
        entry[s.cue_is_blue as usize] = Some((early_dy, pred_dy, reduced, err_deg <= 5.0));

        // Pitch/yaw RMS jerk
        for stp in 1..(ds.chunk - 1) {
            for d in [4usize, 5usize] {
                let d2 = pd[(stp + 1) * ADIM + d] - 2.0 * pd[stp * ADIM + d] + pd[(stp - 1) * ADIM + d];
                jerk_sq += (d2 as f64).powi(2);
                jerk_cnt += 1.0;
            }
        }
    }

    let mut pair_rev_ok = 0usize;
    let mut pair_5deg_ok = 0usize;
    let mut pair_tot = 0usize;
    for pair in by_pair.values() {
        if let (Some((ey_r, fy_r, red_r, h5_r)), Some((ey_b, fy_b, red_b, h5_b))) = (pair[0], pair[1]) {
            pair_tot += 1;
            let rev_first = ey_r * ey_b < 0.0;
            let rev_final = fy_r * fy_b < 0.0;
            if rev_first && rev_final && red_r && red_b {
                pair_rev_ok += 1;
            }
            if rev_first && h5_r && h5_b {
                pair_5deg_ok += 1;
            }
        }
    }

    errs_deg.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = idxs.len() as f64;
    GazeMetrics {
        mean_err_deg: errs_deg.iter().sum::<f64>() / n,
        med_err_deg: errs_deg[errs_deg.len() / 2],
        hit_5deg_pct: 100.0 * hit5 as f64 / n,
        hit_3deg_pct: 100.0 * hit3 as f64 / n,
        closer_to_cued_pct: 100.0 * closer as f64 / n,
        first_yaw_sign_pct: 100.0 * first_yaw_ok as f64 / n,
        px_before_mean: px_bef_sum / n,
        px_after_mean: px_aft_sum / n,
        px_reduced_pct: 100.0 * px_red as f64 / n,
        pair_rev_both_ok: pair_rev_ok,
        pair_rev_total: pair_tot,
        pair_5deg_both_ok: pair_5deg_ok,
        jerk_rad: (jerk_sq / jerk_cnt).sqrt(),
    }
}

fn run_train(args: &[String]) -> Result<()> {
    let ds_path = PathBuf::from(arg(args, "--dataset").context("--dataset required")?);
    let smolvla_path = PathBuf::from(arg(args, "--smolvla").context("--smolvla required")?);
    let steps: usize = arg(args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(1000);
    let batch: usize = arg(args, "--batch").and_then(|s| s.parse().ok()).unwrap_or(16);
    let lr_max: f32 = arg(args, "--lr").and_then(|s| s.parse().ok()).unwrap_or(3e-4);
    let rank: usize = arg(args, "--rank").and_then(|s| s.parse().ok()).unwrap_or(8);
    let alpha: f32 = arg(args, "--alpha").and_then(|s| s.parse().ok()).unwrap_or(16.0);
    let only_filter: Option<String> = arg(args, "--only");
    let save_ckpt: Option<PathBuf> = arg(args, "--save-ckpt").map(PathBuf::from);

    let ds = load_gaze_dataset(&ds_path)?;
    let train_idx: Vec<usize> = (0..ds.samples.len()).filter(|&i| ds.samples[i].split == 0).collect();
    let held_idx: Vec<usize> = (0..ds.samples.len()).filter(|&i| ds.samples[i].split == 1).collect();
    let shuf_idx: Vec<usize> = (0..ds.samples.len()).filter(|&i| ds.samples[i].split == 2).collect();
    let intact32_idx: Vec<usize> = held_idx.iter().copied().filter(|&i| ds.samples[i].pair_id < 32).collect();

    // Scale pitch/yaw deltas by 0.25 rad so normalized targets are O(1)
    let del_scale = 0.25f32;
    let mut gt_jerk_sq = 0.0f64;
    let mut gt_jerk_cnt = 0.0f64;
    for &si in &held_idx {
        let s = &ds.samples[si];
        for stp in 1..(ds.chunk - 1) {
            for d in [4usize, 5usize] {
                let d2 = s.actions[(stp + 1) * ADIM + d] - 2.0 * s.actions[stp * ADIM + d] + s.actions[(stp - 1) * ADIM + d];
                gt_jerk_sq += (d2 as f64).powi(2);
                gt_jerk_cnt += 1.0;
            }
        }
    }
    let gt_jerk_rad = (gt_jerk_sq / gt_jerk_cnt).sqrt();

    println!("=== VISUOMOTOR CUED-GAZE FRANKENMODEL (INKLING 2 MINI VISION + TEXT -> SMOLVLA, ZERO PIXEL COORDS, ZERO SAMPLING) ===");
    println!(
        "Samples: {} train, {} held opposite-side ({} pairs), {} pre-Mini shuffled control ({} pairs) | GT min-jerk={gt_jerk_rad:.6} rad | steps={steps}",
        train_idx.len(),
        held_idx.len(),
        held_idx.len() / 2,
        shuf_idx.len(),
        shuf_idx.len() / 2
    );

    let dev = CudaDevice::default();
    let loader = WeightLoader::SingleFile(SingleFileLoader::new(&smolvla_path));
    let head_tr_proto = GraftActionHead::<B>::load(&loader, GraftConfig::inkling2_mini(), &dev);
    let head_ev_proto = GraftActionHead::<Inner>::load(&loader, GraftConfig::inkling2_mini(), &dev);
    let feats_zero = vec![0.0f32; ds.feats_p2.len()];

    // Deterministic held-out ODE noise
    let mut nrng = Rng::new(0x6A2E_E7A1);
    let max_ev = held_idx.len().max(shuf_idx.len());
    let eval_noises: Vec<Vec<f32>> = (0..max_ev)
        .map(|_| (0..ds.chunk * ACT_DIM).map(|_| nrng.normal()).collect())
        .collect();

    let arms: [(&str, u8); 3] = [
        ("G1_blind_zero_hidden", 0),
        ("G2_pass0_shallow_15hz", 1),
        ("G3_pass2_full_8hz", 2),
    ];
    let lora_names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
    let lin_dims = |lyr: &ExpertLayer<B>, nm: &str| -> (usize, usize) {
        let lin = match nm {
            "q_proj" => &lyr.q_proj,
            "k_proj" => &lyr.k_proj,
            "v_proj" => &lyr.v_proj,
            "o_proj" => &lyr.o_proj,
            "gate_proj" => &lyr.gate_proj,
            "up_proj" => &lyr.up_proj,
            "down_proj" => &lyr.down_proj,
            _ => unreachable!(),
        };
        let d = lin.weight.dims();
        (d[1], d[0])
    };

    for (ai, &(arm_name, kind)) in arms.iter().enumerate() {
        if let Some(ref flt) = only_filter {
            if !flt.split(',').any(|tok| arm_name.starts_with(tok.trim())) {
                continue;
            }
        }
        let t0 = Instant::now();
        let mut rng = Rng::new(0x6A2E_1000 + (ai as u64) * 73);
        let feats_src = match kind {
            0 => &feats_zero,
            1 => &ds.feats_p0,
            _ => &ds.feats_p2,
        };

        let head_tr = GraftActionHead::<B> {
            vlm_kv: head_tr_proto.vlm_kv.clone(),
            denoiser: ExpertDenoiser::load(&loader, &head_tr_proto.cfg, &dev),
            proj: mary::models::smolvla::projections::Projections::load(&loader, "model", &dev),
            cfg: head_tr_proto.cfg.clone(),
            graft: GraftConfig::inkling2_mini(),
        };
        let pb = (2.0 / ds.hidden as f64).sqrt() * 0.5;
        let mut projector = Tensor::<B, 2>::random(
            [head_tr.cfg.vlm.width, ds.hidden],
            Distribution::Normal(0.0, pb),
            &dev,
        )
        .require_grad();
        let mut loras: HashMap<String, Lora> = HashMap::new();
        for l in 0..head_tr.denoiser.n_layers() {
            for nm in lora_names {
                let (inf, outf) = lin_dims(head_tr.denoiser.layer(l), nm);
                loras.insert(format!("{l}.{nm}"), Lora::new(inf, outf, rank, alpha, &dev));
            }
        }
        let mut opt = AdamW::new(1e-4);
        println!("\n--- Training {arm_name} ---");

        for step in 1..=steps {
            let p = step as f32 / steps as f32;
            let lr = if step <= 50 {
                lr_max * (step as f32 / 50.0)
            } else {
                lr_max * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };

            let mut h_b = Vec::with_capacity(batch * ds.lp_max * ds.hidden);
            let mut vl = Vec::with_capacity(batch);
            let mut st_b = vec![0.0f32; batch * ACT_DIM];
            let mut a_b = vec![0.0f32; batch * ds.chunk * ACT_DIM];
            let mut eps_b = vec![0.0f32; batch * ds.chunk * ACT_DIM];
            let mut t_b = Vec::with_capacity(batch);

            for bi in 0..batch {
                let si = train_idx[rng.range(train_idx.len())];
                let s = &ds.samples[si];
                let off = si * ds.lp_max * ds.hidden;
                h_b.extend_from_slice(&feats_src[off..off + ds.lp_max * ds.hidden]);
                vl.push(s.valid_len);
                for d in 0..ADIM {
                    st_b[bi * ACT_DIM + d] = s.s0[d] / del_scale;
                }
                t_b.push(0.02 + 0.96 * rng.u01());
                for stp in 0..ds.chunk {
                    for d in 0..ADIM {
                        let del = s.actions[stp * ADIM + d] - s.s0[d];
                        a_b[(bi * ds.chunk + stp) * ACT_DIM + d] = del / del_scale;
                    }
                    for d in 0..ACT_DIM {
                        eps_b[(bi * ds.chunk + stp) * ACT_DIM + d] = rng.normal();
                    }
                }
            }

            let h_t = Tensor::<B, 3>::from_data(TensorData::new(h_b, [batch, ds.lp_max, ds.hidden]), &dev);
            let st_t = Tensor::<B, 3>::from_data(TensorData::new(st_b, [batch, 1, ACT_DIM]), &dev);
            let a_t = Tensor::<B, 3>::from_data(TensorData::new(a_b, [batch, ds.chunk, ACT_DIM]), &dev);
            let eps_t = Tensor::<B, 3>::from_data(TensorData::new(eps_b, [batch, ds.chunk, ACT_DIM]), &dev);
            let t_t = Tensor::<B, 1>::from_data(TensorData::new(t_b, [batch]), &dev);
            let t3 = t_t.clone().reshape([batch, 1, 1]);
            let x_t = eps_t.clone().mul(t3.clone()) + a_t.clone().mul(t3.neg().add_scalar(1.0));
            let v_star = eps_t - a_t.clone();

            let adapted: Vec<ExpertLayer<B>> = (0..head_tr.denoiser.n_layers())
                .map(|l| {
                    head_tr.denoiser.layer(l).map_linears(|nm, lin| Linear {
                        weight: lin.weight.clone() + loras[&format!("{l}.{nm}")].delta(),
                        bias: lin.bias.clone(),
                    })
                })
                .collect();

            let (ck, cv) = head_tr.build_prefix_kv(&projector, h_t, Some(st_t), &dev);
            let (sp, qp, sm, cm) = masked_denoise_masks::<B>(ds.lp_max, &vl, true, ds.chunk, &dev);
            let v_hat = head_tr.predict_velocity(&adapted, ck, cv, x_t.clone(), t_t.clone(), sp, qp, sm, cm, &dev);
            let (loss, lf, lv, la) = flow_matching_smooth_loss(v_hat, v_star, x_t, a_t, t_t, ADIM, 2.0, 4.0);

            let grads = loss.backward();
            opt.step += 1;
            if let Some(gp) = projector.grad(&grads) {
                let np = opt.step_param("projector", lr, projector.inner(), gp);
                projector = Tensor::<B, 2>::from_inner(np).require_grad();
            }
            for (k, lo) in loras.iter_mut() {
                if let Some(ga) = lo.a.grad(&grads) {
                    let na = opt.step_param(&format!("{k}.a"), lr, lo.a.clone().inner(), ga);
                    lo.a = Tensor::<B, 2>::from_inner(na).require_grad();
                }
                if let Some(gb) = lo.b.grad(&grads) {
                    let nb = opt.step_param(&format!("{k}.b"), lr, lo.b.clone().inner(), gb);
                    lo.b = Tensor::<B, 2>::from_inner(nb).require_grad();
                }
            }
            if step == 1 || step % 250 == 0 || step == steps {
                let lf_v: f32 = lf.inner().into_scalar();
                let lv_v: f32 = lv.inner().into_scalar();
                let la_v: f32 = la.inner().into_scalar();
                println!("  step {:>4}/{steps} | flow={lf_v:.4} vel={lv_v:.5} acc={la_v:.5} ({:.1}s)", step, t0.elapsed().as_secs_f64());
            }
        }

        // Plain inference rollout evaluation (NO Autodiff)
        let eval_head = GraftActionHead::<Inner> {
            vlm_kv: head_ev_proto.vlm_kv.clone(),
            denoiser: ExpertDenoiser::load(&loader, &head_ev_proto.cfg, &dev),
            proj: mary::models::smolvla::projections::Projections::load(&loader, "model", &dev),
            cfg: head_ev_proto.cfg.clone(),
            graft: GraftConfig::inkling2_mini(),
        };
        let eval_layers: Vec<ExpertLayer<Inner>> = (0..eval_head.denoiser.n_layers())
            .map(|l| {
                eval_head.denoiser.layer(l).map_linears(|nm, lin| Linear {
                    weight: lin.weight.clone() + loras[&format!("{l}.{nm}")].delta_inner(),
                    bias: lin.bias.clone(),
                })
            })
            .collect();
        let proj_inner = projector.inner();

        let rollout_split_steps = |idxs: &[usize], num_steps: usize| -> Vec<Vec<f32>> {
            let mut out_all = Vec::with_capacity(idxs.len());
            for start in (0..idxs.len()).step_by(16) {
                let end = (start + 16).min(idxs.len());
                let bsz = end - start;
                let mut h_b = Vec::with_capacity(bsz * ds.lp_max * ds.hidden);
                let mut vl = Vec::with_capacity(bsz);
                let mut st_b = vec![0.0f32; bsz * ACT_DIM];
                let mut n_b = Vec::with_capacity(bsz * ds.chunk * ACT_DIM);
                for (bi, pos_i) in (start..end).enumerate() {
                    let si = idxs[pos_i];
                    let s = &ds.samples[si];
                    let off = si * ds.lp_max * ds.hidden;
                    h_b.extend_from_slice(&feats_src[off..off + ds.lp_max * ds.hidden]);
                    vl.push(s.valid_len);
                    for d in 0..ADIM {
                        st_b[bi * ACT_DIM + d] = s.s0[d] / del_scale;
                    }
                    n_b.extend_from_slice(&eval_noises[pos_i]);
                }
                let h_t = Tensor::<Inner, 3>::from_data(TensorData::new(h_b, [bsz, ds.lp_max, ds.hidden]), &dev);
                let st_t = Tensor::<Inner, 3>::from_data(TensorData::new(st_b, [bsz, 1, ACT_DIM]), &dev);
                let n_t = Tensor::<Inner, 3>::from_data(TensorData::new(n_b, [bsz, ds.chunk, ACT_DIM]), &dev);
                let out = eval_head.rollout_masked_with_layers(
                    &eval_layers,
                    &proj_inner,
                    h_t,
                    &vl,
                    Some(st_t),
                    n_t,
                    num_steps,
                    &dev,
                );
                let ov: Vec<f32> = out.into_data().convert::<f32>().to_vec().unwrap();
                for bi in 0..bsz {
                    let mut p = vec![0.0f32; ds.chunk * ADIM];
                    for stp in 0..ds.chunk {
                        for d in 0..ADIM {
                            p[stp * ADIM + d] = ov[(bi * ds.chunk + stp) * ACT_DIM + d] * del_scale;
                        }
                    }
                    out_all.push(p);
                }
            }
            out_all
        };

        for &nsteps in &[10usize, 5, 4, 2, 1] {
            let held_preds = rollout_split_steps(&held_idx, nsteps);
            let m_held = eval_gaze_split(&ds, &held_idx, &held_preds);
            println!(
                "  => {arm_name} [steps={nsteps:>2}] HELD-128-PAIRS: err={:.2}deg (med {:.2}deg) | <=5deg={:.1}% <=3deg={:.1}% | closer={:.1}% | 1stYawSign={:.1}% | px {:.1}->{:.1} ({:.1}% red) | PairRev={}/{} Pair<=5deg={}/{} | jerk={:.5}",
                m_held.mean_err_deg,
                m_held.med_err_deg,
                m_held.hit_5deg_pct,
                m_held.hit_3deg_pct,
                m_held.closer_to_cued_pct,
                m_held.first_yaw_sign_pct,
                m_held.px_before_mean,
                m_held.px_after_mean,
                m_held.px_reduced_pct,
                m_held.pair_rev_both_ok,
                m_held.pair_rev_total,
                m_held.pair_5deg_both_ok,
                m_held.pair_rev_total,
                m_held.jerk_rad
            );
        }

        let intact32_preds = rollout_split_steps(&intact32_idx, 10);
        let shuf32_preds = rollout_split_steps(&shuf_idx, 10);
        let m_i32 = eval_gaze_split(&ds, &intact32_idx, &intact32_preds);
        let m_s32 = eval_gaze_split(&ds, &shuf_idx, &shuf32_preds);
        println!(
            "     INTACT-32  : err={:.2}deg <=5deg={:.1}% px {:.1}->{:.1} ({:.1}% red) PairRev={}/{} Pair<=5deg={}/{}",
            m_i32.mean_err_deg, m_i32.hit_5deg_pct, m_i32.px_before_mean, m_i32.px_after_mean, m_i32.px_reduced_pct,
            m_i32.pair_rev_both_ok, m_i32.pair_rev_total, m_i32.pair_5deg_both_ok, m_i32.pair_rev_total
        );
        println!(
            "     SHUFFLED-32: err={:.2}deg <=5deg={:.1}% px {:.1}->{:.1} ({:.1}% red) PairRev={}/{} Pair<=5deg={}/{}",
            m_s32.mean_err_deg, m_s32.hit_5deg_pct, m_s32.px_before_mean, m_s32.px_after_mean, m_s32.px_reduced_pct,
            m_s32.pair_rev_both_ok, m_s32.pair_rev_total, m_s32.pair_5deg_both_ok, m_s32.pair_rev_total
        );

        if let Some(ref ckpt_path) = save_ckpt {
            if let Some(parent) = ckpt_path.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut cw = BufWriter::new(File::create(ckpt_path)?);
            cw.write_all(b"MFRC0001")?;
            write_u32(&mut cw, ds.hidden as u32)?;
            write_u32(&mut cw, rank as u32)?;
            write_f32_slice(&mut cw, &[alpha])?;
            let pv: Vec<f32> = proj_inner.clone().into_data().convert::<f32>().to_vec().unwrap();
            write_u32(&mut cw, pv.len() as u32)?;
            write_f32_slice(&mut cw, &pv)?;
            for l in 0..eval_head.denoiser.n_layers() {
                for nm in lora_names {
                    let lo = &loras[&format!("{l}.{nm}")];
                    let av: Vec<f32> = lo.a.clone().inner().into_data().convert::<f32>().to_vec().unwrap();
                    let bv: Vec<f32> = lo.b.clone().inner().into_data().convert::<f32>().to_vec().unwrap();
                    write_u32(&mut cw, av.len() as u32)?;
                    write_f32_slice(&mut cw, &av)?;
                    write_u32(&mut cw, bv.len() as u32)?;
                    write_f32_slice(&mut cw, &bv)?;
                }
            }
            cw.flush()?;
            println!("  Saved checkpoint for {arm_name} -> {}", ckpt_path.display());
        }
    }

    println!("MINI_FRANKEN_GAZE_OK");
    Ok(())
}

/// Live 3-frame closed-loop visual servoing on Stars GB10 with real Inkling 2
/// Mini (`pass0_tap_images`, 18/48 visits) + trained `GraftActionHead<Inner>`
/// fighting `pisib-patod`'s measured desk-Reachy neck backlash & stick-slip
/// (`wiki:f92cac3d`: 70% same-dir gain, 40% reversal gain, 0.03 rad deadzone,
/// 0.02 rad cross-axis drag — zero retraining on backlash!).
fn run_closed_loop(args: &[String]) -> Result<()> {
    let pile_path = PathBuf::from(arg(args, "--pile").context("--pile required")?);
    let col_str = arg(args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let smolvla_path = PathBuf::from(arg(args, "--smolvla").context("--smolvla required")?);
    let ckpt_path = PathBuf::from(arg(args, "--ckpt").context("--ckpt required")?);
    let n_pairs: usize = arg(args, "--pairs").and_then(|s| s.parse().ok()).unwrap_or(32);

    let dev = CudaDevice::default();
    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    let geom = model.vision_geometry()?;
    let img_tok_id = model.image_token_id();
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tok = model.tokenizer();
    println!("Inkling 2 Mini bound in {:.2}s", t_open.elapsed().as_secs_f64());

    let red_tail: Vec<u32> = tok.encode(" Look at the red circle.", false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
    let blue_tail: Vec<u32> = tok.encode(" Look at the blue circle.", false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();

    // Load SmolVLA action head + trained Pass-0 LoRA checkpoint
    let loader = WeightLoader::SingleFile(SingleFileLoader::new(&smolvla_path));
    let head = GraftActionHead::<Inner>::load(&loader, GraftConfig::inkling2_mini(), &dev);

    let mut cr = BufReader::new(File::open(&ckpt_path)?);
    let mut cmagic = [0u8; 8];
    cr.read_exact(&mut cmagic)?;
    ensure!(&cmagic == b"MFRC0001", "bad ckpt magic");
    let ck_hidden = read_u32(&mut cr)? as usize;
    let rank = read_u32(&mut cr)? as usize;
    let alpha = read_f32_vec(&mut cr, 1)?[0];
    let scale = alpha as f64 / rank as f64;
    ensure!(ck_hidden == HIDDEN);
    let plen = read_u32(&mut cr)? as usize;
    let pvec = read_f32_vec(&mut cr, plen)?;
    let projector = Tensor::<Inner, 2>::from_data(TensorData::new(pvec, [head.cfg.vlm.width, HIDDEN]), &dev);

    let lora_names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
    let mut merged_layers = Vec::with_capacity(head.denoiser.n_layers());
    for l in 0..head.denoiser.n_layers() {
        let mut deltas: HashMap<&'static str, Tensor<Inner, 2>> = HashMap::new();
        for &nm in &lora_names {
            let alen = read_u32(&mut cr)? as usize;
            let avec = read_f32_vec(&mut cr, alen)?;
            let blen = read_u32(&mut cr)? as usize;
            let bvec = read_f32_vec(&mut cr, blen)?;
            let inf = alen / rank;
            let outf = blen / rank;
            let a_t = Tensor::<Inner, 2>::from_data(TensorData::new(avec, [rank, inf]), &dev);
            let b_t = Tensor::<Inner, 2>::from_data(TensorData::new(bvec, [outf, rank]), &dev);
            deltas.insert(nm, b_t.matmul(a_t).mul_scalar(scale));
        }
        let layer = head.denoiser.layer(l).map_linears(|nm, lin| Linear {
            weight: lin.weight.clone() + deltas[nm].clone(),
            bias: lin.bias.clone(),
        });
        merged_layers.push(layer);
    }
    println!("Loaded merged Pass-0 GraftActionHead checkpoint ({})", ckpt_path.display());

    // 1. Parity verification: pass0_tap_images vs append_with_images_tapped(CacheId { layer: 17, pass: 0 })
    let mut rng = Rng::new(0xC105_ED10_2026);
    let check_sc = gen_scene(&mut rng, true);
    let check_rgb = render_scene_rgb(&check_sc);
    let check_im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(&check_rgb) })
        .map_err(|e| anyhow::anyhow!(e))?;
    let mut check_ids = vec![img_tok_id; check_im.tokens()];
    check_ids.extend_from_slice(&red_tail);

    let tap_p0 = TapPoints::after_visits(model.config(), &[CacheId { layer: 17, pass: 0 }])?;
    session.reset();
    let (_, ref_taps) = session.append_with_images_tapped(&check_ids, std::slice::from_ref(&check_im), Rows::Last, &tap_p0)?;
    let ref_v: Vec<f32> = ref_taps[0].clone().into_data().convert::<f32>().to_vec().unwrap();
    let fast_h = session.pass0_tap_images(&check_ids, std::slice::from_ref(&check_im))?;
    let fast_v: Vec<f32> = fast_h.clone().into_data().convert::<f32>().to_vec().unwrap();
    let max_diff = ref_v.iter().zip(&fast_v).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Parity check pass0_tap_images vs append_with_images_tapped(L17 p0): max_abs_diff={max_diff:.6e}");
    ensure!(max_diff < 1e-4, "pass0_tap_images mismatch: {max_diff}");

    // 2. End-to-end GB10 CUDA closed-loop tick benchmark (preprocess -> pass0_tap_images -> GraftActionHead rollout)
    let del_scale = 0.25f32;
    let st_zero = Tensor::<Inner, 3>::zeros([1, 1, ACT_DIM], &dev);
    let mut nrng = Rng::new(0x71C4_B34C);
    let noise_vec: Vec<f32> = (0..CHUNK * ACT_DIM).map(|_| nrng.normal()).collect();
    let noise_1 = Tensor::<Inner, 3>::from_data(TensorData::new(noise_vec, [1, CHUNK, ACT_DIM]), &dev);

    for &nsteps in &[10usize, 4, 2] {
        // Warmup 2x
        for _ in 0..2 {
            let h = session.pass0_tap_images(&check_ids, std::slice::from_ref(&check_im))?;
            let lp = h.dims()[0];
            let out = head.rollout_with_layers(&merged_layers, &projector, h.reshape([1, lp, HIDDEN]), Some(st_zero.clone()), noise_1.clone(), nsteps, &dev);
            let _ = out.sum().into_scalar();
        }
        let mut p0_ms = Vec::new();
        let mut act_ms = Vec::new();
        let mut tot_ms = Vec::new();
        for _ in 0..7 {
            let t_all = Instant::now();
            let im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(&check_rgb) })
                .map_err(|e| anyhow::anyhow!(e))?;
            let h = session.pass0_tap_images(&check_ids, std::slice::from_ref(&im))?;
            let _ = h.clone().slice([0..1, 0..1]).into_data(); // sync boundary for stage timing
            let t_p0 = t_all.elapsed().as_secs_f64() * 1e3;
            let lp = h.dims()[0];
            let out = head.rollout_with_layers(&merged_layers, &projector, h.reshape([1, lp, HIDDEN]), Some(st_zero.clone()), noise_1.clone(), nsteps, &dev);
            let _ = out.into_data();
            let t_tot = t_all.elapsed().as_secs_f64() * 1e3;
            p0_ms.push(t_p0);
            act_ms.push(t_tot - t_p0);
            tot_ms.push(t_tot);
        }
        p0_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        act_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        tot_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_tot = tot_ms[3];
        println!(
            "GB10 E2E Visuomotor Tick [euler_steps={nsteps:>2}]: pass0_vision={:.2} ms + action_head={:.2} ms = total {:.2} ms ({:.2} Hz!)",
            p0_ms[3],
            act_ms[3],
            med_tot,
            1000.0 / med_tot
        );
    }

    // 3. Live 3-frame closed-loop visual servoing under pisib-patod's measured desk-Reachy backlash (wiki:f92cac3d)
    // Backlash model:
    //   - Same direction as last move: reaches 70% of command (loses 30%, min deadzone 0.03 rad)
    //   - Reversing direction: reaches 40% of command (loses 60%, min deadzone 0.03 rad)
    //   - Cross-axis drag: 0.08 * other_axis_move (typical 0.01-0.04 rad)
    let apply_backlash_move = |cmd_dp: f32, cmd_dy: f32, prev_dir_p: &mut f32, prev_dir_y: &mut f32| -> (f32, f32) {
        let step_axis = |cmd: f32, prev_dir: &mut f32| -> f32 {
            if cmd.abs() < 0.03 {
                return 0.0; // stick-slip deadzone from f92cac3d
            }
            let dir = cmd.signum();
            let gain = if *prev_dir != 0.0 && (dir * *prev_dir) < 0.0 {
                0.40 // reversal shortfall (37-43% measured)
            } else {
                0.70 // same-direction shortfall (60-81% measured)
            };
            *prev_dir = dir;
            cmd * gain
        };
        let raw_dp = step_axis(cmd_dp, prev_dir_p);
        let raw_dy = step_axis(cmd_dy, prev_dir_y);
        // Cross-axis coupling (0.01-0.05 rad observed in f92cac3d)
        let real_dp = raw_dp + 0.08 * raw_dy;
        let real_dy = raw_dy - 0.06 * raw_dp;
        (real_dp, real_dy)
    };

    let scenes: Vec<Scene> = (0..n_pairs).map(|_| gen_scene(&mut rng, true)).collect();
    println!("\n=== LIVE 3-FRAME CLOSED-LOOP VISUAL SERVOING UNDER PISIB-PATOD BACKLASH ({} OPPOSITE-SIDE PAIRS = {} EPISODES, ZERO BACKLASH RETRAINING) ===", n_pairs, n_pairs * 2);

    for &nsteps in &[4usize, 2] {
        let mut px_by_iter = [0.0f64; 4]; // iter 0 = start, 1..=3 = after move 1..3
        let mut deg_by_iter = [0.0f64; 4];
        let mut hit5_by_iter = [0usize; 4];
        let mut n_ep = 0usize;
        let mut pair_both_under5 = 0usize;

        for (pi, base_sc) in scenes.iter().enumerate() {
            let mut both_ok = true;
            for cue_blue in [false, true] {
                n_ep += 1;
                let mut sc = *base_sc;
                // Pretend the head previously moved AWAY from the cued target so Move 1 triggers worst-case 40% reversal backlash!
                let (init_u, init_v) = if cue_blue { (sc.ub, sc.vb) } else { (sc.ur, sc.vr) };
                let (init_dp, init_dy) = target_delta_pitch_yaw(init_u, init_v);
                let mut prev_dir_p = -init_dp.signum();
                let mut prev_dir_y = -init_dy.signum();

                let mut cur_s0 = sc.s0;
                let tail = if cue_blue { &blue_tail } else { &red_tail };

                for it in 0..=3 {
                    let (cu, cv) = if cue_blue { (sc.ub, sc.vb) } else { (sc.ur, sc.vr) };
                    let dx = cu - IMG_W as f32 * 0.5;
                    let dy = cv - IMG_H as f32 * 0.5;
                    let px_d = (dx * dx + dy * dy).sqrt() as f64;
                    let (rem_dp, rem_dy) = target_delta_pitch_yaw(cu, cv);
                    let deg_d = ((rem_dp * rem_dp + rem_dy * rem_dy).sqrt() as f64).to_degrees();
                    px_by_iter[it] += px_d;
                    deg_by_iter[it] += deg_d;
                    if deg_d <= 5.0 {
                        hit5_by_iter[it] += 1;
                    }
                    if it == 3 {
                        if deg_d > 5.0 {
                            both_ok = false;
                        }
                        break;
                    }

                    // Render fresh frame from current head view, run real Inkling 2 Mini Pass 0 + GraftActionHead!
                    let rgb = render_scene_rgb(&sc);
                    let im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(&rgb) })
                        .map_err(|e| anyhow::anyhow!(e))?;
                    let mut ids = vec![img_tok_id; im.tokens()];
                    ids.extend_from_slice(tail);

                    let h = session.pass0_tap_images(&ids, std::slice::from_ref(&im))?;
                    let lp = h.dims()[0];
                    let mut st_v = vec![0.0f32; ACT_DIM];
                    for d in 0..ADIM {
                        st_v[d] = cur_s0[d] / del_scale;
                    }
                    let st_t = Tensor::<Inner, 3>::from_data(TensorData::new(st_v, [1, 1, ACT_DIM]), &dev);
                    let out = head.rollout_with_layers(
                        &merged_layers,
                        &projector,
                        h.reshape([1, lp, HIDDEN]),
                        Some(st_t),
                        noise_1.clone(),
                        nsteps,
                        &dev,
                    );
                    let ov: Vec<f32> = out.into_data().convert::<f32>().to_vec().unwrap();
                    let last = (CHUNK - 1) * ACT_DIM;
                    let cmd_dp = ov[last + 4] * del_scale;
                    let cmd_dy = ov[last + 5] * del_scale;

                    // Execute commanded head move through pisib-patod's backlash + deadzone + cross-axis drag!
                    let (real_dp, real_dy) = apply_backlash_move(cmd_dp, cmd_dy, &mut prev_dir_p, &mut prev_dir_y);
                    cur_s0[4] += real_dp;
                    cur_s0[5] += real_dy;
                    // Update both targets' pixel positions in the fresh camera frame after real head motion
                    sc.ur += real_dy * YAW_PX_PER_RAD;
                    sc.vr -= real_dp * PITCH_PX_PER_RAD;
                    sc.ub += real_dy * YAW_PX_PER_RAD;
                    sc.vb -= real_dp * PITCH_PX_PER_RAD;
                }
            }
            if both_ok {
                pair_both_under5 += 1;
            }
            let _ = pi;
        }
        let nf = n_ep as f64;
        println!(
            "  [euler_steps={nsteps}] Frame0 (start): {:.1}px / {:.2}deg ({:.1}% <=5deg) -> Move1 (40% rev backlash!): {:.1}px / {:.2}deg ({:.1}%) -> Move2: {:.1}px / {:.2}deg ({:.1}%) -> Move3: {:.1}px / {:.2}deg ({:.1}% <=5deg) | PairBoth<=5deg={}/{n_pairs}",
            px_by_iter[0] / nf, deg_by_iter[0] / nf, 100.0 * hit5_by_iter[0] as f64 / nf,
            px_by_iter[1] / nf, deg_by_iter[1] / nf, 100.0 * hit5_by_iter[1] as f64 / nf,
            px_by_iter[2] / nf, deg_by_iter[2] / nf, 100.0 * hit5_by_iter[2] as f64 / nf,
            px_by_iter[3] / nf, deg_by_iter[3] / nf, 100.0 * hit5_by_iter[3] as f64 / nf,
            pair_both_under5,
        );
    }
    println!("MINI_FRANKEN_CLOSED_LOOP_OK");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match arg(&args, "--mode").as_deref() {
        Some("extract") => run_extract(&args),
        Some("train") => run_train(&args),
        Some("closed-loop") => run_closed_loop(&args),
        other => anyhow::bail!("expected --mode extract|train|closed-loop, got {other:?}"),
    }
}
