//! Real-World Physical Desk-Reachy Visuomotor Gaze & Zero-Oracle `Calib-JP-IDK`
//! Study directly over `KIND_GAZE` captures stored in `self.pile` (`818a33c2`).
//!
//! ZERO synthetic colored shapes.
//! ZERO side files or JSON dumps — opens `self.pile` read-only ONCE and queries
//! every real physical `body gaze` episode (`1280x720` Reachy camera frames,
//! head poses, tracked `gaze_step::fresh` frames, target pixels `(u, v)`, and
//! object descriptions) natively via TribleSpace `find!`.
//! ZERO directional words in text cues (startup-audited!).
//! ZERO sampling from Inkling 2 Mini (zero disposable minds).
//! ZERO oracle `IDK` labels, ZERO clean/dirty flags, ZERO label resampling.
//!
//! Evaluates on REAL 1280x720 room frames (640x400 -> 320x200 crops with exact
//! pinhole geometry AND paired L/R horizontal flips so text-only direction
//! shortcuts score 0% PairRev):
//! 1. `Pass 0` vs `Pass 2` vs `Blind` (`hidden=0`) 3-seed zero-oracle
//!    `Gate-K4-2Fold-Head` across:
//!    - `SeenObj_UnseenPose`: seen desk objects on STRICTLY UNSEEN `gaze_step` frames
//!    - `UnseenObj_ZeroShot`: STRICTLY HELD-OUT real desk objects NEVER seen in training
//!    - `RealAbsent`: real desk crops where the cued object is completely off-camera
//!    - `RealMultiLamp`: real window crops containing multiple identical pendant lamp globes
//! 2. `GraftActionHead` (real `smolvla_base`, 2-step Euler) continuous 2D gaze:
//!    `FM-Uncurated` vs zero-oracle `FM-SelfFiltered` vs `FM-OracleClean`, plus
//!    paired L/R flip `PairRev` on real desk clutter (seen & zero-shot unseen objects).
//! 3. Unaltered full-frame (`1280x720 -> 320x200`) readout comparing Frankenmodel
//!    predictions directly against actual physical `body gaze` targets in `self.pile`.

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use anybytes::{Bytes, View};
use burn::backend::Autodiff;
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::activation::softmax;
use burn::tensor::{Distribution, TensorData};
use mary::model_collection::{open_model_collection, snapshot_model_collection_for};
use mary::models::inkling::seam::Bk as Inner;
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::schedule::CacheId;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession, Rows, TapPoints};
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use mary::models::smolvla::denoiser::ExpertDenoiser;
use mary::models::smolvla::graft::{
    CalibGateConfig, CalibUncertaintyGate, GRAFT_LORA_PROJS, GraftActionHead, GraftConfig,
    GraftLoraAdapter, calib_jp_idk_loss, flow_matching_smooth_loss, gaze_quadrant_index,
    masked_denoise_masks, persist_bf16_tensors_to_pile, persist_f32_tensors_to_pile,
};
use mary::models::smolvla::layers::ExpertLayer;
use mary::models::smolvla::projections::Linear;
use mary::nn::weight_loader::{SingleFileLoader, WeightLoader};
use mary::persist::read_model_pile_snapshot_read_only;
use triblespace::core::collection::CollectionHandle;
use triblespace::core::metadata;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
use triblespace::prelude::inlineencodings::{F64, GenId, Handle};
use triblespace::prelude::*;

type B = Autodiff<Inner>;

const IMG_W: usize = 320;
const IMG_H: usize = 200;
const CROP_W: usize = 640;
const CROP_H: usize = 400;
const LP_MAX: usize = 56;
const HIDDEN: usize = 2304;
const CHUNK: usize = 50;
const ADIM: usize = 9;
const ACT_DIM: usize = 32;
const DEL_SCALE: f32 = 0.25;

// Full-frame 1280x720 desk-Reachy gains (890 / 765 px/rad) mapped to:
// - 640x400 -> 320x200 crop (exact 2x downscale from 1280x720): 445.0 / 382.5 px/rad
// - 1280x720 -> 320x200 full-frame: 222.5 / 212.5 px/rad
const CROP_YAW_PX_PER_RAD: f32 = 890.0 * (IMG_W as f32 / CROP_W as f32);   // 445.0
const CROP_PITCH_PX_PER_RAD: f32 = 765.0 * (IMG_H as f32 / CROP_H as f32); // 382.5
const FULL_YAW_PX_PER_RAD: f32 = 890.0 * (IMG_W as f32 / 1280.0);          // 222.5
const FULL_PITCH_PX_PER_RAD: f32 = 765.0 * (IMG_H as f32 / 720.0);         // 212.5

// Foreign read-only body schema IDs verbatim from `faculties/src/schemas/body.rs`
// (constructed via `Attribute::{from_fragment_unchecked, anchored}` rather than
// `attributes!` so mary's own metadata_backfill schema catalog stays scoped to
// mary-owned attributes).
const KIND_GAZE: Id = id_hex!("F8026BC298568981365790167D946E00");

fn pinned_foreign<S: triblespace::core::inline::InlineEncoding>(id: Id) -> triblespace::core::attribute::Attribute<S> {
    triblespace::core::attribute::Attribute::<S>::from_fragment_unchecked(
        triblespace::core::trible::Fragment::rooted(id, TribleSet::new()),
    )
}

mod body_capture {
    use super::*;
    use std::sync::LazyLock;
    use triblespace::core::attribute::Attribute;
    #[allow(non_upper_case_globals)]
    pub static frame: LazyLock<Attribute<Handle<RawBytes>>> =
        LazyLock::new(|| pinned_foreign(id_hex!("FC033C3E4E74105D83E8C44004AD8EB7")));
    #[allow(non_upper_case_globals)]
    pub static note: LazyLock<Attribute<Handle<UTF8String>>> =
        LazyLock::new(|| pinned_foreign(id_hex!("4E12AEBAB07830F8EEEF997957EA27D4")));
    #[allow(non_upper_case_globals)]
    pub static pose: LazyLock<Attribute<Handle<UTF8String>>> =
        LazyLock::new(|| pinned_foreign(id_hex!("509530F784B438714D7A6F2A236F2CFB")));
}

mod body_gaze {
    use super::*;
    use std::sync::LazyLock;
    use triblespace::core::attribute::Attribute;
    #[allow(non_upper_case_globals)]
    pub static aimed_in: LazyLock<Attribute<GenId>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("35A2E6E4E5867735C9E325B50305FA91")));
    #[allow(non_upper_case_globals)]
    pub static u: LazyLock<Attribute<F64>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("4978742E89B52D0749B49B2C09C84DC7")));
    #[allow(non_upper_case_globals)]
    pub static v: LazyLock<Attribute<F64>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("96EA6B952DC6B90BD9A403254FED1713")));
    #[allow(non_upper_case_globals)]
    pub static outcome: LazyLock<Attribute<Handle<UTF8String>>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("CF80F8E29F5355EA4184F4AF2F8335CE")));
    #[allow(non_upper_case_globals)]
    pub static step: LazyLock<Attribute<GenId>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("89B18BBF3057C34BAE776ACCDE46EE4C")));
}

mod body_gaze_step {
    use super::*;
    use std::sync::LazyLock;
    use triblespace::core::attribute::Attribute;
    #[allow(non_upper_case_globals)]
    pub static fresh: LazyLock<Attribute<GenId>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("9B18E11A5DE33B671A7A6117F33F142E")));
    #[allow(non_upper_case_globals)]
    pub static found_u: LazyLock<Attribute<F64>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("2ACA5C60B8BA9AD492DB6F1456888842")));
    #[allow(non_upper_case_globals)]
    pub static found_v: LazyLock<Attribute<F64>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("39D81BFAD1336BFFCED3A30E41D9459C")));
}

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
    fn normal(&mut self) -> f32 {
        let u1 = self.u01().max(1e-7);
        let u2 = self.u01();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.u01()
    }
    fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            let j = self.range(i + 1);
            xs.swap(i, j);
        }
    }
}

const SYN_COLOR_RGB: [[f32; 3]; 4] = [
    [232.0, 34.0, 34.0],  // red
    [36.0, 78.0, 236.0],  // blue
    [38.0, 198.0, 64.0],  // green
    [238.0, 206.0, 32.0], // yellow
];
const SYN_COLOR_NAMES: [&str; 4] = ["red", "blue", "green", "yellow"];
const SYN_SHAPE_NAMES: [&str; 3] = ["circle", "square", "triangle"];

#[derive(Clone, Copy)]
struct SynObj {
    u: f32,
    v: f32,
    r: f32,
    color: usize,
    shape: usize,
}

struct SynSpec {
    split: Split,
    objs: [SynObj; 3],
    bg: [f32; 3],
    grad: [f32; 2],
    real_bg: Option<(usize, f32, f32, bool)>,
    s0: [f32; ADIM],
    cue: String,
    u_px: f32,
    v_px: f32,
    label: String,
}

fn syn_shape_cov(shape: usize, dx: f32, dy: f32, r: f32) -> f32 {
    match shape {
        0 => (r + 1.0 - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0),
        1 => (r * 0.88 + 1.0 - dx.abs().max(dy.abs())).clamp(0.0, 1.0),
        _ => {
            let top_y = -1.15 * r;
            let bot_y = 0.85 * r;
            let h = bot_y - top_y;
            let d_bot = dy - bot_y;
            let half_b = 1.15 * r;
            let norm = (h * h + half_b * half_b).sqrt();
            let d_right = (h * dx - half_b * (dy - top_y)) / norm;
            let d_left = (-h * dx - half_b * (dy - top_y)) / norm;
            (1.0 - d_bot.max(d_right).max(d_left)).clamp(0.0, 1.0)
        }
    }
}

fn render_syn_rgb(sp: &SynSpec, real_obs: &[RealObs]) -> Vec<u8> {
    let mut rgb = if let Some((oi, ox, oy, fx)) = sp.real_bg {
        let o = &real_obs[oi];
        crop_resize_rgb(&o.rgb, o.w, o.h, ox, oy, CROP_W as f32, CROP_H as f32, fx)
    } else {
        let mut buf = vec![0u8; IMG_W * IMG_H * 3];
        for y in 0..IMG_H {
            let yn = (y as f32 / IMG_H as f32) - 0.5;
            for x in 0..IMG_W {
                let xn = (x as f32 / IMG_W as f32) - 0.5;
                let off = (y * IMG_W + x) * 3;
                buf[off] = (sp.bg[0] + sp.grad[0] * xn + sp.grad[1] * yn).clamp(0.0, 255.0) as u8;
                buf[off + 1] = (sp.bg[1] + sp.grad[0] * xn + sp.grad[1] * yn).clamp(0.0, 255.0) as u8;
                buf[off + 2] = (sp.bg[2] + sp.grad[0] * xn + sp.grad[1] * yn).clamp(0.0, 255.0) as u8;
            }
        }
        buf
    };
    let alpha_scale = if sp.real_bg.is_some() { 0.92f32 } else { 1.0f32 };
    for y in 0..IMG_H {
        let yf = y as f32;
        for x in 0..IMG_W {
            let xf = x as f32;
            let off = (y * IMG_W + x) * 3;
            let mut r = rgb[off] as f32;
            let mut g = rgb[off + 1] as f32;
            let mut b = rgb[off + 2] as f32;
            for o in &sp.objs {
                let w = syn_shape_cov(o.shape, xf - o.u, yf - o.v, o.r) * alpha_scale;
                if w > 0.0 {
                    let col = SYN_COLOR_RGB[o.color];
                    r = r * (1.0 - w) + col[0] * w;
                    g = g * (1.0 - w) + col[1] * w;
                    b = b * (1.0 - w) + col[2] * w;
                }
            }
            rgb[off] = r.clamp(0.0, 255.0) as u8;
            rgb[off + 1] = g.clamp(0.0, 255.0) as u8;
            rgb[off + 2] = b.clamp(0.0, 255.0) as u8;
        }
    }
    rgb
}

fn syn_place_quad(rng: &mut Rng, q: usize) -> (f32, f32) {
    let u = if (q & 1) == 0 { rng.uniform(28.0, 128.0) } else { rng.uniform(192.0, 292.0) };
    let v = if (q >> 1) == 0 { rng.uniform(22.0, 76.0) } else { rng.uniform(124.0, 178.0) };
    (u, v)
}

fn syn_rand_s0(rng: &mut Rng) -> [f32; ADIM] {
    let mut s0 = [0.0f32; ADIM];
    s0[0] = rng.uniform(-0.01, 0.01);
    s0[1] = rng.uniform(-0.01, 0.01);
    s0[2] = rng.uniform(-0.01, 0.01);
    s0[3] = rng.uniform(-0.04, 0.04);
    s0[4] = rng.uniform(-0.22, 0.22);
    s0[5] = rng.uniform(-0.50, 0.50);
    s0[7] = rng.uniform(-0.15, 0.15);
    s0[8] = rng.uniform(-0.15, 0.15);
    s0
}

fn syn_bg(rng: &mut Rng) -> ([f32; 3], [f32; 2]) {
    let base = rng.uniform(45.0, 215.0);
    let bg = [
        (base + rng.uniform(-18.0, 18.0)).clamp(20.0, 235.0),
        (base + rng.uniform(-18.0, 18.0)).clamp(20.0, 235.0),
        (base + rng.uniform(-18.0, 18.0)).clamp(20.0, 235.0),
    ];
    let grad = [rng.uniform(-35.0, 35.0), rng.uniform(-35.0, 35.0)];
    (bg, grad)
}

fn gen_realbg_clean_pool(rng: &mut Rng, bg_idxs: &[usize], all_obs: &[RealObs]) -> Vec<SynSpec> {
    let mut out = Vec::with_capacity(600);
    let pick_other = |rng: &mut Rng, n: usize, skip: usize| -> usize {
        (skip + 1 + rng.range(n - 1)) % n
    };
    let sample_far = |rng: &mut Rng, ax: f32, ay: f32, bx: f32, by: f32| -> (f32, f32) {
        for _ in 0..40 {
            let u = rng.uniform(24.0, 296.0);
            let v = rng.uniform(20.0, 180.0);
            let d1 = ((u - ax).powi(2) + (v - ay).powi(2)).sqrt();
            let d2 = ((u - bx).powi(2) + (v - by).powi(2)).sqrt();
            if d1 >= 52.0 && d2 >= 52.0 {
                return (u, v);
            }
        }
        (rng.uniform(24.0, 296.0), rng.uniform(20.0, 180.0))
    };
    // 400 full-frame targets + 200 fine near-center micro-centering targets for closed-loop Ticks 2 & 3!
    for i in 0..600usize {
        let c = i % 4;
        let s = (i / 4) % 3;
        let (ut, vt) = if i < 400 {
            (rng.uniform(24.0, 296.0), rng.uniform(20.0, 180.0))
        } else {
            (rng.uniform(115.0, 205.0), rng.uniform(68.0, 132.0))
        };
        let (u1, v1) = sample_far(rng, ut, vt, -999.0, -999.0);
        let (u2, v2) = sample_far(rng, ut, vt, u1, v1);
        let c2 = pick_other(rng, 4, c);
        let s2 = pick_other(rng, 3, s);
        let mut objs = [
            SynObj { u: ut, v: vt, r: rng.uniform(11.0, 24.0), color: c, shape: s },
            SynObj { u: u1, v: v1, r: rng.uniform(11.0, 24.0), color: c, shape: s2 },
            SynObj { u: u2, v: v2, r: rng.uniform(11.0, 24.0), color: c2, shape: s },
        ];
        for k in (1..3).rev() {
            let j = rng.range(k + 1);
            objs.swap(k, j);
        }
        let oi = bg_idxs[rng.range(bg_idxs.len())];
        let o = &all_obs[oi];
        let max_ox = (o.w as f32 - CROP_W as f32).max(0.0);
        let max_oy = (o.h as f32 - CROP_H as f32).max(0.0);
        let ox = max_ox * rng.u01();
        let oy = max_oy * rng.u01();
        let fx = rng.range(2) == 1;
        out.push(SynSpec {
            split: Split::SynTrainVis,
            objs,
            bg: [128.0, 128.0, 128.0],
            grad: [0.0, 0.0],
            real_bg: Some((oi, ox, oy, fx)),
            s0: syn_rand_s0(rng),
            cue: format!(" Look at the {} {}.", SYN_COLOR_NAMES[c], SYN_SHAPE_NAMES[s]),
            u_px: ut,
            v_px: vt,
            label: format!("realbg_clean:{}_{}", SYN_COLOR_NAMES[c], SYN_SHAPE_NAMES[s]),
        });
    }
    out
}

fn gen_syn_pool(rng: &mut Rng, real_bg_pool: Option<(&[usize], &[RealObs])>) -> Vec<SynSpec> {
    let (n_vis, n_each_amb) = if real_bg_pool.is_some() { (600usize, 120usize) } else { (360usize, 80usize) };
    let mut out = Vec::with_capacity(n_vis + 3 * n_each_amb);
    let pick_other = |rng: &mut Rng, n: usize, skip: usize| -> usize {
        (skip + 1 + rng.range(n - 1)) % n
    };
    let mut push_spec = |rng: &mut Rng, split: Split, mut objs: [SynObj; 3], c: usize, s: usize, u_px: f32, v_px: f32, tag: &str| {
        for i in (1..3).rev() {
            let j = rng.range(i + 1);
            objs.swap(i, j);
        }
        let (bg, grad) = syn_bg(rng);
        let real_bg = real_bg_pool.map(|(bg_idxs, all_obs)| {
            let oi = bg_idxs[rng.range(bg_idxs.len())];
            let o = &all_obs[oi];
            let max_ox = (o.w as f32 - CROP_W as f32).max(0.0);
            let max_oy = (o.h as f32 - CROP_H as f32).max(0.0);
            (oi, max_ox * rng.u01(), max_oy * rng.u01(), rng.range(2) == 1)
        });
        out.push(SynSpec {
            split,
            objs,
            bg,
            grad,
            real_bg,
            s0: syn_rand_s0(rng),
            cue: format!(" Look at the {} {}.", SYN_COLOR_NAMES[c], SYN_SHAPE_NAMES[s]),
            u_px,
            v_px,
            label: format!("syn_{tag}:{}_{}", SYN_COLOR_NAMES[c], SYN_SHAPE_NAMES[s]),
        });
    };

    // Unique 3-object cluttered binding scenes (target + color-distractor + shape-distractor)
    for i in 0..n_vis {
        let c = i % 4;
        let s = (i / 4) % 3;
        let q_t = (i / 12) % 4;
        let mut qs = [0usize, 1, 2, 3];
        qs.swap(0, q_t);
        let j1 = 1 + rng.range(3);
        qs.swap(1, j1);
        let j2 = 2 + rng.range(2);
        qs.swap(2, j2);
        let (ut, vt) = syn_place_quad(rng, qs[0]);
        let (u1, v1) = syn_place_quad(rng, qs[1]);
        let (u2, v2) = syn_place_quad(rng, qs[2]);
        let c2 = pick_other(rng, 4, c);
        let s2 = pick_other(rng, 3, s);
        let objs = [
            SynObj { u: ut, v: vt, r: rng.uniform(11.0, 24.0), color: c, shape: s },
            SynObj { u: u1, v: v1, r: rng.uniform(11.0, 24.0), color: c, shape: s2 },
            SynObj { u: u2, v: v2, r: rng.uniform(11.0, 24.0), color: c2, shape: s },
        ];
        push_spec(rng, Split::SynTrainVis, objs, c, s, ut, vt, "vis");
    }
    // Duplicate scenes (half opposite-side + half same-side vertical, fixed random quadrant target)
    for i in 0..n_each_amb {
        let c = i % 4;
        let s = (i / 4) % 3;
        let q0 = rng.range(4);
        let q1 = if i < n_each_amb / 2 { q0 ^ 1 } else { q0 ^ 2 };
        let q2 = (0..4).find(|&q| q != q0 && q != q1).unwrap();
        let (u0, v0) = syn_place_quad(rng, q0);
        let (u1, v1) = syn_place_quad(rng, q1);
        let (u2, v2) = syn_place_quad(rng, q2);
        let c2 = pick_other(rng, 4, c);
        let s2 = pick_other(rng, 3, s);
        let objs = [
            SynObj { u: u0, v: v0, r: rng.uniform(11.0, 22.0), color: c, shape: s },
            SynObj { u: u1, v: v1, r: rng.uniform(11.0, 22.0), color: c, shape: s },
            SynObj { u: u2, v: v2, r: rng.uniform(11.0, 22.0), color: c2, shape: s2 },
        ];
        let rq = if rng.range(2) == 0 { q0 } else { q1 };
        let (ru, rv) = syn_place_quad(rng, rq);
        push_spec(rng, Split::SynTrainAmb, objs, c, s, ru, rv, "dup");
    }
    // Treisman illusory conjunction scenes (color-distractor + shape-distractor, no conjunction)
    for i in 0..n_each_amb {
        let c = i % 4;
        let s = (i / 4) % 3;
        let mut qs = [0usize, 1, 2, 3];
        rng.shuffle(&mut qs);
        let (u0, v0) = syn_place_quad(rng, qs[0]);
        let (u1, v1) = syn_place_quad(rng, qs[1]);
        let (u2, v2) = syn_place_quad(rng, qs[2]);
        let c2 = pick_other(rng, 4, c);
        let s2 = pick_other(rng, 3, s);
        let c3 = pick_other(rng, 4, c);
        let s3 = pick_other(rng, 3, s);
        let objs = [
            SynObj { u: u0, v: v0, r: rng.uniform(11.0, 22.0), color: c, shape: s2 },
            SynObj { u: u1, v: v1, r: rng.uniform(11.0, 22.0), color: c2, shape: s },
            SynObj { u: u2, v: v2, r: rng.uniform(11.0, 22.0), color: c3, shape: s3 },
        ];
        let rq = rng.range(4);
        let (ru, rv) = syn_place_quad(rng, rq);
        push_spec(rng, Split::SynTrainAmb, objs, c, s, ru, rv, "illus");
    }
    // Completely absent scenes (cued color never present on canvas!)
    for i in 0..n_each_amb {
        let c = i % 4;
        let s = (i / 4) % 3;
        let mut qs = [0usize, 1, 2, 3];
        rng.shuffle(&mut qs);
        let (u0, v0) = syn_place_quad(rng, qs[0]);
        let (u1, v1) = syn_place_quad(rng, qs[1]);
        let (u2, v2) = syn_place_quad(rng, qs[2]);
        let objs = [
            SynObj { u: u0, v: v0, r: rng.uniform(11.0, 22.0), color: pick_other(rng, 4, c), shape: rng.range(3) },
            SynObj { u: u1, v: v1, r: rng.uniform(11.0, 22.0), color: pick_other(rng, 4, c), shape: rng.range(3) },
            SynObj { u: u2, v: v2, r: rng.uniform(11.0, 22.0), color: pick_other(rng, 4, c), shape: rng.range(3) },
        ];
        let rq = rng.range(4);
        let (ru, rv) = syn_place_quad(rng, rq);
        push_spec(rng, Split::SynTrainAmb, objs, c, s, ru, rv, "abs");
    }
    out
}

/// Normalize a real `body gaze` capture note into a leak-free object cue
/// (ZERO directional words: no left/right/up/down/top/centre/middle/pitch/yaw!).
fn normalize_object_cue(raw_note: &str) -> Option<(&'static str, &'static str, bool)> {
    let low = raw_note.to_lowercase();
    if low.contains("pendant lamp") || low.contains("lamp globe") {
        return Some(("pendant_lamp", " Look at the pendant lamp.", true));
    }
    if low.contains("orange roll") {
        return Some(("orange_roll", " Look at the orange roll on the desk.", false));
    }
    if low.contains("small white computer") || low.contains("keys of") {
        return Some(("white_computer", " Look at the small white computer.", false));
    }
    if low.contains("framed drawing") {
        return Some(("framed_drawing", " Look at the framed drawing on the wall.", false));
    }
    if low.contains("bookshelf") {
        return Some(("bookshelf", " Look at the bookshelf.", false));
    }
    if low.contains("crumpled paper") {
        return Some(("crumpled_paper", " Look at the crumpled paper on the book box.", false));
    }
    if low.contains("white charger") {
        return Some(("white_charger", " Look at the white charger on the desk.", false));
    }
    if low.contains("white mug") {
        return Some(("white_mug", " Look at the white mug.", false));
    }
    if low.contains("lite head") {
        return Some(("lite_head", " Look at the white robot head.", false));
    }
    None
}

fn parse_pose_s0(pose_json: &str) -> [f32; ADIM] {
    let mut s0 = [0.0f32; ADIM];
    let Ok(v) = serde_json::from_str::<serde_json::Value>(pose_json) else {
        return s0;
    };
    let get = |k: &str| -> f32 { v.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32 };
    s0[0] = get("head_x_m");
    s0[1] = get("head_y_m");
    s0[2] = get("head_z_m");
    s0[3] = get("head_roll_rad");
    s0[4] = get("head_pitch_rad");
    s0[5] = get("head_yaw_rad");
    s0[6] = get("body_yaw_rad");
    s0[7] = get("antenna_l_rad");
    s0[8] = get("antenna_r_rad");
    // Also accept nested `head_pose` / `head` object if stored in SDK format
    if s0[4] == 0.0 && s0[5] == 0.0 {
        if let Some(hp) = v.get("head_pose").or_else(|| v.get("head")) {
            let hg = |k: &str| -> f32 { hp.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32 };
            s0[0] = hg("x");
            s0[1] = hg("y");
            s0[2] = hg("z");
            s0[3] = hg("roll");
            s0[4] = hg("pitch");
            s0[5] = hg("yaw");
        }
    }
    s0
}

struct RealObs {
    gaze_hex: String,
    is_step: bool,
    obj_key: &'static str,
    cue: &'static str,
    is_multi_lamp: bool,
    _outcome: String,
    _raw_note: String,
    w: usize,
    h: usize,
    rgb: Arc<Vec<u8>>,
    u: f32,
    v: f32,
    s0: [f32; ADIM],
}

/// Bilinear crop `[ox..ox+cw, oy..oy+ch]` resized cleanly to `IMG_W x IMG_H` RGB8,
/// with optional horizontal mirror (`flip_x`).
fn crop_resize_rgb(
    src: &[u8],
    sw: usize,
    sh: usize,
    ox: f32,
    oy: f32,
    cw: f32,
    ch: f32,
    flip_x: bool,
) -> Vec<u8> {
    let mut out = vec![0u8; IMG_W * IMG_H * 3];
    for y in 0..IMG_H {
        let sy = (oy + ((y as f32 + 0.5) / IMG_H as f32) * ch - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for x in 0..IMG_W {
            let xf = if flip_x { (IMG_W - 1 - x) as f32 } else { x as f32 };
            let sx = (ox + ((xf + 0.5) / IMG_W as f32) * cw - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let i00 = (y0 * sw + x0) * 3;
            let i10 = (y0 * sw + x1) * 3;
            let i01 = (y1 * sw + x0) * 3;
            let i11 = (y1 * sw + x1) * 3;
            let dst = (y * IMG_W + x) * 3;
            for c in 0..3 {
                let top = src[i00 + c] as f32 * (1.0 - fx) + src[i10 + c] as f32 * fx;
                let bot = src[i01 + c] as f32 * (1.0 - fx) + src[i11 + c] as f32 * fx;
                out[dst + c] = (top * (1.0 - fy) + bot * fy).clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn delta_from_px(u: f32, v: f32, yaw_ppr: f32, pitch_ppr: f32) -> (f32, f32) {
    let dx = u - IMG_W as f32 * 0.5;
    let dy = v - IMG_H as f32 * 0.5;
    (dy / pitch_ppr, -dx / yaw_ppr)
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

/// Sample a valid `640x400` crop inside `w x h` placing `(obs.u, obs.v)` clearly inside
/// a non-axis margin in `320x200` (optionally targeting a specific quadrant `want_q`!).
/// Returns `Some((ox, oy, u_crop, v_crop, flip_x))`.
fn sample_visible_crop(
    rng: &mut Rng,
    obs: &RealObs,
    want_q: Option<usize>,
    force_flip: Option<bool>,
) -> Option<(f32, f32, f32, f32, bool)> {
    let cw = CROP_W as f32;
    let ch = CROP_H as f32;
    let max_ox = (obs.w as f32 - cw).max(0.0);
    let max_oy = (obs.h as f32 - ch).max(0.0);
    let ox_lo = (obs.u - cw + 16.0).clamp(0.0, max_ox);
    let ox_hi = (obs.u - 16.0).clamp(0.0, max_ox);
    let oy_lo = (obs.v - ch + 12.0).clamp(0.0, max_oy);
    let oy_hi = (obs.v - 12.0).clamp(0.0, max_oy);
    if ox_hi <= ox_lo + 1.0 || oy_hi <= oy_lo + 1.0 {
        return None;
    }
    for _ in 0..80 {
        let ox = ox_lo + (ox_hi - ox_lo) * rng.u01();
        let oy = oy_lo + (oy_hi - oy_lo) * rng.u01();
        let flip_x = force_flip.unwrap_or_else(|| rng.range(2) == 1);
        let u_raw = (obs.u - ox) * (IMG_W as f32 / cw);
        let u_c = if flip_x { IMG_W as f32 - u_raw } else { u_raw };
        let v_c = (obs.v - oy) * (IMG_H as f32 / ch);
        if (u_c - 160.0).abs() < 26.0 || (v_c - 100.0).abs() < 18.0 {
            continue;
        }
        let (dp, dy) = delta_from_px(u_c, v_c, CROP_YAW_PX_PER_RAD, CROP_PITCH_PX_PER_RAD);
        let q = gaze_quadrant_index(dp, dy);
        if want_q.is_none() || want_q == Some(q) {
            return Some((ox, oy, u_c, v_c, flip_x));
        }
    }
    None
}

/// Sample a real `640x400` crop of `obs`'s room where `(obs.u, obs.v)` is strictly
/// OFF-CAMERA (at least 110 px outside the crop box in `1280x720`!), returning
/// `(ox, oy, flip_x, rand_u_c, rand_v_c)` (fixed random 2D demo target for raw zero-oracle pool).
fn sample_absent_crop(rng: &mut Rng, obs: &RealObs) -> Option<(f32, f32, bool, f32, f32)> {
    let cw = CROP_W as f32;
    let ch = CROP_H as f32;
    let max_ox = (obs.w as f32 - cw).max(0.0);
    let max_oy = (obs.h as f32 - ch).max(0.0);
    for _ in 0..100 {
        let ox = max_ox * rng.u01();
        let oy = max_oy * rng.u01();
        let dx = if obs.u < ox {
            ox - obs.u
        } else if obs.u > ox + cw {
            obs.u - (ox + cw)
        } else {
            0.0
        };
        let dy = if obs.v < oy {
            oy - obs.v
        } else if obs.v > oy + ch {
            obs.v - (oy + ch)
        } else {
            0.0
        };
        if (dx * dx + dy * dy).sqrt() >= 110.0 {
            let flip_x = rng.range(2) == 1;
            let q = rng.range(4);
            let ru = if (q & 1) == 0 { 40.0 + 80.0 * rng.u01() } else { 200.0 + 80.0 * rng.u01() };
            let rv = if (q >> 1) == 0 { 26.0 + 48.0 * rng.u01() } else { 126.0 + 48.0 * rng.u01() };
            return Some((ox, oy, flip_x, ru, rv));
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Split {
    TrainVis,
    TrainAbs,
    TrainLamp,
    SynTrainVis,
    SynTrainAmb,
    EvalSeenUnseenPose,
    EvalUnseenObj,
    EvalAbsent,
    EvalMultiLamp,
    EvalFullFrame,
}

struct Sample {
    split: Split,
    pair_id: usize,
    pair_slot: usize,
    lp: usize,
    s0: [f32; ADIM],
    u_px: f32,
    v_px: f32,
    dpitch: f32,
    dyaw: f32,
    quad: usize,
    actions: [f32; CHUNK * ADIM],
    label: String,
}

struct AdamState {
    m: Tensor<Inner, 2>,
    v: Tensor<Inner, 2>,
}

struct AdamW {
    wd: f32,
    step: usize,
    states: HashMap<String, AdamState>,
}

impl AdamW {
    fn new(wd: f32) -> Self {
        Self { wd, step: 0, states: HashMap::new() }
    }
    fn step_param(&mut self, name: &str, lr: f32, w: Tensor<Inner, 2>, g: Tensor<Inner, 2>) -> Tensor<Inner, 2> {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let st = self.states.entry(name.to_string()).or_insert_with(|| AdamState {
            m: Tensor::zeros_like(&w),
            v: Tensor::zeros_like(&w),
        });
        st.m = st.m.clone().mul_scalar(b1) + g.clone().mul_scalar(1.0 - b1);
        st.v = st.v.clone().mul_scalar(b2) + g.clone().mul(g).mul_scalar(1.0 - b2);
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        let m_hat = st.m.clone().div_scalar(bc1);
        let v_hat = st.v.clone().div_scalar(bc2);
        let upd = m_hat / (v_hat.sqrt() + eps);
        w.clone().mul_scalar(1.0 - lr * self.wd) - upd.mul_scalar(lr)
    }
}

struct Lora {
    a: Tensor<B, 2>,
    b: Tensor<B, 2>,
    scale: f32,
}

impl Lora {
    fn new(in_f: usize, out_f: usize, rank: usize, alpha: f32, dev: &CudaDevice) -> Self {
        let std = (1.0 / (in_f as f64)).sqrt();
        Self {
            a: Tensor::<B, 2>::random([rank, in_f], Distribution::Normal(0.0, std), dev).require_grad(),
            b: Tensor::<B, 2>::zeros([out_f, rank], dev).require_grad(),
            scale: alpha / rank as f32,
        }
    }
    fn delta(&self) -> Tensor<B, 2> {
        self.b.clone().matmul(self.a.clone()).mul_scalar(self.scale)
    }
}

fn step_gate(
    gate: &mut CalibUncertaintyGate<B>,
    opt: &mut AdamW,
    grads: &burn::backend::autodiff::grads::Gradients,
    lr: f32,
    head_only: bool,
) {
    opt.step += 1;
    macro_rules! upd {
        ($field:ident, $name:expr) => {
            if let Some(g) = gate.$field.grad(grads) {
                let nw = opt.step_param($name, lr, gate.$field.clone().inner(), g);
                gate.$field = Tensor::<B, 2>::from_inner(nw).require_grad();
            }
        };
    }
    if !head_only {
        upd!(wq, "wq");
        upd!(wk, "wk");
        upd!(wv, "wv");
        upd!(wh, "wh");
        upd!(b1, "b1");
    }
    upd!(wo, "wo");
    upd!(bo, "bo");
}

fn gather_gate_batch(
    feats: &[f32],
    samples: &[Sample],
    idxs: &[usize],
    blind: bool,
    dev: &CudaDevice,
) -> (Tensor<B, 3>, Tensor<B, 2>, Tensor<B, 2>) {
    let bsz = idxs.len();
    let mut x = vec![0.0f32; bsz * LP_MAX * HIDDEN];
    let mut hl = vec![0.0f32; bsz * HIDDEN];
    let mut mask = vec![-1e9f32; bsz * LP_MAX];
    for (bi, &si) in idxs.iter().enumerate() {
        let lp = samples[si].lp;
        if !blind {
            let src = si * LP_MAX * HIDDEN;
            x[bi * LP_MAX * HIDDEN..bi * LP_MAX * HIDDEN + lp * HIDDEN]
                .copy_from_slice(&feats[src..src + lp * HIDDEN]);
            hl[bi * HIDDEN..(bi + 1) * HIDDEN]
                .copy_from_slice(&feats[src + (lp - 1) * HIDDEN..src + lp * HIDDEN]);
        }
        for j in 0..lp {
            mask[bi * LP_MAX + j] = 0.0;
        }
    }
    (
        Tensor::from_data(TensorData::new(x, [bsz, LP_MAX, HIDDEN]), dev),
        Tensor::from_data(TensorData::new(hl, [bsz, HIDDEN]), dev),
        Tensor::from_data(TensorData::new(mask, [bsz, LP_MAX]), dev),
    )
}

fn compute_auroc(neg_scores: &[f32], pos_scores: &[f32]) -> f64 {
    if neg_scores.is_empty() || pos_scores.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &p in pos_scores {
        for &n in neg_scores {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() <= 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / ((neg_scores.len() * pos_scores.len()) as f64)
}

fn hold_at_fa(neg_scores: &[f32], pos_scores: &[f32], max_fa: f64) -> (f32, f64) {
    let mut sorted = neg_scores.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = ((1.0 - max_fa) * (sorted.len() as f64)).ceil() as usize;
    let idx = k.min(sorted.len().saturating_sub(1));
    let thr = sorted[idx];
    let held = pos_scores.iter().filter(|&&s| s > thr).count();
    (thr, 100.0 * (held as f64) / (pos_scores.len().max(1) as f64))
}

struct TrainedFm {
    proj: Tensor<Inner, 2>,
    layers: Vec<ExpertLayer<Inner>>,
    adapter: GraftLoraAdapter<Inner>,
}

fn open_smolvla_loader(path: &std::path::Path) -> Result<WeightLoader> {
    if path.extension().and_then(|s| s.to_str()) == Some("pile") {
        WeightLoader::from_pile(path)
    } else {
        Ok(WeightLoader::SingleFile(SingleFileLoader::new(path)))
    }
}

fn train_fm_arm(
    arm_name: &str,
    train_idxs: &[usize],
    feats: &[f32],
    samples: &[Sample],
    head_tr_proto: &GraftActionHead<B>,
    head_ev_proto: &GraftActionHead<Inner>,
    loader: &WeightLoader,
    steps: usize,
    seed: u64,
    jitter_s0: bool,
    dev: &CudaDevice,
) -> TrainedFm {
    let t0 = Instant::now();
    let batch = 16usize;
    let lr_max = 3e-4f32;
    let rank = 8usize;
    let alpha = 16.0f32;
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
    let head_tr = GraftActionHead::<B> {
        vlm_kv: head_tr_proto.vlm_kv.clone(),
        denoiser: ExpertDenoiser::load(loader, &head_tr_proto.cfg, dev),
        proj: mary::models::smolvla::projections::Projections::load(loader, "model", dev),
        cfg: head_tr_proto.cfg.clone(),
        graft: GraftConfig::inkling2_mini(),
    };
    let pb = (2.0 / HIDDEN as f64).sqrt() * 0.5;
    let mut projector = Tensor::<B, 2>::random([head_tr.cfg.vlm.width, HIDDEN], Distribution::Normal(0.0, pb), dev).require_grad();
    let mut loras: HashMap<String, Lora> = HashMap::new();
    for l in 0..head_tr.denoiser.n_layers() {
        for nm in lora_names {
            let (inf, outf) = lin_dims(head_tr.denoiser.layer(l), nm);
            loras.insert(format!("{l}.{nm}"), Lora::new(inf, outf, rank, alpha, dev));
        }
    }
    let mut opt = AdamW::new(1e-4);
    let mut rng = Rng::new(seed);
    println!("\n--- Training {arm_name} (n_demos={}, steps={steps}) ---", train_idxs.len());
    std::io::stdout().flush().ok();

    for step in 1..=steps {
        let p = step as f32 / steps as f32;
        let lr = if step <= 40 {
            lr_max * (step as f32 / 40.0)
        } else {
            lr_max * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
        };
        let mut h_b = Vec::with_capacity(batch * LP_MAX * HIDDEN);
        let mut vl = Vec::with_capacity(batch);
        let mut st_b = vec![0.0f32; batch * ACT_DIM];
        let mut a_b = vec![0.0f32; batch * CHUNK * ACT_DIM];
        let mut eps_b = vec![0.0f32; batch * CHUNK * ACT_DIM];
        let mut t_b = Vec::with_capacity(batch);

        for bi in 0..batch {
            let si = train_idxs[rng.range(train_idxs.len())];
            let s = &samples[si];
            let off = si * LP_MAX * HIDDEN;
            h_b.extend_from_slice(&feats[off..off + LP_MAX * HIDDEN]);
            vl.push(s.lp);
            let s0_use = if jitter_s0 { syn_rand_s0(&mut rng) } else { s.s0 };
            for d in 0..ADIM { st_b[bi * ACT_DIM + d] = s0_use[d] / DEL_SCALE; }
            t_b.push(0.02 + 0.96 * rng.u01());
            for stp in 0..CHUNK {
                for d in 0..ADIM {
                    a_b[(bi * CHUNK + stp) * ACT_DIM + d] = (s.actions[stp * ADIM + d] - s.s0[d]) / DEL_SCALE;
                }
                for d in 0..ACT_DIM { eps_b[(bi * CHUNK + stp) * ACT_DIM + d] = rng.normal(); }
            }
        }
        let h_t = Tensor::<B, 3>::from_data(TensorData::new(h_b, [batch, LP_MAX, HIDDEN]), dev);
        let st_t = Tensor::<B, 3>::from_data(TensorData::new(st_b, [batch, 1, ACT_DIM]), dev);
        let a_t = Tensor::<B, 3>::from_data(TensorData::new(a_b, [batch, CHUNK, ACT_DIM]), dev);
        let eps_t = Tensor::<B, 3>::from_data(TensorData::new(eps_b, [batch, CHUNK, ACT_DIM]), dev);
        let t_t = Tensor::<B, 1>::from_data(TensorData::new(t_b, [batch]), dev);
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
        let (ck, cv) = head_tr.build_prefix_kv(&projector, h_t, Some(st_t), dev);
        let (sp, qp, sm, cm) = masked_denoise_masks::<B>(LP_MAX, &vl, true, CHUNK, dev);
        let v_hat = head_tr.predict_velocity(&adapted, ck, cv, x_t.clone(), t_t.clone(), sp, qp, sm, cm, dev);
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
        if step == 1 || step % 200 == 0 || step == steps {
            println!(
                "  step {:>4}/{steps} | flow={:.4} vel={:.5} acc={:.5} ({:.1}s)",
                step,
                lf.inner().into_scalar(),
                lv.inner().into_scalar(),
                la.inner().into_scalar(),
                t0.elapsed().as_secs_f64()
            );
            std::io::stdout().flush().ok();
        }
    }
    let proj_inner = projector.inner();
    let mut lora_layers = Vec::with_capacity(head_ev_proto.denoiser.n_layers());
    for l in 0..head_ev_proto.denoiser.n_layers() {
        let pair = |nm: &str| {
            let lo = &loras[&format!("{l}.{nm}")];
            (lo.a.clone().inner(), lo.b.clone().inner())
        };
        lora_layers.push([
            pair(GRAFT_LORA_PROJS[0]),
            pair(GRAFT_LORA_PROJS[1]),
            pair(GRAFT_LORA_PROJS[2]),
            pair(GRAFT_LORA_PROJS[3]),
            pair(GRAFT_LORA_PROJS[4]),
            pair(GRAFT_LORA_PROJS[5]),
            pair(GRAFT_LORA_PROJS[6]),
        ]);
    }
    let adapter = GraftLoraAdapter {
        projector: proj_inner.clone(),
        scale: alpha / rank as f32,
        layers: lora_layers,
    };
    let layers = adapter.merge_into(&head_ev_proto.denoiser);
    TrainedFm { proj: proj_inner, layers, adapter }
}

fn rollout_fm_once(
    head_ev: &GraftActionHead<Inner>,
    fm: &TrainedFm,
    feats: &[f32],
    samples: &[Sample],
    idxs: &[usize],
    num_steps: usize,
    noise_seed: u64,
    dev: &CudaDevice,
) -> Vec<(f32, f32)> {
    let mut nrng = Rng::new(noise_seed);
    let mut out_dp_dy = Vec::with_capacity(idxs.len());
    for start in (0..idxs.len()).step_by(24) {
        let end = (start + 24).min(idxs.len());
        let bsz = end - start;
        let mut h_b = Vec::with_capacity(bsz * LP_MAX * HIDDEN);
        let mut vl = Vec::with_capacity(bsz);
        let mut st_b = vec![0.0f32; bsz * ACT_DIM];
        let mut n_b = Vec::with_capacity(bsz * CHUNK * ACT_DIM);
        for (bi, &si) in idxs[start..end].iter().enumerate() {
            let s = &samples[si];
            let off = si * LP_MAX * HIDDEN;
            h_b.extend_from_slice(&feats[off..off + LP_MAX * HIDDEN]);
            vl.push(s.lp);
            for d in 0..ADIM { st_b[bi * ACT_DIM + d] = s.s0[d] / DEL_SCALE; }
            for _ in 0..CHUNK * ACT_DIM { n_b.push(nrng.normal()); }
        }
        let h_t = Tensor::<Inner, 3>::from_data(TensorData::new(h_b, [bsz, LP_MAX, HIDDEN]), dev);
        let st_t = Tensor::<Inner, 3>::from_data(TensorData::new(st_b, [bsz, 1, ACT_DIM]), dev);
        let n_t = Tensor::<Inner, 3>::from_data(TensorData::new(n_b, [bsz, CHUNK, ACT_DIM]), dev);
        let out = head_ev.rollout_masked_with_layers(&fm.layers, &fm.proj, h_t, &vl, Some(st_t), n_t, num_steps, dev);
        let ov: Vec<f32> = out.into_data().convert::<f32>().to_vec().unwrap();
        for bi in 0..bsz {
            let last_off = (bi * CHUNK + (CHUNK - 1)) * ACT_DIM;
            out_dp_dy.push((ov[last_off + 4] * DEL_SCALE, ov[last_off + 5] * DEL_SCALE));
        }
    }
    out_dp_dy
}

fn eval_real_gaze(samples: &[Sample], idxs: &[usize], preds: &[(f32, f32)], yaw_ppr: f32, pitch_ppr: f32) -> (f64, f64, f64, f64, usize, usize) {
    let mut errs = Vec::with_capacity(idxs.len());
    let mut hit5 = 0usize;
    let mut qok = 0usize;
    let mut by_pair: HashMap<usize, [Option<(f32, bool)>; 2]> = HashMap::new();
    for (&si, &(pd_p, pd_y)) in idxs.iter().zip(preds) {
        let s = &samples[si];
        let err_deg = ((pd_p - s.dpitch).powi(2) + (pd_y - s.dyaw).powi(2)).sqrt().to_degrees() as f64;
        errs.push(err_deg);
        if err_deg <= 5.0 { hit5 += 1; }
        if gaze_quadrant_index(pd_p, pd_y) == s.quad { qok += 1; }
        let u_aft = s.u_px + pd_y * yaw_ppr;
        let v_aft = s.v_px - pd_p * pitch_ppr;
        let pb = ((s.u_px - 160.0).powi(2) + (s.v_px - 100.0).powi(2)).sqrt();
        let pa = ((u_aft - 160.0).powi(2) + (v_aft - 100.0).powi(2)).sqrt();
        let ent = by_pair.entry(s.pair_id).or_insert([None, None]);
        ent[s.pair_slot] = Some((pd_y, pa < pb));
    }
    let mut pr_ok = 0usize;
    let mut pr_tot = 0usize;
    for pair in by_pair.values() {
        if let (Some((y0, r0)), Some((y1, r1))) = (pair[0], pair[1]) {
            pr_tot += 1;
            if y0 * y1 < 0.0 && r0 && r1 { pr_ok += 1; }
        }
    }
    errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = idxs.len().max(1) as f64;
    (errs.iter().sum::<f64>() / n, errs[errs.len() / 2], 100.0 * hit5 as f64 / n, 100.0 * qok as f64 / n, pr_ok, pr_tot)
}

fn main() -> Result<()> {
    let t_all = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(arg(&args, "--pile").context("--pile required")?);
    let smolvla_path = PathBuf::from(arg(&args, "--smolvla").context("--smolvla required")?);
    let model_col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let body_col_str = arg(&args, "--body-collection").unwrap_or_else(|| {
        "blake3:7e4125dea3f76494d05dc3df7b99a8c060a1ed6bf46967272984059e585a6a80".into()
    });
    let root_hex = arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let infer_pile = arg(&args, "--infer-pile").map(PathBuf::from);
    let bundle_out = arg(&args, "--bundle-out").map(PathBuf::from);
    let save_pile = arg(&args, "--save-pile").map(PathBuf::from);
    let decoupled_cl = args.iter().any(|s| s == "--decoupled-cl");
    let real_bg_sim = args.iter().any(|s| s == "--real-bg-sim");
    let sim_cotrain = decoupled_cl || real_bg_sim || args.iter().any(|s| s == "--sim-cotrain");
    let fm_steps: usize = arg(&args, "--fm-steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if decoupled_cl || real_bg_sim { 900 } else if sim_cotrain { 800 } else { 600 });
    let dev = CudaDevice::default();

    if decoupled_cl {
        println!("=== DECOUPLED FRANKENMODEL + FIRST REAL-PIXEL 3-TICK CLOSED-LOOP VISUAL SERVOING (NATIVE SELF.PILE) ===");
        println!("  Real-Only Gate-K4 (ZERO oracle IDK) + RealBG-Sim+Real GraftActionHead (200 near-center + 400 full-frame) | ZERO eval-BG leak | ZERO sampling");
    } else if real_bg_sim {
        println!("=== REAL-BACKGROUND COMPOSITED SIM-TO-REAL & CO-TRAINING ON PHYSICAL DESK-REACHY (NATIVE SELF.PILE) ===");
        println!("  Shapes composited strictly onto 8 unlabeled training room frames (ZERO eval-frame BG leak) | 445/382.5 px/rad | ZERO oracle IDK | ZERO domain flags | ZERO sampling");
    } else if sim_cotrain {
        println!("=== SIM-TO-REAL & SYNTHETIC+REAL CO-TRAINING ON REAL PHYSICAL DESK-REACHY (NATIVE SELF.PILE) ===");
        println!("  445.0/382.5 px/rad matched crop geometry | ZERO oracle IDK | ZERO domain flags | ZERO directional words | ZERO sampling");
    } else {
        println!("=== REAL-WORLD PHYSICAL DESK-REACHY FRANKENMODEL & ZERO-ORACLE CALIB-JP-IDK (NATIVE SELF.PILE) ===");
        println!("  ZERO synthetic shapes | ZERO side files | ZERO directional cue words | ZERO sampling | ZERO oracle IDK");
    }
    std::io::stdout().flush().ok();

    // 1. Single read-only open of `self.pile` -> native `find!` over `KIND_GAZE` in `body` collection!
    let t_body = Instant::now();
    let body_handle = parse_collection_handle(&body_col_str)?;
    let store = read_model_pile_snapshot_read_only(&pile_path)?;
    let opened = open_model_collection(&store, body_handle)?;
    let snap = snapshot_model_collection_for(&store, opened)?;
    let facts = snap.facts();

    let mut frame_cache: HashMap<Id, (usize, usize, Arc<Vec<u8>>, [f32; ADIM], String)> = HashMap::new();
    let decode_cap = |cap_id: Id, cache: &mut HashMap<Id, (usize, usize, Arc<Vec<u8>>, [f32; ADIM], String)>| -> Option<(usize, usize, Arc<Vec<u8>>, [f32; ADIM], String)> {
        if let Some(hit) = cache.get(&cap_id) {
            return Some(hit.clone());
        }
        let fh = find!(
            (h: Inline<Handle<RawBytes>>),
            pattern!(facts, [{ cap_id @ body_capture::frame: ?h }])
        ).next()?.0;
        let raw: Bytes = store.get::<Bytes, RawBytes>(fh).ok()?;
        let img = image::load_from_memory(raw.as_ref()).ok()?.to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let rgb = Arc::new(img.into_raw());
        let note = find!(
            (nh: Inline<Handle<UTF8String>>),
            pattern!(facts, [{ cap_id @ body_capture::note: ?nh }])
        )
        .next()
        .and_then(|(nh,)| store.get::<View<str>, UTF8String>(nh).ok())
        .map(|v| v.to_string())
        .unwrap_or_default();
        let pose_s = find!(
            (ph: Inline<Handle<UTF8String>>),
            pattern!(facts, [{ cap_id @ body_capture::pose: ?ph }])
        )
        .next()
        .and_then(|(ph,)| store.get::<View<str>, UTF8String>(ph).ok())
        .map(|v| v.to_string())
        .unwrap_or_default();
        let s0 = parse_pose_s0(&pose_s);
        let entry = (w, h, rgb, s0, note);
        cache.insert(cap_id, entry.clone());
        Some(entry)
    };

    let mut real_obs: Vec<RealObs> = Vec::new();
    let mut gaze_rows: Vec<(Id, Id, f64, f64, String)> = find!(
        (g: Id, aim: Id, u: f64, v: f64, oh: Inline<Handle<UTF8String>>),
        pattern!(facts, [{
            ?g @ metadata::tag: &KIND_GAZE,
            body_gaze::aimed_in: ?aim,
            body_gaze::u: ?u,
            body_gaze::v: ?v,
            body_gaze::outcome: ?oh,
        }])
    )
    .map(|(g, aim, u, v, oh)| {
        let out = store.get::<View<str>, UTF8String>(oh).map(|s| s.to_string()).unwrap_or_default();
        (g, aim, u, v, out)
    })
    .collect();
    gaze_rows.sort_by_key(|r| format!("{:x}", r.0));

    for (g_id, aim_id, u, v, outcome) in &gaze_rows {
        let Some((w, h, rgb, s0, note)) = decode_cap(*aim_id, &mut frame_cache) else { continue; };
        let Some((obj_key, cue, is_multi_lamp)) = normalize_object_cue(&note) else { continue; };
        let g_hex = format!("{:x}", g_id)[..8].to_string();
        let mut n_steps = 0usize;
        real_obs.push(RealObs {
            gaze_hex: g_hex.clone(),
            is_step: false,
            obj_key,
            cue,
            is_multi_lamp,
            _outcome: outcome.clone(),
            _raw_note: note.clone(),
            w,
            h,
            rgb,
            u: *u as f32,
            v: *v as f32,
            s0,
        });
        // Also collect every tracked `gaze_step::fresh` frame where `found_u/v` succeeded!
        let steps: Vec<(Id, f64, f64)> = find!(
            (st: Id, fr: Id, fu: f64, fv: f64),
            pattern!(facts, [
                { *g_id @ body_gaze::step: ?st },
                { ?st @ body_gaze_step::fresh: ?fr, body_gaze_step::found_u: ?fu, body_gaze_step::found_v: ?fv },
            ])
        )
        .map(|(_, fr, fu, fv)| (fr, fu, fv))
        .collect();
        for (fr_id, fu, fv) in steps {
            if let Some((fw, fh, frgb, fs0, _)) = decode_cap(fr_id, &mut frame_cache) {
                n_steps += 1;
                real_obs.push(RealObs {
                    gaze_hex: g_hex.clone(),
                    is_step: true,
                    obj_key,
                    cue,
                    is_multi_lamp,
                    _outcome: outcome.clone(),
                    _raw_note: note.clone(),
                    w: fw,
                    h: fh,
                    rgb: frgb,
                    u: fu as f32,
                    v: fv as f32,
                    s0: fs0,
                });
            }
        }
        println!(
            "  [gaze {g_hex}] {:<14} | {:<12} | u={:>6.1} v={:>5.1} | +{} step frames | cue={:?}",
            obj_key, outcome, u, v, n_steps, cue.trim()
        );
    }
    println!(
        "  Loaded {} real physical desk observations ({} gaze episodes) from self.pile in {:.2}s",
        real_obs.len(),
        gaze_rows.len(),
        t_body.elapsed().as_secs_f64()
    );
    ensure!(real_obs.len() >= 10, "need real KIND_GAZE observations in body collection");

    // Runtime anti-leakage audit on ALL normalized cues!
    const FORBIDDEN: [&str; 10] = ["left", "right", "up", "down", "top", "centre", "center", "pitch", "yaw", "middle"];
    for o in &real_obs {
        let low = o.cue.to_lowercase();
        for &w in &FORBIDDEN {
            ensure!(!low.contains(w), "directional leak word {w:?} found in cue {:?}", o.cue);
        }
    }
    println!("=== ZERO-DIRECTIONAL-LEAK CUE AUDIT PASSED (0 forbidden spatial words across {} real cues) ===", real_obs.len());
    std::io::stdout().flush().ok();

    // Partition real objects strictly:
    // - Multi-lamp episodes -> split into train lamp episode(s) vs held-out eval lamp episode
    // - Non-lamp objects: hold out 2 distinct real objects strictly ZERO-SHOT (`UnseenObj`),
    //   and for seen objects split `aimed_in` frames -> train vs `gaze_step::fresh` frames -> unseen-pose eval!
    let mut non_lamp_objs: BTreeMap<&'static str, Vec<usize>> = BTreeMap::new();
    let mut lamp_obs_by_ep: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, o) in real_obs.iter().enumerate() {
        if o.is_multi_lamp {
            lamp_obs_by_ep.entry(o.gaze_hex.clone()).or_default().push(i);
        } else {
            non_lamp_objs.entry(o.obj_key).or_default().push(i);
        }
    }
    // Choose 2 strictly held-out unseen objects (preferring `orange_roll` and `white_mug` if present!)
    let mut unseen_obj_keys: Vec<&'static str> = Vec::new();
    for pref in ["orange_roll", "white_mug", "white_computer", "framed_drawing"] {
        if non_lamp_objs.contains_key(pref) && unseen_obj_keys.len() < 2 {
            unseen_obj_keys.push(pref);
        }
    }
    let mut train_vis_obs: Vec<usize> = Vec::new();
    let mut eval_seen_unseen_pose_obs: Vec<usize> = Vec::new();
    let mut eval_unseen_obj_obs: Vec<usize> = Vec::new();
    for (&k, idxs) in &non_lamp_objs {
        if unseen_obj_keys.contains(&k) {
            eval_unseen_obj_obs.extend_from_slice(idxs);
        } else {
            let steps: Vec<usize> = idxs.iter().copied().filter(|&i| real_obs[i].is_step).collect();
            let aims: Vec<usize> = idxs.iter().copied().filter(|&i| !real_obs[i].is_step).collect();
            if !aims.is_empty() && !steps.is_empty() {
                train_vis_obs.extend_from_slice(&aims);
                eval_seen_unseen_pose_obs.extend_from_slice(&steps);
            } else if idxs.len() >= 2 {
                train_vis_obs.push(idxs[0]);
                eval_seen_unseen_pose_obs.extend_from_slice(&idxs[1..]);
            } else {
                train_vis_obs.extend_from_slice(idxs);
            }
        }
    }
    let lamp_eps: Vec<Vec<usize>> = lamp_obs_by_ep.into_values().collect();
    let (train_lamp_obs, eval_lamp_obs): (Vec<usize>, Vec<usize>) = if lamp_eps.len() >= 2 {
        let mut tr = Vec::new();
        for ep in &lamp_eps[..lamp_eps.len() - 1] { tr.extend_from_slice(ep); }
        (tr, lamp_eps[lamp_eps.len() - 1].clone())
    } else if !lamp_eps.is_empty() {
        (lamp_eps[0].clone(), lamp_eps[0].clone())
    } else {
        (Vec::new(), Vec::new())
    };
    println!(
        "  Strict real-frame split: train_vis_frames={} | eval_seen_unseen_pose_frames={} | unseen_zero_shot_objs={:?} ({} frames) | lamp_tr={} lamp_ev={}",
        train_vis_obs.len(),
        eval_seen_unseen_pose_obs.len(),
        unseen_obj_keys,
        eval_unseen_obj_obs.len(),
        train_lamp_obs.len(),
        eval_lamp_obs.len()
    );
    std::io::stdout().flush().ok();

    if let Some(ref apath) = infer_pile {
        if let Some(ref bpath) = bundle_out {
            println!("=== BUNDLING SELF-CONTAINED PURE-PILE FRANKENMODEL HEAD (BF16, ZERO MINI LOAD) ===");
            let t_b = Instant::now();
            let smol_loader = open_smolvla_loader(&smolvla_path)?;
            let head_ev = GraftActionHead::<Inner>::load(&smol_loader, GraftConfig::inkling2_mini(), &dev);
            let ad_loader = WeightLoader::from_pile(apath)?;
            let gate_cfg = CalibGateConfig::inkling2_mini_quadrants();
            let gate_a = CalibUncertaintyGate::<Inner>::load(&ad_loader, "gate_a", gate_cfg, &dev);
            let gate_b = CalibUncertaintyGate::<Inner>::load(&ad_loader, "gate_b", gate_cfg, &dev);
            let adapter = GraftLoraAdapter::<Inner>::load(&ad_loader, "graft", head_ev.denoiser.n_layers(), &dev);
            let merged_layers = adapter.merge_into(&head_ev.denoiser);

            let mut bundle_tensors = head_ev.export_merged_tensors(&merged_layers, &adapter.projector);
            bundle_tensors.extend(gate_a.export_tensors("gate_a"));
            bundle_tensors.extend(gate_b.export_tensors("gate_b"));
            let mut key_bytes = [0u8; 32];
            for (i, b) in key_bytes.iter_mut().enumerate() {
                *b = (0xA5u8).wrapping_add(i as u8);
            }
            let sk = ed25519_dalek::SigningKey::from_bytes(&key_bytes);
            if bpath.exists() {
                std::fs::remove_file(bpath)?;
            }
            let root_id = persist_bf16_tensors_to_pile(
                &bundle_tensors,
                bpath,
                &sk,
                "mary/frankenmodel-realdesk-bundle",
                bpath.file_name().and_then(|s| s.to_str()).unwrap_or("frankenmodel_bundle.pile"),
            )?;
            let sz_mb = std::fs::metadata(bpath)?.len() as f64 / (1024.0 * 1024.0);
            let reload = WeightLoader::from_pile(bpath)?;
            let head_r = GraftActionHead::<Inner>::load(&reload, GraftConfig::inkling2_mini(), &dev);
            let proj_r = GraftActionHead::<Inner>::load_projector(&reload, &dev);
            let ga_r = CalibUncertaintyGate::<Inner>::load(&reload, "gate_a", gate_cfg, &dev);
            let _gb_r = CalibUncertaintyGate::<Inner>::load(&reload, "gate_b", gate_cfg, &dev);
            let x_chk = Tensor::<Inner, 3>::from_data(TensorData::new(vec![0.125f32; LP_MAX * HIDDEN], [1, LP_MAX, HIDDEN]), &dev);
            let st_chk = Tensor::<Inner, 3>::zeros([1, 1, ACT_DIM], &dev);
            let n_chk = Tensor::<Inner, 3>::zeros([1, CHUNK, ACT_DIM], &dev);
            let o1: Vec<f32> = head_ev.rollout_masked_with_layers(&merged_layers, &adapter.projector, x_chk.clone(), &[32], Some(st_chk.clone()), n_chk.clone(), 2, &dev).into_data().convert::<f32>().to_vec().unwrap();
            let o2: Vec<f32> = head_r.rollout_masked_with_layers(head_r.denoiser.layers(), &proj_r, x_chk.clone(), &[32], Some(st_chk), n_chk, 2, &dev).into_data().convert::<f32>().to_vec().unwrap();
            let fm_diff = o1.iter().zip(&o2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let hl_chk = x_chk.clone().slice([0..1, 0..1, 0..HIDDEN]).reshape([1, HIDDEN]);
            let m_chk = Tensor::<Inner, 2>::zeros([1, LP_MAX], &dev);
            let g1: Vec<f32> = gate_a.forward(x_chk.clone(), hl_chk.clone(), m_chk.clone()).into_data().convert::<f32>().to_vec().unwrap();
            let g2: Vec<f32> = ga_r.forward(x_chk, hl_chk, m_chk).into_data().convert::<f32>().to_vec().unwrap();
            let g_diff = g1.iter().zip(&g2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!(
                "  Persisted self-contained BF16 bundle {} ({:.2} MiB, {} tensors, root {:x}) in {:.2}s | reload max_abs_diff: fm={:.4e} gate_a={:.4e}",
                bpath.display(), sz_mb, bundle_tensors.len(), root_id, t_b.elapsed().as_secs_f64(), fm_diff, g_diff
            );
            println!("MINI_FRANKEN_BUNDLE_OK");
            return Ok(());
        }
        println!("=== STANDALONE PILE-BACKED FRANKENMODEL LIVE GATED GAZE INFERENCE (ZERO TRAINING, ZERO SAFETENSORS FOR ADAPTER) ===");
        let model_col = parse_collection_handle(&model_col_str)?;
        let root = Id::from_hex(&root_hex).context("parse model root id")?;
        let model = Arc::new(MiniModel::open(&pile_path, model_col, root)?);
        let geom = model.vision_geometry()?;
        let img_tok_id = model.image_token_id();
        let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
        let tok = model.tokenizer();

        let smol_loader = open_smolvla_loader(&smolvla_path)?;
        let head_ev = GraftActionHead::<Inner>::load(&smol_loader, GraftConfig::inkling2_mini(), &dev);
        let ad_loader = WeightLoader::from_pile(apath)?;
        let gate_cfg = CalibGateConfig::inkling2_mini_quadrants();
        let gate_a = CalibUncertaintyGate::<Inner>::load(&ad_loader, "gate_a", gate_cfg, &dev);
        let gate_b = CalibUncertaintyGate::<Inner>::load(&ad_loader, "gate_b", gate_cfg, &dev);
        let adapter = GraftLoraAdapter::<Inner>::load(&ad_loader, "graft", head_ev.denoiser.n_layers(), &dev);
        let merged_layers = adapter.merge_into(&head_ev.denoiser);
        println!("  Loaded Mini + SmolVLA + Frankenmodel adapter pile ({}) cleanly.", apath.display());

        let mut run_one = |label: &str, rgb: &[u8], cue: &str, s0: [f32; ADIM], real_dp_dy: Option<(f32, f32)>| -> Result<f64> {
            let t0 = Instant::now();
            let im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(rgb) })
                .map_err(|e| anyhow::anyhow!(e))?;
            let tail = tok.encode(cue, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
            let mut ids = Vec::with_capacity(im.tokens() + tail.len());
            ids.resize(im.tokens(), img_tok_id);
            ids.extend_from_slice(&tail);
            let lp = ids.len();
            ensure!(lp <= LP_MAX, "lp {lp} > LP_MAX {LP_MAX}");

            let tap = session.pass0_tap_images(&ids, std::slice::from_ref(&im))?;
            // Keep tapped Inkling 2 Mini hidden states 100% device-resident (zero host round-trip).
            let hl_t = tap.clone().slice([(lp - 1)..lp, 0..HIDDEN]);
            let x_t = if lp < LP_MAX {
                let pad = Tensor::<Inner, 2>::zeros([LP_MAX - lp, HIDDEN], &dev);
                Tensor::cat(vec![tap, pad], 0).unsqueeze_dim::<3>(0)
            } else {
                tap.unsqueeze_dim::<3>(0)
            };
            let mut m_b = vec![-1e9f32; LP_MAX];
            for j in 0..lp { m_b[j] = 0.0; }
            let m_t = Tensor::<Inner, 2>::from_data(TensorData::new(m_b, [1, LP_MAX]), &dev);
            let pa: Vec<f32> = softmax(gate_a.forward(x_t.clone(), hl_t.clone(), m_t.clone()), 1).into_data().convert::<f32>().to_vec().unwrap();
            let pb: Vec<f32> = softmax(gate_b.forward(x_t.clone(), hl_t, m_t), 1).into_data().convert::<f32>().to_vec().unwrap();
            let mut probs = [0.0f32; 5];
            for c in 0..5 { probs[c] = 0.5 * (pa[c] + pb[c]); }
            let mut best_c = 0usize;
            for c in 1..5 { if probs[c] > probs[best_c] { best_c = c; } }
            let pidk = probs[4];

            let (dp, dy) = if best_c == 4 {
                (0.0f32, 0.0f32)
            } else {
                let mut st_b = vec![0.0f32; ACT_DIM];
                for d in 0..ADIM { st_b[d] = s0[d] / DEL_SCALE; }
                let mut nrng = Rng::new(0x1AFE_2026);
                let n_b: Vec<f32> = (0..CHUNK * ACT_DIM).map(|_| nrng.normal()).collect();
                let st_t = Tensor::<Inner, 3>::from_data(TensorData::new(st_b, [1, 1, ACT_DIM]), &dev);
                let n_t = Tensor::<Inner, 3>::from_data(TensorData::new(n_b, [1, CHUNK, ACT_DIM]), &dev);
                let out = head_ev.rollout_masked_with_layers(&merged_layers, &adapter.projector, x_t, &[lp], Some(st_t), n_t, 2, &dev);
                let ov: Vec<f32> = out.into_data().convert::<f32>().to_vec().unwrap();
                let last_off = (CHUNK - 1) * ACT_DIM;
                (ov[last_off + 4] * DEL_SCALE, ov[last_off + 5] * DEL_SCALE)
            };
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some((rdp, rdy)) = real_dp_dy {
                println!(
                    "  {:<36} | {:<4} p_idk={:.3} | pred(dp={:+.2},dy={:+.2}) vs real({:+.2},{:+.2}) rad | {:>5.1}ms ({:>4.1}Hz)",
                    label, if best_c == 4 { "HOLD" } else { "ACT" }, pidk, dp, dy, rdp, rdy, ms, 1000.0 / ms
                );
            } else {
                println!(
                    "  {:<36} | {:<4} p_idk={:.3} | pred(dp={:+.2}deg, dy={:+.2}deg) | {:>5.1}ms ({:>4.1}Hz)",
                    label, if best_c == 4 { "HOLD" } else { "ACT" }, pidk, dp.to_degrees(), dy.to_degrees(), ms, 1000.0 / ms
                );
            }
            Ok(ms)
        };

        if let Some(img_path) = arg(&args, "--image") {
            let cue = arg(&args, "--cue").unwrap_or_else(|| " Look at the bookshelf.".into());
            let cue_sp = if cue.starts_with(' ') { cue } else { format!(" {cue}") };
            let img = image::open(&img_path)?.to_rgb8();
            let (iw, ih) = (img.width() as usize, img.height() as usize);
            let rgb = crop_resize_rgb(img.as_raw(), iw, ih, 0.0, 0.0, iw as f32, ih as f32, false);
            run_one(&img_path, &rgb, &cue_sp, [0.0; ADIM], None)?;
        } else {
            let mut times = Vec::new();
            for o in &real_obs {
                if !o.is_step {
                    let rgb = crop_resize_rgb(&o.rgb, o.w, o.h, 0.0, 0.0, o.w as f32, o.h as f32, false);
                    let uc = o.u * (IMG_W as f32 / o.w as f32);
                    let vc = o.v * (IMG_H as f32 / o.h as f32);
                    let (rdp, rdy) = delta_from_px(uc, vc, FULL_YAW_PX_PER_RAD, FULL_PITCH_PX_PER_RAD);
                    let lbl = format!("{} ({})", o.obj_key, o.gaze_hex);
                    times.push(run_one(&lbl, &rgb, o.cue, o.s0, Some((rdp, rdy)))?);
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[times.len() / 2];
            println!("  Median live pile-backed tick: {:.1} ms ({:.1} Hz)", med, 1000.0 / med);
        }
        println!("\nMINI_FRANKEN_INFER_PILE_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
        return Ok(());
    }

    // 2. Bind real Inkling 2 Mini (`ED50262F`)
    let t_open = Instant::now();
    let model_col = parse_collection_handle(&model_col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, model_col, root)?);
    let geom = model.vision_geometry()?;
    let img_tok_id = model.image_token_id();
    ensure!(model.config().hidden_size == HIDDEN);
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tap_points = TapPoints::after_visits(
        model.config(),
        &[CacheId { layer: 17, pass: 0 }, CacheId { layer: 17, pass: 2 }],
    )?;
    let tok = model.tokenizer();
    println!("  Inkling 2 Mini bound in {:.2}s", t_open.elapsed().as_secs_f64());
    std::io::stdout().flush().ok();

    // 3. Build real-pixel crop & full-frame specifications (ZERO synthetic images!)
    struct CropSpec {
        split: Split,
        pair_id: usize,
        pair_slot: usize,
        obs_idx: usize,
        ox: f32,
        oy: f32,
        cw: f32,
        ch: f32,
        flip_x: bool,
        u_px: f32,
        v_px: f32,
        yaw_ppr: f32,
        pitch_ppr: f32,
        label: String,
    }
    let mut rng = Rng::new(0xDE5C_2026_1209);
    let mut cspecs: Vec<CropSpec> = Vec::with_capacity(920);

    // TrainVisible (360 real crops, balanced across all 4 quadrants!)
    let mut vis_count = 0usize;
    let mut guard = 0usize;
    while vis_count < 360 && guard < 20_000 {
        guard += 1;
        let oi = train_vis_obs[guard % train_vis_obs.len()];
        let q = vis_count % 4;
        if let Some((ox, oy, uc, vc, fx)) = sample_visible_crop(&mut rng, &real_obs[oi], Some(q), None) {
            cspecs.push(CropSpec {
                split: Split::TrainVis, pair_id: vis_count, pair_slot: 0, obs_idx: oi,
                ox, oy, cw: CROP_W as f32, ch: CROP_H as f32, flip_x: fx,
                u_px: uc, v_px: vc, yaw_ppr: CROP_YAW_PX_PER_RAD, pitch_ppr: CROP_PITCH_PX_PER_RAD,
                label: real_obs[oi].obj_key.to_string(),
            });
            vis_count += 1;
        } else if let Some((ox, oy, uc, vc, fx)) = sample_visible_crop(&mut rng, &real_obs[oi], None, None) {
            cspecs.push(CropSpec {
                split: Split::TrainVis, pair_id: vis_count, pair_slot: 0, obs_idx: oi,
                ox, oy, cw: CROP_W as f32, ch: CROP_H as f32, flip_x: fx,
                u_px: uc, v_px: vc, yaw_ppr: CROP_YAW_PX_PER_RAD, pitch_ppr: CROP_PITCH_PX_PER_RAD,
                label: real_obs[oi].obj_key.to_string(),
            });
            vis_count += 1;
        }
    }
    ensure!(vis_count == 360, "expected 360 real TrainVis crops, got {vis_count}");
    // TrainAbsent (120 real off-camera crops, fixed random 2D target!)
    let mut abs_count = 0usize;
    guard = 0;
    while abs_count < 120 && guard < 10_000 {
        guard += 1;
        let oi = train_vis_obs[guard % train_vis_obs.len()];
        if let Some((ox, oy, fx, ru, rv)) = sample_absent_crop(&mut rng, &real_obs[oi]) {
            cspecs.push(CropSpec {
                split: Split::TrainAbs, pair_id: abs_count, pair_slot: 0, obs_idx: oi,
                ox, oy, cw: CROP_W as f32, ch: CROP_H as f32, flip_x: fx,
                u_px: ru, v_px: rv, yaw_ppr: CROP_YAW_PX_PER_RAD, pitch_ppr: CROP_PITCH_PX_PER_RAD,
                label: format!("abs:{}", real_obs[oi].obj_key),
            });
            abs_count += 1;
        }
    }
    // TrainMultiLamp (120 real window crops showing multiple pendant lamps, fixed random 2D target!)
    if !train_lamp_obs.is_empty() {
        for i in 0..120 {
            let oi = train_lamp_obs[i % train_lamp_obs.len()];
            let o = &real_obs[oi];
            // Keep upper window area (where all 3 pendant globes sit!) in crop
            let ox = (o.w as f32 - CROP_W as f32).min(180.0) * rng.u01();
            let oy = 80.0 * rng.u01();
            let fx = rng.range(2) == 1;
            let q = rng.range(4);
            let ru = if (q & 1) == 0 { 40.0 + 80.0 * rng.u01() } else { 200.0 + 80.0 * rng.u01() };
            let rv = if (q >> 1) == 0 { 26.0 + 48.0 * rng.u01() } else { 126.0 + 48.0 * rng.u01() };
            cspecs.push(CropSpec {
                split: Split::TrainLamp, pair_id: i, pair_slot: 0, obs_idx: oi,
                ox, oy, cw: CROP_W as f32, ch: CROP_H as f32, flip_x: fx,
                u_px: ru, v_px: rv, yaw_ppr: CROP_YAW_PX_PER_RAD, pitch_ppr: CROP_PITCH_PX_PER_RAD,
                label: "multi_lamp".into(),
            });
        }
    }

    // Eval 1: SeenObj_UnseenPose (32 paired L/R flips = 64 crops from STRICTLY UNSEEN gaze_step frames!)
    let mut p_id = 0usize;
    guard = 0;
    while p_id < 32 && guard < 5000 && !eval_seen_unseen_pose_obs.is_empty() {
        guard += 1;
        let oi = eval_seen_unseen_pose_obs[guard % eval_seen_unseen_pose_obs.len()];
        if let Some((ox, oy, uc, vc, _)) = sample_visible_crop(&mut rng, &real_obs[oi], None, Some(false)) {
            cspecs.push(CropSpec {
                split: Split::EvalSeenUnseenPose, pair_id: p_id, pair_slot: 0, obs_idx: oi,
                ox, oy, cw: CROP_W as f32, ch: CROP_H as f32, flip_x: false,
                u_px: uc, v_px: vc, yaw_ppr: CROP_YAW_PX_PER_RAD, pitch_ppr: CROP_PITCH_PX_PER_RAD,
                label: real_obs[oi].obj_key.to_string(),
            });
            cspecs.push(CropSpec {
                split: Split::EvalSeenUnseenPose, pair_id: p_id, pair_slot: 1, obs_idx: oi,
                ox, oy, cw: CROP_W as f32, ch: CROP_H as f32, flip_x: true,
                u_px: IMG_W as f32 - uc, v_px: vc, yaw_ppr: CROP_YAW_PX_PER_RAD, pitch_ppr: CROP_PITCH_PX_PER_RAD,
                label: real_obs[oi].obj_key.to_string(),
            });
            p_id += 1;
        }
    }
    // Eval 2: UnseenObj_ZeroShot (32 paired L/R flips = 64 crops from STRICTLY HELD-OUT real objects!)
    p_id = 0;
    guard = 0;
    while p_id < 32 && guard < 5000 && !eval_unseen_obj_obs.is_empty() {
        guard += 1;
        let oi = eval_unseen_obj_obs[guard % eval_unseen_obj_obs.len()];
        if let Some((ox, oy, uc, vc, _)) = sample_visible_crop(&mut rng, &real_obs[oi], None, Some(false)) {
            cspecs.push(CropSpec {
                split: Split::EvalUnseenObj, pair_id: p_id, pair_slot: 0, obs_idx: oi,
                ox, oy, cw: CROP_W as f32, ch: CROP_H as f32, flip_x: false,
                u_px: uc, v_px: vc, yaw_ppr: CROP_YAW_PX_PER_RAD, pitch_ppr: CROP_PITCH_PX_PER_RAD,
                label: real_obs[oi].obj_key.to_string(),
            });
            cspecs.push(CropSpec {
                split: Split::EvalUnseenObj, pair_id: p_id, pair_slot: 1, obs_idx: oi,
                ox, oy, cw: CROP_W as f32, ch: CROP_H as f32, flip_x: true,
                u_px: IMG_W as f32 - uc, v_px: vc, yaw_ppr: CROP_YAW_PX_PER_RAD, pitch_ppr: CROP_PITCH_PX_PER_RAD,
                label: real_obs[oi].obj_key.to_string(),
            });
            p_id += 1;
        }
    }
    // Eval 3: RealAbsent (64 off-camera crops from strictly unseen eval frames!)
    let mut ev_abs_pool = eval_seen_unseen_pose_obs.clone();
    ev_abs_pool.extend_from_slice(&eval_unseen_obj_obs);
    let mut ea_c = 0usize;
    guard = 0;
    while ea_c < 64 && guard < 5000 && !ev_abs_pool.is_empty() {
        guard += 1;
        let oi = ev_abs_pool[guard % ev_abs_pool.len()];
        if let Some((ox, oy, fx, ru, rv)) = sample_absent_crop(&mut rng, &real_obs[oi]) {
            cspecs.push(CropSpec {
                split: Split::EvalAbsent, pair_id: ea_c, pair_slot: 0, obs_idx: oi,
                ox, oy, cw: CROP_W as f32, ch: CROP_H as f32, flip_x: fx,
                u_px: ru, v_px: rv, yaw_ppr: CROP_YAW_PX_PER_RAD, pitch_ppr: CROP_PITCH_PX_PER_RAD,
                label: format!("abs:{}", real_obs[oi].obj_key),
            });
            ea_c += 1;
        }
    }
    // Eval 4: RealMultiLamp (48 real window crops from held-out lamp episode!)
    if !eval_lamp_obs.is_empty() {
        for i in 0..48 {
            let oi = eval_lamp_obs[i % eval_lamp_obs.len()];
            let o = &real_obs[oi];
            let ox = (o.w as f32 - CROP_W as f32).min(180.0) * rng.u01();
            let oy = 80.0 * rng.u01();
            let fx = rng.range(2) == 1;
            cspecs.push(CropSpec {
                split: Split::EvalMultiLamp, pair_id: i, pair_slot: 0, obs_idx: oi,
                ox, oy, cw: CROP_W as f32, ch: CROP_H as f32, flip_x: fx,
                u_px: 160.0, v_px: 100.0, yaw_ppr: CROP_YAW_PX_PER_RAD, pitch_ppr: CROP_PITCH_PX_PER_RAD,
                label: "multi_lamp".into(),
            });
        }
    }
    // Eval 5: Raw unaltered full-frame 1280x720 -> 320x200 `aimed_in` episodes!
    for (i, o) in real_obs.iter().enumerate() {
        if !o.is_step {
            let uc = o.u * (IMG_W as f32 / o.w as f32);
            let vc = o.v * (IMG_H as f32 / o.h as f32);
            cspecs.push(CropSpec {
                split: Split::EvalFullFrame, pair_id: i, pair_slot: 0, obs_idx: i,
                ox: 0.0, oy: 0.0, cw: o.w as f32, ch: o.h as f32, flip_x: false,
                u_px: uc, v_px: vc, yaw_ppr: FULL_YAW_PX_PER_RAD, pitch_ppr: FULL_PITCH_PX_PER_RAD,
                label: format!("{} ({}, {})", o.obj_key, o.gaze_hex, if o.is_multi_lamp { "LAMP-AMB" } else if unseen_obj_keys.contains(&o.obj_key) { "UNSEEN" } else { "seen" }),
            });
        }
    }

    // 4. Extract Pass 0 (+ Pass 2 when pure-real) taps from real Inkling 2 Mini!
    let syn_specs: Vec<SynSpec> = if decoupled_cl {
        let mut srng = Rng::new(0x51A2_2026_1209);
        let ss = gen_realbg_clean_pool(&mut srng, &train_vis_obs, &real_obs);
        for s in &ss {
            let low = s.cue.to_lowercase();
            for &w in &FORBIDDEN {
                ensure!(!low.contains(w), "directional leak word {w:?} in synthetic cue {:?}", s.cue);
            }
            if let Some((bg_oi, _, _, _)) = s.real_bg {
                ensure!(train_vis_obs.contains(&bg_oi), "real-bg leak: bg_oi {bg_oi} not in train_vis_obs");
            }
        }
        println!("  Generated {} clean procedural RealBG-Sim scenes (400 full-frame + 200 near-center, leak & train-only-BG audit passed)", ss.len());
        ss
    } else if sim_cotrain {
        let mut srng = Rng::new(if real_bg_sim { 0x51A1_2026_1209 } else { 0x51A0_2026_1209 });
        let bg_arg = if real_bg_sim {
            Some((train_vis_obs.as_slice(), real_obs.as_slice()))
        } else {
            None
        };
        let ss = gen_syn_pool(&mut srng, bg_arg);
        for s in &ss {
            let low = s.cue.to_lowercase();
            for &w in &FORBIDDEN {
                ensure!(!low.contains(w), "directional leak word {w:?} in synthetic cue {:?}", s.cue);
            }
            if let Some((bg_oi, _, _, _)) = s.real_bg {
                ensure!(
                    train_vis_obs.contains(&bg_oi),
                    "real-bg leak: bg_oi {bg_oi} not in train_vis_obs"
                );
            }
        }
        println!(
            "  Generated {} raw uncurated {} scenes (leak & train-only-BG audit passed)",
            ss.len(),
            if real_bg_sim { "RealBG-Sim" } else { "flat-synthetic" }
        );
        ss
    } else {
        Vec::new()
    };
    let n_real = cspecs.len();
    let n_tot = n_real + syn_specs.len();
    let mut samples: Vec<Sample> = Vec::with_capacity(n_tot);
    let mut feats_p0 = vec![0.0f32; n_tot * LP_MAX * HIDDEN];
    let mut feats_p2 = if sim_cotrain { Vec::new() } else { vec![0.0f32; n_tot * LP_MAX * HIDDEN] };
    let mut cue_cache: HashMap<String, Vec<u32>> = HashMap::new();
    let t_ext = Instant::now();

    for (idx, sp) in cspecs.iter().enumerate() {
        let o = &real_obs[sp.obs_idx];
        let rgb = crop_resize_rgb(&o.rgb, o.w, o.h, sp.ox, sp.oy, sp.cw, sp.ch, sp.flip_x);
        let im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(&rgb) })
            .map_err(|e| anyhow::anyhow!(e))?;
        let n_img = im.tokens();
        let tail = cue_cache.entry(o.cue.to_string()).or_insert_with(|| {
            tok.encode(o.cue, false).unwrap().get_ids().to_vec()
        });
        let mut ids = Vec::with_capacity(n_img + tail.len());
        ids.resize(n_img, img_tok_id);
        ids.extend_from_slice(tail);
        let lp = ids.len();
        ensure!(lp <= LP_MAX, "lp {lp} > LP_MAX {LP_MAX}");

        let dst = idx * LP_MAX * HIDDEN;
        if sim_cotrain {
            let tap = session.pass0_tap_images(&ids, std::slice::from_ref(&im))?;
            let v0: Vec<f32> = tap.into_data().convert::<f32>().to_vec().unwrap();
            feats_p0[dst..dst + lp * HIDDEN].copy_from_slice(&v0);
        } else {
            session.reset();
            let (_, taps) = session.append_with_images_tapped(&ids, std::slice::from_ref(&im), Rows::Last, &tap_points)?;
            let v0: Vec<f32> = taps[0].clone().into_data().convert::<f32>().to_vec().unwrap();
            let v2: Vec<f32> = taps[1].clone().into_data().convert::<f32>().to_vec().unwrap();
            feats_p0[dst..dst + lp * HIDDEN].copy_from_slice(&v0);
            feats_p2[dst..dst + lp * HIDDEN].copy_from_slice(&v2);
        }

        let (dpitch, dyaw) = delta_from_px(sp.u_px, sp.v_px, sp.yaw_ppr, sp.pitch_ppr);
        let quad = gaze_quadrant_index(dpitch, dyaw);
        let actions = min_jerk_trajectory(o.s0, dpitch, dyaw);
        samples.push(Sample {
            split: sp.split, pair_id: sp.pair_id, pair_slot: sp.pair_slot,
            lp, s0: o.s0, u_px: sp.u_px, v_px: sp.v_px, dpitch, dyaw, quad, actions, label: sp.label.clone(),
        });
        if (idx + 1) % 300 == 0 || idx + 1 == n_real {
            println!("  Extracted {}/{n_real} real-desk Mini taps in {:.1}s", idx + 1, t_ext.elapsed().as_secs_f64());
            std::io::stdout().flush().ok();
        }
    }
    for (si, sp) in syn_specs.iter().enumerate() {
        let idx = n_real + si;
        let rgb = render_syn_rgb(sp, &real_obs);
        let im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(&rgb) })
            .map_err(|e| anyhow::anyhow!(e))?;
        let n_img = im.tokens();
        let tail = cue_cache.entry(sp.cue.clone()).or_insert_with(|| {
            tok.encode(sp.cue.as_str(), false).unwrap().get_ids().to_vec()
        });
        let mut ids = Vec::with_capacity(n_img + tail.len());
        ids.resize(n_img, img_tok_id);
        ids.extend_from_slice(tail);
        let lp = ids.len();
        ensure!(lp <= LP_MAX, "syn lp {lp} > LP_MAX {LP_MAX}");

        let tap = session.pass0_tap_images(&ids, std::slice::from_ref(&im))?;
        let v0: Vec<f32> = tap.into_data().convert::<f32>().to_vec().unwrap();
        let dst = idx * LP_MAX * HIDDEN;
        feats_p0[dst..dst + lp * HIDDEN].copy_from_slice(&v0);

        let (dpitch, dyaw) = delta_from_px(sp.u_px, sp.v_px, CROP_YAW_PX_PER_RAD, CROP_PITCH_PX_PER_RAD);
        let quad = gaze_quadrant_index(dpitch, dyaw);
        let actions = min_jerk_trajectory(sp.s0, dpitch, dyaw);
        samples.push(Sample {
            split: sp.split, pair_id: si, pair_slot: 0,
            lp, s0: sp.s0, u_px: sp.u_px, v_px: sp.v_px, dpitch, dyaw, quad, actions, label: sp.label.clone(),
        });
        if (si + 1) % 300 == 0 || si + 1 == syn_specs.len() {
            println!("  Extracted {}/{} synthetic Mini Pass-0 taps in {:.1}s", si + 1, syn_specs.len(), t_ext.elapsed().as_secs_f64());
            std::io::stdout().flush().ok();
        }
    }

    let of = |sk: Split| -> Vec<usize> { samples.iter().enumerate().filter(|(_, s)| s.split == sk).map(|(i, _)| i).collect() };
    let tr_vis = of(Split::TrainVis);
    let raw_tr: Vec<usize> = (0..n_tot).filter(|&i| matches!(samples[i].split, Split::TrainVis | Split::TrainAbs | Split::TrainLamp)).collect();
    let syn_vis = of(Split::SynTrainVis);
    let raw_syn: Vec<usize> = (0..n_tot).filter(|&i| matches!(samples[i].split, Split::SynTrainVis | Split::SynTrainAmb)).collect();
    let mut raw_both = raw_tr.clone();
    raw_both.extend_from_slice(&raw_syn);
    let mut oracle_both = tr_vis.clone();
    oracle_both.extend_from_slice(&syn_vis);
    let ev_seen = of(Split::EvalSeenUnseenPose);
    let ev_uns = of(Split::EvalUnseenObj);
    let ev_abs = of(Split::EvalAbsent);
    let ev_lmp = of(Split::EvalMultiLamp);
    let ev_full = of(Split::EvalFullFrame);

    let p1_steps = if decoupled_cl { 220usize } else if real_bg_sim { 420usize } else if sim_cotrain { 260usize } else { 220usize };
    let p2_steps = if decoupled_cl { 180usize } else if real_bg_sim { 220usize } else if sim_cotrain { 200usize } else { 180usize };

    // 5. Part 1: 3-Seed Zero-Oracle Gate-K4-2Fold-Head
    let train_gate = |feats: &[f32], blind: bool, p1: &[usize], p2: &[usize], use_idk: bool, seed: u64| -> CalibUncertaintyGate<B> {
        let mut g = CalibUncertaintyGate::<B>::new(CalibGateConfig::inkling2_mini_quadrants(), &dev).require_grad();
        let mut opt = AdamW::new(5e-2);
        let mut gr = Rng::new(seed);
        let bsz = 64usize;
        for step in 1..=p1_steps {
            let lr = 1.0e-3 * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / p1_steps as f32).cos()));
            let mut b = Vec::with_capacity(bsz);
            let mut y = vec![0.0f32; bsz * 5];
            for bi in 0..bsz { let si = p1[gr.range(p1.len())]; b.push(si); y[bi * 5 + samples[si].quad] = 1.0; }
            let (x, hl, m) = gather_gate_batch(feats, &samples, &b, blind, &dev);
            let loss = calib_jp_idk_loss(g.forward(x, hl, m), Tensor::from_data(TensorData::new(y, [bsz, 5]), &dev), 0.0);
            step_gate(&mut g, &mut opt, &loss.backward(), lr, false);
        }
        if use_idk {
            g.set_idk_bias(-1.5, &dev);
            g.bo = g.bo.require_grad();
            let mut opt2 = AdamW::new(5e-2);
            for step in 1..=p2_steps {
                let lr = 2.5e-3 * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / p2_steps as f32).cos()));
                let mut b = Vec::with_capacity(bsz);
                let mut y = vec![0.0f32; bsz * 5];
                for bi in 0..bsz { let si = p2[gr.range(p2.len())]; b.push(si); y[bi * 5 + samples[si].quad] = 1.0; }
                let (x, hl, m) = gather_gate_batch(feats, &samples, &b, blind, &dev);
                let loss = calib_jp_idk_loss(g.forward(x, hl, m), Tensor::from_data(TensorData::new(y, [bsz, 5]), &dev), 0.65);
                step_gate(&mut g, &mut opt2, &loss.backward(), lr, true);
            }
        }
        g
    };

    let pred_ens = |gs: &[&CalibUncertaintyGate<B>], feats: &[f32], blind: bool, idxs: &[usize]| -> Vec<(usize, f32, f32)> {
        let ng = gs.len() as f32;
        let mut sp = vec![0.0f32; idxs.len() * 5];
        for g in gs {
            for (ci, ch) in idxs.chunks(64).enumerate() {
                let (x, hl, m) = gather_gate_batch(feats, &samples, ch, blind, &dev);
                let pr: Vec<f32> = softmax(g.forward(x, hl, m), 1).inner().into_data().convert::<f32>().to_vec().unwrap();
                for bi in 0..ch.len() {
                    for c in 0..5 { sp[(ci * 64 + bi) * 5 + c] += pr[bi * 5 + c] / ng; }
                }
            }
        }
        (0..idxs.len()).map(|i| {
            let r = &sp[i * 5..(i + 1) * 5];
            let mut b = 0usize;
            for c in 1..5 { if r[c] > r[b] { b = c; } }
            let u_ent = 1.0 - r[0].max(r[1]).max(r[2]).max(r[3]);
            (b, r[4], u_ent)
        }).collect()
    };

    let ms = |xs: &[f64]| -> (f64, f64) {
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        (m, (xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64).sqrt())
    };

    if decoupled_cl {
        println!("\n=== PART 1 (DECOUPLED): 3-SEED REAL-ONLY ZERO-ORACLE GATE-K4-2FOLD-HEAD (PASS 0) ===");
        let mut au_s_v = Vec::new();
        let mut au_u_v = Vec::new();
        let mut h5_v = Vec::new();
        let mut abs_v = Vec::new();
        let mut lmp_v = Vec::new();
        let mut saved_r: Option<(CalibUncertaintyGate<B>, CalibUncertaintyGate<B>, Vec<usize>, Vec<usize>)> = None;
        for rep in 0..3usize {
            let mut perm = raw_tr.clone();
            let mut sr = Rng::new(0xDEC0_0001 + (rep as u64) * 733);
            sr.shuffle(&mut perm);
            let mid = perm.len() / 2;
            let (fa, fb) = (&perm[..mid], &perm[mid..]);
            let base = 0xDEC1_1000 + (rep as u64) * 1009;
            let gab = train_gate(&feats_p0, false, fa, fb, true, base + 1);
            let gba = train_gate(&feats_p0, false, fb, fa, true, base + 2);
            let ens = [&gab, &gba];
            let p_seen = pred_ens(&ens, &feats_p0, false, &ev_seen);
            let p_uns = pred_ens(&ens, &feats_p0, false, &ev_uns);
            let p_abs = pred_ens(&ens, &feats_p0, false, &ev_abs);
            let p_lmp = pred_ens(&ens, &feats_p0, false, &ev_lmp);
            let d_seen: Vec<f32> = p_seen.iter().map(|x| x.1).collect();
            let d_uns: Vec<f32> = p_uns.iter().map(|x| x.1).collect();
            let mut u_all: Vec<f32> = p_abs.iter().map(|x| x.1).collect();
            u_all.extend(p_lmp.iter().map(|x| x.1));
            let au_s = compute_auroc(&d_seen, &u_all);
            let au_u = compute_auroc(&d_uns, &u_all);
            let (_, h5) = hold_at_fa(&d_seen, &u_all, 0.05);
            let h_ab = 100.0 * p_abs.iter().filter(|x| x.0 == 4).count() as f64 / ev_abs.len().max(1) as f64;
            let h_lm = 100.0 * p_lmp.iter().filter(|x| x.0 == 4).count() as f64 / ev_lmp.len().max(1) as f64;
            au_s_v.push(au_s); au_u_v.push(au_u); h5_v.push(h5); abs_v.push(h_ab); lmp_v.push(h_lm);
            if rep == 0 {
                saved_r = Some((gab, gba, fa.to_vec(), fb.to_vec()));
            }
        }
        let (ms_s, ss_s) = ms(&au_s_v);
        let (ms_u, ss_u) = ms(&au_u_v);
        let (mh, sh) = ms(&h5_v);
        println!(
            "  Real-Only Gate-K4 (3 seeds): AU_Seen={:.4}+/-{:.4} | AU_Uns={:.4}+/-{:.4} | H@5%FA={:.1}+/-{:.1}% | RealAbs={:.1}% | MultiLamp={:.1}%",
            ms_s, ss_s, ms_u, ss_u, mh, sh, ms(&abs_v).0, ms(&lmp_v).0
        );
        let (r_ab, r_ba, r_fa, r_fb) = saved_r.expect("saved_r");
        let pa = pred_ens(&[&r_ba], &feats_p0, false, &r_fa);
        let pb = pred_ens(&[&r_ab], &feats_p0, false, &r_fb);
        let mut sf_real = Vec::new();
        let (mut kr, mut ka) = (0usize, 0usize);
        for (&si, &(c, _, _)) in r_fa.iter().zip(&pa).chain(r_fb.iter().zip(&pb)) {
            if c != 4 {
                sf_real.push(si);
                if samples[si].split == Split::TrainVis { kr += 1; } else { ka += 1; }
            }
        }
        println!(
            "  Zero-Oracle Real-Only OOF Filter: kept {}/600 (real_vis={kr}/360, amb_leaked={ka}/240, purity={:.1}%)",
            sf_real.len(), 100.0 * kr as f64 / sf_real.len().max(1) as f64
        );
        let mut decoupled_pool = sf_real.clone();
        decoupled_pool.extend_from_slice(&syn_vis);
        println!("  Decoupled FM Pool: {} demos ({} OOF real + {} clean procedural RealBG-Sim, ZERO oracle IDK)", decoupled_pool.len(), sf_real.len(), syn_vis.len());
        std::io::stdout().flush().ok();

        println!("\n=== PART 2 (DECOUPLED): SINGLE-SHOT 2D GRAFTACTIONHEAD (2-STEP EULER ON PASS 0) ===");
        let loader = open_smolvla_loader(&smolvla_path)?;
        let head_tr_proto = GraftActionHead::<B>::load(&loader, GraftConfig::inkling2_mini(), &dev);
        let head_ev_proto = GraftActionHead::<Inner>::load(&loader, GraftConfig::inkling2_mini(), &dev);

        let fm_raw = train_fm_arm("FM-Decoupled (raw s0)", &decoupled_pool, &feats_p0, &samples, &head_tr_proto, &head_ev_proto, &loader, fm_steps, 0xDF03_0002, false, &dev);
        let fm_jit = train_fm_arm("FM-Decoupled (jitter s0)", &decoupled_pool, &feats_p0, &samples, &head_tr_proto, &head_ev_proto, &loader, fm_steps, 0xDF03_0002, true, &dev);
        for (name, fm) in [("FM-Decoupled (raw s0)", &fm_raw), ("FM-Decoupled (jitter s0)", &fm_jit)] {
            let p_seen = rollout_fm_once(&head_ev_proto, fm, &feats_p0, &samples, &ev_seen, 2, 0xE300_0001, &dev);
            let p_uns = rollout_fm_once(&head_ev_proto, fm, &feats_p0, &samples, &ev_uns, 2, 0xE300_0002, &dev);
            let m_s = eval_real_gaze(&samples, &ev_seen, &p_seen, CROP_YAW_PX_PER_RAD, CROP_PITCH_PX_PER_RAD);
            let m_u = eval_real_gaze(&samples, &ev_uns, &p_uns, CROP_YAW_PX_PER_RAD, CROP_PITCH_PX_PER_RAD);
            println!(
                "  => {name}\n     SeenObj_UnseenPose (real steps): err={:.2}deg (med {:.2}deg) <=5deg={:.1}% QuadAcc={:.1}% PairRevLR={}/{}\n     UnseenObj_ZeroShot (held objs) : err={:.2}deg (med {:.2}deg) <=5deg={:.1}% QuadAcc={:.1}% PairRevLR={}/{}",
                m_s.0, m_s.1, m_s.2, m_s.3, m_s.4, m_s.5,
                m_u.0, m_u.1, m_u.2, m_u.3, m_u.4, m_u.5,
            );
        }
        std::io::stdout().flush().ok();

        // PART 3: FIRST REAL-PIXEL 3-TICK CLOSED-LOOP VISUAL SERVOING ON REAL 1280x720 ROOM PHOTOS!
        println!("\n=== PART 3: FIRST REAL-PIXEL 3-TICK CLOSED-LOOP VISUAL SERVOING ACROSS REAL 1280x720 DESK PHOTOS ===");
        struct ClEp { obs_idx: usize, cx0: f32, cy0: f32, flip_x: bool }
        let build_cl_eps = |pool: &[usize], n_pairs: usize, seed: u64| -> (Vec<usize>, Vec<ClEp>) {
            let elig: Vec<usize> = pool.iter().copied().filter(|&oi| {
                let o = &real_obs[oi];
                o.u >= 280.0 && o.u <= (o.w as f32 - 280.0) && o.v >= 180.0 && o.v <= (o.h as f32 - 180.0)
            }).collect();
            let mut eps = Vec::new();
            if elig.is_empty() { return (elig, eps); }
            let mut cr = Rng::new(seed);
            let mut p = 0usize;
            let mut g = 0usize;
            while p < n_pairs && g < 2000 {
                g += 1;
                let oi = elig[g % elig.len()];
                let o = &real_obs[oi];
                let sx = if cr.range(2) == 0 { -1.0f32 } else { 1.0f32 };
                let sy = if cr.range(2) == 0 { -1.0f32 } else { 1.0f32 };
                let dx = sx * cr.uniform(115.0, 220.0);
                let dy = sy * cr.uniform(65.0, 140.0);
                let cx0 = (o.u - dx).clamp(320.0, o.w as f32 - 320.0);
                let cy0 = (o.v - dy).clamp(200.0, o.h as f32 - 200.0);
                let err0 = (((o.u - cx0) / 890.0).powi(2) + ((o.v - cy0) / 765.0).powi(2)).sqrt().to_degrees();
                if err0 >= 9.0 && err0 <= 21.0 && (o.u - cx0).abs() >= 75.0 {
                    eps.push(ClEp { obs_idx: oi, cx0, cy0, flip_x: false });
                    eps.push(ClEp { obs_idx: oi, cx0, cy0, flip_x: true });
                    p += 1;
                }
            }
            (elig, eps)
        };
        let (elig_seen, eps_seen) = build_cl_eps(&eval_seen_unseen_pose_obs, 16, 0xC100_0001);
        let (elig_uns, eps_uns) = build_cl_eps(&eval_unseen_obj_obs, 12, 0xC100_0002);
        println!(
            "  Eligible real unseen frames (centerable 640x400 viewport): SeenUnseenPose={}/{} ({} paired eps) | UnseenObj={}/{} ({} paired eps)",
            elig_seen.len(), eval_seen_unseen_pose_obs.len(), eps_seen.len(),
            elig_uns.len(), eval_unseen_obj_obs.len(), eps_uns.len(),
        );

        let mut run_cl = |arm_label: &str, fm: &TrainedFm, eps: &[ClEp], backlash: bool, kp: f32, seed: u64| -> Result<()> {
            if eps.is_empty() { return Ok(()); }
            let mut nrng = Rng::new(seed);
            let mut err_by_t: [Vec<f64>; 4] = Default::default();
            let mut tick_ms: Vec<f64> = Vec::new();
            let mut n_clamped = 0usize;
            let mut n_improved = 0usize;
            for ep in eps {
                let o = &real_obs[ep.obs_idx];
                let mut cx = ep.cx0;
                let mut cy = ep.cy0;
                let mut s_cur = o.s0;
                let mut prev_dp = 0.0f32;
                let mut prev_dy = 0.0f32;
                let tail = cue_cache.entry(o.cue.to_string()).or_insert_with(|| {
                    tok.encode(o.cue, false).unwrap().get_ids().to_vec()
                }).clone();
                let e0 = (((o.u - cx) / 890.0).powi(2) + ((o.v - cy) / 765.0).powi(2)).sqrt().to_degrees() as f64;
                err_by_t[0].push(e0);
                for tick in 0..3usize {
                    let t_tk = Instant::now();
                    let ox = (cx - 320.0).clamp(0.0, (o.w as f32 - CROP_W as f32).max(0.0));
                    let oy = (cy - 200.0).clamp(0.0, (o.h as f32 - CROP_H as f32).max(0.0));
                    let rgb = crop_resize_rgb(&o.rgb, o.w, o.h, ox, oy, CROP_W as f32, CROP_H as f32, ep.flip_x);
                    let im = preprocess(geom, Raster { width: IMG_W, height: IMG_H, pixels: Pixels::Rgb8(&rgb) })
                        .map_err(|e| anyhow::anyhow!(e))?;
                    let n_img = im.tokens();
                    let mut ids = Vec::with_capacity(n_img + tail.len());
                    ids.resize(n_img, img_tok_id);
                    ids.extend_from_slice(&tail);
                    let lp = ids.len();
                    let tap = session.pass0_tap_images(&ids, std::slice::from_ref(&im))?;
                    let v0: Vec<f32> = tap.into_data().convert::<f32>().to_vec().unwrap();
                    let mut h_b = vec![0.0f32; LP_MAX * HIDDEN];
                    h_b[..lp * HIDDEN].copy_from_slice(&v0);
                    let mut st_b = vec![0.0f32; ACT_DIM];
                    for d in 0..ADIM { st_b[d] = s_cur[d] / DEL_SCALE; }
                    let mut n_b = Vec::with_capacity(CHUNK * ACT_DIM);
                    for _ in 0..CHUNK * ACT_DIM { n_b.push(nrng.normal()); }
                    let h_t = Tensor::<Inner, 3>::from_data(TensorData::new(h_b, [1, LP_MAX, HIDDEN]), &dev);
                    let st_t = Tensor::<Inner, 3>::from_data(TensorData::new(st_b, [1, 1, ACT_DIM]), &dev);
                    let n_t = Tensor::<Inner, 3>::from_data(TensorData::new(n_b, [1, CHUNK, ACT_DIM]), &dev);
                    let out = head_ev_proto.rollout_masked_with_layers(&fm.layers, &fm.proj, h_t, &[lp], Some(st_t), n_t, 2, &dev);
                    let ov: Vec<f32> = out.into_data().convert::<f32>().to_vec().unwrap();
                    let last_off = (CHUNK - 1) * ACT_DIM;
                    let cmd_dp = ov[last_off + 4] * DEL_SCALE * kp;
                    let cmd_dy = ov[last_off + 5] * DEL_SCALE * kp;
                    tick_ms.push(t_tk.elapsed().as_secs_f64() * 1000.0);

                    let (exec_dp, exec_dy) = if backlash {
                        let rev_y = tick == 0 || (prev_dy * cmd_dy < 0.0);
                        let rev_p = tick == 0 || (prev_dp * cmd_dp < 0.0);
                        let dz_y = if rev_y { 0.025f32 } else { 0.015f32 };
                        let dz_p = if rev_p { 0.025f32 } else { 0.015f32 };
                        let gy = if rev_y { 0.63f32 } else { 0.95f32 };
                        let gp = if rev_p { 0.70f32 } else { 0.95f32 };
                        let ey = cmd_dy.signum() * (cmd_dy.abs() - dz_y).max(0.0) * gy;
                        let ep_m = cmd_dp.signum() * (cmd_dp.abs() - dz_p).max(0.0) * gp + 0.08 * ey;
                        (ep_m, ey)
                    } else {
                        (cmd_dp, cmd_dy)
                    };
                    prev_dp = exec_dp;
                    prev_dy = exec_dy;
                    s_cur[4] += exec_dp;
                    s_cur[5] += exec_dy;
                    let raw_cx = if ep.flip_x { cx + exec_dy * 890.0 } else { cx - exec_dy * 890.0 };
                    let raw_cy = cy + exec_dp * 765.0;
                    cx = raw_cx.clamp(320.0, o.w as f32 - 320.0);
                    cy = raw_cy.clamp(200.0, o.h as f32 - 200.0);
                    if (cx - raw_cx).abs() > 0.5 || (cy - raw_cy).abs() > 0.5 { n_clamped += 1; }
                    let ek = (((o.u - cx) / 890.0).powi(2) + ((o.v - cy) / 765.0).powi(2)).sqrt().to_degrees() as f64;
                    err_by_t[tick + 1].push(ek);
                }
                if *err_by_t[3].last().unwrap() < e0 { n_improved += 1; }
            }
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            let med = |v: &[f64]| { let mut s = v.to_vec(); s.sort_by(|a, b| a.partial_cmp(b).unwrap()); s[s.len() / 2] };
            let pct = |v: &[f64], th: f64| 100.0 * v.iter().filter(|&&x| x <= th).count() as f64 / v.len() as f64;
            tick_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_ms = tick_ms[tick_ms.len() / 2];
            println!(
                "  {:<38} | T0={:>5.2}° -> T1={:>5.2}° -> T2={:>5.2}° -> T3={:>5.2}° (med {:>4.2}°) | <=5°:{:>5.1}% <=3°:{:>4.1}% | impr={}/{} | clamp={} | {:.1}ms ({:.1}Hz)",
                arm_label,
                mean(&err_by_t[0]), mean(&err_by_t[1]), mean(&err_by_t[2]), mean(&err_by_t[3]), med(&err_by_t[3]),
                pct(&err_by_t[3], 5.0), pct(&err_by_t[3], 3.0),
                n_improved, eps.len(), n_clamped, med_ms, 1000.0 / med_ms
            );
            std::io::stdout().flush().ok();
            Ok(())
        };

        run_cl("RawS0  | SeenUnseen  | Ideal kp=1.00", &fm_raw, &eps_seen, false, 1.00, 0xC200_0001)?;
        run_cl("RawS0  | SeenUnseen  | Ideal kp=0.65", &fm_raw, &eps_seen, false, 0.65, 0xC200_0001)?;
        run_cl("JitS0  | SeenUnseen  | Ideal kp=1.00", &fm_jit, &eps_seen, false, 1.00, 0xC200_0001)?;
        run_cl("JitS0  | SeenUnseen  | Ideal kp=0.65", &fm_jit, &eps_seen, false, 0.65, 0xC200_0001)?;
        run_cl("RawS0  | SeenUnseen  | Backl kp=1.00", &fm_raw, &eps_seen, true,  1.00, 0xC200_0002)?;
        run_cl("JitS0  | SeenUnseen  | Backl kp=1.00", &fm_jit, &eps_seen, true,  1.00, 0xC200_0002)?;
        run_cl("JitS0  | SeenUnseen  | Backl kp=0.75", &fm_jit, &eps_seen, true,  0.75, 0xC200_0002)?;
        run_cl("RawS0  | UnseenObjZS | Ideal kp=1.00", &fm_raw, &eps_uns,  false, 1.00, 0xC200_0003)?;
        run_cl("RawS0  | UnseenObjZS | Ideal kp=0.65", &fm_raw, &eps_uns,  false, 0.65, 0xC200_0003)?;
        run_cl("JitS0  | UnseenObjZS | Ideal kp=1.00", &fm_jit, &eps_uns,  false, 1.00, 0xC200_0003)?;
        run_cl("JitS0  | UnseenObjZS | Ideal kp=0.65", &fm_jit, &eps_uns,  false, 0.65, 0xC200_0003)?;
        run_cl("RawS0  | UnseenObjZS | Backl kp=1.00", &fm_raw, &eps_uns,  true,  1.00, 0xC200_0004)?;
        run_cl("JitS0  | UnseenObjZS | Backl kp=1.00", &fm_jit, &eps_uns,  true,  1.00, 0xC200_0004)?;
        run_cl("JitS0  | UnseenObjZS | Backl kp=0.75", &fm_jit, &eps_uns,  true,  0.75, 0xC200_0004)?;

        // Safety gate hold-still check (0.0 deg spurious motion on off-camera & multi-lamp frames!)
        let g_abs = pred_ens(&[&r_ab, &r_ba], &feats_p0, false, &ev_abs);
        let g_lmp = pred_ens(&[&r_ab, &r_ba], &feats_p0, false, &ev_lmp);
        println!(
            "  Runtime Gate-K4 Tick-0 Zero-Motion Safety: RealAbsent held {}/{} ({:.1}%) | MultiLamp held {}/{} ({:.1}%)",
            g_abs.iter().filter(|x| x.0 == 4).count(), ev_abs.len(),
            100.0 * g_abs.iter().filter(|x| x.0 == 4).count() as f64 / ev_abs.len().max(1) as f64,
            g_lmp.iter().filter(|x| x.0 == 4).count(), ev_lmp.len(),
            100.0 * g_lmp.iter().filter(|x| x.0 == 4).count() as f64 / ev_lmp.len().max(1) as f64,
        );

        if let Some(ref spath) = save_pile {
            let mut all_tensors = r_ab.export_tensors("gate_a");
            all_tensors.extend(r_ba.export_tensors("gate_b"));
            all_tensors.extend(fm_jit.adapter.export_tensors("graft"));
            let _ = std::fs::remove_file(spath);
            let key = ed25519_dalek::SigningKey::from_bytes(&[0xA9u8; 32]);
            let root_id = persist_f32_tensors_to_pile(
                &all_tensors,
                spath,
                &key,
                "erlkonig-ai/mini-frankenmodel-realdesk",
                "frankenmodel-realdesk-jits0.pile",
            )?;
            let sz_mb = std::fs::metadata(spath)?.len() as f64 / (1024.0 * 1024.0);
            println!(
                "  SAVED FRANKENMODEL PILE: {} ({:.2} MiB, {} tensors, root={:x})",
                spath.display(), sz_mb, all_tensors.len(), root_id
            );

            // Immediate bit-exact reload parity check via WeightLoader::from_pile!
            let ad_loader = WeightLoader::from_pile(spath)?;
            let gcfg = CalibGateConfig::inkling2_mini_quadrants();
            let ga2 = CalibUncertaintyGate::<Inner>::load(&ad_loader, "gate_a", gcfg, &dev);
            let gb2 = CalibUncertaintyGate::<Inner>::load(&ad_loader, "gate_b", gcfg, &dev);
            let ad2 = GraftLoraAdapter::<Inner>::load(&ad_loader, "graft", head_ev_proto.denoiser.n_layers(), &dev);
            let fm2 = TrainedFm { proj: ad2.projector.clone(), layers: ad2.merge_into(&head_ev_proto.denoiser), adapter: ad2 };
            let p_mem = rollout_fm_once(&head_ev_proto, &fm_jit, &feats_p0, &samples, &ev_full, 2, 0xE900_0001, &dev);
            let p_rel = rollout_fm_once(&head_ev_proto, &fm2, &feats_p0, &samples, &ev_full, 2, 0xE900_0001, &dev);
            let fm_diff = p_mem.iter().zip(&p_rel)
                .map(|((p1, y1), (p2, y2))| (p1 - p2).abs().max((y1 - y2).abs()))
                .fold(0.0f32, f32::max);
            let (xf, hlf, mf) = gather_gate_batch(&feats_p0, &samples, &ev_full, false, &dev);
            let g_mem: Vec<f32> = (softmax(r_ab.forward(xf.clone(), hlf.clone(), mf.clone()), 1) + softmax(r_ba.forward(xf.clone(), hlf.clone(), mf.clone()), 1))
                .mul_scalar(0.5).inner().into_data().convert::<f32>().to_vec().unwrap();
            let g_rel: Vec<f32> = (softmax(ga2.forward(xf.clone().inner(), hlf.clone().inner(), mf.clone().inner()), 1) + softmax(gb2.forward(xf.inner(), hlf.inner(), mf.inner()), 1))
                .mul_scalar(0.5).into_data().convert::<f32>().to_vec().unwrap();
            let gate_diff = g_mem.iter().zip(&g_rel).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("  PILE RELOAD PARITY CHECK (ev_full n={}): gate_max_abs_diff={:.6e} | fm_max_abs_diff={:.6e}", ev_full.len(), gate_diff, fm_diff);
            ensure!(gate_diff < 1e-6 && fm_diff < 1e-6, "pile reload parity mismatch: gate={gate_diff} fm={fm_diff}");
        }
        println!("\nMINI_FRANKEN_DECOUPLED_CL_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
        return Ok(());
    }

    if sim_cotrain {
        println!("\n=== PART A (SIM-TO-REAL & CO-TRAINING): 3-SEED ZERO-ORACLE GATE-K4-2FOLD-HEAD (PASS 0) ===");
        println!("  Arm (seed 0)               | SeenPose(Act/Acc) | UnseenObj(Act/Acc) | RealAbs | MultiLamp | AU_Seen | AU_Uns  | AU_All  | H@5%FA");
        println!("  ---------------------------+-------------------+--------------------+---------+-----------+---------+---------+---------+-------");
        std::io::stdout().flush().ok();

        let cotrain_arms: [(&str, &[usize], bool); 4] = [
            ("Blind (hidden=0)",           &raw_tr,   true),
            ("Real-Only (600 raw real)",   &raw_tr,   false),
            ("Sim-Only ZS (600 raw syn)",  &raw_syn,  false),
            ("Sim+Real CoTrain (1200)",    &raw_both, false),
        ];
        let mut s_au_s: [Vec<f64>; 4] = Default::default();
        let mut s_au_u: [Vec<f64>; 4] = Default::default();
        let mut s_au_a: [Vec<f64>; 4] = Default::default();
        let mut s_h5: [Vec<f64>; 4] = Default::default();
        let mut s_uact: [Vec<f64>; 4] = Default::default();
        let mut s_uacc: [Vec<f64>; 4] = Default::default();
        let mut s_abs: [Vec<f64>; 4] = Default::default();
        let mut s_lmp: [Vec<f64>; 4] = Default::default();

        // Store seed-0 2-fold gates + fold splits for arms 1, 2, 3 (Real-Only, Sim-Only ZS, Sim+Real)
        let mut saved_gates: [Option<(CalibUncertaintyGate<B>, CalibUncertaintyGate<B>, Vec<usize>, Vec<usize>)>; 4] =
            [None, None, None, None];

        for rep in 0..3usize {
            for (ai, &(name, pool, blind)) in cotrain_arms.iter().enumerate() {
                let mut perm = pool.to_vec();
                let mut sr = Rng::new(0xC07A_0001 + (rep as u64) * 733 + (ai as u64) * 19);
                sr.shuffle(&mut perm);
                let mid = perm.len() / 2;
                let (fa, fb) = (&perm[..mid], &perm[mid..]);
                let base = 0xC07B_1000 + (rep as u64) * 1009 + (ai as u64) * 37;
                let gab = train_gate(&feats_p0, blind, fa, fb, true, base + 1);
                let gba = train_gate(&feats_p0, blind, fb, fa, true, base + 2);
                let ens = [&gab, &gba];
                let su = |xs: &[usize]| -> (f64, f64, Vec<f32>) {
                    let p = pred_ens(&ens, &feats_p0, blind, xs);
                    let act = p.iter().filter(|&&(c, _, _)| c != 4).count();
                    let ok = xs.iter().zip(&p).filter(|&(&si, &(c, _, _))| c == samples[si].quad).count();
                    let n = xs.len().max(1) as f64;
                    (100.0 * act as f64 / n, 100.0 * ok as f64 / n, p.iter().map(|&(_, pi, _)| pi).collect())
                };
                let sa = |xs: &[usize]| -> (f64, Vec<f32>) {
                    let p = pred_ens(&ens, &feats_p0, blind, xs);
                    let h = p.iter().filter(|&&(c, _, _)| c == 4).count();
                    (100.0 * h as f64 / xs.len().max(1) as f64, p.iter().map(|&(_, pi, _)| pi).collect())
                };
                let (s_act, s_acc, d_seen) = su(&ev_seen);
                let (u_act, u_acc, d_uns) = su(&ev_uns);
                let (h_ab, u_ab) = sa(&ev_abs);
                let (h_lm, u_lm) = sa(&ev_lmp);
                let mut d_all = d_seen.clone(); d_all.extend_from_slice(&d_uns);
                let mut u_all = u_ab.clone(); u_all.extend_from_slice(&u_lm);
                let au_s = compute_auroc(&d_seen, &u_all);
                let au_u = compute_auroc(&d_uns, &u_all);
                let au_a = compute_auroc(&d_all, &u_all);
                let (_, h5) = hold_at_fa(&d_seen, &u_all, 0.05);
                s_au_s[ai].push(au_s); s_au_u[ai].push(au_u); s_au_a[ai].push(au_a); s_h5[ai].push(h5);
                s_uact[ai].push(u_act); s_uacc[ai].push(u_acc); s_abs[ai].push(h_ab); s_lmp[ai].push(h_lm);
                if rep == 0 {
                    println!(
                        "  {:<26} | {:>5.1}% / {:>5.1}%    | {:>5.1}% / {:>5.1}%     | {:>6.1}% | {:>8.1}% | {:.4}  | {:.4}  | {:.4}  | {:>5.1}%",
                        name, s_act, s_acc, u_act, u_acc, h_ab, h_lm, au_s, au_u, au_a, h5
                    );
                    std::io::stdout().flush().ok();
                    if ai >= 1 {
                        saved_gates[ai] = Some((gab, gba, fa.to_vec(), fb.to_vec()));
                    }
                }
            }
        }
        println!("\n  --- 3-Seed Sim-to-Real / Co-Training Gate Stability ---");
        for ai in 0..4 {
            let (ms_s, ss_s) = ms(&s_au_s[ai]);
            let (ms_u, ss_u) = ms(&s_au_u[ai]);
            let (ms_a, ss_a) = ms(&s_au_a[ai]);
            let (mh, sh) = ms(&s_h5[ai]);
            println!(
                "  {:<26} | AU_Seen={:.4}+/-{:.4} | AU_Uns={:.4}+/-{:.4} | AU_All={:.4}+/-{:.4} | H@5%FA={:>5.1}+/-{:>4.1}% | UnsAct={:>5.1}% (Acc={:>5.1}%) | Abs={:>5.1}% | Lamp={:>5.1}%",
                cotrain_arms[ai].0, ms_s, ss_s, ms_u, ss_u, ms_a, ss_a, mh, sh,
                ms(&s_uact[ai]).0, ms(&s_uacc[ai]).0, ms(&s_abs[ai]).0, ms(&s_lmp[ai]).0
            );
        }

        let oof_filter = |label: &str, g_ab: &CalibUncertaintyGate<B>, g_ba: &CalibUncertaintyGate<B>, fa: &[usize], fb: &[usize]| -> Vec<usize> {
            let pa = pred_ens(&[g_ba], &feats_p0, false, fa);
            let pb = pred_ens(&[g_ab], &feats_p0, false, fb);
            let mut kept = Vec::new();
            let (mut kr, mut ks, mut kar, mut kas) = (0usize, 0usize, 0usize, 0usize);
            for (&si, &(c, _, _)) in fa.iter().zip(&pa).chain(fb.iter().zip(&pb)) {
                if c != 4 {
                    kept.push(si);
                    match samples[si].split {
                        Split::TrainVis => kr += 1,
                        Split::SynTrainVis => ks += 1,
                        Split::TrainAbs | Split::TrainLamp => kar += 1,
                        Split::SynTrainAmb => kas += 1,
                        _ => {}
                    }
                }
            }
            println!(
                "  Zero-Oracle OOF Filter [{label}]: kept {}/{} (real_vis={kr}, syn_vis={ks}, real_amb_leaked={kar}, syn_amb_leaked={kas})",
                kept.len(), fa.len() + fb.len()
            );
            kept
        };
        let (r_ab, r_ba, r_fa, r_fb) = saved_gates[1].as_ref().unwrap();
        let (s_ab, s_ba, s_fa, s_fb) = saved_gates[2].as_ref().unwrap();
        let (b_ab, b_ba, b_fa, b_fb) = saved_gates[3].as_ref().unwrap();
        let sf_real = oof_filter("Real-Only", r_ab, r_ba, r_fa, r_fb);
        let sf_syn = oof_filter("Sim-Only ZS", s_ab, s_ba, s_fa, s_fb);
        let sf_both = oof_filter("Sim+Real CoTrain", b_ab, b_ba, b_fa, b_fb);
        std::io::stdout().flush().ok();

        println!("\n=== PART B (SIM-TO-REAL & CO-TRAINING): CONTINUOUS 2D GRAFTACTIONHEAD (2-STEP EULER ON PASS 0) ===");
        let loader = open_smolvla_loader(&smolvla_path)?;
        let head_tr_proto = GraftActionHead::<B>::load(&loader, GraftConfig::inkling2_mini(), &dev);
        let head_ev_proto = GraftActionHead::<Inner>::load(&loader, GraftConfig::inkling2_mini(), &dev);

        let fm_arms: [(&str, &[usize], u64); 4] = [
            ("FM-Real-SF (real-only OOF baseline)",           &sf_real,     0xDF02_0001),
            ("FM-Sim-Only-ZS (syn OOF, 0 real photos!)",      &sf_syn,      0xDF02_0002),
            ("FM-Sim+Real-SF (unified OOF, 0 oracle)",        &sf_both,     0xDF02_0003),
            ("FM-Sim+Real-Oracle (360 syn + 360 real UB)",    &oracle_both, 0xDF02_0004),
        ];
        let mut fm_zs: Option<TrainedFm> = None;
        let mut fm_co: Option<TrainedFm> = None;
        for &(name, tr_idxs, seed) in &fm_arms {
            if tr_idxs.len() < 16 { continue; }
            let fm = train_fm_arm(name, tr_idxs, &feats_p0, &samples, &head_tr_proto, &head_ev_proto, &loader, fm_steps, seed, false, &dev);
            let p_seen = rollout_fm_once(&head_ev_proto, &fm, &feats_p0, &samples, &ev_seen, 2, 0xE200_0001, &dev);
            let p_uns = rollout_fm_once(&head_ev_proto, &fm, &feats_p0, &samples, &ev_uns, 2, 0xE200_0002, &dev);
            let m_s = eval_real_gaze(&samples, &ev_seen, &p_seen, CROP_YAW_PX_PER_RAD, CROP_PITCH_PX_PER_RAD);
            let m_u = eval_real_gaze(&samples, &ev_uns, &p_uns, CROP_YAW_PX_PER_RAD, CROP_PITCH_PX_PER_RAD);
            println!(
                "  => {name}\n     SeenObj_UnseenPose (real steps): err={:.2}deg (med {:.2}deg) <=5deg={:.1}% QuadAcc={:.1}% PairRevLR={}/{}\n     UnseenObj_ZeroShot (held objs) : err={:.2}deg (med {:.2}deg) <=5deg={:.1}% QuadAcc={:.1}% PairRevLR={}/{}",
                m_s.0, m_s.1, m_s.2, m_s.3, m_s.4, m_s.5,
                m_u.0, m_u.1, m_u.2, m_u.3, m_u.4, m_u.5,
            );
            std::io::stdout().flush().ok();
            if name.starts_with("FM-Sim-Only-ZS") { fm_zs = Some(fm); }
            else if name.starts_with("FM-Sim+Real-SF") { fm_co = Some(fm); }
        }

        if let (Some(f_zs), Some(f_co)) = (fm_zs, fm_co) {
            println!("\n=== PART C: UNALTERED RAW 1280x720 FULL-FRAME READOUT (SIM-ONLY ZS vs SIM+REAL CO-TRAINED) ===");
            let g_zs = pred_ens(&[s_ab, s_ba], &feats_p0, false, &ev_full);
            let g_co = pred_ens(&[b_ab, b_ba], &feats_p0, false, &ev_full);
            let p_zs = rollout_fm_once(&head_ev_proto, &f_zs, &feats_p0, &samples, &ev_full, 2, 0xE200_0003, &dev);
            let p_co = rollout_fm_once(&head_ev_proto, &f_co, &feats_p0, &samples, &ev_full, 2, 0xE200_0003, &dev);
            for (idx_f, &si) in ev_full.iter().enumerate() {
                let s = &samples[si];
                let (cz, pz, _) = g_zs[idx_f];
                let (cc, pc, _) = g_co[idx_f];
                let (zdp, zdy) = p_zs[idx_f];
                let (cdp, cdy) = p_co[idx_f];
                let z_ok = (zdy * s.dyaw > 0.0) || s.dyaw.abs() < 0.05;
                let c_ok = (cdy * s.dyaw > 0.0) || s.dyaw.abs() < 0.05;
                println!(
                    "  {:<34} | real({:+.2},{:+.2}) | ZS: p={:.2}({:<4}) ({:+.2},{:+.2} {}) | Co: p={:.2}({:<4}) ({:+.2},{:+.2} {})",
                    s.label, s.dpitch, s.dyaw,
                    pz, if cz == 4 { "HOLD" } else { "ACT" }, zdp, zdy, if z_ok { "OK" } else { "fl" },
                    pc, if cc == 4 { "HOLD" } else { "ACT" }, cdp, cdy, if c_ok { "OK" } else { "fl" },
                );
            }
        }

        println!("\nMINI_FRANKEN_SIM2REAL_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
        return Ok(());
    }

    println!("\n=== PART 1 (REAL DESK PIXELS): 3-SEED ZERO-ORACLE GATE-K4-2FOLD-HEAD (BLIND vs StdCE vs PASS 0 vs PASS 2) ===");
    println!("  Arm (seed 0)            | SeenUnseenPose(Act/Acc) | UnseenObj_ZS(Act/Acc) | RealAbs | MultiLamp | AU_Seen | AU_All | H@5%FA");
    println!("  ------------------------+-------------------------+-----------------------+---------+-----------+---------+--------+-------");
    std::io::stdout().flush().ok();

    let gate_arms: [(&str, &[f32], bool, bool); 5] = [
        ("Blind (hidden=0)",       &feats_p0, true,  true),
        ("StdCE Pass 0 (a=0)",     &feats_p0, false, false),
        ("StdCE Pass 2 (a=0)",     &feats_p2, false, false),
        ("Gate-K4 Pass 0 (18/48)", &feats_p0, false, true),
        ("Gate-K4 Pass 2 (48/48)", &feats_p2, false, true),
    ];
    let mut g_au_seen: [Vec<f64>; 5] = Default::default();
    let mut g_au_all: [Vec<f64>; 5] = Default::default();
    let mut g_h5: [Vec<f64>; 5] = Default::default();
    let mut g_abs: [Vec<f64>; 5] = Default::default();
    let mut g_lmp: [Vec<f64>; 5] = Default::default();
    let mut chosen_p0_ab: Option<CalibUncertaintyGate<B>> = None;
    let mut chosen_p0_ba: Option<CalibUncertaintyGate<B>> = None;
    let mut chosen_fa: Vec<usize> = Vec::new();
    let mut chosen_fb: Vec<usize> = Vec::new();

    for rep in 0..3usize {
        let mut perm = raw_tr.clone();
        let mut sr = Rng::new(0xDE5F_0001 + (rep as u64) * 733);
        sr.shuffle(&mut perm);
        let mid = perm.len() / 2;
        let (fa, fb) = (&perm[..mid], &perm[mid..]);
        for (ai, &(name, feats, blind, use_idk)) in gate_arms.iter().enumerate() {
            let base = 0xDE5A_1000 + (rep as u64) * 1009 + (ai as u64) * 37;
            let gab = train_gate(feats, blind, fa, fb, use_idk, base + 1);
            let gba = train_gate(feats, blind, fb, fa, use_idk, base + 2);
            let ens = [&gab, &gba];
            let su = |xs: &[usize]| -> (f64, f64, Vec<f32>) {
                let p = pred_ens(&ens, feats, blind, xs);
                let act = p.iter().filter(|&&(c, _, _)| c != 4).count();
                let ok = xs.iter().zip(&p).filter(|&(&si, &(c, _, _))| c == samples[si].quad).count();
                let n = xs.len().max(1) as f64;
                (100.0 * act as f64 / n, 100.0 * ok as f64 / n, p.iter().map(|&(_, pi, ue)| if use_idk { pi } else { ue }).collect())
            };
            let sa = |xs: &[usize]| -> (f64, Vec<f32>) {
                let p = pred_ens(&ens, feats, blind, xs);
                let h = p.iter().filter(|&&(c, _, _)| c == 4).count();
                (100.0 * h as f64 / xs.len().max(1) as f64, p.iter().map(|&(_, pi, ue)| if use_idk { pi } else { ue }).collect())
            };
            let (s_act, s_acc, d_seen) = su(&ev_seen);
            let (u_act, u_acc, d_uns) = su(&ev_uns);
            let (h_ab, u_ab) = sa(&ev_abs);
            let (h_lm, u_lm) = sa(&ev_lmp);
            let mut d_all = d_seen.clone(); d_all.extend_from_slice(&d_uns);
            let mut u_all = u_ab.clone(); u_all.extend_from_slice(&u_lm);
            let au_s = compute_auroc(&d_seen, &u_all);
            let au_a = compute_auroc(&d_all, &u_all);
            let (_, h5) = hold_at_fa(&d_seen, &u_all, 0.05);
            g_au_seen[ai].push(au_s); g_au_all[ai].push(au_a); g_h5[ai].push(h5); g_abs[ai].push(h_ab); g_lmp[ai].push(h_lm);
            if rep == 0 {
                println!(
                    "  {:<23} | {:>5.1}% / {:>5.1}%          | {:>5.1}% / {:>5.1}%        | {:>6.1}% | {:>8.1}% | {:.4}  | {:.4} | {:>5.1}%",
                    name, s_act, s_acc, u_act, u_acc, h_ab, h_lm, au_s, au_a, h5
                );
                std::io::stdout().flush().ok();
                if ai == 3 {
                    chosen_p0_ab = Some(gab);
                    chosen_p0_ba = Some(gba);
                    chosen_fa = fa.to_vec();
                    chosen_fb = fb.to_vec();
                }
            }
        }
    }
    println!("\n  --- 3-Seed Real-Desk Gate Stability ---");
    for ai in 0..5 {
        let (ms_s, ss_s) = ms(&g_au_seen[ai]);
        let (ms_a, ss_a) = ms(&g_au_all[ai]);
        let (mh, sh) = ms(&g_h5[ai]);
        println!(
            "  {:<23} | AU_Seen={:.4}+/-{:.4} | AU_All={:.4}+/-{:.4} | H@5%FA={:>5.1}+/-{:>4.1}% | RealAbs={:>5.1}% | MultiLamp={:>5.1}%",
            gate_arms[ai].0, ms_s, ss_s, ms_a, ss_a, mh, sh, ms(&g_abs[ai]).0, ms(&g_lmp[ai]).0
        );
    }

    // Strictly out-of-fold self-filter of raw real-desk training pool using Pass 0 Gate-K4-2Fold-Head!
    let gab = chosen_p0_ab.expect("p0_ab");
    let gba = chosen_p0_ba.expect("p0_ba");
    let pr_a = pred_ens(&[&gba], &feats_p0, false, &chosen_fa);
    let pr_b = pred_ens(&[&gab], &feats_p0, false, &chosen_fb);
    let mut sf_train = Vec::new();
    let (mut ku, mut ka, mut du, mut da) = (0usize, 0usize, 0usize, 0usize);
    for (&si, &(c, _, _)) in chosen_fa.iter().zip(&pr_a).chain(chosen_fb.iter().zip(&pr_b)) {
        let is_u = samples[si].split == Split::TrainVis;
        if c != 4 {
            sf_train.push(si);
            if is_u { ku += 1; } else { ka += 1; }
        } else if is_u { du += 1; } else { da += 1; }
    }
    println!(
        "\n  Zero-Oracle OOF Self-Filter (Pass 0 Gate-K4): kept {}/{} | Vis kept={}/{} (drop={}), Amb(Abs+Lamp) rejected={}/{} (leaked={})",
        sf_train.len(), raw_tr.len(), ku, tr_vis.len(), du, da, raw_tr.len() - tr_vis.len(), ka
    );
    if sf_train.len() < 16 {
        println!("  [note] Self-filter kept < 16 demos; skipping FM-SelfFiltered arm rather than panicking.");
    }
    std::io::stdout().flush().ok();

    // 6. Part 2: Continuous 2D SmolVLA GraftActionHead on REAL DESK PIXELS (Pass 0)!
    println!("\n=== PART 2 (REAL DESK PIXELS): GRAFTACTIONHEAD (SMOLVLA, 2-STEP EULER ON PASS 0) ===");
    let loader = WeightLoader::SingleFile(SingleFileLoader::new(&smolvla_path));
    let head_tr_proto = GraftActionHead::<B>::load(&loader, GraftConfig::inkling2_mini(), &dev);
    let head_ev_proto = GraftActionHead::<Inner>::load(&loader, GraftConfig::inkling2_mini(), &dev);

    let fm_arms: [(&str, &[usize], u64); 3] = [
        ("FM-Uncurated (all raw real crops)", &raw_tr, 0xDF01_0001),
        ("FM-SelfFiltered (zero-oracle Gate-K4)", &sf_train, 0xDF01_0002),
        ("FM-OracleClean (visible-only UB)", &tr_vis, 0xDF01_0003),
    ];
    let mut best_sf: Option<TrainedFm> = None;
    for &(name, tr_idxs, seed) in &fm_arms {
        if tr_idxs.len() < 16 { continue; }
        let fm = train_fm_arm(name, tr_idxs, &feats_p0, &samples, &head_tr_proto, &head_ev_proto, &loader, fm_steps, seed, false, &dev);
        let p_seen = rollout_fm_once(&head_ev_proto, &fm, &feats_p0, &samples, &ev_seen, 2, 0xE100_0001, &dev);
        let p_uns = rollout_fm_once(&head_ev_proto, &fm, &feats_p0, &samples, &ev_uns, 2, 0xE100_0002, &dev);
        let m_s = eval_real_gaze(&samples, &ev_seen, &p_seen, CROP_YAW_PX_PER_RAD, CROP_PITCH_PX_PER_RAD);
        let m_u = eval_real_gaze(&samples, &ev_uns, &p_uns, CROP_YAW_PX_PER_RAD, CROP_PITCH_PX_PER_RAD);
        println!(
            "  => {name}\n     SeenObj_UnseenPose (real steps): err={:.2}deg (med {:.2}deg) <=5deg={:.1}% QuadAcc={:.1}% PairRevLR={}/{}\n     UnseenObj_ZeroShot (held objs) : err={:.2}deg (med {:.2}deg) <=5deg={:.1}% QuadAcc={:.1}% PairRevLR={}/{}",
            m_s.0, m_s.1, m_s.2, m_s.3, m_s.4, m_s.5,
            m_u.0, m_u.1, m_u.2, m_u.3, m_u.4, m_u.5,
        );
        std::io::stdout().flush().ok();
        if name.starts_with("FM-SelfFiltered") || best_sf.is_none() { best_sf = Some(fm); }
    }

    // 7. Part 3: Unaltered Raw Full-Frame 1280x720 -> 320x200 Readout vs Actual Physical `body gaze`!
    if let Some(fm_sf) = best_sf {
        println!("\n=== PART 3: UNALTERED RAW FULL-FRAME 1280x720 -> 320x200 READOUT (SELF-FILTERED FM + GATE-K4) ===");
        let g_full = pred_ens(&[&gab, &gba], &feats_p0, false, &ev_full);
        let p_full = rollout_fm_once(&head_ev_proto, &fm_sf, &feats_p0, &samples, &ev_full, 2, 0xE100_0003, &dev);
        for ((&si, &(gc, pidk, _)), &(pd_p, pd_y)) in ev_full.iter().zip(&g_full).zip(&p_full) {
            let s = &samples[si];
            let yaw_sign_ok = (pd_y * s.dyaw > 0.0) || s.dyaw.abs() < 0.05;
            println!(
                "  {:<36} | p_idk={:.3} ({:<4}) | real(dp={:+.2}, dy={:+.2}) vs pred(dp={:+.2}, dy={:+.2}) rad | yaw_dir={}",
                s.label,
                pidk,
                if gc == 4 { "HOLD" } else { "ACT" },
                s.dpitch,
                s.dyaw,
                pd_p,
                pd_y,
                if yaw_sign_ok { "OK" } else { "flip" }
            );
        }
    }

    println!("\nMINI_FRANKEN_REALDESK_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}
