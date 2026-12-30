//! Zero-Burn live closed-loop Mistral 5 Nano early-layer attention-to-gaze reflex.
//!
//! Bridges sparse `body intent` instructions (from a running Erlkonig owner via
//! `--intent-erlkonig-url`, a read-only `--intent-pile`, or a fixed `--intent`)
//! with Soma's live `/camera/stream` + `/state` and ordered `GotoBasis`-stamped
//! `POST /motion/goto`:
//!   - Runs frozen Mistral 5 Nano early prefix `0..=max_slot` + 2D-RoPE Pixtral ViT
//!     via `mary::models::nano::cuda` (zero Burn, zero Mini weights, zero sampled tokens).
//!   - Optional exposure-invariant Pixtral ViT `NoveltyGate` (`--novelty-max-cos`,
//!     `--novelty-max-hold-ticks`) skips the LLM prefix+suffix pass on static scenes
//!     while preserving pre-filter torque-off invalidation (`precheck_tick`).
//!   - Localizes open-vocabulary cues using unnormalized full-causal MQA patch maps
//!     over specialist heads (`NANO_GAZE_LOC_HEADS_S30` by default) and gates absent
//!     targets via unnormalized causal image-patch mass (`--attn-min-mass` on the
//!     localization cluster and/or `--presence-min-mass` on `*21_h14`).
//!
//! No camera frames or embeddings are archived; only optional scalar JSONL trace lines emit.

#[path = "frankenmodel_reflex/control.rs"]
mod control;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use control::{
    ActiveIntent, IntentSource, IntentWatcher, Lens, NoveltyCheck, NoveltyGate, OwnerIntentWatcher, Pose, TickPrecheck,
    apply_delta_clamped, classify_intent, classify_literal_intent, is_visually_settled,
    precheck_tick, ray_to_head_delta, split_attention_cue, tai_ns_from_unix_s,
};
use half::bf16;
use mary::models::nano::cuda::attn_probe::{
    NANO_GAZE_LOC_HEADS_S30, NANO_GAZE_PRESENCE_HEAD_S21, NanoSparseAttentionMap, box3x3_mass,
    centroid3x3_uv, mean_head_cluster, top_k_mass,
};
use mary::models::nano::cuda::{
    BoundedDevicePool, CudaDevice, DeviceModel, Loader,
};
use mary::models::nano::visual_memory::NANO_VISUAL_HIDDEN as HIDDEN;
use mary::models::nano::Nano;
const PATCH_SIZE: usize = 14;
const SPATIAL_MERGE: usize = 2;
use serde::Deserialize;
use soma_client::camera::{CameraDecoder, CameraRecord};
use soma_client::motion::{GotoBasis, Rejection};
use std::collections::VecDeque;
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PIXTRAL_TILE_PX: usize = PATCH_SIZE * SPATIAL_MERGE; // 28 px per visual token
const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

const TOK_BOS: u32 = 1;
const TOK_BEGIN_INST: u32 = 3;
const TOK_END_INST: u32 = 4;

#[derive(Parser)]
struct Args {
    /// Read-only path to the Mistral 5 Nano `model.pile`.
    #[arg(long)]
    nano_pile: PathBuf,
    /// Maximum physical Nano slot to upload (`21` or `30`; default `30`).
    #[arg(long, default_value_t = 30)]
    max_slot: usize,
    /// CUDA bounded device pool cap in GiB (default `30`).
    #[arg(long, default_value_t = 30)]
    pool_gib: u64,
    /// Resized frame width (must be a positive multiple of 28; default `392` -> 14 patch cols).
    #[arg(long, default_value_t = 392)]
    attn_width: usize,
    /// Resized frame height (must be a positive multiple of 28; default `224` -> 8 patch rows).
    #[arg(long, default_value_t = 224)]
    attn_height: usize,
    /// Optional minimum unnormalized causal image-patch mass on the localization MQA cluster.
    /// Below this threshold, enters zero-motion `HOLD_ATTN` and sends zero gotos.
    #[arg(long)]
    attn_min_mass: Option<f32>,
    /// Optional minimum `3x3` peak box mass on the localization MQA cluster.
    /// Below this threshold, enters zero-motion `HOLD_ATTN` and sends zero gotos.
    #[arg(long)]
    attn_min_box3: Option<f32>,
    /// Optional minimum top-9 patch mass (`top_k_mass(map, 9)`) on the localization MQA cluster.
    /// Border-invariant concentration gate calibrated via 8-view LOVO to reject real-room absent
    /// scenes where total image mass stays ~0.50 diffused across background patches.
    #[arg(long)]
    attn_min_top9: Option<f32>,
    /// Optional minimum unnormalized causal image-patch mass on the `*21_h14` presence head.
    /// Below this threshold, enters zero-motion `HOLD_ATTN` and sends zero gotos.
    #[arg(long)]
    presence_min_mass: Option<f32>,
    /// Optional exposure-invariant Pixtral ViT cosine-distance novelty threshold (e.g. `0.25`).
    /// When settled and max patch cosine distance < threshold, skips the LLM pass (`HOLD_STATIC`).
    #[arg(long)]
    novelty_max_cos: Option<f32>,
    /// Angular settle tolerance (degrees) for entering ViT novelty hold (default `4.0`).
    #[arg(long, default_value_t = 4.0)]
    novelty_settle_deg: f64,
    /// Maximum consecutive `HOLD_STATIC` ticks before forcing one periodic LLM recheck without
    /// overwriting the settled anchor (`0` = unbounded; default `10`).
    #[arg(long, default_value_t = 10)]
    novelty_max_hold_ticks: u32,
    /// Linear-FOV horizontal fallback (degrees) when Soma serves no `/camera/calibration`.
    #[arg(long, default_value_t = 75.0)]
    horizontal_fov: f64,
    /// Linear-FOV vertical fallback (degrees) when Soma serves no `/camera/calibration`.
    #[arg(long, default_value_t = 46.0)]
    vertical_fov: f64,
    /// Ignore Soma's `/camera/calibration` and use `--horizontal-fov`/`--vertical-fov` directly.
    #[arg(long)]
    ignore_calibration: bool,
    /// Explicit Soma origin (`http://host:port`). No default robot, proxies, or redirects.
    #[arg(long)]
    soma: String,
    /// Fixed literal instruction (mutually exclusive with `--intent-pile` / `--intent-erlkonig-url`).
    #[arg(long)]
    intent: Option<String>,
    /// Pile containing `KIND_INTENT` records written by `body intent set`.
    #[arg(long)]
    intent_pile: Option<PathBuf>,
    /// Body collection handle (`blake3:<64hex>`) inside `--intent-pile`.
    #[arg(
        long,
        default_value = "blake3:7e4125dea3f76494d05dc3df7b99a8c060a1ed6bf46967272984059e585a6a80"
    )]
    body_collection: String,
    /// Poll `body_intent_get` through a running Erlkonig owner URL instead of opening a `.pile`.
    #[arg(long)]
    intent_erlkonig_url: Option<String>,
    /// Data directory passed to `erlkonig call` with `--intent-erlkonig-url`.
    #[arg(long)]
    intent_erlkonig_data_dir: Option<PathBuf>,
    /// Workspace passed to `erlkonig call` with `--intent-erlkonig-url`.
    #[arg(long, default_value = "private")]
    intent_erlkonig_workspace: String,
    /// Binary path for `erlkonig` with `--intent-erlkonig-url`.
    #[arg(long, default_value = "erlkonig")]
    intent_erlkonig_bin: PathBuf,
    /// Minimum interval between intent polls (ms).
    #[arg(long, default_value_t = 500)]
    intent_poll_ms: u64,
    /// Intent expiry TTL (seconds; default `600`).
    #[arg(long, default_value_t = 600.0)]
    intent_ttl_s: f64,
    /// Target loop rate in Hz (default `10.0`).
    #[arg(long, default_value_t = 10.0)]
    hz: f64,
    /// Proportional step gain (default `0.7`).
    #[arg(long, default_value_t = 0.7)]
    kp: f64,
    /// Maximum head step per tick in degrees (default `15.0`).
    #[arg(long, default_value_t = 15.0)]
    max_step_deg: f64,
    /// Maximum absolute yaw in degrees (default `35.0`).
    #[arg(long, default_value_t = 35.0)]
    yaw_limit_deg: f64,
    /// Maximum downward/symmetric pitch in degrees (default `20.0`).
    #[arg(long, default_value_t = 20.0)]
    pitch_limit_deg: f64,
    /// Maximum upward pitch in degrees (default `12.0`).
    #[arg(long, default_value_t = 12.0)]
    pitch_up_limit_deg: f64,
    /// Maximum camera frame age in seconds before dropping as stale (default `0.5`).
    #[arg(long, default_value_t = 0.5)]
    max_frame_age: f64,
    /// Optional run duration in seconds.
    #[arg(long)]
    seconds: Option<f64>,
    /// Compute commands and emit trace without sending `POST /motion/goto`.
    #[arg(long)]
    dry_run: bool,
    /// Emit per-tick JSONL trace lines to stdout.
    #[arg(long)]
    trace: bool,
}

#[derive(Clone, Deserialize)]
struct State {
    head_pose: Pose,
    joints: Joints,
    torque: bool,
}

#[derive(Clone, Deserialize)]
struct Joints {
    t: f64,
    body_yaw: f64,
    antennas: [f64; 2],
}

#[derive(Default)]
struct Sensors {
    frame: Option<CameraRecord>,
    poses: VecDeque<(f64, State)>,
    error: Option<String>,
}

impl Sensors {
    fn pose_at(&self, t: f64) -> Option<Pose> {
        let mut best: Option<(f64, Pose)> = None;
        for (pt, st) in &self.poses {
            let d = (pt - t).abs();
            if d <= 0.1 && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, st.head_pose));
            }
        }
        best.map(|(_, p)| p)
    }
}

fn now_unix_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn http_client(timeout: Option<Duration>) -> Result<reqwest::blocking::Client> {
    let mut b = reqwest::blocking::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none());
    if let Some(t) = timeout {
        b = b.timeout(t);
    }
    Ok(b.build()?)
}

fn emit(a: &Args, v: serde_json::Value) {
    if a.trace {
        println!("{v}");
    }
}

fn fetch_lens(a: &Args, base: &str) -> Result<Lens> {
    if a.ignore_calibration {
        return Ok(Lens::Linear([a.horizontal_fov.to_radians(), a.vertical_fov.to_radians()]));
    }
    let resp = http_client(Some(Duration::from_secs(2)))?
        .get(format!("{base}/camera/calibration"))
        .send()?;
    if resp.status().is_success() {
        let cal: soma_client::camera_model::CameraCalibration =
            serde_json::from_slice(&resp.bytes()?)?;
        return Ok(Lens::Calibrated(cal));
    }
    Ok(Lens::Linear([a.horizontal_fov.to_radians(), a.vertical_fov.to_radians()]))
}

fn resize_rgb_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 3];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for dy in 0..dh {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for dx in 0..dw {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let o = (dy * dw + dx) * 3;
            for c in 0..3 {
                let p00 = src[(y0 * sw + x0) * 3 + c] as f32;
                let p10 = src[(y0 * sw + x1) * 3 + c] as f32;
                let p01 = src[(y1 * sw + x0) * 3 + c] as f32;
                let p11 = src[(y1 * sw + x1) * 3 + c] as f32;
                let top = p00 * (1.0 - wx) + p10 * wx;
                let bot = p01 * (1.0 - wx) + p11 * wx;
                dst[o + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

/// Validate Pixtral frame dimensions and encode RGB8 pixels into BF16 `[py, px, c, dy, dx]`.
fn encode_rgb_to_pixtral(rgb: &[u8], w: usize, h: usize) -> Result<(Vec<u16>, usize, usize, usize, usize)> {
    ensure!(
        w > 0 && h > 0 && w % PIXTRAL_TILE_PX == 0 && h % PIXTRAL_TILE_PX == 0,
        "Pixtral dimensions {w}x{h} must be positive multiples of {PIXTRAL_TILE_PX}"
    );
    ensure!(
        rgb.len() == w * h * 3,
        "RGB buffer len {} != {}*{}*3",
        rgb.len(),
        w,
        h
    );
    let pw = w / PATCH_SIZE;
    let ph = h / PATCH_SIZE;
    let gw = pw / SPATIAL_MERGE;
    let gh = ph / SPATIAL_MERGE;
    let mut patches = Vec::with_capacity(ph * pw * 3 * PATCH_SIZE * PATCH_SIZE);
    for py in 0..ph {
        for px in 0..pw {
            for c in 0..3 {
                let mean = CLIP_MEAN[c];
                let inv_std = 1.0 / CLIP_STD[c];
                for dy in 0..PATCH_SIZE {
                    let y = py * PATCH_SIZE + dy;
                    for dx in 0..PATCH_SIZE {
                        let x = px * PATCH_SIZE + dx;
                        let v = rgb[(y * w + x) * 3 + c] as f32 / 255.0;
                        patches.push(bf16::from_f32((v - mean) * inv_std).to_bits());
                    }
                }
            }
        }
    }
    Ok((patches, pw, ph, gh, gw))
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct NanoGazeReadout {
    u: f32,
    v: f32,
    loc_img_mass: f32,
    loc_box3_mass: f32,
    loc_top9_mass: f32,
    presence_img_mass: Option<f32>,
    should_hold: bool,
}

/// Evaluate specialist localization heads (`loc_heads`) and optional presence head
/// (`presence_heads`) on `maps` for `query_idx`, applying unnormalized causal mass
/// and spatial concentration (`box3`, `top9`) gates.
fn evaluate_nano_gaze(
    maps: &[NanoSparseAttentionMap],
    loc_heads: &[(usize, usize)],
    presence_heads: Option<&[(usize, usize)]>,
    query_idx: usize,
    attn_min_mass: Option<f32>,
    attn_min_box3: Option<f32>,
    attn_min_top9: Option<f32>,
    presence_min_mass: Option<f32>,
) -> Result<NanoGazeReadout> {
    let (loc_map, loc_img_mass) = mean_head_cluster(maps, loc_heads, query_idx)?;
    let gh = maps[0].gh;
    let gw = maps[0].gw;
    let (u, v) = centroid3x3_uv(&loc_map, gh, gw);
    let loc_box3_mass = box3x3_mass(&loc_map, gh, gw);
    let loc_top9_mass = top_k_mass(&loc_map, 9);
    let presence_img_mass = match presence_heads {
        Some(ph) => Some(mean_head_cluster(maps, ph, query_idx)?.1),
        None => None,
    };
    let fail_loc = attn_min_mass.is_some_and(|thr| !loc_img_mass.is_finite() || loc_img_mass < thr);
    let fail_box3 = attn_min_box3.is_some_and(|thr| !loc_box3_mass.is_finite() || loc_box3_mass < thr);
    let fail_top9 = attn_min_top9.is_some_and(|thr| !loc_top9_mass.is_finite() || loc_top9_mass < thr);
    let fail_pres = presence_min_mass.is_some_and(|thr| {
        presence_img_mass.is_none_or(|m| !m.is_finite() || m < thr)
    });
    Ok(NanoGazeReadout {
        u,
        v,
        loc_img_mass,
        loc_box3_mass,
        loc_top9_mass,
        presence_img_mass,
        should_hold: fail_loc || fail_box3 || fail_top9 || fail_pres,
    })
}

fn build_nano_cue_suffix(model: &DeviceModel, cue_text: &str) -> Result<(Vec<u32>, std::ops::Range<usize>)> {
    let (p_txt, n_txt, s_txt) = split_attention_cue(cue_text);
    let p_str = format!("\n{p_txt}");
    let pn_str = format!("\n{p_txt}{n_txt}");
    let full_str = format!("\n{p_txt}{n_txt}{s_txt}");
    let p_ids = model.tokenizer.encode(&p_str, false);
    let pn_ids = model.tokenizer.encode(&pn_str, false);
    let mut full_ids = model.tokenizer.encode(&full_str, false);
    let ns = p_ids.len().min(pn_ids.len());
    let ne = pn_ids.len().max(ns + 1).min(full_ids.len());
    full_ids.push(TOK_END_INST);
    Ok((full_ids, ns..ne))
}

fn default_loc_heads(max_slot: usize) -> Result<&'static [(usize, usize)]> {
    const S21_LOC_HEADS: &[(usize, usize)] = &[(21, 15), (21, 10), (21, 8), (21, 3)];
    if max_slot >= 30 {
        Ok(NANO_GAZE_LOC_HEADS_S30)
    } else if max_slot >= 21 {
        Ok(S21_LOC_HEADS)
    } else {
        anyhow::bail!("--max-slot must be >= 21 for semantic Nano gaze pointing (got {max_slot})")
    }
}

fn main() -> Result<()> {
    let a = Args::parse();
    ensure!(
        a.attn_width > 0
            && a.attn_height > 0
            && a.attn_width % PIXTRAL_TILE_PX == 0
            && a.attn_height % PIXTRAL_TILE_PX == 0,
        "--attn-width ({}) and --attn-height ({}) must be positive multiples of {PIXTRAL_TILE_PX}",
        a.attn_width,
        a.attn_height
    );
    ensure!(
        a.horizontal_fov > 0.0 && a.horizontal_fov < 180.0 && a.vertical_fov > 0.0 && a.vertical_fov < 180.0,
        "horizontal/vertical FOV out of range"
    );
    ensure!(a.hz > 0.0 && a.hz.is_finite(), "--hz must be positive and finite");
    ensure!(
        a.intent.is_some() as u8
            + a.intent_pile.is_some() as u8
            + a.intent_erlkonig_url.is_some() as u8
            == 1,
        "specify exactly one of --intent, --intent-pile, or --intent-erlkonig-url"
    );
    let loc_heads = default_loc_heads(a.max_slot)?;
    let presence_heads = (a.max_slot >= 21).then_some(NANO_GAZE_PRESENCE_HEAD_S21);

    let _pool = BoundedDevicePool::install(
        NonZeroU64::new(a.pool_gib << 30).context("--pool-gib must be > 0")?,
    )
    .map_err(|e| anyhow::anyhow!("BoundedDevicePool::install: {e}"))?;

    let base = a.soma.trim_end_matches('/').to_owned();
    let lens = fetch_lens(&a, &base)?;

    let mut intent_watcher = if let Some(ref url) = a.intent_erlkonig_url {
        let dir = a
            .intent_erlkonig_data_dir
            .clone()
            .context("--intent-erlkonig-url requires --intent-erlkonig-data-dir")?;
        Some(IntentSource::Owner(OwnerIntentWatcher::spawn(
            a.intent_erlkonig_bin.clone(),
            url.clone(),
            dir,
            a.intent_erlkonig_workspace.clone(),
            Duration::from_millis(a.intent_poll_ms),
        )))
    } else if let Some(ref pile_path) = a.intent_pile {
        let body_col = mary::model_collection::parse_collection_handle(&a.body_collection)?;
        Some(IntentSource::Pile(IntentWatcher::new(pile_path.clone(), body_col)))
    } else {
        None
    };

    let mut novelty = a
        .novelty_max_cos
        .map(|thr| {
            let cap = (a.novelty_max_hold_ticks > 0).then_some(a.novelty_max_hold_ticks);
            NoveltyGate::new(thr, a.novelty_settle_deg, cap)
        })
        .transpose()?;

    eprintln!(
        "nano_gaze_reflex loading Mistral 5 Nano prefix 0..={} + Pixtral ViT from {}...",
        a.max_slot,
        a.nano_pile.display()
    );
    let store = mary::persist::read_model_pile_snapshot_read_only(&a.nano_pile)
        .with_context(|| format!("open Nano pile {}", a.nano_pile.display()))?;
    let snap = mary::model_collection::snapshot_model_collection_in(&store)?;
    let root = mary::selection::select_model_root(
        snap.facts(),
        snap.store(),
        mary::selection::ModelSelector::Only,
    )?;
    let source = Nano::from_snapshot(&snap, root)?;
    let loader = Loader::new(CudaDevice::new(0))?;
    let (model, timing) = loader.upload_prefix_with_vision_timed(source, a.max_slot)?;
    eprintln!(
        "nano_gaze_reflex ready ({:.2}s load, {}x{}, max_slot={}, min_mass={:?}, min_box3={:?}, min_top9={:?}, presence_min_mass={:?}, novelty_max_cos={:?}, novelty_max_hold_ticks={:?}, dry_run={})",
        (timing.dense_upload_s + timing.expert_upload_s),
        a.attn_width,
        a.attn_height,
        a.max_slot,
        a.attn_min_mass,
        a.attn_min_box3,
        a.attn_min_top9,
        a.presence_min_mass,
        a.novelty_max_cos,
        novelty.as_ref().and_then(|ng| ng.max_hold_ticks()),
        a.dry_run
    );

    // 1. Connect Soma camera stream + state poller (identical safety contract to frankenmodel_reflex)
    let shared = Arc::new(Mutex::new(Sensors::default()));
    let stop = Arc::new(AtomicBool::new(false));
    let camera = {
        let shared = shared.clone();
        let base = base.clone();
        thread::spawn(move || {
            let res = (|| -> Result<()> {
                let response = http_client(None)?
                    .get(format!("{base}/camera/stream"))
                    .send()?
                    .error_for_status()?;
                let epoch = response
                    .headers()
                    .get(soma_client::camera::EPOCH_HEADER)
                    .context("camera epoch missing")?
                    .to_str()?
                    .parse()?;
                let mut decoder = CameraDecoder::expecting_epoch(response, epoch);
                while let Some((frame, _)) = decoder.next_record()? {
                    shared.lock().unwrap().frame = Some(frame);
                }
                anyhow::bail!("camera stream ended");
            })();
            if let Err(e) = res {
                shared.lock().unwrap().error = Some(format!("{e:#}"));
            }
        })
    };
    let state_reader = {
        let shared = shared.clone();
        let base = base.clone();
        let stop = stop.clone();
        thread::spawn(move || {
            let res = (|| -> Result<()> {
                let client = http_client(Some(Duration::from_secs(1)))?;
                while !stop.load(Ordering::Relaxed) {
                    let begin = Instant::now();
                    let t = now_unix_s();
                    let state: State = serde_json::from_slice(
                        &client
                            .get(format!("{base}/state"))
                            .send()?
                            .error_for_status()?
                            .bytes()?,
                    )?;
                    ensure!(
                        state.head_pose.iter().flatten().all(|v| v.is_finite())
                            && state.joints.t.is_finite()
                            && state.joints.body_yaw.is_finite()
                            && state.joints.antennas.iter().all(|v| v.is_finite()),
                        "nonfinite body state"
                    );
                    let end = now_unix_s();
                    ensure!(end >= t, "wall clock stepped backwards around state read");
                    if end - t >= 0.1 {
                        continue;
                    }
                    let mut data = shared.lock().unwrap();
                    let measured = state.joints.t;
                    ensure!(
                        data.poses.back().is_none_or(|p| measured >= p.0),
                        "body measurement clock stepped backwards"
                    );
                    if data.poses.back().is_none_or(|p| measured > p.0) {
                        data.poses.push_back((measured, state));
                    }
                    while data.poses.len() > 256 {
                        data.poses.pop_front();
                    }
                    drop(data);
                    thread::sleep(Duration::from_millis(10).saturating_sub(begin.elapsed()));
                }
                Ok(())
            })();
            if let Err(e) = res {
                shared.lock().unwrap().error = Some(format!("{e:#}"));
            }
        })
    };

    // Wait briefly for first frame + pose, then warm up ViT + prefix + suffix before control loop
    let wait_start = Instant::now();
    let first_frame = loop {
        {
            let data = shared.lock().unwrap();
            if let Some(e) = &data.error {
                anyhow::bail!("{e}");
            }
            if let (Some(f), Some(_)) = (&data.frame, data.poses.back()) {
                break f.clone();
            }
        }
        ensure!(
            wait_start.elapsed() < Duration::from_secs(15),
            "timed out waiting for Soma camera/state"
        );
        thread::sleep(Duration::from_millis(20));
    };

    let prefix_ids = vec![TOK_BOS, TOK_BEGIN_INST];
    {
        let rgb_full = image::load_from_memory_with_format(&first_frame.jpeg, image::ImageFormat::Jpeg)?
            .to_rgb8();
        let rgb = resize_rgb_bilinear(
            rgb_full.as_raw(),
            rgb_full.width() as usize,
            rgb_full.height() as usize,
            a.attn_width,
            a.attn_height,
        );
        let (patches, pw, ph, gh, gw) = encode_rgb_to_pixtral(&rgb, a.attn_width, a.attn_height)?;
        let (w_ids, w_qr) = build_nano_cue_suffix(&model, "Look at the target.")?;
        for _ in 0..2 {
            let feats = model.project_image_patches(&patches, pw, ph)?;
            let _ = model.probe_image_attention_prefix(
                &prefix_ids,
                &feats,
                gh,
                gw,
                &w_ids,
                std::slice::from_ref(&w_qr),
                a.max_slot,
            )?;
        }
    }

    let http = http_client(Some(Duration::from_secs(2)))?;
    let mut requests: Vec<thread::JoinHandle<Result<()>>> = Vec::new();
    let start = Instant::now();
    let period = Duration::from_secs_f64(1.0 / a.hz);
    let mut next = Instant::now();
    let poll_interval = Duration::from_millis(a.intent_poll_ms);
    let mut last_intent_poll = Instant::now() - poll_interval;
    let mut last_intent_key: Option<String> = None;
    let mut cached_cue: Option<(String, Vec<u32>, std::ops::Range<usize>)> = None;
    let mut consumed = None;
    let mut last_sent: Option<u64> = None;
    let mut act_ticks = 0u64;
    let mut hold_attn_ticks = 0u64;
    let mut hold_static_ticks = 0u64;
    let mut hold_intent_ticks = 0u64;
    let mut hold_torque_ticks = 0u64;
    let mut commands = 0u64;

    loop {
        if a.seconds.is_some_and(|s| start.elapsed().as_secs_f64() >= s) {
            break;
        }
        thread::sleep(next.saturating_duration_since(Instant::now()));
        next += period;
        if next < Instant::now() {
            next = Instant::now() + period;
        }
        for i in (0..requests.len()).rev() {
            if requests[i].is_finished() {
                requests
                    .swap_remove(i)
                    .join()
                    .map_err(|_| anyhow::anyhow!("goto thread panicked"))??;
            }
        }

        let active_intent = if let Some(ref mut watcher) = intent_watcher {
            let due = last_intent_poll.elapsed() >= poll_interval;
            if due {
                last_intent_poll = Instant::now();
            }
            let (rec, _polls, _errs) = watcher.poll_snapshot(due)?;
            classify_intent(rec.as_ref(), tai_ns_from_unix_s(now_unix_s()), Some(a.intent_ttl_s))
        } else {
            classify_literal_intent(a.intent.as_deref().unwrap_or(""))
        };

        let intent_key = match &active_intent {
            ActiveIntent::Active { text, .. } => format!("Active({text})"),
            ActiveIntent::Hold(control::HoldReason::NoIntent) => "Hold(NoIntent)".to_string(),
            ActiveIntent::Hold(control::HoldReason::Expired { .. }) => "Hold(Expired)".to_string(),
            ActiveIntent::Hold(control::HoldReason::RestCommand(w)) => format!("Hold(Rest:{w})"),
        };
        if last_intent_key.as_ref() != Some(&intent_key) {
            emit(
                &a,
                serde_json::json!({
                    "event": "intent",
                    "t_s": start.elapsed().as_secs_f64(),
                    "state": intent_key,
                }),
            );
            last_intent_key = Some(intent_key);
        }

        let cue_text = match active_intent {
            ActiveIntent::Active { text, .. } => text,
            ActiveIntent::Hold(reason) => {
                if let Some(ng) = novelty.as_mut() {
                    ng.invalidate();
                }
                hold_intent_ticks += 1;
                emit(
                    &a,
                    serde_json::json!({
                        "event": "tick",
                        "t_s": start.elapsed().as_secs_f64(),
                        "mode": "HOLD_INTENT",
                        "reason": format!("{reason:?}")
                    }),
                );
                continue;
            }
        };

        let (frame, pose, current) = {
            let data = shared.lock().unwrap();
            if let Some(e) = &data.error {
                anyhow::bail!("{e}");
            }
            let frame = data.frame.clone().context("no frame")?;
            let pose = data.pose_at(frame.header.capture_unix_ns as f64 * 1e-9);
            let current = data.poses.back().context("no state")?.clone();
            (frame, pose, current)
        };
        let stamp = (frame.header.epoch, frame.header.seq);
        let now = now_unix_s();
        let age = now - frame.header.capture_unix_ns as f64 * 1e-9;
        let state_fresh = now - current.0 <= 0.1;
        match precheck_tick(
            (0.0..=a.max_frame_age).contains(&age),
            state_fresh,
            pose.is_some(),
            current.1.torque,
            a.dry_run,
            stamp,
            &mut consumed,
            novelty.as_mut(),
        ) {
            TickPrecheck::Stale => {
                emit(
                    &a,
                    serde_json::json!({
                        "event": "stale",
                        "seq": stamp.1,
                        "frame_age_ms": age * 1000.0
                    }),
                );
                continue;
            }
            TickPrecheck::Duplicate => continue,
            TickPrecheck::TorqueOff => {
                hold_torque_ticks += 1;
                emit(
                    &a,
                    serde_json::json!({
                        "event": "tick",
                        "t_s": start.elapsed().as_secs_f64(),
                        "seq": stamp.1,
                        "mode": "HOLD_TORQUE_OFF",
                        "torque": false,
                        "cue": cue_text
                    }),
                );
                continue;
            }
            TickPrecheck::Proceed => {}
        }

        let t_decode = Instant::now();
        let rgb_full = image::load_from_memory_with_format(&frame.jpeg, image::ImageFormat::Jpeg)?
            .to_rgb8();
        ensure!(
            rgb_full.dimensions() == (frame.header.width, frame.header.height),
            "camera header/image dimensions differ"
        );
        let rgb = resize_rgb_bilinear(
            rgb_full.as_raw(),
            rgb_full.width() as usize,
            rgb_full.height() as usize,
            a.attn_width,
            a.attn_height,
        );
        let (patches, pw, ph, gh, gw) = encode_rgb_to_pixtral(&rgb, a.attn_width, a.attn_height)?;
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        let t_vit = Instant::now();
        let img_feats_gpu = model.project_image_patches(&patches, pw, ph)?;
        let host_feats = if novelty.is_some() {
            Some(model.download_image_features_f32(&img_feats_gpu, gh * gw)?)
        } else {
            None
        };
        let vit_ms = t_vit.elapsed().as_secs_f64() * 1000.0;

        let mut periodic_recheck = false;
        if let (Some(ng), Some(feats)) = (novelty.as_mut(), host_feats.as_ref()) {
            match ng.check(feats, (gh, gw), HIDDEN, frame.header.epoch, &cue_text)? {
                NoveltyCheck::HoldStatic {
                    mean_cos_dist,
                    max_cos_dist,
                } => {
                    hold_static_ticks += 1;
                    emit(
                        &a,
                        serde_json::json!({
                            "event": "tick",
                            "t_s": start.elapsed().as_secs_f64(),
                            "seq": stamp.1,
                            "mode": "HOLD_STATIC",
                            "mean_cos_dist": mean_cos_dist,
                            "max_cos_dist": max_cos_dist,
                            "decode_ms": decode_ms,
                            "vit_ms": vit_ms,
                            "llm_ms": 0.0,
                            "cue": cue_text
                        }),
                    );
                    continue;
                }
                NoveltyCheck::RunPass0 {
                    reason: "hold_expired",
                    ..
                } => {
                    periodic_recheck = true;
                }
                NoveltyCheck::RunPass0 { .. } => {}
            }
        }

        let (cue_ids, cue_qr) = match &cached_cue {
            Some((prev, ids, qr)) if prev == &cue_text => (ids.clone(), qr.clone()),
            _ => {
                let (ids, qr) = build_nano_cue_suffix(&model, &cue_text)?;
                cached_cue = Some((cue_text.clone(), ids.clone(), qr.clone()));
                (ids, qr)
            }
        };

        let t_llm = Instant::now();
        let maps = model.probe_image_attention_prefix(
            &prefix_ids,
            &img_feats_gpu,
            gh,
            gw,
            &cue_ids,
            std::slice::from_ref(&cue_qr),
            a.max_slot,
        )?;
        let readout = evaluate_nano_gaze(
            &maps,
            loc_heads,
            presence_heads,
            0,
            a.attn_min_mass,
            a.attn_min_box3,
            a.attn_min_top9,
            a.presence_min_mass,
        )?;
        let llm_ms = t_llm.elapsed().as_secs_f64() * 1000.0;

        if readout.should_hold {
            if let (Some(ng), Some(feats)) = (novelty.as_mut(), host_feats) {
                ng.record_pass0(
                    feats,
                    (gh, gw),
                    HIDDEN,
                    frame.header.epoch,
                    &cue_text,
                    true,
                    periodic_recheck,
                );
            }
            hold_attn_ticks += 1;
            emit(
                &a,
                serde_json::json!({
                    "event": "tick",
                    "t_s": start.elapsed().as_secs_f64(),
                    "seq": stamp.1,
                    "mode": "HOLD_ATTN",
                    "loc_mass": readout.loc_img_mass,
                    "loc_box3": readout.loc_box3_mass,
                    "loc_top9": readout.loc_top9_mass,
                    "presence_mass": readout.presence_img_mass,
                    "u": readout.u,
                    "v": readout.v,
                    "decode_ms": decode_ms,
                    "vit_ms": vit_ms,
                    "llm_ms": llm_ms,
                    "cue": cue_text
                }),
            );
            continue;
        }

        let cap_pose = pose.unwrap();
        let xy = [
            readout.u as f64 * frame.header.width as f64,
            readout.v as f64 * frame.header.height as f64,
        ];
        let Some(ray) = lens.head_ray(xy, [frame.header.width, frame.header.height])? else {
            if let (Some(ng), Some(feats)) = (novelty.as_mut(), host_feats) {
                ng.record_pass0(
                    feats,
                    (gh, gw),
                    HIDDEN,
                    frame.header.epoch,
                    &cue_text,
                    true,
                    periodic_recheck,
                );
            }
            hold_attn_ticks += 1;
            continue;
        };
        let (dpitch, dyaw) = ray_to_head_delta(ray)?;
        if let (Some(ng), Some(feats)) = (novelty.as_mut(), host_feats) {
            let stale_now = now_unix_s() - frame.header.capture_unix_ns as f64 * 1e-9
                > a.max_frame_age
                || last_sent.is_some_and(|sent| frame.header.capture_mono_ns <= sent);
            let settled = is_visually_settled(
                dpitch,
                dyaw,
                &cap_pose,
                &current.1.head_pose,
                ng.settle_deg(),
                stale_now,
            );
            ng.record_pass0(
                feats,
                (gh, gw),
                HIDDEN,
                frame.header.epoch,
                &cue_text,
                settled,
                periodic_recheck,
            );
        }

        let pitch_up_limit_rad = a.pitch_up_limit_deg.min(a.pitch_limit_deg).to_radians();
        let (target_angles, target_head) = apply_delta_clamped(
            cap_pose,
            dpitch,
            dyaw,
            a.kp,
            a.max_step_deg.to_radians(),
            a.yaw_limit_deg.to_radians(),
            pitch_up_limit_rad,
            a.pitch_limit_deg.to_radians(),
        )?;

        act_ticks += 1;
        let capture_age = now_unix_s() - frame.header.capture_unix_ns as f64 * 1e-9;
        if a.dry_run
            || capture_age > a.max_frame_age
            || last_sent.is_some_and(|sent| frame.header.capture_mono_ns <= sent)
        {
            emit(
                &a,
                serde_json::json!({
                    "event": "tick",
                    "t_s": start.elapsed().as_secs_f64(),
                    "seq": stamp.1,
                    "mode": if a.dry_run { "ACT_DRY" } else { "ACT_STALE" },
                    "loc_mass": readout.loc_img_mass,
                    "loc_box3": readout.loc_box3_mass,
                    "loc_top9": readout.loc_top9_mass,
                    "presence_mass": readout.presence_img_mass,
                    "u": readout.u,
                    "v": readout.v,
                    "dp_deg": dpitch.to_degrees(),
                    "dy_deg": dyaw.to_degrees(),
                    "target_deg": target_angles.map(f64::to_degrees),
                    "decode_ms": decode_ms,
                    "vit_ms": vit_ms,
                    "llm_ms": llm_ms,
                    "capture_to_dispatch_ms": capture_age * 1000.0,
                    "cue": cue_text
                }),
            );
            continue;
        }

        ensure!(
            requests.len() < 4,
            "four unacknowledged gotos; stop rather than queue stale movement"
        );
        let command = serde_json::json!({
            "target": {
                "head": target_head,
                "body_yaw": current.1.joints.body_yaw,
                "antennas": current.1.joints.antennas
            },
            "duration_s": 2.0 / a.hz,
            "basis": GotoBasis {
                epoch: frame.header.epoch,
                capture_mono_ns: frame.header.capture_mono_ns
            },
            "max_age_ms": (a.max_frame_age * 1000.0).round() as u64,
            "camera_seq": frame.header.seq,
            "capture_mono_ns": frame.header.capture_mono_ns,
            "capture_unix_ns": frame.header.capture_unix_ns
        });
        last_sent = Some(frame.header.capture_mono_ns);
        let client = http.clone();
        let endpoint = format!("{base}/motion/goto");
        let (trace, seq) = (a.trace, frame.header.seq);
        requests.push(thread::spawn(move || {
            let response = client
                .post(endpoint)
                .header("content-type", "application/json")
                .body(command.to_string())
                .send()?;
            if response.status() == reqwest::StatusCode::CONFLICT {
                let body: serde_json::Value = serde_json::from_slice(&response.bytes()?)?;
                if let Some(reason) = body.get("rejected") {
                    let reason: Rejection = serde_json::from_value(reason.clone())
                        .with_context(|| format!("unknown goto refusal: {body}"))?;
                    if trace {
                        println!(
                            "{}",
                            serde_json::json!({"event":"refused","seq":seq,"reason":reason.as_str()})
                        );
                    }
                } else {
                    ensure!(
                        body["error"].as_str() == Some("motion cancelled by a newer command"),
                        "unexpected motion conflict: {body}"
                    );
                }
            } else {
                response.error_for_status()?;
            }
            Ok(())
        }));
        commands += 1;
        emit(
            &a,
            serde_json::json!({
                "event": "tick",
                "t_s": start.elapsed().as_secs_f64(),
                "seq": stamp.1,
                "mode": "ACT",
                "loc_mass": readout.loc_img_mass,
                "presence_mass": readout.presence_img_mass,
                "u": readout.u,
                "v": readout.v,
                "dp_deg": dpitch.to_degrees(),
                "dy_deg": dyaw.to_degrees(),
                "target_deg": target_angles.map(f64::to_degrees),
                "decode_ms": decode_ms,
                "vit_ms": vit_ms,
                "llm_ms": llm_ms,
                "capture_to_dispatch_ms": capture_age * 1000.0,
                "cue": cue_text
            }),
        );
    }

    stop.store(true, Ordering::Relaxed);
    for h in requests {
        let _ = h.join();
    }
    drop(camera);
    let _ = state_reader.join();
    eprintln!(
        "nano_gaze_reflex finished: act={act_ticks} hold_attn={hold_attn_ticks} hold_static={hold_static_ticks} hold_intent={hold_intent_ticks} hold_torque={hold_torque_ticks} commands={commands}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_map(slot: usize, h_masses: &[f32], peak_idx: usize) -> NanoSparseAttentionMap {
        let mut per_head = Vec::new();
        for &m in h_masses {
            let mut g = vec![0.0f32; 4];
            g[peak_idx] = m;
            per_head.push(g);
        }
        NanoSparseAttentionMap {
            slot,
            gh: 2,
            gw: 2,
            mqa_per_head: vec![per_head],
            mqa_head_img_mass: vec![h_masses.to_vec()],
            mqa_head_full_sum: vec![vec![1.0; h_masses.len()]],
            indexer_softmax: vec![vec![0.25; 4]],
            indexer_raw: vec![vec![0.0; 4]],
        }
    }

    #[test]
    fn pixtral_dimension_validation_enforces_28px_tile_multiples() {
        let ok_rgb = vec![128u8; 56 * 28 * 3];
        let (patches, pw, ph, gh, gw) = encode_rgb_to_pixtral(&ok_rgb, 56, 28).unwrap();
        assert_eq!((pw, ph, gh, gw), (4, 2, 1, 2));
        assert_eq!(patches.len(), 4 * 2 * 3 * 14 * 14);
        assert!(encode_rgb_to_pixtral(&vec![0u8; 30 * 28 * 3], 30, 28).is_err());
    }

    #[test]
    fn dual_gate_readout_holds_when_either_loc_or_presence_mass_falls_below_threshold() {
        let maps = vec![
            synthetic_map(21, &[0.20, 0.35], 1), // head 1 = presence
            synthetic_map(30, &[0.60, 0.64], 3), // heads 0,1 = loc -> mean 0.62
        ];
        // Both pass
        let ok = evaluate_nano_gaze(&maps, &[(30, 0), (30, 1)], Some(&[(21, 1)]), 0, Some(0.55), None, None, Some(0.30)).unwrap();
        assert!(!ok.should_hold);
        assert!((ok.loc_img_mass - 0.62).abs() < 1e-6);
        assert!((ok.presence_img_mass.unwrap() - 0.35).abs() < 1e-6);
        // Presence head below threshold -> HOLD_ATTN even though loc mass passes
        let hold_pres = evaluate_nano_gaze(&maps, &[(30, 0), (30, 1)], Some(&[(21, 1)]), 0, Some(0.55), None, None, Some(0.40)).unwrap();
        assert!(hold_pres.should_hold);
        // Loc head below threshold -> HOLD_ATTN even though presence head passes
        let hold_loc = evaluate_nano_gaze(&maps, &[(30, 0), (30, 1)], Some(&[(21, 1)]), 0, Some(0.65), None, None, Some(0.30)).unwrap();
        assert!(hold_loc.should_hold);
    }

    #[test]
    fn novelty_gate_integrates_with_3072_dim_nano_vit_features() {
        let mut ng = NoveltyGate::new(0.25, 4.0, Some(2)).unwrap();
        let f0 = vec![1.0f32; 4 * HIDDEN];
        ng.record_pass0(f0.clone(), (2, 2), HIDDEN, 1, "Look at the mug.", true, false);
        assert!(matches!(
            ng.check(&f0, (2, 2), HIDDEN, 1, "Look at the mug.").unwrap(),
            NoveltyCheck::HoldStatic { .. }
        ));
        assert!(matches!(
            ng.check(&f0, (2, 2), HIDDEN, 1, "Look at the mug.").unwrap(),
            NoveltyCheck::HoldStatic { .. }
        ));
        assert!(matches!(
            ng.check(&f0, (2, 2), HIDDEN, 1, "Look at the mug.").unwrap(),
            NoveltyCheck::RunPass0 { reason: "hold_expired", .. }
        ));
    }

    #[test]
    fn evaluate_nano_gaze_gates_on_box3_and_top9_independently_of_total_mass() {
        let diffuse = vec![0.55f32 / 112.0; 112];
        let map_absent = NanoSparseAttentionMap {
            slot: 30,
            gh: 8,
            gw: 14,
            mqa_per_head: vec![vec![diffuse]],
            mqa_head_img_mass: vec![vec![0.55]],
            mqa_head_full_sum: vec![vec![1.0]],
            indexer_softmax: vec![vec![1.0 / 112.0; 112]],
            indexer_raw: vec![vec![0.0; 112]],
        };
        let r_mass = evaluate_nano_gaze(&[map_absent.clone()], &[(30, 0)], None, 0, Some(0.35), None, None, None).unwrap();
        assert!(!r_mass.should_hold);
        let r_top9 = evaluate_nano_gaze(&[map_absent.clone()], &[(30, 0)], None, 0, None, None, Some(0.35), None).unwrap();
        assert!(r_top9.should_hold);
        let r_box3 = evaluate_nano_gaze(&[map_absent], &[(30, 0)], None, 0, None, Some(0.20), None, None).unwrap();
        assert!(r_box3.should_hold);

        let mut corner = vec![0.0f32; 112];
        for i in 0..9 {
            corner[i] = 0.05;
        }
        let map_corner = NanoSparseAttentionMap {
            slot: 30,
            gh: 8,
            gw: 14,
            mqa_per_head: vec![vec![corner]],
            mqa_head_img_mass: vec![vec![0.45]],
            mqa_head_full_sum: vec![vec![1.0]],
            indexer_softmax: vec![vec![1.0 / 112.0; 112]],
            indexer_raw: vec![vec![0.0; 112]],
        };
        let r_c_box3 = evaluate_nano_gaze(&[map_corner.clone()], &[(30, 0)], None, 0, None, Some(0.25), None, None).unwrap();
        assert!(r_c_box3.should_hold);
        let r_c_top9 = evaluate_nano_gaze(&[map_corner], &[(30, 0)], None, 0, None, None, Some(0.35), None).unwrap();
        assert!(!r_c_top9.should_hold);
    }
}
