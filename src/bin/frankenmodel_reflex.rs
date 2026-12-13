//! Live closed-loop Inkling 2 Mini -> SmolVLA Frankenmodel gaze reflex.
//!
//! Bridges sparse `body intent` instructions stored in a TribleSpace pile with Soma's live
//! `/camera/stream` + `/state` and ordered `GotoBasis`-stamped retargeted `POST /motion/goto`:
//!   - Reads latest `KIND_INTENT` from `--intent-pile` (reopening only when file size grows)
//!     or uses a literal `--intent` string, enforcing `--intent-ttl-s` expiry and rest words.
//!   - Runs frozen Inkling 2 Mini `Pass 0` (`pass0_tap_images`, ~37 ms) keeping hidden states
//!     100% device-resident on CUDA.
//!   - Runs 2-fold zero-oracle `CalibUncertaintyGate` (`Gate-K4`, ~1 ms): when ambiguous/absent
//!     (`IDK`), enters zero-motion `HOLD` (~26 Hz) and sends ZERO motor commands.
//!   - When grounded (`ACT`), runs merged `GraftActionHead` (`2`-step Euler flow matching, ~30 ms)
//!     and dispatches clamped, `GotoBasis`-stamped retargeted gotos to Soma (~14 Hz).
//!
//! No camera frames or embeddings are archived; only optional scalar JSONL trace lines emit.

#[path = "frankenmodel_reflex/control.rs"]
mod control;

use anyhow::{Context, Result, ensure};
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::TensorData;
use burn::tensor::activation::softmax;
use clap::Parser;
use control::{ActiveIntent, IntentWatcher, Pose, apply_delta_clamped, classify_intent, pose_to_rpy, tai_ns_from_unix_s};
use mary::model_collection::parse_collection_handle;
use mary::models::inkling::seam::Bk as Inner;
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession};
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use mary::models::smolvla::graft::{
    CalibGateConfig, CalibUncertaintyGate, GraftActionHead, GraftConfig,
};
use mary::nn::weight_loader::WeightLoader;
use serde::Deserialize;
use soma_client::camera::{CameraDecoder, CameraRecord};
use soma_client::motion::{GotoBasis, Rejection};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use triblespace::prelude::*;

const IMG_W: usize = 320;
const IMG_H: usize = 200;
const LP_MAX: usize = 56;
const HIDDEN: usize = 2304;
const CHUNK: usize = 50;
const ACT_DIM: usize = 32;
const DEL_SCALE: f32 = 0.25;

#[derive(Parser)]
struct Args {
    /// Pile containing Inkling 2 Mini weights (`ED50262F...`).
    #[arg(long)]
    mini_pile: PathBuf,
    /// Model collection handle (`blake3:<64hex>`) holding Inkling 2 Mini inside `--mini-pile`.
    #[arg(long, default_value = "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7")]
    mini_collection: String,
    /// Inkling 2 Mini model root ID (32 hex chars).
    #[arg(long, default_value = "ED50262FB66F0FE619F791BCD176F6DB")]
    mini_root: String,
    /// Self-contained Frankenmodel head `.pile` (merged `GraftActionHead` + `graft.projector` + `gate_a` + `gate_b`).
    #[arg(long)]
    head_pile: PathBuf,
    /// Explicit Soma origin (`http://host:port`). No default robot, proxies, or redirects.
    #[arg(long)]
    soma: String,
    /// Fixed literal instruction (mutually exclusive with `--intent-pile`).
    #[arg(long)]
    intent: Option<String>,
    /// Pile containing `KIND_INTENT` records written by `body intent set`.
    #[arg(long)]
    intent_pile: Option<PathBuf>,
    /// Body collection handle (`blake3:<64hex>`) inside `--intent-pile`.
    #[arg(long, default_value = "blake3:7e4125dea3f76494d05dc3df7b99a8c060a1ed6bf46967272984059e585a6a80")]
    intent_collection: String,
    /// Optional expiry TTL (seconds) for pile-backed `body intent` records.
    #[arg(long)]
    intent_ttl_s: Option<f64>,
    /// Minimum interval between `stat()` checks on `--intent-pile` (milliseconds).
    #[arg(long, default_value_t = 200)]
    intent_poll_ms: u64,
    /// Target loop rate in Hz.
    #[arg(long, default_value_t = 12.0)]
    hz: f64,
    /// Proportional step gain applied to predicted `(dpitch, dyaw)` chunk endpoint.
    #[arg(long, default_value_t = 0.75)]
    kp: f64,
    /// Maximum single-tick yaw or pitch step (degrees).
    #[arg(long, default_value_t = 18.0)]
    max_step_deg: f64,
    /// Absolute head yaw clamp (degrees).
    #[arg(long, default_value_t = 35.0)]
    yaw_limit_deg: f64,
    /// Absolute downward head pitch clamp (degrees; `+pitch` tilts head down).
    #[arg(long, default_value_t = 18.0)]
    pitch_limit_deg: f64,
    /// Absolute upward head pitch clamp (degrees; `-pitch` tilts head up, capped at `pitch_limit_deg`).
    /// Defaults to 6° to stay safely clear of the Wireless Reachy rear ball-joint screw shell contact (~8.6°).
    #[arg(long, default_value_t = 6.0)]
    pitch_up_limit_deg: f64,
    /// Maximum allowed camera frame age (seconds), also sent as `max_age_ms` to Soma.
    #[arg(long, default_value_t = 0.25)]
    max_frame_age: f64,
    /// Number of flow-matching Euler integration steps.
    #[arg(long, default_value_t = 2)]
    euler_steps: usize,
    /// Optional explicit `p_idk` threshold (`[0, 1]`); omit to use `argmax == IDK`.
    #[arg(long)]
    idk_threshold: Option<f32>,
    /// Bounded run duration after model warmup (seconds); omit to run continuously.
    #[arg(long)]
    seconds: Option<f64>,
    /// Run full camera + intent + Mini + Gate-K4 + GraftActionHead pipeline without sending any gotos.
    #[arg(long)]
    dry_run: bool,
    /// Emit scalar JSONL diagnostic events to stdout; never frames or embeddings.
    #[arg(long)]
    trace: bool,
}

fn now_unix_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

fn emit(a: &Args, v: serde_json::Value) {
    if a.trace {
        println!("{v}");
    }
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn u01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 0.5) / ((1u64 << 24) as f32)
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.u01().clamp(1e-7, 1.0 - 1e-7);
        let u2 = self.u01();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn resize_rgb_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * (sh as f32 / dh as f32) - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * (sw as f32 / dw as f32) - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let o = (y * dw + x) * 3;
            for c in 0..3 {
                let p00 = src[(y0 * sw + x0) * 3 + c] as f32;
                let p01 = src[(y0 * sw + x1) * 3 + c] as f32;
                let p10 = src[(y1 * sw + x0) * 3 + c] as f32;
                let p11 = src[(y1 * sw + x1) * 3 + c] as f32;
                let v = (p00 * (1.0 - wx) + p01 * wx) * (1.0 - wy)
                    + (p10 * (1.0 - wx) + p11 * wx) * wy;
                dst[o + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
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
        let first = self.poses.front()?;
        let last = self.poses.back()?;
        if t < first.0 - 0.03 || t > last.0 + 0.03 {
            return None;
        }
        for (a, b) in self.poses.iter().zip(self.poses.iter().skip(1)) {
            if a.0 <= t && t <= b.0 {
                let s = (t - a.0) / (b.0 - a.0);
                return Some(std::array::from_fn(|r| {
                    std::array::from_fn(|c| {
                        a.1.head_pose[r][c] * (1.0 - s) + b.1.head_pose[r][c] * s
                    })
                }));
            }
        }
        Some(if t < first.0 {
            first.1.head_pose
        } else {
            last.1.head_pose
        })
    }
}

fn http_client(timeout: Option<Duration>) -> Result<reqwest::blocking::Client> {
    Ok(reqwest::blocking::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(2))
        .timeout(timeout)
        .build()?)
}

fn run(a: &Args) -> Result<()> {
    ensure!(
        a.intent.is_some() ^ a.intent_pile.is_some(),
        "pass exactly one of --intent or --intent-pile"
    );
    for (n, v) in [
        ("hz", a.hz),
        ("kp", a.kp),
        ("max_step_deg", a.max_step_deg),
        ("yaw_limit_deg", a.yaw_limit_deg),
        ("pitch_limit_deg", a.pitch_limit_deg),
        ("max_frame_age", a.max_frame_age),
    ] {
        ensure!(v.is_finite() && v > 0.0, "{n} must be finite and positive");
    }
    ensure!(
        a.hz <= 50.0 && a.yaw_limit_deg < 90.0 && a.pitch_limit_deg < 90.0,
        "rate/angle limits out of range"
    );
    ensure!(a.euler_steps >= 1 && a.euler_steps <= 20, "euler_steps out of range");
    ensure!(
        a.seconds.is_none_or(|s| s.is_finite() && s > 0.0),
        "seconds must be positive"
    );
    ensure!(
        a.intent_ttl_s.is_none_or(|t| t.is_finite() && t > 0.0),
        "intent_ttl_s must be positive"
    );
    ensure!(
        a.idk_threshold.is_none_or(|t| t.is_finite() && (0.0..=1.0).contains(&t)),
        "idk_threshold must be in [0, 1]"
    );
    let url = reqwest::Url::parse(&a.soma)?;
    ensure!(
        ["http", "https"].contains(&url.scheme())
            && url.host_str().is_some()
            && url.path() == "/"
            && url.query().is_none()
            && url.fragment().is_none()
            && url.username().is_empty()
            && url.password().is_none(),
        "--soma must be an HTTP(S) origin"
    );
    let base = a.soma.trim_end_matches('/').to_string();

    let mut intent_watcher = match &a.intent_pile {
        Some(path) => Some(IntentWatcher::new(
            path.clone(),
            parse_collection_handle(&a.intent_collection)?,
        )),
        None => None,
    };

    // 1. Load persistent pure-pile models onto GPU (Pass-0-only Mini + self-contained head bundle pile)
    let dev = CudaDevice::default();
    let mini_col = parse_collection_handle(&a.mini_collection)?;
    let mini_root = Id::from_hex(&a.mini_root).context("parse --mini-root")?;
    let mini = Arc::new(MiniModel::open_pass0_only(&a.mini_pile, mini_col, mini_root)?);
    let geom = mini.vision_geometry()?;
    let img_tok_id = mini.image_token_id();
    ensure!(mini.config().hidden_size == HIDDEN, "unexpected Mini hidden_size");
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&mini), KvFormat::Nvfp4);
    let tok = mini.tokenizer();

    let head_loader = WeightLoader::from_pile(&a.head_pile)?;
    let head = GraftActionHead::<Inner>::load(&head_loader, GraftConfig::inkling2_mini(), &dev);
    let projector = GraftActionHead::<Inner>::load_projector(&head_loader, &dev);
    let gate_cfg = CalibGateConfig::inkling2_mini_quadrants();
    let gate_a = CalibUncertaintyGate::<Inner>::load(&head_loader, "gate_a", gate_cfg, &dev);
    let gate_b = CalibUncertaintyGate::<Inner>::load(&head_loader, "gate_b", gate_cfg, &dev);

    // Pre-allocate deterministic flow-matching initial noise tensor on device (reused every ACT tick)
    let mut nrng = Rng::new(0x1AFE_2026);
    let noise_vec: Vec<f32> = (0..CHUNK * ACT_DIM).map(|_| nrng.normal()).collect();
    let noise_t = Tensor::<Inner, 3>::from_data(TensorData::new(noise_vec, [1, CHUNK, ACT_DIM]), &dev);

    eprintln!(
        "frankenmodel_reflex loaded Pass-0-only Mini + pure-pile head bundle {} (dry_run={})",
        a.head_pile.display(),
        a.dry_run
    );

    // 2. Connect Soma camera stream + state poller (identical safety contract to gaze_reflex)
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

    let http = http_client(Some(Duration::from_secs_f64(2.0 / a.hz + 2.0)))?;
    let mut requests: Vec<thread::JoinHandle<Result<()>>> = Vec::new();

    let result = (|| -> Result<()> {
        // Wait for first frame + 3 state samples
        let wait = Instant::now();
        let warmup_frame = loop {
            let data = shared.lock().unwrap();
            if let Some(e) = &data.error {
                anyhow::bail!("{e}");
            }
            if let Some(f) = &data.frame {
                if data.poses.len() > 2 {
                    break f.clone();
                }
            }
            drop(data);
            ensure!(
                wait.elapsed() < Duration::from_secs(15),
                "camera/state startup timed out"
            );
            thread::sleep(Duration::from_millis(10));
        };

        // 2-tick CUDA warmup (both Gate-K4 and GraftActionHead) so runtime loop starts hot
        {
            let rgb_full = image::load_from_memory_with_format(
                &warmup_frame.jpeg,
                image::ImageFormat::Jpeg,
            )?
            .to_rgb8();
            let rgb = resize_rgb_bilinear(
                rgb_full.as_raw(),
                rgb_full.width() as usize,
                rgb_full.height() as usize,
                IMG_W,
                IMG_H,
            );
            let im = preprocess(
                geom,
                Raster {
                    width: IMG_W,
                    height: IMG_H,
                    pixels: Pixels::Rgb8(&rgb),
                },
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            let tail = tok
                .encode(" Look at the bookshelf.", false)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .get_ids()
                .to_vec();
            let mut ids = Vec::with_capacity(im.tokens() + tail.len());
            ids.resize(im.tokens(), img_tok_id);
            ids.extend_from_slice(&tail);
            let lp = ids.len();
            for _ in 0..2 {
                let tap = session.pass0_tap_images(&ids, std::slice::from_ref(&im))?;
                let hl_t = tap.clone().slice([(lp - 1)..lp, 0..HIDDEN]);
                let x_t = if lp < LP_MAX {
                    let pad = Tensor::<Inner, 2>::zeros([LP_MAX - lp, HIDDEN], &dev);
                    Tensor::cat(vec![tap, pad], 0).unsqueeze_dim::<3>(0)
                } else {
                    tap.unsqueeze_dim::<3>(0)
                };
                let mut m_b = vec![-1e9f32; LP_MAX];
                for j in 0..lp {
                    m_b[j] = 0.0;
                }
                let m_t = Tensor::<Inner, 2>::from_data(TensorData::new(m_b, [1, LP_MAX]), &dev);
                let _ = gate_a.forward(x_t.clone(), hl_t.clone(), m_t.clone());
                let _ = gate_b.forward(x_t.clone(), hl_t, m_t);
                let st_t = Tensor::<Inner, 3>::zeros([1, 1, ACT_DIM], &dev);
                let _ = head.rollout_masked_with_layers(
                    head.denoiser.layers(),
                    &projector,
                    x_t,
                    &[lp],
                    Some(st_t),
                    noise_t.clone(),
                    a.euler_steps,
                    &dev,
                );
            }
        }

        let start = Instant::now();
        let period = Duration::from_secs_f64(1.0 / a.hz);
        let mut next = Instant::now();
        let poll_interval = Duration::from_millis(a.intent_poll_ms);
        let mut last_intent_poll = Instant::now() - poll_interval;
        let mut last_intent_key: Option<String> = None;
        let mut cached_tail: Option<(String, Vec<u32>)> = None;
        let mut consumed = None;
        let mut last_sent: Option<u64> = None;
        let mut act_ticks = 0u64;
        let mut hold_gate_ticks = 0u64;
        let mut hold_intent_ticks = 0u64;
        let mut hold_torque_ticks = 0u64;
        let mut commands = 0u64;

        loop {
            if a.seconds
                .is_some_and(|s| start.elapsed().as_secs_f64() >= s)
            {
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

            // Poll sparse intent from pile (zero flock when file size unchanged)
            let active_intent = if let Some(ref mut watcher) = intent_watcher {
                if last_intent_poll.elapsed() >= poll_interval {
                    last_intent_poll = Instant::now();
                    let _ = watcher.poll()?;
                }
                let rec = watcher.cached();
                classify_intent(rec, tai_ns_from_unix_s(now_unix_s()), a.intent_ttl_s)
            } else {
                let text = a.intent.as_deref().unwrap_or("");
                let rec = control::IntentRecord {
                    id: Id::from_hex("00000000000000000000000000000000").unwrap(),
                    tai_ns: tai_ns_from_unix_s(now_unix_s()),
                    text: text.to_string(),
                };
                classify_intent(Some(&rec), tai_ns_from_unix_s(now_unix_s()), None)
            };

            let intent_key = match &active_intent {
                ActiveIntent::Active { text, .. } => format!("Active({text})"),
                ActiveIntent::Hold(control::HoldReason::NoIntent) => "Hold(NoIntent)".to_string(),
                ActiveIntent::Hold(control::HoldReason::Expired { .. }) => "Hold(Expired)".to_string(),
                ActiveIntent::Hold(control::HoldReason::RestCommand(w)) => format!("Hold(Rest:{w})"),
            };
            if last_intent_key.as_ref() != Some(&intent_key) {
                let reopens = intent_watcher.as_ref().map(|w| w.reopens).unwrap_or(0);
                emit(
                    a,
                    serde_json::json!({
                        "event": "intent",
                        "t_s": start.elapsed().as_secs_f64(),
                        "state": intent_key,
                        "pile_reopens": reopens
                    }),
                );
                last_intent_key = Some(intent_key);
            }

            let cue_text = match active_intent {
                ActiveIntent::Active { text, .. } => text,
                ActiveIntent::Hold(reason) => {
                    hold_intent_ticks += 1;
                    emit(
                        a,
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
            let age = now_unix_s() - frame.header.capture_unix_ns as f64 * 1e-9;
            if !(0.0..=a.max_frame_age).contains(&age) || now_unix_s() - current.0 > 0.1 || pose.is_none() {
                emit(
                    a,
                    serde_json::json!({
                        "event": "stale",
                        "seq": stamp.1,
                        "frame_age_ms": age * 1000.0
                    }),
                );
                continue;
            }
            if consumed == Some(stamp) {
                continue;
            }
            consumed = Some(stamp);

            // Soma accepts POST /motion/goto while torque is off and reports done without moving.
            // Hold cleanly (zero gotos) whenever /state reports torque == false on a live run.
            if !current.1.torque && !a.dry_run {
                hold_torque_ticks += 1;
                emit(
                    a,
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

            let t_tick = Instant::now();
            let rgb_full =
                image::load_from_memory_with_format(&frame.jpeg, image::ImageFormat::Jpeg)?
                    .to_rgb8();
            ensure!(
                rgb_full.dimensions() == (frame.header.width, frame.header.height),
                "camera header/image dimensions differ"
            );
            let rgb = resize_rgb_bilinear(
                rgb_full.as_raw(),
                rgb_full.width() as usize,
                rgb_full.height() as usize,
                IMG_W,
                IMG_H,
            );
            let im = preprocess(
                geom,
                Raster {
                    width: IMG_W,
                    height: IMG_H,
                    pixels: Pixels::Rgb8(&rgb),
                },
            )
            .map_err(|e| anyhow::anyhow!(e))?;

            let cue_sp = if cue_text.starts_with(' ') {
                cue_text.clone()
            } else {
                format!(" {cue_text}")
            };
            let tail = match &cached_tail {
                Some((prev, ids)) if prev == &cue_sp => ids.clone(),
                _ => {
                    let ids = tok
                        .encode(cue_sp.as_str(), false)
                        .map_err(|e| anyhow::anyhow!("{e}"))?
                        .get_ids()
                        .to_vec();
                    cached_tail = Some((cue_sp.clone(), ids.clone()));
                    ids
                }
            };
            let mut ids = Vec::with_capacity(im.tokens() + tail.len());
            ids.resize(im.tokens(), img_tok_id);
            ids.extend_from_slice(&tail);
            let lp = ids.len();
            ensure!(lp <= LP_MAX, "prompt tokens {lp} > LP_MAX {LP_MAX}");

            // Device-resident Inkling 2 Mini Pass 0 tap -> 2-fold zero-oracle Gate-K4
            let tap = session.pass0_tap_images(&ids, std::slice::from_ref(&im))?;
            let hl_t = tap.clone().slice([(lp - 1)..lp, 0..HIDDEN]);
            let x_t = if lp < LP_MAX {
                let pad = Tensor::<Inner, 2>::zeros([LP_MAX - lp, HIDDEN], &dev);
                Tensor::cat(vec![tap, pad], 0).unsqueeze_dim::<3>(0)
            } else {
                tap.unsqueeze_dim::<3>(0)
            };
            let mut m_b = vec![-1e9f32; LP_MAX];
            for j in 0..lp {
                m_b[j] = 0.0;
            }
            let m_t = Tensor::<Inner, 2>::from_data(TensorData::new(m_b, [1, LP_MAX]), &dev);
            let pa: Vec<f32> = softmax(gate_a.forward(x_t.clone(), hl_t.clone(), m_t.clone()), 1)
                .into_data()
                .convert::<f32>()
                .to_vec()
                .unwrap();
            let pb: Vec<f32> = softmax(gate_b.forward(x_t.clone(), hl_t, m_t), 1)
                .into_data()
                .convert::<f32>()
                .to_vec()
                .unwrap();
            let mut probs = [0.0f32; 5];
            for c in 0..5 {
                probs[c] = 0.5 * (pa[c] + pb[c]);
            }
            let mut best_c = 0usize;
            for c in 1..5 {
                if probs[c] > probs[best_c] {
                    best_c = c;
                }
            }
            let pidk = probs[4];
            let should_hold = match a.idk_threshold {
                Some(thr) => pidk >= thr,
                None => best_c == 4,
            };

            if should_hold {
                hold_gate_ticks += 1;
                let infer_ms = t_tick.elapsed().as_secs_f64() * 1000.0;
                emit(
                    a,
                    serde_json::json!({
                        "event": "tick",
                        "t_s": start.elapsed().as_secs_f64(),
                        "seq": stamp.1,
                        "mode": "HOLD",
                        "p_idk": pidk,
                        "best_c": best_c,
                        "infer_ms": infer_ms,
                        "cue": cue_text
                    }),
                );
                continue;
            }

            // Grounded ACT: populate s_0 from capture-time pose and run GraftActionHead
            let cap_pose = pose.unwrap();
            let [roll, pitch, yaw] = pose_to_rpy(&cap_pose);
            let mut st_b = vec![0.0f32; ACT_DIM];
            st_b[0] = cap_pose[0][3] as f32 / DEL_SCALE;
            st_b[1] = cap_pose[1][3] as f32 / DEL_SCALE;
            st_b[2] = cap_pose[2][3] as f32 / DEL_SCALE;
            st_b[3] = roll as f32 / DEL_SCALE;
            st_b[4] = pitch as f32 / DEL_SCALE;
            st_b[5] = yaw as f32 / DEL_SCALE;
            st_b[6] = current.1.joints.body_yaw as f32 / DEL_SCALE;
            st_b[7] = current.1.joints.antennas[0] as f32 / DEL_SCALE;
            st_b[8] = current.1.joints.antennas[1] as f32 / DEL_SCALE;
            let st_t = Tensor::<Inner, 3>::from_data(TensorData::new(st_b, [1, 1, ACT_DIM]), &dev);
            let out = head.rollout_masked_with_layers(
                head.denoiser.layers(),
                &projector,
                x_t,
                &[lp],
                Some(st_t),
                noise_t.clone(),
                a.euler_steps,
                &dev,
            );
            let ov: Vec<f32> = out.into_data().convert::<f32>().to_vec().unwrap();
            let last_off = (CHUNK - 1) * ACT_DIM;
            let dpitch = ov[last_off + 4] * DEL_SCALE;
            let dyaw = ov[last_off + 5] * DEL_SCALE;
            let infer_ms = t_tick.elapsed().as_secs_f64() * 1000.0;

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
                    a,
                    serde_json::json!({
                        "event": "tick",
                        "t_s": start.elapsed().as_secs_f64(),
                        "seq": stamp.1,
                        "mode": if a.dry_run { "ACT_DRY" } else { "ACT_STALE" },
                        "torque": current.1.torque,
                        "p_idk": pidk,
                        "dp_deg": dpitch.to_degrees(),
                        "dy_deg": dyaw.to_degrees(),
                        "target_deg": target_angles.map(f64::to_degrees),
                        "infer_ms": infer_ms,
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
                a,
                serde_json::json!({
                    "event": "tick",
                    "t_s": start.elapsed().as_secs_f64(),
                    "seq": stamp.1,
                    "mode": "ACT",
                    "p_idk": pidk,
                    "dp_deg": dpitch.to_degrees(),
                    "dy_deg": dyaw.to_degrees(),
                    "target_deg": target_angles.map(f64::to_degrees),
                    "infer_ms": infer_ms,
                    "capture_to_dispatch_ms": capture_age * 1000.0,
                    "cue": cue_text
                }),
            );
        }

        let reopens = intent_watcher.as_ref().map(|w| w.reopens).unwrap_or(0);
        eprintln!(
            "frankenmodel_reflex stopped: act={act_ticks} hold_gate={hold_gate_ticks} hold_intent={hold_intent_ticks} hold_torque={hold_torque_ticks} commands={commands} intent_reopens={reopens}"
        );
        Ok(())
    })();

    stop.store(true, Ordering::Relaxed);
    let _ = state_reader.join();
    drop(camera);
    for request in requests {
        let r = request
            .join()
            .map_err(|_| anyhow::anyhow!("goto thread panicked"))?;
        if result.is_ok() {
            r?;
        }
    }
    result
}

fn main() -> Result<()> {
    run(&Args::parse())
}
