//! An ephemeral, device-side face detector driving Soma's retargeted gotos.
//! No archive, live-pile writer, or cognitive model is involved.
#[path = "gaze_reflex/control.rs"]
mod control;

use anyhow::{Context, ensure};
use clap::Parser;
use control::{Pose, Predictor};
use mary::models::yunet::{self, Face, YuNet};
use serde::Deserialize;
use soma_client::camera::{CameraDecoder, CameraRecord};
use soma_client::motion::{GotoBasis, Rejection};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
type B = burn::backend::Cuda<f32, i32>;

#[derive(Parser)]
struct Args {
    /// YuNet model pile to read; no environment fallback.
    #[arg(long)]
    pile: PathBuf,
    /// Explicit Soma origin. No default robot, proxies, redirects, or retries.
    #[arg(long)]
    soma: String,
    /// Linear-FOV fallback, full horizontal and vertical degrees: used only
    /// when Soma serves no camera calibration (or `--ignore-calibration`).
    #[arg(long)]
    horizontal_fov: Option<f64>,
    #[arg(long)]
    vertical_fov: Option<f64>,
    /// Use the linear FOV even when Soma serves a calibration (comparisons).
    #[arg(long)]
    ignore_calibration: bool,
    #[arg(long, default_value_t = 10.0)]
    hz: f64,
    /// Expected face speed; the predictor is capped at twice this value.
    #[arg(long, default_value_t = 30.0)]
    face_speed_deg: f64,
    #[arg(long, default_value_t = 35.0)]
    yaw_limit_deg: f64,
    #[arg(long, default_value_t = 15.0)]
    pitch_limit_deg: f64,
    #[arg(long, default_value_t = 0.3)]
    lost_after: f64,
    /// Reject old/future frames; cross-host clocks must be synchronized.
    /// The same budget goes with every goto as `max_age_ms`, which Soma checks
    /// on the robot's own monotonic clock, where no synchronisation is needed:
    /// an observation too old to act on here is too old when it lands, too.
    #[arg(long, default_value_t = 0.25)]
    max_frame_age: f64,
    /// Bounded run after detector warmup; omit for continuous operation.
    #[arg(long)]
    seconds: Option<f64>,
    #[arg(long, default_value_t = 0.6)]
    threshold: f32,
    /// Emit scalar diagnostic events to stdout; never frames or embeddings.
    #[arg(long)]
    trace: bool,
}

fn now() -> f64 {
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

#[derive(Clone, Deserialize)]
struct State {
    head_pose: Pose,
    joints: Joints,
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
        // Small endpoint tolerance covers a frame arriving between state polls.
        // It is an approximation, not a claim of capture-synchronous encoders.
        if t < first.0 - 0.03 || t > last.0 + 0.03 {
            return None;
        }
        for (a, b) in self.poses.iter().zip(self.poses.iter().skip(1)) {
            if a.0 <= t && t <= b.0 {
                let s = (t - a.0) / (b.0 - a.0);
                return Some(std::array::from_fn(|r| {
                    std::array::from_fn(|c| {
                        a.1.head_pose[r][c] * (1. - s) + b.1.head_pose[r][c] * s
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

fn client(timeout: Option<Duration>) -> anyhow::Result<reqwest::blocking::Client> {
    Ok(reqwest::blocking::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(2))
        .timeout(timeout)
        .build()?)
}

/// The lens: Soma's calibration of its camera when it serves one, else the
/// linear FOV flags. Said once on stderr (and as a trace event), because a
/// silent fallback would make every bearing quietly a different model.
fn lens(a: &Args, base: &str) -> anyhow::Result<control::Lens> {
    let linear = || -> anyhow::Result<control::Lens> {
        match (a.horizontal_fov, a.vertical_fov) {
            (Some(h), Some(v)) => Ok(control::Lens::Linear([h.to_radians(), v.to_radians()])),
            _ => anyhow::bail!(
                "no camera calibration to use, and no --horizontal-fov/--vertical-fov to fall back to"
            ),
        }
    };
    let (lens, why) = if a.ignore_calibration {
        (linear()?, "--ignore-calibration".to_string())
    } else {
        let url = format!("{base}{}", soma_client::camera_model::CALIBRATION_PATH);
        let http = client(Some(Duration::from_secs(5)))?;
        let began = Instant::now();
        loop {
            let response = http
                .get(&url)
                .send()
                .with_context(|| format!("GET {url}"))?;
            match response.status() {
                reqwest::StatusCode::OK => {
                    let c: soma_client::camera_model::CameraCalibration =
                        serde_json::from_slice(&response.bytes()?)
                            .context("camera calibration JSON")?;
                    c.validate().map_err(anyhow::Error::msg)?;
                    break (control::Lens::Calibrated(c), String::new());
                }
                // Soma has no calibration for this camera: say why, fall back.
                reqwest::StatusCode::NOT_FOUND => break (linear()?, response.text()?),
                // The camera has not produced a frame yet, so no size.
                reqwest::StatusCode::SERVICE_UNAVAILABLE
                    if began.elapsed() < Duration::from_secs(15) =>
                {
                    thread::sleep(Duration::from_millis(250));
                }
                status => anyhow::bail!(
                    "GET {url}: {status}: {}",
                    response.text().unwrap_or_default()
                ),
            }
        }
    };
    let said = match &lens {
        control::Lens::Calibrated(c) => format!(
            "calibrated {}x{} fx {:.2} fy {:.2} cx {:.2} cy {:.2}, {} distortion coefficients ({})",
            c.width,
            c.height,
            c.fx,
            c.fy,
            c.cx,
            c.cy,
            c.distortion.len(),
            c.source
        ),
        control::Lens::Linear(fov) => format!(
            "linear FOV {:.1} x {:.1} deg (no calibration: {})",
            fov[0].to_degrees(),
            fov[1].to_degrees(),
            why.trim()
        ),
    };
    eprintln!("gaze_reflex lens: {said}");
    emit(a, serde_json::json!({"event":"lens","lens":said}));
    Ok(lens)
}

fn detect(
    model: &YuNet<B>,
    device: &burn::backend::cuda::CudaDevice,
    frame: &CameraRecord,
    threshold: f32,
) -> anyhow::Result<Vec<Face>> {
    let rgb = image::load_from_memory_with_format(&frame.jpeg, image::ImageFormat::Jpeg)?.to_rgb8();
    ensure!(
        rgb.dimensions() == (frame.header.width, frame.header.height),
        "camera header/image dimensions differ"
    );
    let data = yunet::decode(model.forward(yunet::input::<B>(&rgb, device))).into_data();
    Ok(yunet::suppress(
        data.as_slice::<f32>()?,
        threshold,
        0.3,
        5000,
    ))
}

fn run(a: &Args) -> anyhow::Result<()> {
    for (n, v) in [
        ("horizontal FOV", a.horizontal_fov),
        ("vertical FOV", a.vertical_fov),
    ] {
        ensure!(
            v.is_none_or(|v| v.is_finite() && v > 0. && v < 180.),
            "{n} must be in (0,180)"
        );
    }
    for (n, v) in [
        ("hz", a.hz),
        ("face speed", a.face_speed_deg),
        ("yaw limit", a.yaw_limit_deg),
        ("pitch limit", a.pitch_limit_deg),
        ("lost_after", a.lost_after),
        ("max_frame_age", a.max_frame_age),
    ] {
        ensure!(v.is_finite() && v > 0., "{n} must be finite and positive");
    }
    ensure!(
        a.hz <= 50. && a.yaw_limit_deg < 90. && a.pitch_limit_deg < 90.,
        "rate/angle limits out of range"
    );
    ensure!(
        a.seconds.is_none_or(|s| s.is_finite() && s > 0.),
        "seconds must be positive"
    );
    ensure!((0.0..=1.0).contains(&a.threshold), "invalid threshold");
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
    let lens = lens(a, &base)?;
    let device = Default::default();
    let model = YuNet::<B>::from_pile(
        &a.pile,
        mary::selection::ModelSelector::Source {
            source: yunet::SOURCE,
            quantization: "native",
        },
        &device,
    )?;
    let shared = Arc::new(Mutex::new(Sensors::default()));
    let stop = Arc::new(AtomicBool::new(false));
    // Latest-only reader drains the HTTP stream independently of CUDA/commands.
    // A stalled or ended stream never permits old frames to drive motion.
    let camera = {
        let shared = shared.clone();
        let base = base.clone();
        thread::spawn(move || {
            let result = (|| -> anyhow::Result<()> {
                let response = client(None)?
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
            if let Err(e) = result {
                shared.lock().unwrap().error = Some(format!("{e:#}"));
            }
        })
    };
    let state_reader = {
        let shared = shared.clone();
        let base = base.clone();
        let stop = stop.clone();
        thread::spawn(move || {
            let result = (|| -> anyhow::Result<()> {
                let client = client(Some(Duration::from_secs(1)))?;
                while !stop.load(Ordering::Relaxed) {
                    let begin = Instant::now();
                    let t = now();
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
                    let end = now();
                    ensure!(end >= t, "wall clock stepped backwards around a state read");
                    // The pose is stamped with soma's own encoder-read time
                    // (`joints.t`), so a slow round trip is a late sample, not a
                    // wrong one. Over a real network (the Wireless on Wi-Fi) some
                    // reads take longer than 100 ms: skip such a sample rather
                    // than stop the reflex, and keep reading.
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
            if let Err(e) = result {
                shared.lock().unwrap().error = Some(format!("{e:#}"));
            }
        })
    };
    let http = client(Some(Duration::from_secs_f64(2. / a.hz + 2.)))?;
    let mut requests: Vec<thread::JoinHandle<anyhow::Result<()>>> = Vec::new();
    let result = (|| -> anyhow::Result<()> {
        let wait = Instant::now();
        let frame = loop {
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
                wait.elapsed() < Duration::from_secs(10),
                "camera/state startup timed out"
            );
            thread::sleep(Duration::from_millis(10));
        };
        for _ in 0..10 {
            detect(&model, &device, &frame, a.threshold)?;
        }
        let start = Instant::now();
        let period = Duration::from_secs_f64(1. / a.hz);
        let mut next = Instant::now();
        let mut predictor = Predictor::default();
        let mut consumed = None;
        let mut last_seen = None;
        let mut last_header = None;
        // The observation the last goto was derived from. Soma refuses a goto
        // whose observation is not newer than the last admitted one, so a goto
        // is sent only when a newer observation exists: while the face is
        // missing, the last goto settles and holds instead of coasting.
        let mut last_sent: Option<u64> = None;
        let mut commands = 0;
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
            let age = now() - frame.header.capture_unix_ns as f64 * 1e-9;
            if !(0.0..=a.max_frame_age).contains(&age) || now() - current.0 > 0.1 || pose.is_none()
            {
                predictor.clear();
                last_seen = None;
                emit(
                    a,
                    serde_json::json!({"event":"stale","seq":stamp.1,"frame_age_ms":age*1000.}),
                );
                continue;
            }
            if consumed != Some(stamp) {
                consumed = Some(stamp);
                let began = Instant::now();
                let faces = detect(&model, &device, &frame, a.threshold)?;
                let pose = pose.unwrap();
                let candidates: Vec<_> = faces
                    .iter()
                    .map(|f| {
                        let xy = [
                            (f.bbox[0] + f.bbox[2] * 0.5) as f64,
                            (f.bbox[1] + f.bbox[3] * 0.5) as f64,
                        ];
                        let ray = lens.head_ray(xy, [frame.header.width, frame.header.height])?;
                        Ok(ray.map(|ray| (f, control::bearing(&pose, ray))))
                    })
                    .filter_map(Result::transpose)
                    .collect::<anyhow::Result<_>>()?;
                if last_seen.is_none_or(|seen: f64| now() - seen > a.lost_after) {
                    predictor.clear();
                }
                let previous = predictor.last().map(|s| s.1);
                let selected = candidates.iter().min_by(|(fa, aa), (fb, ab)| {
                    if let Some(p) = previous {
                        let d = |v: &[f64; 2]| (v[0] - p[0]).powi(2) + (v[1] - p[1]).powi(2);
                        d(aa).total_cmp(&d(ab))
                    } else {
                        (fb.bbox[2] * fb.bbox[3]).total_cmp(&(fa.bbox[2] * fa.bbox[3]))
                    }
                });
                if let Some((_, angles)) = selected {
                    let t = frame.header.capture_mono_ns as f64 * 1e-9;
                    predictor.observe(t, *angles);
                    last_seen = Some(frame.header.capture_unix_ns as f64 * 1e-9);
                    last_header = Some(frame.header);
                }
                emit(
                    a,
                    serde_json::json!({"event":"observation","seq":stamp.1,"faces":faces.len(),"angles_deg":selected.map(|(_,v)|v.map(f64::to_degrees)),"detect_ms":began.elapsed().as_secs_f64()*1000.}),
                );
            }
            if now() - frame.header.capture_unix_ns as f64 * 1e-9 > a.max_frame_age {
                predictor.clear();
                last_seen = None;
                continue;
            }
            if last_seen.is_none_or(|seen| now() - seen > a.lost_after) {
                predictor.clear();
                last_seen = None;
                continue;
            }
            let header = last_header.context("no observation header")?;
            if last_sent.is_some_and(|sent| header.capture_mono_ns <= sent) {
                continue;
            }
            let capture_age = now() - header.capture_unix_ns as f64 * 1e-9;
            // Clock intervals for the fit are camera monotonic time; only this
            // age compensation crosses machines and assumes synchronized clocks.
            let aim = predictor
                .aim(
                    header.capture_mono_ns as f64 * 1e-9 + capture_age,
                    1.5 / a.hz,
                    2. * a.face_speed_deg.to_radians(),
                    [a.yaw_limit_deg.to_radians(), a.pitch_limit_deg.to_radians()],
                )
                .context("empty predictor")?;
            ensure!(
                requests.len() < 4,
                "four unacknowledged gotos; stop rather than queue stale movement"
            );
            let command = serde_json::json!({"target":{"head":control::orient(current.1.head_pose,aim),"body_yaw":current.1.joints.body_yaw,"antennas":current.1.joints.antennas},"duration_s":2./a.hz,"basis":GotoBasis{epoch:header.epoch,capture_mono_ns:header.capture_mono_ns},"max_age_ms":(a.max_frame_age*1000.).round() as u64,"camera_seq":header.seq,"capture_mono_ns":header.capture_mono_ns,"capture_unix_ns":header.capture_unix_ns});
            last_sent = Some(header.capture_mono_ns);
            let client = http.clone();
            let endpoint = format!("{base}/motion/goto");
            let (trace, seq) = (a.trace, header.seq);
            requests.push(thread::spawn(move || {
                let response = client
                    .post(endpoint)
                    .header("content-type", "application/json")
                    .body(command.to_string())
                    .send()?;
                if response.status() == reqwest::StatusCode::CONFLICT {
                    let body: serde_json::Value = serde_json::from_slice(&response.bytes()?)?;
                    // Refused at admission (an older or too old observation):
                    // no motion changed, which is the point. Cancelled: a newer
                    // goto took over. Anything else is unexpected.
                    if let Some(reason) = body.get("rejected") {
                        let reason: Rejection = serde_json::from_value(reason.clone())
                            .with_context(|| format!("unknown goto refusal: {body}"))?;
                        if trace {
                            println!("{}", serde_json::json!({"event":"refused","seq":seq,"reason":reason.as_str()}));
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
                serde_json::json!({"event":"goto","seq":header.seq,"target_deg":aim.map(f64::to_degrees),"capture_to_dispatch_ms":capture_age*1000.}),
            );
        }
        eprintln!("gaze stopped after {commands} commands; last bounded goto settles and holds");
        Ok(())
    })();
    stop.store(true, Ordering::Relaxed);
    let _ = state_reader.join();
    // Reader owns no motor authority and is terminated with this executable.
    // Do not block shutdown on an HTTP stream that may have stopped sending.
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
fn main() -> anyhow::Result<()> {
    run(&Args::parse())
}
