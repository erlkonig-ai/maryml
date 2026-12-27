//! Pure CPU control plane and TribleSpace `body intent` reader for `frankenmodel_reflex`.
//! No learned arithmetic lives here.

use anyhow::{Context, Result, ensure};
use anybytes::View;
use mary::model_collection::{open_model_collection, snapshot_model_collection_for};
use mary::persist::read_model_pile_snapshot_read_only;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use triblespace::core::attribute::Attribute;
use triblespace::core::collection::CollectionHandle;
use triblespace::core::inline::InlineEncoding;
use triblespace::core::metadata;
use triblespace::core::trible::Fragment;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::UTF8String;
use triblespace::prelude::inlineencodings::{Handle, NsTAIInterval};
use triblespace::prelude::*;

pub type Pose = [[f64; 4]; 4];

/// J1900 TAI offset to Unix 1970-01-01 UTC plus the 37 IERS leap seconds (2017–2026).
pub const UNIX_TO_TAI_NS: i128 = 2_208_988_837_000_000_000;

/// Foreign read-only Body schema IDs verbatim from `faculties/src/schemas/body.rs`
/// (pinned via `from_fragment_unchecked` so mary's `metadata_backfill` catalog stays
/// strictly mary-scoped).
pub const KIND_INTENT: Id = id_hex!("285A12E316AD15C9A6EA45969AB85A5C");
pub const INTENT_TEXT_ID: Id = id_hex!("C81A15C5C436CABC9328599858FA1B33");

fn pinned_foreign<S: InlineEncoding>(id: Id) -> Attribute<S> {
    Attribute::<S>::from_fragment_unchecked(Fragment::rooted(id, TribleSet::new()))
}

pub fn intent_text_attr() -> Attribute<Handle<UTF8String>> {
    pinned_foreign(INTENT_TEXT_ID)
}

/// Convert Unix epoch seconds to TAI nanoseconds matching `NsTAIInterval::Lower`.
pub fn tai_ns_from_unix_s(unix_s: f64) -> i128 {
    (unix_s * 1e9).round() as i128 + UNIX_TO_TAI_NS
}

/// Extract `[roll, pitch, yaw]` (radians) from Soma's `Rz(yaw) * Ry(pitch) * Rx(roll)` 4x4 `head_pose`.
///
/// Sign convention (matches both `gaze_reflex::control` and `mini_frankenmodel_realdesk`):
/// - `+yaw` turns head LEFT (`+Y`), `-yaw` turns head RIGHT (`-Y`);
/// - `+pitch` tilts head DOWN (`-Z`), `-pitch` tilts head UP (`+Z`).
pub fn pose_to_rpy(pose: &Pose) -> [f64; 3] {
    let pitch = (-pose[2][0]).clamp(-1.0, 1.0).asin();
    let yaw = pose[1][0].atan2(pose[0][0]);
    let roll = pose[2][1].atan2(pose[2][2]);
    [roll, pitch, yaw]
}

/// Build `Rz(yaw) * Ry(pitch)` preserving translation (matching `gaze_reflex::control::orient`).
pub fn orient(mut pose: Pose, angles_yaw_pitch: [f64; 2]) -> Pose {
    let (sy, cy) = angles_yaw_pitch[0].sin_cos();
    let (sp, cp) = angles_yaw_pitch[1].sin_cos();
    let rotation = [
        [cy * cp, -sy, cy * sp],
        [sy * cp, cy, sy * sp],
        [-sp, 0.0, cp],
    ];
    for r in 0..3 {
        pose[r][..3].copy_from_slice(&rotation[r]);
    }
    pose
}

/// Apply a model-predicted `(dpitch, dyaw)` delta to `current_pose` with proportional gain `kp`,
/// per-step delta clamping, and asymmetric absolute head-orientation limits.
///
/// Remember the sign convention: `-pitch` tilts head UP (`+Z`, where the Wireless Reachy's rear
/// ball-joint screws touch the shell around `~0.15 rad`), while `+pitch` tilts head DOWN (`-Z`).
/// Returns `([target_yaw_rad, target_pitch_rad], target_pose)`.
pub fn apply_delta_clamped(
    current_pose: Pose,
    dpitch_rad: f32,
    dyaw_rad: f32,
    kp: f64,
    max_step_rad: f64,
    yaw_limit_rad: f64,
    pitch_up_limit_rad: f64,
    pitch_down_limit_rad: f64,
) -> Result<([f64; 2], Pose)> {
    ensure!(
        dpitch_rad.is_finite() && dyaw_rad.is_finite(),
        "nonfinite model delta ({dpitch_rad}, {dyaw_rad})"
    );
    ensure!(
        kp.is_finite() && kp > 0.0 && max_step_rad.is_finite() && max_step_rad > 0.0,
        "invalid kp/max_step_rad"
    );
    ensure!(
        yaw_limit_rad.is_finite()
            && yaw_limit_rad >= 0.0
            && pitch_up_limit_rad.is_finite()
            && pitch_up_limit_rad >= 0.0
            && pitch_down_limit_rad.is_finite()
            && pitch_down_limit_rad >= 0.0,
        "invalid yaw/pitch limits"
    );
    let [_roll, cur_pitch, cur_yaw] = pose_to_rpy(&current_pose);
    ensure!(
        cur_pitch.is_finite() && cur_yaw.is_finite(),
        "nonfinite current pose angles"
    );
    let step_pitch = (kp * dpitch_rad as f64).clamp(-max_step_rad, max_step_rad);
    let step_yaw = (kp * dyaw_rad as f64).clamp(-max_step_rad, max_step_rad);
    let target_yaw = (cur_yaw + step_yaw).clamp(-yaw_limit_rad, yaw_limit_rad);
    let target_pitch = (cur_pitch + step_pitch).clamp(-pitch_up_limit_rad, pitch_down_limit_rad);
    let target_pose = orient(current_pose, [target_yaw, target_pitch]);
    Ok(([target_yaw, target_pitch], target_pose))
}

/// How zero-shot Pass-0 attention pointing turns a pixel into a head-frame ray.
pub enum Lens {
    /// The camera's own calibration, as Soma serves it on `/camera/calibration`.
    Calibrated(soma_client::camera_model::CameraCalibration),
    /// Linear field-of-view fallback `[horizontal_rad, vertical_rad]`.
    Linear([f64; 2]),
}

impl Lens {
    /// Head-frame ray `(forward +X, left +Y, up +Z)` through continuous pixel
    /// coordinates `xy` in a `size = [width, height]` frame.
    pub fn head_ray(&self, xy: [f64; 2], size: [u32; 2]) -> Result<Option<[f64; 3]>> {
        ensure!(size[0] > 0 && size[1] > 0, "empty frame size {size:?}");
        match self {
            Lens::Linear(fov) => Ok(Some([
                1.0,
                -(2.0 * xy[0] / size[0] as f64 - 1.0) * (fov[0] / 2.0).tan(),
                -(2.0 * xy[1] / size[1] as f64 - 1.0) * (fov[1] / 2.0).tan(),
            ])),
            Lens::Calibrated(c) => {
                ensure!(
                    [c.width, c.height] == size,
                    "camera calibration is for {}x{} frames, this frame is {}x{}",
                    c.width,
                    c.height,
                    size[0],
                    size[1]
                );
                Ok(c.unproject(xy[0] - 0.5, xy[1] - 0.5)
                    .map(|p| [1.0, -p[0], -p[1]]))
            }
        }
    }
}

/// Convert a head-frame ray `(forward +X, left +Y, up +Z)` into `(dpitch_rad, dyaw_rad)`
/// matching [`apply_delta_clamped`]: `+yaw` turns left, `+pitch` tilts down, `-pitch` tilts up.
pub fn ray_to_head_delta(ray: [f64; 3]) -> Result<(f32, f32)> {
    ensure!(
        ray.iter().all(|v| v.is_finite()) && ray[0] > 0.0,
        "invalid head ray {ray:?}"
    );
    let dyaw = ray[1].atan2(ray[0]) as f32;
    let dpitch = (-ray[2]).atan2(ray[0].hypot(ray[1])) as f32;
    Ok((dpitch, dyaw))
}

/// Configuration for depth-compensated binocular gaze aiming in `frankenmodel_reflex`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StereoAimConfig {
    /// Maximum allowed sensor timestamp separation `|left_ns - right_ns|` (ms).
    pub max_skew_ms: f64,
    /// Maximum allowed head-motion angular disparity during `skew_ms` (radians).
    pub max_motion_error_rad: f64,
    /// Epipolar ZNCC patch-matching parameters (`soma_client::stereo`).
    pub match_cfg: soma_client::stereo::StereoMatchConfig,
}

impl Default for StereoAimConfig {
    fn default() -> Self {
        Self {
            max_skew_ms: 5.0,
            max_motion_error_rad: 0.01,
            match_cfg: soma_client::stereo::StereoMatchConfig::default(),
        }
    }
}

/// Explicit reason [`aim_binocular_pixel`] fell back to monocular left-eye aiming.
#[derive(Clone, Debug, PartialEq)]
pub enum StereoFallbackReason {
    /// Frame pair timestamp separation or angular motion exceeded budget.
    PairSkewExceeded {
        skew_ms: f64,
        motion_error_rad: f64,
    },
    /// Curved-epipolar ZNCC patch matching or triangulation rejected the target.
    MatchRejected(String),
    /// Target lay inside the binocular eye-offset deadzone around the head rotation axis.
    AimSolverRejected(String),
}

/// Outcome of aiming at a continuous left-eye target pixel `left_xy` with a
/// calibrated binocular [`soma_client::stereo::StereoRig`].
#[derive(Clone, Debug, PartialEq)]
pub enum StereoAimOutcome {
    /// Depth-compensated parallax-free aiming succeeded.
    Binocular {
        matched: soma_client::stereo::StereoMatch,
        solution: soma_client::stereo::AimSolution,
        timing: soma_client::stereo::StereoPairTiming,
        dpitch_rad: f32,
        dyaw_rad: f32,
    },
    /// Stereo check or match was rejected; caller receives exact monocular left-eye delta.
    FallbackMonocular {
        reason: StereoFallbackReason,
        dpitch_rad: f32,
        dyaw_rad: f32,
    },
}

impl StereoAimOutcome {
    /// `(dpitch_rad, dyaw_rad)` ready for [`apply_delta_clamped`].
    pub fn delta_pitch_yaw(&self) -> (f32, f32) {
        match *self {
            Self::Binocular {
                dpitch_rad,
                dyaw_rad,
                ..
            }
            | Self::FallbackMonocular {
                dpitch_rad,
                dyaw_rad,
                ..
            } => (dpitch_rad, dyaw_rad),
        }
    }
}

fn wrap_angle_diff(target: f64, current: f64) -> f64 {
    let mut d = target - current;
    while d > std::f64::consts::PI {
        d -= 2.0 * std::f64::consts::PI;
    }
    while d < -std::f64::consts::PI {
        d += 2.0 * std::f64::consts::PI;
    }
    d
}

/// Aim a binocular head at continuous left-eye pixel `left_xy` (matching
/// [`Lens::head_ray`]: pixel `(0, 0)` has centre `(0.5, 0.5)`), using
/// [`soma_client::stereo`] for timestamp-skew gating, curved-epipolar ZNCC
/// triangulation, and depth-compensated parallax-free aiming.
///
/// Whenever synchronization skew exceeds budget or the target lacks unique
/// binocular texture, falls back cleanly and explicitly to monocular left-eye
/// calibrated ray aiming without failing the reflex step.
#[allow(clippy::too_many_arguments)]
pub fn aim_binocular_pixel(
    rig: &soma_client::stereo::StereoRig,
    left: &soma_client::gaze::Gray<'_>,
    right: &soma_client::gaze::Gray<'_>,
    left_xy: [f64; 2],
    left_ts_ns: u64,
    right_ts_ns: u64,
    head_angular_speed_rad_s: f64,
    current_pose: &Pose,
    cfg: &StereoAimConfig,
) -> Result<StereoAimOutcome> {
    ensure!(
        cfg.max_motion_error_rad.is_finite() && cfg.max_motion_error_rad >= 0.0,
        "max_motion_error_rad must be finite and nonnegative"
    );
    let left_size = [left.width as u32, left.height as u32];
    let mono_ray = Lens::Calibrated(rig.left.clone())
        .head_ray(left_xy, left_size)?
        .ok_or_else(|| anyhow::anyhow!("left pixel {left_xy:?} could not be unprojected"))?;
    let (mono_dpitch, mono_dyaw) = ray_to_head_delta(mono_ray)?;

    let timing = soma_client::stereo::check_pair_skew_ns(
        left_ts_ns,
        right_ts_ns,
        cfg.max_skew_ms,
        head_angular_speed_rad_s,
    )?;
    if !timing.within_budget || timing.motion_error_rad > cfg.max_motion_error_rad {
        return Ok(StereoAimOutcome::FallbackMonocular {
            reason: StereoFallbackReason::PairSkewExceeded {
                skew_ms: timing.skew_ms,
                motion_error_rad: timing.motion_error_rad,
            },
            dpitch_rad: mono_dpitch,
            dyaw_rad: mono_dyaw,
        });
    }

    let left_px = [left_xy[0] - 0.5, left_xy[1] - 0.5];
    let matched = match soma_client::stereo::match_stereo_patch(
        rig,
        left,
        right,
        left_px,
        &cfg.match_cfg,
    ) {
        Ok(m) => m,
        Err(err) => {
            return Ok(StereoAimOutcome::FallbackMonocular {
                reason: StereoFallbackReason::MatchRejected(format!("{err:#}")),
                dpitch_rad: mono_dpitch,
                dyaw_rad: mono_dyaw,
            });
        }
    };

    let solution = match soma_client::stereo::aim_head_at_point_in_head(
        rig,
        matched.point.point_in_head,
        current_pose,
    ) {
        Ok(sol) => sol,
        Err(err) => {
            return Ok(StereoAimOutcome::FallbackMonocular {
                reason: StereoFallbackReason::AimSolverRejected(format!("{err:#}")),
                dpitch_rad: mono_dpitch,
                dyaw_rad: mono_dyaw,
            });
        }
    };

    let [_roll, cur_pitch, cur_yaw] = pose_to_rpy(current_pose);
    ensure!(
        cur_pitch.is_finite() && cur_yaw.is_finite(),
        "nonfinite current head pose pitch={cur_pitch} yaw={cur_yaw}"
    );
    let dyaw_rad = wrap_angle_diff(solution.angles[0], cur_yaw) as f32;
    let dpitch_rad = wrap_angle_diff(solution.angles[1], cur_pitch) as f32;

    Ok(StereoAimOutcome::Binocular {
        matched,
        solution,
        timing,
        dpitch_rad,
        dyaw_rad,
    })
}

/// Average Pass-0 global attention visits (`[L05_p0, L11_p0, L17_p0]`) over a `gh x gw`
/// patch grid and return `(u_norm, v_norm, mass_sum, max_patch)`.
///
/// Shared Pass-0 gaze readout delegating directly to
/// [`mary::models::inkling2_loop::attention_pointer::readout_pass0_visits`]
/// (`AttentionPointerConfig::gaze_default()`, causal lag-1 alignment on `L5`/`L11`
/// + `L17`, `3x3` quarter-max centroid, unpadded `(img_w, img_h)` mapping).
pub fn pass0_gaze_uv(
    l5: &[f32],
    l11: &[f32],
    l17: &[f32],
    gh: usize,
    gw: usize,
    tile: usize,
    img_w: usize,
    img_h: usize,
) -> Result<(f32, f32, f32, f32)> {
    ensure!(
        tile > 0 && img_w > 0 && img_h > 0,
        "invalid tile/image geometry tile={tile} {img_w}x{img_h}"
    );
    let pt = mary::models::inkling2_loop::attention_pointer::readout_pass0_visits(
        l5,
        l11,
        l17,
        None,
        (gh, gw),
        Some((img_w, img_h, tile)),
        mary::models::inkling2_loop::attention_pointer::AttentionPointerConfig::gaze_default(),
    )?;
    Ok((pt.u, pt.v, pt.total_p0_mass, pt.peak_p0_mass))
}

/// Normalize a free-form `body intent` string into `(prefix, target_noun, suffix)`
/// so `ids` carries the full instruction while `query_range` can focus strictly on
/// the target noun tokens (avoiding boilerplate `"Look at the "` border sinks).
pub fn split_attention_cue(raw: &str) -> (String, String, String) {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    for lead in [
        "look at the ",
        "look at ",
        "watch the ",
        "watch ",
        "find the ",
        "find ",
        "focus on the ",
        "focus on ",
        "gaze at the ",
        "gaze at ",
        "track the ",
        "track ",
        "turn to the ",
        "turn to ",
    ] {
        if lower.starts_with(lead) && trimmed.len() > lead.len() {
            let prefix = trimmed[..lead.len()].to_string();
            let rest = trimmed[lead.len()..].trim();
            let (noun, suffix) = match rest.strip_suffix(['.', '!', '?']) {
                Some(n) if !n.is_empty() => (n.to_string(), rest[n.len()..].to_string()),
                _ => (rest.to_string(), ".".to_string()),
            };
            return (prefix, noun, suffix);
        }
    }
    let (noun, suffix) = match trimmed.strip_suffix(['.', '!', '?']) {
        Some(n) if !n.is_empty() => (n.to_string(), trimmed[n.len()..].to_string()),
        _ => (trimmed.to_string(), ".".to_string()),
    };
    ("Look at the ".to_string(), noun, suffix)
}

/// Convenience wrapper joining [`split_attention_cue`] into one full sentence.
pub fn format_attention_cue(raw: &str) -> String {
    let (p, n, s) = split_attention_cue(raw);
    format!("{p}{n}{s}")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntentRecord {
    pub id: Id,
    pub tai_ns: i128,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum HoldReason {
    NoIntent,
    Expired { age_s: f64 },
    RestCommand(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum ActiveIntent {
    Active { text: String, age_s: Option<f64> },
    Hold(HoldReason),
}

/// Classify a literal CLI `--intent` string (no pile ID or TTL required).
pub fn classify_literal_intent(text: &str) -> ActiveIntent {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return ActiveIntent::Hold(HoldReason::RestCommand(String::new()));
    }
    let lower = trimmed.to_ascii_lowercase();
    let stripped = lower.trim_end_matches(|c: char| matches!(c, '.' | '!' | '?'));
    if matches!(stripped, "hold" | "hold still" | "rest" | "stop" | "sleep" | "none") {
        return ActiveIntent::Hold(HoldReason::RestCommand(trimmed.to_string()));
    }
    ActiveIntent::Active {
        text: trimmed.to_string(),
        age_s: None,
    }
}

/// Classify a sparse `IntentRecord` against wall-clock TAI time and optional expiry TTL.
/// Empty text or explicit rest/hold/stop/sleep directives transition cleanly to `Hold`.
pub fn classify_intent(
    record: Option<&IntentRecord>,
    now_tai_ns: i128,
    ttl_s: Option<f64>,
) -> ActiveIntent {
    let Some(rec) = record else {
        return ActiveIntent::Hold(HoldReason::NoIntent);
    };
    let ActiveIntent::Active { text, .. } = classify_literal_intent(&rec.text) else {
        return classify_literal_intent(&rec.text);
    };
    let age_s = (now_tai_ns - rec.tai_ns) as f64 * 1e-9;
    if let Some(ttl) = ttl_s {
        if !ttl.is_finite() || age_s > ttl {
            return ActiveIntent::Hold(HoldReason::Expired { age_s });
        }
    }
    ActiveIntent::Active {
        text,
        age_s: Some(age_s),
    }
}

/// Read the latest `KIND_INTENT` observation from a TribleSpace pile collection (read-only),
/// matching `faculties::body`'s canonical ordering: greatest `(metadata::created_at.lower, id)`.
pub fn latest_intent_from_pile(
    pile_path: &Path,
    collection: CollectionHandle,
) -> Result<Option<IntentRecord>> {
    let store = read_model_pile_snapshot_read_only(pile_path)
        .with_context(|| format!("open intent pile {}", pile_path.display()))?;
    let opened = open_model_collection(&store, collection)?;
    let snap = snapshot_model_collection_for(&store, opened)?;
    let facts = snap.facts();
    let text_attr = intent_text_attr();

    let mut best: Option<(i128, Id, Inline<Handle<UTF8String>>)> = None;
    for (intent_id, text_h, created) in find!(
        (i: Id, th: Inline<Handle<UTF8String>>, t: Inline<NsTAIInterval>),
        pattern!(facts, [{
            ?i @
                metadata::tag: &KIND_INTENT,
                text_attr: ?th,
                metadata::created_at: ?t,
        }])
    ) {
        let Ok((lower_ns, _)): Result<(i128, i128), _> = created.try_from_inline() else {
            continue;
        };
        let key = (lower_ns, intent_id);
        if best.as_ref().is_none_or(|b| key > (b.0, b.1)) {
            best = Some((lower_ns, intent_id, text_h));
        }
    }

    let Some((tai_ns, id, text_h)) = best else {
        return Ok(None);
    };
    let text: View<str> = store
        .get(text_h)
        .map_err(|e| anyhow::anyhow!("read intent text {id:X}: {e}"))?;
    Ok(Some(IntentRecord {
        id,
        tai_ns,
        text: text.to_string(),
    }))
}

/// Zero-flock-when-idle pile watcher: checks `metadata().len()` first and only reopens
/// the pile read-only when bytes have actually been appended.
pub struct IntentWatcher {
    pile_path: PathBuf,
    collection: CollectionHandle,
    last_len: Option<u64>,
    cached: Option<IntentRecord>,
    pub reopens: u64,
}

impl IntentWatcher {
    pub fn new(pile_path: PathBuf, collection: CollectionHandle) -> Self {
        Self {
            pile_path,
            collection,
            last_len: None,
            cached: None,
            reopens: 0,
        }
    }

    pub fn cached(&self) -> Option<&IntentRecord> {
        self.cached.as_ref()
    }

    pub fn poll(&mut self) -> Result<Option<&IntentRecord>> {
        let len = std::fs::metadata(&self.pile_path)
            .with_context(|| format!("stat intent pile {}", self.pile_path.display()))?
            .len();
        if self.last_len != Some(len) {
            self.cached = latest_intent_from_pile(&self.pile_path, self.collection)?;
            self.last_len = Some(len);
            self.reopens += 1;
        }
        Ok(self.cached.as_ref())
    }
}

/// Strictly parse the output of `erlkonig call body_intent_get --json '{"include_meta":true}'`.
/// Expects either exact `"none"` or:
///   id: <32-hex>
///   tai_ns: <i128>
///   created_at: <ISO8601>
///   <blank line>
///   <verbatim text>
pub fn parse_owner_intent_meta(raw: &str) -> Result<Option<IntentRecord>> {
    let body = raw
        .strip_suffix("\r\n")
        .or_else(|| raw.strip_suffix('\n'))
        .unwrap_or(raw);
    if body == "none" {
        return Ok(None);
    }
    let (l_id, rest) = body
        .split_once('\n')
        .context("malformed owner intent: missing id line")?;
    let (l_tai, rest) = rest
        .split_once('\n')
        .context("malformed owner intent: missing tai_ns line")?;
    let (l_created, rest) = rest
        .split_once('\n')
        .context("malformed owner intent: missing created_at line")?;
    let (sep, text) = rest
        .split_once('\n')
        .context("malformed owner intent: missing header/body separator")?;
    let id_hex = l_id
        .trim_end_matches('\r')
        .strip_prefix("id: ")
        .context("malformed owner intent: expected 'id: ' prefix")?;
    ensure!(
        id_hex.len() == 32,
        "malformed owner intent: id must be 32 hex chars, got {}",
        id_hex.len()
    );
    let id = Id::from_hex(id_hex).context("malformed owner intent: invalid id hex")?;
    let tai_str = l_tai
        .trim_end_matches('\r')
        .strip_prefix("tai_ns: ")
        .context("malformed owner intent: expected 'tai_ns: ' prefix")?;
    let tai_ns: i128 = tai_str
        .parse()
        .context("malformed owner intent: invalid tai_ns integer")?;
    let created = l_created
        .trim_end_matches('\r')
        .strip_prefix("created_at: ")
        .context("malformed owner intent: expected 'created_at: ' prefix")?;
    ensure!(
        !created.trim().is_empty(),
        "malformed owner intent: empty created_at"
    );
    ensure!(
        sep.trim_end_matches('\r').is_empty(),
        "malformed owner intent: expected blank line after headers"
    );
    Ok(Some(IntentRecord {
        id,
        tai_ns,
        text: text.to_owned(),
    }))
}

#[derive(Default)]
struct OwnerPollState {
    cached: Option<IntentRecord>,
    polls: u64,
    consecutive_errors: u64,
    total_errors: u64,
    last_error: Option<String>,
}

/// Non-blocking background poller reading `body_intent_get` through the running Erlkonig owner
/// (`erlkonig call`, zero direct opens of the 780 GB live `self.pile`). On transient owner error,
/// retains the last cached record so `classify_intent`'s TTL expiry fails safe to `Hold(Expired)`.
pub struct OwnerIntentWatcher {
    state: Arc<Mutex<OwnerPollState>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl OwnerIntentWatcher {
    pub fn spawn(
        erlkonig_bin: PathBuf,
        url: String,
        data_dir: PathBuf,
        workspace: String,
        poll_interval: Duration,
    ) -> Self {
        let state = Arc::new(Mutex::new(OwnerPollState::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let st = Arc::clone(&state);
        let st_stop = Arc::clone(&stop);
        let worker = thread::spawn(move || {
            let sleep_slice = Duration::from_millis(20);
            while !st_stop.load(Ordering::Relaxed) {
                let res = poll_owner_once(&erlkonig_bin, &url, &data_dir, &workspace);
                if let Ok(mut guard) = st.lock() {
                    match res {
                        Ok(rec) => {
                            guard.cached = rec;
                            guard.polls += 1;
                            guard.consecutive_errors = 0;
                            guard.last_error = None;
                        }
                        Err(err) => {
                            guard.consecutive_errors += 1;
                            guard.total_errors += 1;
                            guard.last_error = Some(format!("{err:#}"));
                        }
                    }
                }
                let mut waited = Duration::ZERO;
                while waited < poll_interval && !st_stop.load(Ordering::Relaxed) {
                    let step = (poll_interval - waited).min(sleep_slice);
                    thread::sleep(step);
                    waited += step;
                }
            }
        });
        Self {
            state,
            stop,
            worker: Some(worker),
        }
    }

    pub fn snapshot(&self) -> (Option<IntentRecord>, u64, u64, Option<String>) {
        match self.state.lock() {
            Ok(g) => (
                g.cached.clone(),
                g.polls,
                g.total_errors,
                g.last_error.clone(),
            ),
            Err(_) => (None, 0, 1, Some("owner intent state mutex poisoned".into())),
        }
    }
}

impl Drop for OwnerIntentWatcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Decode `erlkonig call body_intent_get --output json` envelope (`{"content":[...],"isError":false}`)
/// and parse the exact lossless `Part::Text` stream without plain-stdout trailing newline padding.
pub fn parse_owner_intent_call_json(raw_json: &str) -> Result<Option<IntentRecord>> {
    let val: serde_json::Value =
        serde_json::from_str(raw_json).context("parse erlkonig call --output json envelope")?;
    ensure!(
        !val.get("isError").and_then(|v| v.as_bool()).unwrap_or(false),
        "erlkonig call body_intent_get returned isError=true"
    );
    let parts = val
        .get("content")
        .and_then(|v| v.as_array())
        .context("malformed erlkonig call envelope: missing content array")?;
    let mut combined = String::new();
    for part in parts {
        if part.get("type").and_then(|v| v.as_str()) == Some("text") {
            let text = part
                .get("text")
                .and_then(|v| v.as_str())
                .context("malformed text content part")?;
            combined.push_str(text);
        }
    }
    parse_owner_intent_meta(&combined)
}

fn poll_owner_once(
    erlkonig_bin: &Path,
    url: &str,
    data_dir: &Path,
    workspace: &str,
) -> Result<Option<IntentRecord>> {
    let out = Command::new(erlkonig_bin)
        .args(["call", "body_intent_get", "--data-dir"])
        .arg(data_dir)
        .args([
            "--url",
            url,
            "--workspace",
            workspace,
            "--output",
            "json",
            "--json",
        ])
        .arg(r#"{"include_meta":true}"#)
        .output()
        .with_context(|| format!("spawn {}", erlkonig_bin.display()))?;
    ensure!(
        out.status.success(),
        "erlkonig call body_intent_get exited {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr).trim()
    );
    let stdout = String::from_utf8(out.stdout).context("body_intent_get stdout is not UTF-8")?;
    parse_owner_intent_call_json(&stdout)
}

pub enum IntentSource {
    Pile(IntentWatcher),
    Owner(OwnerIntentWatcher),
}

impl IntentSource {
    pub fn poll_snapshot(&mut self, poll_due: bool) -> Result<(Option<IntentRecord>, u64, u64)> {
        match self {
            IntentSource::Pile(w) => {
                if poll_due {
                    let _ = w.poll()?;
                }
                Ok((w.cached().cloned(), w.reopens, 0))
            }
            IntentSource::Owner(w) => {
                let (rec, polls, errs, _last) = w.snapshot();
                Ok((rec, polls, errs))
            }
        }
    }

    pub fn reopens_or_polls(&self) -> u64 {
        match self {
            IntentSource::Pile(w) => w.reopens,
            IntentSource::Owner(w) => w.snapshot().1,
        }
    }

    pub fn poll_errors(&self) -> u64 {
        match self {
            IntentSource::Pile(_) => 0,
            IntentSource::Owner(w) => w.snapshot().2,
        }
    }
}

pub use mary::models::inkling2_loop::video_stream::patch_cosine_distances;

/// Decision returned by [`NoveltyGate::check`] before launching Pass-0 attention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NoveltyCheck {
    /// Run full Pass-0 attention (`probe_image_attention_pass0`) on the already-projected ViT grid.
    RunPass0 {
        reason: &'static str,
        mean_cos_dist: Option<f32>,
        max_cos_dist: Option<f32>,
    },
    /// Scene stayed below the exposure-invariant ViT novelty threshold since the settled
    /// Pass-0 reference; skip Pass-0 and hold gaze steady without mutating the reference.
    HoldStatic {
        mean_cos_dist: f32,
        max_cos_dist: f32,
    },
}

/// Outcome of tick precheck ordering state-observation invalidation BEFORE frame staleness or
/// duplicate-sequence filtering (`91d23058`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TickPrecheck {
    Stale,
    Duplicate,
    TorqueOff,
    Proceed,
}

/// Apply state-observation `NoveltyGate` invalidation BEFORE frame staleness or duplicate-sequence
/// filtering so a fresh `/state` reading with `torque == false` (when `!dry_run`) always clears
/// carried settlement even if the camera is still serving a duplicate or stale frame.
#[allow(clippy::too_many_arguments)]
pub fn precheck_tick(
    frame_age_ok: bool,
    state_fresh: bool,
    has_pose: bool,
    torque_on: bool,
    dry_run: bool,
    stamp: (u64, u64),
    consumed: &mut Option<(u64, u64)>,
    novelty: Option<&mut NoveltyGate>,
) -> TickPrecheck {
    if state_fresh && !torque_on && !dry_run {
        if let Some(ng) = novelty {
            ng.invalidate();
        }
    }
    if !frame_age_ok || !state_fresh || !has_pose {
        return TickPrecheck::Stale;
    }
    if *consumed == Some(stamp) {
        return TickPrecheck::Duplicate;
    }
    *consumed = Some(stamp);
    if !torque_on && !dry_run {
        return TickPrecheck::TorqueOff;
    }
    TickPrecheck::Proceed
}

/// Settle-aware exposure-invariant ViT novelty gate for `frankenmodel_reflex`.
///
/// Reuses the exact `[gh * gw, hidden]` projected ViT grid produced by `MiniModel::project_images`
/// right before `probe_image_attention_pass0` (zero second ViT pass, zero extra model weights).
/// Only skips Pass-0 when the previous Pass-0 tick either settled on target (`|dpitch|, |dyaw| <= settle_deg`)
/// or abstained on an absent target (`HOLD_ATTN`), AND neither cue nor camera epoch nor grid changed,
/// AND `max_p (1 - cos(cur_p, ref_p)) < max_cos_threshold`, AND `consecutive_skips < max_hold_ticks`
/// (when `max_hold_ticks` is `Some`). Never mutates `ref_feats` on `HoldStatic` or on a periodic
/// `hold_expired` recheck that remains settled/`HOLD_ATTN`, so slow motion/drift accumulates cleanly
/// against the original anchor while stopped sub-threshold entrances are bounded to `<= max_hold_ticks`.
#[derive(Clone, Debug)]
pub struct NoveltyGate {
    max_cos_threshold: f32,
    settle_deg: f64,
    max_hold_ticks: Option<u32>,
    consecutive_skips: u32,
    ref_feats: Option<Vec<f32>>,
    ref_grid: Option<(usize, usize)>,
    ref_hidden: usize,
    ref_epoch: Option<u64>,
    ref_cue: Option<String>,
    settled: bool,
}

impl NoveltyGate {
    pub fn new(
        max_cos_threshold: f32,
        settle_deg: f64,
        max_hold_ticks: Option<u32>,
    ) -> Result<Self> {
        ensure!(
            max_cos_threshold.is_finite() && (0.0..=2.0).contains(&max_cos_threshold),
            "novelty_max_cos ({max_cos_threshold}) must be finite in [0.0, 2.0]"
        );
        ensure!(
            settle_deg.is_finite() && settle_deg >= 0.0 && settle_deg < 90.0,
            "novelty_settle_deg ({settle_deg}) must be finite in [0.0, 90.0)"
        );
        Ok(Self {
            max_cos_threshold,
            settle_deg,
            max_hold_ticks: max_hold_ticks.filter(|&n| n > 0),
            consecutive_skips: 0,
            ref_feats: None,
            ref_grid: None,
            ref_hidden: 0,
            ref_epoch: None,
            ref_cue: None,
            settled: false,
        })
    }

    pub fn settle_deg(&self) -> f64 {
        self.settle_deg
    }

    pub fn max_hold_ticks(&self) -> Option<u32> {
        self.max_hold_ticks
    }

    /// Clear carried reference (e.g., on `HOLD_INTENT` or `HOLD_TORQUE_OFF`) so the first
    /// active frame on resume always runs Pass-0.
    pub fn invalidate(&mut self) {
        self.consecutive_skips = 0;
        self.ref_feats = None;
        self.ref_grid = None;
        self.ref_hidden = 0;
        self.ref_epoch = None;
        self.ref_cue = None;
        self.settled = false;
    }

    /// Check whether `feats` requires running Pass-0 or can safely hold static.
    /// Increments `consecutive_skips` on `HoldStatic` without mutating `ref_feats`; forces a
    /// periodic `hold_expired` Pass-0 recheck once `consecutive_skips >= max_hold_ticks`.
    pub fn check(
        &mut self,
        feats: &[f32],
        grid: (usize, usize),
        hidden: usize,
        epoch: u64,
        cue: &str,
    ) -> Result<NoveltyCheck> {
        let Some(ref_feats) = self.ref_feats.as_deref() else {
            return Ok(NoveltyCheck::RunPass0 {
                reason: "initial",
                mean_cos_dist: None,
                max_cos_dist: None,
            });
        };
        if self.ref_epoch != Some(epoch) {
            return Ok(NoveltyCheck::RunPass0 {
                reason: "epoch_changed",
                mean_cos_dist: None,
                max_cos_dist: None,
            });
        }
        if self.ref_cue.as_deref() != Some(cue) {
            return Ok(NoveltyCheck::RunPass0 {
                reason: "cue_changed",
                mean_cos_dist: None,
                max_cos_dist: None,
            });
        }
        if self.ref_grid != Some(grid) || self.ref_hidden != hidden {
            return Ok(NoveltyCheck::RunPass0 {
                reason: "grid_changed",
                mean_cos_dist: None,
                max_cos_dist: None,
            });
        }
        let (_, mean_cos_dist, max_cos_dist) = patch_cosine_distances(ref_feats, feats, hidden)?;
        if !self.settled {
            return Ok(NoveltyCheck::RunPass0 {
                reason: "unsettled",
                mean_cos_dist: Some(mean_cos_dist),
                max_cos_dist: Some(max_cos_dist),
            });
        }
        if !max_cos_dist.is_finite() || max_cos_dist >= self.max_cos_threshold {
            return Ok(NoveltyCheck::RunPass0 {
                reason: "motion",
                mean_cos_dist: Some(mean_cos_dist),
                max_cos_dist: Some(max_cos_dist),
            });
        }
        if self
            .max_hold_ticks
            .is_some_and(|cap| self.consecutive_skips >= cap)
        {
            return Ok(NoveltyCheck::RunPass0 {
                reason: "hold_expired",
                mean_cos_dist: Some(mean_cos_dist),
                max_cos_dist: Some(max_cos_dist),
            });
        }
        self.consecutive_skips = self.consecutive_skips.saturating_add(1);
        Ok(NoveltyCheck::HoldStatic {
            mean_cos_dist,
            max_cos_dist,
        })
    }

    /// Record the projected grid and settle state after a Pass-0 evaluation.
    ///
    /// When `preserve_existing_anchor` is true (periodic `hold_expired` recheck that remained
    /// settled or `HOLD_ATTN`), resets `consecutive_skips = 0` WITHOUT overwriting `ref_feats`
    /// so slow gradual drift keeps accumulating against the original anchor.
    pub fn record_pass0(
        &mut self,
        feats: Vec<f32>,
        grid: (usize, usize),
        hidden: usize,
        epoch: u64,
        cue: &str,
        settled: bool,
        preserve_existing_anchor: bool,
    ) {
        self.consecutive_skips = 0;
        if preserve_existing_anchor
            && settled
            && self.ref_feats.is_some()
            && self.ref_grid == Some(grid)
            && self.ref_hidden == hidden
            && self.ref_epoch == Some(epoch)
            && self.ref_cue.as_deref() == Some(cue)
        {
            self.settled = true;
            return;
        }
        self.ref_feats = Some(feats);
        self.ref_grid = Some(grid);
        self.ref_hidden = hidden;
        self.ref_epoch = Some(epoch);
        self.ref_cue = Some(cue.to_string());
        self.settled = settled;
    }
}

/// Return `true` when the visual error `(dpitch, dyaw)` is within `settle_deg` AND
/// the robot's measured head pose has not moved significantly (`<= 0.5°` in yaw and pitch)
/// between frame capture and the latest state read, AND the frame is fresh (`!stale`).
///
/// Settlement is therefore established strictly from actual measured vision + measured pose,
/// never from an issued goto command (which may later go stale, clamp, or be refused).
pub fn is_visually_settled(
    dpitch_rad: f32,
    dyaw_rad: f32,
    cap_pose: &Pose,
    current_pose: &Pose,
    settle_deg: f64,
    stale: bool,
) -> bool {
    if stale || !dpitch_rad.is_finite() || !dyaw_rad.is_finite() {
        return false;
    }
    let vis_ok = (dpitch_rad as f64).to_degrees().abs() <= settle_deg
        && (dyaw_rad as f64).to_degrees().abs() <= settle_deg;
    if !vis_ok {
        return false;
    }
    let [_, cap_p, cap_y] = pose_to_rpy(cap_pose);
    let [_, cur_p, cur_y] = pose_to_rpy(current_pose);
    let still_deg = 0.5_f64;
    (cur_p - cap_p).to_degrees().abs() <= still_deg
        && (cur_y - cap_y).to_degrees().abs() <= still_deg
}

#[cfg(test)]
mod tests {
    use super::*;
    use triblespace::prelude::inlineencodings::NsTAIInterval;

    const ID_POSE: Pose = [
        [1., 0., 0., 0.01],
        [0., 1., 0., -0.02],
        [0., 0., 1., 0.03],
        [0., 0., 0., 1.],
    ];

    fn tai_interval(ns: i128) -> Inline<NsTAIInterval> {
        let sign = 1u128 << 127;
        let be = ((ns as u128) ^ sign).to_be_bytes();
        let mut raw = [0u8; 32];
        raw[0..16].copy_from_slice(&be);
        raw[16..32].copy_from_slice(&be);
        Inline::new(raw)
    }

    #[test]
    fn pose_to_rpy_roundtrips_orient_exact() {
        for yaw in [-0.6_f64, -0.25, 0.0, 0.31, 0.65] {
            for pitch in [-0.35_f64, -0.1, 0.0, 0.14, 0.3] {
                let p = orient(ID_POSE, [yaw, pitch]);
                let [r, pi, ya] = pose_to_rpy(&p);
                assert!(r.abs() < 1e-12, "roll={r}");
                assert!((pi - pitch).abs() < 1e-12, "pitch {pi} != {pitch}");
                assert!((ya - yaw).abs() < 1e-12, "yaw {ya} != {yaw}");
                // Translation preserved
                assert_eq!(p[0][3], ID_POSE[0][3]);
                assert_eq!(p[1][3], ID_POSE[1][3]);
                assert_eq!(p[2][3], ID_POSE[2][3]);
            }
        }
    }

    #[test]
    fn delta_sign_matches_camera_ray_convention() {
        // Right target -> dyaw < 0 -> optical axis (+X in head frame) rotates to -Y in world
        let ([y, _], p_right) =
            apply_delta_clamped(ID_POSE, 0.0, -0.2, 1.0, 0.5, 0.8, 0.5, 0.5).unwrap();
        assert!(y < 0.0);
        assert!(p_right[1][0] < 0.0, "expected world Y < 0 when looking right");
        // Lower target -> dpitch > 0 -> optical axis (+X in head frame) rotates to -Z in world
        let ([_, pi], p_down) =
            apply_delta_clamped(ID_POSE, 0.2, 0.0, 1.0, 0.5, 0.8, 0.5, 0.5).unwrap();
        assert!(pi > 0.0);
        assert!(p_down[2][0] < 0.0, "expected world Z < 0 when looking down");
    }

    #[test]
    fn apply_delta_respects_step_and_absolute_limits() {
        let start = orient(ID_POSE, [0.5, -0.2]);
        let ([y, p], _) =
            apply_delta_clamped(start, -0.8, 0.8, 0.75, 0.15, 0.6, 0.3, 0.3).unwrap();
        assert!((y - 0.6).abs() < 1e-12, "clamped to yaw limit: {y}");
        assert!((p - (-0.3)).abs() < 1e-12, "clamped to pitch up limit: {p}");
        assert!(apply_delta_clamped(start, f32::NAN, 0.0, 0.75, 0.2, 0.6, 0.3, 0.3).is_err());
        assert!(apply_delta_clamped(start, 0.0, f32::INFINITY, 0.75, 0.2, 0.6, 0.3, 0.3).is_err());
        assert!(apply_delta_clamped(start, 0.0, 0.0, 0.75, 0.2, 0.6, -0.1, 0.3).is_err());
    }

    #[test]
    fn apply_delta_enforces_asymmetric_upward_pitch_shell_limit() {
        // Rear ball-joint screws touch shell around -0.15 rad up; default 6 deg up vs 18 deg down.
        let up_lim = 6.0_f64.to_radians();
        let down_lim = 18.0_f64.to_radians();
        let ([_, p_up], _) =
            apply_delta_clamped(ID_POSE, -0.5, 0.0, 1.0, 0.5, 0.6, up_lim, down_lim).unwrap();
        assert!((p_up - (-up_lim)).abs() < 1e-12, "expected upward clamp -{up_lim}, got {p_up}");
        let ([_, p_down], _) =
            apply_delta_clamped(ID_POSE, 0.5, 0.0, 1.0, 0.5, 0.6, up_lim, down_lim).unwrap();
        assert!((p_down - down_lim).abs() < 1e-12, "expected downward clamp +{down_lim}, got {p_down}");
    }

    #[test]
    fn classify_intent_enforces_ttl_expiry_and_rest_words() {
        let now = tai_ns_from_unix_s(1_800_000_000.0);
        assert_eq!(classify_intent(None, now, Some(10.0)), ActiveIntent::Hold(HoldReason::NoIntent));
        let fresh = IntentRecord {
            id: id_hex!("11111111111111111111111111111111"),
            tai_ns: now - 2_000_000_000,
            text: "  Look at the bookshelf. ".into(),
        };
        match classify_intent(Some(&fresh), now, Some(10.0)) {
            ActiveIntent::Active { text, age_s } => {
                assert_eq!(text, "Look at the bookshelf.");
                assert!((age_s.unwrap() - 2.0).abs() < 1e-6);
            }
            other => panic!("expected Active, got {other:?}"),
        }
        let stale = IntentRecord {
            id: fresh.id,
            tai_ns: now - 15_000_000_000,
            text: "Look at the bookshelf.".into(),
        };
        assert!(matches!(
            classify_intent(Some(&stale), now, Some(10.0)),
            ActiveIntent::Hold(HoldReason::Expired { .. })
        ));
        for word in ["", "   ", "hold", "Hold still.", "STOP!", "rest", "sleep"] {
            let r = IntentRecord {
                id: fresh.id,
                tai_ns: now,
                text: word.into(),
            };
            assert!(
                matches!(classify_intent(Some(&r), now, Some(10.0)), ActiveIntent::Hold(HoldReason::RestCommand(_))),
                "word {word:?} must hold"
            );
        }
    }

    #[test]
    fn latest_intent_and_watcher_track_pile_appends_without_redundant_reopens() {
        use ed25519_dalek::SigningKey;
        use mary::model_collection::{model_collection_or_create, publish_model_fragment_into};
        use triblespace::core::repo::pile::Pile;

        let dir = std::env::temp_dir().join(format!(
            "franken_reflex_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let pile_path = dir.join("intents.pile");

        let sk = SigningKey::from_bytes(&[7u8; 32]);
        std::fs::File::create(&pile_path).unwrap();
        let mut pile = Pile::open(&pile_path).unwrap();
        let col = model_collection_or_create(&mut pile, &sk).unwrap();
        let col_handle = col.handle();
        let text_attr = intent_text_attr();

        let append_intent = |pile: &mut Pile, tai_ns: i128, text: &str| {
            let th = pile.put(text.to_string()).unwrap();
            let frag = entity! { _ @
                metadata::tag: KIND_INTENT,
                text_attr: th,
                metadata::created_at: tai_interval(tai_ns),
            };
            publish_model_fragment_into(pile, &sk, col, frag).unwrap();
            pile.flush().unwrap();
        };

        let t1 = tai_ns_from_unix_s(1_800_000_010.0);
        append_intent(&mut pile, t1, "Look at the bookshelf.");

        let mut watcher = IntentWatcher::new(pile_path.clone(), col_handle);
        let r1 = watcher.poll().unwrap().unwrap().clone();
        assert_eq!(r1.text, "Look at the bookshelf.");
        assert_eq!(r1.tai_ns, t1);
        assert_eq!(watcher.reopens, 1);

        // Polling again with no append must NOT reopen the pile
        let r1_again = watcher.poll().unwrap().unwrap().clone();
        assert_eq!(r1_again.text, "Look at the bookshelf.");
        assert_eq!(watcher.reopens, 1);

        // Appending a newer intent immediately updates on next poll
        let t2 = tai_ns_from_unix_s(1_800_000_020.0);
        append_intent(&mut pile, t2, "Look at the pendant lamps.");
        let r2 = watcher.poll().unwrap().unwrap().clone();
        assert_eq!(r2.text, "Look at the pendant lamps.");
        assert_eq!(r2.tai_ns, t2);
        assert_eq!(watcher.reopens, 2);

        // Appending an older backdated intent must NOT override t2
        let t0 = tai_ns_from_unix_s(1_800_000_005.0);
        append_intent(&mut pile, t0, "Stale earlier intent.");
        let r3 = watcher.poll().unwrap().unwrap().clone();
        assert_eq!(r3.text, "Look at the pendant lamps.");
        assert_eq!(watcher.reopens, 3);

        drop(pile);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lens_ray_and_head_delta_follow_soma_sign_convention() {
        let lens = Lens::Linear([75.0_f64.to_radians(), 46.0_f64.to_radians()]);
        let size = [640, 480];

        // Optical center -> (0, 0)
        let rc = lens.head_ray([320.0, 240.0], size).unwrap().unwrap();
        let (pc, yc) = ray_to_head_delta(rc).unwrap();
        assert!(pc.abs() < 1e-6 && yc.abs() < 1e-6, "center ({pc}, {yc})");

        // Left of frame -> +yaw (turn left), upper half -> -pitch (tilt up)
        let rul = lens.head_ray([64.0, 48.0], size).unwrap().unwrap();
        let (pul, yul) = ray_to_head_delta(rul).unwrap();
        assert!(yul > 0.3, "left pixel must yield +yaw, got {yul}");
        assert!(pul < -0.2, "top pixel must yield -pitch (up), got {pul}");

        // Right of frame -> -yaw (turn right), lower half -> +pitch (tilt down)
        let rlr = lens.head_ray([576.0, 432.0], size).unwrap().unwrap();
        let (plr, ylr) = ray_to_head_delta(rlr).unwrap();
        assert!(ylr < -0.3, "right pixel must yield -yaw, got {ylr}");
        assert!(plr > 0.2, "bottom pixel must yield +pitch (down), got {plr}");
    }

    #[test]
    fn pass0_gaze_uv_and_cue_formatting_are_exact() {
        // 2x4 grid at tile=40 over unpadded 160x80: target at (row 1, col 1) = idx 5.
        // L5 & L11 peak one causal raster token later at idx 6; L17 peaks directly at idx 5.
        let l5 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.30, 0.0];
        let l11 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 0.0];
        let l17 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.60, 0.0, 0.0];
        let (u, v, mass_sum, max_patch) = pass0_gaze_uv(&l5, &l11, &l17, 2, 4, 40, 160, 80).unwrap();
        // Causal-aligned peak merges constructively onto (row 1, col 1) -> u = 60/160 = 0.375, v = 60/80 = 0.75
        assert!((u - 0.375).abs() < 1e-6, "u={u}");
        assert!((v - 0.75).abs() < 1e-6, "v={v}");
        assert!((max_patch - 0.45).abs() < 1e-5, "max_patch={max_patch}");
        assert!((mass_sum - 0.45).abs() < 1e-5, "mass_sum={mass_sum}");

        // Partial-tile right/bottom padding (150x70 -> still 2x4 at tile=40): (row 0, col 1)
        // centre is pixel (60, 20) -> u = 60/150 = 0.40, v = 20/70.
        let p_early = [0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0];
        let p_l17 = [0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (up, vp, _, mx3) = pass0_gaze_uv(&p_early, &p_early, &p_l17, 2, 4, 40, 150, 70).unwrap();
        assert!((up - 0.4).abs() < 1e-6, "up={up}");
        assert!((vp - (20.0 / 70.0)).abs() < 1e-6, "vp={vp}");
        assert!((mx3 - 0.9).abs() < 1e-6, "mx3={mx3}");

        // Equal two-patch horizontal straddle at (row 1, col 1..2) interpolates cleanly to c = 1.5
        // (u = 80/160 = 0.50) while ignoring a distant distractor at (row 0, col 3).
        let s_early = [0.0, 0.0, 0.0, 0.0, 0.35, 0.01, 0.40, 0.40];
        let s_l17 = [0.0, 0.0, 0.0, 0.35, 0.01, 0.40, 0.40, 0.01];
        let (us, vs, _, mx4) = pass0_gaze_uv(&s_early, &s_early, &s_l17, 2, 4, 40, 160, 80).unwrap();
        assert!((us - 0.5).abs() < 1e-6, "us={us}");
        assert!((vs - 0.75).abs() < 1e-6, "vs={vs}");
        assert!((mx4 - 0.4).abs() < 1e-6, "mx4={mx4}");

        assert_eq!(format_attention_cue("globe lamp"), "Look at the globe lamp.");
        assert_eq!(
            split_attention_cue("Look at the white mug."),
            (
                "Look at the ".to_string(),
                "white mug".to_string(),
                ".".to_string()
            )
        );
        assert_eq!(
            format_attention_cue("Watch the person's face!"),
            "Watch the person's face!"
        );
        assert_eq!(
            classify_literal_intent("Look at the lamp."),
            ActiveIntent::Active {
                text: "Look at the lamp.".to_string(),
                age_s: None
            }
        );
        assert!(matches!(
            classify_literal_intent("hold"),
            ActiveIntent::Hold(HoldReason::RestCommand(_))
        ));
    }

    #[test]
    fn novelty_gate_holds_when_settled_accumulates_drift_and_wakes_on_cue_or_epoch() {
        let mut gate = NoveltyGate::new(0.25, 5.0, None).unwrap();
        let grid = (2, 2);
        let hidden = 4;
        // 4 orthogonal-ish patch rows
        let base = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        // 1. Initial frame always runs Pass-0
        assert!(matches!(
            gate.check(&base, grid, hidden, 1, "lamp").unwrap(),
            NoveltyCheck::RunPass0 { reason: "initial", .. }
        ));
        // 2. While unsettled (mid-saccade), even an identical frame MUST run Pass-0
        gate.record_pass0(base.clone(), grid, hidden, 1, "lamp", false, false);
        assert!(matches!(
            gate.check(&base, grid, hidden, 1, "lamp").unwrap(),
            NoveltyCheck::RunPass0 { reason: "unsettled", .. }
        ));
        // 3. Once settled, identical or small exposure-like perturbation holds static
        gate.record_pass0(base.clone(), grid, hidden, 1, "lamp", true, false);
        let mut mild = base.clone();
        mild[0] = 0.95;
        mild[1] = 0.31; // cos ~ 0.95 -> dist ~ 0.05 < 0.25
        assert!(matches!(
            gate.check(&mild, grid, hidden, 1, "lamp").unwrap(),
            NoveltyCheck::HoldStatic { max_cos_dist, .. } if max_cos_dist < 0.10
        ));
        // 4. Slow cumulative drift (reference NOT overwritten on HoldStatic) eventually wakes Pass-0
        let mut drift = base.clone();
        drift[0] = 0.70;
        drift[1] = 0.71; // cos ~ 0.70 -> dist ~ 0.30 >= 0.25
        assert!(matches!(
            gate.check(&drift, grid, hidden, 1, "lamp").unwrap(),
            NoveltyCheck::RunPass0 { reason: "motion", max_cos_dist: Some(d), .. } if d >= 0.25
        ));
        // 5. Cue change, epoch change, or invalidate forces Pass-0 even on identical frame
        assert!(matches!(
            gate.check(&base, grid, hidden, 1, "mug").unwrap(),
            NoveltyCheck::RunPass0 { reason: "cue_changed", .. }
        ));
        assert!(matches!(
            gate.check(&base, grid, hidden, 2, "lamp").unwrap(),
            NoveltyCheck::RunPass0 { reason: "epoch_changed", .. }
        ));
        gate.invalidate();
        assert!(matches!(
            gate.check(&base, grid, hidden, 1, "lamp").unwrap(),
            NoveltyCheck::RunPass0 { reason: "initial", .. }
        ));

        // 6. Astra 91d23058: fresh torque=false observed while frame is duplicate OR stale must
        // invalidate BEFORE the early return so identical A at seq 11 runs Pass-0.
        let mut consumed = Some((7u64, 10u64));
        gate.record_pass0(base.clone(), grid, hidden, 7, "Look at A", true, false);
        // Control: duplicate seq 10 with torque=true does NOT invalidate
        assert_eq!(
            precheck_tick(true, true, true, true, false, (7, 10), &mut consumed, Some(&mut gate)),
            TickPrecheck::Duplicate
        );
        assert!(matches!(
            gate.check(&base, grid, hidden, 7, "Look at A").unwrap(),
            NoveltyCheck::HoldStatic { .. }
        ));
        // Duplicate seq 10 with fresh torque=false MUST invalidate before returning Duplicate
        assert_eq!(
            precheck_tick(true, true, true, false, false, (7, 10), &mut consumed, Some(&mut gate)),
            TickPrecheck::Duplicate
        );
        // Torque returns on seq 11 with identical A, same epoch -> must run Pass-0 ("initial")
        assert_eq!(
            precheck_tick(true, true, true, true, false, (7, 11), &mut consumed, Some(&mut gate)),
            TickPrecheck::Proceed
        );
        assert!(matches!(
            gate.check(&base, grid, hidden, 7, "Look at A").unwrap(),
            NoveltyCheck::RunPass0 { reason: "initial", .. }
        ));
        // Same check when frame is stale while fresh state sees torque=false
        gate.record_pass0(base.clone(), grid, hidden, 7, "Look at A", true, false);
        assert_eq!(
            precheck_tick(false, true, true, false, false, (7, 11), &mut consumed, Some(&mut gate)),
            TickPrecheck::Stale
        );
        assert_eq!(
            precheck_tick(true, true, true, true, false, (7, 12), &mut consumed, Some(&mut gate)),
            TickPrecheck::Proceed
        );
        assert!(matches!(
            gate.check(&base, grid, hidden, 7, "Look at A").unwrap(),
            NoveltyCheck::RunPass0 { reason: "initial", .. }
        ));

        // 7. Pisib b83a9cde / Sol 6a14c101: stopped sub-threshold partial entrance (d = 0.1644 < 0.25,
        // e.g. bookshelf 6ddb5c15 stopped at 8 px) must NOT become an indefinite miss under
        // max_hold_ticks, AND a negative periodic recheck must preserve the anchor so gradual
        // drift still accumulates without reference creep.
        let mut bounded = NoveltyGate::new(0.25, 5.0, Some(3)).unwrap();
        bounded.record_pass0(base.clone(), grid, hidden, 1, "bookshelf", true, false);
        let mut partial_8px = base.clone();
        partial_8px[0] = 0.8356;
        partial_8px[1] = (1.0_f32 - 0.8356_f32 * 0.8356_f32).sqrt(); // cos = 0.8356 -> dist = 0.1644
        for _ in 0..3 {
            assert!(matches!(
                bounded.check(&partial_8px, grid, hidden, 1, "bookshelf").unwrap(),
                NoveltyCheck::HoldStatic { max_cos_dist, .. } if (max_cos_dist - 0.1644).abs() < 1e-3
            ));
        }
        // 4th consecutive tick expires the hold -> runs Pass-0 even though d = 0.1644 < 0.25
        assert!(matches!(
            bounded.check(&partial_8px, grid, hidden, 1, "bookshelf").unwrap(),
            NoveltyCheck::RunPass0 { reason: "hold_expired", max_cos_dist: Some(d), .. } if (d - 0.1644).abs() < 1e-3
        ));
        // If periodic recheck still returns HOLD_ATTN, preserve_existing_anchor keeps `base` (not `partial_8px`)!
        bounded.record_pass0(partial_8px.clone(), grid, hidden, 1, "bookshelf", true, true);
        // A slightly further drift (0.26 from `base`, only ~0.04 from `partial_8px`) still wakes via "motion"!
        let mut further = base.clone();
        further[0] = 0.74;
        further[1] = (1.0_f32 - 0.74_f32 * 0.74_f32).sqrt(); // dist from base = 0.26 >= 0.25
        assert!(matches!(
            bounded.check(&further, grid, hidden, 1, "bookshelf").unwrap(),
            NoveltyCheck::RunPass0 { reason: "motion", max_cos_dist: Some(d), .. } if d >= 0.25
        ));

        // 8. Actual-pose stillness + freshness check for settlement (never trust stale/moving pose)
        let p0 = orient(ID_POSE, [0.1, 0.0]);
        let p_still = orient(ID_POSE, [0.1 + 0.2_f64.to_radians(), 0.0]);
        let p_moving = orient(ID_POSE, [0.1 + 2.0_f64.to_radians(), 0.0]);
        assert!(is_visually_settled(0.02, -0.02, &p0, &p_still, 5.0, false));
        assert!(!is_visually_settled(0.02, -0.02, &p0, &p_still, 5.0, true), "stale frame cannot settle");
        assert!(!is_visually_settled(0.02, -0.02, &p0, &p_moving, 5.0, false), "moving head cannot settle");
        assert!(!is_visually_settled(0.20, 0.0, &p0, &p_still, 5.0, false), "large visual error cannot settle");

        // 9. Non-finite patch features must fail loudly in NoveltyGate::check (never HoldStatic)
        // and leave the carried reference intact; NaN TTL must fail safe to Hold(Expired).
        let mut gate_nf = NoveltyGate::new(0.25, 5.0, Some(5)).unwrap();
        gate_nf.record_pass0(base.clone(), grid, hidden, 1, "lamp", true, false);
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad = base.clone();
            bad[0] = bad_val;
            assert!(
                gate_nf.check(&bad, grid, hidden, 1, "lamp").is_err(),
                "non-finite feature ({bad_val}) must return Err rather than HoldStatic"
            );
        }
        assert!(matches!(
            gate_nf.check(&base, grid, hidden, 1, "lamp").unwrap(),
            NoveltyCheck::HoldStatic { .. }
        ));
        let rec = IntentRecord {
            id: Id::new([0x11; 16]).unwrap(),
            tai_ns: 1_000_000_000,
            text: "Look at the mug".into(),
        };
        assert!(matches!(
            classify_intent(Some(&rec), 1_500_000_000, Some(f64::NAN)),
            ActiveIntent::Hold(HoldReason::Expired { .. })
        ));
    }

    #[test]
    fn parse_owner_intent_meta_handles_none_multiline_and_rejects_malformed() {
        assert_eq!(parse_owner_intent_meta("none\n").unwrap(), None);
        assert_eq!(parse_owner_intent_meta("none").unwrap(), None);

        let id = Id::new([0x42; 16]).unwrap();
        let tai: i128 = 2_208_988_837_000_000_000 + 1_766_660_000_000_000_000;
        let text = "Look at the amber lamp\n@not-a-file  \n";
        let formatted = format!(
            "id: {:x}\ntai_ns: {tai}\ncreated_at: 2026-12-25T11:00:00Z\n\n{text}\n",
            id
        );
        let parsed = parse_owner_intent_meta(&formatted).unwrap().unwrap();
        assert_eq!(parsed.id, id);
        assert_eq!(parsed.tai_ns, tai);
        assert_eq!(parsed.text, text);

        // Empty literal text round-trips cleanly.
        let empty_fmt = format!(
            "id: {:x}\ntai_ns: {tai}\ncreated_at: 2026-12-25T11:00:00Z\n\n\n",
            id
        );
        let empty_parsed = parse_owner_intent_meta(&empty_fmt).unwrap().unwrap();
        assert_eq!(empty_parsed.text, "");

        // Malformed inputs fail loudly.
        assert!(parse_owner_intent_meta("plain text without headers\n").is_err());
        assert!(parse_owner_intent_meta("id: deadbeef\ntai_ns: 1\ncreated_at: x\n\nhi\n").is_err());
        assert!(parse_owner_intent_meta(&format!(
            "id: {:x}\ntai_ns: not_a_num\ncreated_at: x\n\nhi\n",
            id
        ))
        .is_err());
        assert!(parse_owner_intent_meta(&format!(
            "id: {:x}\ntai_ns: {tai}\ncreated_at: 2026-12-25T11:00:00Z\nno_blank_sep\nhi\n",
            id
        ))
        .is_err());
    }

    #[test]
    fn owner_intent_watcher_polls_background_and_fails_safe_on_error() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!(
            "agy-owner-intent-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state_file = dir.join("mode.txt");
        let fake_bin = dir.join("fake-erlkonig.sh");

        let id1 = Id::new([0x11; 16]).unwrap();
        let id2 = Id::new([0x22; 16]).unwrap();
        let tai1: i128 = 3_900_000_000_000_000_000;
        let tai2: i128 = tai1 + 5_000_000_000;
        let j_none = serde_json::json!({
            "content": [{"type": "text", "text": "none\n"}],
            "isError": false
        })
        .to_string();
        let j_one = serde_json::json!({
            "content": [
                {"type": "text", "text": format!("id: {:x}\n", id1)},
                {"type": "text", "text": format!("tai_ns: {tai1}\n")},
                {"type": "text", "text": "created_at: 2026-12-25T11:00:00Z\n"},
                {"type": "text", "text": "\n"},
                {"type": "text", "text": "Look at the lamp\n"},
            ],
            "isError": false
        })
        .to_string();
        let j_two = serde_json::json!({
            "content": [{
                "type": "text",
                "text": format!("id: {:x}\ntai_ns: {tai2}\ncreated_at: 2026-12-25T11:00:05Z\n\nrest\n", id2)
            }],
            "isError": false
        })
        .to_string();
        std::fs::write(dir.join("none.json"), &j_none).unwrap();
        std::fs::write(dir.join("one.json"), &j_one).unwrap();
        std::fs::write(dir.join("two.json"), &j_two).unwrap();
        let script = format!(
            "#!/bin/sh\ncase \" $* \" in *\" --output json \"*) ;; *) echo 'missing --output json' >&2; exit 2 ;; esac\nmode=$(cat '{state}')\ncase \"$mode\" in\n  none) cat '{d}/none.json' ;;\n  one) cat '{d}/one.json' ;;\n  err) echo 'owner restarting' >&2; exit 1 ;;\n  two) cat '{d}/two.json' ;;\nesac\n",
            state = state_file.display(),
            d = dir.display()
        );
        std::fs::write(&state_file, "none").unwrap();
        std::fs::write(&fake_bin, script).unwrap();
        std::fs::set_permissions(&fake_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        let watcher = OwnerIntentWatcher::spawn(
            fake_bin.clone(),
            "http://127.0.0.1:41773/".into(),
            dir.clone(),
            "private".into(),
            Duration::from_millis(25),
        );

        let wait_until = |pred: &dyn Fn() -> bool| {
            for _ in 0..80 {
                if pred() {
                    return true;
                }
                thread::sleep(Duration::from_millis(25));
            }
            false
        };

        // Phase 1: none
        assert!(wait_until(&|| watcher.snapshot().1 >= 1));
        assert_eq!(watcher.snapshot().0, None);
        assert_eq!(watcher.snapshot().2, 0);

        // Phase 2: active intent arrives non-blockingly
        std::fs::write(&state_file, "one").unwrap();
        assert!(wait_until(&|| {
            watcher
                .snapshot()
                .0
                .as_ref()
                .is_some_and(|r| r.id == id1 && r.text == "Look at the lamp")
        }));
        assert!(matches!(
            classify_intent(watcher.snapshot().0.as_ref(), tai1 + 1_000_000_000, Some(10.0)),
            ActiveIntent::Active { ref text, .. } if text == "Look at the lamp"
        ));

        // Phase 3: transient owner error retains cached record (TTL expiry fails safe) & counts error
        std::fs::write(&state_file, "err").unwrap();
        assert!(wait_until(&|| watcher.snapshot().2 >= 1));
        let (cached_during_err, _, errs, last_err) = watcher.snapshot();
        assert!(errs >= 1);
        assert!(last_err.as_deref().is_some_and(|e| e.contains("owner restarting")));
        assert_eq!(cached_during_err.as_ref().unwrap().id, id1);
        assert!(matches!(
            classify_intent(cached_during_err.as_ref(), tai1 + 20_000_000_000, Some(10.0)),
            ActiveIntent::Hold(HoldReason::Expired { .. })
        ));

        // Phase 4: owner recovers with fresh rest intent
        std::fs::write(&state_file, "two").unwrap();
        assert!(wait_until(&|| {
            watcher
                .snapshot()
                .0
                .as_ref()
                .is_some_and(|r| r.id == id2 && r.text == "rest")
        }));
        assert!(matches!(
            classify_intent(watcher.snapshot().0.as_ref(), tai2 + 1_000_000_000, Some(10.0)),
            ActiveIntent::Hold(HoldReason::RestCommand(ref w)) if w == "rest"
        ));

        drop(watcher);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_owner_intent_call_json_handles_none_multipart_and_is_error() {
        assert_eq!(
            parse_owner_intent_call_json(
                r#"{"content":[{"type":"text","text":"none\n"}],"isError":false}"#
            )
            .unwrap(),
            None
        );
        let id = Id::new([0x77; 16]).unwrap();
        let tai: i128 = 3_975_648_837_000_000_000;
        let multipart = serde_json::json!({
            "content": [
                {"type": "text", "text": format!("id: {:x}\n", id)},
                {"type": "text", "text": format!("tai_ns: {tai}\n")},
                {"type": "text", "text": "created_at: 2026-12-25T11:20:00Z\n"},
                {"type": "text", "text": "\n"},
                {"type": "text", "text": "Line 1\nLine 2\n\n"},
            ],
            "isError": false
        })
        .to_string();
        let parsed = parse_owner_intent_call_json(&multipart).unwrap().unwrap();
        assert_eq!(parsed.id, id);
        assert_eq!(parsed.tai_ns, tai);
        assert_eq!(parsed.text, "Line 1\nLine 2\n");

        assert!(
            parse_owner_intent_call_json(
                r#"{"content":[{"type":"text","text":"boom"}],"isError":true}"#
            )
            .is_err()
        );
    }

    fn test_stereo_rig_160x120() -> soma_client::stereo::StereoRig {
        let cal = soma_client::camera_model::CameraCalibration {
            width: 160,
            height: 120,
            fx: 140.0,
            fy: 140.0,
            cx: 80.0,
            cy: 60.0,
            distortion: vec![-0.08, 0.02, 0.0, 0.0],
            source: "synthetic-test".to_owned(),
        };
        soma_client::stereo::StereoRig::symmetric(
            cal.clone(),
            cal,
            soma_client::stereo::REACHY_STEREO_BASELINE_M,
            soma_client::stereo::REACHY_EYE_FORWARD_M,
            soma_client::stereo::REACHY_EYE_UP_M,
        )
        .unwrap()
    }

    fn render_textured_plane(
        rig: &soma_client::stereo::StereoRig,
        plane_x: f64,
        is_left: bool,
    ) -> Vec<u8> {
        let (w, h) = (rig.left.width as usize, rig.left.height as usize);
        let mut img = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let ray_opt = if is_left {
                    rig.left_ray_in_head([x as f64, y as f64])
                } else {
                    rig.right_ray_in_head([x as f64, y as f64])
                };
                if let Some((o, d)) = ray_opt {
                    if d[0] > 1e-6 {
                        let t = (plane_x - o[0]) / d[0];
                        if t > 0.0 {
                            let py = o[1] + t * d[1];
                            let pz = o[2] + t * d[2];
                            // Non-periodic multi-frequency 2D texture so every patch is unique.
                            let v = 128.0
                                + 42.0 * (py * 43.0 + 0.7 * (pz * 19.0).sin()).sin()
                                + 36.0 * (pz * 53.0 - 0.5 * (py * 29.0).cos()).cos()
                                + 28.0 * ((py * 89.0 + pz * 71.0) + py * pz * 120.0).sin();
                            img[y * w + x] = v.clamp(0.0, 255.0).round() as u8;
                        }
                    }
                }
            }
        }
        img
    }

    #[test]
    fn binocular_aim_eliminates_close_table_parallax_vs_monocular_lens() {
        let rig = test_stereo_rig_160x120();
        let depth_m = 0.55;
        let left_pixels = render_textured_plane(&rig, depth_m, true);
        let right_pixels = render_textured_plane(&rig, depth_m, false);
        let left = soma_client::gaze::Gray {
            width: 160,
            height: 120,
            pixels: &left_pixels,
        };
        let right = soma_client::gaze::Gray {
            width: 160,
            height: 120,
            pixels: &right_pixels,
        };

        let target_in_head = [depth_m, 0.09, -0.05];
        let left_px = rig.project_left(target_in_head).unwrap();
        let left_xy = [left_px[0] + 0.5, left_px[1] + 0.5];
        let current_pose = orient(soma_client::gaze::IDENTITY, [0.12, -0.04]);

        let outcome = aim_binocular_pixel(
            &rig,
            &left,
            &right,
            left_xy,
            1_000_000_000,
            1_001_500_000,
            0.2,
            &current_pose,
            &StereoAimConfig::default(),
        )
        .unwrap();

        let (dpitch, dyaw, target_world) = match outcome {
            StereoAimOutcome::Binocular {
                matched,
                solution,
                dpitch_rad,
                dyaw_rad,
                ..
            } => {
                assert!(
                    (matched.point.depth_m - depth_m).abs() < 0.01,
                    "triangulated depth {:.4} m drifted from {depth_m}",
                    matched.point.depth_m
                );
                assert!(solution.residual_rad < 1e-9);
                (dpitch_rad, dyaw_rad, solution.target_in_world)
            }
            other => panic!("expected Binocular outcome, got {other:?}"),
        };

        // Feed binocular delta through production apply_delta_clamped (kp=1.0).
        let (_angles, aimed_pose) =
            apply_delta_clamped(current_pose, dpitch, dyaw, 1.0, 1.5, 1.5, 0.8, 0.8).unwrap();

        // Compare angular miss of binocular eye midpoint axis vs monocular Lens::Calibrated.
        let mono_ray = Lens::Calibrated(rig.left.clone())
            .head_ray(left_xy, [160, 120])
            .unwrap()
            .unwrap();
        let (mono_dp, mono_dy) = ray_to_head_delta(mono_ray).unwrap();
        let (_m_angles, mono_pose) =
            apply_delta_clamped(current_pose, mono_dp, mono_dy, 1.0, 1.5, 1.5, 0.8, 0.8).unwrap();

        let eye_mid = rig.eye_midpoint_in_head();
        let miss_rad = |pose: &Pose| -> f64 {
            let eye_w = [
                pose[0][0] * eye_mid[0] + pose[0][1] * eye_mid[1] + pose[0][2] * eye_mid[2] + pose[0][3],
                pose[1][0] * eye_mid[0] + pose[1][1] * eye_mid[1] + pose[1][2] * eye_mid[2] + pose[1][3],
                pose[2][0] * eye_mid[0] + pose[2][1] * eye_mid[1] + pose[2][2] * eye_mid[2] + pose[2][3],
            ];
            let axis_w = [pose[0][0], pose[1][0], pose[2][0]];
            let to_t = [
                target_world[0] - eye_w[0],
                target_world[1] - eye_w[1],
                target_world[2] - eye_w[2],
            ];
            let norm = (to_t[0] * to_t[0] + to_t[1] * to_t[1] + to_t[2] * to_t[2]).sqrt();
            let u = [to_t[0] / norm, to_t[1] / norm, to_t[2] / norm];
            let dot = (axis_w[0] * u[0] + axis_w[1] * u[1] + axis_w[2] * u[2]).clamp(-1.0, 1.0);
            dot.acos()
        };

        let bino_miss = miss_rad(&aimed_pose);
        let mono_miss = miss_rad(&mono_pose);
        assert!(
            mono_miss > 0.04,
            "expected close-table monocular parallax miss > 0.04 rad, got {mono_miss:.4}"
        );
        assert!(
            bino_miss < 0.005,
            "expected binocular first-move miss < 0.005 rad, got {bino_miss:.4}"
        );
    }

    #[test]
    fn binocular_aim_falls_back_monocular_on_pair_skew_or_motion() {
        let rig = test_stereo_rig_160x120();
        let px = vec![128u8; 160 * 120];
        let img = soma_client::gaze::Gray {
            width: 160,
            height: 120,
            pixels: &px,
        };
        let cfg = StereoAimConfig::default();

        // 12 ms skew > 5 ms budget -> explicit PairSkewExceeded fallback.
        let out = aim_binocular_pixel(
            &rig,
            &img,
            &img,
            [95.0, 50.0],
            1_000_000_000,
            1_012_000_000,
            0.0,
            &soma_client::gaze::IDENTITY,
            &cfg,
        )
        .unwrap();
        assert!(matches!(
            out,
            StereoAimOutcome::FallbackMonocular {
                reason: StereoFallbackReason::PairSkewExceeded { .. },
                ..
            }
        ));

        // 4 ms skew <= 5 ms, but 5 rad/s rotation -> 0.02 rad motion error > 0.01 rad.
        let out_motion = aim_binocular_pixel(
            &rig,
            &img,
            &img,
            [95.0, 50.0],
            1_000_000_000,
            1_004_000_000,
            5.0,
            &soma_client::gaze::IDENTITY,
            &cfg,
        )
        .unwrap();
        assert!(matches!(
            out_motion,
            StereoAimOutcome::FallbackMonocular {
                reason: StereoFallbackReason::PairSkewExceeded { .. },
                ..
            }
        ));
    }

    #[test]
    fn binocular_aim_falls_back_monocular_on_textureless_wall() {
        let rig = test_stereo_rig_160x120();
        let px = vec![128u8; 160 * 120];
        let img = soma_client::gaze::Gray {
            width: 160,
            height: 120,
            pixels: &px,
        };
        let out = aim_binocular_pixel(
            &rig,
            &img,
            &img,
            [95.0, 50.0],
            1_000_000_000,
            1_000_500_000,
            0.0,
            &soma_client::gaze::IDENTITY,
            &StereoAimConfig::default(),
        )
        .unwrap();
        assert!(matches!(
            out,
            StereoAimOutcome::FallbackMonocular {
                reason: StereoFallbackReason::MatchRejected(_),
                ..
            }
        ));
        let (dp, dy) = out.delta_pitch_yaw();
        assert!(dp.is_finite() && dy.is_finite());
        assert!(dy < 0.0, "pixel to the right of center must produce negative yaw");
    }
}
