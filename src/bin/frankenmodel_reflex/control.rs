//! Pure CPU control plane and TribleSpace `body intent` reader for `frankenmodel_reflex`.
//! No learned arithmetic lives here.

use anyhow::{Context, Result, ensure};
use anybytes::View;
use mary::model_collection::{open_model_collection, snapshot_model_collection_for};
use mary::persist::read_model_pile_snapshot_read_only;
use std::path::{Path, PathBuf};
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

/// Average Pass-0 global attention visits (`[L05_p0, L11_p0, L17_p0]`) over a `gh x gw`
/// patch grid and return `(u_norm, v_norm, mass_sum, max_patch)`.
///
/// Finds the winning `Pass0(3v)` peak `(r0, c0)` and takes a quarter-max (`>= 0.25 * peak`)
/// weighted centroid strictly inside its `3x3` neighbourhood, giving smooth sub-patch
/// tracking across multi-patch objects while ignoring any distant distractors or border
/// sinks. Maps `(c + 0.5, r + 0.5) * tile` against the unpadded resized dimensions
/// `(img_w, img_h)` so partial-tile padding never biases the ray.
pub fn pass0_argmax_uv(
    visits: &[&[f32]],
    gh: usize,
    gw: usize,
    tile: usize,
    img_w: usize,
    img_h: usize,
) -> Result<(f32, f32, f32, f32)> {
    ensure!(!visits.is_empty(), "pass0_argmax_uv requires >= 1 visit");
    let n = gh.checked_mul(gw).context("grid overflow")?;
    ensure!(n > 0, "empty attention grid {gh}x{gw}");
    ensure!(
        tile > 0 && img_w > 0 && img_h > 0,
        "invalid tile/image geometry tile={tile} {img_w}x{img_h}"
    );
    let mut avg = vec![0.0f32; n];
    for v in visits {
        ensure!(
            v.len() == n,
            "visit attention len {} != grid {gh}x{gw} ({n})",
            v.len()
        );
        for (dst, &src) in avg.iter_mut().zip(v.iter()) {
            *dst += src;
        }
    }
    let inv = 1.0 / visits.len() as f32;
    let mut best_i = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    let mut mass_sum = 0.0f32;
    for (i, x) in avg.iter_mut().enumerate() {
        *x *= inv;
        mass_sum += *x;
        if *x > best_s {
            best_s = *x;
            best_i = i;
        }
    }
    let r0 = best_i / gw;
    let c0 = best_i % gw;
    let (r_f, c_f) = if best_s > 0.0 {
        let thr = 0.25 * best_s;
        let r_lo = r0.saturating_sub(1);
        let r_hi = (r0 + 1).min(gh - 1);
        let c_lo = c0.saturating_sub(1);
        let c_hi = (c0 + 1).min(gw - 1);
        let mut w_sum = 0.0f64;
        let mut r_sum = 0.0f64;
        let mut c_sum = 0.0f64;
        for r in r_lo..=r_hi {
            for c in c_lo..=c_hi {
                let s = avg[r * gw + c];
                if s >= thr {
                    let w = s as f64;
                    w_sum += w;
                    r_sum += w * r as f64;
                    c_sum += w * c as f64;
                }
            }
        }
        if w_sum > 0.0 {
            ((r_sum / w_sum) as f32, (c_sum / w_sum) as f32)
        } else {
            (r0 as f32, c0 as f32)
        }
    } else {
        (r0 as f32, c0 as f32)
    };
    let u = (((c_f + 0.5) * tile as f32) / img_w as f32).clamp(0.0, 1.0);
    let v = (((r_f + 0.5) * tile as f32) / img_h as f32).clamp(0.0, 1.0);
    Ok((u, v, mass_sum, best_s))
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
        if age_s > ttl {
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
    fn pass0_argmax_uv_and_cue_formatting_are_exact() {
        // 2x4 grid at tile=40 over unpadded 160x80: visit mean peaks at (row 1, col 3)
        // -> u = 140/160 = 0.875, v = 60/80 = 0.75, while mass_sum averages both visits cleanly.
        let v1 = [0.05, 0.01, 0.02, 0.01, 0.01, 0.02, 0.02, 0.36];
        let v2 = [0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.03, 0.50];
        let (u, v, mass_sum, max_patch) = pass0_argmax_uv(&[&v1, &v2], 2, 4, 40, 160, 80).unwrap();
        assert!((u - 0.875).abs() < 1e-6, "u={u}");
        assert!((v - 0.75).abs() < 1e-6, "v={v}");
        assert!((mass_sum - 0.55).abs() < 1e-5, "mass_sum={mass_sum}");
        assert!((max_patch - 0.43).abs() < 1e-5, "max_patch={max_patch}");

        // Partial-tile right/bottom padding (150x70 -> still 2x4 at tile=40): (row 0, col 1)
        // centre is pixel (60, 20) -> u = 60/150 = 0.40, v = 20/70, not 1.5/4 or 0.5/2.
        let v3 = [0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (up, vp, _, mx3) = pass0_argmax_uv(&[&v3], 2, 4, 40, 150, 70).unwrap();
        assert!((up - 0.4).abs() < 1e-6, "up={up}");
        assert!((vp - (20.0 / 70.0)).abs() < 1e-6, "vp={vp}");
        assert!((mx3 - 0.9).abs() < 1e-6, "mx3={mx3}");

        // Equal two-patch horizontal straddle at (row 1, col 1..2) interpolates cleanly to c = 1.5
        // (u = 80/160 = 0.50) while ignoring a distant high distractor at (row 0, col 3).
        let v4 = [0.0, 0.0, 0.0, 0.35, 0.01, 0.40, 0.40, 0.01];
        let (us, vs, _, mx4) = pass0_argmax_uv(&[&v4], 2, 4, 40, 160, 80).unwrap();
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
}
