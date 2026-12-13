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
    let trimmed = rec.text.trim();
    if trimmed.is_empty() {
        return ActiveIntent::Hold(HoldReason::RestCommand(String::new()));
    }
    let lower = trimmed.to_ascii_lowercase();
    let stripped = lower.trim_end_matches(|c: char| matches!(c, '.' | '!' | '?'));
    if matches!(stripped, "hold" | "hold still" | "rest" | "stop" | "sleep" | "none") {
        return ActiveIntent::Hold(HoldReason::RestCommand(trimmed.to_string()));
    }
    let age_s = (now_tai_ns - rec.tai_ns) as f64 * 1e-9;
    if let Some(ttl) = ttl_s {
        if age_s > ttl {
            return ActiveIntent::Hold(HoldReason::Expired { age_s });
        }
    }
    ActiveIntent::Active {
        text: trimmed.to_string(),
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
}
