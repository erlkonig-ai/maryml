//! Online assignment of whole utterances in CAM++ space.
//! Use the same encoder and preprocessing for enrollment and live speech.
//! Bearings are optional, speech-gated radians in a common coordinate frame.
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

/// A normalized CAM++ utterance or prototype.
#[derive(Clone, Debug)]
pub struct Embedding([f32; 192]);

impl Embedding {
    pub fn new(values: &[f32]) -> Result<Self> {
        let mut v: [f32; 192] = values
            .try_into()
            .context("expected a 192-dimensional CAM++ vector")?;
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        ensure!(norm.is_finite() && norm > 0.0, "invalid embedding norm");
        for x in &mut v {
            *x /= norm;
        }
        Ok(Self(v))
    }

    pub fn as_array(&self) -> &[f32; 192] {
        &self.0
    }

    pub fn prototype(clips: &[Self]) -> Result<Self> {
        let mut sum = [0.; 192];
        for clip in clips {
            clip.add_to(&mut sum);
        }
        Self::new(&sum)
    }

    fn add_to(&self, sum: &mut [f32; 192]) {
        for (total, x) in sum.iter_mut().zip(&self.0) {
            *total += x;
        }
    }

    pub fn cosine(&self, other: &Self) -> f32 {
        self.0
            .iter()
            .zip(&other.0)
            .map(|(x, y)| x * y)
            .sum::<f32>()
            .clamp(-1., 1.)
    }
}

/// Midpoint between the lower positive decile and the strongest impostor.
/// A non-positive margin indicates overlapping calibration scores.
#[derive(Clone, Copy, Debug)]
pub struct Calibration {
    pub min_score: f32,
    pub margin: f32,
}

/// Supply scores from disjoint trials, excluding prototype clips from positives.
/// Scores may be pooled across development speakers to freeze one bank cutoff.
pub fn calibrate_threshold(positive: &[f32], negative: &[f32]) -> Result<Calibration> {
    ensure!(
        !positive.is_empty() && !negative.is_empty(),
        "need positive and impostor trials"
    );
    ensure!(
        positive
            .iter()
            .chain(negative)
            .all(|s| (-1.0..=1.0).contains(s)),
        "invalid cosine"
    );
    let mut scores = positive.to_vec();
    scores.sort_by(f32::total_cmp);
    let pos = scores[(scores.len() - 1) / 10];
    let neg = negative.iter().copied().fold(-1., f32::max);
    Ok(Calibration {
        min_score: (pos + neg) * 0.5,
        margin: pos - neg,
    })
}

/// Anonymous labels are monotonically allocated within a room.
#[derive(Debug, PartialEq, Clone)]
pub enum Speaker {
    Known(String),
    Guest(u32),
}

#[derive(Debug, Clone)]
pub struct Assignment {
    pub speaker: Speaker,
    pub created_guest: bool,
    /// Voice cosine before any spatial adjustment. None for a new guest.
    pub score: Option<f32>,
}

#[derive(Clone)]
struct Guest {
    sum: [f32; 192],
    center: Embedding,
    // Decayed circular mean, as in the Voxtral room listener.
    x: f32,
    y: f32,
    mass: f32,
}
impl Guest {
    fn observe(&mut self, clip: &Embedding, angle: Option<f32>) -> Result<()> {
        clip.add_to(&mut self.sum);
        self.center = Embedding::new(&self.sum)?;
        if let Some(b) = angle.filter(|v| v.is_finite()) {
            self.x = self.x * 0.75 + b.cos();
            self.y = self.y * 0.75 + b.sin();
            self.mass = self.mass * 0.75 + 1.;
        }
        Ok(())
    }
    fn adjustment(&self, angle: Option<f32>) -> f32 {
        let Some(b) = angle.filter(|v| v.is_finite()) else {
            return 0.;
        };
        if self.mass == 0. {
            return 0.;
        }
        let coherence = self.x.hypot(self.y) / self.mass;
        if coherence < 0.5 {
            return 0.;
        }
        let delta = b - self.y.atan2(self.x);
        let z = delta.sin().atan2(delta.cos()) / 0.45;
        let affinity = 2. * (-0.5 * z * z).exp() - 1.;
        coherence * affinity * if affinity >= 0. { 0.12 } else { 0.06 }
    }
}

/// A room's evolving anonymous clusters and explicitly enrolled, fixed names.
/// A known identity is never inferred from seat location.
#[derive(Clone)]
pub struct SpeakerEmbedDiarizer {
    threshold: f32,
    next: u32,
    guests: BTreeMap<u32, Guest>,
    bank: BTreeMap<String, (Embedding, f32)>,
}
impl SpeakerEmbedDiarizer {
    /// Guest cutoff is specific to CAM++ and the microphone conditions.
    pub fn new(threshold: f32) -> Result<Self> {
        ensure!(
            (0.12..=1.).contains(&threshold),
            "guest cutoff must cover the maximum seat bonus"
        );
        Ok(Self {
            threshold,
            next: 1,
            guests: BTreeMap::new(),
            bank: BTreeMap::new(),
        })
    }

    /// Enroll or replace a named prototype with its voice-only cutoff.
    pub fn enroll(&mut self, name: String, prototype: Embedding, min_score: f32) -> Result<()> {
        ensure!(
            !name.trim().is_empty() && (-1.0..=1.).contains(&min_score),
            "invalid enrollment"
        );
        self.bank.insert(name, (prototype, min_score));
        Ok(())
    }

    /// Fit on the first half, calibrate on the remaining positives and separate
    /// background clips. Keep the very prototype used to compute the cutoff.
    pub fn enroll_calibrated(
        &mut self,
        name: String,
        clips: &[Embedding],
        background: &[Embedding],
    ) -> Result<Calibration> {
        ensure!(clips.len() >= 2, "need separate fit and calibration clips");
        let (fit, held) = clips.split_at(clips.len() / 2);
        let prototype = Embedding::prototype(fit)?;
        let scores = |xs: &[Embedding]| xs.iter().map(|x| prototype.cosine(x)).collect::<Vec<_>>();
        let cal = calibrate_threshold(&scores(held), &scores(background))?;
        self.enroll(name, prototype, cal.min_score)?;
        Ok(cal)
    }

    pub fn guest_center(&self, id: u32) -> Option<&Embedding> {
        self.guests.get(&id).map(|g| &g.center)
    }

    pub fn retire_guest(&mut self, id: u32) -> bool {
        self.guests.remove(&id).is_some()
    }

    /// Apply a previously calibrated cutoff. Failed enrollment keeps the guest.
    pub fn promote(&mut self, id: u32, name: String, min_score: f32) -> Result<()> {
        let center = self
            .guests
            .get(&id)
            .context("unknown guest")?
            .center
            .clone();
        self.enroll(name, center, min_score)?;
        self.guests.remove(&id);
        Ok(())
    }

    pub fn identify(&self, clip: &Embedding) -> Option<(&str, f32)> {
        self.bank
            .iter()
            .filter_map(|(name, (p, min))| {
                let score = p.cosine(clip);
                (score >= *min).then_some((name.as_str(), score))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Match an utterance against enrolled speakers or existing anonymous guests
    /// without mutating any prototype or creating a new guest cluster.
    pub fn match_existing(
        &self,
        clip: &Embedding,
        bearing_rad: Option<f32>,
    ) -> Option<(Speaker, f32)> {
        if let Some((name, score)) = self.identify(clip) {
            return Some((Speaker::Known(name.into()), score));
        }
        self.guests
            .iter()
            .map(|(&id, g)| {
                let voice = clip.cosine(&g.center);
                (id, voice, voice + g.adjustment(bearing_rad))
            })
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .filter(|b| b.2 >= self.threshold)
            .map(|(id, voice, _)| (Speaker::Guest(id), voice))
    }

    pub fn assign(&mut self, clip: &Embedding, bearing_rad: Option<f32>) -> Result<Assignment> {
        if let Some((name, score)) = self.identify(clip) {
            return Ok(Assignment {
                speaker: Speaker::Known(name.into()),
                score: Some(score),
                created_guest: false,
            });
        }
        let best = self
            .guests
            .iter()
            .map(|(&id, g)| {
                let voice = clip.cosine(&g.center);
                (id, voice, voice + g.adjustment(bearing_rad))
            })
            .max_by(|a, b| a.2.total_cmp(&b.2));
        let (id, score) = if let Some((id, v, _)) = best.filter(|b| b.2 >= self.threshold) {
            (id, Some(v))
        } else {
            let id = self.next;
            self.next = id.checked_add(1).context("guest ids exhausted")?;
            self.guests.insert(
                id,
                Guest {
                    sum: [0.; 192],
                    center: clip.clone(),
                    x: 0.,
                    y: 0.,
                    mass: 0.,
                },
            );
            (id, None)
        };
        self.guests
            .get_mut(&id)
            .unwrap()
            .observe(clip, bearing_rad)?;
        Ok(Assignment {
            speaker: Speaker::Guest(id),
            score,
            created_guest: score.is_none(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn voice(c: f32) -> Embedding {
        let mut v = [0.; 192];
        v[0] = c;
        v[1] = (1. - c * c).sqrt();
        Embedding::new(&v).unwrap()
    }
    #[test]
    fn rejects_bad_inputs() {
        assert!(Embedding::new(&[1.; 191]).is_err());
        assert!(Embedding::new(&[0.; 192]).is_err());
        assert!(Embedding::new(&[f32::NAN; 192]).is_err());
        assert!(calibrate_threshold(&[0.8], &[]).is_err());
        assert!(calibrate_threshold(&[f32::NAN], &[0.1]).is_err());
    }
    #[test]
    fn fixed_prototype_and_out_of_sample_scores() -> Result<()> {
        let mut d = SpeakerEmbedDiarizer::new(0.6)?;
        let c = d.enroll_calibrated("A".into(), &[voice(1.), voice(0.8)], &[voice(0.4)])?;
        assert!((c.min_score - 0.6).abs() < 1e-5 && (c.margin - 0.4).abs() < 1e-5);
        assert!(d.identify(&voice(0.59)).is_none());
        assert_eq!(d.identify(&voice(0.62)).unwrap().0, "A");
        assert!(calibrate_threshold(&[0.4], &[0.7])?.margin < 0.);
        Ok(())
    }
    #[test]
    fn seat_is_only_a_bounded_hint() -> Result<()> {
        let mut d = SpeakerEmbedDiarizer::new(0.6)?;
        let id = d.assign(&voice(1.), Some(3.13))?.speaker;
        for angle in [None, Some(f32::NAN), Some(0.)] {
            assert!(d.clone().assign(&voice(0.55), angle)?.created_guest);
        }
        assert_eq!(d.clone().assign(&voice(0.55), Some(-3.13))?.speaker, id);
        assert!(d.assign(&voice(0.), Some(3.13))?.created_guest);
        assert_eq!(d.assign(&voice(1.), Some(0.))?.speaker, id);
        Ok(())
    }
    #[test]
    fn promotion_retires_only_the_selected_label() -> Result<()> {
        let mut d = SpeakerEmbedDiarizer::new(0.6)?;
        d.assign(&voice(1.), None)?;
        assert!(d.promote(1, "".into(), 0.7).is_err());
        d.promote(1, "A".into(), 0.7)?;
        assert!(d.promote(1, "B".into(), 0.7).is_err());
        assert_eq!(d.assign(&voice(0.), None)?.speaker, Speaker::Guest(2));
        assert_eq!(
            d.assign(&voice(1.), None)?.speaker,
            Speaker::Known("A".into())
        );
        Ok(())
    }

    #[test]
    fn match_existing_never_creates_or_mutates_guests() {
        let mut d = SpeakerEmbedDiarizer::new(0.63).unwrap();
        let mut raw_a = [0.0f32; 192]; raw_a[0] = 1.0;
        let mut raw_b = [0.0f32; 192]; raw_b[1] = 1.0;
        let a = Embedding::new(&raw_a).unwrap();
        let b = Embedding::new(&raw_b).unwrap();
        assert!(d.match_existing(&a, None).is_none());
        assert!(d.guest_center(1).is_none());

        let first = d.assign(&a, None).unwrap();
        assert_eq!(first.speaker, Speaker::Guest(1));
        assert!(first.created_guest);
        let center_before = d.guest_center(1).unwrap().clone();

        // Similar vector matches Guest(1) without changing its center.
        let mut near = [0.0f32; 192];
        near[0] = 0.9;
        near[1] = 0.4358899;
        let near_emb = Embedding::new(&near).unwrap();
        let matched = d.match_existing(&near_emb, None).unwrap();
        assert_eq!(matched.0, Speaker::Guest(1));
        assert!(matched.1 > 0.89);
        assert_eq!(d.guest_center(1).unwrap().as_array(), center_before.as_array());

        // Orthogonal vector returns None and does NOT create Guest(2).
        assert!(d.match_existing(&b, None).is_none());
        assert!(d.guest_center(2).is_none());
    }
}
