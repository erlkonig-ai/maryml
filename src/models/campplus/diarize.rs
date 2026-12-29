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


/// Configuration for Layer-2 zero-silence speaker-turn splitting over
/// sliding-window CAM++ embeddings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnSplitConfig {
    /// Sliding window length in seconds.
    pub win_s: f32,
    /// Sliding window hop in seconds.
    pub hop_s: f32,
    /// Minimum duration (seconds) of any emitted sub-turn.
    pub min_turn_s: f32,
    /// Local collar (seconds) to the left and right of a candidate cut when
    /// contrasting adjacent speakers (preserves A -> B -> A sensitivity).
    pub collar_s: f32,
    /// Propose a cut when local left-vs-right prototype cosine drops below this.
    pub split_threshold: f32,
    /// Merge adjacent sub-turns whose full re-encoded cosine is at least this.
    pub merge_threshold: f32,
    /// Snap accepted boundaries within `±snap_ms` to the lowest 40 ms RMS dip.
    pub snap_ms: u32,
}

impl Default for TurnSplitConfig {
    /// Dev-calibrated operating point from AMI `ES2004a + IS1009a` table-mic
    /// continuous streams (frozen before held-out evaluation on `TS3006a`,
    /// `EN2001a`, `TS3003a`, `EN2002a`, and VAD-segmented `MLS_DE`).
    /// Intended downstream of a speech-activity segmenter (`SileroRoomSegmenter`).
    fn default() -> Self {
        Self {
            win_s: 1.50,
            hop_s: 0.25,
            min_turn_s: 1.25,
            collar_s: 2.50,
            split_threshold: 0.55,
            merge_threshold: 0.63,
            snap_ms: 150,
        }
    }
}

impl TurnSplitConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.win_s.is_finite() && self.win_s >= 0.06,
            "win_s must be finite and >= 0.06"
        );
        ensure!(
            self.hop_s.is_finite() && self.hop_s > 0.0,
            "hop_s must be finite and > 0"
        );
        ensure!(
            self.min_turn_s.is_finite() && self.min_turn_s >= 0.25,
            "min_turn_s must be finite and >= 0.25"
        );
        ensure!(
            self.collar_s.is_finite() && self.collar_s >= self.win_s,
            "collar_s must be finite and >= win_s"
        );
        ensure!(
            self.split_threshold.is_finite() && (-1.0..=1.0).contains(&self.split_threshold),
            "split_threshold must be in [-1, 1]"
        );
        ensure!(
            self.merge_threshold.is_finite() && (-1.0..=1.0).contains(&self.merge_threshold),
            "merge_threshold must be in [-1, 1]"
        );
        Ok(())
    }
}

/// One time-bounded sub-turn span `[start_sample..end_sample)` in 16 kHz PCM
/// paired with its full-span unit [`Embedding`].
#[derive(Clone, Debug)]
pub struct SplitTurn {
    pub start_sample: usize,
    pub end_sample: usize,
    pub embedding: Embedding,
}

/// Propose recursive deepest-dip speaker-change times inside `[0, dur_s]`
/// from sliding-window `(start_s, end_s, embedding)` observations.
pub fn propose_turn_cuts(
    windows: &[(f64, f64, Embedding)],
    dur_s: f64,
    cfg: TurnSplitConfig,
) -> Result<Vec<f64>> {
    cfg.validate()?;
    if windows.len() < 2 || dur_s < 2.0 * cfg.min_turn_s as f64 {
        return Ok(Vec::new());
    }
    let mut cuts = Vec::new();
    recurse_cuts(windows, 0.0, dur_s, cfg, &mut cuts)?;
    cuts.sort_by(f64::total_cmp);
    Ok(cuts)
}

fn recurse_cuts(
    windows: &[(f64, f64, Embedding)],
    seg_s: f64,
    seg_e: f64,
    cfg: TurnSplitConfig,
    out: &mut Vec<f64>,
) -> Result<()> {
    let min_t = cfg.min_turn_s as f64;
    if seg_e - seg_s < 2.0 * min_t {
        return Ok(());
    }
    let collar_slack = (cfg.collar_s as f64 - cfg.win_s as f64).max(0.0);
    let hop = cfg.hop_s as f64;
    let edge_tol = 0.06f64;
    let mut best: Option<(f64, f32)> = None;

    let first_t = seg_s + min_t;
    let last_t = seg_e - min_t;
    let steps = (((last_t - first_t) / hop).floor() as usize).saturating_add(1);
    for step in 0..=steps {
        let t = (first_t + step as f64 * hop).min(last_t);
        if t < first_t - 1e-9 || t > last_t + 1e-9 {
            continue;
        }
        let left_end_min = (t - collar_slack - hop * 0.51).max(seg_s);
        let right_start_max = (t + collar_slack + hop * 0.51).min(seg_e);

        let mut left_sum = [0.0f32; 192];
        let mut left_cnt = 0usize;
        let mut right_sum = [0.0f32; 192];
        let mut right_cnt = 0usize;

        for (ws, we, emb) in windows {
            if *ws >= seg_s - edge_tol && *we <= t + edge_tol && *we >= left_end_min - edge_tol {
                emb.add_to(&mut left_sum);
                left_cnt += 1;
            } else if *ws >= t - edge_tol
                && *we <= seg_e + edge_tol
                && *ws <= right_start_max + edge_tol
            {
                emb.add_to(&mut right_sum);
                right_cnt += 1;
            }
        }
        // Fallback when one side is shorter than `win_s`: pick the single window
        // furthest inside that side (smallest start on left, largest end on right)
        // to minimize straddling across `t`.
        if left_cnt == 0 {
            if let Some((_, _, emb)) = windows
                .iter()
                .filter(|(ws, we, _)| *ws >= seg_s - edge_tol && 0.5 * (*ws + *we) <= t)
                .min_by(|a, b| a.0.total_cmp(&b.0))
            {
                emb.add_to(&mut left_sum);
                left_cnt = 1;
            }
        }
        if right_cnt == 0 {
            if let Some((_, _, emb)) = windows
                .iter()
                .filter(|(ws, we, _)| *we <= seg_e + edge_tol && 0.5 * (*ws + *we) >= t)
                .max_by(|a, b| a.1.total_cmp(&b.1))
            {
                emb.add_to(&mut right_sum);
                right_cnt = 1;
            }
        }
        if left_cnt == 0 || right_cnt == 0 {
            continue;
        }
        let Ok(u_l) = Embedding::new(&left_sum) else {
            continue;
        };
        let Ok(u_r) = Embedding::new(&right_sum) else {
            continue;
        };
        let score = u_l.cosine(&u_r);
        if best.map_or(true, |(_, b)| score < b) {
            best = Some((t, score));
        }
    }

    if let Some((t_star, score)) = best {
        if score < cfg.split_threshold {
            out.push(t_star);
            recurse_cuts(windows, seg_s, t_star, cfg, out)?;
            recurse_cuts(windows, t_star, seg_e, cfg, out)?;
        }
    }
    Ok(())
}

/// Snap cut times (in seconds) within `±snap_ms` to the lowest 40 ms RMS energy
/// trough in `pcm_16k`, preserving `min_turn_samples` on every resulting span.
pub fn snap_cuts_to_energy_troughs(
    pcm_16k: &[f32],
    cuts_s: &[f64],
    min_turn_s: f32,
    snap_ms: u32,
) -> Vec<usize> {
    let n = pcm_16k.len();
    let min_n = ((min_turn_s * 16_000.0).round() as usize).max(720);
    let snap_n = (snap_ms as usize * 16).min(min_n / 2);
    let rms_win = 640usize; // 40 ms at 16 kHz
    let rms_step = 160usize; // 10 ms grid

    let mut snapped = Vec::with_capacity(cuts_s.len());
    for (idx, &t_s) in cuts_s.iter().enumerate() {
        let raw = ((t_s * 16_000.0).round() as usize).clamp(min_n, n.saturating_sub(min_n));
        let prev_bound = snapped.last().copied().unwrap_or(0) + min_n;
        let remaining_turns = cuts_s.len() - idx;
        let next_bound = n.saturating_sub(remaining_turns * min_n);
        if prev_bound > next_bound {
            continue;
        }
        let lo = raw.saturating_sub(snap_n).max(prev_bound);
        let hi = raw.saturating_add(snap_n).min(next_bound);
        if snap_n == 0 || lo >= hi {
            snapped.push(raw.clamp(prev_bound, next_bound));
            continue;
        }
        let mut best_pos = raw.clamp(lo, hi);
        let mut best_energy = f32::INFINITY;
        let mut pos = lo;
        while pos <= hi {
            let w0 = pos.saturating_sub(rms_win / 2);
            let w1 = (w0 + rms_win).min(n);
            if w1 > w0 {
                let e: f32 = pcm_16k[w0..w1].iter().map(|&x| x * x).sum::<f32>()
                    / (w1 - w0) as f32;
                if e < best_energy {
                    best_energy = e;
                    best_pos = pos;
                }
            }
            pos = pos.saturating_add(rms_step);
        }
        snapped.push(best_pos);
    }
    snapped
}

/// Encode proposed `[start..end)` spans with `encode_span` and iteratively merge
/// the highest-cosine adjacent pair whenever its cosine is `>= merge_threshold`.
pub fn merge_similar_adjacent_turns<F>(
    total_samples: usize,
    cuts: &[usize],
    merge_threshold: f32,
    mut encode_span: F,
) -> Result<Vec<SplitTurn>>
where
    F: FnMut(usize, usize) -> Result<Embedding>,
{
    let mut bounds = Vec::with_capacity(cuts.len() + 2);
    bounds.push(0usize);
    for &c in cuts {
        if c > *bounds.last().unwrap() && c < total_samples {
            bounds.push(c);
        }
    }
    bounds.push(total_samples);

    let mut turns = Vec::with_capacity(bounds.len() - 1);
    for w in bounds.windows(2) {
        let emb = encode_span(w[0], w[1])?;
        turns.push(SplitTurn {
            start_sample: w[0],
            end_sample: w[1],
            embedding: emb,
        });
    }

    while turns.len() > 1 {
        let mut best: Option<(usize, f32)> = None;
        for i in 0..(turns.len() - 1) {
            let c = turns[i].embedding.cosine(&turns[i + 1].embedding);
            if best.map_or(true, |(_, b)| c > b) {
                best = Some((i, c));
            }
        }
        let Some((idx, score)) = best else {
            break;
        };
        if score < merge_threshold {
            break;
        }
        let start = turns[idx].start_sample;
        let end = turns[idx + 1].end_sample;
        let merged_emb = encode_span(start, end)?;
        turns[idx] = SplitTurn {
            start_sample: start,
            end_sample: end,
            embedding: merged_emb,
        };
        turns.remove(idx + 1);
    }
    Ok(turns)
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

    #[test]
    fn propose_turn_cuts_recovers_aba_with_adjacent_windows() {
        // Synthetic A (0..3s) -> B (3..4.5s) -> A (4.5..7.5s) with win=1.5s, hop=0.25s, collar=1.5s
        let mut raw_a = [0.0f32; 192]; raw_a[0] = 1.0;
        let mut raw_b = [0.0f32; 192]; raw_b[1] = 1.0;
        let mut wins = Vec::new();
        let mut s = 0.0f64;
        while s + 1.5 <= 7.5 + 1e-6 {
            let e = s + 1.5;
            // Weight by exact overlap with B in [3.0..4.5]
            let ov_b = (e.min(4.5) - s.max(3.0)).max(0.0) as f32 / 1.5;
            let ov_a = 1.0 - ov_b;
            let mut v = [0.0f32; 192];
            v[0] = ov_a;
            v[1] = ov_b;
            wins.push((s, e, Embedding::new(&v).unwrap()));
            s += 0.25;
        }
        let cfg = TurnSplitConfig {
            win_s: 1.5,
            hop_s: 0.25,
            min_turn_s: 1.0,
            collar_s: 1.5,
            split_threshold: 0.5,
            merge_threshold: 0.63,
            snap_ms: 0,
        };
        let cuts = propose_turn_cuts(&wins, 7.5, cfg).unwrap();
        assert_eq!(cuts.len(), 2, "expected 2 cuts for A->B->A, got {cuts:?}");
        assert!((cuts[0] - 3.0).abs() <= 0.26, "first cut {cuts:?}");
        assert!((cuts[1] - 4.5).abs() <= 0.26, "second cut {cuts:?}");

        // Pure monologue A (0..7.5s) produces zero cuts.
        let mono: Vec<_> = wins
            .iter()
            .map(|(ws, we, _)| (*ws, *we, Embedding::new(&raw_a).unwrap()))
            .collect();
        assert!(propose_turn_cuts(&mono, 7.5, cfg).unwrap().is_empty());
        let _ = raw_b;
    }

    #[test]
    fn turn_split_config_rejects_invalid_params() {
        assert!(TurnSplitConfig::default().validate().is_ok());
        let mut bad = TurnSplitConfig::default();
        bad.collar_s = 1.0; // < win_s
        assert!(bad.validate().is_err());
        let mut bad2 = TurnSplitConfig::default();
        bad2.min_turn_s = 0.1;
        assert!(bad2.validate().is_err());
        let mut bad3 = TurnSplitConfig::default();
        bad3.split_threshold = f32::NAN;
        assert!(bad3.validate().is_err());
    }

    #[test]
    fn snap_cuts_to_energy_troughs_picks_quiet_gap() {
        // 4 seconds of speech at 16 kHz with a quiet 80 ms dip centered at 2.08 s
        let mut pcm = vec![0.4f32; 64_000];
        let dip_center = 33_280usize; // 2.08 s (+80 ms from 2.00 s)
        for s in &mut pcm[(dip_center - 640)..(dip_center + 640)] {
            *s = 0.001;
        }
        let snapped = snap_cuts_to_energy_troughs(&pcm, &[2.0], 1.25, 150);
        assert_eq!(snapped.len(), 1);
        assert!(
            (snapped[0] as isize - dip_center as isize).abs() <= 320,
            "expected snap near {dip_center}, got {}",
            snapped[0]
        );
    }

    #[test]
    fn merge_similar_adjacent_turns_collapses_same_speaker_and_preserves_aba() -> Result<()> {
        let mut raw_a = [0.0f32; 192]; raw_a[0] = 1.0;
        let mut raw_b = [0.0f32; 192]; raw_b[1] = 1.0;
        let a = Embedding::new(&raw_a)?;
        let b = Embedding::new(&raw_b)?;

        // Same speaker split into 3 pieces collapses back to 1 full span.
        let mono = merge_similar_adjacent_turns(96_000, &[32_000, 64_000], 0.63, |_, _| {
            Ok(a.clone())
        })?;
        assert_eq!(mono.len(), 1);
        assert_eq!((mono[0].start_sample, mono[0].end_sample), (0, 96_000));

        // A -> B -> A preserves all 3 spans because adjacent pairs are orthogonal.
        let aba = merge_similar_adjacent_turns(96_000, &[32_000, 64_000], 0.63, |s, _| {
            if s == 32_000 {
                Ok(b.clone())
            } else {
                Ok(a.clone())
            }
        })?;
        assert_eq!(aba.len(), 3);
        assert_eq!((aba[0].start_sample, aba[0].end_sample), (0, 32_000));
        assert_eq!((aba[1].start_sample, aba[1].end_sample), (32_000, 64_000));
        assert_eq!((aba[2].start_sample, aba[2].end_sample), (64_000, 96_000));
        Ok(())
    }
}
