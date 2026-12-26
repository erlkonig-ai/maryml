//! Cosine & shrinkage-LDA speaker voiceprint over Voxtral mid-depth
//! `Vox_L16` frames (`Ears::listen_with_prosody`, Goal `e97f1ce7`, Horizon `16e4791c`).
//!
//! One unified [`SpeakerVoiceprint`] (`VP03`, `20,488` bytes for `dim = 1280`)
//! supports both:
//! - **Positive-only enrollment** ([`VoiceprintAccumulator`]): zero negative
//!   training, `frame_bg_mean = 0`, `frame_dir = normalize(mu_pos)` (strong for
//!   isolated `1–2`-word and `>= 3`-word remarks);
//! - **Background-centered shrinkage LDA** ([`fit_discriminative_voiceprint`]):
//!   centers frames on generic background speech `mu_bg` and solves
//!   `(0.5 * (Cov_pos + Cov_bg) + alpha * I) w = mu_pos - mu_bg` via conjugate
//!   gradient (zero extra neural weights, one dot product per 80 ms frame),
//!   removing the shared generic-speech offset and correlated nuisance subspace
//!   that dilute raw cosine under `0 dB` simultaneous two-voice overlaps.
//!
//! Both paths produce the exact same [`SpeakerVoiceprint`] and share one
//! scoring loop returning:
//! - `utt_cos`: cosine similarity of the utterance `[mean, std]` vector
//!   (speech-vs-nonspeech gate);
//! - `top15_cos`: mean cosine similarity of the top 15% best-matching active
//!   centered frames (recommended for `1–2`-word remarks and simultaneous
//!   two-voice overlaps);
//! - `top25_cos`: mean cosine similarity of the top 25% best-matching active
//!   centered frames.

use std::collections::VecDeque;

use anyhow::{Result, anyhow, ensure};

/// Default relative frame-RMS threshold (`frame_rms >= 0.35 * clip_rms`) used to
/// exclude leading/trailing silence padding when fitting or scoring a voiceprint.
pub const DEFAULT_ACTIVE_REL_RMS: f32 = 0.35;

/// Default scale-invariant shrinkage fraction (`alpha = 0.25 * mean_diag(Cov_pool)`)
/// for [`fit_discriminative_voiceprint`].
pub const DEFAULT_LDA_SHRINK_FRAC: f64 = 0.25;

/// Default conjugate-gradient iteration budget for [`fit_discriminative_voiceprint`].
pub const DEFAULT_LDA_CG_ITERS: usize = 60;

const WIRE_MAGIC: [u8; 4] = *b"VP03";

/// Per-frame active-energy mask over `n_frames` windows of `samples_per_frame`
/// PCM samples (`1280` for Voxtral 80 ms tokens at 16 kHz).
///
/// Marks frame `t` active iff its RMS is at least `rel_rms_threshold * clip_rms`.
/// If no frame passes (e.g. an all-silent clip), returns all-`true` so callers
/// never divide by zero.
pub fn active_frame_mask(
    pcm: &[f32],
    n_frames: usize,
    samples_per_frame: usize,
    rel_rms_threshold: f32,
) -> Vec<bool> {
    if n_frames == 0 {
        return Vec::new();
    }
    if samples_per_frame == 0 || pcm.is_empty() {
        return vec![true; n_frames];
    }
    let clip_rms = rms_slice(pcm).max(1e-8);
    let cutoff = rel_rms_threshold.max(0.0) * clip_rms;
    let mut mask = Vec::with_capacity(n_frames);
    for t in 0..n_frames {
        let s0 = (t * samples_per_frame).min(pcm.len());
        let s1 = ((t + 1) * samples_per_frame).min(pcm.len());
        let frame_rms = if s1 > s0 { rms_slice(&pcm[s0..s1]) } else { 0.0 };
        mask.push(frame_rms >= cutoff);
    }
    if !mask.iter().any(|&a| a) {
        mask.fill(true);
    }
    mask
}

/// Speaker voiceprint similarity scores for an utterance against a [`SpeakerVoiceprint`].
/// Higher values indicate closer match to the enrolled speaker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceprintScore {
    /// Cosine similarity of the utterance `[mean, std]` vector to the enrolled centroid.
    /// Useful as a speech-vs-nonspeech gate and for isolated `>= 3`-word utterances.
    pub utt_cos: f32,
    /// Mean cosine similarity of the top 15% best-matching active centered frames along
    /// `frame_dir`. Recommended for isolated `1–2`-word remarks and simultaneous
    /// two-voice overlap attribution.
    pub top15_cos: f32,
    /// Mean cosine similarity of the top 25% best-matching active centered frames along
    /// `frame_dir`.
    pub top25_cos: f32,
}

/// Online running-mean accumulator for fitting a positive-only [`SpeakerVoiceprint`]
/// without retaining raw audio or frame buffers in memory.
#[derive(Clone, Debug)]
pub struct VoiceprintAccumulator {
    dim: usize,
    n_utts: usize,
    utt_mean: Vec<f64>,
    n_frames: usize,
    frame_mean: Vec<f64>,
}

impl VoiceprintAccumulator {
    /// Start an empty accumulator for `dim`-wide encoder frames (`1280` for Voxtral `Vox_L16`).
    pub fn new(dim: usize) -> Result<Self> {
        ensure!(dim > 0, "VoiceprintAccumulator requires dim > 0");
        Ok(Self {
            dim,
            n_utts: 0,
            utt_mean: vec![0.0; dim * 2],
            n_frames: 0,
            frame_mean: vec![0.0; dim],
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }


    pub fn utterances(&self) -> usize {
        self.n_utts
    }

    pub fn frames(&self) -> usize {
        self.n_frames
    }

    /// Observe one positive utterance (`[count, dim]` row-major `f32` frames).
    /// When `active` is `Some`, only `active[t] == true` frames contribute (falling
    /// back to all frames if every entry is `false`).
    pub fn observe(
        &mut self,
        frames: &[f32],
        count: usize,
        active: Option<&[bool]>,
    ) -> Result<()> {
        validate_frames(frames, count, self.dim, active)?;
        let use_mask = active.filter(|m| m.iter().any(|&a| a));

        let utt = pool_mean_std(frames, count, self.dim, use_mask);
        self.n_utts += 1;
        let inv_u = 1.0 / self.n_utts as f64;
        for d in 0..self.dim * 2 {
            self.utt_mean[d] += (utt[d] as f64 - self.utt_mean[d]) * inv_u;
        }

        for t in 0..count {
            if use_mask.is_some_and(|m| !m[t]) {
                continue;
            }
            let row = &frames[t * self.dim..(t + 1) * self.dim];
            self.n_frames += 1;
            let inv_f = 1.0 / self.n_frames as f64;
            for d in 0..self.dim {
                self.frame_mean[d] += (row[d] as f64 - self.frame_mean[d]) * inv_f;
            }
        }
        Ok(())
    }

    /// Finalize the positive-only [`SpeakerVoiceprint`] (`frame_bg_mean = 0`,
    /// `frame_dir = normalize(mu_frame)`).
    pub fn finish(self) -> Result<SpeakerVoiceprint> {
        ensure!(
            self.n_utts > 0 && self.n_frames > 0,
            "VoiceprintAccumulator requires at least one observed utterance"
        );
        let mu_utt: Vec<f32> = self.utt_mean.into_iter().map(|v| v as f32).collect();
        let frame_raw: Vec<f32> = self.frame_mean.into_iter().map(|v| v as f32).collect();
        Ok(SpeakerVoiceprint {
            dim: self.dim,
            mu_utt,
            frame_bg_mean: vec![0.0; self.dim],
            frame_dir: l2_norm(&frame_raw),
        })
    }
}

/// Fit a background-centered full-covariance shrinkage-LDA [`SpeakerVoiceprint`] from
/// positive target-speaker utterances (`pos_utts`) and generic non-target background
/// speech utterances (`bg_utts`).
///
/// Solves `(0.5 * (Cov_pos + Cov_bg) + alpha * I) w = mu_pos - mu_bg` via conjugate
/// gradient without materializing a `dim x dim` matrix, where
/// `alpha = shrink_frac * mean_diag(0.5 * (Cov_pos + Cov_bg))`.
pub fn fit_discriminative_voiceprint(
    pos_utts: &[(&[f32], usize, Option<&[bool]>)],
    bg_utts: &[(&[f32], usize, Option<&[bool]>)],
    dim: usize,
    shrink_frac: f64,
    cg_iters: usize,
) -> Result<SpeakerVoiceprint> {
    ensure!(dim > 0, "fit_discriminative_voiceprint requires dim > 0");
    ensure!(
        !pos_utts.is_empty() && !bg_utts.is_empty(),
        "fit_discriminative_voiceprint requires non-empty positive and background utterance slices"
    );
    ensure!(
        shrink_frac.is_finite() && shrink_frac > 0.0,
        "shrink_frac must be finite and > 0"
    );
    ensure!(cg_iters > 0, "cg_iters must be > 0");

    let mut utt_mean = vec![0.0f64; dim * 2];
    let mut mu_pos = vec![0.0f64; dim];
    let mut pos_rows: Vec<&[f32]> = Vec::new();

    for (u_idx, &(frames, count, active)) in pos_utts.iter().enumerate() {
        validate_frames(frames, count, dim, active)?;
        let use_mask = active.filter(|m| m.iter().any(|&a| a));
        let utt = pool_mean_std(frames, count, dim, use_mask);
        let inv_u = 1.0 / (u_idx + 1) as f64;
        for d in 0..dim * 2 {
            utt_mean[d] += (utt[d] as f64 - utt_mean[d]) * inv_u;
        }
        for t in 0..count {
            if use_mask.is_some_and(|m| !m[t]) {
                continue;
            }
            let row = &frames[t * dim..(t + 1) * dim];
            pos_rows.push(row);
            for d in 0..dim {
                mu_pos[d] += row[d] as f64;
            }
        }
    }

    let mut mu_bg = vec![0.0f64; dim];
    let mut bg_rows: Vec<&[f32]> = Vec::new();
    for &(frames, count, active) in bg_utts {
        validate_frames(frames, count, dim, active)?;
        let use_mask = active.filter(|m| m.iter().any(|&a| a));
        for t in 0..count {
            if use_mask.is_some_and(|m| !m[t]) {
                continue;
            }
            let row = &frames[t * dim..(t + 1) * dim];
            bg_rows.push(row);
            for d in 0..dim {
                mu_bg[d] += row[d] as f64;
            }
        }
    }

    ensure!(
        !pos_rows.is_empty() && !bg_rows.is_empty(),
        "fit_discriminative_voiceprint requires active frames in both sets"
    );
    let n_pos = pos_rows.len() as f64;
    let n_bg = bg_rows.len() as f64;
    for d in 0..dim {
        mu_pos[d] /= n_pos;
        mu_bg[d] /= n_bg;
    }

    let center_rows = |rows: &[&[f32]], mu: &[f64]| -> Vec<Vec<f32>> {
        rows.iter()
            .map(|r| (0..dim).map(|d| (r[d] as f64 - mu[d]) as f32).collect())
            .collect()
    };
    let x_pos = center_rows(&pos_rows, &mu_pos);
    let x_bg = center_rows(&bg_rows, &mu_bg);

    let mut tr = 0.0f64;
    for r in &x_pos {
        for &v in r {
            tr += (v as f64 * v as f64) / (2.0 * n_pos);
        }
    }
    for r in &x_bg {
        for &v in r {
            tr += (v as f64 * v as f64) / (2.0 * n_bg);
        }
    }
    let alpha = shrink_frac * (tr / dim as f64).max(1e-8);

    let matvec = |v: &[f64]| -> Vec<f64> {
        let mut out: Vec<f64> = v.iter().map(|&x| alpha * x).collect();
        let inv_p = 0.5 / n_pos;
        for r in &x_pos {
            let mut s = 0.0f64;
            for d in 0..dim {
                s += r[d] as f64 * v[d];
            }
            let c = s * inv_p;
            for d in 0..dim {
                out[d] += c * r[d] as f64;
            }
        }
        let inv_b = 0.5 / n_bg;
        for r in &x_bg {
            let mut s = 0.0f64;
            for d in 0..dim {
                s += r[d] as f64 * v[d];
            }
            let c = s * inv_b;
            for d in 0..dim {
                out[d] += c * r[d] as f64;
            }
        }
        out
    };

    let b: Vec<f64> = (0..dim).map(|d| mu_pos[d] - mu_bg[d]).collect();
    let mut w = vec![0.0f64; dim];
    let mut r = b;
    let mut p = r.clone();
    let mut rs_old = dot_f64(&r, &r);
    for _ in 0..cg_iters {
        if rs_old.sqrt() < 1e-8 {
            break;
        }
        let ap = matvec(&p);
        let denom = dot_f64(&p, &ap).max(1e-18);
        let step = rs_old / denom;
        for d in 0..dim {
            w[d] += step * p[d];
            r[d] -= step * ap[d];
        }
        let rs_new = dot_f64(&r, &r);
        let beta = rs_new / rs_old.max(1e-18);
        for d in 0..dim {
            p[d] = r[d] + beta * p[d];
        }
        rs_old = rs_new;
    }

    let w_f32: Vec<f32> = w.into_iter().map(|v| v as f32).collect();
    Ok(SpeakerVoiceprint {
        dim,
        mu_utt: utt_mean.into_iter().map(|v| v as f32).collect(),
        frame_bg_mean: mu_bg.into_iter().map(|v| v as f32).collect(),
        frame_dir: l2_norm(&w_f32),
    })
}

/// Compact speaker voiceprint (`20,488` bytes serialized for `dim = 1280`).
#[derive(Clone, Debug, PartialEq)]
pub struct SpeakerVoiceprint {
    dim: usize,
    mu_utt: Vec<f32>,
    frame_bg_mean: Vec<f32>,
    frame_dir: Vec<f32>,
}

impl SpeakerVoiceprint {
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Borrow this voiceprint's background-speech frame mean (`len == dim`).
    pub fn frame_bg_mean(&self) -> &[f32] {
        &self.frame_bg_mean
    }

    /// Score a single `dim`-wide `80 ms` encoder frame against this voiceprint's
    /// centered `frame_dir` (zero heap allocation; `< 2 us` for `dim = 1280`).
    pub fn score_frame(&self, frame: &[f32]) -> Result<f32> {
        ensure!(
            frame.len() == self.dim,
            "score_frame len {} != dim ({})",
            frame.len(),
            self.dim
        );
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for d in 0..self.dim {
            let v = frame[d];
            ensure!(v.is_finite(), "score_frame contains non-finite value");
            let c = v as f64 - self.frame_bg_mean[d] as f64;
            let w = self.frame_dir[d] as f64;
            dot += c * w;
            na += c * c;
            nb += w * w;
        }
        let denom = (na * nb).sqrt();
        if denom < 1e-12 {
            Ok(0.0)
        } else {
            Ok((dot / denom) as f32)
        }
    }

    /// Score `[count, dim]` row-major `f32` frames against this voiceprint.
    pub fn score(
        &self,
        frames: &[f32],
        count: usize,
        active: Option<&[bool]>,
    ) -> Result<VoiceprintScore> {
        validate_frames(frames, count, self.dim, active)?;
        let use_mask = active.filter(|m| m.iter().any(|&a| a));

        let utt = pool_mean_std(frames, count, self.dim, use_mask);
        let utt_cos = cosine(&utt, &self.mu_utt);

        let dir_norm = l2_norm(&self.frame_dir);
        let mut centered = vec![0.0f32; self.dim];
        let mut cos_scores = Vec::with_capacity(count);
        for t in 0..count {
            if use_mask.is_some_and(|m| !m[t]) {
                continue;
            }
            let row = &frames[t * self.dim..(t + 1) * self.dim];
            for d in 0..self.dim {
                centered[d] = row[d] - self.frame_bg_mean[d];
            }
            cos_scores.push(cosine(&centered, &dir_norm));
        }

        cos_scores.sort_by(|a, b| b.total_cmp(a));
        Ok(VoiceprintScore {
            utt_cos,
            top15_cos: top_frac_mean_sorted(&cos_scores, 0.15),
            top25_cos: top_frac_mean_sorted(&cos_scores, 0.25),
        })
    }

    /// Encode this voiceprint into a self-describing little-endian binary payload
    /// (`VP03` magic + `dim: u32` + `4 * dim` little-endian `f32` values).
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.dim * 4 * 4);
        out.extend_from_slice(&WIRE_MAGIC);
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        for slice in [&self.mu_utt, &self.frame_bg_mean, &self.frame_dir] {
            for &v in slice {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Decode a voiceprint written by [`Self::to_le_bytes`], verifying magic,
    /// geometry, and finiteness.
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= 8 && bytes[0..4] == WIRE_MAGIC,
            "invalid SpeakerVoiceprint header"
        );
        let dim = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        ensure!(dim > 0, "SpeakerVoiceprint dim must be > 0");
        let expected_len = 8usize
            .checked_add(dim.checked_mul(4 * 4).ok_or_else(|| anyhow::anyhow!("dim overflow"))?)
            .ok_or_else(|| anyhow::anyhow!("size overflow"))?;
        ensure!(
            bytes.len() == expected_len,
            "SpeakerVoiceprint payload len {} != expected {expected_len} for dim={dim}",
            bytes.len()
        );
        let mut floats = Vec::with_capacity(dim * 4);
        for chunk in bytes[8..].chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            ensure!(v.is_finite(), "SpeakerVoiceprint contains non-finite value");
            floats.push(v);
        }
        let d2 = dim * 2;
        Ok(Self {
            dim,
            mu_utt: floats[0..d2].to_vec(),
            frame_bg_mean: floats[d2..d2 + dim].to_vec(),
            frame_dir: floats[d2 + dim..d2 + 2 * dim].to_vec(),
        })
    }
}

/// One enrolled speaker inside a [`SpeakerBank`] (Goal `c609e223`).
#[derive(Clone, Debug, PartialEq)]
pub struct SpeakerEntry {
    /// Caller-chosen opaque speaker identifier (e.g. Relations persona label or ID).
    pub speaker: String,
    /// Enrolled [`SpeakerVoiceprint`] (`VP03`).
    pub voiceprint: SpeakerVoiceprint,
    /// Minimum calibrated `top15_cos` score required to identify this speaker.
    pub min_score: f32,
}

/// Configuration for open-set multi-speaker attribution with explicit `Unknown` abstention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttributionConfig {
    /// Minimum margin (`top_score - runner_up_score`) required when `>= 2` speakers are enrolled.
    /// Prevents ambiguous close-margin overlaps from triggering familiar address (`c609e223` `872a8919`).
    pub min_margin: f32,
}

impl Default for AttributionConfig {
    fn default() -> Self {
        Self { min_margin: 0.04 }
    }
}

/// Reason a [`SpeakerBank`] abstained as [`AttributionDecision::Unknown`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnknownReason {
    EmptyBank,
    BelowThreshold,
    AmbiguousMargin,
}

/// Explicit open-set attribution outcome: never conflates an unknown or ambiguous
/// speaker with an enrolled person (`c609e223` `872a8919`).
#[derive(Clone, Debug, PartialEq)]
pub enum AttributionDecision {
    Identified {
        speaker: String,
        score: f32,
        runner_up_score: Option<f32>,
        margin: f32,
    },
    Unknown {
        top_speaker: Option<String>,
        top_score: f32,
        margin: f32,
        reason: UnknownReason,
    },
}

/// Multi-speaker bank over [`SpeakerVoiceprint`]s with explicit `Unknown` abstention.
#[derive(Clone, Debug)]
pub struct SpeakerBank {
    dim: usize,
    entries: Vec<SpeakerEntry>,
}

impl SpeakerBank {
    pub fn new(dim: usize) -> Result<Self> {
        ensure!(dim > 0, "SpeakerBank requires dim > 0");
        Ok(Self {
            dim,
            entries: Vec::new(),
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Average non-zero `frame_bg_mean` across enrolled speakers in this bank,
    /// useful as a warm-start centering reference for [`OnlineRoomDiarizer`].
    pub fn reference_bg_mean(&self) -> Option<Vec<f32>> {
        let mut acc = vec![0.0f64; self.dim];
        let mut used = 0usize;
        for entry in &self.entries {
            let bg = entry.voiceprint.frame_bg_mean();
            if bg.len() == self.dim && bg.iter().any(|&v| v.abs() > 1e-8) {
                for d in 0..self.dim {
                    acc[d] += f64::from(bg[d]);
                }
                used += 1;
            }
        }
        if used == 0 {
            None
        } else {
            let inv = 1.0 / (used as f64);
            Some(acc.into_iter().map(|v| (v * inv) as f32).collect())
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[SpeakerEntry] {
        &self.entries
    }

    /// Enroll one speaker voiceprint with its calibrated `min_score` threshold.
    pub fn push(&mut self, speaker: impl Into<String>, voiceprint: SpeakerVoiceprint, min_score: f32) -> Result<()> {
        let speaker = speaker.into();
        ensure!(!speaker.is_empty(), "SpeakerBank speaker id must be non-empty");
        ensure!(
            voiceprint.dim() == self.dim,
            "voiceprint dim {} != bank dim {}",
            voiceprint.dim(),
            self.dim
        );
        ensure!(min_score.is_finite(), "min_score must be finite");
        self.entries.push(SpeakerEntry {
            speaker,
            voiceprint,
            min_score,
        });
        Ok(())
    }

    /// Attribute a clip (`[count, dim]` frames) using `top15_cos` against every enrolled speaker.
    pub fn attribute(
        &self,
        frames: &[f32],
        count: usize,
        active: Option<&[bool]>,
        cfg: AttributionConfig,
    ) -> Result<AttributionDecision> {
        validate_frames(frames, count, self.dim, active)?;
        let mut scores = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let sc = entry.voiceprint.score(frames, count, active)?;
            scores.push(sc.top15_cos);
        }
        Ok(self.decide_from_scores(&scores, cfg))
    }

    /// Apply threshold and runner-up margin rules to precomputed per-entry scores.
    pub fn decide_from_scores(&self, scores: &[f32], cfg: AttributionConfig) -> AttributionDecision {
        if self.entries.is_empty() || scores.len() != self.entries.len() {
            return AttributionDecision::Unknown {
                top_speaker: None,
                top_score: f32::NEG_INFINITY,
                margin: 0.0,
                reason: UnknownReason::EmptyBank,
            };
        }
        let mut best_i = 0usize;
        let mut best_s = scores[0];
        let mut second_s = f32::NEG_INFINITY;
        for (i, &s) in scores.iter().enumerate().skip(1) {
            if s > best_s {
                second_s = best_s;
                best_s = s;
                best_i = i;
            } else if s > second_s {
                second_s = s;
            }
        }
        let entry = &self.entries[best_i];
        let runner_up = (self.entries.len() >= 2).then_some(second_s);
        let margin = runner_up.map_or(f32::INFINITY, |r| best_s - r);
        if !(best_s >= entry.min_score) {
            return AttributionDecision::Unknown {
                top_speaker: Some(entry.speaker.clone()),
                top_score: best_s,
                margin,
                reason: UnknownReason::BelowThreshold,
            };
        }
        if let Some(r) = runner_up {
            if !(best_s - r >= cfg.min_margin) {
                return AttributionDecision::Unknown {
                    top_speaker: Some(entry.speaker.clone()),
                    top_score: best_s,
                    margin: best_s - r,
                    reason: UnknownReason::AmbiguousMargin,
                };
            }
        }
        AttributionDecision::Identified {
            speaker: entry.speaker.clone(),
            score: best_s,
            runner_up_score: runner_up,
            margin,
        }
    }
}

/// Configuration for continuous sliding-window `80 ms` streaming speaker attribution
/// (`Horizon 16e4791c` & `Goal c609e223`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamingConfig {
    /// Sliding window length in `80 ms` frames (e.g. `12` = `0.96 s`).
    pub window_frames: usize,
    /// Minimum active speech-energy frames inside the window before evaluating attribution.
    pub min_active_frames: usize,
    /// Relative frame RMS threshold inside the window (`DEFAULT_ACTIVE_REL_RMS = 0.35`).
    pub rel_rms_threshold: f32,
    /// Absolute RMS silence floor (frames below this never count as active speech).
    pub min_abs_rms: f32,
    /// Consecutive sliding-window identifications of the same speaker required to trigger
    /// (rejects single-frame glitches; e.g. `2`–`3` frames = `160`–`240 ms`).
    pub sustain_frames: usize,
    /// Refractory cooldown in `80 ms` frames after a trigger (prevents multi-firing on one remark).
    pub cooldown_frames: usize,
    /// Open-set threshold & margin config.
    pub attribution: AttributionConfig,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            window_frames: 12,
            min_active_frames: 4,
            rel_rms_threshold: DEFAULT_ACTIVE_REL_RMS,
            min_abs_rms: 0.004,
            sustain_frames: 2,
            cooldown_frames: 25, // 2.0 s @ 80 ms/frame
            attribution: AttributionConfig::default(),
        }
    }
}

/// Confirmed streaming speaker attribution event emitted by [`StreamingAttributionGate`].
#[derive(Clone, Debug, PartialEq)]
pub struct StreamTrigger {
    /// Zero-based `80 ms` frame index when the trigger fired.
    pub frame_idx: usize,
    pub speaker: String,
    pub score: f32,
    pub margin: f32,
}

/// Stateful continuous-stream `80 ms` sliding-window attribution gate over a [`SpeakerBank`].
///
/// Consumes one `Vox_L16` frame and its PCM RMS at a time, scores every enrolled speaker in
/// `O(n_speakers * dim)` without retaining raw PCM, requires `sustain_frames` consecutive
/// identifications above threshold + margin, and enters a `cooldown_frames` refractory period
/// after each emitted [`StreamTrigger`].
#[derive(Clone, Debug)]
pub struct StreamingAttributionGate {
    bank: SpeakerBank,
    cfg: StreamingConfig,
    ring: VecDeque<(f32, Vec<f32>)>,
    frame_idx: usize,
    cooldown_left: usize,
    sustain_speaker: Option<String>,
    sustain_count: usize,
}

impl StreamingAttributionGate {
    pub fn new(bank: SpeakerBank, cfg: StreamingConfig) -> Result<Self> {
        ensure!(cfg.window_frames > 0, "window_frames must be > 0");
        ensure!(cfg.min_active_frames > 0, "min_active_frames must be > 0");
        ensure!(
            cfg.min_active_frames <= cfg.window_frames,
            "min_active_frames ({}) > window_frames ({})",
            cfg.min_active_frames,
            cfg.window_frames
        );
        ensure!(cfg.sustain_frames > 0, "sustain_frames must be > 0");
        Ok(Self {
            bank,
            cfg,
            ring: VecDeque::with_capacity(cfg.window_frames + 1),
            frame_idx: 0,
            cooldown_left: 0,
            sustain_speaker: None,
            sustain_count: 0,
        })
    }

    pub fn frame_idx(&self) -> usize {
        self.frame_idx
    }

    pub fn bank(&self) -> &SpeakerBank {
        &self.bank
    }

    pub fn reset(&mut self) {
        self.ring.clear();
        self.frame_idx = 0;
        self.cooldown_left = 0;
        self.sustain_speaker = None;
        self.sustain_count = 0;
    }

    /// Advance the continuous stream by one `80 ms` `Vox_L16` frame and its PCM RMS.
    pub fn push_frame(&mut self, frame: &[f32], frame_rms: f32) -> Result<Option<StreamTrigger>> {
        ensure!(frame_rms.is_finite() && frame_rms >= 0.0, "invalid frame_rms");
        let mut frame_scores = Vec::with_capacity(self.bank.len());
        for entry in self.bank.entries() {
            frame_scores.push(entry.voiceprint.score_frame(frame)?);
        }
        let cur_idx = self.frame_idx;
        self.frame_idx += 1;

        if self.cooldown_left > 0 {
            self.cooldown_left -= 1;
            self.ring.clear();
            self.sustain_speaker = None;
            self.sustain_count = 0;
            return Ok(None);
        }
        if self.ring.len() == self.cfg.window_frames {
            self.ring.pop_front();
        }
        self.ring.push_back((frame_rms, frame_scores));
        if self.bank.is_empty() || self.ring.len() < self.cfg.min_active_frames {
            return Ok(None);
        }

        let win_rms = (self
            .ring
            .iter()
            .map(|(r, _)| (*r as f64) * (*r as f64))
            .sum::<f64>()
            / self.ring.len() as f64)
            .sqrt() as f32;
        let cutoff = (self.cfg.rel_rms_threshold * win_rms).max(self.cfg.min_abs_rms);

        let active_idx: Vec<usize> = self
            .ring
            .iter()
            .enumerate()
            .filter_map(|(i, (r, _))| (*r >= cutoff).then_some(i))
            .collect();
        if active_idx.len() < self.cfg.min_active_frames {
            self.sustain_speaker = None;
            self.sustain_count = 0;
            return Ok(None);
        }

        let mut win_scores = Vec::with_capacity(self.bank.len());
        let mut buf = Vec::with_capacity(active_idx.len());
        // Require at least `sustain_frames` top active frames (never a single glitch frame!)
        // so one isolated spike inside the ring buffer cannot trigger across consecutive steps.
        let top_k = ((active_idx.len() as f32 * 0.15).ceil() as usize)
            .max(self.cfg.sustain_frames)
            .min(active_idx.len());
        for s_idx in 0..self.bank.len() {
            buf.clear();
            for &i in &active_idx {
                buf.push(self.ring[i].1[s_idx]);
            }
            buf.sort_by(|a, b| b.total_cmp(a));
            let s: f32 = buf.iter().take(top_k).sum::<f32>() / top_k as f32;
            win_scores.push(s);
        }

        match self.bank.decide_from_scores(&win_scores, self.cfg.attribution) {
            AttributionDecision::Identified {
                speaker,
                score,
                margin,
                ..
            } => {
                if self.sustain_speaker.as_deref() == Some(speaker.as_str()) {
                    self.sustain_count += 1;
                } else {
                    self.sustain_speaker = Some(speaker.clone());
                    self.sustain_count = 1;
                }
                if self.sustain_count >= self.cfg.sustain_frames {
                    self.sustain_speaker = None;
                    self.sustain_count = 0;
                    self.cooldown_left = self.cfg.cooldown_frames;
                    if self.cfg.cooldown_frames > 0 {
                        self.ring.clear();
                    }
                    return Ok(Some(StreamTrigger {
                        frame_idx: cur_idx,
                        speaker,
                        score,
                        margin,
                    }));
                }
                Ok(None)
            }
            AttributionDecision::Unknown { .. } => {
                self.sustain_speaker = None;
                self.sustain_count = 0;
                Ok(None)
            }
        }
    }
}

fn validate_frames(
    frames: &[f32],
    count: usize,
    dim: usize,
    active: Option<&[bool]>,
) -> Result<()> {
    ensure!(count > 0, "voiceprint requires count > 0");
    let expected = count
        .checked_mul(dim)
        .ok_or_else(|| anyhow::anyhow!("frame count * dim overflow"))?;
    ensure!(
        frames.len() == expected,
        "frames len {} != count ({count}) * dim ({dim})",
        frames.len()
    );
    if let Some(mask) = active {
        ensure!(
            mask.len() == count,
            "active mask len {} != count ({count})",
            mask.len()
        );
    }
    ensure!(
        frames.iter().all(|v| v.is_finite()),
        "frames contain non-finite values"
    );
    Ok(())
}

fn rms_slice(xs: &[f32]) -> f32 {
    if xs.is_empty() {
        return 0.0;
    }
    let sq: f64 = xs.iter().map(|&v| (v as f64) * (v as f64)).sum();
    (sq / xs.len() as f64).sqrt() as f32
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn pool_mean_std(
    frames: &[f32],
    count: usize,
    dim: usize,
    active: Option<&[bool]>,
) -> Vec<f32> {
    let mut mean = vec![0.0f64; dim];
    let mut n = 0usize;
    for t in 0..count {
        if active.is_some_and(|m| !m[t]) {
            continue;
        }
        let row = &frames[t * dim..(t + 1) * dim];
        for d in 0..dim {
            mean[d] += row[d] as f64;
        }
        n += 1;
    }
    let inv = 1.0 / n.max(1) as f64;
    for v in &mut mean {
        *v *= inv;
    }
    let mut var = vec![0.0f64; dim];
    for t in 0..count {
        if active.is_some_and(|m| !m[t]) {
            continue;
        }
        let row = &frames[t * dim..(t + 1) * dim];
        for d in 0..dim {
            let diff = row[d] as f64 - mean[d];
            var[d] += diff * diff;
        }
    }
    let mut out = Vec::with_capacity(dim * 2);
    for &m in &mean {
        out.push(m as f32);
    }
    for &v in &var {
        out.push((v * inv).sqrt() as f32);
    }
    out
}

fn l2_norm(xs: &[f32]) -> Vec<f32> {
    let n = xs.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32;
    if n < 1e-8 {
        vec![0.0; xs.len()]
    } else {
        xs.iter().map(|&v| v / n).collect()
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

fn top_frac_mean_sorted(desc_scores: &[f32], frac: f32) -> f32 {
    if desc_scores.is_empty() {
        return 0.0;
    }
    let k = ((desc_scores.len() as f32 * frac).ceil() as usize).clamp(1, desc_scores.len());
    desc_scores[..k].iter().sum::<f32>() / k as f32
}

/// Parameters for a deterministic 3D shoebox image-source room impulse response
/// (Allen & Berkley 1979) with frequency-dependent diffuse tail damping and
/// optional MEMS microphone spectral tilt (`150 Hz` HPF + `4 kHz` shelf).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShoeboxRoomSpec {
    /// Room dimensions `[lx, ly, lz]` in meters.
    pub dims: [f32; 3],
    /// Sound source coordinates `[x, y, z]` in meters.
    pub src: [f32; 3],
    /// Microphone coordinates `[x, y, z]` in meters.
    pub mic: [f32; 3],
    /// Nominal Sabine reverberation time `RT60` in seconds (`>= 0.08`).
    pub rt60_s: f32,
    /// Whether to apply mild MEMS microphone shaping (`150 Hz` HPF + off-axis HF shelf).
    pub mems_eq: bool,
}

/// Four diverse shoebox rooms spanning small-to-large domestic acoustics
/// (`3.8..6.2 m`, `RT60 = 0.28..0.62 s`, mixed flat and MEMS-shaped mics)
/// verified for reverberation-invariant voiceprint enrollment (`Horizon 16e4791c`).
pub const fn default_enrollment_rooms() -> [ShoeboxRoomSpec; 4] {
    [
        ShoeboxRoomSpec { dims: [3.8, 3.1, 2.45], src: [1.1, 2.5, 1.15], mic: [2.4, 1.0, 0.70], rt60_s: 0.28, mems_eq: false },
        ShoeboxRoomSpec { dims: [4.4, 3.5, 2.55], src: [3.5, 2.8, 1.20], mic: [1.4, 1.1, 0.75], rt60_s: 0.40, mems_eq: true },
        ShoeboxRoomSpec { dims: [4.9, 3.8, 2.60], src: [0.9, 3.0, 1.10], mic: [3.4, 1.3, 0.65], rt60_s: 0.52, mems_eq: false },
        ShoeboxRoomSpec { dims: [6.2, 4.6, 2.95], src: [5.0, 3.7, 1.25], mic: [2.1, 1.4, 0.80], rt60_s: 0.62, mems_eq: true },
    ]
}

/// Synthesize a unit-energy, direct-arrival-aligned 3D shoebox image-source RIR.
pub fn synthesize_shoebox_rir(spec: ShoeboxRoomSpec, sample_rate: usize) -> Result<Vec<f32>> {
    ensure!(sample_rate >= 8_000, "sample_rate ({sample_rate}) must be >= 8000 Hz");
    let [lx, ly, lz] = spec.dims;
    ensure!(
        lx > 0.5 && ly > 0.5 && lz > 0.5 && spec.rt60_s.is_finite() && spec.rt60_s >= 0.08,
        "invalid shoebox room spec {spec:?}"
    );
    let c = 343.0f32;
    let vol = lx * ly * lz;
    let area = 2.0 * (lx * ly + ly * lz + lz * lx);
    let alpha = (0.161 * vol / (area * spec.rt60_s)).clamp(0.03, 0.92);
    let refl = (1.0 - alpha).sqrt();

    let max_len = ((spec.rt60_s * 1.15 * sample_rate as f32).round() as usize).clamp(512, sample_rate);
    let max_dist = (max_len as f32 / sample_rate as f32) * c;
    let nx = ((max_dist / lx).ceil() as i32).min(9);
    let ny = ((max_dist / ly).ceil() as i32).min(9);
    let nz = ((max_dist / lz).ceil() as i32).min(7);

    let mut rir = vec![0.0f32; max_len];
    let mut direct_idx = 0usize;
    for mx in -nx..=nx {
        let ix_pos = if mx % 2 == 0 {
            mx as f32 * lx + spec.src[0]
        } else {
            (mx + 1) as f32 * lx - spec.src[0]
        };
        for my in -ny..=ny {
            let iy_pos = if my % 2 == 0 {
                my as f32 * ly + spec.src[1]
            } else {
                (my + 1) as f32 * ly - spec.src[1]
            };
            for mz in -nz..=nz {
                let iz_pos = if mz % 2 == 0 {
                    mz as f32 * lz + spec.src[2]
                } else {
                    (mz + 1) as f32 * lz - spec.src[2]
                };
                let dx = ix_pos - spec.mic[0];
                let dy = iy_pos - spec.mic[1];
                let dz = iz_pos - spec.mic[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.08);
                let delay_f = dist * sample_rate as f32 / c;
                let idx = delay_f.floor() as usize;
                if idx + 1 >= max_len {
                    continue;
                }
                let bounces = mx.abs() + my.abs() + mz.abs();
                let amp = refl.powi(bounces) / dist;
                let frac = delay_f - idx as f32;
                rir[idx] += amp * (1.0 - frac);
                rir[idx + 1] += amp * frac;
                if bounces == 0 {
                    direct_idx = idx;
                }
            }
        }
    }

    // Progressive high-frequency wall/air damping on the reverberant tail (after direct + 3 ms).
    let tail_start = (direct_idx + (sample_rate * 3 / 1000).max(1)).min(max_len);
    let mut lp = 0.0f32;
    for t in tail_start..max_len {
        let frac = ((t - tail_start) as f32 / (max_len - tail_start).max(1) as f32).clamp(0.0, 1.0);
        let a = 0.25 + 0.55 * frac;
        lp = (1.0 - a) * rir[t] + a * lp;
        rir[t] = lp;
    }

    let trimmed = rir[direct_idx..].to_vec();
    let energy: f64 = trimmed.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let norm = energy.sqrt().max(1e-8) as f32;
    Ok(trimmed.into_iter().map(|v| v / norm).collect())
}

/// Convolve mono PCM with a sparse-thresholded room impulse response (and optional MEMS EQ),
/// preserving the input's RMS energy.
pub fn convolve_room_rir(pcm: &[f32], rir: &[f32], mems_eq: bool, sample_rate: usize) -> Vec<f32> {
    if pcm.is_empty() || rir.is_empty() {
        return pcm.to_vec();
    }
    let in_rms = rms_slice(pcm).max(1e-8);
    let taps: Vec<(usize, f32)> = rir
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v.abs() > 3e-4)
        .map(|(k, &v)| (k, v))
        .collect();
    let n = pcm.len();
    let mut out = vec![0.0f32; n];
    for &(k, h) in &taps {
        if k >= n {
            break;
        }
        for (d, &s) in out[k..n].iter_mut().zip(pcm[..n - k].iter()) {
            *d += s * h;
        }
    }
    if mems_eq && sample_rate >= 8_000 {
        let rc_hp = 1.0 / (2.0 * std::f32::consts::PI * 150.0);
        let dt = 1.0 / sample_rate as f32;
        let alpha_hp = rc_hp / (rc_hp + dt);
        let mut y_hp = 0.0f32;
        let mut x_prev = 0.0f32;
        let mut y_lp = 0.0f32;
        for sample in &mut out {
            let x = *sample;
            y_hp = alpha_hp * (y_hp + x - x_prev);
            x_prev = x;
            y_lp = 0.65 * y_hp + 0.35 * y_lp;
            *sample = 0.65 * y_hp + 0.35 * y_lp;
        }
    }
    let out_rms = rms_slice(&out);
    if out_rms > 1e-8 {
        let sc = in_rms / out_rms;
        for v in &mut out {
            *v = (*v * sc).clamp(-0.98, 0.98);
        }
    }
    out
}

/// Mix `fg` into `bg` at exact `snr_db` measured over `fg`'s active sample interval
/// (`|fg[i]| >= 0.15 * rms(fg)`), avoiding silent-gap SNR inflation.
pub fn mix_active_snr(bg: &[f32], fg: &[f32], snr_db: f32) -> Vec<f32> {
    let n = fg.len().min(bg.len());
    if n == 0 {
        return Vec::new();
    }
    let fg_full = rms_slice(&fg[..n]).max(1e-8);
    let (mut fg_sq, mut bg_sq, mut cnt) = (0.0f64, 0.0f64, 0usize);
    for i in 0..n {
        if fg[i].abs() >= 0.15 * fg_full {
            fg_sq += (fg[i] as f64) * (fg[i] as f64);
            bg_sq += (bg[i] as f64) * (bg[i] as f64);
            cnt += 1;
        }
    }
    let fg_act = if cnt > 0 { (fg_sq / cnt as f64).sqrt() as f32 } else { fg_full };
    let bg_act = if cnt > 0 { (bg_sq / cnt as f64).sqrt() as f32 } else { rms_slice(&bg[..n]) }.max(1e-4);
    let gain = (bg_act / fg_act.max(1e-8)) * 10.0f32.powf(snr_db / 20.0);
    (0..n).map(|i| (bg[i] + fg[i] * gain).clamp(-0.98, 0.98)).collect()
}

/// Produce reverberation- and overlap-augmented PCM enrollment corpora (`RIR2VBoth`) from dry
/// positive speaker clips, generic background speech clips, and generic non-speech clips
/// (`Horizon 16e4791c`, `Goal c609e223`).
///
/// Augments BOTH positives and negatives symmetrically with disjoint shoebox RIRs plus `0 dB`
/// two-voice reverberant overlaps (`pos(RIR) + bg_speech(RIR)` and `bg_speech1(RIR) + bg_speech2(RIR)`),
/// keeping `bg_nonspeech_dry` strictly out of the two-voice speech overlap pairs while including
/// dry + reverberant copies of `bg_nonspeech_dry` in `bg_out`. Cancels both room-acoustics
/// shortcuts and double-talk nuisance variance inside [`fit_discriminative_voiceprint`] at zero
/// extra runtime cost (`20 KiB` `VP03`).
pub fn augment_living_room_enrollment(
    pos_dry: &[Vec<f32>],
    bg_speech_dry: &[Vec<f32>],
    bg_nonspeech_dry: &[Vec<f32>],
    sample_rate: usize,
) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
    ensure!(
        !pos_dry.is_empty() && bg_speech_dry.len() >= 2,
        "need >=1 positive and >=2 background speech clips"
    );
    let rooms = default_enrollment_rooms();
    let rirs: Vec<(Vec<f32>, bool)> = rooms
        .iter()
        .map(|&sp| Ok((synthesize_shoebox_rir(sp, sample_rate)?, sp.mems_eq)))
        .collect::<Result<_>>()?;

    let n_ovl = pos_dry.len().min(bg_speech_dry.len()).min(24);
    let mut pos_out = Vec::with_capacity(pos_dry.len() * 3 + n_ovl);
    for (i, p) in pos_dry.iter().enumerate() {
        pos_out.push(p.clone());
        for k in 0..2 {
            let (ref rir, meq) = rirs[(i + k * 2) % rirs.len()];
            pos_out.push(convolve_room_rir(p, rir, meq, sample_rate));
        }
    }
    let mut bg_out = Vec::with_capacity((bg_speech_dry.len() + bg_nonspeech_dry.len()) * 2 + n_ovl);
    for (i, b) in bg_speech_dry.iter().chain(bg_nonspeech_dry.iter()).enumerate() {
        bg_out.push(b.clone());
        let (ref rir, meq) = rirs[i % rirs.len()];
        bg_out.push(convolve_room_rir(b, rir, meq, sample_rate));
    }

    let sp_n = bg_speech_dry.len();
    let step = if sp_n > 13 { 13 } else { (sp_n / 2).max(1) };
    let pos_bg_off = if sp_n > 7 { 7 } else { 1 };
    for i in 0..n_ovl {
        let (ref r1, m1) = rirs[i % rirs.len()];
        let (ref r2, m2) = rirs[(i + 1) % rirs.len()];
        let b1 = convolve_room_rir(&bg_speech_dry[i % sp_n], r1, m1, sample_rate);
        let b2 = convolve_room_rir(&bg_speech_dry[(i + step) % sp_n], r2, m2, sample_rate);
        bg_out.push(mix_active_snr(&b1, &b2, 0.0));

        let (ref rp1, mp1) = rirs[(i + 2) % rirs.len()];
        let (ref rp2, mp2) = rirs[(i + 3) % rirs.len()];
        let jp = convolve_room_rir(&pos_dry[i % pos_dry.len()], rp1, mp1, sample_rate);
        let bg = convolve_room_rir(&bg_speech_dry[(i + pos_bg_off) % sp_n], rp2, mp2, sample_rate);
        pos_out.push(mix_active_snr(&bg, &jp, 0.0));
    }

    Ok((pos_out, bg_out))
}

/// Default lower quantile of held-out positive calibration scores used by
/// [`calibrate_voiceprint_threshold`] (`p10(calib_pos)` from the positive-anchored
/// `Frozen_Mid` operating point).
pub const DEFAULT_CALIB_POS_QUANTILE: f32 = 0.10;

/// Summary of held-out positive vs negative voiceprint threshold calibration.
#[derive(Clone, Debug, PartialEq)]
pub struct VoiceprintCalibration {
    /// Positive-anchored midpoint threshold: `0.5 * (neg_max + pos_quantile_score)`.
    pub min_score: f32,
    /// Quantile requested on held-out positive clip scores (default `0.10`).
    pub pos_quantile: f32,
    pub pos_count: usize,
    pub neg_count: usize,
    pub pos_min: f32,
    pub pos_quantile_score: f32,
    pub pos_median: f32,
    pub neg_p95: f32,
    pub neg_max: f32,
    /// `pos_quantile_score - neg_max` (positive means clean separation).
    pub margin: f32,
    /// `true` iff `pos_quantile_score > neg_max`.
    pub separated: bool,
}

impl VoiceprintCalibration {
    /// Fail loudly if held-out positives and negatives overlap at the requested quantile.
    pub fn validate_separated(&self) -> Result<()> {
        ensure!(
            self.min_score.is_finite() && self.margin.is_finite(),
            "non-finite voiceprint calibration scores"
        );
        ensure!(
            self.separated,
            "voiceprint calibration clips are not separated at q={:.2}: pos_q={:.4} <= neg_max={:.4} (pos_min={:.4}, pos_median={:.4}, neg_p95={:.4})",
            self.pos_quantile,
            self.pos_quantile_score,
            self.neg_max,
            self.pos_min,
            self.pos_median,
            self.neg_p95,
        );
        Ok(())
    }
}

fn sorted_quantile(sorted: &[f32], q: f32) -> f32 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (q.clamp(0.0, 1.0) as f64) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = (pos - lo as f64) as f32;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Calibrate a positive-anchored open-set acceptance threshold (`Frozen_Mid`:
/// `0.5 * (max(calib_neg) + quantile(calib_pos, pos_quantile))`) on disjoint
/// held-out positive and negative calibration clips.
pub fn calibrate_voiceprint_threshold(
    voiceprint: &SpeakerVoiceprint,
    positive_clips: &[(&[f32], usize, Option<&[bool]>)],
    negative_clips: &[(&[f32], usize, Option<&[bool]>)],
    pos_quantile: f32,
) -> Result<VoiceprintCalibration> {
    ensure!(
        !positive_clips.is_empty(),
        "voiceprint calibration requires at least one held-out positive clip"
    );
    ensure!(
        !negative_clips.is_empty(),
        "voiceprint calibration requires at least one held-out negative clip"
    );
    ensure!(
        pos_quantile.is_finite() && (0.0..=1.0).contains(&pos_quantile),
        "pos_quantile must be finite and in [0.0, 1.0], got {pos_quantile}"
    );

    let mut pos_scores = Vec::with_capacity(positive_clips.len());
    for (idx, &(frames, count, active)) in positive_clips.iter().enumerate() {
        let s = voiceprint
            .score(frames, count, active)
            .map_err(|e| anyhow!("score positive calibration clip {idx}: {e}"))?;
        ensure!(
            s.top15_cos.is_finite(),
            "non-finite score on positive calibration clip {idx}"
        );
        pos_scores.push(s.top15_cos);
    }

    let mut neg_scores = Vec::with_capacity(negative_clips.len());
    for (idx, &(frames, count, active)) in negative_clips.iter().enumerate() {
        let s = voiceprint
            .score(frames, count, active)
            .map_err(|e| anyhow!("score negative calibration clip {idx}: {e}"))?;
        ensure!(
            s.top15_cos.is_finite(),
            "non-finite score on negative calibration clip {idx}"
        );
        neg_scores.push(s.top15_cos);
    }

    pos_scores.sort_by(|a, b| a.total_cmp(b));
    neg_scores.sort_by(|a, b| a.total_cmp(b));

    let pos_min = pos_scores[0];
    let pos_quantile_score = sorted_quantile(&pos_scores, pos_quantile);
    let pos_median = sorted_quantile(&pos_scores, 0.50);
    let neg_p95 = sorted_quantile(&neg_scores, 0.95);
    let neg_max = *neg_scores.last().unwrap();
    let margin = pos_quantile_score - neg_max;
    let min_score = 0.5 * (neg_max + pos_quantile_score);
    let separated = pos_quantile_score > neg_max;

    Ok(VoiceprintCalibration {
        min_score,
        pos_quantile,
        pos_count: pos_scores.len(),
        neg_count: neg_scores.len(),
        pos_min,
        pos_quantile_score,
        pos_median,
        neg_p95,
        neg_max,
        margin,
        separated,
    })
}

// ── Online Zero-Enrollment Room Diarization & Guest Promotion (Goal 40c2901d) ──

/// Speaker identity emitted by [`OnlineRoomDiarizer`] on a shared room stream.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RoomSpeaker {
    /// Matched an enrolled speaker in the supplied [`SpeakerBank`].
    Known(String),
    /// Anonymous online speaker cluster discovered during this room session
    /// without any prior enrollment round (`1`-indexed).
    Guest(u32),
}

/// Configuration for [`OnlineRoomDiarizer`].
#[derive(Clone, Debug)]
pub struct DiarizerConfig {
    /// Within-utterance Fisher-std-weighted cosine threshold for matching a clip
    /// against an existing anonymous guest cluster once a room centering
    /// reference (`reference_mean`, bank background mean, or `>= 2` room guests)
    /// exists (default `0.18`, validated across real-human MLS German + AMI
    /// `ES2004a`/`IS1009a` headset and far-field table-mic benchmarks).
    pub centered_threshold: f32,
    /// Zero-center within-utterance Fisher-std-weighted cosine threshold before
    /// a room centering reference exists (default `0.80`; flat plateau across
    /// `0.78..0.82` on clean and `-48 dBFS` far-field real human speech).
    pub uncentered_threshold: f32,
    /// Maximum distinct anonymous guest clusters retained per room session (default `16`).
    pub max_guests: usize,
    /// Maximum active `80 ms` frames retained in each guest's promotion reservoir
    /// (default `600` = `48 s` of active speech; `< 3.1 MiB` per guest at `dim = 1280`).
    pub max_reservoir_frames_per_guest: usize,
    /// Minimum accumulated active frames required before [`OnlineRoomDiarizer::promote_guest_to_voiceprint`]
    /// allows promoting an anonymous guest into a `VP03` voiceprint (default `25` = `2.0 s`).
    pub min_promote_frames: usize,
    /// Attribution configuration forwarded to [`SpeakerBank::attribute`].
    pub attribution: AttributionConfig,
    /// Sliding window length in `80 ms` frames for [`OnlineRoomDiarizer::segment_stream`] (default `12` = `960 ms`).
    pub window_frames: usize,
    /// Sliding hop in `80 ms` frames for [`OnlineRoomDiarizer::segment_stream`] (default `4` = `320 ms`).
    pub hop_frames: usize,
    /// Minimum contiguous frames for a speaker turn in [`OnlineRoomDiarizer::segment_stream`] (default `4` = `320 ms`).
    pub min_turn_frames: usize,
    /// Maximum voice-gated spatial bearing affinity bonus (applied once a room
    /// centering baseline exists when both the incoming utterance and a guest
    /// cluster have coherent direction-of-arrival bearings; `0.0` disables
    /// spatial fusion, default `0.12`). Opposite-direction penalty is bounded
    /// to `0.5 * bearing_weight` so a person changing chairs still matches by voice.
    pub bearing_weight: f32,
    /// Angular width (radians) of the Gaussian seat-bearing kernel (default `0.45` rad ~ `25.8 deg`).
    pub bearing_sigma_rad: f32,
}

impl Default for DiarizerConfig {
    fn default() -> Self {
        Self {
            centered_threshold: 0.18,
            uncentered_threshold: 0.80,
            max_guests: 16,
            max_reservoir_frames_per_guest: 600,
            min_promote_frames: 25,
            attribution: AttributionConfig::default(),
            window_frames: 12,
            hop_frames: 4,
            min_turn_frames: 4,
            bearing_weight: 0.12,
            bearing_sigma_rad: 0.45,
        }
    }
}

/// Result of assigning one speech segment through [`OnlineRoomDiarizer::assign_clip`].
#[derive(Clone, Debug, PartialEq)]
pub struct DiarizedAssignment {
    pub speaker: RoomSpeaker,
    /// Similarity score (`top15_cos` for `Known`, cluster cosine for `Guest`, `1.0` on new cluster creation).
    pub score: f32,
    /// `true` when this segment created a new anonymous `Guest` cluster.
    pub created_guest: bool,
    pub active_frames: usize,
}

/// One diarized speaker turn on a continuous single-microphone room stream.
#[derive(Clone, Debug, PartialEq)]
pub struct DiarizedTurn {
    /// Inclusive start frame index (`80 ms` units).
    pub start_frame: usize,
    /// Exclusive end frame index (`80 ms` units).
    pub end_frame: usize,
    pub speaker: RoomSpeaker,
    pub mean_score: f32,
}

/// Read-only summary of one active anonymous guest cluster.
#[derive(Clone, Debug, PartialEq)]
pub struct GuestClusterStats {
    pub guest_id: u32,
    pub utterances: usize,
    pub active_frames: usize,
    pub reservoir_frames: usize,
    pub promotable: bool,
    /// Exponentially tracked circular-mean bearing (radians) when direction-of-arrival
    /// observations have been supplied for this guest.
    pub mean_bearing_rad: Option<f32>,
    /// Circular resultant length `R in [0, 1]` of this guest's recent bearings
    /// (`>= 0.5` indicates a coherent seat; lower values mean the person is moving).
    pub bearing_coherence: f32,
    /// Total valid direction-of-arrival observations attached to this guest.
    pub bearing_count: usize,
}

const BEARING_EMA_DECAY: f64 = 0.75;
const MIN_BEARING_COHERENCE: f32 = 0.5;

#[derive(Clone, Debug)]
struct GuestCluster {
    id: u32,
    dim: usize,
    utterances: usize,
    active_frames: usize,
    /// Running sum of active frames (`len == dim`) for exact centroid updates.
    frame_sum: Vec<f64>,
    /// Running sum of squared active frames (`len == dim`) for exact std updates.
    frame_sq_sum: Vec<f64>,
    /// Running sum of per-utterance within-clip frame variances (`len == dim`).
    within_var_sum: Vec<f64>,
    /// Bounded reservoir of active `dim`-wide frames for zero-enrollment `VP03` promotion.
    reservoir: Vec<f32>,
    reservoir_frames: usize,
    /// Exponentially decayed circular bearing sums so a speaker who moves chairs
    /// smoothly drops stale seat coherence and adopts the new chair.
    bearing_cos_ema: f64,
    bearing_sin_ema: f64,
    bearing_weight_ema: f64,
    bearing_count: usize,
}

fn fisher_weight_vec(vec: &[f32], within_std: &[f32]) -> Vec<f32> {
    let mut sorted = within_std.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = sorted
        .get(sorted.len() / 2)
        .copied()
        .unwrap_or(1.0)
        .max(1e-4);
    let reg = 0.5 * med;
    vec.iter()
        .zip(within_std.iter())
        .map(|(&v, &s)| v / (s + reg))
        .collect()
}

impl GuestCluster {
    fn new(id: u32, dim: usize) -> Self {
        Self {
            id,
            dim,
            utterances: 0,
            active_frames: 0,
            frame_sum: vec![0.0; dim],
            frame_sq_sum: vec![0.0; dim],
            within_var_sum: vec![0.0; dim],
            reservoir: Vec::new(),
            reservoir_frames: 0,
            bearing_cos_ema: 0.0,
            bearing_sin_ema: 0.0,
            bearing_weight_ema: 0.0,
            bearing_count: 0,
        }
    }

    fn observe_bearing(&mut self, angle_rad: f32) {
        if !angle_rad.is_finite() {
            return;
        }
        let a = f64::from(angle_rad);
        self.bearing_cos_ema = self.bearing_cos_ema * BEARING_EMA_DECAY + a.cos();
        self.bearing_sin_ema = self.bearing_sin_ema * BEARING_EMA_DECAY + a.sin();
        self.bearing_weight_ema = self.bearing_weight_ema * BEARING_EMA_DECAY + 1.0;
        self.bearing_count += 1;
    }

    fn bearing_estimate(&self) -> Option<(f32, f32)> {
        if self.bearing_count == 0 || self.bearing_weight_ema <= 1e-9 {
            return None;
        }
        let r_len = self.bearing_cos_ema.hypot(self.bearing_sin_ema);
        let coherence = (r_len / self.bearing_weight_ema).clamp(0.0, 1.0) as f32;
        if r_len <= 1e-9 {
            return None;
        }
        let mean_rad = self.bearing_sin_ema.atan2(self.bearing_cos_ema) as f32;
        Some((mean_rad, coherence))
    }

    fn observe_frames(
        &mut self,
        frames: &[f32],
        count: usize,
        use_mask: Option<&[bool]>,
        clip_std: &[f32],
        max_reservoir_frames: usize,
    ) -> usize {
        let mut added = 0usize;
        for t in 0..count {
            if use_mask.is_some_and(|m| !m[t]) {
                continue;
            }
            let row = &frames[t * self.dim..(t + 1) * self.dim];
            for d in 0..self.dim {
                let v = f64::from(row[d]);
                self.frame_sum[d] += v;
                self.frame_sq_sum[d] += v * v;
            }
            if self.reservoir_frames < max_reservoir_frames {
                self.reservoir.extend_from_slice(row);
                self.reservoir_frames += 1;
            }
            self.active_frames += 1;
            added += 1;
        }
        if added > 0 {
            self.utterances += 1;
            for d in 0..self.dim {
                let s = f64::from(clip_std[d]);
                self.within_var_sum[d] += s * s;
            }
        }
        added
    }

    fn mean_vec(&self) -> Vec<f32> {
        let inv = 1.0 / (self.active_frames.max(1) as f64);
        self.frame_sum.iter().map(|&s| (s * inv) as f32).collect()
    }

    fn within_std_vec(&self) -> Vec<f32> {
        let inv = 1.0 / (self.utterances.max(1) as f64);
        self.within_var_sum
            .iter()
            .map(|&v| (v * inv).max(0.0).sqrt() as f32)
            .collect()
    }
}

/// Online zero-enrollment room diarizer operating directly on zero-extra-FLOP
/// `Vox_L16` encoder frames (`Goal 40c2901d`).
///
/// - Checks an optional [`SpeakerBank`] first so enrolled people resolve as
///   [`RoomSpeaker::Known`].
/// - Clusters unenrolled speakers online into stable anonymous [`RoomSpeaker::Guest`]
///   identities without requiring any enrollment round.
/// - Supports promoting any anonymous guest cluster straight into a `VP03`
///   [`SpeakerVoiceprint`] once enough active speech has accumulated.
#[derive(Clone, Debug)]
pub struct OnlineRoomDiarizer {
    dim: usize,
    cfg: DiarizerConfig,
    reference_mean: Option<Vec<f32>>,
    guests: Vec<GuestCluster>,
    next_guest_id: u32,
    /// Running clip-level sum of utterance means (`len == dim`).
    global_mean_sum: Vec<f64>,
    /// Running clip-level sum of within-utterance frame variances (`len == dim`).
    global_within_var_sum: Vec<f64>,
    global_clips: usize,
}

impl OnlineRoomDiarizer {
    pub fn new(dim: usize, cfg: DiarizerConfig) -> Result<Self> {
        ensure!(dim > 0, "OnlineRoomDiarizer dim must be > 0");
        ensure!(cfg.max_guests > 0, "max_guests must be > 0");
        ensure!(
            cfg.centered_threshold.is_finite() && cfg.uncentered_threshold.is_finite(),
            "diarizer thresholds must be finite"
        );
        ensure!(cfg.window_frames > 0 && cfg.hop_frames > 0, "window/hop must be > 0");
        ensure!(
            cfg.bearing_weight.is_finite() && cfg.bearing_weight >= 0.0,
            "bearing_weight must be finite and >= 0"
        );
        ensure!(
            cfg.bearing_sigma_rad.is_finite() && cfg.bearing_sigma_rad > 0.0,
            "bearing_sigma_rad must be finite and > 0"
        );
        Ok(Self {
            dim,
            cfg,
            reference_mean: None,
            guests: Vec::new(),
            next_guest_id: 1,
            global_mean_sum: vec![0.0; dim],
            global_within_var_sum: vec![0.0; dim],
            global_clips: 0,
        })
    }

    pub fn with_reference_mean(
        dim: usize,
        cfg: DiarizerConfig,
        reference_mean: Vec<f32>,
    ) -> Result<Self> {
        ensure!(
            reference_mean.len() == dim && reference_mean.iter().all(|v| v.is_finite()),
            "reference_mean must have len == {dim} and finite entries"
        );
        let mut d = Self::new(dim, cfg)?;
        d.reference_mean = Some(reference_mean);
        Ok(d)
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn guest_stats(&self) -> Vec<GuestClusterStats> {
        self.guests
            .iter()
            .map(|g| {
                let (mean_bearing_rad, bearing_coherence) = match g.bearing_estimate() {
                    Some((mean, coh)) => (Some(mean), coh),
                    None => (None, 0.0),
                };
                GuestClusterStats {
                    guest_id: g.id,
                    utterances: g.utterances,
                    active_frames: g.active_frames,
                    reservoir_frames: g.reservoir_frames,
                    promotable: g.reservoir_frames >= self.cfg.min_promote_frames,
                    mean_bearing_rad,
                    bearing_coherence,
                    bearing_count: g.bearing_count,
                }
            })
            .collect()
    }

    /// Remove an anonymous guest cluster (for example after promoting it into
    /// [`SpeakerBank`] under a person's real name).
    pub fn retire_guest(&mut self, guest_id: u32) -> bool {
        let before = self.guests.len();
        self.guests.retain(|g| g.id != guest_id);
        self.guests.len() != before
    }

    fn effective_center(&self, bank: Option<&SpeakerBank>) -> Option<Vec<f32>> {
        if let Some(ref r) = self.reference_mean {
            return Some(r.clone());
        }
        if let Some(b) = bank
            && let Some(bg) = b.reference_bg_mean()
            && bg.len() == self.dim
        {
            return Some(bg);
        }
        if self.guests.len() >= 2 && self.global_clips > 0 {
            let inv = 1.0 / (self.global_clips as f64);
            return Some(
                self.global_mean_sum
                    .iter()
                    .map(|&v| (v * inv) as f32)
                    .collect(),
            );
        }
        None
    }

    fn effective_within_std(&self, clip_std: &[f32]) -> Vec<f32> {
        if self.global_clips > 0 {
            let inv = 1.0 / (self.global_clips as f64);
            self.global_within_var_sum
                .iter()
                .map(|&v| (v * inv).max(0.0).sqrt() as f32)
                .collect()
        } else {
            clip_std.to_vec()
        }
    }

    fn observe_global_stats(&mut self, clip_mean: &[f32], clip_std: &[f32]) {
        for d in 0..self.dim {
            self.global_mean_sum[d] += f64::from(clip_mean[d]);
            let s = f64::from(clip_std[d]);
            self.global_within_var_sum[d] += s * s;
        }
        self.global_clips += 1;
    }

    fn similarity_to_guest(
        &self,
        clip_mean: &[f32],
        clip_std: &[f32],
        guest: &GuestCluster,
        center: Option<&[f32]>,
        global_std: Option<&[f32]>,
    ) -> f32 {
        let gm = guest.mean_vec();
        if let Some(c) = center {
            let ws = global_std.unwrap_or(clip_std);
            let a_raw: Vec<f32> = (0..self.dim).map(|d| clip_mean[d] - c[d]).collect();
            let b_raw: Vec<f32> = (0..self.dim).map(|d| gm[d] - c[d]).collect();
            let a = fisher_weight_vec(&a_raw, ws);
            let b = fisher_weight_vec(&b_raw, ws);
            cosine(&a, &b)
        } else {
            let a = fisher_weight_vec(clip_mean, clip_std);
            let b = fisher_weight_vec(&gm, &guest.within_std_vec());
            cosine(&a, &b)
        }
    }

    fn bearing_adjustment(&self, incoming_bearing_rad: Option<f32>, guest: &GuestCluster) -> f32 {
        if self.cfg.bearing_weight <= 0.0 {
            return 0.0;
        }
        let (Some(b), Some((gb, coherence))) = (incoming_bearing_rad, guest.bearing_estimate())
        else {
            return 0.0;
        };
        if !b.is_finite() || coherence < MIN_BEARING_COHERENCE {
            return 0.0;
        }
        let dtheta = (b - gb).sin().atan2((b - gb).cos()).abs();
        let z = dtheta / self.cfg.bearing_sigma_rad;
        let k = (-0.5 * z * z).exp();
        let affinity = 2.0 * k - 1.0;
        let scale = if affinity >= 0.0 {
            self.cfg.bearing_weight
        } else {
            0.5 * self.cfg.bearing_weight
        };
        scale * coherence * affinity
    }

    /// Attribute one active speech segment: known-first via `bank`, else match
    /// or open an anonymous `Guest(id)` cluster and update its running prototype.
    pub fn assign_clip(
        &mut self,
        frames: &[f32],
        count: usize,
        active: Option<&[bool]>,
        bank: Option<&SpeakerBank>,
    ) -> Result<DiarizedAssignment> {
        self.assign_clip_with_bearing(frames, count, active, bank, None)
    }

    /// Like [`Self::assign_clip`], additionally fusing an optional acoustic
    /// direction-of-arrival bearing (radians, e.g. XVF3800 `[0, PI]` or full
    /// azimuth) once a room centering reference exists.
    ///
    /// Spatial affinity is bounded (`[-0.5 * w, +w]`), gated by seat coherence
    /// (`R >= 0.5`), and never overrides a clear voice mismatch (a different
    /// speaker at the exact same angle still opens a new guest cluster).
    pub fn assign_clip_with_bearing(
        &mut self,
        frames: &[f32],
        count: usize,
        active: Option<&[bool]>,
        bank: Option<&SpeakerBank>,
        bearing_rad: Option<f32>,
    ) -> Result<DiarizedAssignment> {
        validate_frames(frames, count, self.dim, active)?;
        let use_mask = active.filter(|m| m.iter().any(|&a| a));
        let active_frames = match use_mask {
            Some(m) => m.iter().filter(|&&a| a).count(),
            None => count,
        };
        let clip_ms = pool_mean_std(frames, count, self.dim, use_mask);
        let clip_mean = &clip_ms[..self.dim];
        let clip_std = &clip_ms[self.dim..];
        let valid_bearing = bearing_rad.filter(|b| b.is_finite());

        if let Some(b) = bank
            && !b.is_empty()
            && let AttributionDecision::Identified { speaker, score, .. } =
                b.attribute(frames, count, active, self.cfg.attribution)?
        {
            self.observe_global_stats(clip_mean, clip_std);
            return Ok(DiarizedAssignment {
                speaker: RoomSpeaker::Known(speaker),
                score,
                created_guest: false,
                active_frames,
            });
        }

        let center = self.effective_center(bank);
        let global_std = center.as_ref().map(|_| self.effective_within_std(clip_std));
        let threshold = if center.is_some() {
            self.cfg.centered_threshold
        } else {
            self.cfg.uncentered_threshold
        };

        let mut best_idx: Option<usize> = None;
        let mut best_sim = f32::NEG_INFINITY;
        for (idx, g) in self.guests.iter().enumerate() {
            let voice_sim = self.similarity_to_guest(
                clip_mean,
                clip_std,
                g,
                center.as_deref(),
                global_std.as_deref(),
            );
            let spatial = if center.is_some() {
                self.bearing_adjustment(valid_bearing, g)
            } else {
                0.0
            };
            let sim = voice_sim + spatial;
            if sim.is_finite() && sim > best_sim {
                best_sim = sim;
                best_idx = Some(idx);
            }
        }

        self.observe_global_stats(clip_mean, clip_std);

        if let Some(idx) = best_idx
            && best_sim >= threshold
        {
            let g = &mut self.guests[idx];
            g.observe_frames(
                frames,
                count,
                use_mask,
                clip_std,
                self.cfg.max_reservoir_frames_per_guest,
            );
            if let Some(b) = valid_bearing {
                g.observe_bearing(b);
            }
            return Ok(DiarizedAssignment {
                speaker: RoomSpeaker::Guest(g.id),
                score: best_sim,
                created_guest: false,
                active_frames,
            });
        }

        if self.guests.len() < self.cfg.max_guests {
            let id = self.next_guest_id;
            self.next_guest_id = self.next_guest_id.saturating_add(1);
            let mut g = GuestCluster::new(id, self.dim);
            g.observe_frames(
                frames,
                count,
                use_mask,
                clip_std,
                self.cfg.max_reservoir_frames_per_guest,
            );
            if let Some(b) = valid_bearing {
                g.observe_bearing(b);
            }
            self.guests.push(g);
            return Ok(DiarizedAssignment {
                speaker: RoomSpeaker::Guest(id),
                score: 1.0,
                created_guest: true,
                active_frames,
            });
        }

        // At guest cap: assign to closest existing guest without growing unboundedly.
        let idx = best_idx.unwrap_or(0);
        let g = &mut self.guests[idx];
        g.observe_frames(
            frames,
            count,
            use_mask,
            clip_std,
            self.cfg.max_reservoir_frames_per_guest,
        );
        if let Some(b) = valid_bearing {
            g.observe_bearing(b);
        }
        Ok(DiarizedAssignment {
            speaker: RoomSpeaker::Guest(g.id),
            score: best_sim.max(0.0),
            created_guest: false,
            active_frames,
        })
    }

    /// Segment a continuous single-microphone room stream (`[count, dim]` frames)
    /// into diarized speaker turns using sliding active windows (`window_frames`,
    /// `hop_frames`), merging contiguous turns and smoothing sub-`min_turn_frames`
    /// single-window glitches.
    pub fn segment_stream(
        &mut self,
        frames: &[f32],
        count: usize,
        active: Option<&[bool]>,
        bank: Option<&SpeakerBank>,
    ) -> Result<Vec<DiarizedTurn>> {
        validate_frames(frames, count, self.dim, active)?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let win = self.cfg.window_frames.min(count).max(1);
        let hop = self.cfg.hop_frames.max(1);
        let mut raw_windows: Vec<(usize, usize, RoomSpeaker, f32)> = Vec::new();

        let mut start = 0usize;
        while start < count {
            let end = (start + win).min(count);
            let len = end - start;
            let sub_active = active.map(|m| &m[start..end]);
            let has_speech = sub_active.map_or(true, |m| m.iter().any(|&a| a));
            if has_speech && (len >= self.cfg.min_turn_frames.min(win) || raw_windows.is_empty()) {
                let slice = &frames[start * self.dim..end * self.dim];
                let asgn = self.assign_clip(slice, len, sub_active, bank)?;
                raw_windows.push((start, end, asgn.speaker, asgn.score));
            }
            if end == count {
                break;
            }
            start += hop;
        }

        // Merge contiguous windows attributed to the same speaker (splitting overlaps at midpoint).
        let mut turns: Vec<DiarizedTurn> = Vec::new();
        for (s, e, spk, sc) in raw_windows {
            if let Some(prev) = turns.last_mut() {
                if prev.speaker == spk && s <= prev.end_frame {
                    let prev_len = (prev.end_frame - prev.start_frame) as f32;
                    let add_len = (e.saturating_sub(prev.end_frame)).max(1) as f32;
                    prev.mean_score = (prev.mean_score * prev_len + sc * add_len) / (prev_len + add_len);
                    prev.end_frame = prev.end_frame.max(e);
                    continue;
                }
                if s < prev.end_frame {
                    let mid = (s + prev.end_frame) / 2;
                    let split = mid.max(prev.start_frame + 1);
                    prev.end_frame = split;
                    let next_turn = DiarizedTurn {
                        start_frame: split,
                        end_frame: e.max(split + 1),
                        speaker: spk,
                        mean_score: sc,
                    };
                    turns.push(next_turn);
                    continue;
                }
            }
            turns.push(DiarizedTurn {
                start_frame: s,
                end_frame: e,
                speaker: spk,
                mean_score: sc,
            });
        }

        // Smooth isolated short blip A - B(short) - A -> A.
        let min_f = self.cfg.min_turn_frames;
        let mut i = 1usize;
        while i + 1 < turns.len() {
            if turns[i].end_frame - turns[i].start_frame < min_f
                && turns[i - 1].speaker == turns[i + 1].speaker
            {
                let next_end = turns[i + 1].end_frame;
                turns[i - 1].end_frame = next_end;
                turns.drain(i..=i + 1);
            } else {
                i += 1;
            }
        }
        Ok(turns)
    }

    /// Promote an anonymous guest cluster directly into a `VP03` [`SpeakerVoiceprint`]
    /// without any dedicated enrollment round.
    ///
    /// When other room guests and/or `extra_bg_clips` supply background frames,
    /// fits a discriminative shrinkage-LDA voiceprint; otherwise falls back to
    /// the guest's positive-only [`VoiceprintAccumulator`].
    pub fn promote_guest_to_voiceprint(
        &self,
        guest_id: u32,
        extra_bg_clips: &[(&[f32], usize, Option<&[bool]>)],
    ) -> Result<SpeakerVoiceprint> {
        let guest = self
            .guests
            .iter()
            .find(|g| g.id == guest_id)
            .ok_or_else(|| anyhow!("unknown guest cluster id {guest_id}"))?;
        ensure!(
            guest.reservoir_frames >= self.cfg.min_promote_frames,
            "guest {guest_id} has only {} active reservoir frames (need >= {})",
            guest.reservoir_frames,
            self.cfg.min_promote_frames
        );

        let mut bg_refs: Vec<(&[f32], usize, Option<&[bool]>)> = Vec::new();
        for other in &self.guests {
            if other.id != guest_id && other.reservoir_frames > 0 {
                bg_refs.push((other.reservoir.as_slice(), other.reservoir_frames, None));
            }
        }
        bg_refs.extend_from_slice(extra_bg_clips);

        if !bg_refs.is_empty() {
            let pos_refs = [(guest.reservoir.as_slice(), guest.reservoir_frames, None)];
            fit_discriminative_voiceprint(
                &pos_refs,
                &bg_refs,
                self.dim,
                DEFAULT_LDA_SHRINK_FRAC,
                DEFAULT_LDA_CG_ITERS,
            )
        } else {
            let mut acc = VoiceprintAccumulator::new(self.dim)?;
            acc.observe(&guest.reservoir, guest.reservoir_frames, None)?;
            acc.finish()
        }
    }

    /// Promote an anonymous guest cluster into a `VP03` [`SpeakerVoiceprint`]
    /// together with an out-of-sample calibrated threshold ([`VoiceprintCalibration`]).
    ///
    /// Splits the guest's reservoir and sibling/extra background frames into two
    /// chronological halves: fits a temporary model on half 1 vs background half 1,
    /// calibrates `min_score` on held-out half 2 vs background half 2 via
    /// [`calibrate_voiceprint_threshold`], then refits the returned production
    /// voiceprint on all accumulated frames.
    pub fn promote_guest_to_voiceprint_calibrated(
        &self,
        guest_id: u32,
        extra_bg_clips: &[(&[f32], usize, Option<&[bool]>)],
        pos_quantile: f32,
    ) -> Result<(SpeakerVoiceprint, VoiceprintCalibration)> {
        let guest = self
            .guests
            .iter()
            .find(|g| g.id == guest_id)
            .ok_or_else(|| anyhow!("unknown guest cluster id {guest_id}"))?;
        ensure!(
            guest.reservoir_frames >= self.cfg.min_promote_frames && guest.reservoir_frames >= 4,
            "guest {guest_id} has only {} active reservoir frames (need >= {})",
            guest.reservoir_frames,
            self.cfg.min_promote_frames.max(4)
        );

        let mut bg_all: Vec<(&[f32], usize, Option<&[bool]>)> = Vec::new();
        for other in &self.guests {
            if other.id != guest_id && other.reservoir_frames > 0 {
                bg_all.push((other.reservoir.as_slice(), other.reservoir_frames, None));
            }
        }
        bg_all.extend_from_slice(extra_bg_clips);
        ensure!(
            !bg_all.is_empty(),
            "calibrated guest promotion requires at least one sibling guest or background clip"
        );

        let pos_h1 = guest.reservoir_frames / 2;
        let pos_h2 = guest.reservoir_frames - pos_h1;
        let pos_tr_slice = &guest.reservoir[..pos_h1 * self.dim];
        let pos_cal_slice = &guest.reservoir[pos_h1 * self.dim..];

        let mut bg_tr: Vec<(&[f32], usize, Option<&[bool]>)> = Vec::new();
        let mut bg_cal: Vec<(&[f32], usize, Option<&[bool]>)> = Vec::new();
        for &(frames, count, mask) in &bg_all {
            if count >= 4 {
                let b1 = count / 2;
                let b2 = count - b1;
                bg_tr.push((&frames[..b1 * self.dim], b1, mask.map(|m| &m[..b1])));
                bg_cal.push((&frames[b1 * self.dim..], b2, mask.map(|m| &m[b1..])));
            } else {
                bg_tr.push((frames, count, mask));
                bg_cal.push((frames, count, mask));
            }
        }

        let vp_oof = fit_discriminative_voiceprint(
            &[(pos_tr_slice, pos_h1, None)],
            &bg_tr,
            self.dim,
            DEFAULT_LDA_SHRINK_FRAC,
            DEFAULT_LDA_CG_ITERS,
        )?;
        let cal = calibrate_voiceprint_threshold(
            &vp_oof,
            &[(pos_cal_slice, pos_h2, None)],
            &bg_cal,
            pos_quantile,
        )?;
        let vp_full = self.promote_guest_to_voiceprint(guest_id, extra_bg_clips)?;
        Ok((vp_full, cal))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn running_mean_accumulator_matches_batch_and_roundtrips_wire_bytes() {
        let dim = 4;
        let offset = 10_000.0f32;
        let utts: Vec<Vec<f32>> = vec![
            vec![
                offset + 1.0, offset - 2.0, offset + 0.5, offset + 3.0,
                offset + 1.2, offset - 1.8, offset + 0.7, offset + 2.6,
            ],
            vec![
                offset + 0.8, offset - 2.2, offset + 0.3, offset + 3.4,
                offset + 1.4, offset - 1.6, offset + 0.9, offset + 2.8,
                offset + 1.1, offset - 2.0, offset + 0.6, offset + 3.1,
            ],
            vec![
                offset + 0.9, offset - 1.9, offset + 0.4, offset + 2.9,
                offset + 1.3, offset - 2.1, offset + 0.8, offset + 3.2,
            ],
        ];
        let mut acc = VoiceprintAccumulator::new(dim).unwrap();
        for u in &utts {
            acc.observe(u, u.len() / dim, None).unwrap();
        }
        assert_eq!(acc.utterances(), 3);
        assert_eq!(acc.frames(), 7);
        let vp = acc.finish().unwrap();

        let all_frames: Vec<&[f32]> = utts.iter().flat_map(|u| u.chunks_exact(dim)).collect();
        let mut mean_ref = vec![0.0f32; dim];
        for d in 0..dim {
            mean_ref[d] = (all_frames.iter().map(|f| f[d] as f64).sum::<f64>()
                / all_frames.len() as f64) as f32;
        }
        let dir_ref = l2_norm(&mean_ref);
        for d in 0..dim {
            assert!((vp.frame_dir[d] - dir_ref[d]).abs() < 1e-5);
            assert_eq!(vp.frame_bg_mean[d], 0.0);
        }

        let bytes = vp.to_le_bytes();
        assert_eq!(bytes.len(), 8 + 4 * dim * 4);
        let reloaded = SpeakerVoiceprint::from_le_bytes(&bytes).unwrap();
        assert_eq!(vp, reloaded);
    }

    #[test]
    fn voiceprint_separates_target_and_partial_overlap_from_distractor() {
        let dim = 8;
        let mut acc = VoiceprintAccumulator::new(dim).unwrap();
        let target_base = [1.0f32, -0.5, 0.8, -0.9, 0.4, 0.7, -0.6, 0.2];
        let distractor_base = [-0.9f32, 0.8, -0.7, 0.6, -0.5, -0.8, 0.9, -0.4];
        for k in 0..6 {
            let mut frames = Vec::with_capacity(4 * dim);
            for t in 0..4 {
                for d in 0..dim {
                    let jitter = ((k * 7 + t * 3 + d) as f32).sin() * 0.08;
                    frames.push(target_base[d] + jitter);
                }
            }
            acc.observe(&frames, 4, None).unwrap();
        }
        let vp = acc.finish().unwrap();

        let mut short_target = Vec::with_capacity(2 * dim);
        for t in 0..2 {
            for d in 0..dim {
                short_target.push(target_base[d] + (t as f32) * 0.03);
            }
        }
        let mut distractor_only = Vec::with_capacity(8 * dim);
        for t in 0..8 {
            for d in 0..dim {
                distractor_only.push(distractor_base[d] + ((t + d) as f32).cos() * 0.05);
            }
        }
        let mut overlap = distractor_only.clone();
        for t in 3..5 {
            for d in 0..dim {
                overlap[t * dim + d] = target_base[d] + 0.04;
            }
        }

        let s_target = vp.score(&short_target, 2, None).unwrap();
        let s_overlap = vp.score(&overlap, 8, None).unwrap();
        let s_dist = vp.score(&distractor_only, 8, None).unwrap();

        assert!(s_target.top15_cos > s_dist.top15_cos + 0.5);
        assert!(s_overlap.top15_cos > s_dist.top15_cos + 0.5);
        assert!(s_target.top25_cos > s_dist.top25_cos + 0.5);
        assert!(s_target.utt_cos > s_dist.utt_cos + 0.5);
    }

    #[test]
    fn shrinkage_lda_removes_shared_speech_offset_and_correlated_nuisance() {
        // Large shared speech mean (+20 on dims 0..2) plus correlated phonetic/channel variance
        // along dim 2; true speaker identity sits on dim 3 (+1.0 for target, -0.5 for others).
        let dim = 6;
        let mut pos_storage = Vec::new();
        let mut bg_storage = Vec::new();
        for k in 0..12 {
            let mut pf = Vec::with_capacity(6 * dim);
            let mut bf = Vec::with_capacity(6 * dim);
            for t in 0..6 {
                let nuis = ((k * 13 + t * 5) as f32).sin() * 4.0;
                pf.extend_from_slice(&[20.0 + 0.2 * nuis, 20.0 - 0.1 * nuis, nuis, 1.0, 0.1, -0.1]);
                bf.extend_from_slice(&[20.0 - 0.2 * nuis, 20.0 + 0.1 * nuis, nuis, -0.5, -0.1, 0.1]);
            }
            pos_storage.push(pf);
            bg_storage.push(bf);
        }

        let pos_refs: Vec<(&[f32], usize, Option<&[bool]>)> =
            pos_storage.iter().map(|v| (v.as_slice(), 6, None)).collect();
        let bg_refs: Vec<(&[f32], usize, Option<&[bool]>)> =
            bg_storage.iter().map(|v| (v.as_slice(), 6, None)).collect();

        let vp_lda = fit_discriminative_voiceprint(
            &pos_refs,
            &bg_refs,
            dim,
            DEFAULT_LDA_SHRINK_FRAC,
            DEFAULT_LDA_CG_ITERS,
        )
        .unwrap();

        let mut acc = VoiceprintAccumulator::new(dim).unwrap();
        for &(f, n, m) in &pos_refs {
            acc.observe(f, n, m).unwrap();
        }
        let vp_raw = acc.finish().unwrap();

        // 0 dB simultaneous overlap: 2 of 8 frames carry target + bg average, 6 frames bg only
        let mut ov_target = Vec::with_capacity(8 * dim);
        let mut ov_other = Vec::with_capacity(8 * dim);
        for t in 0..8 {
            let nuis = ((t * 7 + 1) as f32).cos() * 4.0;
            let bg_row = [20.0, 20.0, nuis, -0.5, 0.0, 0.0];
            if t == 3 || t == 4 {
                ov_target.extend_from_slice(&[20.0, 20.0, nuis, 0.25, 0.05, -0.05]);
                ov_other.extend_from_slice(&[20.0, 20.0, nuis, -0.55, -0.05, 0.05]);
            } else {
                ov_target.extend_from_slice(&bg_row);
                ov_other.extend_from_slice(&bg_row);
            }
        }

        let raw_gap = vp_raw.score(&ov_target, 8, None).unwrap().top15_cos
            - vp_raw.score(&ov_other, 8, None).unwrap().top15_cos;
        let lda_t = vp_lda.score(&ov_target, 8, None).unwrap().top15_cos;
        let lda_o = vp_lda.score(&ov_other, 8, None).unwrap().top15_cos;
        let lda_gap = lda_t - lda_o;

        assert!(
            lda_gap > 0.10 && lda_gap > raw_gap * 5.0,
            "expected shrinkage LDA to crush shared-offset overlap gap: lda_gap={lda_gap:.4} (t={lda_t:.4}, o={lda_o:.4}) vs raw_gap={raw_gap:.4}"
        );

        let bytes = vp_lda.to_le_bytes();
        assert_eq!(SpeakerVoiceprint::from_le_bytes(&bytes).unwrap(), vp_lda);
    }

    #[test]
    fn active_frame_mask_excludes_silence_and_falls_back_when_all_silent() {
        let mut pcm = vec![0.0f32; 4 * 1280];
        for i in 1280..2 * 1280 {
            pcm[i] = 0.2;
        }
        let mask = active_frame_mask(&pcm, 4, 1280, DEFAULT_ACTIVE_REL_RMS);
        assert_eq!(mask, vec![false, true, false, false]);

        let silent = vec![0.0f32; 3 * 1280];
        let fallback = active_frame_mask(&silent, 3, 1280, DEFAULT_ACTIVE_REL_RMS);
        assert_eq!(fallback, vec![true, true, true]);
    }

    #[test]
    fn voiceprint_rejects_malformed_inputs() {
        assert!(VoiceprintAccumulator::new(0).is_err());
        assert!(VoiceprintAccumulator::new(4).unwrap().finish().is_err());
        assert!(fit_discriminative_voiceprint(&[], &[], 4, 0.25, 20).is_err());
        assert!(SpeakerVoiceprint::from_le_bytes(b"NOPE").is_err());
        let mut bad = vec![0u8; 8 + 4 * 2 * 4];
        bad[0..4].copy_from_slice(&WIRE_MAGIC);
        bad[4..8].copy_from_slice(&2u32.to_le_bytes());
        bad[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(SpeakerVoiceprint::from_le_bytes(&bad).is_err());
    }

    #[test]
    fn score_frame_matches_single_frame_score_and_bank_enforces_unknown_and_margin() {
        let mut acc_a = VoiceprintAccumulator::new(4).unwrap();
        acc_a.observe(&[1.0, 0.0, 0.0, 0.0, 0.9, 0.1, 0.0, 0.0], 2, None).unwrap();
        let vp_a = acc_a.finish().unwrap();

        let mut acc_b = VoiceprintAccumulator::new(4).unwrap();
        acc_b.observe(&[0.0, 1.0, 0.0, 0.0, 0.1, 0.9, 0.0, 0.0], 2, None).unwrap();
        let vp_b = acc_b.finish().unwrap();

        let probe_a = [0.98f32, 0.05, 0.0, 0.0];
        let sf = vp_a.score_frame(&probe_a).unwrap();
        let sc = vp_a.score(&probe_a, 1, None).unwrap().top15_cos;
        assert!((sf - sc).abs() < 1e-6, "score_frame {sf} != score {sc}");

        let mut bank = SpeakerBank::new(4).unwrap();
        bank.push("alice", vp_a, 0.65).unwrap();
        bank.push("bob", vp_b, 0.65).unwrap();
        let cfg = AttributionConfig { min_margin: 0.10 };

        // Clear match -> Identified("alice")
        match bank.attribute(&probe_a, 1, None, cfg).unwrap() {
            AttributionDecision::Identified { speaker, score, margin, .. } => {
                assert_eq!(speaker, "alice");
                assert!(score > 0.95 && margin > 0.80);
            }
            other => panic!("expected Identified(alice), got {other:?}"),
        }

        // Unseen orthogonal speaker -> Unknown(BelowThreshold)
        let stranger = [0.0f32, 0.0, 1.0, 0.0];
        match bank.attribute(&stranger, 1, None, cfg).unwrap() {
            AttributionDecision::Unknown { reason, .. } => assert_eq!(reason, UnknownReason::BelowThreshold),
            other => panic!("expected Unknown(BelowThreshold), got {other:?}"),
        }

        // Equal mixture of Alice + Bob -> above 0.65 threshold (~0.71 each) but margin ~0 -> Unknown(AmbiguousMargin)!
        let mixed = [0.71f32, 0.70, 0.0, 0.0];
        match bank.attribute(&mixed, 1, None, cfg).unwrap() {
            AttributionDecision::Unknown { reason, .. } => assert_eq!(reason, UnknownReason::AmbiguousMargin),
            other => panic!("expected Unknown(AmbiguousMargin), got {other:?}"),
        }

        // Non-finite score must fail closed to Unknown, never Identified
        match bank.decide_from_scores(&[f32::NAN, 0.1], cfg) {
            AttributionDecision::Unknown { reason, .. } => assert_eq!(reason, UnknownReason::BelowThreshold),
            other => panic!("expected Unknown on NaN score, got {other:?}"),
        }
    }

    #[test]
    fn streaming_gate_rejects_silence_and_glitches_triggers_once_and_respects_cooldown() {
        let mut acc = VoiceprintAccumulator::new(4).unwrap();
        acc.observe(&[1.0, 0.0, 0.0, 0.0], 1, None).unwrap();
        let vp = acc.finish().unwrap();

        let mut bank = SpeakerBank::new(4).unwrap();
        bank.push("jp", vp, 0.60).unwrap();
        let cfg = StreamingConfig {
            window_frames: 6,
            min_active_frames: 2,
            rel_rms_threshold: 0.35,
            min_abs_rms: 0.01,
            sustain_frames: 2,
            cooldown_frames: 5,
            attribution: AttributionConfig { min_margin: 0.05 },
        };
        let mut gate = StreamingAttributionGate::new(bank, cfg).unwrap();

        // 1. Silence with matching vector must NEVER trigger (below min_abs_rms)
        for _ in 0..8 {
            assert!(gate.push_frame(&[1.0, 0.0, 0.0, 0.0], 0.001).unwrap().is_none());
        }
        // 2. Background chatter must NEVER trigger
        for _ in 0..10 {
            assert!(gate.push_frame(&[0.0, 1.0, 0.0, 0.0], 0.05).unwrap().is_none());
        }
        // 3. Single-frame glitch followed by background must NEVER trigger (top_k >= sustain_frames = 2!)
        assert!(gate.push_frame(&[0.95, 0.05, 0.0, 0.0], 0.05).unwrap().is_none());
        for _ in 0..8 {
            assert!(gate.push_frame(&[0.0, 1.0, 0.0, 0.0], 0.05).unwrap().is_none());
        }
        // 4. Real multi-frame utterance triggers ONCE and enters cooldown
        let mut triggers = Vec::new();
        for _ in 0..6 {
            if let Some(tr) = gate.push_frame(&[0.95, 0.05, 0.0, 0.0], 0.05).unwrap() {
                triggers.push(tr);
            }
        }
        assert_eq!(triggers.len(), 1, "expected exactly 1 trigger during 6-frame utterance, got {triggers:?}");
        assert_eq!(triggers[0].speaker, "jp");

        // Flush ring with background beyond cooldown (5 + 6 = 11 frames) -> zero extra triggers
        for _ in 0..12 {
            assert!(gate.push_frame(&[0.0, 1.0, 0.0, 0.0], 0.05).unwrap().is_none());
        }

        // Second remark -> fires a 2nd clean trigger!
        let mut triggers2 = Vec::new();
        for _ in 0..5 {
            if let Some(tr) = gate.push_frame(&[0.95, 0.05, 0.0, 0.0], 0.05).unwrap() {
                triggers2.push(tr);
            }
        }
        assert_eq!(triggers2.len(), 1, "expected 2nd trigger after cooldown, got {triggers2:?}");
    }

    #[test]
    fn shoebox_rir_and_symmetric_living_room_augmentation_preserve_invariants() {
        let rooms = default_enrollment_rooms();
        for sp in rooms {
            let rir = synthesize_shoebox_rir(sp, 16_000).unwrap();
            assert!(rir.len() >= 256);
            assert!(rir.iter().all(|v| v.is_finite()));
            let energy: f64 = rir.iter().map(|&v| (v as f64) * (v as f64)).sum();
            assert!((energy - 1.0).abs() < 1e-4, "RIR energy {energy} != 1.0");
        }

        // Active-interval SNR check with leading silence on fg
        let mut fg = vec![0.0f32; 800];
        let mut bg = vec![0.0f32; 800];
        for i in 0..800 {
            bg[i] = 0.05 * ((i as f32) * 0.13).sin();
            if i >= 400 {
                fg[i] = 0.20 * ((i as f32) * 0.29).sin();
            }
        }
        let mixed = mix_active_snr(&bg, &fg, -3.0);
        assert_eq!(mixed.len(), 800);
        let diff: Vec<f32> = mixed[400..].iter().zip(&bg[400..]).map(|(&m, &b)| m - b).collect();
        let meas_db = 20.0 * (rms_slice(&diff) / rms_slice(&bg[400..])).log10();
        assert!((meas_db - (-3.0)).abs() < 0.25, "expected -3.0 dB on active half, got {meas_db:.2} dB");

        let pos: Vec<Vec<f32>> = (0..4)
            .map(|k| (0..1600).map(|i| 0.04 * ((i as f32) * (0.07 + 0.01 * k as f32)).sin()).collect())
            .collect();
        let bg_speech: Vec<Vec<f32>> = (0..4)
            .map(|k| (0..1600).map(|i| 0.04 * ((i as f32) * (0.11 + 0.01 * k as f32)).cos()).collect())
            .collect();
        // Sentinel non-speech clips with distinct shorter length (800 vs 1600) so any overlap leak is immediately caught!
        let bg_nonspeech: Vec<Vec<f32>> = (0..3)
            .map(|k| (0..800).map(|i| 0.03 * ((i as f32) * (0.31 + 0.02 * k as f32)).sin()).collect())
            .collect();
        let (p_aug, b_aug) = augment_living_room_enrollment(&pos, &bg_speech, &bg_nonspeech, 16_000).unwrap();
        assert_eq!(p_aug.len(), 4 * 3 + 4);
        assert_eq!(b_aug.len(), (4 + 3) * 2 + 4);
        // Every 2-voice overlap clip (the final 4 of p_aug and b_aug) must have length 1600 (speech+speech only, never 800-sample non-speech!)
        for ovl in p_aug[12..].iter().chain(&b_aug[14..]) {
            assert_eq!(ovl.len(), 1600, "non-speech leaked into 2-voice speech overlap pair!");
        }
        assert!(p_aug.iter().chain(&b_aug).all(|c| !c.is_empty() && c.iter().all(|v| v.is_finite() && v.abs() <= 0.98)));
    }

    #[test]
    fn calibrate_voiceprint_threshold_separates_clean_clips_and_flags_overlap() {
        let dim = 4;
        let mut pos_train = Vec::new();
        let mut neg_train = Vec::new();
        for k in 0..8 {
            let jitter = (k as f32 - 3.5) * 0.03;
            pos_train.push(vec![1.0 + jitter, 0.2, 0.0, 0.0, 1.0, 0.2 - jitter, 0.0, 0.0]);
            neg_train.push(vec![-0.8 + jitter, 0.4, 0.6, 0.0, -0.7, 0.3, 0.5 - jitter, 0.0]);
        }
        let pos_refs: Vec<(&[f32], usize, Option<&[bool]>)> =
            pos_train.iter().map(|v| (v.as_slice(), 2, None)).collect();
        let neg_refs: Vec<(&[f32], usize, Option<&[bool]>)> =
            neg_train.iter().map(|v| (v.as_slice(), 2, None)).collect();
        let vp = fit_discriminative_voiceprint(&pos_refs, &neg_refs, dim, 0.10, 64).unwrap();

        let cal = calibrate_voiceprint_threshold(&vp, &pos_refs, &neg_refs, DEFAULT_CALIB_POS_QUANTILE).unwrap();
        assert!(cal.separated, "expected separation: {cal:?}");
        cal.validate_separated().unwrap();
        assert!(cal.min_score > cal.neg_max && cal.min_score < cal.pos_quantile_score);
        assert_eq!((cal.pos_count, cal.neg_count), (8, 8));

        // Overlapping calibration sets must flag separated == false and fail validate_separated().
        let overlap = calibrate_voiceprint_threshold(&vp, &neg_refs, &pos_refs, 0.10).unwrap();
        assert!(!overlap.separated);
        assert!(overlap.validate_separated().is_err());

        // Empty sets and bad quantiles fail loudly.
        assert!(calibrate_voiceprint_threshold(&vp, &[], &neg_refs, 0.10).is_err());
        assert!(calibrate_voiceprint_threshold(&vp, &pos_refs, &[], 0.10).is_err());
        assert!(calibrate_voiceprint_threshold(&vp, &pos_refs, &neg_refs, 1.5).is_err());
    }

    #[test]
    fn online_room_diarizer_clusters_guests_segments_stream_and_promotes_to_vp03() {
        let dim = 6;
        // Shared speech offset so raw embeddings all have high cosine (~0.85+) unless centered.
        let base = [2.0f32, 2.0, 2.0, 2.0, 2.0, 2.0];
        let make_clip = |delta: [f32; 6], frames: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(frames * dim);
            for t in 0..frames {
                let jit = ((t % 3) as f32 - 1.0) * 0.02;
                for d in 0..dim {
                    out.push(base[d] + delta[d] + jit);
                }
            }
            out
        };

        // Speaker K (known, enrolled in SpeakerBank), Guests B, C, D (completely unenrolled).
        let spk_k = make_clip([1.2, -0.4, 0.0, 0.0, 0.0, 0.0], 16);
        let spk_b = make_clip([0.0, 0.0, 1.3, -0.5, 0.0, 0.0], 16);
        let spk_c = make_clip([0.0, 0.0, 0.0, 0.0, 1.3, -0.6], 16);
        let spk_d = make_clip([-0.8, 1.0, -0.4, 0.6, -0.3, 0.2], 16);

        let vp_k = fit_discriminative_voiceprint(
            &[(&spk_k, 16, None)],
            &[(&spk_b, 16, None), (&spk_c, 16, None), (&spk_d, 16, None)],
            dim,
            0.10,
            64,
        )
        .unwrap();
        let mut bank = SpeakerBank::new(dim).unwrap();
        bank.push("known-a", vp_k, 0.20).unwrap();

        let cfg = DiarizerConfig {
            min_promote_frames: 20,
            window_frames: 8,
            hop_frames: 4,
            min_turn_frames: 4,
            ..DiarizerConfig::default()
        };
        let mut diar = OnlineRoomDiarizer::new(dim, cfg).unwrap();

        // 1. Interleaved clips: Known stays Known, 3 guests form 3 stable distinct clusters.
        let r_k = diar.assign_clip(&spk_k, 16, None, Some(&bank)).unwrap();
        assert_eq!(r_k.speaker, RoomSpeaker::Known("known-a".into()));

        let r_b1 = diar.assign_clip(&spk_b, 16, None, Some(&bank)).unwrap();
        assert!(r_b1.created_guest);
        let RoomSpeaker::Guest(id_b) = r_b1.speaker else { panic!("expected Guest") };

        let r_c1 = diar.assign_clip(&spk_c, 16, None, Some(&bank)).unwrap();
        assert!(r_c1.created_guest);
        let RoomSpeaker::Guest(id_c) = r_c1.speaker else { panic!("expected Guest") };
        assert_ne!(id_b, id_c);

        let r_d1 = diar.assign_clip(&spk_d, 16, None, Some(&bank)).unwrap();
        assert!(r_d1.created_guest);
        let RoomSpeaker::Guest(id_d) = r_d1.speaker else { panic!("expected Guest") };
        assert_ne!(id_d, id_b);
        assert_ne!(id_d, id_c);

        // Return turns match the exact same Guest IDs without spawning new clusters!
        let r_b2 = diar.assign_clip(&spk_b, 16, None, Some(&bank)).unwrap();
        assert_eq!(r_b2.speaker, RoomSpeaker::Guest(id_b));
        assert!(!r_b2.created_guest);
        let r_c2 = diar.assign_clip(&spk_c, 16, None, Some(&bank)).unwrap();
        assert_eq!(r_c2.speaker, RoomSpeaker::Guest(id_c));
        assert!(!r_c2.created_guest);
        assert_eq!(diar.guest_stats().len(), 3);

        // 2. Continuous back-to-back stream K -> B -> C with zero silence gap splits into 3 turns.
        let mut stream = Vec::new();
        stream.extend_from_slice(&spk_k);
        stream.extend_from_slice(&spk_b);
        stream.extend_from_slice(&spk_c);
        let turns = diar.segment_stream(&stream, 48, None, Some(&bank)).unwrap();
        let speakers: Vec<RoomSpeaker> = turns.iter().map(|t| t.speaker.clone()).collect();
        assert_eq!(
            speakers,
            vec![
                RoomSpeaker::Known("known-a".into()),
                RoomSpeaker::Guest(id_b),
                RoomSpeaker::Guest(id_c),
            ],
            "unexpected diarized turns: {turns:?}"
        );

        // 3. Zero-enrollment promotion: promote Guest B straight to VP03, enroll in bank, retire guest.
        let vp_b = diar.promote_guest_to_voiceprint(id_b, &[]).unwrap();
        let cal_b = calibrate_voiceprint_threshold(
            &vp_b,
            &[(&spk_b, 16, None)],
            &[(&spk_k, 16, None), (&spk_c, 16, None), (&spk_d, 16, None)],
            0.10,
        )
        .unwrap();
        assert!(cal_b.separated, "promoted guest VP03 must separate cleanly: {cal_b:?}");
        bank.push("guest-b-named", vp_b, cal_b.min_score).unwrap();
        assert!(diar.retire_guest(id_b));

        // Subsequent turn from Guest B now attributes as Known("guest-b-named")!
        let after = diar.assign_clip(&spk_b, 16, None, Some(&bank)).unwrap();
        assert_eq!(after.speaker, RoomSpeaker::Known("guest-b-named".into()));

        // Promoting an unknown guest id fails loudly.
        assert!(diar.promote_guest_to_voiceprint(999, &[]).is_err());
    }

    #[test]
    fn fisher_cold_start_separates_speakers_under_shared_noise_and_calibrates_promotion() {
        let dim = 16usize;
        let make_clip = |spk: usize, seed: usize, n_frames: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(n_frames * dim);
            for t in 0..n_frames {
                for d in 0..dim {
                    let shared_noise_dc = 3.0;
                    if d < 8 {
                        let phon = if (t + d + seed) % 2 == 0 { 2.5 } else { -2.5 };
                        out.push(shared_noise_dc + phon);
                    } else {
                        let timbre = if (d - 8) % 2 == spk % 2 { 1.2 } else { -1.2 };
                        let tiny = 0.05 * (((t * 7 + d * 3 + seed) % 5) as f32 - 2.0);
                        out.push(shared_noise_dc + timbre + tiny);
                    }
                }
            }
            out
        };

        let mut cfg = DiarizerConfig::default();
        cfg.min_promote_frames = 20;
        let mut diar = OnlineRoomDiarizer::new(dim, cfg).unwrap();

        let c0a = make_clip(0, 1, 16);
        let a0 = diar.assign_clip(&c0a, 16, None, None).unwrap();
        assert_eq!(a0.speaker, RoomSpeaker::Guest(1));

        let c1a = make_clip(1, 2, 16);
        let a1 = diar.assign_clip(&c1a, 16, None, None).unwrap();
        assert_eq!(
            a1.speaker,
            RoomSpeaker::Guest(2),
            "cold-start must separate distinct speakers under shared offset"
        );

        let c0b = make_clip(0, 3, 16);
        let c1b = make_clip(1, 4, 16);
        assert_eq!(
            diar.assign_clip(&c0b, 16, None, None).unwrap().speaker,
            RoomSpeaker::Guest(1)
        );
        assert_eq!(
            diar.assign_clip(&c1b, 16, None, None).unwrap().speaker,
            RoomSpeaker::Guest(2)
        );

        let (vp, cal) = diar
            .promote_guest_to_voiceprint_calibrated(1, &[], DEFAULT_CALIB_POS_QUANTILE)
            .unwrap();
        assert!(cal.min_score.is_finite() && cal.margin > 0.0, "cal={cal:?}");
        let mut bank = SpeakerBank::new(dim).unwrap();
        bank.push("Spk0", vp, cal.min_score).unwrap();
        let c0_test = make_clip(0, 99, 16);
        let c1_test = make_clip(1, 100, 16);
        assert!(matches!(
            bank.attribute(&c0_test, 16, None, AttributionConfig::default()).unwrap(),
            AttributionDecision::Identified { ref speaker, .. } if speaker == "Spk0"
        ));
        assert!(matches!(
            bank.attribute(&c1_test, 16, None, AttributionConfig::default()).unwrap(),
            AttributionDecision::Unknown { .. }
        ));
    }

    #[test]
    fn bearing_fusion_rescues_same_seat_rejects_different_voice_and_tracks_seat_change() {
        let dim = 16usize;
        let make_clip = |voice: &[f32], seed: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(16 * dim);
            for t in 0..16 {
                for d in 0..dim {
                    let jitter = (((t * 17 + d * 31 + seed * 13) % 19) as f32 - 9.0) * 0.015;
                    out.push(voice[d] + jitter);
                }
            }
            out
        };

        let mut v_a = vec![0.0f32; dim];
        let mut v_b = vec![0.0f32; dim];
        let mut v_c = vec![0.0f32; dim];
        for d in 0..4 {
            v_a[d] = 1.0;
            v_b[4 + d] = 1.0;
            v_c[8 + d] = 1.0;
        }
        // Reverberant borderline A utterance: weak A component + orthogonal reverb so
        // centered voice cosine alone lands around ~0.10 (below 0.18, above 0.06).
        let mut v_a_reverb = vec![0.0f32; dim];
        for d in 0..4 {
            v_a_reverb[d] = 0.22;
            v_a_reverb[12 + d] = 1.15;
        }

        let a_clean = make_clip(&v_a, 1);
        let b_clean = make_clip(&v_b, 2);
        let a_reverb = make_clip(&v_a_reverb, 3);
        let c_clean = make_clip(&v_c, 4);

        // Baseline without bearing: borderline reverberant A fragments into a 3rd guest.
        let mut diar_no_doa = OnlineRoomDiarizer::new(dim, DiarizerConfig::default()).unwrap();
        assert_eq!(
            diar_no_doa.assign_clip(&a_clean, 16, None, None).unwrap().speaker,
            RoomSpeaker::Guest(1)
        );
        assert_eq!(
            diar_no_doa.assign_clip(&b_clean, 16, None, None).unwrap().speaker,
            RoomSpeaker::Guest(2)
        );
        let frag = diar_no_doa.assign_clip(&a_reverb, 16, None, None).unwrap();
        assert_eq!(
            frag.speaker,
            RoomSpeaker::Guest(3),
            "without bearing, weak reverberant A should fall below 0.18 (got {frag:?})"
        );

        // With seat bearing:
        // 1) Same chair (0.40 rad) rescues reverberant A into Guest(1).
        let mut diar = OnlineRoomDiarizer::new(dim, DiarizerConfig::default()).unwrap();
        assert_eq!(
            diar.assign_clip_with_bearing(&a_clean, 16, None, None, Some(0.40))
                .unwrap()
                .speaker,
            RoomSpeaker::Guest(1)
        );
        assert_eq!(
            diar.assign_clip_with_bearing(&b_clean, 16, None, None, Some(2.60))
                .unwrap()
                .speaker,
            RoomSpeaker::Guest(2)
        );
        let rescued = diar
            .assign_clip_with_bearing(&a_reverb, 16, None, None, Some(0.42))
            .unwrap();
        assert_eq!(
            rescued.speaker,
            RoomSpeaker::Guest(1),
            "coherent same-chair bearing must rescue reverberant A into Guest(1): {rescued:?}"
        );

        // 2) Different voice C sitting at the EXACT SAME bearing (0.40 rad, e.g. front/back mirror)
        //    must STILL be rejected by voice plausibility and open Guest(3).
        let diff_same_seat = diar
            .assign_clip_with_bearing(&c_clean, 16, None, None, Some(0.40))
            .unwrap();
        assert_eq!(
            diff_same_seat.speaker,
            RoomSpeaker::Guest(3),
            "different voice at identical bearing must never merge into Guest(1): {diff_same_seat:?}"
        );

        // 3) Speaker A walks across the room (0.40 -> 2.10 rad): strong voice match still
        //    assigns to Guest(1) and smoothly updates Guest(1)'s tracked bearing.
        for step in 0..5 {
            let a_moved = make_clip(&v_a, 20 + step);
            let moved = diar
                .assign_clip_with_bearing(&a_moved, 16, None, None, Some(2.10))
                .unwrap();
            assert_eq!(
                moved.speaker,
                RoomSpeaker::Guest(1),
                "moving chairs with clear voice must preserve Guest(1) on step {step}: {moved:?}"
            );
        }
        let g1 = diar
            .guest_stats()
            .into_iter()
            .find(|g| g.guest_id == 1)
            .expect("Guest 1 stats");
        assert!(g1.bearing_count >= 7);
        let mean_b = g1.mean_bearing_rad.expect("Guest 1 bearing");
        assert!(
            mean_b > 1.5,
            "Guest 1 EMA bearing should track toward new chair 2.10 rad, got {mean_b}"
        );
    }
}
