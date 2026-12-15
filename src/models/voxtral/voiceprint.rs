//! Positive-only (one-class) speaker voiceprint over Voxtral mid-depth `Vox_L16`
//! frames (`Ears::listen_with_prosody`, Goal `e97f1ce7`, Horizon `16e4791c`,
//! Wiki `b780f3dcaa4ba5a2a3f242d34958d336`).
//!
//! Fitted strictly from positive examples of one speaker (zero negative-speaker
//! training) using numerically stable online Welford statistics. Scores new
//! `[count, dim]` frame sequences in `< 0.2 ms` on CPU with both utterance-level
//! (`utt_cos`, `utt_maha`) and top-quartile frame-level (`top25_cos` for short
//! 1-2 word remarks, `top25_maha` for simultaneous overlapping speech) metrics.

use anyhow::{Result, ensure};

/// Default relative frame-RMS threshold (`frame_rms >= 0.35 * clip_rms`) used to
/// exclude leading/trailing silence padding when fitting or scoring a voiceprint.
pub const DEFAULT_ACTIVE_REL_RMS: f32 = 0.35;

/// Variance shrinkage fraction (`0.10 * mean_var`) added to diagonal channel
/// variances so low-variance channels never dominate whitened distance.
const VARIANCE_SHRINKAGE_FRAC: f64 = 0.10;
const VARIANCE_ABS_FLOOR: f64 = 1e-6;
const WIRE_MAGIC: [u8; 4] = *b"VP01";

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

/// One-class similarity scores for an utterance against a [`SpeakerVoiceprint`].
/// Higher values indicate closer match to the enrolled speaker across all four fields.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceprintScore {
    /// Cosine similarity of the utterance `[mean, std]` vector to the enrolled centroid.
    /// Strong for `>= 3`-word utterances and separating speech from non-speech room noise.
    pub utt_cos: f32,
    /// Negative diagonal-whitened L2 distance (`<= 0`) of the utterance `[mean, std]` vector.
    pub utt_maha: f32,
    /// Mean cosine similarity of the top 25% best-matching active frames to the enrolled mean frame.
    /// Recommended for short 1-2 word isolated remarks (`0.99` AUROC vs female TV dialogue).
    pub top25_cos: f32,
    /// Mean negative diagonal-whitened L2 distance (`<= 0`) of the top 25% best-matching active frames.
    /// Recommended for detecting the enrolled speaker talking simultaneously over film audio
    /// (`0.97-0.99` AUROC down to `-3 dB` SNR). Gate non-speech separately via `utt_cos` or ASR.
    pub top25_maha: f32,
}

/// Online Welford accumulator for fitting a positive-only [`SpeakerVoiceprint`]
/// without retaining raw audio or frame buffers in memory.
#[derive(Clone, Debug)]
pub struct VoiceprintAccumulator {
    dim: usize,
    n_utts: usize,
    utt_mean: Vec<f64>,
    utt_m2: Vec<f64>,
    n_frames: usize,
    frame_mean: Vec<f64>,
    frame_m2: Vec<f64>,
}

impl VoiceprintAccumulator {
    /// Start an empty accumulator for `dim`-wide encoder frames (`1280` for Voxtral `Vox_L16`).
    pub fn new(dim: usize) -> Result<Self> {
        ensure!(dim > 0, "VoiceprintAccumulator requires dim > 0");
        Ok(Self {
            dim,
            n_utts: 0,
            utt_mean: vec![0.0; dim * 2],
            utt_m2: vec![0.0; dim * 2],
            n_frames: 0,
            frame_mean: vec![0.0; dim],
            frame_m2: vec![0.0; dim],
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
            let x = utt[d] as f64;
            let delta = x - self.utt_mean[d];
            self.utt_mean[d] += delta * inv_u;
            let delta2 = x - self.utt_mean[d];
            self.utt_m2[d] += delta * delta2;
        }

        for t in 0..count {
            if use_mask.is_some_and(|m| !m[t]) {
                continue;
            }
            let row = &frames[t * self.dim..(t + 1) * self.dim];
            self.n_frames += 1;
            let inv_f = 1.0 / self.n_frames as f64;
            for d in 0..self.dim {
                let x = row[d] as f64;
                let delta = x - self.frame_mean[d];
                self.frame_mean[d] += delta * inv_f;
                let delta2 = x - self.frame_mean[d];
                self.frame_m2[d] += delta * delta2;
            }
        }
        Ok(())
    }

    /// Finalize the positive-only [`SpeakerVoiceprint`] with diagonal variance shrinkage.
    pub fn finish(self) -> Result<SpeakerVoiceprint> {
        ensure!(
            self.n_utts > 0 && self.n_frames > 0,
            "VoiceprintAccumulator requires at least one observed utterance"
        );
        let utt_sigma = finalize_sigma(&self.utt_m2, self.n_utts);
        let frame_sigma = finalize_sigma(&self.frame_m2, self.n_frames);
        let mu_utt: Vec<f32> = self.utt_mean.into_iter().map(|v| v as f32).collect();
        let mu_frame: Vec<f32> = self.frame_mean.into_iter().map(|v| v as f32).collect();
        Ok(SpeakerVoiceprint {
            dim: self.dim,
            mu_utt,
            sigma_utt: utt_sigma,
            mu_frame,
            sigma_frame: frame_sigma,
        })
    }
}

/// Compact positive-only speaker voiceprint (`~30 KiB` serialized for `dim = 1280`).
#[derive(Clone, Debug, PartialEq)]
pub struct SpeakerVoiceprint {
    dim: usize,
    mu_utt: Vec<f32>,
    sigma_utt: Vec<f32>,
    mu_frame: Vec<f32>,
    sigma_frame: Vec<f32>,
}

impl SpeakerVoiceprint {
    pub fn dim(&self) -> usize {
        self.dim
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
        let mut utt_z2 = 0.0f64;
        for d in 0..self.dim * 2 {
            let z = (utt[d] as f64 - self.mu_utt[d] as f64) / self.sigma_utt[d] as f64;
            utt_z2 += z * z;
        }
        let utt_maha = -((utt_z2 / (self.dim * 2) as f64).sqrt() as f32);

        let mu_frame_norm = l2_norm(&self.mu_frame);
        let mut cos_scores = Vec::with_capacity(count);
        let mut maha_scores = Vec::with_capacity(count);
        for t in 0..count {
            if use_mask.is_some_and(|m| !m[t]) {
                continue;
            }
            let row = &frames[t * self.dim..(t + 1) * self.dim];
            cos_scores.push(cosine(row, &mu_frame_norm));
            let mut z2 = 0.0f64;
            for d in 0..self.dim {
                let z = (row[d] as f64 - self.mu_frame[d] as f64) / self.sigma_frame[d] as f64;
                z2 += z * z;
            }
            maha_scores.push(-((z2 / self.dim as f64).sqrt() as f32));
        }

        Ok(VoiceprintScore {
            utt_cos,
            utt_maha,
            top25_cos: top_quartile_mean(&mut cos_scores),
            top25_maha: top_quartile_mean(&mut maha_scores),
        })
    }

    /// Encode this voiceprint into a self-describing little-endian binary payload
    /// (`VP01` magic + `dim: u32` + `6 * dim` little-endian `f32` values).
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let total_floats = self.dim * 6;
        let mut out = Vec::with_capacity(8 + total_floats * 4);
        out.extend_from_slice(&WIRE_MAGIC);
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        for slice in [
            &self.mu_utt,
            &self.sigma_utt,
            &self.mu_frame,
            &self.sigma_frame,
        ] {
            for &v in slice {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Decode a voiceprint written by [`Self::to_le_bytes`], verifying magic,
    /// geometry, finiteness, and strictly positive standard deviations.
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= 8 && bytes[0..4] == WIRE_MAGIC,
            "invalid SpeakerVoiceprint header"
        );
        let dim = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        ensure!(dim > 0, "SpeakerVoiceprint dim must be > 0");
        let expected_len = 8usize
            .checked_add(dim.checked_mul(6 * 4).ok_or_else(|| anyhow::anyhow!("dim overflow"))?)
            .ok_or_else(|| anyhow::anyhow!("size overflow"))?;
        ensure!(
            bytes.len() == expected_len,
            "SpeakerVoiceprint payload len {} != expected {expected_len} for dim={dim}",
            bytes.len()
        );
        let mut floats = Vec::with_capacity(dim * 6);
        for chunk in bytes[8..].chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            ensure!(v.is_finite(), "SpeakerVoiceprint contains non-finite value");
            floats.push(v);
        }
        let d2 = dim * 2;
        let mu_utt = floats[0..d2].to_vec();
        let sigma_utt = floats[d2..2 * d2].to_vec();
        let mu_frame = floats[2 * d2..2 * d2 + dim].to_vec();
        let sigma_frame = floats[2 * d2 + dim..2 * d2 + 2 * dim].to_vec();
        ensure!(
            sigma_utt.iter().all(|&s| s > 0.0) && sigma_frame.iter().all(|&s| s > 0.0),
            "SpeakerVoiceprint standard deviations must be strictly positive"
        );
        Ok(Self {
            dim,
            mu_utt,
            sigma_utt,
            mu_frame,
            sigma_frame,
        })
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

fn finalize_sigma(m2: &[f64], n: usize) -> Vec<f32> {
    let inv = 1.0 / n.max(1) as f64;
    let vars: Vec<f64> = m2.iter().map(|&v| (v * inv).max(0.0)).collect();
    let mean_var = vars.iter().sum::<f64>() / vars.len().max(1) as f64;
    let floor = (VARIANCE_SHRINKAGE_FRAC * mean_var).max(VARIANCE_ABS_FLOOR);
    vars.into_iter().map(|v| (v + floor).sqrt() as f32).collect()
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

fn top_quartile_mean(scores: &mut [f32]) -> f32 {
    if scores.is_empty() {
        return 0.0;
    }
    scores.sort_by(|a, b| b.total_cmp(a));
    let k = (scores.len() / 4).max(1).min(scores.len());
    scores[..k].iter().sum::<f32>() / k as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn welford_accumulator_matches_two_pass_and_handles_large_offset() {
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

        // Two-pass reference for frame mean & shrunk std
        let all_frames: Vec<&[f32]> = utts.iter().flat_map(|u| u.chunks_exact(dim)).collect();
        let mut mean_ref = vec![0.0f64; dim];
        for f in &all_frames {
            for d in 0..dim {
                mean_ref[d] += f[d] as f64;
            }
        }
        for v in &mut mean_ref {
            *v /= all_frames.len() as f64;
        }
        let mut var_ref = vec![0.0f64; dim];
        for f in &all_frames {
            for d in 0..dim {
                let diff = f[d] as f64 - mean_ref[d];
                var_ref[d] += diff * diff;
            }
        }
        for v in &mut var_ref {
            *v /= all_frames.len() as f64;
        }
        let floor = (VARIANCE_SHRINKAGE_FRAC * (var_ref.iter().sum::<f64>() / dim as f64))
            .max(VARIANCE_ABS_FLOOR);
        for d in 0..dim {
            assert!((vp.mu_frame[d] as f64 - mean_ref[d]).abs() < 1e-3);
            let want_sigma = (var_ref[d] + floor).sqrt();
            assert!(
                (vp.sigma_frame[d] as f64 - want_sigma).abs() < 1e-4,
                "dim {d}: got {} want {want_sigma}",
                vp.sigma_frame[d]
            );
        }

        // Exact wire round-trip
        let bytes = vp.to_le_bytes();
        assert_eq!(bytes.len(), 8 + 6 * dim * 4);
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

        // Isolated short target (2 frames) vs distractor (8 frames)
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
        // Partial overlap: 6 frames of distractor + 2 frames where target speaks over it
        let mut overlap = distractor_only.clone();
        for t in 3..5 {
            for d in 0..dim {
                overlap[t * dim + d] = target_base[d] + 0.04;
            }
        }

        let s_target = vp.score(&short_target, 2, None).unwrap();
        let s_overlap = vp.score(&overlap, 8, None).unwrap();
        let s_dist = vp.score(&distractor_only, 8, None).unwrap();

        assert!(s_target.top25_cos > s_dist.top25_cos + 0.5);
        assert!(s_target.top25_maha > s_dist.top25_maha + 1.0);
        assert!(s_overlap.top25_cos > s_dist.top25_cos + 0.5);
        assert!(s_overlap.top25_maha > s_dist.top25_maha + 1.0);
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
        assert!(SpeakerVoiceprint::from_le_bytes(b"NOPE").is_err());
        let mut bad = vec![0u8; 8 + 6 * 2 * 4];
        bad[0..4].copy_from_slice(&WIRE_MAGIC);
        bad[4..8].copy_from_slice(&2u32.to_le_bytes());
        // Zero standard deviations must be rejected
        assert!(SpeakerVoiceprint::from_le_bytes(&bad).is_err());
    }
}
