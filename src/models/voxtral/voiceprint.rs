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

use anyhow::{Result, ensure};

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
}
