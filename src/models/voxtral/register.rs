//! Cross-text vocal register proprioception on frozen Voxtral encoder taps
//! (Goals `1807582a` + `c4460642`, Wiki `477899b4`).
//!
//! Measures continuous acoustic register coordinates directly from the same frozen
//! [`super::fast::FastEncoder`] pass used for hearing (`Stem`, `L08`, `L16`; zero extra
//! models, zero sampled tokens), reusing [`super::voiceprint::SpeakerVoiceprint`] and
//! [`super::voiceprint::fit_discriminative_voiceprint`] without duplicating LDA math:
//! - `everyday_stem`: sharpest acoustic everyday-vs-hush direction (`Stem`, 1280-D).
//! - `everyday_l16`: everyday-vs-hush direction on the exact `L16` tap already drained by
//!   `Ears::listen_with_prosody` (`0/8` warm-playful false hush in `477899b4`).
//! - `warmth_l08`: separate warm-playful-vs-everyday prosodic direction (`L08`).
//!
//! # Scope and Non-Claims
//!
//! Register-axis scores order takes along a single acoustic direction (e.g., less hushed vs
//! more hushed). They do **not** measure overall speech quality, naturalness, or absence of
//! synthesis glitches — e.g., high-CFG takes such as `D-cfg4` outscored preferred everyday
//! takes on `L16` while being noted as glitchy in our own November audit (`b9368e55`). Callers
//! should inspect raw continuous scores and signed differences alongside listening rather than
//! treating a higher axis score as an automatic overall preference or inventing an uncalibrated
//! audible margin.

use std::cmp::Ordering;

use anyhow::{Result, bail, ensure};

use super::voiceprint::{
    DEFAULT_LDA_CG_ITERS, DEFAULT_LDA_SHRINK_FRAC, SpeakerVoiceprint, fit_discriminative_voiceprint,
};

const VR01_MAGIC: &[u8; 4] = b"VR01";

/// Which acoustic register axis to inspect or compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegisterAxisKind {
    /// Everyday (`+`) vs intimate-hush (`-`) on Voxtral `Stem`.
    EverydayStem,
    /// Everyday (`+`) vs intimate-hush (`-`) on Voxtral `L16`.
    EverydayL16,
    /// Warm-playful (`+`) vs everyday (`-`) on Voxtral `L08`.
    WarmthL08,
}

/// Which frame-pooling statistic to read from a [`RegisterAxisScore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScorePooling {
    /// Mean cosine similarity across all active frames (whole-utterance register balance).
    MeanCos,
    /// Mean cosine similarity of the top 25% active frames (peak register bursts).
    Top25Cos,
    /// Utterance `[mean, std]` cosine similarity.
    UttCos,
}

/// Continuous score triple along one vocal register axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegisterAxisScore {
    /// Mean frame cosine across all active frames along the LDA register direction.
    pub mean_cos: f32,
    /// Top-25% active frame cosine along the LDA register direction.
    pub top25_cos: f32,
    /// Utterance `[mean, std]` cosine similarity.
    pub utt_cos: f32,
    /// Number of active speech frames included in the score (`> 0`).
    pub active_frames: usize,
}

impl RegisterAxisScore {
    /// Read the requested pooling statistic from this axis score.
    pub const fn value(&self, pooling: ScorePooling) -> f32 {
        match pooling {
            ScorePooling::MeanCos => self.mean_cos,
            ScorePooling::Top25Cos => self.top25_cos,
            ScorePooling::UttCos => self.utt_cos,
        }
    }
}

/// Full visible multi-tap vocal register reading for one spoken take.
///
/// Always carries all three continuous axes (`everyday_stem`, `everyday_l16`, `warmth_l08`)
/// without collapsing them into a hidden binary threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegisterReading {
    pub everyday_stem: RegisterAxisScore,
    pub everyday_l16: RegisterAxisScore,
    pub warmth_l08: RegisterAxisScore,
}

impl RegisterReading {
    /// Access the continuous score for one axis.
    pub const fn axis(&self, kind: RegisterAxisKind) -> RegisterAxisScore {
        match kind {
            RegisterAxisKind::EverydayStem => self.everyday_stem,
            RegisterAxisKind::EverydayL16 => self.everyday_l16,
            RegisterAxisKind::WarmthL08 => self.warmth_l08,
        }
    }
}

/// Signed pairwise comparison between two takes `a` and `b` on one register axis.
///
/// `signed_diff = score_b - score_a` (positive when `b` lies further toward the `+` pole
/// than `a`). Identical inputs yield `signed_diff == 0.0` and `order == Ordering::Equal`.
/// Carries no claim about overall take quality, glitch freedom, or audible margin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairComparison {
    pub axis: RegisterAxisKind,
    pub pooling: ScorePooling,
    pub score_a: f32,
    pub score_b: f32,
    /// Signed difference `score_b - score_a`.
    pub signed_diff: f32,
    /// `score_a.total_cmp(&score_b)` (`Ordering::Equal` for identical scores; `Less` when `b > a`).
    pub order: Ordering,
}

/// Compare two [`RegisterReading`]s on one axis and pooling mode, keeping both scores and
/// their signed difference visible and returning `Ordering::Equal` on identical inputs.
pub fn compare_pair(
    a: &RegisterReading,
    b: &RegisterReading,
    axis: RegisterAxisKind,
    pooling: ScorePooling,
) -> PairComparison {
    let score_a = a.axis(axis).value(pooling);
    let score_b = b.axis(axis).value(pooling);
    let signed_diff = score_b - score_a;
    let order = if score_a == score_b {
        Ordering::Equal
    } else {
        score_a.total_cmp(&score_b)
    };
    PairComparison {
        axis,
        pooling,
        score_a,
        score_b,
        signed_diff,
        order,
    }
}

fn score_axis(
    vp: &SpeakerVoiceprint,
    frames: &[f32],
    active: &[bool],
) -> Result<Option<RegisterAxisScore>> {
    let dim = vp.dim();
    ensure!(
        frames.len() == active.len() * dim,
        "frames len {} does not match active.len() ({}) * dim ({dim})",
        frames.len(),
        active.len()
    );
    let active_frames = active.iter().filter(|&&a| a).count();
    if active_frames == 0 {
        return Ok(None);
    }
    let vp_score = vp.score(frames, active.len(), Some(active))?;
    let mut sum = 0.0_f64;
    for (t, &is_act) in active.iter().enumerate() {
        if is_act {
            let f = &frames[t * dim..(t + 1) * dim];
            sum += vp.score_frame(f)? as f64;
        }
    }
    let mean_cos = (sum / active_frames as f64) as f32;
    Ok(Some(RegisterAxisScore {
        mean_cos,
        top25_cos: vp_score.top25_cos,
        utt_cos: vp_score.utt_cos,
        active_frames,
    }))
}

/// Three-axis vocal register probe bank (`Stem` everyday, `L16` everyday, `L08` warmth)
/// built on frozen Voxtral encoder representations.
#[derive(Clone, Debug)]
pub struct VocalRegisterBank {
    pub everyday_stem: SpeakerVoiceprint,
    pub everyday_l16: SpeakerVoiceprint,
    pub warmth_l08: SpeakerVoiceprint,
}

impl VocalRegisterBank {
    /// Fit all three register axes from matched-CFG reference clips using regularized LDA
    /// (`DEFAULT_LDA_SHRINK_FRAC`, `DEFAULT_LDA_CG_ITERS`):
    /// - `everyday_stem`: `everyday` (`+`) vs `intimate_hush` (`-`) on `Stem`
    /// - `everyday_l16`:  `everyday` (`+`) vs `intimate_hush` (`-`) on `L16`
    /// - `warmth_l08`:    `warm_playful` (`+`) vs `everyday` (`-`) on `L08`
    pub fn fit(
        dim: usize,
        everyday_stem_utts: &[(&[f32], &[bool])],
        intimate_stem_utts: &[(&[f32], &[bool])],
        everyday_l16_utts: &[(&[f32], &[bool])],
        intimate_l16_utts: &[(&[f32], &[bool])],
        warm_l08_utts: &[(&[f32], &[bool])],
        everyday_l08_utts: &[(&[f32], &[bool])],
    ) -> Result<Self> {
        fn wrap<'a, 'b>(utts: &[(&'a [f32], &'b [bool])]) -> Vec<(&'a [f32], usize, Option<&'b [bool]>)> {
            utts.iter().map(|&(f, a)| (f, a.len(), Some(a))).collect()
        }
        let everyday_stem = fit_discriminative_voiceprint(
            &wrap(everyday_stem_utts),
            &wrap(intimate_stem_utts),
            dim,
            DEFAULT_LDA_SHRINK_FRAC,
            DEFAULT_LDA_CG_ITERS,
        )?;
        let everyday_l16 = fit_discriminative_voiceprint(
            &wrap(everyday_l16_utts),
            &wrap(intimate_l16_utts),
            dim,
            DEFAULT_LDA_SHRINK_FRAC,
            DEFAULT_LDA_CG_ITERS,
        )?;
        let warmth_l08 = fit_discriminative_voiceprint(
            &wrap(warm_l08_utts),
            &wrap(everyday_l08_utts),
            dim,
            DEFAULT_LDA_SHRINK_FRAC,
            DEFAULT_LDA_CG_ITERS,
        )?;
        Ok(Self {
            everyday_stem,
            everyday_l16,
            warmth_l08,
        })
    }

    /// Frame dimensionality (`1280` for Voxtral).
    pub fn dim(&self) -> usize {
        self.everyday_l16.dim()
    }

    /// Score one spoken take across all three taps, returning `Ok(None)` cleanly if
    /// `active` marks zero active speech frames.
    pub fn score_taps(
        &self,
        stem_frames: &[f32],
        l08_frames: &[f32],
        l16_frames: &[f32],
        active: &[bool],
    ) -> Result<Option<RegisterReading>> {
        let Some(everyday_stem) = score_axis(&self.everyday_stem, stem_frames, active)? else {
            return Ok(None);
        };
        let Some(everyday_l16) = score_axis(&self.everyday_l16, l16_frames, active)? else {
            return Ok(None);
        };
        let Some(warmth_l08) = score_axis(&self.warmth_l08, l08_frames, active)? else {
            return Ok(None);
        };
        Ok(Some(RegisterReading {
            everyday_stem,
            everyday_l16,
            warmth_l08,
        }))
    }

    /// Serialize the bank as `VR01` wrapping three length-prefixed `VP03` voiceprints.
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let b0 = self.everyday_stem.to_le_bytes();
        let b1 = self.everyday_l16.to_le_bytes();
        let b2 = self.warmth_l08.to_le_bytes();
        let mut out = Vec::with_capacity(4 + 12 + b0.len() + b1.len() + b2.len());
        out.extend_from_slice(VR01_MAGIC);
        for b in [&b0, &b1, &b2] {
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        out
    }

    /// Deserialize a `VR01` vocal register bank, validating magic, section bounds, and matching dims.
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() >= 16, "VR01 buffer too short ({} bytes)", bytes.len());
        if &bytes[..4] != VR01_MAGIC {
            bail!("invalid VR01 magic: {:?}", &bytes[..4]);
        }
        let mut off = 4usize;
        let mut read_vp = || -> Result<SpeakerVoiceprint> {
            ensure!(off + 4 <= bytes.len(), "VR01 truncated length header");
            let len = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            ensure!(off + len <= bytes.len(), "VR01 truncated VP03 payload");
            let vp = SpeakerVoiceprint::from_le_bytes(&bytes[off..off + len])?;
            off += len;
            Ok(vp)
        };
        let everyday_stem = read_vp()?;
        let everyday_l16 = read_vp()?;
        let warmth_l08 = read_vp()?;
        ensure!(off == bytes.len(), "VR01 has {} trailing bytes", bytes.len() - off);
        ensure!(
            everyday_stem.dim() == everyday_l16.dim() && everyday_l16.dim() == warmth_l08.dim(),
            "VR01 axis dims disagree: stem={}, l16={}, l08={}",
            everyday_stem.dim(),
            everyday_l16.dim(),
            warmth_l08.dim()
        );
        Ok(Self {
            everyday_stem,
            everyday_l16,
            warmth_l08,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_utt(dim: usize, n_tok: usize, base: &[f32], jitter: f32) -> (Vec<f32>, Vec<bool>) {
        let mut frames = vec![0.0_f32; n_tok * dim];
        for t in 0..n_tok {
            for d in 0..dim {
                let sign = if (t + d) % 2 == 0 { 1.0 } else { -1.0 };
                frames[t * dim + d] = base[d] + sign * jitter * ((t as f32 + 1.0) / n_tok as f32);
            }
        }
        (frames, vec![true; n_tok])
    }

    #[test]
    fn register_bank_separates_axes_ties_identical_and_roundtrips_vr01() {
        let dim = 8;
        let ev = [1.0, 0.2, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0];
        let ih = [-1.0, -0.2, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0];
        let wm = [0.9, 0.2, 1.2, 0.4, 0.1, 0.0, 0.0, 0.0];

        let (e1, a1) = synth_utt(dim, 12, &ev, 0.05);
        let (e2, a2) = synth_utt(dim, 12, &ev, 0.08);
        let (h1, b1) = synth_utt(dim, 12, &ih, 0.05);
        let (h2, b2) = synth_utt(dim, 12, &ih, 0.08);
        let (w1, c1) = synth_utt(dim, 12, &wm, 0.05);
        let (w2, c2) = synth_utt(dim, 12, &wm, 0.08);

        let ev_slice: &[(&[f32], &[bool])] = &[(&e1, &a1), (&e2, &a2)];
        let ih_slice: &[(&[f32], &[bool])] = &[(&h1, &b1), (&h2, &b2)];
        let wm_slice: &[(&[f32], &[bool])] = &[(&w1, &c1), (&w2, &c2)];

        let bank = VocalRegisterBank::fit(
            dim, ev_slice, ih_slice, ev_slice, ih_slice, wm_slice, ev_slice,
        )
        .expect("fit bank");

        let bytes = bank.to_le_bytes();
        let reloaded = VocalRegisterBank::from_le_bytes(&bytes).expect("reload VR01");
        assert_eq!(reloaded.dim(), dim);

        // Corrupt magic and truncated payload must fail loudly
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(VocalRegisterBank::from_le_bytes(&bad).is_err());
        assert!(VocalRegisterBank::from_le_bytes(&bytes[..bytes.len() - 4]).is_err());

        // Zero-active frames return Ok(None) cleanly
        let no_active = vec![false; 12];
        assert!(reloaded.score_taps(&e1, &e1, &e1, &no_active).unwrap().is_none());

        let r_ev = reloaded.score_taps(&e1, &e1, &e1, &a1).unwrap().unwrap();
        let r_ih = reloaded.score_taps(&h1, &h1, &h1, &b1).unwrap().unwrap();
        let r_wm = reloaded.score_taps(&w1, &w1, &w1, &c1).unwrap().unwrap();

        // Identical input must return exact tie (Ordering::Equal, signed_diff == 0.0)
        let tie = compare_pair(&r_ev, &r_ev, RegisterAxisKind::EverydayL16, ScorePooling::MeanCos);
        assert_eq!(tie.order, Ordering::Equal);
        assert_eq!(tie.signed_diff, 0.0);

        // Everyday outranks IntimateHush on both Stem and L16
        let cmp_l16 = compare_pair(&r_ih, &r_ev, RegisterAxisKind::EverydayL16, ScorePooling::MeanCos);
        assert_eq!(cmp_l16.order, Ordering::Less);
        assert!(cmp_l16.signed_diff > 0.0);
        assert_eq!(cmp_l16.signed_diff, cmp_l16.score_b - cmp_l16.score_a);

        // WarmPlayful outranks Everyday on WarmthL08
        let cmp_w = compare_pair(&r_ev, &r_wm, RegisterAxisKind::WarmthL08, ScorePooling::MeanCos);
        assert_eq!(cmp_w.order, Ordering::Less);
        assert!(cmp_w.signed_diff > 0.0);
    }
}
