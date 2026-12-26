//! Dedicated native Burn speech-overlap detector over Voxtral Realtime Layer-16
//! (`Vox_L16`, `1280`-dim, `80 ms` hop) hidden frames, stored as typed F32
//! tensor leaves in TribleSpace (`from_pile` / `from_graph` / `store_in_pile`).
//!
//! Architecture: evenly sample 64 frames from an utterance's `L16` sequence,
//! standardize `(x - mean) * inv_scale` on device, run a two-layer ReLU MLP
//! (`1280 -> 48 -> 1`, `61,537` parameters, `~256 KiB` with normalization stats
//! and threshold), and pool frame logits as `0.65 * mean + 0.35 * max`.
//!
//! Calibrated room-wise across 10 CC BY 4.0 AMI meetings (6 train + 4
//! calibration, 40 unique speakers) and evaluated strictly held-out on
//! `TS3003a`, `EN2002a`, and `MLS_DE`: at `STRICT_ARRAY_CUTOFF` (`3.4075055`)
//! / `STRICT_HEADSET_CUTOFF` (`3.4820986`), the head caught `517/840` overlaps
//! with `0/594` AMI solo false positives and `0/128` MLS German false positives
//! (`~0.34 ms` p50 on GB10 GPU).

use anyhow::{Context, Result, ensure};
use burn::tensor::{Tensor, TensorData, activation::relu, backend::Backend};
use triblespace::prelude::*;

/// Canonical source coordinate for Voxtral L16 overlap detector piles.
pub const OVERLAP_SOURCE: &str = "voxtral-l16-overlap";

/// Voxtral Layer-16 hidden width (`1280`).
pub const OVERLAP_DIM: usize = 1280;

/// Hidden layer width of the frame-level MLP (`48`).
pub const OVERLAP_HIDDEN: usize = 48;

/// Fixed number of evenly spaced frames sampled per utterance (`64`).
pub const OVERLAP_SAMPLES: usize = 64;

/// Strict room-wise 1% development cutoff calibrated on far-field AMI table
/// array microphones (`Array1-01`).
pub const STRICT_ARRAY_CUTOFF: f32 = 3.407_505_5;

/// Strict room-wise 1% development cutoff calibrated on AMI headset mixes
/// (`Mix-Headset`).
pub const STRICT_HEADSET_CUTOFF: f32 = 3.482_098_6;

const KEY_MEAN: &str = "overlap.mean";
const KEY_INV_SCALE: &str = "overlap.inv_scale";
const KEY_W1: &str = "overlap.w1";
const KEY_B1: &str = "overlap.b1";
const KEY_W2: &str = "overlap.w2";
const KEY_B2: &str = "overlap.b2";
const KEY_THRESHOLD: &str = "overlap.threshold";

/// Host-side validated weights for [`VoxtralOverlapDetector`], suitable for
/// publishing into a TribleSpace model collection via [`Self::store_in_pile`].
#[derive(Clone, Debug)]
pub struct VoxtralOverlapWeights {
    pub mean: Vec<f32>,
    /// Elementwise reciprocal standard deviation applied as `(x - mean) * inv_scale`.
    pub inv_scale: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: f32,
    pub threshold: f32,
}

impl VoxtralOverlapWeights {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.mean.len() == OVERLAP_DIM,
            "overlap mean len {} != {OVERLAP_DIM}",
            self.mean.len()
        );
        ensure!(
            self.inv_scale.len() == OVERLAP_DIM,
            "overlap inv_scale len {} != {OVERLAP_DIM}",
            self.inv_scale.len()
        );
        ensure!(
            self.w1.len() == OVERLAP_DIM * OVERLAP_HIDDEN,
            "overlap w1 len {} != {}",
            self.w1.len(),
            OVERLAP_DIM * OVERLAP_HIDDEN
        );
        ensure!(
            self.b1.len() == OVERLAP_HIDDEN,
            "overlap b1 len {} != {OVERLAP_HIDDEN}",
            self.b1.len()
        );
        ensure!(
            self.w2.len() == OVERLAP_HIDDEN,
            "overlap w2 len {} != {OVERLAP_HIDDEN}",
            self.w2.len()
        );
        ensure!(
            self.mean.iter().all(|v| v.is_finite()),
            "nonfinite value in overlap mean"
        );
        ensure!(
            self.inv_scale.iter().all(|v| v.is_finite() && *v > 0.0),
            "overlap inv_scale entries must be finite and positive"
        );
        ensure!(
            self.w1.iter().all(|v| v.is_finite()),
            "nonfinite value in overlap w1"
        );
        ensure!(
            self.b1.iter().all(|v| v.is_finite()),
            "nonfinite value in overlap b1"
        );
        ensure!(
            self.w2.iter().all(|v| v.is_finite()),
            "nonfinite value in overlap w2"
        );
        ensure!(self.b2.is_finite(), "nonfinite overlap b2");
        ensure!(self.threshold.is_finite(), "nonfinite overlap threshold");
        Ok(())
    }

    /// Persist the detector's 7 typed F32 leaves as a native TribleSpace model
    /// root fragment. Publish with `model_collection::publish_model_fragment`.
    pub fn store_in_pile(&self, blobs: &mut impl BlobStorePut) -> Result<Fragment> {
        use crate::format::attrs;
        use blobencodings::UTF8String;

        self.validate()?;
        let tensors: [(&str, Vec<f32>, Vec<u64>); 7] = [
            (KEY_MEAN, self.mean.clone(), vec![OVERLAP_DIM as u64]),
            (KEY_INV_SCALE, self.inv_scale.clone(), vec![OVERLAP_DIM as u64]),
            (
                KEY_W1,
                self.w1.clone(),
                vec![OVERLAP_DIM as u64, OVERLAP_HIDDEN as u64],
            ),
            (KEY_B1, self.b1.clone(), vec![1, OVERLAP_HIDDEN as u64]),
            (KEY_W2, self.w2.clone(), vec![OVERLAP_HIDDEN as u64, 1]),
            (KEY_B2, vec![self.b2], vec![1, 1]),
            (KEY_THRESHOLD, vec![self.threshold], vec![1]),
        ];

        let mut members = Vec::with_capacity(tensors.len());
        let mut facts = Fragment::empty();
        for (name, data, dims) in tensors {
            let bytes = anybytes::Bytes::from_source(data);
            let leaf = crate::leaf::put_leaf(blobs, crate::leaf::Elem::F32, &dims, bytes, name)?;
            let weight = leaf.root().context("missing overlap leaf root")?;
            facts += leaf;
            let kind = if dims.len() == 1 { "vector" } else { "matrix" };
            let kind = blobs.put::<UTF8String, _>(kind.to_owned())?;
            let path = blobs.put::<UTF8String, _>(name.to_owned())?;
            let member = entity! { _ @ attrs::kind: kind, attrs::safetensor_path: path, attrs::weight: weight };
            members.push(member.root().context("missing overlap member root")?);
            facts += member;
        }
        crate::ingest::build_model_root(
            blobs,
            OVERLAP_SOURCE,
            "F32",
            members,
            facts,
            &["voxtral-l16-overlap-f32".into()],
        )
        .map_err(|e| anyhow::anyhow!("{e}"))
    }
}

/// Native Burn device-resident speech-overlap detector over Voxtral `L16` frames.
pub struct VoxtralOverlapDetector<B: Backend> {
    mean: Tensor<B, 2>,
    inv_scale: Tensor<B, 2>,
    w1: Tensor<B, 2>,
    b1: Tensor<B, 2>,
    w2: Tensor<B, 2>,
    b2: Tensor<B, 2>,
    threshold: f32,
}

impl<B: Backend> VoxtralOverlapDetector<B> {
    /// Load from validated host weights onto `device`.
    pub fn from_weights(device: &B::Device, weights: &VoxtralOverlapWeights) -> Result<Self> {
        weights.validate()?;
        Ok(Self {
            mean: Tensor::from_data(TensorData::new(weights.mean.clone(), [1, OVERLAP_DIM]), device),
            inv_scale: Tensor::from_data(TensorData::new(weights.inv_scale.clone(), [1, OVERLAP_DIM]), device),
            w1: Tensor::from_data(
                TensorData::new(weights.w1.clone(), [OVERLAP_DIM, OVERLAP_HIDDEN]),
                device,
            ),
            b1: Tensor::from_data(TensorData::new(weights.b1.clone(), [1, OVERLAP_HIDDEN]), device),
            w2: Tensor::from_data(TensorData::new(weights.w2.clone(), [OVERLAP_HIDDEN, 1]), device),
            b2: Tensor::from_data(TensorData::new(vec![weights.b2], [1, 1]), device),
            threshold: weights.threshold,
        })
    }

    /// Open a standalone single-model overlap pile read-only.
    pub fn from_pile(device: &B::Device, path: &std::path::Path) -> Result<Self> {
        let source = crate::persist::read_model_pile_read_only(path)?;
        let root = crate::selection::select_model_root(
            &source.facts,
            &source.store,
            crate::selection::ModelSelector::Only,
        )?;
        Self::from_graph(device, &source.facts, &source.store, root)
    }

    /// Load one explicit model root from an existing TribleSpace snapshot.
    pub fn from_graph(
        device: &B::Device,
        facts: &TribleSet,
        blobs: &impl BlobStoreGet,
        root: Id,
    ) -> Result<Self> {
        let mut leaves = crate::selection::index_keymap_for_root(facts, blobs, root)?;
        let mut take = |name: &str, expected: &[usize]| -> Result<Vec<f32>> {
            let leaf = leaves
                .remove(name)
                .with_context(|| format!("missing Voxtral overlap tensor {name}"))?;
            ensure!(
                matches!(leaf.elem(), crate::leaf::Elem::F32 | crate::leaf::Elem::Bf16)
                    && leaf.shape() == expected,
                "unexpected Voxtral overlap tensor {name}: {:?} {:?}, expected F32/BF16 {expected:?}",
                leaf.elem(),
                leaf.dims()
            );
            Ok(leaf.to_f32())
        };

        let mean = take(KEY_MEAN, &[OVERLAP_DIM])?;
        let inv_scale = take(KEY_INV_SCALE, &[OVERLAP_DIM])?;
        let w1 = take(KEY_W1, &[OVERLAP_DIM, OVERLAP_HIDDEN])?;
        let b1 = take(KEY_B1, &[1, OVERLAP_HIDDEN])?;
        let w2 = take(KEY_W2, &[OVERLAP_HIDDEN, 1])?;
        let b2 = take(KEY_B2, &[1, 1])?;
        let threshold = take(KEY_THRESHOLD, &[1])?;

        Self::from_weights(
            device,
            &VoxtralOverlapWeights {
                mean,
                inv_scale,
                w1,
                b1,
                w2,
                b2: b2[0],
                threshold: threshold[0],
            },
        )
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Override the operating cutoff (e.g. `STRICT_HEADSET_CUTOFF` vs
    /// `STRICT_ARRAY_CUTOFF`) without reloading device weights.
    pub fn with_threshold(mut self, threshold: f32) -> Result<Self> {
        ensure!(threshold.is_finite(), "overlap threshold must be finite");
        self.threshold = threshold;
        Ok(self)
    }

    /// Score one utterance's contiguous `[n_frames, 1280]` Voxtral `L16` frames
    /// and return its pooled overlap logit (`0.65 * mean + 0.35 * max`).
    pub fn score_l16_frames(&self, frames: &[f32], n_frames: usize) -> Result<f32> {
        ensure!(n_frames > 0, "overlap scoring requires at least one L16 frame");
        ensure!(
            frames.len() == n_frames * OVERLAP_DIM,
            "overlap L16 buffer len {} != n_frames ({n_frames}) * {OVERLAP_DIM}",
            frames.len()
        );
        let mut sampled = Vec::with_capacity(OVERLAP_SAMPLES * OVERLAP_DIM);
        for j in 0..OVERLAP_SAMPLES {
            let k = ((2 * j + 1) * n_frames / (2 * OVERLAP_SAMPLES)).min(n_frames - 1);
            sampled.extend_from_slice(&frames[k * OVERLAP_DIM..(k + 1) * OVERLAP_DIM]);
        }
        let device = self.w1.device();
        let x = Tensor::<B, 2>::from_data(
            TensorData::new(sampled, [OVERLAP_SAMPLES, OVERLAP_DIM]),
            &device,
        );
        let norm = (x - self.mean.clone()) * self.inv_scale.clone();
        let hidden = relu(norm.matmul(self.w1.clone()) + self.b1.clone());
        let logits = hidden.matmul(self.w2.clone()) + self.b2.clone();
        let mean_logit = logits.clone().mean_dim(0);
        let max_logit = logits.max_dim(0);
        let clip = mean_logit * 0.65 + max_logit * 0.35;
        let score = clip
            .into_data()
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("read overlap logit as f32: {e:?}"))?[0];
        ensure!(score.is_finite(), "overlap detector produced nonfinite logit");
        Ok(score)
    }

    /// Return `(is_overlap, logit)` against [`Self::threshold`].
    pub fn is_overlap(&self, frames: &[f32], n_frames: usize) -> Result<(bool, f32)> {
        let score = self.score_l16_frames(frames, n_frames)?;
        Ok((score >= self.threshold, score))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;
    use triblespace::core::blob::MemoryBlobStore;

    fn sample_weights() -> VoxtralOverlapWeights {
        let mut w1 = vec![0.0f32; OVERLAP_DIM * OVERLAP_HIDDEN];
        // Unit 0 reads standardized feature 0; unit 1 reads standardized feature 1.
        w1[0] = 2.0;
        w1[OVERLAP_HIDDEN + 1] = -1.5;
        let mut b1 = vec![0.0f32; OVERLAP_HIDDEN];
        b1[0] = 0.25;
        let mut w2 = vec![0.0f32; OVERLAP_HIDDEN];
        w2[0] = 1.25;
        w2[1] = 0.5;
        VoxtralOverlapWeights {
            mean: vec![0.5; OVERLAP_DIM],
            inv_scale: vec![0.5; OVERLAP_DIM],
            w1,
            b1,
            w2,
            b2: -0.1,
            threshold: STRICT_ARRAY_CUTOFF,
        }
    }

    #[test]
    fn analytical_forward_and_pile_round_trip() -> Result<()> {
        let weights = sample_weights();
        let mut blobs = MemoryBlobStore::new();
        let frag = weights.store_in_pile(&mut blobs)?;
        let root = frag.root().context("missing root")?;
        let facts = frag.into_facts();
        let reader = SnapshotSource::snapshot(&mut blobs).unwrap();

        let dev = Default::default();
        let det = VoxtralOverlapDetector::<NdArray<f32>>::from_graph(&dev, &facts, &reader, root)?;
        assert!((det.threshold() - STRICT_ARRAY_CUTOFF).abs() < 1e-6);

        // Two frames: frame 0 has f0=4.5 -> norm=2.0 -> h0=4.25 -> logit=5.2125
        //             frame 1 has f0=0.5, f1=-3.5 -> norm0=0, norm1=-2.0 -> h0=0.25, h1=3.0 -> logit=1.7125
        let mut frames = vec![0.5f32; 2 * OVERLAP_DIM];
        frames[0] = 4.5;
        frames[OVERLAP_DIM + 1] = -3.5;

        let (is_ovl, score) = det.is_overlap(&frames, 2)?;
        // Half of 64 samples pick frame 0 (5.2125) and half pick frame 1 (1.7125).
        let expected_mean = 0.5 * (5.2125 + 1.7125);
        let expected_max = 5.2125;
        let expected = 0.65 * expected_mean + 0.35 * expected_max;
        assert!(
            (score - expected).abs() < 1e-4,
            "score {score} != expected {expected}"
        );
        assert!(is_ovl);

        // Raising threshold above score flips verdict cleanly without reloading.
        let stricter = det.with_threshold(score + 0.5)?;
        let (is_ovl2, score2) = stricter.is_overlap(&frames, 2)?;
        assert!(!is_ovl2);
        assert!((score2 - score).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn rejects_invalid_shapes_and_nonpositive_scale() {
        let mut bad = sample_weights();
        bad.inv_scale[3] = 0.0;
        assert!(bad.validate().is_err());

        let det = VoxtralOverlapDetector::<NdArray<f32>>::from_weights(
            &Default::default(),
            &sample_weights(),
        )
        .expect("valid weights");
        assert!(det.score_l16_frames(&[], 0).is_err());
        assert!(det.score_l16_frames(&[0.0; 10], 1).is_err());
    }
}
