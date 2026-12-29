//! FunASR CAM++ speaker embeddings, 16 kHz mono to 192 dimensions.
//! Architecture: FunASR/funasr/models/campplus/{components,model,utils}.py.
//! Apache-2.0 weights: huggingface.co/funasr/campplus at
//! 4fabf087b172c8d3c2e461a824025321bfab0240, campplus_cn_common.bin,
//! SHA256 3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8.
//! Use the f32 backend. No padding between utterances: segment pooling
//! and utterance normalization both depend on the exact number of frames.

pub mod diarize;
mod pile;
#[cfg(feature = "import")]
pub use pile::import_checkpoint;

use anyhow::{Result, anyhow, ensure};
use burn::prelude::*;
pub use burn::tensor::backend::Backend;
use burn::tensor::{
    activation::{relu, sigmoid},
    module::{conv1d, conv2d},
    ops::ConvOptions,
};

struct Fbank<B: Backend> {
    dft: Tensor<B, 3>,
    mel: Tensor<B, 2>,
}

impl<B: Backend> Fbank<B> {
    fn new(device: &B::Device) -> Self {
        // Fold per-frame DC removal and pre-emphasis into the windowed
        // Fourier filters. The first Povey window coefficient is zero.
        use std::f64::consts::TAU;
        let mut dft = Vec::with_capacity(512 * 400);
        for k in 0..512 {
            let mut row = [0.0; 400];
            for n in 1..400 {
                let phase = TAU * (k % 256) as f64 * n as f64 / 512.;
                let win = (0.5 - 0.5 * (TAU * n as f64 / 399.).cos()).powf(0.85);
                let a = win * if k < 256 { phase.cos() } else { phase.sin() };
                row[n] += a;
                row[n - 1] -= 0.97 * a;
            }
            let dc = row.iter().sum::<f64>() / 400.;
            dft.extend(row.map(|a| (a - dc) as f32));
        }
        // Kaldi's triangles are linear in mel. Nyquist has zero weight.
        let mel = |hz: f64| (hz / 700.).ln_1p();
        let step = (mel(8000.) - mel(20.)) / 81.;
        let mut bank = Vec::with_capacity(80 * 256);
        for i in 1..=80 {
            for k in 0..256 {
                let x = (mel(k as f64 * 31.25) - mel(20.)) / step;
                bank.push((1. - (x - i as f64).abs()).max(0.) as f32);
            }
        }
        Self {
            dft: Tensor::<B, 1>::from_floats(dft.as_slice(), device).reshape([512, 1, 400]),
            mel: Tensor::<B, 1>::from_floats(bank.as_slice(), device).reshape([80, 256]),
        }
    }

    fn forward(&self, pcm: Tensor<B, 1>) -> Tensor<B, 4> {
        let [n] = pcm.dims();
        let z = conv1d(
            pcm.reshape([1, 1, n]),
            self.dft.clone(),
            None,
            ConvOptions::new([160], [0], [1], 1),
        );
        let t = z.dims()[2];
        let power = z
            .powf_scalar(2.)
            .reshape([2, 256, t])
            .sum_dim(0)
            .reshape([256, t]);
        let log = self.mel.clone().matmul(power).clamp_min(f32::EPSILON).log();
        (log.clone() - log.mean_dim(1)).reshape([1, 1, 80, t])
    }
}

// Frozen batch normalization is a channel-wise affine map.
struct Norm<B: Backend> {
    scale: Tensor<B, 1>,
    shift: Tensor<B, 1>,
}
impl<B: Backend> Norm<B> {
    fn apply<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        let mut shape = [1usize; D];
        shape[1] = self.scale.dims()[0];
        x * self.scale.clone().reshape(shape) + self.shift.clone().reshape(shape)
    }
}

struct Conv<B: Backend> {
    w: Tensor<B, 4>,
    norm: Norm<B>,
    stride: usize,
}
impl<B: Backend> Conv<B> {
    fn apply(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let p = self.w.dims()[2] / 2;
        self.norm.apply(conv2d(
            x,
            self.w.clone(),
            None,
            ConvOptions::new([self.stride, 1], [p, p], [1, 1], 1),
        ))
    }
}
struct Residual<B: Backend> {
    first: Conv<B>,
    second: Conv<B>,
    skip: Option<Conv<B>>,
}
struct Projection<B: Backend> {
    norm: Norm<B>,
    w: Tensor<B, 2>,
}
impl<B: Backend> Projection<B> {
    fn apply(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        self.w
            .clone()
            .matmul(relu(self.norm.apply(x.transpose())).transpose())
    }
}
struct Cam<B: Backend> {
    bottleneck: Projection<B>,
    norm: Norm<B>,
    local: Tensor<B, 3>,
    dilation: usize,
    down: Tensor<B, 2>,
    down_bias: Tensor<B, 2>,
    up: Tensor<B, 2>,
    up_bias: Tensor<B, 2>,
}

// Keep the last, partial segment's true divisor. Apply the attention MLP
// once per segment before broadcasting its mask over the local responses.
fn segments<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    let [c, t] = x.dims();
    let full = t / 100;
    if full == 0 {
        return x.mean_dim(1);
    }
    let means = x
        .clone()
        .slice([0..c, 0..full * 100])
        .reshape([c, full, 100])
        .mean_dim(2)
        .reshape([c, full]);
    if full * 100 == t {
        means
    } else {
        Tensor::cat(vec![means, x.slice([0..c, full * 100..t]).mean_dim(1)], 1)
    }
}

impl<B: Backend> Cam<B> {
    fn apply(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let h = relu(
            self.norm
                .apply(self.bottleneck.apply(x.clone()).transpose()),
        )
        .transpose();
        let [c, t] = h.dims();
        let context = h.clone().mean_dim(1) + segments(h.clone());
        let z = relu(self.down.clone().matmul(context) + self.down_bias.clone());
        let mask = sigmoid(self.up.clone().matmul(z) + self.up_bias.clone())
            .unsqueeze_dim::<3>(2)
            .repeat_dim(2, 100)
            .reshape([32, t.div_ceil(100) * 100])
            .slice([0..32, 0..t]);
        let y = conv1d(
            h.reshape([1, c, t]),
            self.local.clone(),
            None,
            ConvOptions::new([1], [self.dilation], [self.dilation], 1),
        )
        .reshape([32, t]);
        Tensor::cat(vec![x, y * mask], 0)
    }
}

/// Frozen segment-level encoder. Pass named PyTorch-layout values to load.
pub struct CampPlus<B: Backend> {
    fbank: Fbank<B>,
    first: Conv<B>,
    residuals: Vec<Residual<B>>,
    last: Conv<B>,
    tdnn: Tensor<B, 3>,
    tdnn_norm: Norm<B>,
    blocks: Vec<(Vec<Cam<B>>, Projection<B>)>,
    out_norm: Norm<B>,
    dense: Tensor<B, 2>,
    final_norm: Norm<B>,
}

impl<B: Backend> CampPlus<B> {
    /// The callback receives the checkpoint name and exact expected shape.
    /// With the import feature, formats::pickle::extract_tensors reads the original ZIP.
    pub fn load(
        device: &B::Device,
        mut read: impl FnMut(&str, &[usize]) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        let mut w = Weights::<B, _> {
            device,
            read: &mut read,
        };
        let first = w.conv("head.conv1", "head.bn1", 1, 3, 1)?;
        let mut residuals = Vec::new();
        for stage in 1..=2 {
            for i in 0..2 {
                let p = format!("head.layer{stage}.{i}");
                residuals.push(Residual {
                    first: w.conv(
                        &format!("{p}.conv1"),
                        &format!("{p}.bn1"),
                        32,
                        3,
                        if i == 0 { 2 } else { 1 },
                    )?,
                    second: w.conv(&format!("{p}.conv2"), &format!("{p}.bn2"), 32, 3, 1)?,
                    skip: if i == 0 {
                        Some(w.conv(
                            &format!("{p}.shortcut.0"),
                            &format!("{p}.shortcut.1"),
                            32,
                            1,
                            2,
                        )?)
                    } else {
                        None
                    },
                });
            }
        }
        let last = w.conv("head.conv2", "head.bn2", 32, 3, 2)?;
        let tdnn = w.tensor("xvector.tdnn.linear.weight", [128, 320, 5])?;
        let tdnn_norm = w.norm("xvector.tdnn.nonlinear.batchnorm", 128, true)?;
        let mut blocks = Vec::new();
        let mut c = 128;
        for (stage, count, dilation) in [(1, 12, 1), (2, 24, 2), (3, 16, 2)] {
            let mut layers = Vec::new();
            for i in 1..=count {
                let p = format!("xvector.block{stage}.tdnnd{i}");
                let q = format!("{p}.cam_layer");
                layers.push(Cam {
                    bottleneck: w.projection(
                        &format!("{p}.nonlinear1"),
                        &format!("{p}.linear1"),
                        c,
                        128,
                    )?,
                    norm: w.norm(&format!("{p}.nonlinear2.batchnorm"), 128, true)?,
                    local: w.tensor(&format!("{q}.linear_local.weight"), [32, 128, 3])?,
                    dilation,
                    down: w
                        .tensor(&format!("{q}.linear1.weight"), [64, 128, 1])?
                        .reshape([64, 128]),
                    down_bias: w
                        .tensor(&format!("{q}.linear1.bias"), [64])?
                        .reshape([64, 1]),
                    up: w
                        .tensor(&format!("{q}.linear2.weight"), [32, 64, 1])?
                        .reshape([32, 64]),
                    up_bias: w
                        .tensor(&format!("{q}.linear2.bias"), [32])?
                        .reshape([32, 1]),
                });
                c += 32;
            }
            let p = format!("xvector.transit{stage}");
            blocks.push((
                layers,
                w.projection(&format!("{p}.nonlinear"), &format!("{p}.linear"), c, c / 2)?,
            ));
            c /= 2;
        }
        // Pool *after* the last activation, then project the concatenated statistics.
        let out_norm = w.norm("xvector.out_nonlinear.batchnorm", c, true)?;
        let dense = w
            .tensor("xvector.dense.linear.weight", [192, 2 * c, 1])?
            .reshape([192, 2 * c]);
        let final_norm = w.norm("xvector.dense.nonlinear.batchnorm", 192, false)?;
        Ok(Self {
            fbank: Fbank::new(device),
            first,
            residuals,
            last,
            tdnn,
            tdnn_norm,
            blocks,
            out_norm,
            dense,
            final_norm,
        })
    }

    /// Run the CAM++ front-end + D-TDNN backbone once and return pre-pooling
    /// frame features `[512, t]` at 50 Hz (`20 ms` / `320` samples per frame).
    pub fn encode_frame_features(&self, pcm: Tensor<B, 1>) -> Result<Tensor<B, 2>> {
        ensure!(pcm.dims()[0] >= 720, "CAM++ needs at least 720 samples");
        let mut x = relu(self.first.apply(self.fbank.forward(pcm)));
        for r in &self.residuals {
            let y = r.second.apply(relu(r.first.apply(x.clone())));
            x = relu(
                y + match &r.skip {
                    Some(s) => s.apply(x),
                    None => x,
                },
            );
        }
        let t = x.dims()[3];
        let x = relu(self.last.apply(x)).reshape([1, 320, t]);
        let y = conv1d(
            x,
            self.tdnn.clone(),
            None,
            ConvOptions::new([2], [2], [1], 1),
        );
        let t = y.dims()[2];
        let mut h = relu(self.tdnn_norm.apply(y)).reshape([128, t]);
        for (layers, transit) in &self.blocks {
            for layer in layers {
                h = layer.apply(h);
            }
            h = transit.apply(h);
        }
        Ok(relu(self.out_norm.apply(h.transpose())).transpose())
    }

    /// Pool one or more `[start, end)` frame slices from `[512, t]` backbone
    /// features into unit-norm embeddings using a single batched projection.
    pub fn pool_frame_windows(
        &self,
        h: &Tensor<B, 2>,
        windows: &[(usize, usize)],
    ) -> Result<Vec<diarize::Embedding>> {
        ensure!(
            !windows.is_empty(),
            "pool_frame_windows requires at least one window"
        );
        let [c, t] = h.dims();
        let mut cols = Vec::with_capacity(windows.len());
        for &(start, end) in windows {
            ensure!(
                start + 2 <= end && end <= t,
                "invalid CAM++ frame window [{start}..{end}) for t={t}"
            );
            let slice = h.clone().slice([0..c, start..end]);
            let len = end - start;
            let mean = slice.clone().mean_dim(1);
            let std =
                ((slice - mean.clone()).powf_scalar(2.).sum_dim(1) / ((len - 1) as f32)).sqrt();
            cols.push(Tensor::cat(vec![mean, std], 0));
        }
        let stats = Tensor::cat(cols, 1);
        let y = self.dense.clone().matmul(stats);
        let e = self.final_norm.apply(y.transpose());
        let norms = e
            .clone()
            .powf_scalar(2.)
            .sum_dim(1)
            .sqrt()
            .clamp_min(1e-12);
        let normed = e / norms;
        let data = normed.into_data();
        let slice = data
            .as_slice::<f32>()
            .map_err(|err| anyhow!("read CAM++ batched embeddings as f32: {err:?}"))?;
        let mut out = Vec::with_capacity(windows.len());
        for row in slice.chunks_exact(192) {
            out.push(diarize::Embedding::new(row)?);
        }
        Ok(out)
    }

    /// One unpadded utterance of normalized 16 kHz mono PCM. Three complete
    /// frames are required so the stride-two output has a sample variance.
    pub fn encode(&self, pcm: Tensor<B, 1>) -> Result<Tensor<B, 1>> {
        let h = self.encode_frame_features(pcm)?;
        let [_, t] = h.dims();
        let mean = h.clone().mean_dim(1);
        let std = ((h - mean.clone()).powf_scalar(2.).sum_dim(1) / ((t - 1) as f32)).sqrt();
        let y = self.dense.clone().matmul(Tensor::cat(vec![mean, std], 0));
        let e = self.final_norm.apply(y.transpose()).reshape([192]);
        Ok(e.clone() / e.powf_scalar(2.).sum().sqrt().clamp_min(1e-12))
    }

    /// Encode normalized 16 kHz mono PCM on the model's device into a unit-norm [`diarize::Embedding`].
    pub fn encode_pcm(&self, pcm: &[f32]) -> Result<diarize::Embedding> {
        ensure!(pcm.len() >= 720, "CAM++ needs at least 720 samples");
        let device = self.dense.device();
        let tensor = Tensor::<B, 1>::from_floats(pcm, &device);
        let out = self.encode(tensor)?;
        let data = out.into_data();
        let slice = data
            .as_slice::<f32>()
            .map_err(|e| anyhow!("read CAM++ embedding as f32: {e:?}"))?;
        diarize::Embedding::new(slice)
    }

    /// Extract sliding-window embeddings `(start_s, end_s, embedding)` over
    /// 16 kHz PCM in a single backbone pass via [`Self::encode_frame_features`]
    /// + [`Self::pool_frame_windows`].
    pub fn encode_sliding_windows_single_pass(
        &self,
        pcm: &[f32],
        win_s: f32,
        hop_s: f32,
    ) -> Result<Vec<(f64, f64, diarize::Embedding)>> {
        ensure!(pcm.len() >= 720, "CAM++ needs at least 720 samples");
        ensure!(
            win_s.is_finite() && win_s >= 0.06 && hop_s.is_finite() && hop_s > 0.0,
            "invalid sliding window ({win_s}, {hop_s})"
        );
        let device = self.dense.device();
        let tensor = Tensor::<B, 1>::from_floats(pcm, &device);
        let h = self.encode_frame_features(tensor)?;
        let [_, t] = h.dims();
        let dur_s = pcm.len() as f64 / 16_000.0;
        let win_f = ((win_s as f64 * t as f64 / dur_s).round() as usize).clamp(2, t);
        let hop_f = ((hop_s as f64 * t as f64 / dur_s).round() as usize).max(1);
        let mut frame_windows = Vec::new();
        let mut start = 0usize;
        while start + win_f <= t {
            frame_windows.push((start, start + win_f));
            start += hop_f;
        }
        if frame_windows.is_empty() {
            frame_windows.push((0, t));
        } else if frame_windows.last().unwrap().1 < t && t >= win_f {
            let last_start = t - win_f;
            if frame_windows.last().unwrap().0 < last_start {
                frame_windows.push((last_start, t));
            }
        }
        let embs = self.pool_frame_windows(&h, &frame_windows)?;
        Ok(frame_windows
            .into_iter()
            .zip(embs)
            .map(|((f0, f1), e)| {
                (
                    f0 as f64 * dur_s / t as f64,
                    f1 as f64 * dur_s / t as f64,
                    e,
                )
            })
            .collect())
    }

    /// Split a VAD-segmented 16 kHz mono utterance into speaker-homogeneous
    /// sub-turns using a single backbone pass for change-point discovery and
    /// clean per-sub-turn [`Self::encode_pcm`] for merge-back verification.
    ///
    /// Utterances shorter than `2 * cfg.min_turn_s`, or without a cosine dip
    /// below `cfg.split_threshold`, return a single full-span [`diarize::SplitTurn`]
    /// with zero extra backbone passes. Intended strictly downstream of a
    /// speech-activity segmenter (internal multi-hundred-millisecond silences
    /// in unsegmented recordings can create spurious low-cosine dips).
    pub fn split_turns(
        &self,
        pcm_16k: &[f32],
        cfg: diarize::TurnSplitConfig,
    ) -> Result<Vec<diarize::SplitTurn>> {
        cfg.validate()?;
        ensure!(pcm_16k.len() >= 720, "CAM++ needs at least 720 samples");
        let dur_s = pcm_16k.len() as f64 / 16_000.0;
        if dur_s < 2.0 * cfg.min_turn_s as f64 {
            let embedding = self.encode_pcm(pcm_16k)?;
            return Ok(vec![diarize::SplitTurn {
                start_sample: 0,
                end_sample: pcm_16k.len(),
                embedding,
            }]);
        }
        let device = self.dense.device();
        let tensor = Tensor::<B, 1>::from_floats(pcm_16k, &device);
        let h = self.encode_frame_features(tensor)?;
        let [_, t] = h.dims();
        let win_f = ((cfg.win_s as f64 * t as f64 / dur_s).round() as usize).clamp(2, t);
        let hop_f = ((cfg.hop_s as f64 * t as f64 / dur_s).round() as usize).max(1);
        let mut frame_windows = Vec::new();
        let mut start = 0usize;
        while start + win_f <= t {
            frame_windows.push((start, start + win_f));
            start += hop_f;
        }
        if frame_windows.is_empty() {
            frame_windows.push((0, t));
        } else if frame_windows.last().unwrap().1 < t && t >= win_f {
            let last_start = t - win_f;
            if frame_windows.last().unwrap().0 < last_start {
                frame_windows.push((last_start, t));
            }
        }
        let embs = self.pool_frame_windows(&h, &frame_windows)?;
        let windows: Vec<_> = frame_windows
            .into_iter()
            .zip(embs)
            .map(|((f0, f1), e)| {
                (
                    f0 as f64 * dur_s / t as f64,
                    f1 as f64 * dur_s / t as f64,
                    e,
                )
            })
            .collect();

        let cuts_s = diarize::propose_turn_cuts(&windows, dur_s, cfg)?;
        if cuts_s.is_empty() {
            let embedding = self.pool_frame_windows(&h, &[(0, t)])?.pop().unwrap();
            return Ok(vec![diarize::SplitTurn {
                start_sample: 0,
                end_sample: pcm_16k.len(),
                embedding,
            }]);
        }
        let cuts_samples =
            diarize::snap_cuts_to_energy_troughs(pcm_16k, &cuts_s, cfg.min_turn_s, cfg.snap_ms);
        diarize::merge_similar_adjacent_turns(
            pcm_16k.len(),
            &cuts_samples,
            cfg.merge_threshold,
            |s, e| self.encode_pcm(&pcm_16k[s..e]),
        )
    }
}

struct Weights<'a, B: Backend, F> {
    device: &'a B::Device,
    read: F,
}
impl<B: Backend, F: FnMut(&str, &[usize]) -> Result<Vec<f32>>> Weights<'_, B, F> {
    fn tensor<const D: usize>(&mut self, key: &str, dims: [usize; D]) -> Result<Tensor<B, D>> {
        let v = (self.read)(key, &dims)?;
        ensure!(
            v.len() == dims.iter().product::<usize>() && v.iter().all(|x| x.is_finite()),
            "invalid tensor {key}"
        );
        Ok(Tensor::<B, 1>::from_floats(v.as_slice(), self.device).reshape(dims))
    }
    fn norm(&mut self, p: &str, c: usize, affine: bool) -> Result<Norm<B>> {
        let mean = self.tensor(&format!("{p}.running_mean"), [c])?;
        let var = self.tensor(&format!("{p}.running_var"), [c])?;
        let mut scale = (var + 1e-5).sqrt().recip();
        let mut shift = Tensor::zeros([c], self.device);
        if affine {
            scale = scale * self.tensor(&format!("{p}.weight"), [c])?;
            shift = self.tensor(&format!("{p}.bias"), [c])?;
        }
        Ok(Norm {
            shift: shift - mean * scale.clone(),
            scale,
        })
    }
    fn conv(&mut self, p: &str, bn: &str, c: usize, k: usize, stride: usize) -> Result<Conv<B>> {
        Ok(Conv {
            w: self.tensor(&format!("{p}.weight"), [32, c, k, k])?,
            norm: self.norm(bn, 32, true)?,
            stride,
        })
    }
    fn projection(&mut self, p: &str, q: &str, c: usize, out: usize) -> Result<Projection<B>> {
        Ok(Projection {
            norm: self.norm(&format!("{p}.batchnorm"), c, true)?,
            w: self
                .tensor(&format!("{q}.weight"), [out, c, 1])?
                .reshape([out, c]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;

    #[test]
    fn partial_segment_uses_only_present_frames() {
        let mut values = vec![2f32; 201];
        values[100..200].fill(3.);
        values[200] = 5.;
        let t = Tensor::<NdArray<f32>, 1>::from_floats(values.as_slice(), &Default::default());
        let y = segments(t.reshape([1, 201]));
        assert_eq!(y.into_data().as_slice::<f32>().unwrap(), &[2., 3., 5.]);
    }

    #[test]
    fn rejects_missing_or_malformed_weights() {
        let device = Default::default();
        for v in [vec![], vec![f32::NAN; 288]] {
            assert!(CampPlus::<NdArray<f32>>::load(&device, |_, _| Ok(v.clone())).is_err());
        }
    }

    #[test]
    fn segment_embedding_is_finite_repeatable_and_unit_length() -> Result<()> {
        let device = Default::default();
        // Nonconstant inputs and deterministic synthetic kernels, no checkpoint needed.
        let mut rng = 7u32;
        let model = CampPlus::<NdArray<f32>>::load(&device, |name, dims| {
            let n = dims.iter().product::<usize>();
            if dims.len() == 1 {
                return Ok(vec![
                    if name.ends_with("weight") || name.ends_with("running_var") {
                        1.
                    } else {
                        0.
                    };
                    n
                ]);
            }
            let scale = 2.0 / (n as f32 / dims[0] as f32).sqrt();
            Ok((0..n)
                .map(|_| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    (rng as f32 / u32::MAX as f32 - 0.5) * scale
                })
                .collect())
        })?;
        assert!(model.encode(Tensor::zeros([719], &device)).is_err());
        let x: Vec<_> = (0..1680)
            .map(|i| (i as f32 * 0.0001 * i as f32).sin())
            .collect();
        let pcm = Tensor::from_floats(x.as_slice(), &device);
        let a = model.encode(pcm.clone())?;
        assert_eq!(a.dims(), [192]);
        let a = a.into_data();
        let e = a.as_slice::<f32>()?;
        assert_eq!(e, model.encode(pcm)?.into_data().as_slice::<f32>()?);
        assert!(e.iter().all(|v| v.is_finite()));
        assert!((e.iter().map(|x| x * x).sum::<f32>() - 1.).abs() < 1e-4);
        let emb = model.encode_pcm(&x)?;
        assert_eq!(emb.as_array().len(), 192);
        for (a, b) in e.iter().zip(emb.as_array().iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        let mut diar = diarize::SpeakerEmbedDiarizer::new(0.63)?;
        let assigned = diar.assign(&emb, None)?;
        let diarize::Speaker::Guest(gid) = assigned.speaker else {
            anyhow::bail!("expected guest assignment");
        };
        assert!(diar.guest_center(gid).is_some());
        assert!(diar.retire_guest(gid));
        assert!(diar.guest_center(gid).is_none());
        assert!(!diar.retire_guest(gid));
        Ok(())
    }

    #[test]
    fn batched_frame_window_pooling_matches_single_encode() -> Result<()> {
        let device = Default::default();
        let mut rng = 17u32;
        let model = CampPlus::<NdArray<f32>>::load(&device, |name, dims| {
            let n = dims.iter().product::<usize>();
            if dims.len() == 1 {
                return Ok(vec![
                    if name.ends_with("weight") || name.ends_with("running_var") {
                        1.
                    } else {
                        0.
                    };
                    n
                ]);
            }
            let scale = 2.0 / (n as f32 / dims[0] as f32).sqrt();
            Ok((0..n)
                .map(|_| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    (rng as f32 / u32::MAX as f32 - 0.5) * scale
                })
                .collect())
        })?;
        let x: Vec<f32> = (0..16_000)
            .map(|i| (i as f32 * 0.013).sin() + 0.3 * (i as f32 * 0.041).cos())
            .collect();
        let full = model.encode_pcm(&x)?;
        let h = model.encode_frame_features(Tensor::from_floats(x.as_slice(), &device))?;
        let [_, t] = h.dims();
        let mid = t / 2;
        let batched = model.pool_frame_windows(&h, &[(0, t), (0, mid), (mid, t)])?;
        assert_eq!(batched.len(), 3);
        let max_full_diff = full
            .as_array()
            .iter()
            .zip(batched[0].as_array())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_full_diff < 1e-5, "full diff {max_full_diff}");

        let left_only = model.pool_frame_windows(&h, &[(0, mid)])?;
        let right_only = model.pool_frame_windows(&h, &[(mid, t)])?;
        for (got, want) in [(&batched[1], &left_only[0]), (&batched[2], &right_only[0])] {
            let diff = got
                .as_array()
                .iter()
                .zip(want.as_array())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-5, "slice diff {diff}");
        }
        Ok(())
    }

    #[test]
    fn split_turns_returns_single_span_on_short_pcm() -> Result<()> {
        let device = Default::default();
        let mut rng = 29u32;
        let model = CampPlus::<NdArray<f32>>::load(&device, |name, dims| {
            let n = dims.iter().product::<usize>();
            if dims.len() == 1 {
                return Ok(vec![
                    if name.ends_with("weight") || name.ends_with("running_var") {
                        1.
                    } else {
                        0.
                    };
                    n
                ]);
            }
            let scale = 2.0 / (n as f32 / dims[0] as f32).sqrt();
            Ok((0..n)
                .map(|_| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    (rng as f32 / u32::MAX as f32 - 0.5) * scale
                })
                .collect())
        })?;
        let x: Vec<f32> = (0..16_000)
            .map(|i| (i as f32 * 0.017).sin())
            .collect();
        let direct = model.encode_pcm(&x)?;
        let turns = model.split_turns(&x, diarize::TurnSplitConfig::default())?;
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].start_sample, 0);
        assert_eq!(turns[0].end_sample, x.len());
        let diff = direct
            .as_array()
            .iter()
            .zip(turns[0].embedding.as_array())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-6, "short split_turns diff {diff}");
        Ok(())
    }
}
