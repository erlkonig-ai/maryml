//! Silero VAD v5, native Burn inference from typed TribleSpace tensor leaves.
//!
//! The 16 kHz streaming path is fixed by the pinned upstream ONNX graph:
//! 64 samples of carried context plus a 512-sample chunk, reflect-padded by
//! 64 samples on both sides, a learned 256-point STFT basis, four Conv1d+ReLU
//! blocks, one 128-wide LSTM cell, and a 1x1 projection with sigmoid. Runtime
//! inference has no ONNX dependency.

use anyhow::{Context, Result, ensure};
use burn::tensor::{
    Tensor, TensorData,
    activation::{relu, sigmoid, tanh},
    backend::Backend,
    module::conv1d,
    ops::ConvOptions,
};
use std::collections::BTreeMap;
use triblespace::prelude::*;

pub const SILERO_VAD_SOURCE: &str = "snakers4/silero-vad-v5-16k";
pub const SAMPLE_RATE: usize = 16_000;
pub const CHUNK_SAMPLES: usize = 512;
pub const CONTEXT_SAMPLES: usize = 64;
pub const STATE_SIZE: usize = 128;
const STFT_BINS: usize = 129;

const STFT: &str = "16k/stft.forward_basis_buffer";
const C0_W: &str = "16k/encoder.0.reparam_conv.weight";
const C0_B: &str = "16k/encoder.0.reparam_conv.bias";
const C1_W: &str = "16k/encoder.1.reparam_conv.weight";
const C1_B: &str = "16k/encoder.1.reparam_conv.bias";
const C2_W: &str = "16k/encoder.2.reparam_conv.weight";
const C2_B: &str = "16k/encoder.2.reparam_conv.bias";
const C3_W: &str = "16k/encoder.3.reparam_conv.weight";
const C3_B: &str = "16k/encoder.3.reparam_conv.bias";
const LSTM_IH: &str = "16k/decoder.rnn.weight_ih";
const LSTM_HH: &str = "16k/decoder.rnn.weight_hh";
const LSTM_BI: &str = "16k/decoder.rnn.bias_ih";
const LSTM_BH: &str = "16k/decoder.rnn.bias_hh";
const OUT_W: &str = "16k/decoder.decoder.2.weight";
const OUT_B: &str = "16k/decoder.decoder.2.bias";

const WEIGHT_SPECS: &[(&str, &[usize])] = &[
    (STFT, &[258, 1, 256]),
    (C0_W, &[128, 129, 3]),
    (C0_B, &[128]),
    (C1_W, &[64, 128, 3]),
    (C1_B, &[64]),
    (C2_W, &[64, 64, 3]),
    (C2_B, &[64]),
    (C3_W, &[128, 64, 3]),
    (C3_B, &[128]),
    (LSTM_IH, &[512, 128]),
    (LSTM_HH, &[512, 128]),
    (LSTM_BI, &[512]),
    (LSTM_BH, &[512]),
    (OUT_W, &[1, 128, 1]),
    (OUT_B, &[1]),
];

/// Host-side F32 weights, named exactly as the pinned ONNX graph names them.
#[derive(Clone, Debug)]
pub struct SileroVadWeights {
    tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)>,
}

impl SileroVadWeights {
    pub fn new(tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)>) -> Result<Self> {
        let weights = Self { tensors };
        weights.validate()?;
        Ok(weights)
    }

    pub fn tensors(&self) -> &BTreeMap<String, (Vec<f32>, Vec<usize>)> {
        &self.tensors
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.tensors.len() == WEIGHT_SPECS.len(),
            "Silero 16 kHz graph has {} tensors, expected {}",
            self.tensors.len(),
            WEIGHT_SPECS.len()
        );
        for &(name, shape) in WEIGHT_SPECS {
            let (values, actual) = self
                .tensors
                .get(name)
                .with_context(|| format!("missing Silero tensor {name}"))?;
            ensure!(
                actual == shape,
                "Silero tensor {name} has shape {actual:?}, expected {shape:?}"
            );
            ensure!(
                values.len() == shape.iter().product::<usize>(),
                "Silero tensor {name} payload length {} does not match {shape:?}",
                values.len()
            );
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "nonfinite Silero tensor {name}"
            );
        }
        Ok(())
    }

    /// Store the exact 15 F32 leaves below one native model root.
    pub fn store_in_pile(&self, blobs: &mut impl BlobStorePut) -> Result<Fragment> {
        use crate::format::attrs;
        use blobencodings::UTF8String;

        self.validate()?;
        let mut members = Vec::with_capacity(WEIGHT_SPECS.len());
        let mut facts = Fragment::empty();
        for &(name, shape) in WEIGHT_SPECS {
            let (values, _) = &self.tensors[name];
            let dims: Vec<u64> = shape.iter().map(|&v| v as u64).collect();
            let leaf = crate::leaf::put_leaf(
                blobs,
                crate::leaf::Elem::F32,
                &dims,
                anybytes::Bytes::from_source(values.clone()),
                name,
            )?;
            let weight = leaf.root().context("missing Silero leaf root")?;
            facts += leaf;
            let kind = blobs.put::<UTF8String, _>(
                if shape.len() == 1 {
                    "vector"
                } else if shape.len() == 2 {
                    "matrix"
                } else {
                    "conv"
                }
                .to_owned(),
            )?;
            let path = blobs.put::<UTF8String, _>(name.to_owned())?;
            let member = entity! { _ @ attrs::kind: kind, attrs::safetensor_path: path, attrs::weight: weight };
            members.push(member.root().context("missing Silero member root")?);
            facts += member;
        }
        crate::ingest::build_model_root(
            blobs,
            SILERO_VAD_SOURCE,
            "F32",
            members,
            facts,
            &["silero_vad.onnx@446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4 sha256:f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31".into()],
        )
        .map_err(|e| anyhow::anyhow!("{e}"))
    }
}

struct Conv<B: Backend> {
    weight: Tensor<B, 3>,
    bias: Tensor<B, 1>,
    stride: usize,
}

impl<B: Backend> Conv<B> {
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        relu(conv1d(
            x,
            self.weight.clone(),
            Some(self.bias.clone()),
            ConvOptions::new([self.stride], [1], [1], 1),
        ))
    }
}

/// Device-resident native Silero VAD v5 16 kHz graph.
pub struct SileroVad<B: Backend> {
    stft: Tensor<B, 3>,
    encoder: [Conv<B>; 4],
    lstm_ih: Tensor<B, 2>,
    lstm_hh: Tensor<B, 2>,
    lstm_bi: Tensor<B, 2>,
    lstm_bh: Tensor<B, 2>,
    output_weight: Tensor<B, 3>,
    output_bias: Tensor<B, 1>,
}

/// Streaming state: the PyTorch LSTM `(h, c)` plus the preceding 64 PCM samples.
pub struct SileroVadState<B: Backend> {
    h: Tensor<B, 2>,
    c: Tensor<B, 2>,
    context: [f32; CONTEXT_SAMPLES],
}

impl<B: Backend> SileroVadState<B> {
    pub fn reset(&mut self) {
        let device = self.h.device();
        self.h = Tensor::zeros([1, STATE_SIZE], &device);
        self.c = Tensor::zeros([1, STATE_SIZE], &device);
        self.context.fill(0.0);
    }
}

impl<B: Backend> SileroVad<B> {
    pub fn from_pile(device: &B::Device, path: &std::path::Path) -> Result<Self> {
        let source = crate::persist::read_model_pile_read_only(path)?;
        let root = crate::selection::select_model_root(
            &source.facts,
            &source.store,
            crate::selection::ModelSelector::Only,
        )?;
        Self::from_graph(device, &source.facts, &source.store, root)
    }

    pub fn from_graph(
        device: &B::Device,
        facts: &TribleSet,
        blobs: &impl BlobStoreGet,
        root: Id,
    ) -> Result<Self> {
        let mut leaves = crate::selection::index_keymap_for_root(facts, blobs, root)?;
        let mut tensors = BTreeMap::new();
        for &(name, shape) in WEIGHT_SPECS {
            let leaf = leaves
                .remove(name)
                .with_context(|| format!("missing Silero tensor {name}"))?;
            ensure!(
                leaf.elem() == crate::leaf::Elem::F32 && leaf.shape() == shape,
                "unexpected Silero tensor {name}: {:?} {:?}, expected F32 {shape:?}",
                leaf.elem(),
                leaf.dims()
            );
            tensors.insert(name.to_owned(), (leaf.to_f32(), shape.to_vec()));
        }
        Self::from_weights(device, &SileroVadWeights::new(tensors)?)
    }

    pub fn from_weights(device: &B::Device, weights: &SileroVadWeights) -> Result<Self> {
        weights.validate()?;
        let tensor1 = |name: &str, n: usize| {
            Tensor::from_data(
                TensorData::new(weights.tensors[name].0.clone(), [n]),
                device,
            )
        };
        let tensor2 = |name: &str, a: usize, b: usize| {
            Tensor::from_data(
                TensorData::new(weights.tensors[name].0.clone(), [a, b]),
                device,
            )
        };
        let tensor3 = |name: &str, a: usize, b: usize, c: usize| {
            Tensor::from_data(
                TensorData::new(weights.tensors[name].0.clone(), [a, b, c]),
                device,
            )
        };
        Ok(Self {
            stft: tensor3(STFT, 258, 1, 256),
            encoder: [
                Conv {
                    weight: tensor3(C0_W, 128, 129, 3),
                    bias: tensor1(C0_B, 128),
                    stride: 1,
                },
                Conv {
                    weight: tensor3(C1_W, 64, 128, 3),
                    bias: tensor1(C1_B, 64),
                    stride: 2,
                },
                Conv {
                    weight: tensor3(C2_W, 64, 64, 3),
                    bias: tensor1(C2_B, 64),
                    stride: 2,
                },
                Conv {
                    weight: tensor3(C3_W, 128, 64, 3),
                    bias: tensor1(C3_B, 128),
                    stride: 1,
                },
            ],
            lstm_ih: tensor2(LSTM_IH, 512, 128),
            lstm_hh: tensor2(LSTM_HH, 512, 128),
            lstm_bi: tensor1(LSTM_BI, 512).reshape([1, 512]),
            lstm_bh: tensor1(LSTM_BH, 512).reshape([1, 512]),
            output_weight: tensor3(OUT_W, 1, 128, 1),
            output_bias: tensor1(OUT_B, 1),
        })
    }

    pub fn state(&self) -> SileroVadState<B> {
        let device = self.stft.device();
        SileroVadState {
            h: Tensor::zeros([1, STATE_SIZE], &device),
            c: Tensor::zeros([1, STATE_SIZE], &device),
            context: [0.0; CONTEXT_SAMPLES],
        }
    }

    pub fn reset(&self, state: &mut SileroVadState<B>) {
        state.reset();
    }

    /// Consume exactly one 32 ms / 512-sample chunk and return speech probability.
    pub fn step_512(&self, state: &mut SileroVadState<B>, chunk_16k: &[f32]) -> Result<f32> {
        ensure!(
            chunk_16k.len() == CHUNK_SAMPLES,
            "Silero VAD requires exactly {CHUNK_SAMPLES} samples, got {}",
            chunk_16k.len()
        );
        ensure!(
            chunk_16k.iter().all(|v| v.is_finite()),
            "Silero VAD input contains nonfinite PCM"
        );

        let mut framed = Vec::with_capacity(CONTEXT_SAMPLES + CHUNK_SAMPLES);
        framed.extend_from_slice(&state.context);
        framed.extend_from_slice(chunk_16k);
        state
            .context
            .copy_from_slice(&chunk_16k[CHUNK_SAMPLES - CONTEXT_SAMPLES..]);
        let framed = reflect_pad_host(&framed, CONTEXT_SAMPLES);
        let device = self.stft.device();
        let input =
            Tensor::<B, 1>::from_floats(framed.as_slice(), &device).reshape([1, 1, framed.len()]);
        let spectrum = conv1d(
            input,
            self.stft.clone(),
            None,
            ConvOptions::new([128], [0], [1], 1),
        );
        let real = spectrum.clone().narrow(1, 0, STFT_BINS);
        let imag = spectrum.narrow(1, STFT_BINS, STFT_BINS);
        let mut x = (real.clone().powf_scalar(2.0) + imag.powf_scalar(2.0)).sqrt();
        for layer in &self.encoder {
            x = layer.forward(x);
        }
        let x = x.reshape([1, STATE_SIZE]);
        let gates = x.matmul(self.lstm_ih.clone().transpose())
            + self.lstm_bi.clone()
            + state.h.clone().matmul(self.lstm_hh.clone().transpose())
            + self.lstm_bh.clone();
        let i = sigmoid(gates.clone().narrow(1, 0, STATE_SIZE));
        let f = sigmoid(gates.clone().narrow(1, STATE_SIZE, STATE_SIZE));
        let g = tanh(gates.clone().narrow(1, 2 * STATE_SIZE, STATE_SIZE));
        let o = sigmoid(gates.narrow(1, 3 * STATE_SIZE, STATE_SIZE));
        let c = f * state.c.clone() + i * g;
        let h = o * tanh(c.clone());
        state.h = h.clone();
        state.c = c;

        let probability = sigmoid(conv1d(
            relu(h).reshape([1, STATE_SIZE, 1]),
            self.output_weight.clone(),
            Some(self.output_bias.clone()),
            ConvOptions::new([1], [0], [1], 1),
        ));
        let values = probability.into_data().to_vec::<f32>()?;
        Ok(values[0])
    }
}

fn reflect_pad_host(samples: &[f32], pad: usize) -> Vec<f32> {
    debug_assert!(samples.len() > pad);
    let mut out = Vec::with_capacity(samples.len() + 2 * pad);
    out.extend((1..=pad).rev().map(|i| samples[i]));
    out.extend_from_slice(samples);
    out.extend((0..pad).map(|i| samples[samples.len() - 2 - i]));
    out
}

/// Frozen operating point for the streaming hysteresis segmenter.
#[derive(Clone, Copy, Debug)]
pub struct SileroSegmenterConfig {
    pub prob_on: f32,
    pub prob_off: f32,
    pub min_speech_ms: u32,
    pub min_silence_ms: u32,
    pub speech_pad_ms: u32,
    pub max_speech_ms: u32,
}

impl Default for SileroSegmenterConfig {
    fn default() -> Self {
        Self {
            prob_on: 0.5,
            prob_off: 0.35,
            min_speech_ms: 250,
            min_silence_ms: 100,
            speech_pad_ms: 30,
            max_speech_ms: 28_000,
        }
    }
}

impl SileroSegmenterConfig {
    pub fn validate(self) -> Result<Self> {
        ensure!(
            (0.0..=1.0).contains(&self.prob_off),
            "prob_off outside [0,1]"
        );
        ensure!((0.0..=1.0).contains(&self.prob_on), "prob_on outside [0,1]");
        ensure!(
            self.prob_off < self.prob_on,
            "prob_off must be below prob_on"
        );
        ensure!(self.min_speech_ms > 0, "min_speech_ms must be positive");
        ensure!(self.min_silence_ms > 0, "min_silence_ms must be positive");
        ensure!(
            self.max_speech_ms >= self.min_speech_ms,
            "max_speech_ms below min_speech_ms"
        );
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SileroSegment {
    pub start_sample: u64,
    pub end_sample: u64,
    /// True only when the hard maximum duration, rather than silence, ended it.
    pub forced_split: bool,
}

/// Online probability-to-segment hysteresis. One `step` corresponds to 512 samples.
pub struct SileroSegmenter {
    config: SileroSegmenterConfig,
    chunk: u64,
    active_start: Option<u64>,
    silence_start: Option<u64>,
}

impl SileroSegmenter {
    pub fn new(config: SileroSegmenterConfig) -> Result<Self> {
        Ok(Self {
            config: config.validate()?,
            chunk: 0,
            active_start: None,
            silence_start: None,
        })
    }

    pub fn reset(&mut self) {
        self.chunk = 0;
        self.active_start = None;
        self.silence_start = None;
    }

    pub fn config(&self) -> SileroSegmenterConfig {
        self.config
    }

    pub fn step(&mut self, probability: f32) -> Result<Option<SileroSegment>> {
        ensure!(
            probability.is_finite() && (0.0..=1.0).contains(&probability),
            "invalid Silero probability {probability}"
        );
        let now = self.chunk;
        self.chunk += 1;
        if self.active_start.is_none() {
            if probability >= self.config.prob_on {
                self.active_start = Some(now);
            }
            return Ok(None);
        }

        if probability < self.config.prob_off {
            let silence = *self.silence_start.get_or_insert(now);
            if self.chunk - silence >= chunks_for_ms(self.config.min_silence_ms) {
                return Ok(self.close(silence, false));
            }
        } else {
            self.silence_start = None;
        }

        let start = self.active_start.expect("checked above");
        if self.chunk - start >= chunks_for_ms(self.config.max_speech_ms) {
            return Ok(self.close(self.chunk, true));
        }
        Ok(None)
    }

    pub fn finish(&mut self) -> Option<SileroSegment> {
        self.active_start?;
        self.close(self.chunk, false)
    }

    fn close(&mut self, speech_end: u64, forced_split: bool) -> Option<SileroSegment> {
        let start = self.active_start.take()?;
        self.silence_start = None;
        if speech_end.saturating_sub(start) < chunks_for_ms(self.config.min_speech_ms) {
            return None;
        }
        let pad = chunks_for_ms(self.config.speech_pad_ms);
        let padded_start = start.saturating_sub(pad);
        let padded_end = speech_end.saturating_add(pad).min(self.chunk);
        Some(SileroSegment {
            start_sample: padded_start * CHUNK_SAMPLES as u64,
            end_sample: padded_end * CHUNK_SAMPLES as u64,
            forced_split,
        })
    }
}

fn chunks_for_ms(ms: u32) -> u64 {
    if ms == 0 {
        0
    } else {
        (u64::from(ms) * SAMPLE_RATE as u64).div_ceil((1000 * CHUNK_SAMPLES) as u64)
    }
}

#[cfg(feature = "silero-vad-import")]
pub mod import {
    use super::*;
    use prost::Message;
    use sha2::{Digest, Sha256};

    pub const ONNX_SHA256: &str =
        "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31";

    #[derive(Clone, PartialEq, Message)]
    struct Model {
        #[prost(message, optional, tag = "7")]
        graph: Option<Graph>,
    }
    #[derive(Clone, PartialEq, Message)]
    struct Graph {
        #[prost(message, repeated, tag = "1")]
        nodes: Vec<Node>,
        #[prost(message, repeated, tag = "5")]
        tensors: Vec<Weight>,
    }
    #[derive(Clone, PartialEq, Message)]
    struct Node {
        #[prost(string, tag = "4")]
        op_type: String,
        #[prost(message, repeated, tag = "5")]
        attributes: Vec<Attribute>,
    }
    #[derive(Clone, PartialEq, Message)]
    struct Attribute {
        #[prost(string, tag = "1")]
        name: String,
        #[prost(message, optional, tag = "6")]
        graph: Option<Graph>,
    }
    #[derive(Clone, PartialEq, Message)]
    struct Weight {
        #[prost(int64, repeated, packed = "true", tag = "1")]
        dims: Vec<i64>,
        #[prost(int32, tag = "2")]
        dtype: i32,
        #[prost(float, repeated, packed = "true", tag = "4")]
        floats: Vec<f32>,
        #[prost(string, tag = "8")]
        name: String,
        #[prost(bytes = "vec", tag = "9")]
        raw: Vec<u8>,
    }

    /// Decode exactly the pinned upstream graph and return an unpublished root.
    pub fn ingest_onnx(bytes: &[u8], blobs: &mut impl BlobStorePut) -> Result<Fragment> {
        ensure!(
            format!("{:x}", Sha256::digest(bytes)) == ONNX_SHA256,
            "not the pinned Silero VAD v5 ONNX graph"
        );
        let graph = Model::decode(bytes)?.graph.context("ONNX has no graph")?;
        let branch = graph
            .nodes
            .iter()
            .find(|n| n.op_type == "If")
            .context("Silero ONNX has no sample-rate If node")?
            .attributes
            .iter()
            .find(|a| a.name == "then_branch")
            .and_then(|a| a.graph.as_ref())
            .context("Silero ONNX has no 16 kHz then_branch")?;
        let mut tensors = BTreeMap::new();
        for &(name, expected) in WEIGHT_SPECS {
            let tensor = branch
                .tensors
                .iter()
                .find(|t| t.name == name)
                .with_context(|| format!("missing ONNX initializer {name}"))?;
            ensure!(tensor.dtype == 1, "ONNX initializer {name} is not F32");
            let shape: Vec<usize> = tensor
                .dims
                .iter()
                .map(|&d| usize::try_from(d))
                .collect::<std::result::Result<_, _>>()?;
            ensure!(
                shape == expected,
                "ONNX initializer {name} has shape {shape:?}, expected {expected:?}"
            );
            let values = if tensor.raw.is_empty() {
                tensor.floats.clone()
            } else {
                ensure!(
                    tensor.raw.len() % 4 == 0,
                    "unaligned F32 initializer {name}"
                );
                tensor
                    .raw
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                    .collect()
            };
            tensors.insert(name.to_owned(), (values, shape));
        }
        SileroVadWeights::new(tensors)?.store_in_pile(blobs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;
    use triblespace::core::blob::MemoryBlobStore;

    fn weights() -> SileroVadWeights {
        let tensors = WEIGHT_SPECS
            .iter()
            .map(|&(name, shape)| {
                let value = if name.ends_with("bias") { 0.01 } else { 0.001 };
                (
                    name.to_owned(),
                    (vec![value; shape.iter().product()], shape.to_vec()),
                )
            })
            .collect();
        SileroVadWeights::new(tensors).unwrap()
    }

    #[test]
    fn pure_pile_round_trip_and_step() -> Result<()> {
        let mut blobs = MemoryBlobStore::new();
        let fragment = weights().store_in_pile(&mut blobs)?;
        let root = fragment.root().unwrap();
        let facts = fragment.into_facts();
        let reader = SnapshotSource::snapshot(&mut blobs)?;
        let model =
            SileroVad::<NdArray<f32>>::from_graph(&Default::default(), &facts, &reader, root)?;
        let mut state = model.state();
        let p = model.step_512(&mut state, &[0.0; CHUNK_SAMPLES])?;
        assert!(p.is_finite() && (0.0..=1.0).contains(&p));
        Ok(())
    }

    #[test]
    fn reset_replays_the_first_chunk() -> Result<()> {
        let model = SileroVad::<NdArray<f32>>::from_weights(&Default::default(), &weights())?;
        let chunk: Vec<f32> = (0..CHUNK_SAMPLES)
            .map(|i| (i as f32 * 0.01).sin() * 0.2)
            .collect();
        let mut state = model.state();
        let first = model.step_512(&mut state, &chunk)?;
        let second = model.step_512(&mut state, &chunk)?;
        state.reset();
        let replay = model.step_512(&mut state, &chunk)?;
        assert_eq!(first, replay);
        assert_ne!(first, second);
        Ok(())
    }

    #[test]
    fn invalid_chunk_length_is_refused() {
        let model =
            SileroVad::<NdArray<f32>>::from_weights(&Default::default(), &weights()).unwrap();
        let mut state = model.state();
        assert!(
            model
                .step_512(&mut state, &[0.0; CHUNK_SAMPLES - 1])
                .is_err()
        );
    }

    #[test]
    fn segmenter_hysteresis_and_forced_split_are_explicit() -> Result<()> {
        let cfg = SileroSegmenterConfig {
            min_speech_ms: 1,
            min_silence_ms: 1,
            speech_pad_ms: 0,
            max_speech_ms: 96,
            ..Default::default()
        };
        let mut segmenter = SileroSegmenter::new(cfg)?;
        assert_eq!(segmenter.step(0.9)?, None);
        assert_eq!(segmenter.step(0.7)?, None);
        let forced = segmenter.step(0.8)?.unwrap();
        assert!(forced.forced_split);
        assert_eq!(
            (forced.start_sample, forced.end_sample),
            (0, 3 * CHUNK_SAMPLES as u64)
        );

        segmenter.reset();
        assert_eq!(segmenter.step(0.8)?, None);
        let silence = segmenter.step(0.1)?.unwrap();
        assert!(!silence.forced_split);
        assert_eq!(
            (silence.start_sample, silence.end_sample),
            (0, CHUNK_SAMPLES as u64)
        );
        Ok(())
    }
}
