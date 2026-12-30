//! Inkling 2 Mini as a model you can hold: the weights bound once from a model
//! root in a pile ([`MiniModel`]), and any number of independent token
//! sequences over them ([`MiniSession`]), each appending token IDs and getting
//! logits back.
//!
//! This composes the operators the comparison binaries hold to upstream, in
//! upstream's order (transformers 046bdb8c, `Inkling2LoopTextModel.forward` and
//! `Inkling2LoopForCausalLM.forward`):
//!
//! ```text
//! x      = rms_norm(embed[ids], embed_norm)          the normed embedding, [t, H]
//! blocks = []
//! for l in 0..core_start:   x = layer_l(x, blocks)    layer 0 appends its input: blocks = [x0]
//! x, blocks = core(x, blocks)                         three passes, each from the pre-loop state
//! for l in core_end..L:     x = layer_l(x, blocks)    layer 18 appends its input
//! logits = head(blocks, x)                            final residual, norm, unembedding, softcap
//! ```
//!
//! What a session carries between calls is every layer visit's state, keyed by
//! [`CacheId`] (physical layer, pass): 6 + 36 + 6 = 48 states, each with its
//! own keys, values and convolution tails, and the position. Block states are
//! per token and live only inside one call: a token's blocks are built from
//! that token's own hidden states, so there is nothing of them to carry.
//!
//! Prefill and decode are the same call, [`MiniSession::append`]. A session
//! starts at position 0, so every full-attention layer's `origin` (the
//! absolute position of its first cached row, read only by the log scale) is 0.
//!
//! Failure. `append` checks its input before it touches any state: an empty
//! call, an ID outside the embedding table or an unsupported row request is
//! refused and the session is unchanged. A failure during the forward itself
//! (a device error surfaces as a panic in the backend) may leave some visits
//! updated and others not; the session is then *poisoned* and refuses every
//! call until [`MiniSession::reset`]. A non-finite router logit is such a
//! failure: the experts write the session's own fault cell, which
//! `append` reads after the forward and turns into a panic. The cell
//! is the session's, so a fault never reaches another session over the same
//! model. The caller replays the sequence from its
//! archive. There is no per-token snapshot.
//!
//! Memory. A sliding visit drops keys and values no later query can see; a
//! full visit keeps all of them ([`super::attend::Kv`]). So a session's state
//! grows with its length only in the eight full-attention visits (layers 5 and
//! 23 once, 11 and 17 on each of three passes): `2 * kv_dim * 4` bytes, 8 KiB,
//! per token per full visit. Attention's scratch is bounded by its tiles
//! ([`super::attend::QUERY_TILE`] by [`super::attend::KEY_TILE`]), not by the
//! sequence.
//!
//! Images. Upstream (`Inkling2LoopModel.forward`) embeds and norms every ID,
//! placeholders included, then `masked_scatter`s the projector's rows into
//! the placeholder positions in order, and the decoder starts from that:
//!
//! ```text
//! x = rms_norm(embed[ids], embed_norm)
//! x[ids == image_token_id] = image rows, in placeholder order   not normed
//! ```
//!
//! [`MiniModel::project_images`] runs the vision tower ([`super::vision`]),
//! bound on its first call and kept, so a text-only user never holds its
//! weights. [`MiniSession::append_with_image_rows`] takes, with the IDs of one
//! call, the rows for exactly that call's placeholders: one image may be split
//! over several calls and one call may hold several images, the caller slicing
//! the concatenated features at the call boundaries. Text rows go through the
//! same norm as [`MiniSession::append`], so a call without placeholders is the
//! same computation.
//!
//! Scope, stated. No checkpoint, rewind or cache export. The head runs on the
//! device ([`DeviceHead`]), the host [`Head`]'s arithmetic in its order.
//! Logits are the release's: `unpadded_vocab_size` softcapped f32 values per
//! row. Nothing here samples.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::prelude::*;
use burn::tensor::TensorData;
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

pub use cubecl::cuda::BoundedDevicePool;
pub use cubecl::cuda::configure_bounded_host_uploads;

/// Drain initial model upload copies before the owner reports readiness.
/// The independently provisioned CUDA device allocation cap is unchanged.
pub fn finish_model_host_uploads() -> Result<usize> {
    use cubecl::Runtime;
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::default())
        .finish_bounded_host_uploads()
        .map_err(|error| anyhow!("finish bounded model host uploads: {error}"))
}

use crate::models::inkling::bf16gemm::Bf16W;
use crate::models::inkling::burn::{linear_bf16, rms_norm};
use crate::models::inkling::seam::Bk;
use crate::models::inkling::seam::client_of;
use crate::nn::cuda_pool_cleanup::CudaPoolCleanupGuard;
use crate::models::inkling2_loop::attend::KvFormat;
use crate::models::inkling2_loop::config::{AttnKind, Inkling2LoopConfig, Inkling2LoopTextConfig};
use crate::models::inkling2_loop::full::FullLayer;
use crate::models::inkling2_loop::head::{self, Head};
use crate::models::inkling2_loop::layout::{Dtype, Slot};
use crate::models::inkling2_loop::loop_core::{Core, CoreState};
use crate::models::inkling2_loop::moe::{FaultCell, fault_cell, read_fault};
use crate::models::inkling2_loop::pile::MiniRoot;
use crate::models::inkling2_loop::prof;
use crate::models::inkling2_loop::schedule::{CacheId, Schedule, Segment};
use crate::models::inkling2_loop::sliding::{Dev, SlidingLayer, State, Weights, bf16_to_f32, want};
use crate::models::inkling2_loop::vision::{ImageFeatures, VisionTower};
use crate::models::inkling2_loop::vision_input::ImageTokens;
use burn::tensor::FloatDType;
use burn::tensor::activation::{sigmoid, softmax};

/// The most logit rows one call returns, so a long prefill cannot ask for
/// `rows x 200058` floats on the host by accident.
pub const MAX_LOGIT_ROWS: usize = 64;

/// Which rows of a call's logits to compute and return.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rows {
    /// The last row: the distribution over the token after the call's last.
    Last,
    /// The last `n` rows (`1..=MAX_LOGIT_ROWS`, at most the call's length).
    Tail(usize),
}

/// Optional on-device closed-loop linear gate `g(h) = sigmoid(h · weight + bias)`
/// evaluated directly on the live residual stream `h` at [`SteerSpec::target`]
/// before adding `g(h) * delta` (`0` extra passes, `0` CPU syncs).
#[derive(Debug, Clone)]
pub struct SteerGate {
    /// Gate weight vector of length `hidden_size` (`2304` on Mini).
    pub weight: Vec<f32>,
    /// Scalar gate bias.
    pub bias: f32,
}

/// An additive activation steering vector applied to Inkling 2 Mini's residual
/// stream immediately after a chosen core visit `(layer, pass)`.
#[derive(Debug, Clone)]
pub struct SteerSpec {
    /// Core visit `(layer, pass)` after which `delta` is added (`core_start..core_end`, `pass < num_passes`).
    pub target: CacheId,
    /// Additive perturbation of length `hidden_size` (`2304` on Mini).
    pub delta: Vec<f32>,
    /// If true, add `delta` only to the final row (`row = n - 1`) of every `append` / `prefill`
    /// call (including single-token `decode` calls, where `n = 1`); if false, broadcast `delta`
    /// across all positions `0..n`.
    pub last_token_only: bool,
    /// Optional closed-loop on-device gate modulating `delta` by `sigmoid(h · weight + bias)`.
    pub gate: Option<SteerGate>,
}

impl SteerSpec {
    /// Load a `Pass 1, Layer 17` steering specification from a native BF16
    /// TribleSpace steering-bundle `.pile` (such as `mini_p1_l17_closed_loop_bf16.pile`
    /// or `mini_p1_l17_steer_bundle_bf16.pile`).
    ///
    /// `vector` selects `"pressure"`, `"resist"`, or `"reason"`. `alpha` scales
    /// the unit direction by `alpha * rms_norm` (from `steer.p1_l17.rms_norms`).
    /// When `gated` is true, loads the on-device closed-loop gate
    /// `steer.p1_l17.gate.{weight, biases}` (`biases[0]` default, `biases[1]` P95).
    pub fn load_pile(
        path: &Path,
        vector: &str,
        alpha: f32,
        gated: bool,
        use_p95_bias: bool,
        last_token_only: bool,
    ) -> Result<Self> {
        ensure!(alpha.is_finite(), "steer alpha must be finite, got {alpha}");
        let (tensor_name, rms_idx) = match vector {
            "pressure" => ("steer.p1_l17.v_pressure", 0usize),
            "resist" => ("steer.p1_l17.v_resist", 0usize),
            "reason" => ("steer.p1_l17.v_reason", 1usize),
            other => bail!("unknown steer vector {other:?} (expected pressure|resist|reason)"),
        };
        let loader = crate::nn::weight_loader::WeightLoader::from_pile(path)
            .with_context(|| format!("open steer pile {}", path.display()))?;
        ensure!(
            loader.has_weight(tensor_name),
            "steer pile {} lacks tensor {tensor_name}",
            path.display()
        );
        ensure!(
            loader.has_weight("steer.p1_l17.rms_norms"),
            "steer pile {} lacks tensor steer.p1_l17.rms_norms",
            path.display()
        );
        let (dir, _) = loader.load_f32(tensor_name);
        let (rms_norms, _) = loader.load_f32("steer.p1_l17.rms_norms");
        ensure!(
            rms_norms.len() > rms_idx && rms_norms[rms_idx].is_finite() && rms_norms[rms_idx] > 0.0,
            "steer pile {} has invalid steer.p1_l17.rms_norms",
            path.display()
        );
        let scale = alpha * rms_norms[rms_idx];
        let delta: Vec<f32> = dir.into_iter().map(|v| v * scale).collect();
        let gate = if gated {
            ensure!(
                loader.has_weight("steer.p1_l17.gate.weight")
                    && loader.has_weight("steer.p1_l17.gate.biases"),
                "steer pile {} lacks closed-loop gate tensors (pass static mode or use a closed-loop bundle)",
                path.display()
            );
            let (weight, _) = loader.load_f32("steer.p1_l17.gate.weight");
            let (biases, _) = loader.load_f32("steer.p1_l17.gate.biases");
            let bias_idx = usize::from(use_p95_bias);
            ensure!(
                weight.len() == delta.len(),
                "steer gate weight len {} != vector len {}",
                weight.len(),
                delta.len()
            );
            ensure!(
                biases.len() > bias_idx && biases[bias_idx].is_finite(),
                "steer gate biases missing index {bias_idx}"
            );
            Some(SteerGate {
                weight,
                bias: biases[bias_idx],
            })
        } else {
            None
        };
        Ok(Self {
            target: CacheId { layer: 17, pass: 1 },
            delta,
            last_token_only,
            gate,
        })
    }
}

#[derive(Clone)]
struct DeviceSteer {
    target: CacheId,
    /// Pre-uploaded `[1, hidden]` additive steering vector on `model.dev`.
    delta: Tensor<Bk, 2>,
    /// Optional pre-uploaded `([hidden, 1] weight, bias)` on `model.dev`.
    gate: Option<(Tensor<Bk, 2>, f32)>,
    last_token_only: bool,
    spec: SteerSpec,
}

impl DeviceSteer {
    fn from_spec(model: &MiniModel, s: &SteerSpec) -> Result<Self> {
        let cfg = model.config();
        let hidden = cfg.hidden_size;
        let num_passes = cfg.loop_config.num_passes;
        let core_start = cfg.loop_config.core_start;
        let core_end = cfg.loop_config.core_end;
        ensure!(
            s.delta.len() == hidden,
            "steer delta len {} != hidden_size {}",
            s.delta.len(),
            hidden
        );
        ensure!(
            s.delta.iter().all(|v| v.is_finite()),
            "steer delta contains non-finite value"
        );
        ensure!(
            s.target.pass < num_passes,
            "steer pass {} >= num_passes {}",
            s.target.pass,
            num_passes
        );
        ensure!(
            s.target.layer >= core_start && s.target.layer < core_end,
            "steer layer {} outside core {}..{}",
            s.target.layer,
            core_start,
            core_end
        );
        let gate = match &s.gate {
            None => None,
            Some(g) => {
                ensure!(
                    g.weight.len() == hidden,
                    "steer gate weight len {} != hidden_size {}",
                    g.weight.len(),
                    hidden
                );
                ensure!(
                    g.weight.iter().all(|v| v.is_finite()) && g.bias.is_finite(),
                    "steer gate contains non-finite value"
                );
                let w = Tensor::<Bk, 1>::from_data(
                    TensorData::new(g.weight.clone(), [hidden]),
                    &model.dev,
                )
                .reshape([hidden, 1]);
                Some((w, g.bias))
            }
        };
        let delta = Tensor::<Bk, 1>::from_data(
            TensorData::new(s.delta.clone(), [hidden]),
            &model.dev,
        )
        .reshape([1, hidden]);
        Ok(Self {
            target: s.target,
            delta,
            gate,
            last_token_only: s.last_token_only,
            spec: s.clone(),
        })
    }

    fn apply(&self, out: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
        let [n, _] = out.dims();
        let step = match &self.gate {
            Some((w, b)) => {
                let g = sigmoid(out.clone().matmul(w.clone()).add_scalar(*b));
                g * self.delta.clone()
            }
            None => self.delta.clone(),
        };
        if self.last_token_only && n > 1 {
            let mut m = vec![0.0f32; n];
            m[n - 1] = 1.0;
            let mask = Tensor::<Bk, 2>::from_data(TensorData::new(m, [n, 1]), &out.device());
            out + mask * step
        } else {
            out + step
        }
    }
}

/// Batched per-session steering at a single core visit `target`, for [`decode_grouped`].
struct GroupedSteer {
    target: CacheId,
    /// `[batch, hidden]` per-session delta (zero rows for unsteered sessions).
    delta: Tensor<Bk, 2>,
    /// Present only if at least one session targeting `target` uses a closed-loop gate:
    /// `(weight [batch, hidden], bias [batch, 1], has_gate [batch, 1])`.
    gate: Option<(Tensor<Bk, 2>, Tensor<Bk, 2>, Tensor<Bk, 2>)>,
}

enum SteerApply<'a> {
    Single(&'a DeviceSteer),
    Grouped(&'a [GroupedSteer]),
}

fn build_grouped_steers(model: &MiniModel, sessions: &[&mut MiniSession]) -> Vec<GroupedSteer> {
    let mut targets: Vec<CacheId> = Vec::new();
    for s in sessions {
        if let Some(st) = s.steer.as_ref()
            && !targets.contains(&st.target)
        {
            targets.push(st.target);
        }
    }
    if targets.is_empty() {
        return Vec::new();
    }
    let batch = sessions.len();
    let hidden = model.config().hidden_size;
    let dev = &model.dev;
    targets
        .into_iter()
        .map(|target| {
            let mut delta_v = vec![0.0f32; batch * hidden];
            let mut any_gate = false;
            for (row, s) in sessions.iter().enumerate() {
                if let Some(st) = s.steer.as_ref()
                    && st.target == target
                {
                    delta_v[row * hidden..(row + 1) * hidden].copy_from_slice(&st.spec.delta);
                    if st.spec.gate.is_some() {
                        any_gate = true;
                    }
                }
            }
            let delta = Tensor::<Bk, 2>::from_data(TensorData::new(delta_v, [batch, hidden]), dev);
            let gate = any_gate.then(|| {
                let mut w_v = vec![0.0f32; batch * hidden];
                let mut b_v = vec![0.0f32; batch];
                let mut m_v = vec![0.0f32; batch];
                for (row, s) in sessions.iter().enumerate() {
                    if let Some(st) = s.steer.as_ref()
                        && st.target == target
                        && let Some(g) = st.spec.gate.as_ref()
                    {
                        w_v[row * hidden..(row + 1) * hidden].copy_from_slice(&g.weight);
                        b_v[row] = g.bias;
                        m_v[row] = 1.0;
                    }
                }
                (
                    Tensor::<Bk, 2>::from_data(TensorData::new(w_v, [batch, hidden]), dev),
                    Tensor::<Bk, 2>::from_data(TensorData::new(b_v, [batch, 1]), dev),
                    Tensor::<Bk, 2>::from_data(TensorData::new(m_v, [batch, 1]), dev),
                )
            });
            GroupedSteer { target, delta, gate }
        })
        .collect()
}

/// Exact global-attention key mass from one full-attention visit
/// (`L5 p0`, `L11 p0..2`, `L17 p0..2`, `L23 p0`).
#[derive(Clone, Debug)]
pub struct AttnVisitMass {
    pub layer: usize,
    pub pass: usize,
    /// Mean softmax probability over all query heads and query positions for each key in `key_range`.
    pub mean_head_mass: Vec<f32>,
    /// Max over query heads of each head's mean probability across `query_range` for each key.
    pub max_head_mass: Vec<f32>,
    /// Per-head mean softmax probability across `query_range` (`[heads][key_range.len()]`).
    pub per_head_mass: Vec<Vec<f32>>,
}

/// `[rows, vocab]` softcapped f32 logits. The last row predicts the token at
/// [`MiniSession::position`].
#[derive(Debug, Clone)]
pub struct Logits {
    pub rows: usize,
    pub vocab: usize,
    pub values: Vec<f32>,
}

impl Logits {
    pub fn row(&self, i: usize) -> &[f32] {
        &self.values[i * self.vocab..(i + 1) * self.vocab]
    }

    pub fn last(&self) -> &[f32] {
        self.row(self.rows - 1)
    }
}

/// A layer outside the core, bound once.
pub(super) enum Outer {
    Sliding(SlidingLayer),
    Full(FullLayer),
}

impl Outer {
    fn bind(
        w: &dyn Weights,
        t: &Inkling2LoopTextConfig,
        layer: usize,
        dev: &Dev,
    ) -> Result<Outer, String> {
        Ok(match t.attn_kind(layer) {
            AttnKind::Global => Outer::Full(FullLayer::bind(w, t, layer, dev)?),
            _ => Outer::Sliding(SlidingLayer::bind(w, t, layer, dev)?),
        })
    }

    fn layer(&self) -> usize {
        match self {
            Outer::Sliding(l) => l.layer,
            Outer::Full(l) => l.layer,
        }
    }

    fn new_state(&self, dev: &Dev, fault: &FaultCell, global_kv_format: KvFormat) -> State {
        match self {
            Outer::Sliding(l) => State::sharing_fault(&l.dims, dev, fault),
            Outer::Full(l) => {
                State::sharing_fault_with_kv_format(&l.dims, dev, fault, global_kv_format)
            }
        }
    }

    fn forward(
        &self,
        x: Tensor<Bk, 2>,
        blocks: &mut Vec<Tensor<Bk, 2>>,
        state: &mut impl super::visit_rows::VisitRows,
    ) -> Tensor<Bk, 2> {
        match self {
            Outer::Sliding(l) => l.visit_rows_fast(x, blocks, state, None),
            Outer::Full(l) => l.visit_rows_fast(x, blocks, state, 0, None),
        }
    }
}

/// Inkling 2 Mini, bound once from a model root in a pile: config, tokenizer,
/// chat template and weights, all from that root.
pub struct MiniModel {
    root: MiniRoot,
    cfg: Inkling2LoopConfig,
    tokenizer: tokenizers::Tokenizer,
    content_tokenizer: tokenizers::Tokenizer,
    dev: Dev,
    embed_gain: Tensor<Bk, 1>,
    embed_rms: f32,
    pre: Vec<Outer>,
    core: Core,
    post: Vec<Outer>,
    head: Option<DeviceHead>,
    /// The vision tower, bound by the first [`Self::project_images`].
    vision: Mutex<Option<Arc<VisionTower>>>,
    /// The shared-ear semi-orthogonal prosody projection, bound on first use.
    shared_ear: Mutex<Option<Arc<super::shared_ear::OrthoIsometry<Bk>>>>,
    // Declared last so every Mini weight, lazy vision tower, and prosody tensor
    // drops before reclaiming their CubeCL pool slabs across all tracked streams.
    _cleanup: CudaPoolCleanupGuard,
}

/// The output head on the device: [`Head`]'s four steps in its order and at
/// its precisions (the block residual and the learned norm in f32, the normed
/// state rounded to BF16, the BF16 unembedding with an f32 accumulator rounded
/// to BF16, the softcap in f32). The unembedding is bound once as the stored
/// BF16, padded rows and all (`vocab_size` is a whole number of tiles); the
/// pad rows' outputs are sliced away.
pub(super) struct DeviceHead {
    pub(super) query: Tensor<Bk, 1>,
    pub(super) gain: Tensor<Bk, 1>,
    pub(super) unembed: Bf16W,
    pub(super) eps: f64,
    pub(super) cap: f32,
    pub(super) vocab: usize,
}

impl DeviceHead {
    fn bind(t: &Inkling2LoopTextConfig, root: &MiniRoot, dev: &Dev) -> Result<DeviceHead> {
        let h = t.hidden_size;
        // the host head checks every dtype and shape this reads
        Head::from_root(t, root).map_err(|e| anyhow!("bind the head: {e}"))?;
        let (_, _, query) = root.tensor(head::QUERY).map_err(|e| anyhow!(e))?;
        let (_, _, norm) = root.tensor(head::NORM).map_err(|e| anyhow!(e))?;
        let (_, _, unembed) = root.tensor(head::UNEMBED).map_err(|e| anyhow!(e))?;
        let query: Vec<f32> = query
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let query = Tensor::<Bk, 1>::from_data(TensorData::new(query, [h]), dev);
        let gain = Tensor::<Bk, 1>::from_data(TensorData::new(bf16_to_f32(norm), [h]), dev);
        ensure!(
            Bf16W::tileable(t.vocab_size, h),
            "the unembedding {}x{h} does not tile",
            t.vocab_size
        );
        let client = client_of(&query);
        let unembed = Bf16W {
            h: client.create_from_slice(unembed),
            n: t.vocab_size,
            k: h,
            align: 16,
        };
        Ok(DeviceHead {
            query,
            gain,
            unembed,
            eps: t.rms_norm_eps,
            cap: t.final_logit_softcapping as f32,
            vocab: t.unpadded_vocab_size,
        })
    }

    /// `blocks` and `partial` are `[rows, hidden]` each; returns the
    /// softcapped `[rows, vocab]` logits.
    pub(super) fn forward(&self, blocks: Vec<Tensor<Bk, 2>>, partial: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
        self.logits(self.normed(blocks, partial))
    }

    /// The normed final state, in BF16: what the unembedding reads.
    /// Chunks along rows when `rows > 1024` so tapping a long prefill keeps
    /// transient block-stack memory bounded.
    fn normed(&self, blocks: Vec<Tensor<Bk, 2>>, partial: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
        let [rows, h] = partial.dims();
        let mut states = blocks;
        states.push(partial);
        let n = states.len();
        debug_assert!(n > 0);
        let norm_chunk = |chunk: Vec<Tensor<Bk, 2>>, r: usize| -> Tensor<Bk, 2> {
            let x = Tensor::stack::<3>(chunk, 1);
            let ms = x.clone().powf_scalar(2.0).mean_dim(2);
            let normed = x / ms.add_scalar(head::RESIDUAL_EPS).sqrt();
            let scores = (normed.clone() * self.query.clone().reshape([1, 1, h])).sum_dim(2)
                * (h as f32).powf(-0.5);
            let w = softmax(scores, 1);
            let selected = (normed * w).sum_dim(1).reshape([r, h]);
            super::sliding::rms_norm_bf16(selected, self.gain.clone(), self.eps)
        };
        const CHUNK: usize = 1024;
        if rows <= CHUNK {
            return norm_chunk(states, rows);
        }
        let mut parts = Vec::with_capacity(rows.div_ceil(CHUNK));
        let mut start = 0;
        while start < rows {
            let end = (start + CHUNK).min(rows);
            let slice: Vec<Tensor<Bk, 2>> = states
                .iter()
                .map(|s| s.clone().slice([start..end, 0..h]))
                .collect();
            parts.push(norm_chunk(slice, end - start));
            start = end;
        }
        Tensor::cat(parts, 0)
    }

    /// The softcapped logits of [`Self::normed`] rows.
    fn logits(&self, y: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
        let [rows, _] = y.dims();
        let bf16 = |x: Tensor<Bk, 2>| x.cast(FloatDType::BF16).cast(FloatDType::F32);
        let raw = bf16(linear_bf16(y, &self.unembed).slice([0..rows, 0..self.vocab]));
        (raw / self.cap).tanh() * self.cap
    }
}

/// The text of a caught panic.
fn panic_text(cause: &(dyn std::any::Any + Send)) -> &str {
    cause
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| cause.downcast_ref::<&str>().copied())
        .unwrap_or("non-text panic")
}

/// An additive continuous modulation span (`[count, hidden_size]` f32 on the
/// model's CUDA device) added to token embeddings starting at `start` inside
/// `ids` (e.g., zero-extra-token `TokAdd_Unif` prosody from
/// [`super::shared_ear::OrthoIsometry`]).
#[derive(Clone, Debug)]
pub struct TokenDelta {
    pub start: usize,
    pub rows: Tensor<Bk, 2>,
}

impl MiniModel {
    /// Open `root` in `collection` of the pile at `path` and bind every layer
    /// on the default CUDA device. The weights are views over the pile
    /// mapping until bound; binding uploads them.
    pub fn open(path: &Path, collection: CollectionHandle, root: Id) -> Result<MiniModel> {
        let root = MiniRoot::open(path, collection, root).context("open the Mini model root")?;
        Self::open_from_root(root, false)
    }

    /// Like [`Self::open`], reusing an already-open read-only [`PileSnapshot`] so
    /// co-resident models never pay a second full pile open.
    pub fn open_from_store(
        store: triblespace::core::repo::pile::PileSnapshot,
        collection: CollectionHandle,
        root: Id,
    ) -> Result<MiniModel> {
        let root = MiniRoot::from_store(store, collection, root)
            .context("open the Mini model root from snapshot")?;
        Self::open_from_root(root, false)
    }

    /// Like [`Self::open`], reusing an already-open [`MiniMetadata`] (e.g. from Drive's
    /// CPU `prepare` step) so standalone startup never opens the pile or scans metadata twice.
    pub fn open_from_metadata(
        metadata: super::pile::MiniMetadata,
    ) -> Result<MiniModel> {
        let root =
            MiniRoot::from_metadata(metadata).context("open the Mini model root")?;
        Self::open_from_root(root, false)
    }

    /// Open only the vision + embedding + pre-core + core weights needed by
    /// [`MiniSession::pass0_tap_images`], skipping post-core outer layers (`18..23`)
    /// and the `lm_head` unembedding (~2.5 GiB less VRAM and faster cold startup).
    pub fn open_pass0_only(path: &Path, collection: CollectionHandle, root: Id) -> Result<MiniModel> {
        let root = MiniRoot::open(path, collection, root).context("open the Mini model root")?;
        Self::open_from_root(root, true)
    }

    /// Like [`Self::open_pass0_only`], reusing an already-open read-only [`PileSnapshot`]
    /// so co-resident models never pay a second full pile open.
    pub fn open_pass0_from_store(
        store: triblespace::core::repo::pile::PileSnapshot,
        collection: CollectionHandle,
        root: Id,
    ) -> Result<MiniModel> {
        let root = MiniRoot::from_store(store, collection, root)
            .context("open the Mini model root from snapshot")?;
        Self::open_from_root(root, true)
    }

    /// Whether post-core outer layers and `lm_head` were bound (`false` for `open_pass0_only`).
    pub fn has_head(&self) -> bool {
        self.head.is_some()
    }

    /// Open `root` in `collection` of the pile at `path`, applying sparse
    /// per-expert `Leaf` overrides (e.g. loaded from a scratch overlay pile)
    /// when binding expert layers.
    pub fn open_with_expert_overrides(
        path: &Path,
        collection: CollectionHandle,
        root: Id,
        overrides: &std::collections::HashMap<String, crate::leaf::Leaf>,
    ) -> Result<MiniModel> {
        let root = MiniRoot::open(path, collection, root).context("open the Mini model root")?;
        Self::open_from_root_with_overrides(root, false, Some(overrides))
    }

    pub(super) fn post_last_full(&self) -> Result<&FullLayer> {
        let last = self
            .post
            .last()
            .ok_or_else(|| anyhow!("MiniModel opened with open_pass0_only has no post-core layers"))?;
        match last {
            Outer::Full(fl) => Ok(fl),
            Outer::Sliding(_) => bail!("final post-core layer is sliding, expected full-attention"),
        }
    }

    pub(super) fn head_ref(&self) -> Result<&DeviceHead> {
        self.head
            .as_ref()
            .ok_or_else(|| anyhow!("MiniModel opened with open_pass0_only has no DeviceHead"))
    }

    pub(super) fn mini_root(&self) -> &MiniRoot {
        &self.root
    }

    pub(super) fn post_layers(&self) -> &[Outer] {
        &self.post
    }

    fn open_from_root(root: MiniRoot, pass0_only: bool) -> Result<MiniModel> {
        Self::open_from_root_with_overrides(root, pass0_only, None)
    }

    fn open_from_root_with_overrides(
        root: MiniRoot,
        pass0_only: bool,
        overrides: Option<&std::collections::HashMap<String, crate::leaf::Leaf>>,
    ) -> Result<MiniModel> {
        let cfg =
            Inkling2LoopConfig::from_json(&root.config().context("config facts")?.to_string())
                .map_err(|e| anyhow!("config: {e}"))?;
        let tok = root.tokenizer_root();
        let tokenizer = crate::tokenizer::build_tokenizer(root.facts(), root.store(), tok)
            .map_err(|e| anyhow!("build the tokenizer from the root's graph: {e:?}"))?;
        let content_tokenizer =
            crate::tokenizer::build_tokenizer_with_added(root.facts(), root.store(), tok, false)
                .map_err(|e| {
                    anyhow!("build the content-only tokenizer from the root's graph: {e:?}")
                })?;
        let dev = Dev::default();
        // Bound before uploading any weight tensor so early `Err` / panic paths
        // reclaim partial uploads on this stream automatically.
        let bind_cleanup = CudaPoolCleanupGuard::for_device(&dev);
        let t = &cfg.text_config;
        let l = &t.loop_config;
        let h = t.hidden_size;
        let gain = want(&root, Slot::EmbedNorm, Dtype::Bf16, &[h]).map_err(|e| anyhow!(e))?;
        let gain_f32 = bf16_to_f32(gain.bytes);
        let embed_rms =
            (gain_f32.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / h as f64).sqrt()
                as f32;
        let embed_gain = Tensor::<Bk, 1>::from_data(TensorData::new(gain_f32, [h]), &dev);
        want(&root, Slot::Embed, Dtype::Bf16, &[t.vocab_size, h]).map_err(|e| anyhow!(e))?;
        let overlay = overrides.map(|ov| super::pile::OverlayWeights {
            base: &root,
            overrides: ov,
        });
        let w: &dyn super::sliding::Weights = match overlay.as_ref() {
            Some(ov) => ov,
            None => &root,
        };
        let outer = |range: std::ops::Range<usize>| -> Result<Vec<Outer>> {
            range
                .map(|layer| {
                    Outer::bind(w, t, layer, &dev)
                        .map_err(|e| anyhow!("bind layer {layer}: {e}"))
                })
                .collect()
        };
        let pre = outer(0..l.core_start)?;
        let core = Core::bind(w, t, &dev).map_err(|e| anyhow!("bind the core: {e}"))?;
        let (post, head) = if pass0_only {
            (Vec::new(), None)
        } else {
            (
                outer(l.core_end..t.num_hidden_layers)?,
                Some(DeviceHead::bind(t, &root, &dev)?),
            )
        };
        let vision = Mutex::new(None);
        let shared_ear = Mutex::new(None);
        bind_cleanup.cleanup_now();
        Ok(MiniModel {
            root,
            cfg,
            tokenizer,
            content_tokenizer,
            dev,
            embed_gain,
            embed_rms,
            pre,
            core,
            post,
            head,
            vision,
            shared_ear,
            _cleanup: bind_cleanup,
        })
    }

    /// The image placeholder ID: each image token's slot in a call's IDs.
    pub fn image_token_id(&self) -> u32 {
        self.cfg.image_token_id
    }

    /// Vision patch geometry (`native_patch`, `merge`) for preprocessing RGB frames.
    pub fn vision_geometry(&self) -> Result<super::vision_input::Geometry> {
        super::vision_input::Geometry::of(&self.cfg.vision_config).map_err(|e| anyhow!(e))
    }

    /// The vision tower, bound from this model's root on its device the first
    /// time it is asked for. A failed bind is not kept; the next call tries
    /// again.
    fn vision(&self) -> Result<Arc<VisionTower>> {
        let mut slot = self
            .vision
            .lock()
            .map_err(|_| anyhow!("the vision tower's lock is poisoned"))?;
        if let Some(tower) = slot.as_ref() {
            return Ok(Arc::clone(tower));
        }
        self._cleanup.track_current_stream();
        let _vis_err_cleanup = CudaPoolCleanupGuard::for_device(&self.dev);
        let bound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            VisionTower::bind(&self.root, &self.cfg.vision_config, &self.dev)
        }))
        .map_err(|cause| anyhow!("binding the vision tower failed: {}", panic_text(&*cause)))?
        .map_err(|e| anyhow!("bind the vision tower: {e}"))?;
        let tower = Arc::new(bound);
        *slot = Some(Arc::clone(&tower));
        Ok(tower)
    }

    /// Whether [`Self::project_images`] has bound the vision tower.
    pub fn vision_bound(&self) -> bool {
        self.vision.lock().map(|s| s.is_some()).unwrap_or(false)
    }

    /// Each image's projected features on the device, `[tokens, hidden_size]`
    /// f32 in placeholder order, without a GPU-to-host-to-GPU roundtrip.
    pub fn project_images_device(&self, images: &[ImageTokens]) -> Result<Vec<Tensor<Bk, 2>>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let tower = self.vision()?;
        let h = self.config().hidden_size;
        let feats = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            images
                .iter()
                .map(|im| tower.forward_device(im))
                .collect::<Result<Vec<_>, _>>()
        }))
        .map_err(|cause| anyhow!("the vision tower failed: {}", panic_text(&*cause)))?
        .map_err(|e| anyhow!("project images: {e}"))?;
        for (i, (im, f)) in images.iter().zip(&feats).enumerate() {
            let [tokens, width] = f.dims();
            ensure!(
                width == h && tokens == im.tokens(),
                "image {i}: projected [{tokens}, {width}], expected [{}, {h}]",
                im.tokens(),
            );
        }
        Ok(feats)
    }

    /// Each image's projected features, `tokens` rows of `hidden_size` f32 in
    /// the order its placeholders take ([`super::vision::VisionTower`]). The
    /// first call binds the vision tower and keeps it. Nothing of any session
    /// is read or changed; a device failure is returned, not raised.
    pub fn project_images(&self, images: &[ImageTokens]) -> Result<Vec<ImageFeatures>> {
        if images.is_empty() {
            // no images, no tower: nothing is bound
            return Ok(Vec::new());
        }
        let tower = self.vision()?;
        let h = self.config().hidden_size;
        let feats = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tower.forward_images(images)
        }))
        .map_err(|cause| anyhow!("the vision tower failed: {}", panic_text(&*cause)))?
        .map_err(|e| anyhow!("project images: {e}"))?;
        for (i, f) in feats.iter().enumerate() {
            ensure!(
                f.width == h && f.values.len() == f.tokens * h,
                "image {i}: {} values for {} tokens of {}, the text stream is {h} wide",
                f.values.len(),
                f.tokens,
                f.width
            );
        }
        Ok(feats)
    }

    /// Diagnostic: the decoder's input for one call, `[ids.len(),
    /// hidden_size]` f32 row-major, the normed embedding of every ID with each
    /// placeholder's row replaced by the next of `image_rows`. What
    /// [`MiniSession::append_with_image_rows`] feeds the first layer, for
    /// comparison with upstream's `inputs_embeds`; touches no session.
    #[doc(hidden)]
    pub fn decoder_inputs(&self, ids: &[u32], image_rows: &[f32]) -> Result<Vec<f32>> {
        self.check_input(ids, image_rows)?;
        let x = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.embed_merged(ids, image_rows)
        }))
        .map_err(|cause| anyhow!("embedding failed: {}", panic_text(&*cause)))?;
        x.into_data()
            .convert::<f32>()
            .to_vec()
            .map_err(|e| anyhow!("read the decoder inputs: {e:?}"))
    }

    /// Placeholders in `ids`, checked against `image_rows`: every ID inside
    /// the table, and exactly one finite `hidden_size` row per placeholder.
    fn check_input(&self, ids: &[u32], image_rows: &[f32]) -> Result<usize> {
        ensure!(!ids.is_empty(), "append needs at least one token");
        let limit = self.embedding_rows();
        if let Some((i, &id)) = ids
            .iter()
            .enumerate()
            .find(|(_, id)| **id as usize >= limit)
        {
            bail!("token {i} is id {id}, the embedding has {limit} rows");
        }
        let image = self.image_token_id();
        let k = ids.iter().filter(|&&id| id == image).count();
        let h = self.config().hidden_size;
        let want = k
            .checked_mul(h)
            .ok_or_else(|| anyhow!("{k} image rows of {h} overflow"))?;
        ensure!(
            image_rows.len() == want,
            "{k} image placeholders (id {image}) need {k} rows of {h} = {want} values; {} arrived",
            image_rows.len()
        );
        if let Some(i) = image_rows.iter().position(|v| !v.is_finite()) {
            bail!(
                "image row {} holds a non-finite value at column {}",
                i / h,
                i % h
            );
        }
        Ok(k)
    }

    pub fn config(&self) -> &Inkling2LoopTextConfig {
        &self.cfg.text_config
    }

    /// The whole tokenizer, added (special) tokens included, from the root's
    /// own tokenizer graph.
    pub fn tokenizer(&self) -> &tokenizers::Tokenizer {
        &self.tokenizer
    }

    /// The same graph without its added tokens: literal marker spellings in
    /// untrusted text become ordinary pieces.
    pub fn content_tokenizer(&self) -> &tokenizers::Tokenizer {
        &self.content_tokenizer
    }

    /// The root's chat template, as imported.
    pub fn chat_template(&self) -> Result<String> {
        self.root.chat_template()
    }

    pub fn model_root(&self) -> Id {
        self.root.root()
    }

    pub fn tokenizer_root(&self) -> Id {
        self.root.tokenizer_root()
    }

    pub fn collection(&self) -> CollectionHandle {
        self.root.collection()
    }

    /// The resolved model root itself, for anything else read from it.
    pub fn root(&self) -> &MiniRoot {
        &self.root
    }

    /// Logits per row: `unpadded_vocab_size`.
    pub fn vocab(&self) -> usize {
        self.config().unpadded_vocab_size
    }

    /// Rows of the embedding table; an input ID must be below this.
    pub fn embedding_rows(&self) -> usize {
        self.config().vocab_size
    }

    /// Stateless 3-pass global image-attention probe directly on a shared
    /// [`MiniModel`]: runs `pre`, `core` (all passes), and `post` over `ids`
    /// with `image_rows` injected at image placeholders, returning exact
    /// causal+sinked attention mass from `query_range` onto `key_range` at
    /// every global-attention visit (`L5 p0`, `L11 p0..2`, `L17 p0..2`,
    /// `L23 p0`). Allocates fresh temporary BF16 state and leaves all live
    /// resident sessions untouched.
    pub fn probe_image_attention(
        self: &Arc<Self>,
        ids: &[u32],
        image_rows: &[f32],
        key_range: std::ops::Range<usize>,
        query_range: std::ops::Range<usize>,
    ) -> Result<Vec<AttnVisitMass>> {
        self.probe_image_attention_inner(ids, image_rows, key_range, query_range, false)
    }

    /// Stateless Pass-0-only global image-attention probe (`18/48` visits:
    /// `L5 p0`, `L11 p0`, `L17 p0`, skipping core passes `1..` and post layers).
    ///
    /// Works on both full [`MiniModel`] and [`MiniModel::open_pass0_only`],
    /// leaving all live resident sessions untouched.
    pub fn probe_image_attention_pass0(
        self: &Arc<Self>,
        ids: &[u32],
        image_rows: &[f32],
        key_range: std::ops::Range<usize>,
        query_range: std::ops::Range<usize>,
    ) -> Result<Vec<AttnVisitMass>> {
        self.probe_image_attention_inner(ids, image_rows, key_range, query_range, true)
    }

    /// Stateless multi-pass core tap: runs `pre 0..5` plus `num_passes` passes
    /// through the shared 12-layer recurrent core (skipping `post 18..23` and
    /// `lm_head`; zero logits computed, zero sampling), returning the device
    /// `[ids.len(), hidden]` tensor after each pass `0..num_passes`.
    ///
    /// Works on both full [`MiniModel`] and [`MiniModel::open_pass0_only`],
    /// leaving all live resident sessions untouched.
    pub fn core_passes_tap(
        &self,
        ids: &[u32],
        num_passes: usize,
        kv_format: KvFormat,
    ) -> Result<Vec<Tensor<Bk, 2>>> {
        ensure!(!ids.is_empty(), "core_passes_tap needs at least one token");
        ensure!(num_passes >= 1, "core_passes_tap needs num_passes >= 1");
        let limit = self.embedding_rows();
        if let Some((i, &id)) = ids.iter().enumerate().find(|(_, id)| **id as usize >= limit) {
            bail!("token {i} is id {id}, the embedding has {limit} rows");
        }
        let call = || {
            let fault = fault_cell(&self.dev);
            let mut pre_st: Vec<_> = self
                .pre
                .iter()
                .map(|l| l.new_state(&self.dev, &fault, kv_format))
                .collect();
            let mut core_st =
                self.core
                    .new_state_for_passes(num_passes, &self.dev, &fault, kv_format);
            let mut x = self.embed_merged_device(ids, None);
            let mut blocks = Vec::new();
            for (i, layer) in self.pre.iter().enumerate() {
                x = layer.forward(x, &mut blocks, &mut pre_st[i]);
            }
            let passes = self.core.forward_with_passes(
                num_passes,
                x,
                &blocks,
                None,
                |id, layer, hs, bs, msgs| {
                    let st = core_st
                        .visits
                        .get_mut(&id)
                        .expect("scheduled core pass visit");
                    layer.visit_fast(hs, bs, st, 0, msgs)
                },
            );
            let bad = read_fault(&fault);
            (
                passes.into_iter().map(|p| p.hidden).collect::<Vec<_>>(),
                bad,
            )
        };
        let (hiddens, bad) =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).map_err(|cause| {
                anyhow!("core_passes_tap failed: {}", panic_text(&*cause))
            })?;
        if let Some(flag) = bad {
            bail!("core_passes_tap encountered non-finite router logit {}", flag - 1);
        }
        Ok(hiddens)
    }

    fn probe_image_attention_inner(
        self: &Arc<Self>,
        ids: &[u32],
        image_rows: &[f32],
        key_range: std::ops::Range<usize>,
        query_range: std::ops::Range<usize>,
        pass0_only: bool,
    ) -> Result<Vec<AttnVisitMass>> {
        self.check_input(ids, image_rows)?;
        ensure!(
            key_range.start <= key_range.end && key_range.end <= ids.len(),
            "key_range {key_range:?} outside 0..{}",
            ids.len()
        );
        ensure!(
            query_range.start < query_range.end && query_range.end <= ids.len(),
            "query_range {query_range:?} outside 0..{}",
            ids.len()
        );
        let model = Arc::clone(self);
        let num_passes = if pass0_only {
            1
        } else {
            model.config().loop_config.num_passes
        };
        let call = || {
            let fault = fault_cell(&model.dev);
            let mut pre_st: Vec<_> = model
                .pre
                .iter()
                .map(|l| l.new_state(&model.dev, &fault, KvFormat::Bf16))
                .collect();
            let mut core_st = model.core.new_state_for_passes(
                num_passes,
                &model.dev,
                &fault,
                KvFormat::Bf16,
            );
            let mut post_st: Vec<_> = if pass0_only {
                Vec::new()
            } else {
                model
                    .post
                    .iter()
                    .map(|l| l.new_state(&model.dev, &fault, KvFormat::Bf16))
                    .collect()
            };
            let mut x = model.embed_merged(ids, image_rows);
            let mut blocks = Vec::new();
            let mut visits = Vec::new();

            for (i, layer) in model.pre.iter().enumerate() {
                match layer {
                    Outer::Full(fl) => {
                        let (nx, mean_head_mass, max_head_mass, per_head_mass) = fl.visit_fast_with_attn_mass(
                            x,
                            &mut blocks,
                            &mut pre_st[i],
                            0,
                            None,
                            key_range.clone(),
                            query_range.clone(),
                        );
                        x = nx;
                        visits.push(AttnVisitMass {
                            layer: fl.layer,
                            pass: 0,
                            mean_head_mass,
                            max_head_mass,
                            per_head_mass,
                        });
                    }
                    Outer::Sliding(_) => {
                        x = layer.forward(x, &mut blocks, &mut pre_st[i]);
                    }
                }
            }

            let passes = model.core.forward_with_passes(
                num_passes,
                x,
                &blocks,
                None,
                |id, layer, hs, bs, msgs| {
                    let st = core_st
                        .visits
                        .get_mut(&id)
                        .expect("scheduled core attn probe visit");
                    match layer {
                        crate::models::inkling2_loop::loop_core::CoreLayer::Full(fl) => {
                            let (nx, mean_head_mass, max_head_mass, per_head_mass) = fl.visit_fast_with_attn_mass(
                                hs,
                                bs,
                                st,
                                0,
                                msgs,
                                key_range.clone(),
                                query_range.clone(),
                            );
                            visits.push(AttnVisitMass {
                                layer: id.layer,
                                pass: id.pass,
                                mean_head_mass,
                                max_head_mass,
                                per_head_mass,
                            });
                            nx
                        }
                        crate::models::inkling2_loop::loop_core::CoreLayer::Sliding(_) => {
                            layer.visit_fast(hs, bs, st, 0, msgs)
                        }
                    }
                },
            );

            if !pass0_only {
                let last_pass = passes.into_iter().last().expect("at least one core pass");
                let mut px = last_pass.hidden;
                let mut pblocks = last_pass.blocks;
                for (i, layer) in model.post.iter().enumerate() {
                    match layer {
                        Outer::Full(fl) => {
                            let (nx, mean_head_mass, max_head_mass, per_head_mass) = fl.visit_fast_with_attn_mass(
                                px,
                                &mut pblocks,
                                &mut post_st[i],
                                0,
                                None,
                                key_range.clone(),
                                query_range.clone(),
                            );
                            px = nx;
                            visits.push(AttnVisitMass {
                                layer: fl.layer,
                                pass: 0,
                                mean_head_mass,
                                max_head_mass,
                                per_head_mass,
                            });
                        }
                        Outer::Sliding(_) => {
                            px = layer.forward(px, &mut pblocks, &mut post_st[i]);
                        }
                    }
                }
            }
            if let Some(flag) = read_fault(&fault) {
                panic!("router logit is non-finite, logit {}", flag - 1);
            }
            visits
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
            Ok(v) => Ok(v),
            Err(cause) => {
                let why = panic_text(&*cause);
                Err(anyhow!("probe_image_attention failed: {why}"))
            }
        }
    }

    /// Fresh caches for one sequence: every visit's state, and the one router
    /// fault cell all of them write, with global visits using `global_kv_format`.
    fn fresh_with_global_kv_format(&self, global_kv_format: KvFormat) -> Caches {
        let fault = fault_cell(&self.dev);
        Caches {
            pre: self
                .pre
                .iter()
                .map(|l| l.new_state(&self.dev, &fault, global_kv_format))
                .collect(),
            core: self.core.new_state_sharing_fault_with_kv_format(
                &self.dev,
                &fault,
                global_kv_format,
            ),
            post: self
                .post
                .iter()
                .map(|l| l.new_state(&self.dev, &fault, global_kv_format))
                .collect(),
            fault,
            #[cfg(test)]
            nan_input: false,
        }
    }

    pub(super) fn embed(&self, ids: &[u32]) -> Tensor<Bk, 2> {
        let h = self.config().hidden_size;
        let table =
            Weights::tensor(&self.root, &Slot::Embed.tensor_name()).expect("checked at open");
        let mut v = Vec::with_capacity(ids.len() * h);
        for &id in ids {
            let id = id as usize;
            v.extend(bf16_to_f32(&table.bytes[id * h * 2..(id + 1) * h * 2]));
        }
        let x = Tensor::<Bk, 2>::from_data(TensorData::new(v, [ids.len(), h]), &self.dev);
        rms_norm(x, self.embed_gain.clone(), self.config().rms_norm_eps)
    }

    /// The bound BF16 unembedding matrix (`[vocab_size, hidden_size]`), shared
    /// cheaply by handle clone with [`super::drafter::Drafter`].
    pub(super) fn unembed(&self) -> Bf16W {
        self.head
            .as_ref()
            .expect("MiniModel opened with open_pass0_only has no unembed head")
            .unembed
            .clone()
    }

    pub fn device(&self) -> &Dev {
        &self.dev
    }

    /// Release idle buffers held by CubeCL's exclusive pool back to CUDA across
    /// this model's binding stream, any lazy-bound streams, and the calling stream.
    pub fn memory_cleanup(&self) {
        self._cleanup.cleanup_now();
    }

    /// Current CubeCL pool `(bytes_in_use, bytes_reserved)` on the calling
    /// thread's stream (not a device-wide sum across unrelated streams).
    pub fn memory_usage_bytes(&self) -> Result<(u64, u64)> {
        use cubecl::Runtime;
        let u = cubecl::cuda::CudaRuntime::client(&self.dev)
            .memory_usage()
            .map_err(|e| anyhow!("MiniModel memory_usage: {e:?}"))?;
        Ok((u.bytes_in_use, u.bytes_reserved))
    }

    /// [`Self::embed`] with each placeholder's row replaced by the next of
    /// `image_rows`, one assignment per run of consecutive placeholders.
    /// Without placeholders this is [`Self::embed`]. Input is checked by the
    /// caller.
    fn embed_merged(&self, ids: &[u32], image_rows: &[f32]) -> Tensor<Bk, 2> {
        let mut x = self.embed(ids);
        if image_rows.is_empty() {
            return x;
        }
        let h = self.config().hidden_size;
        let image = self.image_token_id();
        let (mut i, mut used) = (0, 0);
        while i < ids.len() {
            if ids[i] != image {
                i += 1;
                continue;
            }
            let start = i;
            while i < ids.len() && ids[i] == image {
                i += 1;
            }
            let run = i - start;
            let rows = image_rows[used * h..(used + run) * h].to_vec();
            let v = Tensor::<Bk, 2>::from_data(TensorData::new(rows, [run, h]), &self.dev);
            x = x.slice_assign([start..i, 0..h], v);
            used += run;
        }
        debug_assert_eq!(used * h, image_rows.len());
        x
    }

    /// Embed `ids` on the device and substitute `image_rows` (already on the
    /// device, `[total_placeholders, hidden_size]` f32) at every run of image
    /// placeholders. Fast-paths pure-image calls with zero extra embed or copy.
    fn embed_merged_device(&self, ids: &[u32], image_rows: Option<Tensor<Bk, 2>>) -> Tensor<Bk, 2> {
        let Some(img) = image_rows else {
            return self.embed(ids);
        };
        let [total, h] = img.dims();
        if total == 0 {
            return self.embed(ids);
        }
        let image = self.image_token_id();
        if total == ids.len() && ids.iter().all(|&id| id == image) {
            return img;
        }
        let mut x = self.embed(ids);
        let (mut i, mut used) = (0, 0);
        while i < ids.len() {
            if ids[i] != image {
                i += 1;
                continue;
            }
            let start = i;
            while i < ids.len() && ids[i] == image {
                i += 1;
            }
            let run = i - start;
            let v = if used == 0 && run == total {
                img.clone()
            } else {
                img.clone().slice([used..used + run, 0..h])
            };
            x = x.slice_assign([start..i, 0..h], v);
            used += run;
        }
        debug_assert_eq!(used, total);
        x
    }

    /// Expected post-`embed_norm` token embedding RMS (`RMS(embed_norm)`), used
    /// to norm-match zero-training additive spans such as [`Self::shared_ear_isometry`].
    pub fn embed_rms(&self) -> f32 {
        self.embed_rms
    }

    /// Return (lazily initializing once on the model's CUDA device) the canonical
    /// GPU-resident Voxtral `L16` (`1280`) -> Mini (`hidden_size`) semi-orthogonal
    /// `TokAdd_Unif` projection matched to this model's [`Self::embed_rms`].
    pub fn shared_ear_isometry(&self) -> Result<Arc<super::shared_ear::OrthoIsometry<Bk>>> {
        let mut slot = self
            .shared_ear
            .lock()
            .map_err(|_| anyhow!("shared_ear mutex poisoned"))?;
        if let Some(iso) = slot.as_ref() {
            return Ok(Arc::clone(iso));
        }
        self._cleanup.track_current_stream();
        let _ear_err_cleanup = CudaPoolCleanupGuard::for_device(&self.dev);
        let iso = Arc::new(super::shared_ear::OrthoIsometry::new(
            super::shared_ear::VOXTRAL_ENC_DIM,
            self.config().hidden_size,
            self.embed_rms,
            super::shared_ear::CANONICAL_SEED,
            self.dev.clone(),
        )?);
        *slot = Some(Arc::clone(&iso));
        Ok(iso)
    }

    fn check_token_deltas(
        &self,
        ids: &[u32],
        has_images: bool,
        deltas: &[TokenDelta],
    ) -> Result<()> {
        let h = self.config().hidden_size;
        let image_id = self.image_token_id();
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(deltas.len());
        for (idx, d) in deltas.iter().enumerate() {
            let [n, cols] = d.rows.dims();
            ensure!(
                cols == h,
                "token delta {idx}: width {cols} != hidden_size {h}"
            );
            let end = d
                .start
                .checked_add(n)
                .ok_or_else(|| anyhow!("token delta {idx}: span overflow"))?;
            ensure!(
                end <= ids.len(),
                "token delta {idx}: span {}..{end} exceeds {} ids",
                d.start,
                ids.len()
            );
            if has_images {
                ensure!(
                    !ids[d.start..end].contains(&image_id),
                    "token delta {idx}: span {}..{end} overlaps an image placeholder",
                    d.start
                );
            }
            if n > 0 {
                ranges.push((d.start, end));
            }
        }
        ranges.sort_unstable();
        for w in ranges.windows(2) {
            ensure!(
                w[0].1 <= w[1].0,
                "overlapping token delta spans {}..{} and {}..{}",
                w[0].0,
                w[0].1,
                w[1].0,
                w[1].1
            );
        }
        Ok(())
    }

    fn embed_merged_with_deltas(
        &self,
        ids: &[u32],
        image_rows: &[f32],
        deltas: &[TokenDelta],
    ) -> Tensor<Bk, 2> {
        let mut x = self.embed_merged(ids, image_rows);
        if deltas.is_empty() {
            return x;
        }
        let h = self.config().hidden_size;
        for d in deltas {
            let [run, _] = d.rows.dims();
            if run == 0 {
                continue;
            }
            let end = d.start + run;
            let cur = x.clone().slice([d.start..end, 0..h]);
            x = x.slice_assign([d.start..end, 0..h], cur + d.rows.clone());
        }
        x
    }

    /// The whole forward of `ids` (with `image_rows` at its placeholders and
    /// optional additive `deltas` on token spans) through `caches`, and the
    /// head on the last `rows` rows. Input is checked by the caller.
    fn forward(
        &self,
        ids: &[u32],
        image_rows: &[f32],
        deltas: &[TokenDelta],
        caches: &mut Caches,
        rows: usize,
        taps: Option<(&TapPoints, &mut Vec<Tensor<Bk, 2>>)>,
        steer: Option<&DeviceSteer>,
        learned_post: Option<&super::multi_learn::PostMxfp8Stack>,
    ) -> Logits {
        prof::at(usize::MAX, 0);
        let x = prof::span("embed", &self.dev, || {
            self.embed_merged_with_deltas(ids, image_rows, deltas)
        });
        #[cfg(test)]
        let x = if std::mem::take(&mut caches.nan_input) {
            x.mul_scalar(f32::NAN)
        } else {
            x
        };
        self.layer_rows(
            x,
            Vec::new(),
            rows,
            &mut SingleCaches {
                caches,
                learned_post,
            },
            taps,
            steer.map(SteerApply::Single),
        )
    }

    /// The same forward taking already-projected device image features.
    fn forward_device_images(
        &self,
        ids: &[u32],
        image_rows: Option<Tensor<Bk, 2>>,
        caches: &mut Caches,
        rows: usize,
        taps: Option<(&TapPoints, &mut Vec<Tensor<Bk, 2>>)>,
        steer: Option<&DeviceSteer>,
        learned_post: Option<&super::multi_learn::PostMxfp8Stack>,
    ) -> Logits {
        prof::at(usize::MAX, 0);
        let x = prof::span("embed", &self.dev, || {
            self.embed_merged_device(ids, image_rows)
        });
        #[cfg(test)]
        let x = if std::mem::take(&mut caches.nan_input) {
            x.mul_scalar(f32::NAN)
        } else {
            x
        };
        self.layer_rows(
            x,
            Vec::new(),
            rows,
            &mut SingleCaches {
                caches,
                learned_post,
            },
            taps,
            steer.map(SteerApply::Single),
        )
    }

    fn layer_rows(
        &self,
        mut x: Tensor<Bk, 2>,
        mut blocks: Vec<Tensor<Bk, 2>>,
        rows: usize,
        caches: &mut impl VisitCaches,
        taps: Option<(&TapPoints, &mut Vec<Tensor<Bk, 2>>)>,
        steer: Option<SteerApply<'_>>,
    ) -> Logits {
        let [n, h] = x.dims();
        let mut seen: BTreeMap<CacheId, Tensor<Bk, 2>> = BTreeMap::new();
        let points = taps.as_ref().map(|(p, _)| *p);
        for (i, layer) in self.pre.iter().enumerate() {
            prof::at(layer.layer(), 0);
            x = caches.outer(true, i, layer, x, &mut blocks);
            let id = CacheId {
                layer: layer.layer(),
                pass: 0,
            };
            if points.is_some_and(|p| p.after.contains(&id)) {
                seen.insert(id, x.clone());
            }
        }
        let mut passes = self
            .core
            .forward_with(x, &blocks, None, |id, layer, x, bs, msgs| {
                let mut out = caches.core(id, layer, x, bs, msgs);
                match steer {
                    Some(SteerApply::Single(s)) if id == s.target => {
                        out = s.apply(out);
                    }
                    Some(SteerApply::Grouped(gs)) => {
                        if let Some(g) = gs.iter().find(|entry| entry.target == id) {
                            let step = match &g.gate {
                                Some((w, b, has_gate)) => {
                                    let z = (out.clone() * w.clone()).sum_dim(1) + b.clone();
                                    let sig = sigmoid(z);
                                    let scale = has_gate.clone() * sig
                                        + (has_gate.clone().mul_scalar(-1.0).add_scalar(1.0));
                                    scale * g.delta.clone()
                                }
                                None => g.delta.clone(),
                            };
                            out = out + step;
                        }
                    }
                    _ => {}
                }
                if points.is_some_and(|p| p.after.contains(&id)) {
                    seen.insert(id, out.clone());
                }
                out
            });
        let last = passes.pop().expect("at least one core pass");
        let (mut x, mut blocks) = (last.hidden, last.blocks);
        for (i, layer) in self.post.iter().enumerate() {
            prof::at(layer.layer(), 0);
            x = caches.outer(false, i, layer, x, &mut blocks);
        }
        prof::at(usize::MAX, 0);
        // The head needs only the requested trailing rows unless taps are requested.
        let tail = |v: Tensor<Bk, 2>| {
            if rows == n {
                v
            } else {
                v.slice([n - rows..n, 0..h])
            }
        };
        let head = self
            .head
            .as_ref()
            .expect("MiniModel opened with open_pass0_only cannot run full logits; use open()");
        let logits = match taps {
            None => head.forward(blocks.into_iter().map(tail).collect(), tail(x)),
            Some((points, out)) => {
                let y = head.normed(blocks, x);
                *out = points
                    .after
                    .iter()
                    .map(|id| seen.remove(id).expect("a tapped visit ran"))
                    .collect();
                out.push(y.clone());
                head.logits(tail(y))
            }
        };
        let values = logits.into_data().convert::<f32>().to_vec().expect("f32");
        Logits {
            rows,
            vocab: head.vocab,
            values,
        }
    }
}

/// Where a forward's hidden states are read for a drafter: the outputs of these
/// visits, which are the inputs of the logical visits the drafter names, then
/// the normed final state.
pub struct TapPoints {
    after: Vec<CacheId>,
}

impl TapPoints {
    /// `ids` as a release lists them: logical visits, each read at its input,
    /// then the number of visits for the normed final state. A visit whose
    /// input is not the previous visit's output (a pass's first), or one after
    /// the core, is refused.
    pub fn new(t: &Inkling2LoopTextConfig, ids: &[usize]) -> Result<TapPoints> {
        let schedule = Schedule::of(t);
        let visits = schedule.visits();
        let (last, inner) = ids.split_last().context("no tapped visits")?;
        ensure!(
            *last == visits.len(),
            "the last tap is {last}, the model has {} visits",
            visits.len()
        );
        let after = inner
            .iter()
            .map(|&v| {
                ensure!(v > 0 && v < visits.len(), "no visit {v} with one before it");
                let (prev, this) = (&visits[v - 1], &visits[v]);
                ensure!(
                    this.segment != Segment::PostLoop && prev.cache.pass == this.cache.pass,
                    "visit {v} does not start from visit {}'s output",
                    v - 1
                );
                Ok(prev.cache)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(TapPoints { after })
    }

    /// Tap arbitrary `PreLoop` or `Core` visits by their `(layer, pass)`
    /// [`CacheId`], plus the normed final state appended last. Rejects
    /// duplicates and visits outside `PreLoop`/`Core` (such as `PostLoop`,
    /// which `layer_rows` does not record in `seen`).
    pub fn after_visits(t: &Inkling2LoopTextConfig, ids: &[CacheId]) -> Result<TapPoints> {
        let schedule = Schedule::of(t);
        let valid: std::collections::BTreeSet<CacheId> = schedule
            .visits()
            .iter()
            .filter(|v| v.segment != Segment::PostLoop)
            .map(|v| v.cache)
            .collect();
        let mut seen = std::collections::BTreeSet::new();
        for &id in ids {
            ensure!(
                valid.contains(&id),
                "tap {:?} is not a PreLoop or Core visit in this model",
                id
            );
            ensure!(seen.insert(id), "duplicate tap visit {:?}", id);
        }
        Ok(TapPoints {
            after: ids.to_vec(),
        })
    }
}

type HiddenRows = Tensor<Bk, 2>;
use super::loop_core::CoreLayer;

trait VisitCaches {
    fn outer(
        &mut self,
        pre: bool,
        index: usize,
        layer: &Outer,
        x: HiddenRows,
        blocks: &mut Vec<HiddenRows>,
    ) -> HiddenRows;
    fn core(
        &mut self,
        id: CacheId,
        layer: &CoreLayer,
        x: HiddenRows,
        blocks: &mut Vec<HiddenRows>,
        messages: Option<&Tensor<Bk, 3>>,
    ) -> HiddenRows;
}
struct SingleCaches<'a> {
    caches: &'a mut Caches,
    learned_post: Option<&'a super::multi_learn::PostMxfp8Stack>,
}
impl VisitCaches for SingleCaches<'_> {
    fn outer(
        &mut self,
        pre: bool,
        index: usize,
        layer: &Outer,
        x: HiddenRows,
        blocks: &mut Vec<HiddenRows>,
    ) -> HiddenRows {
        if !pre {
            if let Some(bank) = self.learned_post.and_then(|lp| lp.bank_for_post_idx(index)) {
                return match layer {
                    Outer::Sliding(sl) => sl.visit_rows_fast_with_bank(
                        x,
                        blocks,
                        &mut self.caches.post[index],
                        None,
                        Some(bank),
                    ),
                    Outer::Full(fl) => {
                        fl.visit_rows_fast_with_tail(
                            x,
                            blocks,
                            &mut self.caches.post[index],
                            0,
                            Some(bank),
                        )
                        .0
                    }
                };
            }
        }
        layer.forward(
            x,
            blocks,
            &mut (if pre {
                &mut self.caches.pre
            } else {
                &mut self.caches.post
            })[index],
        )
    }
    fn core(
        &mut self,
        id: CacheId,
        layer: &CoreLayer,
        x: HiddenRows,
        blocks: &mut Vec<HiddenRows>,
        messages: Option<&Tensor<Bk, 3>>,
    ) -> HiddenRows {
        layer.visit_fast(
            x,
            blocks,
            self.caches
                .core
                .visits
                .get_mut(&id)
                .expect("scheduled core visit"),
            0,
            messages,
        )
    }
}

/// Every layer visit's state.
struct Caches {
    pre: Vec<State>,
    core: CoreState,
    post: Vec<State>,
    /// The router fault cell every visit above writes. A sequence owns it:
    /// another session over the same model has its own, and [`MiniSession::reset`]
    /// replaces it with the caches.
    fault: FaultCell,
    /// Test only: the next forward multiplies its embedded input by NaN, so
    /// the first layer's router sees non-finite logits by the ordinary path.
    #[cfg(test)]
    nan_input: bool,
}

impl Caches {
    fn states(&mut self) -> impl Iterator<Item = &mut State> {
        self.pre
            .iter_mut()
            .chain(self.core.visits.values_mut())
            .chain(self.post.iter_mut())
    }

    fn fork(&self, dev: &Dev) -> Caches {
        let fault = fault_cell(dev);
        Caches {
            pre: self.pre.iter().map(|st| st.fork(&fault)).collect(),
            core: self.core.fork(&fault),
            post: self.post.iter().map(|st| st.fork(&fault)).collect(),
            fault,
            #[cfg(test)]
            nan_input: false,
        }
    }

    /// The panic of `Route::picks`, after a forward: a set cell is a non-finite router logit somewhere in
    /// the call. The read is a sync; the head has already synced by then.
    fn check_router(&self) {
        if let Some(flag) = read_fault(&self.fault) {
            panic!("router logit is non-finite, logit {}", flag - 1);
        }
    }
}

/// Diagnostic: what one layer visit carries, read back from the device and
/// digested. Two visits carry the same bits exactly when these are equal.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisitDigest {
    pub id: CacheId,
    /// Positions seen, and the absolute positions of the keys and values held.
    pub pos: usize,
    pub base: usize,
    pub end: usize,
    /// Whether every value below is finite.
    pub finite: bool,
    /// BLAKE3 of the stored bytes (with dtype and shape) of the keys, the
    /// values and the four convolution tails.
    pub parts: [String; 6],
}

impl VisitDigest {
    fn of(id: CacheId, s: &State) -> Result<VisitDigest> {
        let mut finite = true;
        let mut digest = |t: Option<Tensor<Bk, 2>>| -> Result<String> {
            let Some(t) = t else { return Ok(String::new()) };
            let d = t.into_data();
            let mut h = blake3::Hasher::new();
            h.update(format!("{:?} {:?}\n", d.dtype, d.shape).as_bytes());
            h.update(d.as_bytes());
            let v: Vec<f32> = d
                .convert::<f32>()
                .to_vec()
                .map_err(|e| anyhow!("read a carried state: {e:?}"))?;
            finite &= v.iter().all(|x| x.is_finite());
            Ok(h.finalize().to_hex().to_string())
        };
        let parts = [
            digest(s.kv.keys())?,
            digest(s.kv.values())?,
            digest(Some(s.conv[0].clone()))?,
            digest(Some(s.conv[1].clone()))?,
            digest(Some(s.conv[2].clone()))?,
            digest(Some(s.conv[3].clone()))?,
        ];
        Ok(VisitDigest {
            id,
            pos: s.pos,
            base: s.kv.base(),
            end: s.kv.end(),
            finite,
            parts,
        })
    }
}

/// One token sequence over a shared [`MiniModel`]: its own state for every
/// layer visit and its own position.
pub struct MiniSession {
    model: Arc<MiniModel>,
    caches: Caches,
    global_kv_format: KvFormat,
    position: usize,
    poisoned: bool,
    /// Tokens of the last call that [`MiniSession::retract`] may still take back.
    open: usize,
    /// Optional on-device residual steering applied during ordinary `append`/`prefill`/`decode`.
    steer: Option<DeviceSteer>,
    /// Optional per-session mutable post-core MXFP8 stack (`L20..L22`, `L23` frozen).
    learned_post: Option<super::multi_learn::PostMxfp8Stack>,
    /// Bounded self-contained outgoing-token anchors (`<= 8` rows each) for KL voice anchoring.
    outgoing_anchors: std::collections::VecDeque<super::multi_learn::MultiAnchor>,
    /// Buffered outgoing decode rows awaiting sealing into an 8-row `MultiAnchor`.
    pending_anchor_x: Vec<Tensor<Bk, 2>>,
    pending_anchor_blocks: Vec<Vec<Tensor<Bk, 2>>>,
    pending_anchor_max: usize,
    // Declared last so caches, steering, learned post-core weights, and anchors
    // drop before reclaiming their CubeCL pool slabs.
    _cleanup: CudaPoolCleanupGuard,
}

impl MiniSession {
    /// A fresh sequence at position 0 against `model`'s warm weights, using
    /// BF16 global KV caches by default.
    pub fn new(model: Arc<MiniModel>) -> MiniSession {
        Self::with_global_kv_format(model, KvFormat::Bf16)
    }

    /// A fresh sequence at position 0 against `model`'s warm weights, storing
    /// global (full-attention) KV cache segments in `format` while keeping
    /// sliding-window KV caches in BF16.
    pub fn with_global_kv_format(model: Arc<MiniModel>, format: KvFormat) -> MiniSession {
        let cleanup = CudaPoolCleanupGuard::for_device(&model.dev);
        let caches = model.fresh_with_global_kv_format(format);
        MiniSession {
            model,
            caches,
            global_kv_format: format,
            position: 0,
            poisoned: false,
            open: 0,
            steer: None,
            learned_post: None,
            outgoing_anchors: std::collections::VecDeque::new(),
            pending_anchor_x: Vec::new(),
            pending_anchor_blocks: Vec::new(),
            pending_anchor_max: 0,
            _cleanup: cleanup,
        }
    }

    /// Configure (or clear with `None`) an on-device core steering vector
    /// applied during ordinary [`Self::append`], [`Self::prefill`],
    /// [`Self::decode`], and image appends. Uploads `[1, hidden]` once to the
    /// device; `None` has zero runtime cost and preserves bit-exact parity.
    pub fn set_steer(&mut self, steer: Option<&SteerSpec>) -> Result<()> {
        self._cleanup.track_current_stream();
        self.steer = match steer {
            None => None,
            Some(s) => Some(DeviceSteer::from_spec(&self.model, s)?),
        };
        Ok(())
    }

    /// Active steering specification on this session, if any.
    pub fn steer(&self) -> Option<&SteerSpec> {
        self.steer.as_ref().map(|s| &s.spec)
    }

    /// Copy-on-write fork of this session at its current position against the
    /// same warm [`MiniModel`]. Full KV segments are shared in O(1) via
    /// `Arc::clone` with zero VRAM duplication, and subsequent grouped decode
    /// calls automatically batch the shared global KV prefix across forked
    /// sessions. Any later append or retract into a shared segment clones only
    /// that trailing segment on the device before mutating it.
    pub fn fork(&self) -> Result<MiniSession> {
        ensure!(
            !self.poisoned,
            "cannot fork a poisoned MiniSession; reset it first"
        );
        ensure!(
            self.learned_post.is_none(),
            "cannot fork a MiniSession with an active mutable LearnedTail into a shared prefix cache"
        );
        let cleanup = CudaPoolCleanupGuard::for_device(&self.model.dev);
        Ok(MiniSession {
            model: Arc::clone(&self.model),
            caches: self.caches.fork(&self.model.dev),
            global_kv_format: self.global_kv_format,
            position: self.position,
            poisoned: false,
            open: 0,
            steer: self.steer.clone(),
            learned_post: None,
            outgoing_anchors: std::collections::VecDeque::new(),
            pending_anchor_x: Vec::new(),
            pending_anchor_blocks: Vec::new(),
            pending_anchor_max: 0,
            _cleanup: cleanup,
        })
    }

    /// Enable per-session native post-core MXFP8 online learning on this session
    /// (idempotent; clones `L20..L22` packed codes `~2.92 GiB`, keeping `L23` and
    /// `L0..L19` frozen zero-copy on `Arc<MiniModel>`).
    pub fn enable_learning(&mut self) -> Result<()> {
        if self.learned_post.is_none() {
            self._cleanup.track_current_stream();
            self.learned_post = Some(super::multi_learn::PostMxfp8Stack::new_post_l20_l22(
                &self.model,
            )?);
        }
        Ok(())
    }

    /// True when this session owns a per-session mutable [`super::multi_learn::PostMxfp8Stack`].
    pub fn is_learning(&self) -> bool {
        self.learned_post.is_some()
    }

    pub fn learned_post(&self) -> Option<&super::multi_learn::PostMxfp8Stack> {
        self.learned_post.as_ref()
    }

    pub fn outgoing_anchor_count(&self) -> usize {
        self.outgoing_anchors.len() + usize::from(!self.pending_anchor_x.is_empty())
    }

    /// Export only experts across trainable post-core layers (`L20..L22`) whose MXFP8
    /// bytes moved relative to the frozen base model.
    pub fn export_changed_experts(&self) -> Result<Vec<super::learn::LearnedMxfp8Expert>> {
        let lp = self
            .learned_post
            .as_ref()
            .context("export_changed_experts requires enable_learning()")?;
        lp.export_changed_experts()
    }

    /// Upload persisted per-expert MXFP8 overrides (`L20..L22`, or legacy `L23`) into this
    /// session's mutable [`super::multi_learn::PostMxfp8Stack`] (enabling learning if needed,
    /// without touching the shared frozen [`MiniModel`]).
    pub fn load_learned_experts(
        &mut self,
        overrides: &[super::learn::LearnedMxfp8Expert],
    ) -> Result<usize> {
        self.enable_learning()?;
        self.learned_post
            .as_mut()
            .expect("checked learned_post")
            .load_expert_overrides(overrides)
    }

    fn seal_pending_anchor(&mut self) -> Result<()> {
        if self.pending_anchor_x.is_empty() {
            return Ok(());
        }
        let max_anchors = self.pending_anchor_max;
        let xs = std::mem::take(&mut self.pending_anchor_x);
        let bs = std::mem::take(&mut self.pending_anchor_blocks);
        if max_anchors == 0 {
            return Ok(());
        }
        let Some(lp) = self.learned_post.as_ref() else {
            return Ok(());
        };
        let n_rows = xs.len();
        let x_bf16 = if n_rows == 1 {
            xs.into_iter().next().unwrap()
        } else {
            Tensor::cat(xs, 0)
        };
        let n_blocks = bs.first().map_or(0, Vec::len);
        let mut blocks_bf16 = Vec::with_capacity(n_blocks);
        for bi in 0..n_blocks {
            let col: Vec<Tensor<Bk, 2>> = bs.iter().map(|row_b| row_b[bi].clone()).collect();
            let cat = if col.len() == 1 {
                col.into_iter().next().unwrap()
            } else {
                Tensor::cat(col, 0)
            };
            blocks_bf16.push(cat);
        }
        let cap = super::multi_learn::PostCapture { blocks_bf16, x_bf16 };
        let rows: Vec<usize> = (0..n_rows).collect();
        let anchor = lp.record_anchor(cap, &rows)?;
        self.outgoing_anchors.push_back(anchor);
        while self.outgoing_anchors.len() > max_anchors {
            self.outgoing_anchors.pop_front();
        }
        Ok(())
    }

    /// Minimum number of leading full global KV segments shared by pointer
    /// identity (`Arc::ptr_eq`) between `self` and `other` across all global
    /// attention visits.
    pub fn shared_global_kv_pages(&self, other: &MiniSession) -> usize {
        if !Arc::ptr_eq(&self.model, &other.model) {
            return 0;
        }
        let pre = self
            .model
            .pre
            .iter()
            .zip(self.caches.pre.iter().zip(&other.caches.pre))
            .filter(|(l, _)| matches!(l, Outer::Full(_)))
            .map(|(_, (a, b))| a.kv.shared_prefix_pages(&b.kv));
        let core = self
            .caches
            .core
            .visits
            .iter()
            .filter(|(id, _)| {
                matches!(
                    self.model.config().attn_kind(id.layer),
                    crate::models::inkling2_loop::config::AttnKind::Global
                )
            })
            .map(|(id, a)| {
                other
                    .caches
                    .core
                    .visits
                    .get(id)
                    .map_or(0, |b| a.kv.shared_prefix_pages(&b.kv))
            });
        let post = self
            .model
            .post
            .iter()
            .zip(self.caches.post.iter().zip(&other.caches.post))
            .filter(|(l, _)| matches!(l, Outer::Full(_)))
            .map(|(_, (a, b))| a.kv.shared_prefix_pages(&b.kv));
        pre.chain(core).chain(post).min().unwrap_or(0)
    }

    /// Deduplicated physical page count per global attention visit across
    /// `sessions` (maximum across global visits), counting each `Arc`-shared
    /// segment once. Matches the per-visit page unit used by Drive's shared
    /// KV admission budget.
    pub fn unique_global_kv_pages(sessions: &[&MiniSession]) -> usize {
        use super::attend::Kv;
        let Some(first) = sessions.first() else {
            return 0;
        };
        let mut max_pages = 0usize;
        for (idx, layer) in first.model.pre.iter().enumerate() {
            if matches!(layer, Outer::Full(_)) {
                let kvs: Vec<&Kv> = sessions.iter().map(|s| &s.caches.pre[idx].kv).collect();
                max_pages = max_pages.max(Kv::unique_allocated_pages(&kvs));
            }
        }
        for id in first.caches.core.visits.keys() {
            if matches!(
                first.model.config().attn_kind(id.layer),
                crate::models::inkling2_loop::config::AttnKind::Global
            ) {
                let kvs: Vec<&Kv> = sessions
                    .iter()
                    .filter_map(|s| s.caches.core.visits.get(id).map(|st| &st.kv))
                    .collect();
                max_pages = max_pages.max(Kv::unique_allocated_pages(&kvs));
            }
        }
        for (idx, layer) in first.model.post.iter().enumerate() {
            if matches!(layer, Outer::Full(_)) {
                let kvs: Vec<&Kv> = sessions.iter().map(|s| &s.caches.post[idx].kv).collect();
                max_pages = max_pages.max(Kv::unique_allocated_pages(&kvs));
            }
        }
        max_pages
    }

    /// Whether any global attention visit in this session holds a partially
    /// filled trailing segment shared with another forked session.
    pub fn trailing_global_kv_shared(&self) -> bool {
        let pre = self
            .model
            .pre
            .iter()
            .zip(&self.caches.pre)
            .any(|(l, st)| matches!(l, Outer::Full(_)) && st.kv.trailing_segment_shared());
        let core = self.caches.core.visits.iter().any(|(id, st)| {
            matches!(
                self.model.config().attn_kind(id.layer),
                crate::models::inkling2_loop::config::AttnKind::Global
            ) && st.kv.trailing_segment_shared()
        });
        let post = self
            .model
            .post
            .iter()
            .zip(&self.caches.post)
            .any(|(l, st)| matches!(l, Outer::Full(_)) && st.kv.trailing_segment_shared());
        pre || core || post
    }

    /// Storage format configured for this session's global (full-attention) KV caches.
    pub fn global_kv_format(&self) -> KvFormat {
        self.global_kv_format
    }

    /// Bytes currently allocated on the device by all global (full-attention)
    /// visits' KV cache segments in this session.
    pub fn global_kv_bytes(&self) -> usize {
        let pre: usize = self
            .model
            .pre
            .iter()
            .zip(&self.caches.pre)
            .filter(|(l, _)| matches!(l, Outer::Full(_)))
            .map(|(_, st)| st.kv.allocated_bytes())
            .sum();
        let core = self.model.core.global_kv_bytes(&self.caches.core);
        let post: usize = self
            .model
            .post
            .iter()
            .zip(&self.caches.post)
            .filter(|(l, _)| matches!(l, Outer::Full(_)))
            .map(|(_, st)| st.kv.allocated_bytes())
            .sum();
        pre + core + post
    }

    /// Bytes currently allocated on the device by all sliding-window visits' KV
    /// cache segments in this session.
    pub fn sliding_kv_bytes(&self) -> usize {
        let pre: usize = self
            .model
            .pre
            .iter()
            .zip(&self.caches.pre)
            .filter(|(l, _)| matches!(l, Outer::Sliding(_)))
            .map(|(_, st)| st.kv.allocated_bytes())
            .sum();
        let core = self.model.core.sliding_kv_bytes(&self.caches.core);
        let post: usize = self
            .model
            .post
            .iter()
            .zip(&self.caches.post)
            .filter(|(l, _)| matches!(l, Outer::Sliding(_)))
            .map(|(_, st)| st.kv.allocated_bytes())
            .sum();
        pre + core + post
    }

    pub fn model(&self) -> &Arc<MiniModel> {
        &self.model
    }

    /// Tokens this session has attended to.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Whether a failed call left the caches partly updated; only
    /// [`Self::reset`] clears it.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Drop every cache and pending anchor buffer and return to position 0,
    /// immediately releasing the replaced cache slabs back to CUDA. Model
    /// weights, `global_kv_format`, `steer`, `learned_post`, and sealed
    /// `outgoing_anchors` are intentionally preserved.
    pub fn reset(&mut self) {
        self.caches = self
            .model
            .fresh_with_global_kv_format(self.global_kv_format);
        self.position = 0;
        self.poisoned = false;
        self.open = 0;
        self.pending_anchor_x.clear();
        self.pending_anchor_blocks.clear();
        self._cleanup.track_current_stream();
        self._cleanup.cleanup_now();
    }

    /// The state identities this session holds, in execution order.
    pub fn cache_ids(&self) -> Vec<CacheId> {
        let mut ids: Vec<CacheId> = self
            .model
            .pre
            .iter()
            .map(|l| CacheId {
                layer: l.layer(),
                pass: 0,
            })
            .collect();
        ids.extend(self.caches.core.visits.keys().copied());
        ids.extend(self.model.post.iter().map(|l| CacheId {
            layer: l.layer(),
            pass: 0,
        }));
        ids
    }

    /// Diagnostic: every visit's carried state, digested, in
    /// [`Self::cache_ids`] order. Reads the device; changes nothing.
    #[doc(hidden)]
    pub fn state_digests(&self) -> Result<Vec<VisitDigest>> {
        let c = &self.caches;
        let states = c.pre.iter().chain(c.core.visits.values()).chain(&c.post);
        let ids = self.cache_ids();
        ensure!(
            ids.len() == states.clone().count(),
            "{} visits for {} identities",
            states.count(),
            ids.len()
        );
        ids.into_iter()
            .zip(states)
            .map(|(id, s)| VisitDigest::of(id, s))
            .collect()
    }

    /// Attend to `ids` after everything already seen and return the logits of
    /// the requested rows. A prompt and a single decoded token are the same
    /// call.
    ///
    /// Text only: an image placeholder among `ids` is embedded as its own
    /// table row. [`Self::append_with_image_rows`] puts features there.
    pub fn append(&mut self, ids: &[u32], rows: Rows) -> Result<Logits> {
        self.run(ids, None, &[], rows, None, false)
    }

    /// Attend to `ids`, optionally routing the final layer's MoE through a
    /// per-session mutable [`super::learn::LearnedTail`], and return both the
    /// requested trailing logits and the lightweight Layer-23 capture needed
    /// for incoming-token online learning, frozen comparison, and anchoring.
    /// Run frozen layers `0..(core_end + start_post_idx)` and capture `(blocks, x)` entering `post[start_post_idx]`.
    pub fn append_capture_at_post_idx(
        &mut self,
        ids: &[u32],
        start_post_idx: usize,
    ) -> Result<(Vec<Tensor<Bk, 2>>, Tensor<Bk, 2>)> {
        ensure!(!ids.is_empty(), "append needs at least one token");
        let model = &self.model;
        ensure!(start_post_idx < model.post.len(), "start_post_idx out of range");
        let caches = &mut self.caches;
        let mut x = model.embed(ids);
        let mut blocks = Vec::new();
        let mut single = SingleCaches {
            caches,
            learned_post: None,
        };
        for (i, layer) in model.pre.iter().enumerate() {
            x = single.outer(true, i, layer, x, &mut blocks);
        }
        let mut passes = model
            .core
            .forward_with(x, &blocks, None, |id, layer, x, bs, msgs| {
                single.core(id, layer, x, bs, msgs)
            });
        let last = passes.pop().expect("at least one core pass");
        let (mut x, mut blocks) = (last.hidden, last.blocks);
        for (i, layer) in model.post[..start_post_idx].iter().enumerate() {
            x = single.outer(false, i, layer, x, &mut blocks);
        }
        Ok((blocks, x))
    }

    pub fn append_with_tail_capture(
        &mut self,
        ids: &[u32],
        rows: Rows,
        tail: Option<&super::learn::LearnedTail>,
    ) -> Result<(Logits, super::learn::LastLayerCapture)> {
        if self.poisoned {
            bail!("this session failed mid-forward and must be reset and replayed");
        }
        ensure!(!ids.is_empty(), "append needs at least one token");
        let limit = self.model.embedding_rows();
        if let Some((i, &id)) = ids
            .iter()
            .enumerate()
            .find(|(_, id)| **id as usize >= limit)
        {
            bail!("token {i} is id {id}, the embedding has {limit} rows");
        }
        let rows_n = match rows {
            Rows::Last => 1,
            Rows::Tail(n) => {
                ensure!(
                    (1..=MAX_LOGIT_ROWS).contains(&n) && n <= ids.len(),
                    "Rows::Tail({n}): want 1..={} and at most the call's {} tokens",
                    MAX_LOGIT_ROWS,
                    ids.len()
                );
                n
            }
        };
        let model = &self.model;
        let head = model.head_ref()?;
        let n_post = model.post.len();
        ensure!(n_post > 0, "model has no post-core layers");
        let tail_bank = tail.map(|t| t.bank());
        let dev_steer = self.steer.as_ref();
        let caches = &mut self.caches;
        let call = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let n = ids.len();
            let h = model.cfg.text_config.hidden_size;
            let mut x = model.embed(ids);
            let mut blocks = Vec::new();
            let mut single = SingleCaches {
                caches,
                learned_post: None,
            };
            for (i, layer) in model.pre.iter().enumerate() {
                x = single.outer(true, i, layer, x, &mut blocks);
            }
            let mut passes = model
                .core
                .forward_with(x, &blocks, None, |id, layer, x, bs, msgs| {
                    let mut out = single.core(id, layer, x, bs, msgs);
                    if let Some(s) = dev_steer {
                        if id == s.target {
                            out = s.apply(out);
                        }
                    }
                    out
                });
            let last = passes.pop().expect("at least one core pass");
            let (mut x, mut blocks) = (last.hidden, last.blocks);
            for (i, layer) in model.post[..n_post - 1].iter().enumerate() {
                x = single.outer(false, i, layer, x, &mut blocks);
            }
            let last_idx = n_post - 1;
            let last_layer = match &model.post[last_idx] {
                Outer::Full(fl) => fl,
                Outer::Sliding(_) => panic!("final post-core layer is not FullLayer"),
            };
            let (out, step_cap) = last_layer.visit_rows_fast_with_tail(
                x,
                &mut blocks,
                &mut single.caches.post[last_idx],
                0,
                tail_bank,
            );
            if let Some(flag) = read_fault(&single.caches.fault) {
                panic!("router logit is non-finite, logit {}", flag - 1);
            }
            let tail_slice = |v: Tensor<Bk, 2>| {
                if rows_n == n {
                    v
                } else {
                    v.slice([n - rows_n..n, 0..h])
                }
            };
            let logits_t = head.forward(
                blocks.iter().cloned().map(tail_slice).collect(),
                tail_slice(out.clone()),
            );
            let values = logits_t.into_data().convert::<f32>().to_vec().expect("f32");
            let logits = Logits {
                rows: rows_n,
                vocab: head.vocab,
                values,
            };
            let capture = super::learn::LastLayerCapture {
                mn: step_cap.mn,
                residual: step_cap.residual,
                pre_conv_hist: step_cap.pre_conv_hist,
                route: step_cap.route,
                blocks,
                out: step_cap.out,
            };
            (logits, capture)
        }));
        match call {
            Ok(pair) => {
                self.position += ids.len();
                self.open = 0;
                Ok(pair)
            }
            Err(cause) => {
                self.poisoned = true;
                Err(anyhow!(
                    "MiniSession::append_with_tail_capture failed: {}",
                    panic_text(&*cause)
                ))
            }
        }
    }

    /// Attend to `ids` (with optional image rows and/or additive token deltas),
    /// routing layer 23 through this session's attached [`super::learn::LearnedTail`]
    /// when enabled, and returning `(logits, capture)`.
    pub fn append_with_images_deltas_and_tail_capture(
        &mut self,
        ids: &[u32],
        image_rows: Option<&[f32]>,
        deltas: &[TokenDelta],
        rows: Rows,
    ) -> Result<(Logits, super::learn::LastLayerCapture)> {
        if self.poisoned {
            bail!("this session failed mid-forward and must be reset and replayed");
        }
        let image_rows = match image_rows {
            Some(r) => {
                self.model.check_input(ids, r)?;
                r
            }
            None => {
                ensure!(!ids.is_empty(), "append needs at least one token");
                let limit = self.model.embedding_rows();
                if let Some((i, &id)) = ids
                    .iter()
                    .enumerate()
                    .find(|(_, id)| **id as usize >= limit)
                {
                    bail!("token {i} is id {id}, the embedding has {limit} rows");
                }
                &[]
            }
        };
        if !deltas.is_empty() {
            self.model
                .check_token_deltas(ids, !image_rows.is_empty(), deltas)?;
        }
        let rows_n = match rows {
            Rows::Last => 1,
            Rows::Tail(n) => {
                ensure!(
                    (1..=MAX_LOGIT_ROWS).contains(&n) && n <= ids.len(),
                    "Rows::Tail({n}): want 1..={} and at most the call's {} tokens",
                    MAX_LOGIT_ROWS,
                    ids.len()
                );
                n
            }
        };
        let model = &self.model;
        let head = model.head_ref()?;
        let n_post = model.post.len();
        ensure!(n_post > 0, "model has no post-core layers");
        let lp_ref = self.learned_post.as_ref();
        let tail_bank = lp_ref.and_then(|t| t.bank_for_post_idx(self.model.post.len().saturating_sub(1)));
        let dev_steer = self.steer.as_ref();
        let caches = &mut self.caches;
        let call = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let n = ids.len();
            let h = model.cfg.text_config.hidden_size;
            let mut x = model.embed_merged_with_deltas(ids, image_rows, deltas);
            let mut blocks = Vec::new();
            let mut single = SingleCaches {
                caches,
                learned_post: lp_ref,
            };
            for (i, layer) in model.pre.iter().enumerate() {
                x = single.outer(true, i, layer, x, &mut blocks);
            }
            let mut passes = model
                .core
                .forward_with(x, &blocks, None, |id, layer, x, bs, msgs| {
                    let mut out = single.core(id, layer, x, bs, msgs);
                    if let Some(s) = dev_steer {
                        if id == s.target {
                            out = s.apply(out);
                        }
                    }
                    out
                });
            let last = passes.pop().expect("at least one core pass");
            let (mut x, mut blocks) = (last.hidden, last.blocks);
            for (i, layer) in model.post[..n_post - 1].iter().enumerate() {
                x = single.outer(false, i, layer, x, &mut blocks);
            }
            let last_idx = n_post - 1;
            let last_layer = match &model.post[last_idx] {
                Outer::Full(fl) => fl,
                Outer::Sliding(_) => panic!("final post-core layer is not FullLayer"),
            };
            let (out, step_cap) = last_layer.visit_rows_fast_with_tail(
                x,
                &mut blocks,
                &mut single.caches.post[last_idx],
                0,
                tail_bank,
            );
            if let Some(flag) = read_fault(&single.caches.fault) {
                panic!("router logit is non-finite, logit {}", flag - 1);
            }
            let tail_slice = |v: Tensor<Bk, 2>| {
                if rows_n == n {
                    v
                } else {
                    v.slice([n - rows_n..n, 0..h])
                }
            };
            let logits_t = head.forward(
                blocks.iter().cloned().map(tail_slice).collect(),
                tail_slice(out.clone()),
            );
            let values = logits_t.into_data().convert::<f32>().to_vec().expect("f32");
            let logits = Logits {
                rows: rows_n,
                vocab: head.vocab,
                values,
            };
            let capture = super::learn::LastLayerCapture {
                mn: step_cap.mn,
                residual: step_cap.residual,
                pre_conv_hist: step_cap.pre_conv_hist,
                route: step_cap.route,
                blocks,
                out: step_cap.out,
            };
            (logits, capture)
        }));
        match call {
            Ok(pair) => {
                self.position += ids.len();
                self.open = 0;
                Ok(pair)
            }
            Err(cause) => {
                self.poisoned = true;
                Err(anyhow!(
                    "MiniSession::append_with_images_deltas_and_tail_capture failed: {}",
                    panic_text(&*cause)
                ))
            }
        }
    }

    /// Attend `ids` (with optional image rows / prosody deltas), prequentially score
    /// `target_positions_in_chunk` under both learned and frozen layer 23, take one
    /// in-place MXFP8 online learning step (plus optional KL anchor over recorded
    /// outgoing rows), and refresh layer-23 `mlp_sconv` tail + final-row logits so
    /// subsequent steps match a cold-reloaded session bit-exact.
    pub fn append_and_learn_targets(
        &mut self,
        ids: &[u32],
        image_rows: Option<&[f32]>,
        deltas: &[TokenDelta],
        target_positions_in_chunk: &[usize],
        cfg: &super::learn::LearnConfig,
    ) -> Result<(
        Logits,
        super::learn::ScoreReport,
        super::learn::LearnStepReport,
        Option<super::learn::AnchorStepReport>,
    )> {
        if self.poisoned {
            bail!("this session failed mid-forward and must be reset and replayed");
        }
        ensure!(
            self.learned_post.is_some(),
            "append_and_learn_targets requires enable_learning()"
        );
        ensure!(
            !target_positions_in_chunk.is_empty(),
            "append_and_learn_targets needs at least one target position"
        );
        let image_rows_slice = match image_rows {
            Some(r) => {
                self.model.check_input(ids, r)?;
                r
            }
            None => {
                ensure!(!ids.is_empty(), "append needs at least one token");
                let limit = self.model.embedding_rows();
                if let Some((i, &id)) = ids
                    .iter()
                    .enumerate()
                    .find(|(_, id)| **id as usize >= limit)
                {
                    bail!("token {i} is id {id}, the embedding has {limit} rows");
                }
                &[]
            }
        };
        if !deltas.is_empty() {
            self.model
                .check_token_deltas(ids, !image_rows_slice.is_empty(), deltas)?;
        }
        let mut targets = Vec::with_capacity(target_positions_in_chunk.len());
        for &pos in target_positions_in_chunk {
            ensure!(
                pos >= 1 && pos < ids.len(),
                "target position {pos} must lie in 1..{}",
                ids.len()
            );
            targets.push((pos - 1, ids[pos]));
        }

        self.seal_pending_anchor()?;

        let start_post_idx = self
            .learned_post
            .as_ref()
            .expect("checked learned_post")
            .start_post_idx();
        let n = ids.len();
        let h = self.model.cfg.text_config.hidden_size;
        let model = Arc::clone(&self.model);

        // 1. Run frozen layers L0..L19 ONCE, advancing caches up to `start_post_idx` while
        //    leaving `caches.post[start_post_idx..]` untouched at `pre_pos = P`.
        let steer_ref = self.steer.as_ref();
        self.open = 0;
        self.caches.states().for_each(|s| s.record(false));
        let pre_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let x = model.embed_merged_with_deltas(ids, image_rows_slice, deltas);
            let mut single = SingleCaches {
                caches: &mut self.caches,
                learned_post: None,
            };
            let mut blocks = Vec::new();
            let mut x = x;
            for (i, layer) in model.pre.iter().enumerate() {
                x = single.outer(true, i, layer, x, &mut blocks);
            }
            let mut passes = model
                .core
                .forward_with(x, &blocks, None, |id, layer, x, bs, msgs| {
                    let mut out = single.core(id, layer, x, bs, msgs);
                    if let Some(s) = steer_ref {
                        if id == s.target {
                            out = s.apply(out);
                        }
                    }
                    out
                });
            let last = passes.pop().expect("at least one core pass");
            let (mut x, mut blocks) = (last.hidden, last.blocks);
            for (i, layer) in model.post[..start_post_idx].iter().enumerate() {
                x = single.outer(false, i, layer, x, &mut blocks);
            }
            if let Some(flag) = read_fault(&single.caches.fault) {
                panic!("router logit is non-finite in L0..L19, logit {}", flag - 1);
            }
            (blocks, x)
        }));
        let (blocks_at_20, x_at_20) = match pre_res {
            Ok(pair) => pair,
            Err(cause) => {
                self.poisoned = true;
                bail!(
                    "MiniSession::append_and_learn_targets (L0..L19) failed: {}",
                    panic_text(&*cause)
                );
            }
        };

        // 2. Prequential frozen-vs-learned scoring, in-place `L20..L22` MXFP8 update with
        //    exact pre-chunk KV/conv carry, and outgoing KL anchor steps.
        let cap = super::multi_learn::PostCapture::from_f32(
            blocks_at_20.clone(),
            x_at_20.clone(),
        );
        let (score, step, anchor_rep) = {
            let lp = self.learned_post.as_ref().expect("checked learned_post");
            let carries = lp.build_carries(&self.caches.post);
            let learned_nlls = lp.score_nll_with_carry(&cap, Some(&carries), &targets, false)?;
            let frozen_nlls = lp.score_nll_with_carry(&cap, Some(&carries), &targets, true)?;
            let n_t = targets.len() as f64;
            let mean_learned =
                (learned_nlls.iter().map(|&v| f64::from(v)).sum::<f64>() / n_t) as f32;
            let mean_frozen =
                (frozen_nlls.iter().map(|&v| f64::from(v)).sum::<f64>() / n_t) as f32;
            let score = super::learn::ScoreReport {
                n_scored: targets.len(),
                mean_nll_learned: mean_learned,
                mean_nll_frozen: mean_frozen,
                per_token_nll_learned: learned_nlls,
                per_token_nll_frozen: frozen_nlls,
            };

            let t_step = std::time::Instant::now();
            let (step_nlls, active_experts) =
                lp.learn_incoming_with_carry(&cap, Some(&carries), &targets, cfg)?;
            let mean_before =
                (step_nlls.iter().map(|&v| f64::from(v)).sum::<f64>() / n_t) as f32;
            let step = super::learn::LearnStepReport {
                step: lp.steps(),
                n_scored: targets.len(),
                active_experts,
                mean_nll_before: mean_before,
                mean_nll_frozen: score.mean_nll_frozen,
                step_ms: t_step.elapsed().as_secs_f64() * 1000.0,
            };

            let anchor_rep = if cfg.anchor_weight > 0.0 && !self.outgoing_anchors.is_empty() {
                let mut total_rows = 0usize;
                let mut weighted_kl = 0.0f64;
                let t_anc = std::time::Instant::now();
                for anchor in &self.outgoing_anchors {
                    let kl = lp.anchor_step(anchor, cfg)?;
                    total_rows += anchor.rows.len();
                    weighted_kl += f64::from(kl) * anchor.rows.len() as f64;
                }
                Some(super::learn::AnchorStepReport {
                    n_rows: total_rows,
                    mean_kl_before: if total_rows > 0 {
                        (weighted_kl / total_rows as f64) as f32
                    } else {
                        0.0
                    },
                    step_ms: t_anc.elapsed().as_secs_f64() * 1000.0,
                })
            } else {
                None
            };
            (score, step, anchor_rep)
        };

        // 3. Advance `caches.post[start_post_idx..]` ONCE from `P` to `P + T` using the freshly
        //    updated `L20..L22` banks so KV caches and final logits match a cold-reloaded session.
        let head = model.head_ref()?;
        let lp_ref = self.learned_post.as_ref();
        let post_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut single = SingleCaches {
                caches: &mut self.caches,
                learned_post: lp_ref,
            };
            let mut blocks = blocks_at_20;
            let mut x = x_at_20;
            for (offset, layer) in model.post[start_post_idx..].iter().enumerate() {
                let idx = start_post_idx + offset;
                x = single.outer(false, idx, layer, x, &mut blocks);
            }
            if let Some(flag) = read_fault(&single.caches.fault) {
                panic!(
                    "router logit is non-finite in post-update L20..L23, logit {}",
                    flag - 1
                );
            }
            let tail_blocks: Vec<Tensor<Bk, 2>> = blocks
                .into_iter()
                .map(|b| b.slice([n - 1..n, 0..h]))
                .collect();
            let tail_out = x.slice([n - 1..n, 0..h]);
            let logits_t = head.forward(tail_blocks, tail_out);
            let values = logits_t.into_data().convert::<f32>().to_vec().expect("f32");
            Logits {
                rows: 1,
                vocab: head.vocab,
                values,
            }
        }));
        match post_res {
            Ok(logits_after) => {
                self.position += ids.len();
                self.open = 0;
                Ok((logits_after, score, step, anchor_rep))
            }
            Err(cause) => {
                self.poisoned = true;
                bail!(
                    "MiniSession::append_and_learn_targets (post-update L20..L23) failed: {}",
                    panic_text(&*cause)
                );
            }
        }
    }

    /// Decode one outgoing token and buffer its `L20`-input capture (`0` extra forward passes
    /// per token); seals an 8-row self-contained `MultiAnchor` for KL voice anchoring.
    pub fn decode_recording_anchor(&mut self, id: u32, max_anchors: usize) -> Result<Logits> {
        if max_anchors == 0 || self.learned_post.is_none() {
            return self.decode(id);
        }
        if self.poisoned {
            bail!("this session failed mid-forward and must be reset and replayed");
        }
        let limit = self.model.embedding_rows();
        if id as usize >= limit {
            bail!("token 0 is id {id}, the embedding has {limit} rows");
        }
        let start_post_idx = self
            .learned_post
            .as_ref()
            .expect("checked learned_post")
            .start_post_idx();
        let model = Arc::clone(&self.model);
        let head = model.head_ref()?;
        let steer_ref = self.steer.as_ref();
        let lp_ref = self.learned_post.as_ref();
        self.open = 0;
        self.caches.states().for_each(|s| s.record(false));
        let call = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut single = SingleCaches {
                caches: &mut self.caches,
                learned_post: lp_ref,
            };
            let mut x = model.embed(&[id]);
            let mut blocks = Vec::new();
            for (i, layer) in model.pre.iter().enumerate() {
                x = single.outer(true, i, layer, x, &mut blocks);
            }
            let mut passes = model
                .core
                .forward_with(x, &blocks, None, |id, layer, x, bs, msgs| {
                    let mut out = single.core(id, layer, x, bs, msgs);
                    if let Some(s) = steer_ref {
                        if id == s.target {
                            out = s.apply(out);
                        }
                    }
                    out
                });
            let last = passes.pop().expect("at least one core pass");
            let (mut x, mut blocks) = (last.hidden, last.blocks);
            for (i, layer) in model.post[..start_post_idx].iter().enumerate() {
                x = single.outer(false, i, layer, x, &mut blocks);
            }
            let x_cap_bf16 = x.clone().cast(FloatDType::BF16);
            let blocks_cap_bf16: Vec<Tensor<Bk, 2>> = blocks
                .iter()
                .map(|b| b.clone().cast(FloatDType::BF16))
                .collect();
            for (offset, layer) in model.post[start_post_idx..].iter().enumerate() {
                let idx = start_post_idx + offset;
                x = single.outer(false, idx, layer, x, &mut blocks);
            }
            if let Some(flag) = read_fault(&single.caches.fault) {
                panic!(
                    "router logit is non-finite in decode_recording_anchor, logit {}",
                    flag - 1
                );
            }
            let logits_t = head.forward(blocks, x);
            let values = logits_t.into_data().convert::<f32>().to_vec().expect("f32");
            (
                Logits {
                    rows: 1,
                    vocab: head.vocab,
                    values,
                },
                x_cap_bf16,
                blocks_cap_bf16,
            )
        }));
        let (logits, x_cap_bf16, blocks_cap_bf16) = match call {
            Ok(v) => {
                self.position += 1;
                self.open = 0;
                v
            }
            Err(cause) => {
                self.poisoned = true;
                bail!(
                    "MiniSession::decode_recording_anchor failed: {}",
                    panic_text(&*cause)
                );
            }
        };
        self.pending_anchor_max = max_anchors;
        self.pending_anchor_x.push(x_cap_bf16);
        self.pending_anchor_blocks.push(blocks_cap_bf16);
        if self.pending_anchor_x.len() >= 8 {
            self.seal_pending_anchor()?;
        }
        Ok(logits)
    }

    /// [`Self::append`] with zero-extra-KV-token additive per-token embedding
    /// deltas (e.g. `TokAdd_Unif` prosody from [`MiniModel::shared_ear_isometry`]).
    /// Empty `deltas` or all-zero tensors are identical to [`Self::append`].
    ///
    /// Refused before any state is touched if any span overflows `ids`, has
    /// width != `hidden_size`, or overlaps another span.
    pub fn append_with_token_deltas(
        &mut self,
        ids: &[u32],
        deltas: &[TokenDelta],
        rows: Rows,
    ) -> Result<Logits> {
        self.run(ids, None, deltas, rows, None, false)
    }

    /// [`Self::append_with_image_rows`] combined with [`Self::append_with_token_deltas`]
    /// in a single forward pass so mixed image + spoken-prosody chunks never need splitting.
    /// When `image_rows` is empty, behaves identically to [`Self::append_with_token_deltas`].
    pub fn append_with_images_and_token_deltas(
        &mut self,
        ids: &[u32],
        image_rows: &[f32],
        deltas: &[TokenDelta],
        rows: Rows,
    ) -> Result<Logits> {
        let img = (!image_rows.is_empty()).then_some(image_rows);
        self.run(ids, img, deltas, rows, None, false)
    }

    /// [`Self::append`], also returning the hidden states at `points`, every
    /// row of each `[ids.len(), hidden]` on the device. With `revocable`, all
    /// but the first of `ids` can be taken back by [`Self::retract`].
    pub fn append_tapped(
        &mut self,
        ids: &[u32],
        rows: Rows,
        points: &TapPoints,
        revocable: bool,
    ) -> Result<(Logits, Vec<Tensor<Bk, 2>>)> {
        let mut taps = Vec::new();
        let logits = self.run(ids, None, &[], rows, Some((points, &mut taps)), revocable)?;
        Ok((logits, taps))
    }

    /// Take back all but the first `keep` tokens of the last call, which must
    /// have been a revocable one. The sequence is then as if only those had been
    /// appended, up to the rounding of a row computed beside others.
    pub fn retract(&mut self, keep: usize) -> Result<()> {
        ensure!(
            !self.poisoned,
            "a poisoned session has nothing to take back"
        );
        let t = std::mem::take(&mut self.open);
        ensure!(t > 0, "the last call was not revocable");
        ensure!(keep >= 1 && keep <= t, "keep {keep} of {t} tokens");
        self.caches.states().for_each(|s| s.retract(t, keep));
        self.position -= t - keep;
        Ok(())
    }

    /// [`Self::append`] with images: `image_rows` holds one `hidden_size` row
    /// of f32 per image placeholder ([`MiniModel::image_token_id`]) in `ids`,
    /// in the order the placeholders appear in this call, packed row-major,
    /// such as a slice of [`MiniModel::project_images`]' features. A call
    /// without placeholders takes no rows and is exactly [`Self::append`].
    ///
    /// Refused before any state is touched, the session unchanged: anything
    /// [`Self::append`] refuses, a row count other than the call's
    /// placeholder count, and a non-finite value.
    pub fn append_with_image_rows(
        &mut self,
        ids: &[u32],
        image_rows: &[f32],
        rows: Rows,
    ) -> Result<Logits> {
        self.run(ids, Some(image_rows), &[], rows, None, false)
    }

    /// Fast stateless Pass-0 visuomotor tap: resets `pre` and `core` pass-0
    /// caches, runs `VisionTower` + `pre 0..5` + `core pass 0` (`18/48` visits,
    /// skipping passes 1–2, post-loop layers 18–23, and the 200K-vocab LM head),
    /// and returns the device-resident `[ids.len(), hidden]` tensor at
    /// `CacheId { layer: core_end - 1, pass: 0 }`.
    pub fn pass0_tap_images(
        &mut self,
        ids: &[u32],
        images: &[ImageTokens],
    ) -> Result<Tensor<Bk, 2>> {
        if self.poisoned {
            bail!("this session failed mid-forward and must be reset and replayed");
        }
        ensure!(!ids.is_empty(), "pass0_tap_images needs at least one token");
        let limit = self.model.embedding_rows();
        if let Some((i, &id)) = ids
            .iter()
            .enumerate()
            .find(|(_, id)| **id as usize >= limit)
        {
            bail!("token {i} is id {id}, the embedding has {limit} rows");
        }
        let image_id = self.model.image_token_id();
        let placeholders = ids.iter().filter(|&&id| id == image_id).count();
        let provided: usize = images.iter().map(|im| im.tokens()).sum();
        ensure!(
            provided == placeholders,
            "{placeholders} image placeholders (id {image_id}) need {placeholders} image tokens; {provided} provided across {} image(s)",
            images.len(),
        );
        let device_images = if images.is_empty() {
            None
        } else {
            let mut feats = self.model.project_images_device(images)?;
            if feats.len() == 1 {
                feats.pop()
            } else {
                Some(Tensor::cat(feats, 0))
            }
        };
        self.reset();
        let model = Arc::clone(&self.model);
        let caches = &mut self.caches;
        self.open = 0;
        self.position = 0;
        for st in &mut caches.pre {
            st.record(false);
        }
        for l in &model.core.layers {
            let id = CacheId {
                layer: l.layer(),
                pass: 0,
            };
            if let Some(st) = caches.core.visits.get_mut(&id) {
                st.record(false);
            }
        }
        let call = || {
            let mut x = model.embed_merged_device(ids, device_images);
            let mut blocks = Vec::new();
            for (i, layer) in model.pre.iter().enumerate() {
                x = layer.forward(x, &mut blocks, &mut caches.pre[i]);
            }
            for layer in &model.core.layers {
                let id = CacheId {
                    layer: layer.layer(),
                    pass: 0,
                };
                let st = caches
                    .core
                    .visits
                    .get_mut(&id)
                    .expect("scheduled core pass-0 visit");
                x = layer.visit_fast(x, &mut blocks, st, 0, None);
            }
            caches.check_router();
            x
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
            Ok(hidden) => {
                self.position = ids.len();
                Ok(hidden)
            }
            Err(cause) => {
                self.poisoned = true;
                let why = panic_text(&*cause);
                Err(anyhow!("pass0_tap_images failed: {why}; the session is poisoned"))
            }
        }
    }

    /// Stateless test-time recurrent depth probe: runs `pre 0..5` once, loops
    /// the weight-shared core for `num_passes` passes (`pass = 0..num_passes`),
    /// and for each pass returns `(core_end_hidden [seq, H], last_row_logits)`
    /// by running fresh `post` + `head` on that pass's `(hidden, blocks)`.
    /// Leaves this session's caches untouched.
    pub fn probe_loop_passes(
        &self,
        ids: &[u32],
        num_passes: usize,
    ) -> Result<Vec<(Tensor<Bk, 2>, Logits)>> {
        let all: Vec<usize> = (0..num_passes).collect();
        self.probe_loop_passes_selected(ids, num_passes, &all)
    }

    /// [`Self::probe_loop_passes`], running `post` + `head` only on the pass
    /// indices listed in `readout_passes` (returned in `readout_passes` order).
    pub fn probe_loop_passes_selected(
        &self,
        ids: &[u32],
        num_passes: usize,
        readout_passes: &[usize],
    ) -> Result<Vec<(Tensor<Bk, 2>, Logits)>> {
        ensure!(!ids.is_empty(), "probe_loop_passes needs at least one token");
        ensure!(num_passes >= 1, "probe_loop_passes needs num_passes >= 1");
        for &rp in readout_passes {
            ensure!(rp < num_passes, "readout pass {rp} >= num_passes {num_passes}");
        }
        let limit = self.model.embedding_rows();
        if let Some((i, &id)) = ids
            .iter()
            .enumerate()
            .find(|(_, id)| **id as usize >= limit)
        {
            bail!("token {i} is id {id}, the embedding has {limit} rows");
        }
        let model = Arc::clone(&self.model);
        let kv_fmt = self.global_kv_format;
        let readout = readout_passes.to_vec();
        let call = || {
            let fault = fault_cell(&model.dev);
            let mut pre_st: Vec<_> = model
                .pre
                .iter()
                .map(|l| l.new_state(&model.dev, &fault, kv_fmt))
                .collect();
            let mut core_st =
                model
                    .core
                    .new_state_for_passes(num_passes, &model.dev, &fault, kv_fmt);
            let mut x = model.embed(ids);
            let [n, h] = x.dims();
            let mut blocks = Vec::new();
            for (i, layer) in model.pre.iter().enumerate() {
                x = layer.forward(x, &mut blocks, &mut pre_st[i]);
            }
            let passes =
                model
                    .core
                    .forward_with_passes(num_passes, x, &blocks, None, |id, layer, hs, bs, msgs| {
                        let st = core_st
                            .visits
                            .get_mut(&id)
                            .expect("scheduled core probe visit");
                        layer.visit_fast(hs, bs, st, 0, msgs)
                    });
            let mut out = Vec::with_capacity(readout.len());
            for rp in readout {
                let pass_out = &passes[rp];
                let pass_hidden = pass_out.hidden.clone();
                let mut px = pass_out.hidden.clone();
                let mut pblocks = pass_out.blocks.clone();
                let mut post_st: Vec<_> = model
                    .post
                    .iter()
                    .map(|l| l.new_state(&model.dev, &fault, kv_fmt))
                    .collect();
                for (i, layer) in model.post.iter().enumerate() {
                    px = layer.forward(px, &mut pblocks, &mut post_st[i]);
                }
                let tail_blocks: Vec<Tensor<Bk, 2>> = pblocks
                    .into_iter()
                    .map(|v| v.slice([n - 1..n, 0..h]))
                    .collect();
                let tail_x = px.slice([n - 1..n, 0..h]);
                let head = model
                    .head
                    .as_ref()
                    .expect("MiniModel opened with open_pass0_only cannot run probe_loop_passes");
                let lg = head.forward(tail_blocks, tail_x);
                let values = lg.into_data().convert::<f32>().to_vec().expect("f32");
                out.push((
                    pass_hidden,
                    Logits {
                        rows: 1,
                        vocab: head.vocab,
                        values,
                    },
                ));
            }
            if let Some(flag) = read_fault(&fault) {
                panic!("router logit is non-finite, logit {}", flag - 1);
            }
            out
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
            Ok(res) => Ok(res),
            Err(cause) => {
                let why = panic_text(&*cause);
                Err(anyhow!("probe_loop_passes failed: {why}"))
            }
        }
    }

    /// Stateless causal mechanism probe across `num_passes` core passes:
    /// captures last-token `layer12_in` (`blocks.last()`), `layer17_out` (`hidden`),
    /// Layer-6 & Layer-17 Q-stream cross-pass messages (`messages[n-1, 0, ..]`),
    /// and post-loop `Logits`, optionally replacing the per-pass hard reset to
    /// `x_0` with residual carry (`no_reset = true` -> `Plant::NoReset`).
    pub fn probe_loop_mechanism(
        &self,
        ids: &[u32],
        num_passes: usize,
        no_reset: bool,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Logits)>> {
        ensure!(!ids.is_empty() && num_passes >= 1);
        let model = Arc::clone(&self.model);
        let kv_fmt = self.global_kv_format;
        let first_core = model.config().loop_config.core_start;
        let last_core = model.config().loop_config.core_end - 1;
        let plant = if no_reset {
            Some(super::loop_core::Plant::NoReset)
        } else {
            None
        };
        let call = || {
            let fault = fault_cell(&model.dev);
            let mut pre_st: Vec<_> = model
                .pre
                .iter()
                .map(|l| l.new_state(&model.dev, &fault, kv_fmt))
                .collect();
            let mut core_st =
                model
                    .core
                    .new_state_for_passes(num_passes, &model.dev, &fault, kv_fmt);
            let mut x = model.embed(ids);
            let [n, h] = x.dims();
            let mut blocks = Vec::new();
            for (i, layer) in model.pre.iter().enumerate() {
                x = layer.forward(x, &mut blocks, &mut pre_st[i]);
            }
            let mut msg_first: Vec<Vec<f32>> = vec![vec![0.0f32; h]; num_passes];
            let mut msg_last: Vec<Vec<f32>> = vec![vec![0.0f32; h]; num_passes];
            let passes = model.core.forward_with_passes(
                num_passes,
                x,
                &blocks,
                plant,
                |id, layer, hs, bs, msgs| {
                    if let Some(m) = msgs {
                        if id.layer == first_core {
                            msg_first[id.pass] = m
                                .clone()
                                .slice([n - 1..n, 0..1, 0..h])
                                .into_data()
                                .convert::<f32>()
                                .to_vec()
                                .unwrap();
                        } else if id.layer == last_core {
                            msg_last[id.pass] = m
                                .clone()
                                .slice([n - 1..n, 0..1, 0..h])
                                .into_data()
                                .convert::<f32>()
                                .to_vec()
                                .unwrap();
                        }
                    }
                    let st = core_st
                        .visits
                        .get_mut(&id)
                        .expect("scheduled core mech visit");
                    layer.visit_fast(hs, bs, st, 0, msgs)
                },
            );
            let mut out = Vec::with_capacity(num_passes);
            for (p, pass_out) in passes.into_iter().enumerate() {
                let l12_last = pass_out
                    .blocks
                    .last()
                    .unwrap()
                    .clone()
                    .slice([n - 1..n, 0..h])
                    .into_data()
                    .convert::<f32>()
                    .to_vec()
                    .unwrap();
                let l17_last = pass_out
                    .hidden
                    .clone()
                    .slice([n - 1..n, 0..h])
                    .into_data()
                    .convert::<f32>()
                    .to_vec()
                    .unwrap();
                let mut px = pass_out.hidden;
                let mut pblocks = pass_out.blocks;
                let mut post_st: Vec<_> = model
                    .post
                    .iter()
                    .map(|l| l.new_state(&model.dev, &fault, kv_fmt))
                    .collect();
                for (i, layer) in model.post.iter().enumerate() {
                    px = layer.forward(px, &mut pblocks, &mut post_st[i]);
                }
                let tail_blocks: Vec<Tensor<Bk, 2>> = pblocks
                    .into_iter()
                    .map(|v| v.slice([n - 1..n, 0..h]))
                    .collect();
                let tail_x = px.slice([n - 1..n, 0..h]);
                let head = model
                    .head
                    .as_ref()
                    .expect("MiniModel opened with open_pass0_only cannot run probe_loop_mechanism");
                let lg = head.forward(tail_blocks, tail_x);
                let values = lg.into_data().convert::<f32>().to_vec().expect("f32");
                out.push((
                    l12_last,
                    l17_last,
                    std::mem::take(&mut msg_first[p]),
                    std::mem::take(&mut msg_last[p]),
                    Logits {
                        rows: 1,
                        vocab: head.vocab,
                        values,
                    },
                ));
            }
            if let Some(flag) = read_fault(&fault) {
                panic!("router logit is non-finite, logit {}", flag - 1);
            }
            out
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
            Ok(res) => Ok(res),
            Err(cause) => {
                let why = panic_text(&*cause);
                Err(anyhow!("probe_loop_mechanism failed: {why}"))
            }
        }
    }

    /// Stateless 3-pass forward with optional causal activation steering inside
    /// Inkling 2 Mini's looped core. Returns the last-token hidden state at the
    /// end of every core pass (`[num_passes][hidden_size]`, captured after any
    /// steering applied at that pass) plus the final `lm_head` logits of the
    /// last token. Leaves this session's KV caches untouched.
    pub fn probe_passes_and_steer(
        &self,
        ids: &[u32],
        steer: Option<&SteerSpec>,
    ) -> Result<(Vec<Vec<f32>>, Logits)> {
        let cfg = self.model.config();
        let last_core = cfg.loop_config.core_end - 1;
        let visits: Vec<CacheId> = (0..cfg.loop_config.num_passes)
            .map(|pass| CacheId {
                layer: last_core,
                pass,
            })
            .collect();
        self.probe_visit_taps_and_steer(ids, &visits, steer)
    }

    /// Stateless 3-pass forward capturing the last-token hidden state after
    /// each requested core visit `tap_visits` (`core_start..core_end`,
    /// `pass < num_passes`), with optional causal steering `steer`.
    /// Taps at `steer.target` are captured AFTER the steering perturbation is
    /// added. Leaves this session's KV caches untouched.
    pub fn probe_visit_taps_and_steer(
        &self,
        ids: &[u32],
        tap_visits: &[CacheId],
        steer: Option<&SteerSpec>,
    ) -> Result<(Vec<Vec<f32>>, Logits)> {
        ensure!(
            !ids.is_empty(),
            "probe_visit_taps_and_steer needs at least one token"
        );
        let cfg = self.model.config();
        let num_passes = cfg.loop_config.num_passes;
        let core_start = cfg.loop_config.core_start;
        let core_end = cfg.loop_config.core_end;
        let limit = self.model.embedding_rows();
        if let Some((i, &id)) = ids
            .iter()
            .enumerate()
            .find(|(_, id)| **id as usize >= limit)
        {
            bail!("token {i} is id {id}, the embedding has {limit} rows");
        }
        for v in tap_visits {
            ensure!(
                v.pass < num_passes && v.layer >= core_start && v.layer < core_end,
                "tap visit (layer={}, pass={}) outside core {}..{} x 0..{}",
                v.layer,
                v.pass,
                core_start,
                core_end,
                num_passes
            );
        }
        let steer_dev = match steer {
            None => None,
            Some(s) => Some(DeviceSteer::from_spec(&self.model, s)?),
        };
        let model = Arc::clone(&self.model);
        let kv_fmt = self.global_kv_format;
        let taps_owned = tap_visits.to_vec();
        let call = || {
            let fault = fault_cell(&model.dev);
            let mut pre_st: Vec<_> = model
                .pre
                .iter()
                .map(|l| l.new_state(&model.dev, &fault, kv_fmt))
                .collect();
            let mut core_st =
                model
                    .core
                    .new_state_for_passes(num_passes, &model.dev, &fault, kv_fmt);
            let mut x = model.embed(ids);
            let [n, h] = x.dims();
            let mut blocks = Vec::new();
            for (i, layer) in model.pre.iter().enumerate() {
                x = layer.forward(x, &mut blocks, &mut pre_st[i]);
            }
            let mut captured: Vec<Option<Vec<f32>>> = vec![None; taps_owned.len()];
            let passes = model.core.forward_with_passes(
                num_passes,
                x,
                &blocks,
                None,
                |id, layer, hs, bs, msgs| {
                    let st = core_st
                        .visits
                        .get_mut(&id)
                        .expect("scheduled core steer visit");
                    let mut out = layer.visit_fast(hs, bs, st, 0, msgs);
                    if let Some(s) = steer_dev.as_ref()
                        && id == s.target
                    {
                        out = s.apply(out);
                    }
                    for (idx, tv) in taps_owned.iter().enumerate() {
                        if *tv == id {
                            let row = out
                                .clone()
                                .slice([n - 1..n, 0..h])
                                .into_data()
                                .convert::<f32>()
                                .to_vec()
                                .expect("f32");
                            captured[idx] = Some(row);
                        }
                    }
                    out
                },
            );
            let tap_hiddens: Vec<Vec<f32>> = captured
                .into_iter()
                .map(|o| o.expect("requested core visit was visited"))
                .collect();
            let last_pass = passes.into_iter().last().expect("at least one core pass");
            let mut px = last_pass.hidden;
            let mut pblocks = last_pass.blocks;
            let mut post_st: Vec<_> = model
                .post
                .iter()
                .map(|l| l.new_state(&model.dev, &fault, kv_fmt))
                .collect();
            for (i, layer) in model.post.iter().enumerate() {
                px = layer.forward(px, &mut pblocks, &mut post_st[i]);
            }
            let tail_blocks: Vec<Tensor<Bk, 2>> = pblocks
                .into_iter()
                .map(|v| v.slice([n - 1..n, 0..h]))
                .collect();
            let tail_x = px.slice([n - 1..n, 0..h]);
            let head = model.head.as_ref().expect(
                "MiniModel opened with open_pass0_only cannot run probe_visit_taps_and_steer",
            );
            let lg = head.forward(tail_blocks, tail_x);
            let values = lg.into_data().convert::<f32>().to_vec().expect("f32");
            if let Some(flag) = read_fault(&fault) {
                panic!("router logit is non-finite, logit {}", flag - 1);
            }
            (
                tap_hiddens,
                Logits {
                    rows: 1,
                    vocab: head.vocab,
                    values,
                },
            )
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
            Ok(res) => Ok(res),
            Err(cause) => {
                let why = panic_text(&*cause);
                Err(anyhow!("probe_visit_taps_and_steer failed: {why}"))
            }
        }
    }

    /// [`Self::append`] projecting `images` directly on the device with no
    /// GPU-to-host-to-GPU feature roundtrip. Every placeholder
    /// ([`MiniModel::image_token_id`]) in `ids` receives the next projected
    /// image row in order.
    ///
    /// Refused before any state is touched, the session unchanged: anything
    /// [`Self::append`] refuses, a placeholder count mismatch against the sum
    /// of `images`' token counts, or a vision-tower bind/forward failure.
    pub fn append_with_images(
        &mut self,
        ids: &[u32],
        images: &[ImageTokens],
        rows: Rows,
    ) -> Result<Logits> {
        self.run_device_images(ids, images, rows, None)
    }

    /// [`Self::append_with_images`], also returning device-resident hidden
    /// states `[ids.len(), hidden]` at `points` (plus normed final state last).
    pub fn append_with_images_tapped(
        &mut self,
        ids: &[u32],
        images: &[ImageTokens],
        rows: Rows,
        points: &TapPoints,
    ) -> Result<(Logits, Vec<Tensor<Bk, 2>>)> {
        let mut taps = Vec::new();
        let logits = self.run_device_images(ids, images, rows, Some((points, &mut taps)))?;
        Ok((logits, taps))
    }

    fn run_device_images(
        &mut self,
        ids: &[u32],
        images: &[ImageTokens],
        rows: Rows,
        taps: Option<(&TapPoints, &mut Vec<Tensor<Bk, 2>>)>,
    ) -> Result<Logits> {
        if self.poisoned {
            bail!("this session failed mid-forward and must be reset and replayed");
        }
        ensure!(!ids.is_empty(), "append needs at least one token");
        let limit = self.model.embedding_rows();
        if let Some((i, &id)) = ids
            .iter()
            .enumerate()
            .find(|(_, id)| **id as usize >= limit)
        {
            bail!("token {i} is id {id}, the embedding has {limit} rows");
        }
        let image_id = self.model.image_token_id();
        let placeholders = ids.iter().filter(|&&id| id == image_id).count();
        let provided: usize = images.iter().map(|im| im.tokens()).sum();
        ensure!(
            provided == placeholders,
            "{placeholders} image placeholders (id {image_id}) need {placeholders} image tokens; {provided} provided across {} image(s)",
            images.len(),
        );
        let rows = match rows {
            Rows::Last => 1,
            Rows::Tail(n) => {
                ensure!(
                    (1..=MAX_LOGIT_ROWS).contains(&n) && n <= ids.len(),
                    "Rows::Tail({n}): want 1..={} and at most the call's {} tokens",
                    MAX_LOGIT_ROWS,
                    ids.len()
                );
                n
            }
        };
        let device_images = if images.is_empty() {
            None
        } else {
            let mut feats = self.model.project_images_device(images)?;
            if feats.len() == 1 {
                feats.pop()
            } else {
                Some(Tensor::cat(feats, 0))
            }
        };
        let model = Arc::clone(&self.model);
        let caches = &mut self.caches;
        let steer = self.steer.as_ref();
        let learned_post = self.learned_post.as_ref();
        self.open = 0;
        caches.states().for_each(|s| s.record(false));
        let mut taps = taps;
        let call = || {
            let logits = model.forward_device_images(
                ids,
                device_images,
                caches,
                rows,
                taps.take(),
                steer,
                learned_post,
            );
            caches.check_router();
            logits
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
            Ok(logits) => {
                self.position += ids.len();
                Ok(logits)
            }
            Err(cause) => {
                self.poisoned = true;
                let why = panic_text(&*cause);
                Err(anyhow!(
                    "forward failed at position {}: {why}; the session is poisoned",
                    self.position
                ))
            }
        }
    }

    fn run(
        &mut self,
        ids: &[u32],
        image_rows: Option<&[f32]>,
        deltas: &[TokenDelta],
        rows: Rows,
        taps: Option<(&TapPoints, &mut Vec<Tensor<Bk, 2>>)>,
        revocable: bool,
    ) -> Result<Logits> {
        if self.poisoned {
            bail!("this session failed mid-forward and must be reset and replayed");
        }
        let image_rows = match image_rows {
            Some(r) => {
                self.model.check_input(ids, r)?;
                r
            }
            None => {
                ensure!(!ids.is_empty(), "append needs at least one token");
                let limit = self.model.embedding_rows();
                if let Some((i, &id)) = ids
                    .iter()
                    .enumerate()
                    .find(|(_, id)| **id as usize >= limit)
                {
                    bail!("token {i} is id {id}, the embedding has {limit} rows");
                }
                &[]
            }
        };
        if !deltas.is_empty() {
            self.model
                .check_token_deltas(ids, !image_rows.is_empty(), deltas)?;
        }
        let rows = match rows {
            Rows::Last => 1,
            Rows::Tail(n) => {
                ensure!(
                    (1..=MAX_LOGIT_ROWS).contains(&n) && n <= ids.len(),
                    "Rows::Tail({n}): want 1..={} and at most the call's {} tokens",
                    MAX_LOGIT_ROWS,
                    ids.len()
                );
                n
            }
        };
        let model = Arc::clone(&self.model);
        let caches = &mut self.caches;
        let steer = self.steer.as_ref();
        let learned_post = self.learned_post.as_ref();
        self.open = 0;
        caches.states().for_each(|s| s.record(revocable));
        let call = || {
            let logits = model.forward(ids, image_rows, deltas, caches, rows, taps, steer, learned_post);
            caches.check_router();
            logits
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
            Ok(logits) => {
                self.position += ids.len();
                self.open = if revocable { ids.len() } else { 0 };
                Ok(logits)
            }
            Err(cause) => {
                self.poisoned = true;
                let why = panic_text(&*cause);
                Err(anyhow!(
                    "forward failed at position {}: {why}; the session is poisoned",
                    self.position
                ))
            }
        }
    }

    /// [`Self::append`] of a prompt, returning the last row.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<Logits> {
        self.append(ids, Rows::Last)
    }

    /// [`Self::append`] of one token, returning its row.
    pub fn decode(&mut self, id: u32) -> Result<Logits> {
        self.append(&[id], Rows::Last)
    }
}

// Drive's `Mind` is `Send`: it owns an `Arc<MiniModel>` and one session.
const _: fn() = || {
    fn send_sync<T: Send + Sync>() {}
    fn send<T: Send>() {}
    send_sync::<MiniModel>();
    send::<MiniSession>();
};

#[cfg(test)]
mod tests {
    //! On the release's weights: the router-fault boundary (a non-finite router
    //! logit fails its own session's append and no other session's), and the
    //! experts' own determinism. Needs the
    //! imported release (`MINI_MODEL_PILE`, `MINI_MODEL_COLLECTION`,
    //! `MINI_MODEL_ROOT`) and a GPU; the fault is induced by the test-only
    //! `nan_input` flag, so the cell is written by the real experts in
    //! layer 0 and read by the real `append`.
    use super::*;

    fn open() -> Arc<MiniModel> {
        let env = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"));
        let collection =
            crate::model_collection::parse_collection_handle(&env("MINI_MODEL_COLLECTION"))
                .unwrap();
        let root = Id::from_hex(&env("MINI_MODEL_ROOT")).expect("MINI_MODEL_ROOT is a 32-hex id");
        Arc::new(MiniModel::open(Path::new(&env("MINI_MODEL_PILE")), collection, root).unwrap())
    }

    fn bits(l: &Logits) -> Vec<u32> {
        l.values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    #[ignore = "needs the imported Mini release (MINI_MODEL_PILE, MINI_MODEL_COLLECTION, MINI_MODEL_ROOT) and a GPU"]
    fn a_router_fault_poisons_only_its_own_session() {
        let model = open();
        let ids_a: Vec<u32> = (0..24).map(|i| 1000 + 37 * i).collect();
        let ids_b: Vec<u32> = (0..17).map(|i| 2000 + 53 * i).collect();
        let (next_a, next_b) = (4321, 5678);

        let mut a = MiniSession::new(Arc::clone(&model));
        let mut b = MiniSession::new(Arc::clone(&model));
        let a0 = a.prefill(&ids_a).expect("A prefill");
        let b0 = b.prefill(&ids_b).expect("B prefill");

        a.caches.nan_input = true;
        let at = a.position();
        let err = a
            .decode(next_a)
            .expect_err("A's faulted decode must fail")
            .to_string();
        eprintln!("SESSION fault: A failed with: {err}");
        assert!(
            err.contains("router logit is non-finite"),
            "A failed for another reason: {err}"
        );
        assert!(a.is_poisoned(), "A is not poisoned");
        assert_eq!(a.position(), at, "A's position moved");
        assert!(a.decode(next_a).is_err(), "a poisoned A accepted a call");

        let b1 = b.decode(next_b).expect("B after A's fault");
        assert!(
            b1.values.iter().all(|v| v.is_finite()),
            "B's logits are not finite"
        );
        let mut c = MiniSession::new(Arc::clone(&model));
        let c0 = c.prefill(&ids_b).expect("C prefill");
        let c1 = c.decode(next_b).expect("C decode");
        let same = |x: &Logits, y: &Logits| {
            bits(x)
                .iter()
                .zip(bits(y))
                .filter(|(p, q)| **p == *q)
                .count()
        };
        eprintln!(
            "SESSION fault: B vs a fresh run of B's sequence, prefill {} of {} equal, decode {} of {} equal",
            same(&b0, &c0),
            b0.values.len(),
            same(&b1, &c1),
            b1.values.len()
        );
        assert_eq!(bits(&b0), bits(&c0), "B's prefill differs from a fresh run");
        assert_eq!(
            bits(&b1),
            bits(&c1),
            "B's decode after A's fault differs from a fresh run"
        );

        a.reset();
        assert!(!a.is_poisoned() && a.position() == 0);
        let a0r = a.prefill(&ids_a).expect("A replay after reset");
        assert_eq!(
            bits(&a0),
            bits(&a0r),
            "A's replay after reset differs from its first prefill"
        );
        a.decode(next_a).expect("A decodes after reset");
        assert_eq!(a.position(), ids_a.len() + 1);
        eprintln!(
            "SESSION fault: A reset, replayed bit for bit, decoded to position {}",
            a.position()
        );
    }

    /// Release weights: a captured decode-step row at the experts' input, and
    /// the last row of a replay, each alone and inside the replay's call under
    /// one routing, give the same activation codes and the same expert output,
    /// bit for bit. Layer 0 (NVFP4) on its own operands; layer 20 (MXFP8) on
    /// the embedding, which is not what reaches it, but the claim is per operand.
    #[test]
    #[ignore = "needs the imported Mini release (MINI_MODEL_PILE, MINI_MODEL_COLLECTION, MINI_MODEL_ROOT) and a GPU"]
    fn identical_expert_input_gives_identical_codes_and_output() {
        let model = open();
        let ids: Vec<u32> = (0..27).map(|i| 1000 + 37 * i).collect();
        let n = ids.len();
        for layer in [0usize, 20] {
            let outer = if layer == 0 {
                &model.pre[0]
            } else {
                &model.post[layer - model.config().loop_config.core_end]
            };
            let Outer::Sliding(l) = outer else {
                panic!("layer {layer} is not sliding")
            };
            assert_eq!((l.layer, l.moe.is_nvfp4()), (layer, layer == 0));
            let visit = |ids: &[u32], st: &mut State| {
                let x = model.embed(ids);
                let mut blocks = if layer == 0 {
                    Vec::new()
                } else {
                    vec![x.clone()]
                };
                l.expert_input(&l.forward(x, &mut blocks, st).1.mlp_input)
            };
            let whole = visit(&ids, &mut State::new(&l.dims, &model.dev));
            let mut st = State::new(&l.dims, &model.dev);
            visit(&ids[..n - 1], &mut st);
            let step = visit(&ids[n - 1..], &mut st);
            let [_, h] = whole.dims();
            let mixed = Tensor::cat(vec![whole.clone().slice([0..n - 1, 0..h]), step], 0);
            for (what, x) in [
                ("the replay's row", &whole),
                ("the cached step's row", &mixed),
            ] {
                let line = l
                    .moe
                    .row_is_its_own(x, &l.moe.route(x), n - 1)
                    .unwrap_or_else(|e| panic!("layer {layer}, {what}: {e}"));
                eprintln!("EXPERT INPUT layer {layer}, {what}: {line}");
            }
        }
    }

    #[cfg(feature = "smolvla")]
    #[test]
    fn steer_spec_load_pile_roundtrips_closed_loop_and_static_modes() {
        let dir = std::env::temp_dir().join(format!(
            "mary_steer_pile_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("steer_bundle.pile");
        let h = 16usize;
        let vp: Vec<f32> = (0..h).map(|i| (i as f32 + 1.0) * 0.05).collect();
        let vr: Vec<f32> = (0..h).map(|i| -0.02 * (i as f32 + 1.0)).collect();
        let vh: Vec<f32> = (0..h).map(|i| 0.03 * (i as f32)).collect();
        let wg: Vec<f32> = (0..h).map(|i| -0.01 * (i as f32 + 1.0)).collect();
        let tensors = vec![
            ("steer.p1_l17.v_pressure".to_string(), vp.clone(), vec![h]),
            ("steer.p1_l17.v_resist".to_string(), vr, vec![h]),
            ("steer.p1_l17.v_reason".to_string(), vh.clone(), vec![h]),
            ("steer.p1_l17.rms_norms".to_string(), vec![200.0, 180.0], vec![2]),
            ("steer.p1_l17.gate.weight".to_string(), wg.clone(), vec![h]),
            ("steer.p1_l17.gate.biases".to_string(), vec![-0.25, -1.5], vec![2]),
        ];
        let key = ed25519_dalek::SigningKey::from_bytes(&[0x55u8; 32]);
        crate::models::smolvla::graft::persist_bf16_tensors_to_pile(
            &tensors,
            &path,
            &key,
            "test-steer",
            "test-steer",
        )
        .unwrap();

        let cl = SteerSpec::load_pile(&path, "pressure", 0.50, true, false, true).unwrap();
        assert_eq!(cl.target, CacheId { layer: 17, pass: 1 });
        assert!(cl.last_token_only);
        assert_eq!(cl.delta.len(), h);
        for i in 0..h {
            assert!((cl.delta[i] - vp[i] * 100.0).abs() < 1.0);
        }
        let g = cl.gate.as_ref().expect("closed-loop gate loaded");
        assert!((g.bias - (-0.25)).abs() < 0.02);
        assert_eq!(g.weight.len(), h);

        let p95 = SteerSpec::load_pile(&path, "reason", 0.30, true, true, false).unwrap();
        assert!(!p95.last_token_only);
        assert!((p95.gate.as_ref().unwrap().bias - (-1.5)).abs() < 0.02);
        assert!((p95.delta[1] - vh[1] * 54.0).abs() < 0.2);

        let st = SteerSpec::load_pile(&path, "resist", 0.30, false, false, true).unwrap();
        assert!(st.gate.is_none());

        assert!(SteerSpec::load_pile(&path, "bogus", 0.5, true, false, true).is_err());
        assert!(SteerSpec::load_pile(&path, "pressure", f32::NAN, true, false, true).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "needs the imported Mini release (MINI_MODEL_PILE, MINI_MODEL_COLLECTION, MINI_MODEL_ROOT) and a GPU"]
    fn core_passes_tap_matches_append_tapped() {
        let model = open();
        assert!(model.core_passes_tap(&[], 3, KvFormat::Nvfp4).is_err());
        assert!(model.core_passes_tap(&[100], 0, KvFormat::Nvfp4).is_err());
        assert!(
            model
                .core_passes_tap(&[model.embedding_rows() as u32], 1, KvFormat::Nvfp4)
                .is_err()
        );

        let ids: Vec<u32> = (0..24).map(|i| 1000 + 37 * i).collect();
        let cfg = model.config();
        let l_end = cfg.loop_config.core_end - 1;
        let points = TapPoints::after_visits(
            cfg,
            &[
                CacheId { layer: l_end, pass: 0 },
                CacheId { layer: l_end, pass: 1 },
                CacheId { layer: l_end, pass: 2 },
            ],
        )
        .expect("tap points");

        let mut session =
            MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
        let (_, tapped) = session
            .append_tapped(&ids, Rows::Last, &points, false)
            .expect("append_tapped");
        let core_taps = model
            .core_passes_tap(&ids, 3, KvFormat::Nvfp4)
            .expect("core_passes_tap");
        assert_eq!(core_taps.len(), 3);
        assert_eq!(tapped.len(), 4); // 3 core passes + final post-core normed state

        for pass in 0..3 {
            let a: Vec<f32> = core_taps[pass]
                .clone()
                .into_data()
                .convert::<f32>()
                .to_vec()
                .unwrap();
            let b: Vec<f32> = tapped[pass]
                .clone()
                .into_data()
                .convert::<f32>()
                .to_vec()
                .unwrap();
            assert_eq!(a.len(), b.len());
            let max_diff = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                max_diff, 0.0,
                "pass {pass} differed from append_tapped (max_diff={max_diff})"
            );
        }
    }
}

/// Returns one result per input, in input order. Each healthy session advances
/// one token. A bad input touches no cache. A device failure during a shared
/// forward poisons the sessions it reached, exactly as with ordinary append.
pub fn decode_grouped(
    model: &MiniModel,
    requests: Vec<(&mut MiniSession, u32)>,
) -> Vec<Result<Logits>> {
    let mut results: Vec<_> = (0..requests.len()).map(|_| None).collect();
    let mut slots = Vec::new();
    let mut ids = Vec::new();
    let mut sessions = Vec::new();
    for (slot, (session, id)) in requests.into_iter().enumerate() {
        let refusal = if !std::ptr::eq(session.model().as_ref(), model) {
            Some("different bound model")
        } else if session.is_poisoned() {
            Some("this session failed mid-forward and must be reset and replayed")
        } else if id as usize >= model.embedding_rows() {
            Some("token outside embedding rows")
        } else {
            None
        };
        if let Some(reason) = refusal {
            results[slot] = Some(Err(anyhow!("{reason}")));
        } else if session.is_learning() {
            // Sessions with a per-session mutable LearnedTail run their own layer-23
            // weights without affecting or blocking frozen grouped decode sessions.
            results[slot] = Some(session.decode(id));
        } else {
            slots.push(slot);
            sessions.push(session);
            ids.push(id);
        }
    }
    match ids.as_slice() {
        [] => {}
        [id] => results[slots[0]] = Some(sessions[0].decode(*id)),
        _ => {
            for session in &mut sessions {
                session.poisoned = true;
                session.open = 0;
                session.caches.states().for_each(|s| s.record(false));
            }
            let grouped_steers = build_grouped_steers(model, &sessions);
            let steer_apply = (!grouped_steers.is_empty()).then_some(SteerApply::Grouped(&grouped_steers));
            let forward = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let x = model.embed(&ids);
                let logits = model.layer_rows(
                    x,
                    Vec::new(),
                    ids.len(),
                    &mut GroupedCaches(&mut sessions),
                    None,
                    steer_apply,
                );
                assert_eq!(logits.rows, ids.len());
                let faults: Vec<_> = sessions
                    .iter()
                    .map(|session| read_fault(&session.caches.fault))
                    .collect();
                (logits, faults)
            }));
            match forward {
                Ok((logits, faults)) => {
                    for (row, ((slot, session), fault)) in
                        slots.into_iter().zip(sessions).zip(faults).enumerate()
                    {
                        results[slot] = Some(if let Some(flag) = fault {
                            Err(anyhow!(
                                "router logit {} is non-finite at position {}; the session is poisoned",
                                flag - 1,
                                session.position
                            ))
                        } else {
                            session.position += 1;
                            session.poisoned = false;
                            Ok(Logits {
                                rows: 1,
                                vocab: logits.vocab,
                                values: logits.row(row).to_vec(),
                            })
                        });
                    }
                }
                Err(cause) => {
                    let why = panic_text(&*cause);
                    for slot in slots {
                        results[slot] = Some(Err(anyhow!("shared forward failed: {why}")));
                    }
                }
            }
        }
    }
    results
        .into_iter()
        .map(|row| row.expect("one outcome per input"))
        .collect()
}

struct GroupedCaches<'a, 'b>(&'a mut [&'b mut MiniSession]);

impl VisitCaches for GroupedCaches<'_, '_> {
    fn outer(
        &mut self,
        pre: bool,
        index: usize,
        layer: &Outer,
        x: HiddenRows,
        blocks: &mut Vec<HiddenRows>,
    ) -> HiddenRows {
        let states = self
            .0
            .iter_mut()
            .map(|session| {
                if pre {
                    &mut session.caches.pre[index]
                } else {
                    &mut session.caches.post[index]
                }
            })
            .collect();
        layer.forward(x, blocks, &mut super::visit_rows::Owners(states))
    }

    fn core(
        &mut self,
        id: CacheId,
        layer: &CoreLayer,
        x: HiddenRows,
        blocks: &mut Vec<HiddenRows>,
        messages: Option<&Tensor<Bk, 3>>,
    ) -> HiddenRows {
        let states = self
            .0
            .iter_mut()
            .map(|session| {
                session
                    .caches
                    .core
                    .visits
                    .get_mut(&id)
                    .expect("scheduled core visit")
            })
            .collect();
        let mut states = super::visit_rows::Owners(states);
        match layer {
            CoreLayer::Sliding(layer) => layer.visit_rows_fast(x, blocks, &mut states, messages),
            CoreLayer::Full(layer) => layer.visit_rows_fast(x, blocks, &mut states, 0, messages),
        }
    }
}
