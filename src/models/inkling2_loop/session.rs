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
use burn::tensor::activation::softmax;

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

/// Where per-token structural salience scales (`[n]`, e.g. `1.0` for live/query
/// tokens and `gamma < 1.0` for superseded/irrelevant tokens) are applied
/// mid-forward after `Pass 0` completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusGateMode {
    /// No gating (bit-exact unsteered baseline).
    None,
    /// Scale `Pass 1, Layer 17` (`prev_h`, the cross-pass message bus broadcast to Pass 2).
    Pass1BusL17,
    /// Scale both cross-pass message sources on Pass 1 (`Layer 11` and `Layer 17`).
    Pass1BusBoth,
    /// Scale `pre_h` and `pre_blocks` entering `Pass 2` (leaving Pass 0 & Pass 1 untouched).
    Pass2PreOnly,
    /// Scale BOTH `Pass 1` cross-pass message sources (`L11, L17`) AND `Pass 2` `pre_h`/`pre_blocks`.
    Pass1BusAndPass2Pre,
}

/// An additive activation steering vector applied to Inkling 2 Mini's residual
/// stream immediately after a chosen core visit `(layer, pass)`.
#[derive(Debug, Clone)]
pub struct SteerSpec {
    /// Core visit `(layer, pass)` after which `delta` is added (`core_start..core_end`, `pass < num_passes`).
    pub target: CacheId,
    /// Additive perturbation of length `hidden_size` (`2304` on Mini).
    pub delta: Vec<f32>,
    /// If true, add `delta` only to the final prompt position (`row = n - 1`);
    /// if false, broadcast `delta` across all positions `0..n`.
    pub last_token_only: bool,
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
enum Outer {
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
    pre: Vec<Outer>,
    core: Core,
    post: Vec<Outer>,
    head: Option<DeviceHead>,
    /// The vision tower, bound by the first [`Self::project_images`].
    vision: Mutex<Option<Arc<VisionTower>>>,
}

/// The output head on the device: [`Head`]'s four steps in its order and at
/// its precisions (the block residual and the learned norm in f32, the normed
/// state rounded to BF16, the BF16 unembedding with an f32 accumulator rounded
/// to BF16, the softcap in f32). The unembedding is bound once as the stored
/// BF16, padded rows and all (`vocab_size` is a whole number of tiles); the
/// pad rows' outputs are sliced away.
struct DeviceHead {
    query: Tensor<Bk, 1>,
    gain: Tensor<Bk, 1>,
    unembed: Bf16W,
    eps: f64,
    cap: f32,
    vocab: usize,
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
    fn forward(&self, blocks: Vec<Tensor<Bk, 2>>, partial: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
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

impl MiniModel {
    /// Open `root` in `collection` of the pile at `path` and bind every layer
    /// on the default CUDA device. The weights are views over the pile
    /// mapping until bound; binding uploads them.
    pub fn open(path: &Path, collection: CollectionHandle, root: Id) -> Result<MiniModel> {
        Self::open_inner(path, collection, root, false)
    }

    /// Open only the vision + embedding + pre-core + core weights needed by
    /// [`MiniSession::pass0_tap_images`], skipping post-core outer layers (`18..23`)
    /// and the `lm_head` unembedding (~2.5 GiB less VRAM and faster cold startup).
    pub fn open_pass0_only(path: &Path, collection: CollectionHandle, root: Id) -> Result<MiniModel> {
        Self::open_inner(path, collection, root, true)
    }

    /// Whether post-core outer layers and `lm_head` were bound (`false` for `open_pass0_only`).
    pub fn has_head(&self) -> bool {
        self.head.is_some()
    }

    fn open_inner(
        path: &Path,
        collection: CollectionHandle,
        root: Id,
        pass0_only: bool,
    ) -> Result<MiniModel> {
        let root = MiniRoot::open(path, collection, root).context("open the Mini model root")?;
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
        let t = &cfg.text_config;
        let l = &t.loop_config;
        let h = t.hidden_size;
        let gain = want(&root, Slot::EmbedNorm, Dtype::Bf16, &[h]).map_err(|e| anyhow!(e))?;
        let embed_gain =
            Tensor::<Bk, 1>::from_data(TensorData::new(bf16_to_f32(gain.bytes), [h]), &dev);
        want(&root, Slot::Embed, Dtype::Bf16, &[t.vocab_size, h]).map_err(|e| anyhow!(e))?;
        let outer = |range: std::ops::Range<usize>| -> Result<Vec<Outer>> {
            range
                .map(|layer| {
                    Outer::bind(&root, t, layer, &dev)
                        .map_err(|e| anyhow!("bind layer {layer}: {e}"))
                })
                .collect()
        };
        let pre = outer(0..l.core_start)?;
        let core = Core::bind(&root, t, &dev).map_err(|e| anyhow!("bind the core: {e}"))?;
        let (post, head) = if pass0_only {
            (Vec::new(), None)
        } else {
            (
                outer(l.core_end..t.num_hidden_layers)?,
                Some(DeviceHead::bind(t, &root, &dev)?),
            )
        };
        let vision = Mutex::new(None);
        Ok(MiniModel {
            root,
            cfg,
            tokenizer,
            content_tokenizer,
            dev,
            embed_gain,
            pre,
            core,
            post,
            head,
            vision,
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

    pub(super) fn device(&self) -> &Dev {
        &self.dev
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

    /// The whole forward of `ids` (with `image_rows` at its placeholders)
    /// through `caches`, and the head on the last `rows` rows. Input is
    /// checked by the caller.
    fn forward(
        &self,
        ids: &[u32],
        image_rows: &[f32],
        caches: &mut Caches,
        rows: usize,
        taps: Option<(&TapPoints, &mut Vec<Tensor<Bk, 2>>)>,
    ) -> Logits {
        prof::at(usize::MAX, 0);
        let x = prof::span("embed", &self.dev, || self.embed_merged(ids, image_rows));
        #[cfg(test)]
        let x = if std::mem::take(&mut caches.nan_input) {
            x.mul_scalar(f32::NAN)
        } else {
            x
        };
        self.layer_rows(x, Vec::new(), rows, &mut SingleCaches(caches), taps)
    }

    /// The same forward taking already-projected device image features.
    fn forward_device_images(
        &self,
        ids: &[u32],
        image_rows: Option<Tensor<Bk, 2>>,
        caches: &mut Caches,
        rows: usize,
        taps: Option<(&TapPoints, &mut Vec<Tensor<Bk, 2>>)>,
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
        self.layer_rows(x, Vec::new(), rows, &mut SingleCaches(caches), taps)
    }

    fn layer_rows(
        &self,
        mut x: Tensor<Bk, 2>,
        mut blocks: Vec<Tensor<Bk, 2>>,
        rows: usize,
        caches: &mut impl VisitCaches,
        taps: Option<(&TapPoints, &mut Vec<Tensor<Bk, 2>>)>,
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
                let out = caches.core(id, layer, x, bs, msgs);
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
struct SingleCaches<'a>(&'a mut Caches);
impl VisitCaches for SingleCaches<'_> {
    fn outer(
        &mut self,
        pre: bool,
        index: usize,
        layer: &Outer,
        x: HiddenRows,
        blocks: &mut Vec<HiddenRows>,
    ) -> HiddenRows {
        layer.forward(
            x,
            blocks,
            &mut (if pre {
                &mut self.0.pre
            } else {
                &mut self.0.post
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
            self.0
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
        let caches = model.fresh_with_global_kv_format(format);
        MiniSession {
            model,
            caches,
            global_kv_format: format,
            position: 0,
            poisoned: false,
            open: 0,
        }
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

    /// Drop every cache and return to position 0. The weights stay bound and
    /// the configured [`Self::global_kv_format`] is preserved.
    pub fn reset(&mut self) {
        self.caches = self
            .model
            .fresh_with_global_kv_format(self.global_kv_format);
        self.position = 0;
        self.poisoned = false;
        self.open = 0;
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
        self.run(ids, None, rows, None, false)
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
        let logits = self.run(ids, None, rows, Some((points, &mut taps)), revocable)?;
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
        self.run(ids, Some(image_rows), rows, None, false)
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
        let hidden = cfg.hidden_size;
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
        if let Some(s) = steer {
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
        }
        let model = Arc::clone(&self.model);
        let kv_fmt = self.global_kv_format;
        let steer_owned = steer.cloned();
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
                    if let Some(s) = steer_owned.as_ref()
                        && id == s.target
                    {
                        let dev = out.device();
                        if s.last_token_only {
                            let mut mat = vec![0.0f32; n * h];
                            mat[(n - 1) * h..n * h].copy_from_slice(&s.delta);
                            let d = Tensor::<Bk, 2>::from_data(TensorData::new(mat, [n, h]), &dev);
                            out = out + d;
                        } else {
                            let d = Tensor::<Bk, 1>::from_data(
                                TensorData::new(s.delta.clone(), [h]),
                                &dev,
                            )
                            .reshape([1, h]);
                            out = out + d;
                        }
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

    /// Stateless single-pass-0-to-pass-2 gated forward: runs `pre` + `Pass 0`
    /// completely untouched on the raw prompt, passes `Pass 0`'s full on-device
    /// `[n, H]` hidden state to `compute_scales` to obtain per-token structural
    /// scales (`len == n`), and finishes `Pass 1` + `Pass 2` + `post` + `head`
    /// with those scales applied according to `mode` (plus optional last-token
    /// additive `SteerSpec`). Leaves this session's KV caches untouched.
    pub fn probe_pass0_gated_bus<F>(
        &self,
        ids: &[u32],
        mode: BusGateMode,
        steer: Option<&SteerSpec>,
        mut compute_scales: F,
    ) -> Result<Logits>
    where
        F: FnMut(&Tensor<Bk, 2>) -> Vec<f32>,
    {
        ensure!(!ids.is_empty(), "probe_pass0_gated_bus needs at least one token");
        let cfg = self.model.config();
        let hidden = cfg.hidden_size;
        let num_passes = cfg.loop_config.num_passes;
        let core_start = cfg.loop_config.core_start;
        let core_end = cfg.loop_config.core_end;
        let last_core = core_end - 1;
        let limit = self.model.embedding_rows();
        if let Some((i, &id)) = ids
            .iter()
            .enumerate()
            .find(|(_, id)| **id as usize >= limit)
        {
            bail!("token {i} is id {id}, the embedding has {limit} rows");
        }
        if let Some(s) = steer {
            ensure!(s.delta.len() == hidden && s.delta.iter().all(|v| v.is_finite()));
            ensure!(
                s.target.pass < num_passes
                    && s.target.layer >= core_start
                    && s.target.layer < core_end
            );
        }
        let model = Arc::clone(&self.model);
        let kv_fmt = self.global_kv_format;
        let steer_owned = steer.cloned();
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
            let mut scale_col: Option<Tensor<Bk, 2>> = None;
            let passes = model.core.forward_with_passes(
                num_passes,
                x,
                &blocks,
                None,
                |id, layer, mut hs, bs, msgs| {
                    if id.pass == 2
                        && id.layer == core_start
                        && matches!(
                            mode,
                            BusGateMode::Pass2PreOnly | BusGateMode::Pass1BusAndPass2Pre
                        )
                        && let Some(sc) = scale_col.as_ref()
                    {
                        hs = hs * sc.clone();
                        for b in bs.iter_mut() {
                            *b = b.clone() * sc.clone();
                        }
                    }
                    let st = core_st
                        .visits
                        .get_mut(&id)
                        .expect("scheduled core bus-gate visit");
                    let mut out = layer.visit_fast(hs, bs, st, 0, msgs);
                    if id.pass == 0 && id.layer == last_core && mode != BusGateMode::None {
                        let raw_sc = compute_scales(&out);
                        assert_eq!(raw_sc.len(), n, "bus gate scales len != n");
                        let dev = out.device();
                        scale_col = Some(Tensor::<Bk, 2>::from_data(
                            TensorData::new(raw_sc, [n, 1]),
                            &dev,
                        ));
                    }
                    if id.pass == 1
                        && let Some(sc) = scale_col.as_ref()
                    {
                        let do_l11 = id.layer == 11
                            && matches!(
                                mode,
                                BusGateMode::Pass1BusBoth | BusGateMode::Pass1BusAndPass2Pre
                            );
                        let do_l17 = id.layer == last_core
                            && matches!(
                                mode,
                                BusGateMode::Pass1BusL17
                                    | BusGateMode::Pass1BusBoth
                                    | BusGateMode::Pass1BusAndPass2Pre
                            );
                        if do_l11 || do_l17 {
                            out = out * sc.clone();
                        }
                    }
                    if let Some(s) = steer_owned.as_ref()
                        && id == s.target
                    {
                        let dev = out.device();
                        if s.last_token_only {
                            let mut mat = vec![0.0f32; n * h];
                            mat[(n - 1) * h..n * h].copy_from_slice(&s.delta);
                            let d = Tensor::<Bk, 2>::from_data(TensorData::new(mat, [n, h]), &dev);
                            out = out + d;
                        } else {
                            let d = Tensor::<Bk, 1>::from_data(
                                TensorData::new(s.delta.clone(), [h]),
                                &dev,
                            )
                            .reshape([1, h]);
                            out = out + d;
                        }
                    }
                    out
                },
            );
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
                "MiniModel opened with open_pass0_only cannot run probe_pass0_gated_bus",
            );
            let lg = head.forward(tail_blocks, tail_x);
            let values = lg.into_data().convert::<f32>().to_vec().expect("f32");
            if let Some(flag) = read_fault(&fault) {
                panic!("router logit is non-finite, logit {}", flag - 1);
            }
            Logits {
                rows: 1,
                vocab: head.vocab,
                values,
            }
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
            Ok(res) => Ok(res),
            Err(cause) => {
                let why = panic_text(&*cause);
                Err(anyhow!("probe_pass0_gated_bus failed: {why}"))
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
        self.open = 0;
        caches.states().for_each(|s| s.record(false));
        let mut taps = taps;
        let call = || {
            let logits = model.forward_device_images(ids, device_images, caches, rows, taps.take());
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
        self.open = 0;
        caches.states().for_each(|s| s.record(revocable));
        let call = || {
            let logits = model.forward(ids, image_rows, caches, rows, taps);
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
            let forward = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let x = model.embed(&ids);
                let logits = model.layer_rows(
                    x,
                    Vec::new(),
                    ids.len(),
                    &mut GroupedCaches(&mut sessions),
                    None,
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
