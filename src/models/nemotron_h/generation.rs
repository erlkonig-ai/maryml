//! Synchronous, greedy Nemotron turns over one native observation, including
//! optional CUDA vision encoding for multimodal prompts.
//!
//! Emitted IDs (including EOS) are authoritative and are NOT the attended
//! prefix. Rendering may change earlier tokens: reuse requires the complete
//! committed prefix (and matching committed image spans/digests for multimodal
//! prompts), otherwise an exact saved wake is restored or empty reset
//! must succeed before prefill. Cancellation
//! is cooperative between bounded prefill tiles, distinct image encodes, or
//! completed decode appends, never a GPU interrupt/drain. Partial prefill
//! cancellation poisons the Session.
//! No executor, sampling policy switch, history truncation or implicit token mask.
//!
//! Available with BOTH nemotron-cuda and tokenizer. Runtime failures preserve
//! the Session's actual state; a failed synchronization is not a drainage claim.

use super::{
    chat::{
        ChatCodec, Completion, History, MultimodalHistory, OutputParser, PartialOutput,
        RenderOptions, RenderedImageSpan, RenderedPrompt, StopReason, Tools,
    },
    session::{validate_image_spans, ImageEmbedding, PrefillOutcome, PromptReset, Session, Status},
    vision::{CudaTensor, NemotronVisionTower},
    vision_input::PreparedVisionImage,
};
use crate::sampling::{Sampler, SamplingConfig};
use anyhow::{ensure, Context, Result};
use std::{collections::BTreeMap, sync::Arc};
use triblespace::prelude::BlobStoreGet;

#[derive(Clone, Copy, Debug)]
pub struct TurnOptions {
    pub enable_thinking: bool,
    /// Advertises the codec's selected tools and permits returning a parsed
    /// invocation. False also suppresses unsolicited proposals; never executes.
    pub tools_enabled: bool,
    /// External authority's emission bound, INCLUDING a generated EOS.
    pub max_new_tokens: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitCause {
    TokenBudget,
    Context,
}

/// A valid rendered prompt and checked generation reserve exceed context.
/// `preflight()` preserves this type inside its `anyhow::Error`: callers may
/// downcast to distinguish insufficient capacity from malformed input/render
/// failures. Arithmetic overflow is a separate error, NOT this rejection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptCapacityExceeded {
    pub required_tokens: usize,
    pub capacity: usize,
}
impl std::fmt::Display for PromptCapacityExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "prompt plus generation reserve ({}) exceeds session capacity ({})",
            self.required_tokens, self.capacity
        )
    }
}
impl std::error::Error for PromptCapacityExceeded {}

/// Immutable, descriptive admission facts, not a transferable execution permit.
/// No History is retained. Replacement re-renders/revalidates its own proposal.
#[derive(Clone, Debug)]
pub struct PromptAdmission {
    prompt: RenderedPrompt,
    requested_new_tokens: usize,
    reserved_attended_tokens: usize,
    capacity: usize,
}
impl PromptAdmission {
    pub fn prompt(&self) -> &RenderedPrompt {
        &self.prompt
    }
    pub fn requested_new_tokens(&self) -> usize {
        self.requested_new_tokens
    }
    /// Conservative bound: prompt length + EVERY requested emission, including
    /// final/EOS tokens that turn() normally does not append. No subtraction or
    /// implicit max(1); zero emission reserve is zero. Checked for usize overflow.
    pub fn reserved_attended_tokens(&self) -> usize {
        self.reserved_attended_tokens
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

#[derive(Clone, Debug)]
pub enum ReplacementOutcome {
    /// No reset/append occurred; the caller must not assign the proposed History.
    RejectedUnchanged { error: String },
    /// Reset failed. Caller MUST retire/stop this backend session, not retry old
    /// history. No rollback/drain or reusable prefix claim; status/count remain
    /// actual diagnostic observations (the native Session poisons on failure).
    ResetFailedTerminal {
        error: String,
        session_status: Status,
        committed_tokens: usize,
    },
    /// Reset/restore succeeded: Ready at zero or the deepest matching saved
    /// prefix. The caller may now assign its host History; this owner never
    /// stores that copy. `offered_seals` are the ordered token boundaries the
    /// caller asked to keep sealed (empty: none), and `reset` records what the
    /// runtime did with them.
    ReadyForAssignment {
        admission: PromptAdmission,
        offered_seals: Vec<usize>,
        reset: PromptReset,
    },
}

#[derive(Clone, Debug)]
pub struct TurnOutput {
    /// Every sampled ID, including EOS and an ID whose subsequent decode fails.
    pub emitted_ids: Vec<u32>,
    pub completion: Completion,
    /// The returned partial covers all emitted IDs. This does NOT promise
    /// lossless UTF-8 display: the codec can display an incomplete byte sequence
    /// as U+FFFD. A decoder error keeps the last valid partial and sets false.
    /// Successfully decoded malformed protocol stays complete, with its error
    /// in the partial and an Error stop; no proposal is returned.
    pub decoded_complete: bool,
    /// Budget distinguishes the requested emission bound from context exhaustion.
    pub limit: Option<LimitCause>,
    pub committed_tokens: usize,
    /// Poisoned counts are diagnostic, not reusable cache claims.
    pub session_status: Status,
}

pub struct Generator<S> {
    session: Session<S>,
    codec: ChatCodec,
    sampler: Sampler,
    vision: Option<Arc<NemotronVisionTower>>,
}

impl<S: BlobStoreGet> Generator<S> {
    /// Rebuild the codec from exactly the Session's held native observation and
    /// explicit binding/base/pre-tokenizer. No default collection or new reader.
    pub fn new(session: Session<S>) -> Result<Self> {
        Self::new_with_tools(session, Tools::exec_only())
    }

    /// Install the immutable selected function definitions before any prompt
    /// admission, prefix reuse or generation. No late registry mutation exists.
    pub fn new_with_tools(session: Session<S>, tools: Tools) -> Result<Self> {
        let source = session.source();
        let snapshot = session.snapshot();
        let codec = ChatCodec::rebuild(
            snapshot.facts(),
            snapshot.store(),
            source.tokenizer_binding,
            source.tokenizer_base,
            source.pre_tokenizer,
        )?
        .with_tools(tools);
        Ok(Self {
            session,
            codec,
            // Seed is immaterial for greedy draws; reuse the established sampler.
            sampler: Sampler::new(SamplingConfig::greedy(), 0)?,
            vision: None,
        })
    }

    /// Attach a CUDA vision tower for [`Self::turn_multimodal`].
    pub fn with_vision(mut self, vision: Arc<NemotronVisionTower>) -> Self {
        self.vision = Some(vision);
        self
    }

    /// Replace or detach the CUDA vision tower.
    pub fn set_vision(&mut self, vision: Option<Arc<NemotronVisionTower>>) {
        self.vision = vision;
    }

    /// The attached CUDA vision tower, if any.
    pub fn vision(&self) -> Option<&Arc<NemotronVisionTower>> {
        self.vision.as_ref()
    }

    pub fn session(&self) -> &Session<S> {
        &self.session
    }

    pub fn tools(&self) -> &Tools {
        self.codec.tools()
    }

    pub fn renderer_definition(&self) -> Result<super::chat::RendererDefinition> {
        self.codec.renderer_definition()
    }

    fn render_prompt(&self, history: &History, options: TurnOptions) -> Result<RenderedPrompt> {
        self.codec.render_adapted(
            history,
            RenderOptions {
                enable_thinking: options.enable_thinking,
                medium_effort: false,
                add_generation_prompt: true,
                tools_enabled: options.tools_enabled,
            },
        )
    }

    fn render_multimodal_prompt(
        &self,
        history: &MultimodalHistory,
        options: TurnOptions,
    ) -> Result<RenderedPrompt> {
        self.codec.render_multimodal(
            history,
            RenderOptions {
                enable_thinking: options.enable_thinking,
                medium_effort: false,
                add_generation_prompt: true,
                tools_enabled: options.tools_enabled,
            },
        )
    }

    /// Render the COMPLETE proposed history with the real codec, validate all
    /// IDs and capacity, then require prompt_len + max_new_tokens <= capacity.
    /// This optional strict reservation is conservative, not turn()'s behavior:
    /// turn() still accepts a fitting prompt and reports later context limits.
    /// No runtime reset, append, cache mutation or retained host History.
    /// Only a valid prompt with a non-overflowing sum may return the downcastable
    /// `PromptCapacityExceeded`; propagate all other errors rather than treating
    /// them as a capacity miss. An invalid oversized prompt is still invalid.
    pub fn preflight(&self, history: &History, options: TurnOptions) -> Result<PromptAdmission> {
        admit_prompt(
            &self.session,
            self.render_prompt(history, options).context("render")?,
            options.max_new_tokens,
        )
    }

    /// Pure CPU multimodal counterpart to [`Self::preflight`]: renders the
    /// complete multimodal history, validates all token IDs, image spans, and
    /// capacity reserve without running vision encoding or touching CUDA.
    pub fn preflight_multimodal(
        &self,
        history: &MultimodalHistory,
        options: TurnOptions,
    ) -> Result<PromptAdmission> {
        admit_multimodal_prompt(
            &self.session,
            self.render_multimodal_prompt(history, options)
                .context("render")?,
            options.max_new_tokens,
        )
    }

    /// Validate the same COMPLETE proposal and conservative generation reserve
    /// BEFORE attempting reset/restore, even for zero budget. Success permits
    /// host-history assignment; a later turn computes any uncached suffix.
    /// An exact saved prompt has boundary logits already. Failure is NOT rollback.
    /// Inspect session() for actual diagnostic count/status after any outcome.
    pub fn prepare_history_replacement(
        &mut self,
        history: &History,
        options: TurnOptions,
    ) -> ReplacementOutcome {
        let admission = self.preflight(history, options);
        replace_admitted(&mut self.session, admission, &[])
    }

    /// [`Self::prepare_history_replacement`], offering to keep sealed prefixes
    /// at the ends of the strictly-increasing `sealed_messages` message counts
    /// of `history` (`0`: at the end of the system frame).
    ///
    /// Each boundary is rendered via [`prefix_token_ids`] (whole messages, no
    /// generation prompt) and offered only if it is an exact token prefix of
    /// the admitted prompt. The runtime restores the deepest matching saved
    /// prefix first and schedules forward sealing for deeper offered boundaries
    /// when admitted ([`Session::reset_for_prompt_sealed`]).
    pub fn prepare_history_replacement_sealed(
        &mut self,
        history: &History,
        options: TurnOptions,
        sealed_messages: &[usize],
    ) -> ReplacementOutcome {
        let admission = self.preflight(history, options);
        let seals = match &admission {
            Ok(admission) => collect_text_seals(
                &self.codec,
                history,
                &admission.prompt.token_ids,
                sealed_messages,
                options.enable_thinking,
                options.tools_enabled,
            ),
            Err(_) => Vec::new(),
        };
        replace_admitted(&mut self.session, admission, &seals)
    }

    /// Multimodal counterpart to [`Self::prepare_history_replacement`]:
    /// validates the complete multimodal proposal before resetting or restoring
    /// the deepest matching saved prefix via [`Session::reset_for_multimodal_prompt`].
    pub fn prepare_multimodal_history_replacement(
        &mut self,
        history: &MultimodalHistory,
        options: TurnOptions,
    ) -> ReplacementOutcome {
        let admission = self.preflight_multimodal(history, options);
        replace_admitted_multimodal(&mut self.session, admission, &[])
    }

    /// Multimodal counterpart to [`Self::prepare_history_replacement_sealed`]:
    /// renders each message boundary in `sealed_messages` (`0`: the system
    /// frame with tool schemas) via [`prefix_multimodal_token_ids`] and offers
    /// the exact verified token-and-image prefix boundaries to
    /// [`Session::reset_for_multimodal_prompt_sealed`].
    pub fn prepare_multimodal_history_replacement_sealed(
        &mut self,
        history: &MultimodalHistory,
        options: TurnOptions,
        sealed_messages: &[usize],
    ) -> ReplacementOutcome {
        let admission = self.preflight_multimodal(history, options);
        let seals = match &admission {
            Ok(admission) => collect_multimodal_seals(
                &self.codec,
                history,
                &admission.prompt,
                sealed_messages,
                options.enable_thinking,
                options.tools_enabled,
            ),
            Err(_) => Vec::new(),
        };
        replace_admitted_multimodal(&mut self.session, admission, &seals)
    }

    /// A turn always returns its partial/result, even on render, reset, runtime
    /// or decoding error. Panics/fatal process failures are not caught here.
    /// Validate the whole rendered prompt BEFORE resetting/appending; rejection
    /// leaves old state intact. Zero budget performs no model work, even reset.
    /// History reasoning stays in the render; medium_effort is always false.
    /// A failed replacement after reset does not preserve the old history.
    pub fn turn(
        &mut self,
        history: &History,
        options: TurnOptions,
        mut cancelled: impl FnMut() -> bool,
    ) -> TurnOutput {
        #[cfg(feature = "nemotron-timing")]
        let render_started =
            tracing::enabled!(target: "mary.nemotron.timing", tracing::Level::INFO)
                .then(std::time::Instant::now);
        let rendered = self.render_prompt(history, options);
        #[cfg(feature = "nemotron-timing")]
        if let Some(started) = render_started {
            tracing::info!(target: "mary.nemotron.timing", phase = "render",
                wall_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                ok = rendered.is_ok(),
                prompt_tokens = rendered.as_ref().map_or(0, |p| p.token_ids.len()));
        }
        let prompt = match rendered {
            Ok(prompt) => prompt,
            Err(error) => return rejected(&self.session, format!("render: {error:#}")),
        };
        let parser =
            OutputParser::new(&self.codec, options.enable_thinking, options.max_new_tokens);
        let mut output = run_turn(
            &mut self.session,
            &mut self.sampler,
            &prompt.token_ids,
            options.max_new_tokens,
            &mut cancelled,
            parser,
        );
        if !options.tools_enabled {
            output.completion.proposals.clear();
        }
        output
    }

    /// Multimodal turn over one native observation.
    ///
    /// Renders `history` via [`ChatCodec::render_multimodal`], validates all
    /// tokens and image spans before any mutation, and encodes ONLY distinct
    /// uncommitted image digests (those with spans at or past the post-reuse /
    /// post-reset prefix boundary) on CUDA via the attached
    /// [`NemotronVisionTower`]. Callers only need to include prepared images for
    /// uncommitted suffix spans in `images`; already-committed prefix images are
    /// never re-encoded.
    pub fn turn_multimodal(
        &mut self,
        history: &MultimodalHistory,
        images: &BTreeMap<[u8; 32], PreparedVisionImage>,
        options: TurnOptions,
        mut cancelled: impl FnMut() -> bool,
    ) -> TurnOutput {
        #[cfg(feature = "nemotron-timing")]
        let render_started =
            tracing::enabled!(target: "mary.nemotron.timing", tracing::Level::INFO)
                .then(std::time::Instant::now);
        let rendered = self.render_multimodal_prompt(history, options);
        #[cfg(feature = "nemotron-timing")]
        if let Some(started) = render_started {
            tracing::info!(target: "mary.nemotron.timing", phase = "render",
                wall_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                ok = rendered.is_ok(),
                prompt_tokens = rendered.as_ref().map_or(0, |p| p.token_ids.len()));
        }
        let prompt = match rendered {
            Ok(prompt) => prompt,
            Err(error) => return rejected(&self.session, format!("render: {error:#}")),
        };
        let parser =
            OutputParser::new(&self.codec, options.enable_thinking, options.max_new_tokens);
        let vision = self.vision.clone();
        let expected_device = self.session.device().clone();
        let mut encode_fn = |prepared: &PreparedVisionImage| -> Result<CudaTensor> {
            let tower = vision.as_ref().expect("checked Some");
            ensure!(
                tower.device() == &expected_device,
                "vision tower CUDA device differs from session CUDA device"
            );
            tower.encode_image(prepared)
        };
        let encoder: Option<&mut dyn FnMut(&PreparedVisionImage) -> Result<CudaTensor>> =
            if vision.is_some() {
                Some(&mut encode_fn)
            } else {
                None
            };
        let mut output = run_turn_multimodal(
            &mut self.session,
            &mut self.sampler,
            &prompt,
            images,
            encoder,
            options.max_new_tokens,
            &mut cancelled,
            parser,
        );
        if !options.tools_enabled {
            output.completion.proposals.clear();
        }
        output
    }
}

// Private control-loop seams solely for scripted host tests; not a model,
// backend registry or numerical oracle. Production uses the actual Session
// and OutputParser below, unchanged kernels and their own state contracts.
trait Runtime {
    fn context_capacity(&self) -> usize;
    fn vocabulary_size(&self) -> usize;
    fn committed_ids(&self) -> &[u32];
    fn status(&self) -> Status;
    fn last_logits(&self) -> Option<&[f32]>;
    fn reset(&mut self) -> Result<()>;
    fn reset_for_prompt(&mut self, _ids: &[u32]) -> Result<()> {
        self.reset()
    }
    fn reset_for_prompt_sealed(&mut self, ids: &[u32], _seals: &[usize]) -> Result<PromptReset> {
        self.reset_for_prompt(ids).map(|()| PromptReset::Cleared)
    }
    fn can_reuse(&self, ids: &[u32]) -> bool {
        self.status() == Status::Ready && ids.starts_with(self.committed_ids())
    }
    fn observe_reuse(&self) {}
    fn append(&mut self, ids: &[u32]) -> Result<()>;
    fn prefill(
        &mut self,
        ids: &[u32],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<PrefillOutcome>;
}
impl<S: BlobStoreGet> Runtime for Session<S> {
    fn reset_for_prompt(&mut self, ids: &[u32]) -> Result<()> {
        Session::reset_for_prompt(self, ids).map_err(anyhow::Error::msg)
    }
    fn reset_for_prompt_sealed(&mut self, ids: &[u32], seals: &[usize]) -> Result<PromptReset> {
        Session::reset_for_prompt_sealed(self, ids, seals).map_err(anyhow::Error::msg)
    }
    fn can_reuse(&self, ids: &[u32]) -> bool {
        self.can_reuse_prefix(ids)
    }
    fn observe_reuse(&self) {
        Session::observe_reuse(self)
    }
    fn context_capacity(&self) -> usize {
        Session::capacity(self)
    }
    fn vocabulary_size(&self) -> usize {
        Session::vocab_size(self)
    }
    fn committed_ids(&self) -> &[u32] {
        Session::committed_ids(self)
    }
    fn status(&self) -> Status {
        Session::status(self)
    }
    fn last_logits(&self) -> Option<&[f32]> {
        Session::last_logits(self).map(|v| v.values)
    }
    fn reset(&mut self) -> Result<()> {
        Session::reset(self).map_err(anyhow::Error::msg)
    }
    fn append(&mut self, ids: &[u32]) -> Result<()> {
        self.append_ids(ids).map(|_| ()).map_err(anyhow::Error::msg)
    }
    fn prefill(
        &mut self,
        ids: &[u32],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<PrefillOutcome> {
        self.prefill_ids(ids, cancelled).map_err(anyhow::Error::msg)
    }
}
trait MultimodalRuntime: Runtime {
    type Embedding;
    fn can_reuse_multimodal(&self, ids: &[u32], images: &[RenderedImageSpan]) -> bool;
    fn planned_multimodal_from(&self, ids: &[u32], images: &[RenderedImageSpan]) -> usize;
    fn reset_for_multimodal_prompt(
        &mut self,
        ids: &[u32],
        images: &[RenderedImageSpan],
    ) -> Result<()>;
    fn reset_for_multimodal_prompt_sealed(
        &mut self,
        ids: &[u32],
        images: &[RenderedImageSpan],
        _seals: &[usize],
    ) -> Result<PromptReset> {
        self.reset_for_multimodal_prompt(ids, images)
            .map(|()| PromptReset::Cleared)
    }
    fn prefill_multimodal(
        &mut self,
        ids: &[u32],
        images: &[(usize, [u8; 32], &Self::Embedding)],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<PrefillOutcome>;
}
impl<S: BlobStoreGet> MultimodalRuntime for Session<S> {
    type Embedding = CudaTensor;
    fn can_reuse_multimodal(&self, ids: &[u32], images: &[RenderedImageSpan]) -> bool {
        self.can_reuse_multimodal_prefix(ids, images)
    }
    fn planned_multimodal_from(&self, ids: &[u32], images: &[RenderedImageSpan]) -> usize {
        Session::planned_multimodal_from(self, ids, images)
    }
    fn reset_for_multimodal_prompt(
        &mut self,
        ids: &[u32],
        images: &[RenderedImageSpan],
    ) -> Result<()> {
        Session::reset_for_multimodal_prompt(self, ids, images).map_err(anyhow::Error::msg)
    }
    fn reset_for_multimodal_prompt_sealed(
        &mut self,
        ids: &[u32],
        images: &[RenderedImageSpan],
        seals: &[usize],
    ) -> Result<PromptReset> {
        Session::reset_for_multimodal_prompt_sealed(self, ids, images, seals)
            .map_err(anyhow::Error::msg)
    }
    fn prefill_multimodal(
        &mut self,
        ids: &[u32],
        images: &[(usize, [u8; 32], &CudaTensor)],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<PrefillOutcome> {
        let bindings: Vec<ImageEmbedding<'_>> = images
            .iter()
            .map(|&(start, digest, embeddings)| ImageEmbedding {
                start,
                digest,
                embeddings,
            })
            .collect();
        self.prefill_ids_with_images(ids, &bindings, cancelled)
            .map_err(anyhow::Error::msg)
    }
}
trait Decoder {
    fn push(&mut self, id: u32) -> Result<PartialOutput>;
    fn finish(self, stop: StopReason) -> Result<Completion>;
}
impl Decoder for OutputParser<'_> {
    fn push(&mut self, id: u32) -> Result<PartialOutput> {
        ensure!(
            OutputParser::push(self, &[id]),
            "parser emission bound exceeded"
        );
        self.snapshot()
    }
    fn finish(self, stop: StopReason) -> Result<Completion> {
        OutputParser::finish(self, stop)
    }
}

fn validate_prompt(runtime: &impl Runtime, ids: &[u32]) -> Result<()> {
    ensure!(
        !ids.is_empty() && ids.len() <= runtime.context_capacity(),
        "empty prompt or prompt exceeds session capacity"
    );
    validate_prompt_ids(runtime, ids)
}

fn validate_prompt_ids(runtime: &impl Runtime, ids: &[u32]) -> Result<()> {
    ensure!(
        ids.iter()
            .all(|&id| (id as usize) < runtime.vocabulary_size()),
        "prompt ID outside session vocabulary"
    );
    Ok(())
}

fn admit_prompt(
    runtime: &impl Runtime,
    prompt: RenderedPrompt,
    requested_new_tokens: usize,
) -> Result<PromptAdmission> {
    // Capacity must not hide malformed data: scan the complete prompt's IDs
    // even when its length already exceeds context. turn() keeps its existing
    // validation behavior; this strict preflight supplies the typed rejection.
    ensure!(!prompt.token_ids.is_empty(), "empty prompt");
    validate_prompt_ids(runtime, &prompt.token_ids)?;
    let reserved_attended_tokens = prompt
        .token_ids
        .len()
        .checked_add(requested_new_tokens)
        .context("prompt plus generation reserve overflows usize")?;
    if reserved_attended_tokens > runtime.context_capacity() {
        return Err(PromptCapacityExceeded {
            required_tokens: reserved_attended_tokens,
            capacity: runtime.context_capacity(),
        }
        .into());
    }
    Ok(PromptAdmission {
        prompt,
        requested_new_tokens,
        reserved_attended_tokens,
        capacity: runtime.context_capacity(),
    })
}

fn admit_multimodal_prompt(
    runtime: &impl Runtime,
    prompt: RenderedPrompt,
    requested_new_tokens: usize,
) -> Result<PromptAdmission> {
    ensure!(!prompt.token_ids.is_empty(), "empty prompt");
    validate_prompt_ids(runtime, &prompt.token_ids)?;
    validate_image_spans(&prompt.token_ids, &prompt.images, true).map_err(anyhow::Error::msg)?;
    admit_prompt(runtime, prompt, requested_new_tokens)
}

/// The exact rendered token IDs of `history`'s first `messages` messages, as
/// the prefix of a prompt whose complete rendering is `full_ids`: whole
/// messages, no generation prompt, the same render options. Refused unless
/// they are an exact token prefix of `full_ids`, since an adapted rendering
/// may change earlier tokens and equal text does not imply equal tokens.
/// `messages == 0` is the SYSTEM FRAME: the system turn with its tool
/// schemas, which is a whole-message boundary like any other.
pub fn prefix_token_ids(
    codec: &ChatCodec,
    history: &History,
    full_ids: &[u32],
    messages: usize,
    enable_thinking: bool,
    tools_enabled: bool,
) -> Result<Vec<u32>> {
    ensure!(
        messages <= history.messages.len(),
        "prefix boundary exceeds history"
    );
    let mut prefix = history.clone();
    prefix.messages.truncate(messages);
    let rendered = codec.render_adapted(
        &prefix,
        RenderOptions {
            enable_thinking,
            medium_effort: false,
            add_generation_prompt: false,
            tools_enabled,
        },
    )?;
    ensure!(
        full_ids.starts_with(&rendered.token_ids),
        "prefix is not an exact token prefix of the prompt"
    );
    Ok(rendered.token_ids)
}

/// Multimodal counterpart to [`prefix_token_ids`]: renders `history`'s first
/// `messages` messages (`0`: the system frame with tool schemas) and requires
/// both exact token prefix equality and exact image-span equality across
/// `0..rendered.token_ids.len()` (with no image span straddling that boundary).
pub fn prefix_multimodal_token_ids(
    codec: &ChatCodec,
    history: &MultimodalHistory,
    full_prompt: &RenderedPrompt,
    messages: usize,
    enable_thinking: bool,
    tools_enabled: bool,
) -> Result<Vec<u32>> {
    ensure!(
        messages <= history.messages.len(),
        "prefix boundary exceeds history"
    );
    let mut prefix = history.clone();
    prefix.messages.truncate(messages);
    let rendered = codec.render_multimodal(
        &prefix,
        RenderOptions {
            enable_thinking,
            medium_effort: false,
            add_generation_prompt: false,
            tools_enabled,
        },
    )?;
    let prefix_len = rendered.token_ids.len();
    ensure!(
        full_prompt.token_ids.starts_with(&rendered.token_ids),
        "prefix is not an exact token prefix of the prompt"
    );
    let mut matched = 0usize;
    for span in &full_prompt.images {
        if span.start < prefix_len {
            ensure!(
                span.start
                    .checked_add(span.len)
                    .is_some_and(|end| end <= prefix_len)
                    && rendered.images.get(matched) == Some(span),
                "prefix image spans differ from the prompt"
            );
            matched += 1;
        }
    }
    ensure!(
        matched == rendered.images.len(),
        "prefix image spans differ from the prompt"
    );
    Ok(rendered.token_ids)
}

fn collect_text_seals(
    codec: &ChatCodec,
    history: &History,
    full_ids: &[u32],
    sealed_messages: &[usize],
    enable_thinking: bool,
    tools_enabled: bool,
) -> Vec<usize> {
    if !sealed_messages.windows(2).all(|w| w[0] < w[1]) {
        return Vec::new();
    }
    let mut offered = Vec::with_capacity(sealed_messages.len());
    for &count in sealed_messages {
        if let Ok(ids) = prefix_token_ids(
            codec,
            history,
            full_ids,
            count,
            enable_thinking,
            tools_enabled,
        ) {
            let len = ids.len();
            if len > 0 && offered.last().is_none_or(|&prev| len > prev) {
                offered.push(len);
            }
        }
    }
    offered
}

fn collect_multimodal_seals(
    codec: &ChatCodec,
    history: &MultimodalHistory,
    full_prompt: &RenderedPrompt,
    sealed_messages: &[usize],
    enable_thinking: bool,
    tools_enabled: bool,
) -> Vec<usize> {
    if !sealed_messages.windows(2).all(|w| w[0] < w[1]) {
        return Vec::new();
    }
    let mut offered = Vec::with_capacity(sealed_messages.len());
    for &count in sealed_messages {
        if let Ok(ids) = prefix_multimodal_token_ids(
            codec,
            history,
            full_prompt,
            count,
            enable_thinking,
            tools_enabled,
        ) {
            let len = ids.len();
            if len > 0 && offered.last().is_none_or(|&prev| len > prev) {
                offered.push(len);
            }
        }
    }
    offered
}

fn replace_admitted(
    runtime: &mut impl Runtime,
    admission: Result<PromptAdmission>,
    seals: &[usize],
) -> ReplacementOutcome {
    let admission = match admission {
        Ok(value) => value,
        Err(error) => {
            return ReplacementOutcome::RejectedUnchanged {
                error: format!("{error:#}"),
            };
        }
    };
    match runtime.reset_for_prompt_sealed(&admission.prompt.token_ids, seals) {
        Ok(reset) => ReplacementOutcome::ReadyForAssignment {
            admission,
            offered_seals: seals.to_vec(),
            reset,
        },
        Err(error) => ReplacementOutcome::ResetFailedTerminal {
            error: format!("{error:#}"),
            session_status: runtime.status(),
            committed_tokens: runtime.committed_ids().len(),
        },
    }
}

fn replace_admitted_multimodal(
    runtime: &mut impl MultimodalRuntime,
    admission: Result<PromptAdmission>,
    seals: &[usize],
) -> ReplacementOutcome {
    let admission = match admission {
        Ok(value) => value,
        Err(error) => {
            return ReplacementOutcome::RejectedUnchanged {
                error: format!("{error:#}"),
            };
        }
    };
    match runtime.reset_for_multimodal_prompt_sealed(
        &admission.prompt.token_ids,
        &admission.prompt.images,
        seals,
    ) {
        Ok(reset) => ReplacementOutcome::ReadyForAssignment {
            admission,
            offered_seals: seals.to_vec(),
            reset,
        },
        Err(error) => ReplacementOutcome::ResetFailedTerminal {
            error: format!("{error:#}"),
            session_status: runtime.status(),
            committed_tokens: runtime.committed_ids().len(),
        },
    }
}

fn rejected(runtime: &impl Runtime, error: String) -> TurnOutput {
    TurnOutput {
        emitted_ids: Vec::new(),
        completion: Completion {
            partial: PartialOutput::default(),
            stop: StopReason::Error(error),
            proposals: Vec::new(),
        },
        decoded_complete: true,
        limit: None,
        committed_tokens: runtime.committed_ids().len(),
        session_status: runtime.status(),
    }
}

/// One cheap observation at the actual synchronous append boundary. Interest
/// in this span does not enable the optional per-expert host timing target.
fn append_with_progress(
    runtime: &mut impl Runtime,
    ids: &[u32],
    role: &'static str,
    prompt_tokens: usize,
    cancelled: Option<&mut dyn FnMut() -> bool>,
) -> Result<PrefillOutcome> {
    let span = tracing::info_span!(
        target: "mary.nemotron.progress", "native_append",
        role, committed_before = runtime.committed_ids().len(),
        attempted_tokens = ids.len(), prompt_tokens,
        append_returned = tracing::field::Empty, append_ok = tracing::field::Empty,
        append_cancelled = tracing::field::Empty,
        completed_tokens = tracing::field::Empty, committed_after = tracing::field::Empty,
        session_ready = tracing::field::Empty, append_wall_ns = tracing::field::Empty,
    );
    let started = (!span.is_disabled()).then(std::time::Instant::now);
    // This guard never crosses an async suspension. On unwind only the initial
    // fields (and possibly span end) exist: absence is not successful progress.
    let _entered = span.enter();
    // The entered append remains the direct parent of every prefill step.
    let result = match cancelled {
        Some(cancelled) => runtime.prefill(ids, cancelled),
        None => runtime.append(ids).map(|()| PrefillOutcome::Completed),
    };
    if let Some(started) = started {
        let wall_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        // Each late field is recorded once: the sink retains facts, not updates.
        // Poisoned committed counts are diagnostics, not reusable state claims.
        span.record("append_returned", true);
        let completed = matches!(&result, Ok(PrefillOutcome::Completed));
        span.record("append_ok", completed);
        span.record(
            "append_cancelled",
            matches!(&result, Ok(PrefillOutcome::Cancelled)),
        );
        span.record("completed_tokens", if completed { ids.len() } else { 0 });
        span.record("committed_after", runtime.committed_ids().len());
        span.record("session_ready", runtime.status() == Status::Ready);
        span.record("append_wall_ns", wall_ns);
    }
    result
}

fn append_with_progress_multimodal<R: MultimodalRuntime>(
    runtime: &mut R,
    ids: &[u32],
    images: &[(usize, [u8; 32], &R::Embedding)],
    prompt_tokens: usize,
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<PrefillOutcome> {
    let span = tracing::info_span!(
        target: "mary.nemotron.progress", "native_append",
        role = "prompt", committed_before = runtime.committed_ids().len(),
        attempted_tokens = ids.len(), prompt_tokens,
        append_returned = tracing::field::Empty, append_ok = tracing::field::Empty,
        append_cancelled = tracing::field::Empty,
        completed_tokens = tracing::field::Empty, committed_after = tracing::field::Empty,
        session_ready = tracing::field::Empty, append_wall_ns = tracing::field::Empty,
    );
    let started = (!span.is_disabled()).then(std::time::Instant::now);
    let _entered = span.enter();
    let result = runtime.prefill_multimodal(ids, images, cancelled);
    if let Some(started) = started {
        let wall_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        span.record("append_returned", true);
        let completed = matches!(&result, Ok(PrefillOutcome::Completed));
        span.record("append_ok", completed);
        span.record(
            "append_cancelled",
            matches!(&result, Ok(PrefillOutcome::Cancelled)),
        );
        span.record("completed_tokens", if completed { ids.len() } else { 0 });
        span.record("committed_after", runtime.committed_ids().len());
        span.record("session_ready", runtime.status() == Status::Ready);
        span.record("append_wall_ns", wall_ns);
    }
    result
}

fn format_digest_prefix(digest: &[u8; 32]) -> String {
    digest[..4]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()
}

fn decode_loop(
    runtime: &mut impl Runtime,
    sampler: &mut Sampler,
    prompt_len: usize,
    max_new: usize,
    cancelled: &mut impl FnMut() -> bool,
    decoder: &mut impl Decoder,
    emitted: &mut Vec<u32>,
    partial: &mut PartialOutput,
    decoded_complete: &mut bool,
    #[cfg(feature = "nemotron-timing")] timing: Option<&mut TurnTiming>,
) -> Result<(StopReason, Option<LimitCause>)> {
    #[cfg(feature = "nemotron-timing")]
    let mut timing = timing;
    // An exact already-committed prompt uses last_logits, never append([]).
    loop {
        if cancelled() {
            return Ok((StopReason::Cancelled, None));
        }
        let logits = runtime
            .last_logits()
            .context("ready prefix has no next logits")?;
        // Preserve Session's strict finite-row contract rather than letting
        // Sampler's general nonfinite-exclusion policy hide a runtime fault.
        ensure!(
            logits.len() == runtime.vocabulary_size() && logits.iter().all(|v| v.is_finite()),
            "invalid native next-logit row"
        );
        let id = u32::try_from(sampler.token(logits)?).context("sampled ID exceeds u32")?;
        emitted.push(id); // Retain even if parser/decoder subsequently fails.
        *partial = match decoder.push(id) {
            Ok(value) => value,
            Err(error) => {
                *decoded_complete = false;
                return Err(error.context("decode emission"));
            }
        };
        if let Some(error) = &partial.protocol_error {
            anyhow::bail!("output protocol: {error}");
        }
        // EOS at the last emission slot is EOS, not Budget. No EOS feedback.
        if matches!(id, 2 | 11) {
            return Ok((StopReason::Eos { id }, None));
        }
        if emitted.len() == max_new {
            return Ok((StopReason::Budget, Some(LimitCause::TokenBudget)));
        }
        if cancelled() {
            return Ok((StopReason::Cancelled, None));
        }
        if runtime.committed_ids().len() == runtime.context_capacity() {
            return Ok((StopReason::Budget, Some(LimitCause::Context)));
        }
        // Only request a successor when another emission is allowed. A
        // failed append retains the emitted ID and Session's actual status.
        #[cfg(feature = "nemotron-timing")]
        let started = timing.as_ref().map(|_| std::time::Instant::now());
        let append = append_with_progress(runtime, &[id], "generated", prompt_len, None);
        #[cfg(feature = "nemotron-timing")]
        if let (Some(timing), Some(started)) = (timing.as_deref_mut(), started) {
            timing
                .generated
                .record(started.elapsed(), 1, append.is_ok());
        }
        append.context("generated-token append")?;
    }
}

fn finish_turn(
    runtime: &impl Runtime,
    prompt_len: usize,
    run: Result<(StopReason, Option<LimitCause>)>,
    emitted: Vec<u32>,
    partial: PartialOutput,
    mut decoded_complete: bool,
    decoder: impl Decoder,
    #[cfg(feature = "nemotron-timing")] timing: Option<TurnTiming>,
) -> TurnOutput {
    let (stop, mut limit) = match run {
        Ok(value) => value,
        Err(error) => (StopReason::Error(format!("{error:#}")), None),
    };
    let fallback = |stop| Completion {
        partial: partial.clone(),
        stop,
        proposals: Vec::new(),
    };
    let mut completion = if decoded_complete {
        match decoder.finish(stop.clone()) {
            Ok(mut value) => {
                if let Some(error) = &value.partial.protocol_error {
                    // Grammar failure is NOT text-decoding failure. Preserve
                    // this newest partial and any original runtime error.
                    let message = match &stop {
                        StopReason::Error(original) => {
                            format!("{original}; output protocol: {error}")
                        }
                        _ => format!("output protocol: {error}"),
                    };
                    value.stop = StopReason::Error(message);
                    value.proposals.clear();
                }
                value
            }
            Err(error) => {
                decoded_complete = false;
                let message = match stop {
                    StopReason::Error(original) => format!("{original}; output finish: {error:#}"),
                    _ => format!("output finish: {error:#}"),
                };
                fallback(StopReason::Error(message))
            }
        }
    } else {
        fallback(stop)
    };
    if !matches!(completion.stop, StopReason::Eos { .. }) {
        completion.proposals.clear();
    }
    if !matches!(completion.stop, StopReason::Budget) {
        limit = None;
    }
    #[cfg(feature = "nemotron-timing")]
    if let Some(timing) = timing {
        timing.emit(
            prompt_len,
            emitted.len(),
            runtime.committed_ids().len(),
            matches!(completion.stop, StopReason::Error(_)),
        );
    }
    let _ = prompt_len;
    TurnOutput {
        emitted_ids: emitted,
        completion,
        decoded_complete,
        limit,
        committed_tokens: runtime.committed_ids().len(),
        session_status: runtime.status(),
    }
}

fn run_turn(
    runtime: &mut impl Runtime,
    sampler: &mut Sampler,
    prompt: &[u32],
    max_new: usize,
    cancelled: &mut impl FnMut() -> bool,
    mut decoder: impl Decoder,
) -> TurnOutput {
    #[cfg(feature = "nemotron-timing")]
    let mut timing = TurnTiming::start(runtime.committed_ids().len());
    let mut emitted = Vec::new();
    let mut partial = PartialOutput::default();
    let mut decoded_complete = true;
    let run = (|| -> Result<(StopReason, Option<LimitCause>)> {
        // All prompt IDs, not just the first chunk, before ANY mutation.
        validate_prompt(runtime, prompt)?;
        if max_new == 0 {
            return Ok((StopReason::Budget, Some(LimitCause::TokenBudget)));
        }
        if cancelled() {
            return Ok((StopReason::Cancelled, None));
        }
        let reuse = runtime.can_reuse(prompt);
        if !reuse {
            #[cfg(feature = "nemotron-timing")]
            let started = timing.as_ref().map(|_| std::time::Instant::now());
            let reset = runtime.reset_for_prompt(prompt);
            #[cfg(feature = "nemotron-timing")]
            if let (Some(timing), Some(started)) = (&mut timing, started) {
                timing.reset.record(started.elapsed(), 0, reset.is_ok());
            }
            reset.context("reset before prefix replacement")?;
        } else {
            runtime.observe_reuse();
        }
        let from = runtime.committed_ids().len();
        #[cfg(feature = "nemotron-timing")]
        if let Some(timing) = &mut timing {
            timing.reused_tokens = from;
        }
        if from < prompt.len() {
            #[cfg(feature = "nemotron-timing")]
            let started = timing.as_ref().map(|_| std::time::Instant::now());
            let append = append_with_progress(
                runtime,
                &prompt[from..],
                "prompt",
                prompt.len(),
                Some(&mut *cancelled),
            );
            #[cfg(feature = "nemotron-timing")]
            if let (Some(timing), Some(started)) = (&mut timing, started) {
                timing.prompt.record(
                    started.elapsed(),
                    prompt.len() - from,
                    matches!(&append, Ok(PrefillOutcome::Completed)),
                );
            }
            if append.context("prompt prefill")? == PrefillOutcome::Cancelled {
                return Ok((StopReason::Cancelled, None));
            }
        }
        decode_loop(
            runtime,
            sampler,
            prompt.len(),
            max_new,
            cancelled,
            &mut decoder,
            &mut emitted,
            &mut partial,
            &mut decoded_complete,
            #[cfg(feature = "nemotron-timing")]
            timing.as_mut(),
        )
    })();
    finish_turn(
        runtime,
        prompt.len(),
        run,
        emitted,
        partial,
        decoded_complete,
        decoder,
        #[cfg(feature = "nemotron-timing")]
        timing,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_turn_multimodal<R: MultimodalRuntime>(
    runtime: &mut R,
    sampler: &mut Sampler,
    prompt: &RenderedPrompt,
    images: &BTreeMap<[u8; 32], PreparedVisionImage>,
    mut encode_image: Option<&mut dyn FnMut(&PreparedVisionImage) -> Result<R::Embedding>>,
    max_new: usize,
    cancelled: &mut impl FnMut() -> bool,
    mut decoder: impl Decoder,
) -> TurnOutput {
    #[cfg(feature = "nemotron-timing")]
    let mut timing = TurnTiming::start(runtime.committed_ids().len());
    let mut emitted = Vec::new();
    let mut partial = PartialOutput::default();
    let mut decoded_complete = true;
    let run = (|| -> Result<(StopReason, Option<LimitCause>)> {
        validate_prompt(runtime, &prompt.token_ids)?;
        validate_image_spans(&prompt.token_ids, &prompt.images, true)
            .map_err(anyhow::Error::msg)?;
        if max_new == 0 {
            return Ok((StopReason::Budget, Some(LimitCause::TokenBudget)));
        }
        if cancelled() {
            return Ok((StopReason::Cancelled, None));
        }
        let reuse = runtime.can_reuse_multimodal(&prompt.token_ids, &prompt.images);
        let planned_from = runtime.planned_multimodal_from(&prompt.token_ids, &prompt.images);
        let mut suffix_spans = Vec::new();
        for span in &prompt.images {
            if span.start < planned_from {
                ensure!(
                    span.start
                        .checked_add(span.len)
                        .is_some_and(|end| end <= planned_from),
                    "image span crosses reusable prefix boundary"
                );
            } else {
                suffix_spans.push(*span);
            }
        }
        let mut encoded_by_digest: BTreeMap<[u8; 32], R::Embedding> = BTreeMap::new();
        if !suffix_spans.is_empty() {
            let encode = encode_image.as_deref_mut().context(
                "multimodal prompt contains uncommitted images, but no vision tower is attached",
            )?;
            // Validate every required suffix digest and token count before
            // running any CUDA vision encoding or mutating session state.
            for span in &suffix_spans {
                let prepared = images.get(&span.digest).with_context(|| {
                    format!(
                        "missing prepared vision image for digest {}",
                        format_digest_prefix(&span.digest)
                    )
                })?;
                ensure!(
                    prepared.num_image_tokens() == span.len,
                    "prepared vision image token count ({}) disagrees with rendered span length ({})",
                    prepared.num_image_tokens(),
                    span.len
                );
            }
            for span in &suffix_spans {
                if !encoded_by_digest.contains_key(&span.digest) {
                    if cancelled() {
                        return Ok((StopReason::Cancelled, None));
                    }
                    let prepared = &images[&span.digest];
                    let embedding = encode(prepared).context("encode vision image")?;
                    encoded_by_digest.insert(span.digest, embedding);
                }
            }
            if cancelled() {
                return Ok((StopReason::Cancelled, None));
            }
        }
        if !reuse {
            #[cfg(feature = "nemotron-timing")]
            let started = timing.as_ref().map(|_| std::time::Instant::now());
            let reset = runtime.reset_for_multimodal_prompt(&prompt.token_ids, &prompt.images);
            #[cfg(feature = "nemotron-timing")]
            if let (Some(timing), Some(started)) = (&mut timing, started) {
                timing.reset.record(started.elapsed(), 0, reset.is_ok());
            }
            reset.context("reset before multimodal prefix replacement")?;
        } else {
            runtime.observe_reuse();
        }
        let from = runtime.committed_ids().len();
        ensure!(
            from == planned_from,
            "multimodal prefix boundary shifted after reset"
        );
        #[cfg(feature = "nemotron-timing")]
        if let Some(timing) = &mut timing {
            timing.reused_tokens = from;
        }
        if from < prompt.token_ids.len() {
            let suffix_embeddings: Vec<(usize, [u8; 32], &R::Embedding)> = suffix_spans
                .iter()
                .map(|span| {
                    (
                        span.start - from,
                        span.digest,
                        encoded_by_digest
                            .get(&span.digest)
                            .expect("suffix digest encoded above"),
                    )
                })
                .collect();
            #[cfg(feature = "nemotron-timing")]
            let started = timing.as_ref().map(|_| std::time::Instant::now());
            let append = append_with_progress_multimodal(
                runtime,
                &prompt.token_ids[from..],
                &suffix_embeddings,
                prompt.token_ids.len(),
                &mut *cancelled,
            );
            #[cfg(feature = "nemotron-timing")]
            if let (Some(timing), Some(started)) = (&mut timing, started) {
                timing.prompt.record(
                    started.elapsed(),
                    prompt.token_ids.len() - from,
                    matches!(&append, Ok(PrefillOutcome::Completed)),
                );
            }
            drop(suffix_embeddings);
            drop(encoded_by_digest);
            if append.context("multimodal prompt prefill")? == PrefillOutcome::Cancelled {
                return Ok((StopReason::Cancelled, None));
            }
        } else {
            drop(encoded_by_digest);
        }
        decode_loop(
            runtime,
            sampler,
            prompt.token_ids.len(),
            max_new,
            cancelled,
            &mut decoder,
            &mut emitted,
            &mut partial,
            &mut decoded_complete,
            #[cfg(feature = "nemotron-timing")]
            timing.as_mut(),
        )
    })();
    finish_turn(
        runtime,
        prompt.token_ids.len(),
        run,
        emitted,
        partial,
        decoded_complete,
        decoder,
        #[cfg(feature = "nemotron-timing")]
        timing,
    )
}

// Ephemeral counters for this one call, not another trace/history model. Timers
// wrap the existing synchronous returns, including their fences, reads, uploads
// and possible first-use compilation. They are NOT GPU execution durations.
// No feature or no interested subscriber => no Instant reads, no extra fences.
#[cfg(feature = "nemotron-timing")]
#[derive(Default)]
struct CallTiming {
    wall_ns: u64,
    calls: usize,
    completed_calls: usize,
    attempted_tokens: usize,
    completed_tokens: usize,
}

#[cfg(feature = "nemotron-timing")]
impl CallTiming {
    fn record(&mut self, elapsed: std::time::Duration, tokens: usize, ok: bool) {
        self.wall_ns = self
            .wall_ns
            .saturating_add(elapsed.as_nanos().min(u64::MAX as u128) as u64);
        self.calls = self.calls.saturating_add(1);
        self.attempted_tokens = self.attempted_tokens.saturating_add(tokens);
        if ok {
            self.completed_calls = self.completed_calls.saturating_add(1);
            self.completed_tokens = self.completed_tokens.saturating_add(tokens);
        }
    }
}

#[cfg(feature = "nemotron-timing")]
struct TurnTiming {
    started: std::time::Instant,
    committed_before: usize,
    reused_tokens: usize,
    reset: CallTiming,
    prompt: CallTiming,
    generated: CallTiming,
}

#[cfg(feature = "nemotron-timing")]
impl TurnTiming {
    fn start(committed_before: usize) -> Option<Self> {
        tracing::enabled!(target: "mary.nemotron.timing", tracing::Level::INFO).then(|| Self {
            started: std::time::Instant::now(),
            committed_before,
            reused_tokens: 0,
            reset: CallTiming::default(),
            prompt: CallTiming::default(),
            generated: CallTiming::default(),
        })
    }

    fn emit(
        self,
        prompt_tokens: usize,
        emitted_tokens: usize,
        attended_tokens: usize,
        error: bool,
    ) {
        tracing::info!(target: "mary.nemotron.timing", phase = "generation",
            wall_ns = self.started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            committed_before = self.committed_before, reused_tokens = self.reused_tokens,
            prompt_tokens, emitted_tokens, attended_tokens, error,
            reset_ns = self.reset.wall_ns, reset_calls = self.reset.calls,
            reset_completed = self.reset.completed_calls,
            prompt_append_ns = self.prompt.wall_ns, prompt_append_calls = self.prompt.calls,
            prompt_append_completed = self.prompt.completed_calls,
            prompt_attempted_tokens = self.prompt.attempted_tokens,
            prompt_attended_tokens = self.prompt.completed_tokens,
            generated_append_ns = self.generated.wall_ns,
            generated_append_calls = self.generated.calls,
            generated_append_completed = self.generated.completed_calls,
            generated_attempted_tokens = self.generated.attempted_tokens,
            generated_attended_tokens = self.generated.completed_tokens);
    }
}

#[cfg(test)]
#[path = "generation_tests.rs"]
mod tests;
