//! B1 native IDs -> last-row logits. No sampling, codec, tool execution or CPU
//! inference. A completed chunk is the only publication boundary. A failed
//! append is NOT rolled back: all component state becomes unusable until reset.
//!
//! reset() releases retained operands only after successful fences; a sync Err
//! is not a drain. Normal drop returns owned allocations to the stream-ordered
//! runtime, not to an external host allocator. Internal
//! kernel scratch follows CubeCL's managed stream allocator, as in the existing
//! components. This API does not promise recovery from a lost CUDA context or
//! turn dropping the owner into a reliable device drain. No mmap/external
//! aliases or bypass-runtime CUDA launches are used by this assembly.

pub use super::chat::RenderedImageSpan as SessionImageSpan;
use super::{
    attention,
    chat::{IMG_CONTEXT_TOKEN_ID, RenderedImageSpan},
    fp8::{CudaTensor, Projection},
    ingress::config::{LayerKind, TextConfig},
    mamba2::{contract, gpu},
    moe,
};
use crate::model_collection::ModelSnapshot;
use burn::tensor::DType;
use cubecl::{
    cuda::{CudaDevice, CudaRuntime},
    prelude::*,
    server::Handle,
    stream_id::StreamId,
};
use half::bf16;
use std::sync::Arc;
use triblespace::{core::collection::CollectionHandle, prelude::*};

#[path = "session_source.rs"]
mod source;

#[path = "session_prefix.rs"]
mod prefix;
pub use prefix::{
    Prefix, PrefixAllocation, PrefixOwnership, PromptReset, prefix_admission, reseal_plan,
};
#[path = "session_checkpoint.rs"]
mod checkpoint;
pub use checkpoint::{
    KvChunk, PrefixCheckpoint, PrefixExecution, PrefixLayer, PrefixProvenance, PrefixStackBoundary,
    PrefixStackCheckpoint, RestoredPrefixStack, export_prefix_stack,
};
#[path = "session_checkpoint_manifest.rs"]
pub mod checkpoint_manifest;
#[path = "session_prefill.rs"]
mod prefill;
pub use prefill::{
    GroupedPrefillStats, PrefillAllocation, PrefillLayerStats, PrefillOutcome,
    admission as prefill_admission, prefill_grouped,
};
#[path = "session_grouped_decode.rs"]
mod grouped_decode;
pub use grouped_decode::{MAX_GROUPED_BATCH, decode_grouped};

type Result<T> = std::result::Result<T, String>;
const H: usize = 4096;
pub const MAX_CHUNK: usize = 256;

/// Explicit caller-selected observation coordinates. Collection is provenance,
/// not an extra authorization check; the held ModelSnapshot carries support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub collection: CollectionHandle,
    pub root: Id,
    pub config: Id,
    pub tokenizer_binding: Id,
    pub tokenizer_base: Id,
    pub pre_tokenizer: Id,
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub capacity: usize,
    /// Fixed weights including every routed expert of every MoE layer, KV,
    /// and one committed Mamba state per Mamba layer. Logical payload bytes,
    /// not allocator reservation or host staging; loading separately checks
    /// the device's actual free memory.
    pub max_resident_bytes: usize,
    /// Per-call logical transient allowance: short append OR an entire known
    /// prefill span, including its full-span buffers and tile workspace.
    /// NOT physical peak,
    /// host staging, allocator/JIT overhead or a whole-device reservation.
    pub max_chunk_bytes: usize,
}

/// CPU-only logical admission for a cold prompt. These payload totals exclude
/// host preparation/staging, allocator reservation, runtime and JIT overhead;
/// they are neither a physical peak estimate nor a whole-device reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admission {
    /// Immutable weights/KV plus one committed state per Mamba layer,
    /// excluding the expert bank.
    pub base_resident_bytes: usize,
    /// Resident experts per MoE layer: all of them (512), or 0 without MoE.
    /// The name predates the bank; it is kept for existing readers.
    pub expert_cache_pairs_per_moe: usize,
    /// The whole expert bank, every pair of every MoE layer, counted once.
    pub expert_cache_bytes: usize,
    /// base_resident_bytes + expert_cache_bytes.
    pub resident_bytes: usize,
    /// Actual ordinary prompt path, including full-span slabs when >256.
    pub prefill: PrefillAllocation,
    /// Short-append comparison only; a long prompt uses prefill above.
    pub first_chunk_tokens: usize,
    pub first_chunk_bytes: usize,
    pub max_prompt_chunk_bytes: usize,
    /// Exact largest logical chunk within capacity, independent of this
    /// prompt. Informational: only the actual prefill path is admitted.
    /// Future appends still enforce max_chunk_bytes before dispatch.
    pub max_capacity_chunk_bytes: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ready,
    Poisoned,
}
/// One image's projected BF16 embeddings (`[len, H]`, contiguous on the
/// session's CUDA device) to scatter into `[rows, H]` BF16 hidden states at
/// `start..start + len` (relative to the `ids` slice passed to the append or
/// prefill call).
#[derive(Clone, Copy)]
pub struct ImageEmbedding<'a> {
    pub start: usize,
    pub digest: [u8; 32],
    pub embeddings: &'a CudaTensor,
}
impl ImageEmbedding<'_> {
    /// Number of projected image tokens (leading dimension of `embeddings`).
    pub fn len(&self) -> usize {
        self.embeddings
            .meta
            .shape()
            .as_slice()
            .first()
            .copied()
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// These logits predict AFTER committed_ids, not a generated/attended token.
pub struct NextLogits<'a> {
    pub committed_len: usize,
    pub values: &'a [f32],
}

struct MambaWeights {
    config: contract::Config,
    input: Projection,
    output: Projection,
    conv: CudaTensor,
    bias: Option<CudaTensor>,
    a_log: CudaTensor,
    dt: CudaTensor,
    d: CudaTensor,
    gain: CudaTensor,
}
struct Mamba {
    weights: Arc<MambaWeights>,
    committed: Option<Arc<gpu::State<CudaRuntime>>>,
    staged: Option<gpu::State<CudaRuntime>>,
}
enum Mixer {
    Mamba(Mamba),
    Attention(attention::Attention),
    Moe(moe::Moe),
}
struct Layer {
    id: Id,
    norm: CudaTensor,
    mixer: Mixer,
}

enum MixerWeights {
    Mamba(Arc<MambaWeights>),
    Attention(Arc<attention::Weights>),
    Moe(Arc<moe::Weights>),
}
struct LayerWeights {
    id: Id,
    norm: CudaTensor,
    mixer: MixerWeights,
}

/// Immutable uploaded operands, every MoE layer's whole expert bank included,
/// and their exact held source observation. Shared only within this
/// process/device. All sequence state belongs to Sessions. Construction observes successful upload completion on
/// the origin stream before this owner can escape. This is not a certificate of
/// future device health. No raw mutable weight handles are exposed.
pub struct DeviceModel<S> {
    // Terminal execution health, not sequence state or a Session registry.
    health: ExecutionHealth,
    snapshot: Arc<ModelSnapshot<S>>,
    source: Source,
    client: ComputeClient<CudaRuntime>,
    device: CudaDevice,
    config: TextConfig,
    embedding: CudaTensor,
    final_norm: CudaTensor,
    head: Projection,
    layers: Vec<LayerWeights>,
}

/// Same-bank fatal-stop authority. Different DeviceModels may share a client:
/// the caller must still stop that WHOLE client after a fatal service failure.
/// This latch cannot be cleared by resetting or constructing a private owner.
#[derive(Default)]
pub(super) struct ExecutionHealth(std::sync::atomic::AtomicBool);
impl ExecutionHealth {
    pub(super) fn check(&self) -> Result<()> {
        if self.0.load(std::sync::atomic::Ordering::Acquire) {
            Err(
                "uploaded model stopped after grouped dispatch failure; stop the whole client"
                    .into(),
            )
        } else {
            Ok(())
        }
    }
    pub(super) fn dispatch(&self) -> DispatchHealth<'_> {
        DispatchHealth {
            health: self,
            completed: false,
        }
    }
}
pub(super) struct DispatchHealth<'a> {
    health: &'a ExecutionHealth,
    completed: bool,
}
impl DispatchHealth<'_> {
    pub(super) fn complete(mut self) {
        self.completed = true;
    }
}
impl Drop for DispatchHealth<'_> {
    fn drop(&mut self) {
        if !self.completed {
            // No fence, allocation or handle destruction on error/unwind.
            self.health
                .0
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

pub struct Session<S> {
    model: Arc<DeviceModel<S>>,
    // ComputeClient clones resolve the current stream dynamically. Keep every
    // append/reset (including its fence and unwind) on the construction stream,
    // even when this Send owner moves to another thread. Sessions constructed
    // on one thread share its stream; this is not a new concurrent scheduler.
    stream: StreamId,
    limits: Limits,
    layers: Vec<Layer>,
    status: Status,
    committed: Vec<u32>,
    committed_images: Vec<RenderedImageSpan>,
    logits: Vec<f32>,
    // Ordinary owning handles, never borrowed raw pointers. Keep outer values
    // across an uncertain append/reset. Component-private pending owners stay
    // inside their respective layers; Mamba staged states are installed early.
    pending: Vec<CudaTensor>,
    // Ordered stack of sealed prefixes, strictly increasing in token length.
    // Nested boundaries share all prior Arc<KvSegment>s with zero duplicate KV.
    seed: Option<Arc<[u32]>>,
    seed_images: Option<Arc<[RenderedImageSpan]>>,
    pending_seals: Vec<usize>,
    prefixes: Vec<Arc<Prefix<S>>>,
    // Holds an in-flight published or imported Prefix across attention private
    // buffer replacement so partial allocation failure retains live operands.
    publishing: Option<Arc<Prefix<S>>>,
    // Whether this owner's admission priced sealed boundaries (Mamba + logits
    // per boundary and multi-run suffix scratch). Only such an owner may reseal
    // in place, and never past `priced_boundaries`.
    reseedable: bool,
    priced_boundaries: usize,
    // Span-wide owners survive an error/unwind independently of the current
    // tile. A successful fence retires tile scratch, never these live slabs.
    span_pending: Option<prefill::Pending>,
    #[cfg(test)]
    fault: Option<Fault>,
    /// A one-token append runs its MoE layers without host syncs and checks
    /// them once per token (see `run`). Tests turn it off for the per-layer path.
    pub(super) deferred_decode: bool,
}

// Control injection except PrefixUpload, which queues the same checked CUDA
// descriptor rejection as the existing origin-upload fixture (no invalid copy).
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    AfterLayer(usize),
    /// Replace the residual input of this layer with NaN before it runs.
    NanBefore(usize),
    AfterCommit(usize),
    Reset,
    PanicAfterLayer(usize),
    PrefixUpload,
}
#[cfg(test)]
fn inject(fault: Option<Fault>, point: Fault) -> Result<()> {
    if fault == Some(point) {
        return Err("injected session control failure".into());
    }
    Ok(())
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or("session byte sum overflow".into())
}
fn bytes(dims: &[usize], width: usize) -> Result<usize> {
    dims.iter()
        .try_fold(width, |n, &d| {
            n.checked_mul(d)
                .filter(|&n| d > 0 && n <= u32::MAX as usize)
        })
        .ok_or("session empty/overflowing device extent".into())
}
fn mamba_config(c: &TextConfig) -> contract::Config {
    contract::Config {
        heads: c.mamba_num_heads,
        head_dim: c.mamba_head_dim,
        groups: c.n_groups,
        state_dim: c.ssm_state_size,
        conv_kernel: c.conv_kernel,
        norm_epsilon: c.layer_norm_epsilon,
        time_step_min: 0.0,
    } // Native fast policy, not the slow reference floor.
}
fn attention_limits(c: &TextConfig, l: Limits) -> attention::Limits {
    attention::Limits {
        context_limit: c.max_position_embeddings,
        capacity: l.capacity,
        max_resident_bytes: l.max_resident_bytes,
        max_working_bytes: l.max_chunk_bytes,
    }
}
fn moe_limits(l: Limits) -> moe::Limits {
    moe::Limits {
        max_resident_bytes: l.max_resident_bytes,
        max_working_bytes: l.max_chunk_bytes,
    }
}
fn validate_config(c: &TextConfig, l: Limits) -> Result<()> {
    if c.model_type != "nemotron_h"
        || c.hidden_size != H
        || c.vocab_size == 0
        || c.vocab_size % 8 != 0
        || c.layers_block_type.is_empty()
        || l.capacity == 0
        || l.capacity > c.max_position_embeddings
        || l.capacity > u32::MAX as usize
        || c.residual_in_fp32
        || c.tie_word_embeddings
        || c.attention_bias
        || c.sliding_window.is_some()
        || (c.num_attention_heads, c.num_key_value_heads, c.head_dim) != (32, 2, 128)
        || !c.layer_norm_epsilon.is_finite()
        || c.layer_norm_epsilon as f32 <= 0.0
        || !(c.layer_norm_epsilon as f32).is_finite()
        || c.mamba_hidden_act != "silu"
        || c.mamba_proj_bias
        || c.use_bias
        || c.time_step_limit[0].0 != 0.0
        || c.time_step_limit[1].0 != f64::INFINITY
        || c.mlp_hidden_act != "relu2"
        || c.mlp_bias
        || c.moe_shared_expert_overlap
        || (
            c.moe_latent_size,
            c.moe_intermediate_size,
            c.moe_shared_expert_intermediate_size,
        ) != (1024, 2688, 5376)
        || (
            c.n_routed_experts,
            c.n_shared_experts,
            c.num_experts_per_tok,
            c.n_group,
            c.topk_group,
        ) != (512, 1, 22, 1, 1)
        || !c.norm_topk_prob
        || c.routed_scaling_factor != 5.0
    {
        return Err("unsupported native hybrid configuration/capacity".into());
    }
    let m = mamba_config(c);
    let geometry = m.layout()?;
    if c.expand.checked_mul(H) != Some(geometry.inner)
        || geometry.projected % 8 != 0
        || geometry.inner % 32 != 0
        || !(1..=gpu::MAX_STATE).contains(&m.state_dim)
        || !(1..=gpu::MAX_CONV).contains(&m.conv_kernel)
    {
        return Err("unsupported native Mamba geometry".into());
    }
    // rescale_prenorm_residual is checkpoint initialization, not a forward op.
    Ok(())
}

/// Pure admission before upload, so a later layer cannot exceed the global
/// logical budget after earlier layers have already reserved their weights.
fn resident_bytes(c: &TextConfig, l: Limits) -> Result<usize> {
    Ok(resident_payload(c, l)?.total)
}

/// One resident total, with two parts of it named: the per-Session private
/// state and the shared expert bank. Neither is counted twice. `window` is
/// the most bytes uploaded between two releases of their host copies (one
/// per MoE layer and one at the end of loading).
struct ResidentPayload {
    total: usize,
    private: usize,
    bank: usize,
    window: usize,
}
fn resident_payload(c: &TextConfig, l: Limits) -> Result<ResidentPayload> {
    let mut private = 0;
    let mut bank = 0;
    let mut total = add(bytes(&[c.vocab_size, H], 3)?, bytes(&[H], 2)?)?;
    let (mut window, mut largest) = (total, 0);
    for kind in &c.layers_block_type {
        total = add(total, bytes(&[H], 2)?)?;
        window = add(window, bytes(&[H], 2)?)?;
        let state_before = private;
        let term = match kind {
            LayerKind::Attention => {
                let a = attention::admission(attention_limits(c, l))?;
                private = add(private, a.kv_bytes)?;
                a.resident_bytes
            }
            LayerKind::Moe => {
                let a = moe::admission(moe_limits(l))?;
                bank = add(bank, a.bank_bytes)?;
                add(a.fixed_bytes, a.bank_bytes)?
            }
            LayerKind::Mamba => {
                let m = mamba_config(c);
                let g = m.layout()?;
                let e = m.extents(1, 1)?;
                let mut n = add(bytes(&[g.projected, H], 1)?, bytes(&[H, g.inner], 1)?)?;
                for v in [
                    bytes(&[g.conv_channels, m.conv_kernel], 2)?,
                    bytes(&[m.heads], 12)?,
                    bytes(&[g.inner], 2)?,
                    bytes(&[e.conv], 2)?,
                    bytes(&[e.recurrent], 4)?,
                ] {
                    n = add(n, v)?;
                }
                if c.use_conv_bias {
                    n = add(n, bytes(&[g.conv_channels], 2)?)?;
                }
                private = add(
                    private,
                    add(bytes(&[e.conv], 2)?, bytes(&[e.recurrent], 4)?)?,
                )?;
                n
            }
        };
        total = add(total, term)?;
        // KV and Mamba state are allocated, not uploaded.
        window = add(window, term - (private - state_before))?;
        if matches!(kind, LayerKind::Moe) {
            largest = largest.max(window);
            window = 0;
        }
    }
    if total > l.max_resident_bytes {
        return Err("session aggregate resident budget exceeded".into());
    }
    Ok(ResidentPayload {
        total,
        private,
        bank,
        window: largest.max(window),
    })
}

/// The largest working set one call may hold: the cold prefill of the whole
/// capacity, or the widest late decode chunk, within the caller's allowance.
/// A multi-boundary seeded Session's suffix reads `k + 1` key runs, which can
/// need more than the cold span; the worst split places `k = boundaries.min(C - 1)`
/// one-token segments before the `C - k` suffix, so a seeded preflight prices
/// that span and late chunk too.
fn transient_bytes(c: &TextConfig, l: Limits, boundaries: usize) -> Result<usize> {
    let unbounded = Limits {
        max_chunk_bytes: usize::MAX,
        ..l
    };
    let a = admission(c, unbounded, l.capacity)?;
    let mut working = a
        .prefill
        .device_working_bytes
        .max(a.max_capacity_chunk_bytes);
    if boundaries > 0 && l.capacity > 1 {
        let k = boundaries.min(l.capacity - 1);
        let segments = vec![1usize; k];
        working = working.max(
            prefill::admission_with_prefix(c, unbounded, k, l.capacity - k, &segments)?
                .device_working_bytes,
        );
        for t in 1..=(l.capacity - k).min(MAX_CHUNK) {
            working = working.max(planned_prefix_chunk_bytes(
                c,
                unbounded,
                l.capacity - t,
                t,
                &segments,
            )?);
        }
    }
    Ok(working.min(l.max_chunk_bytes))
}

/// Allocatable memory a load needs: every resident byte, the largest working
/// set, the host copies of the largest upload window (the same memory on an
/// integrated GPU), and `boundaries * (mamba_bytes + logits_bytes)` for sealed
/// boundary state (0 extra KV bytes across boundaries).
pub fn load_requirement(c: &TextConfig, l: Limits, boundaries: usize) -> Result<usize> {
    validate_config(c, l)?;
    if boundaries > l.capacity {
        return Err("boundary count exceeds session capacity".into());
    }
    let p = resident_payload(c, l)?;
    let n = add(add(p.total, transient_bytes(c, l, boundaries)?)?, p.window)?;
    let extra = boundaries
        .checked_mul(prefix::boundary_bytes(c)?)
        .ok_or("session boundary byte overflow")?;
    add(n, extra)
}

/// What one more Session of a loaded model needs: its private state, its
/// working set, and `boundaries * (mamba_bytes + logits_bytes)` for sealed
/// boundary state (0 extra KV bytes across boundaries).
pub fn session_requirement(c: &TextConfig, l: Limits, boundaries: usize) -> Result<usize> {
    validate_config(c, l)?;
    if boundaries > l.capacity {
        return Err("boundary count exceeds session capacity".into());
    }
    let n = add(
        resident_payload(c, l)?.private,
        transient_bytes(c, l, boundaries)?,
    )?;
    let extra = boundaries
        .checked_mul(prefix::boundary_bytes(c)?)
        .ok_or("session boundary byte overflow")?;
    add(n, extra)
}

/// Logical ownership breakdown for ONE Session. For multiple sessions of the
/// same exact DeviceModel, count fixed_model_bytes once and each Session's
/// private_state_bytes separately. This is not physical admission; active or
/// failed chunks retain extra owners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentOwnership {
    /// Shared by every Session of the model, the expert bank included.
    pub fixed_model_bytes: usize,
    /// The part of fixed_model_bytes that is the expert bank.
    pub expert_bank_bytes: usize,
    pub private_state_bytes: usize,
}

pub fn resident_ownership(config: &TextConfig, limits: Limits) -> Result<ResidentOwnership> {
    validate_config(config, limits)?;
    let payload = resident_payload(config, limits)?;
    Ok(ResidentOwnership {
        fixed_model_bytes: payload.total - payload.private,
        expert_bank_bytes: payload.bank,
        private_state_bytes: payload.private,
    })
}

/// Validate the native configuration and the cold prompt's resident/chunk
/// budgets without opening a store, creating a CUDA client or allocating device
/// memory. The caller separately admits any response reserve against capacity.
/// This does not validate source payloads or establish physical readiness.
pub fn admission(config: &TextConfig, limits: Limits, prompt_tokens: usize) -> Result<Admission> {
    validate_config(config, limits)?;
    if prompt_tokens == 0 || prompt_tokens > limits.capacity {
        return Err("empty prompt or prompt exceeds session capacity".into());
    }
    let payload = resident_payload(config, limits)?;
    let expert_cache_pairs_per_moe = if payload.bank == 0 { 0 } else { moe::EXPERTS };
    let prefill = prefill_admission(config, limits, 0, prompt_tokens)?;
    let comparison = Limits {
        max_chunk_bytes: usize::MAX,
        ..limits
    };
    let first_chunk_tokens = prompt_tokens.min(MAX_CHUNK);
    let first_chunk_bytes = planned_chunk_bytes(config, comparison, 0, first_chunk_tokens)?;
    let mut max_prompt_chunk_bytes = first_chunk_bytes;
    // Preserve the old chunked schedule as an explicitly descriptive comparison.
    // For fixed width, only attention's split count depends on start, and it
    // is monotone. The last full chunk and the remainder cover every maximum.
    let remainder = prompt_tokens % MAX_CHUNK;
    let full_end = prompt_tokens - remainder;
    if full_end > 0 {
        max_prompt_chunk_bytes = max_prompt_chunk_bytes.max(planned_chunk_bytes(
            config,
            comparison,
            full_end - MAX_CHUNK,
            MAX_CHUNK,
        )?);
    }
    if remainder > 0 {
        max_prompt_chunk_bytes = max_prompt_chunk_bytes.max(planned_chunk_bytes(
            config, comparison, full_end, remainder,
        )?);
    }
    // Report all possible future widths without rejecting a prompt because
    // an unrelated larger chunk would exceed the caller's working budget.
    let unbounded_chunk = Limits {
        max_chunk_bytes: usize::MAX,
        ..limits
    };
    let max_capacity_chunk_bytes = (1..=limits.capacity.min(MAX_CHUNK)).try_fold(
        0usize,
        |maximum, tokens| -> Result<usize> {
            Ok(maximum.max(planned_chunk_bytes(
                config,
                unbounded_chunk,
                limits.capacity - tokens,
                tokens,
            )?))
        },
    )?;
    Ok(Admission {
        base_resident_bytes: payload.total - payload.bank,
        expert_cache_pairs_per_moe,
        expert_cache_bytes: payload.bank,
        resident_bytes: payload.total,
        prefill,
        first_chunk_tokens,
        first_chunk_bytes,
        max_prompt_chunk_bytes,
        max_capacity_chunk_bytes,
    })
}

/// The shared logical planner for admission and live appends. Config is already
/// validated by admission/source::load. The loader checks actual head [V,H],
/// Mamba input [projected,H]/output [H,inner] and each fixed attention/MoE shape
/// before constructing a Session, so these are the uploaded operand extents.
fn planned_chunk_bytes(c: &TextConfig, l: Limits, start: usize, t: usize) -> Result<usize> {
    planned_prefix_chunk_bytes(c, l, start, t, &[])
}
fn planned_prefix_chunk_bytes(
    c: &TextConfig,
    l: Limits,
    start: usize,
    t: usize,
    prefix_segments: &[usize],
) -> Result<usize> {
    if !(1..=MAX_CHUNK).contains(&t)
        || start
            .checked_add(t)
            .filter(|&end| end <= l.capacity)
            .is_none()
    {
        return Err("empty/oversized chunk or capacity exhausted".into());
    }
    // IDs, embedding, final norm and final-row copy; each layer's norm,
    // mixer output and residual are retained until whole-chunk completion.
    let mut total = add(bytes(&[t], 4)?, bytes(&[t, H], 4)?)?;
    total = add(total, bytes(&[H], 2)?)?;
    total = add(total, super::fp8::working_bytes(1, [c.vocab_size, H])?)?;
    for kind in &c.layers_block_type {
        total = add(total, bytes(&[t, H], 6)?)?;
        total = add(
            total,
            layer_prefix_working_bytes(c, l, start, t, kind, prefix_segments)?,
        )?;
    }
    if total > l.max_chunk_bytes {
        return Err("session aggregate chunk budget exceeded".into());
    }
    Ok(total)
}

fn layer_prefix_working_bytes(
    c: &TextConfig,
    l: Limits,
    start: usize,
    t: usize,
    kind: &LayerKind,
    prefix_segments: &[usize],
) -> Result<usize> {
    Ok(match kind {
        LayerKind::Attention => attention::Attention::planned_prefix_working_bytes(
            start,
            t,
            attention_limits(c, l),
            prefix_segments,
        )?,
        LayerKind::Moe => moe::working_bytes(t)?,
        LayerKind::Mamba => {
            let m = mamba_config(c);
            let e = m.extents(1, t)?;
            let g = m.layout()?;
            let mut n = add(
                super::fp8::working_bytes(t, [g.projected, H])?,
                super::fp8::working_bytes(t, [H, g.inner])?,
            )?;
            for v in [
                bytes(&[e.output], 6)?,
                bytes(&[t, g.conv_channels], 2)?,
                bytes(&[e.conv], 2)?,
                bytes(&[e.recurrent], 4)?,
            ] {
                n = add(n, v)?;
            }
            n
        }
    })
}

impl<S> DeviceModel<S> {
    pub fn source(&self) -> Source {
        self.source
    }
    pub fn snapshot(&self) -> &ModelSnapshot<S> {
        &self.snapshot
    }
    pub fn config(&self) -> &TextConfig {
        &self.config
    }
    pub fn device(&self) -> &CudaDevice {
        &self.device
    }
    /// Exact ordered selections used by the original loader, for provenance.
    pub fn layer_ids(&self) -> impl ExactSizeIterator<Item = Id> + '_ {
        self.layers.iter().map(|layer| layer.id)
    }
}

pub(in crate::models::nemotron_h) fn validate_image_spans(
    ids: &[u32],
    spans: &[RenderedImageSpan],
    require_complete_coverage: bool,
) -> Result<()> {
    let mut prev_end = 0usize;
    for span in spans {
        if span.len == 0 {
            return Err("image span must have positive length".into());
        }
        if span.start < prev_end {
            return Err("image spans must be ordered and non-overlapping".into());
        }
        let end = span
            .start
            .checked_add(span.len)
            .filter(|&end| end <= ids.len())
            .ok_or("image span exceeds token sequence bounds")?;
        if require_complete_coverage && ids[prev_end..span.start].contains(&IMG_CONTEXT_TOKEN_ID) {
            return Err("uncovered image context token in input IDs".into());
        }
        if !ids[span.start..end]
            .iter()
            .all(|&id| id == IMG_CONTEXT_TOKEN_ID)
        {
            return Err("image span covers non-image-context token ID".into());
        }
        prev_end = end;
    }
    if require_complete_coverage && ids[prev_end..].contains(&IMG_CONTEXT_TOKEN_ID) {
        return Err("uncovered image context token in input IDs".into());
    }
    Ok(())
}

pub(super) fn image_spans_match_prefix(
    prompt_images: &[RenderedImageSpan],
    prefix_len: usize,
    committed: &[RenderedImageSpan],
) -> bool {
    let mut matched = 0usize;
    for span in prompt_images {
        if span.start < prefix_len {
            if span
                .start
                .checked_add(span.len)
                .is_none_or(|end| end > prefix_len)
            {
                return false;
            }
            if committed.get(matched) != Some(span) {
                return false;
            }
            matched += 1;
        }
    }
    matched == committed.len()
}

pub(super) fn check_seed_image_window(
    seed_images: &[RenderedImageSpan],
    window_start: usize,
    window_end: usize,
    relative_spans: &[RenderedImageSpan],
) -> Result<()> {
    let mut expected = Vec::new();
    for span in seed_images {
        let Some(span_end) = span.start.checked_add(span.len) else {
            return Err("prepared prefix image span overflow".into());
        };
        if span_end <= window_start || span.start >= window_end {
            continue;
        }
        if span.start < window_start || span_end > window_end {
            return Err("append crosses a prepared prefix image span".into());
        }
        expected.push(RenderedImageSpan {
            start: span.start - window_start,
            len: span.len,
            digest: span.digest,
        });
    }
    if expected != relative_spans {
        return Err("image spans differ from prepared prefix".into());
    }
    Ok(())
}

impl<S: BlobStoreGet> Session<S> {
    pub fn device_model(&self) -> &Arc<DeviceModel<S>> {
        &self.model
    }
    pub fn device(&self) -> &CudaDevice {
        &self.model.device
    }

    /// Fresh private state on this thread's stream over the SAME uploaded
    /// operands and expert bank. No source lookup/upload or implicit device
    /// selection. Limits keep their complete-model meaning.
    /// Sharing does not certify CUDA health or drain another failed Session;
    /// a lost device context may affect every Session using this model.
    pub fn from_device_model(model: Arc<DeviceModel<S>>, limits: Limits) -> Result<Self> {
        Self::from_state(model, limits, None, Vec::new(), None)
    }
    fn from_state(
        model: Arc<DeviceModel<S>>,
        limits: Limits,
        seed: Option<(Arc<[u32]>, Arc<[RenderedImageSpan]>, Vec<usize>)>,
        prefixes: Vec<Arc<Prefix<S>>>,
        seal_budget: Option<usize>,
    ) -> Result<Self> {
        model.health.check()?; // Before allocation/admission's device query.
        validate_config(&model.config, limits)?;
        prefix::validate_initial(
            &model,
            limits,
            seed.as_ref()
                .map(|(ids, imgs, seals)| (ids.as_ref(), imgs.as_ref(), seals.as_slice())),
            &prefixes,
            seal_budget,
        )?;
        let max_boundaries = seal_budget.unwrap_or(0);
        let deepest = prefixes.last().cloned();
        let required = if let Some(p) = &deepest {
            let deepest_segs = p.segment_lengths().len();
            if seal_budget.is_none() {
                add(
                    resident_payload(&model.config, limits)?.private,
                    transient_bytes(&model.config, limits, deepest_segs)?,
                )?
            } else {
                let extra_forward = max_boundaries - prefixes.len();
                let working_segs = deepest_segs
                    .saturating_add(extra_forward)
                    .min(limits.capacity);
                let base = add(
                    resident_payload(&model.config, limits)?.private,
                    transient_bytes(&model.config, limits, working_segs)?,
                )?;
                let extra = max_boundaries
                    .checked_mul(prefix::boundary_bytes(&model.config)?)
                    .ok_or("session boundary byte overflow")?;
                add(base, extra)?
            }
        } else {
            session_requirement(&model.config, limits, max_boundaries)?
        };
        source::fits(required, source::allocatable_bytes(&model.device)?)?;
        let reseedable = seal_budget.is_some_and(|b| b > 0);
        let priced_boundaries = max_boundaries;
        let stream = deepest
            .as_ref()
            .map_or_else(StreamId::current, |p| p.stream);
        stream.executes(|| {
            // KV and state at their own sizes, not in quarter-device pages.
            let layers = crate::nn::exact_alloc::exact(&model.client, || -> Result<Vec<Layer>> {
                let mut layers = Vec::with_capacity(model.layers.len());
                for (index, layer) in model.layers.iter().enumerate() {
                    let mixer = match &layer.mixer {
                        MixerWeights::Mamba(weights) => Mixer::Mamba(Mamba {
                            weights: weights.clone(),
                            committed: deepest.as_ref().and_then(|p| p.mamba(index)),
                            staged: None,
                        }),
                        MixerWeights::Attention(weights) => {
                            let mut al = attention_limits(&model.config, limits);
                            if let Some((_, _, seals)) = &seed {
                                al.capacity = seals[0];
                            }
                            Mixer::Attention(if let Some(p) = &deepest {
                                attention::Attention::from_prefix(
                                    weights.clone(),
                                    p.attention(index)?,
                                    al,
                                )?
                            } else {
                                attention::Attention::from_weights(weights.clone(), al)?
                            })
                        }
                        MixerWeights::Moe(weights) => {
                            Mixer::Moe(moe::Moe::from_weights(weights.clone(), moe_limits(limits))?)
                        }
                    };
                    layers.push(Layer {
                        id: layer.id,
                        norm: layer.norm.clone(),
                        mixer,
                    });
                }
                Ok(layers)
            })?;
            let committed = deepest.as_ref().map_or_else(Vec::new, |p| p.ids.to_vec());
            let committed_images = deepest
                .as_ref()
                .map_or_else(Vec::new, |p| p.images.to_vec());
            let logits = deepest
                .as_ref()
                .map_or_else(Vec::new, |p| p.logits.to_vec());
            let (seed, seed_images, pending_seals) = match seed {
                Some((ids, imgs, seals)) => (Some(ids), Some(imgs), seals),
                None => (None, None, Vec::new()),
            };
            let session = Self {
                model,
                stream,
                limits,
                layers,
                status: Status::Ready,
                committed,
                committed_images,
                logits,
                pending: Vec::new(),
                span_pending: None,
                seed,
                seed_images,
                pending_seals,
                prefixes,
                publishing: None,
                reseedable,
                priced_boundaries,
                #[cfg(test)]
                fault: None,
                deferred_decode: true,
            };
            // Prefix publication has already fenced the origin. Observe allocation
            // errors here too before a fork advertises a usable boundary.
            if !session.prefixes.is_empty() {
                session.fence()?;
            }
            Ok(session)
        })
    }

    /// No publication, download or default collection selection. Layer IDs are
    /// explicit opaque choices in ordered config positions. Multiple matches
    /// remain legal. Fixed FP8/aux operands choose the first typed tuple and
    /// hold its values. NVFP4 uses the minimum opaque joined tuple, including
    /// complete typed expert pairs at each requested index, stable on repeated
    /// queries of this snapshot. Every expert of every MoE layer is uploaded
    /// here, once, after a check of the device's actual free memory; no source
    /// payloads are retained beside the frozen snapshot.
    /// After the original ordered source checks/uploads, completion is observed
    /// on the upload stream before publishing a shareable model. Deferred CUDA
    /// upload errors therefore return here, before any Session can use it.
    pub fn from_snapshot(
        snapshot: Arc<ModelSnapshot<S>>,
        source: Source,
        layer_ids: &[Id],
        device: CudaDevice,
        limits: Limits,
    ) -> Result<Self> {
        source::load(
            snapshot,
            source,
            layer_ids,
            device,
            limits,
            None,
            0,
            #[cfg(test)]
            |_, _, _| {},
        )
    }
    pub fn source(&self) -> Source {
        self.model.source
    }
    pub fn snapshot(&self) -> &ModelSnapshot<S> {
        &self.model.snapshot
    }
    pub fn status(&self) -> Status {
        if self.model.health.check().is_err() {
            Status::Poisoned
        } else {
            self.status
        }
    }
    pub fn capacity(&self) -> usize {
        self.limits.capacity
    }
    pub fn vocab_size(&self) -> usize {
        self.model.config.vocab_size
    }
    /// While poisoned these IDs are diagnostic metadata, NOT a reusable cache.
    pub fn committed_ids(&self) -> &[u32] {
        &self.committed
    }
    /// Committed image spans in absolute sequence coordinates (`0..committed_ids().len()`).
    /// While poisoned these spans are diagnostic metadata, NOT a reusable cache.
    pub fn committed_images(&self) -> &[RenderedImageSpan] {
        &self.committed_images
    }
    pub fn last_logits(&self) -> Option<NextLogits<'_>> {
        (self.status() == Status::Ready && !self.committed.is_empty() && !self.logits.is_empty())
            .then_some(NextLogits {
                committed_len: self.committed.len(),
                values: &self.logits,
            })
    }
    /// Text-only prefix reuse check. Always returns `false` if any committed
    /// or seeded images exist so a text-only check never falsely reuses a
    /// multimodal prefix. A ready partial prefix committed without final logits
    /// (for example after cancelling a chunked prefill between chunks) can be
    /// reused by any strictly longer prompt that extends it.
    pub fn can_reuse_prefix(&self, rendered_ids: &[u32]) -> bool {
        self.committed_images.is_empty()
            && self.seed_images.as_ref().is_none_or(|imgs| imgs.is_empty())
            && self.status() == Status::Ready
            && rendered_ids.starts_with(&self.committed)
            && (self.committed.is_empty()
                || !self.logits.is_empty()
                || rendered_ids.len() > self.committed.len())
            && self
                .seed
                .as_ref()
                .is_none_or(|ids| rendered_ids.starts_with(ids))
    }
    /// Multimodal prefix reuse check requiring BOTH token-ID prefix equality
    /// AND exact matching committed image spans (`start`, `len`, `digest`)
    /// across `0..committed_ids().len()` (and any pending prepared seed).
    pub fn can_reuse_multimodal_prefix(
        &self,
        rendered_ids: &[u32],
        images: &[RenderedImageSpan],
    ) -> bool {
        if self.status() != Status::Ready
            || !rendered_ids.starts_with(&self.committed)
            || (!self.committed.is_empty()
                && self.logits.is_empty()
                && rendered_ids.len() == self.committed.len())
        {
            return false;
        }
        if !image_spans_match_prefix(images, self.committed.len(), &self.committed_images) {
            return false;
        }
        if let Some(seed_ids) = &self.seed {
            if !rendered_ids.starts_with(seed_ids) {
                return false;
            }
            let expected = self.seed_images.as_deref().unwrap_or(&[]);
            if !image_spans_match_prefix(images, seed_ids.len(), expected) {
                return false;
            }
        }
        true
    }
    pub(super) fn current_prefix_segments(&self) -> Vec<usize> {
        self.prefixes
            .last()
            .map_or_else(Vec::new, |p| p.segment_lengths())
    }
    /// Exact committed length that `turn_multimodal` will land at after
    /// reusing or calling `reset_for_multimodal_prompt` for `(rendered_ids, images)`.
    pub(in crate::models::nemotron_h) fn planned_multimodal_from(
        &self,
        rendered_ids: &[u32],
        images: &[RenderedImageSpan],
    ) -> usize {
        if self.can_reuse_multimodal_prefix(rendered_ids, images) {
            self.committed.len()
        } else if self.publishing.is_none() {
            self.prefixes
                .iter()
                .rev()
                .find(|p| {
                    rendered_ids.starts_with(&p.ids)
                        && image_spans_match_prefix(images, p.ids.len(), &p.images)
                })
                .map_or(0, |p| p.ids.len())
        } else {
            0
        }
    }
    fn chunk_bytes(&self, t: usize) -> Result<usize> {
        let segments = self.current_prefix_segments();
        planned_prefix_chunk_bytes(
            &self.model.config,
            self.limits,
            self.committed.len(),
            t,
            &segments,
        )
    }
    pub(super) fn validate_image_embeddings(
        &self,
        ids: &[u32],
        images: &[ImageEmbedding<'_>],
        require_complete_coverage: bool,
    ) -> Result<Vec<RenderedImageSpan>> {
        let mut spans = Vec::with_capacity(images.len());
        for img in images {
            let tensor = img.embeddings;
            if tensor.dtype != DType::BF16 || tensor.qparams.is_some() {
                return Err("image embeddings must be unquantized BF16".into());
            }
            if tensor.device != self.model.device
                || !std::ptr::eq(tensor.client.properties(), self.model.client.properties())
            {
                return Err("image embeddings must reside on the session's CUDA device".into());
            }
            let shape = tensor.meta.shape().as_slice();
            let strides = tensor.meta.strides();
            if shape.len() != 2 || shape[0] == 0 || shape[1] != H {
                return Err(format!(
                    "image embeddings must have shape [len, {H}] with len > 0, got {shape:?}"
                ));
            }
            if strides.len() != 2 || strides[1] != 1 || (shape[0] > 1 && strides[0] != H) {
                return Err("image embeddings must be contiguous row-major".into());
            }
            let elems = shape[0]
                .checked_mul(H)
                .filter(|&n| n <= u32::MAX as usize)
                .ok_or("image embeddings element extent overflow")?;
            let required = (elems as u64)
                .checked_mul(2)
                .ok_or("image embeddings byte extent overflow")?;
            let end = tensor.handle.offset_end.unwrap_or(0);
            if tensor.handle.offset_start.unwrap_or(0) != 0
                || end > tensor.handle.size()
                || tensor.handle.size() - end < required
            {
                return Err("image embeddings require covered zero-offset base buffer".into());
            }
            spans.push(RenderedImageSpan {
                start: img.start,
                len: shape[0],
                digest: img.digest,
            });
        }
        validate_image_spans(ids, &spans, require_complete_coverage)?;
        Ok(spans)
    }
    fn preflight(
        &self,
        ids: &[u32],
        images: &[ImageEmbedding<'_>],
        require_complete_coverage: bool,
    ) -> Result<Vec<RenderedImageSpan>> {
        self.model.health.check()?;
        if self.status != Status::Ready {
            return Err("session poisoned; successful reset required".into());
        }
        if !(1..=MAX_CHUNK).contains(&ids.len())
            || ids
                .iter()
                .any(|&id| id as usize >= self.model.config.vocab_size)
            || self
                .committed
                .len()
                .checked_add(ids.len())
                .filter(|&n| n <= self.limits.capacity)
                .is_none()
        {
            return Err("empty/oversized chunk, invalid ID or capacity exhausted".into());
        }
        let spans = self.validate_image_embeddings(ids, images, require_complete_coverage)?;
        self.chunk_bytes(ids.len())?;
        if let Some(&next_seal) = self.pending_seals.first() {
            let seed = self
                .seed
                .as_deref()
                .ok_or("pending seal missing prepared prefix tokens")?;
            let start = self.committed.len();
            let end = start + ids.len();
            if end > next_seal || seed.get(start..end) != Some(ids) {
                return Err("append differs from or crosses the prepared prefix".into());
            }
            check_seed_image_window(
                self.seed_images.as_deref().unwrap_or(&[]),
                start,
                end,
                &spans,
            )?;
        }
        self.check_boundary(self.committed.len())?;
        Ok(spans)
    }
    fn check_boundary(&self, position: usize) -> Result<()> {
        for layer in &self.layers {
            let ready = match &layer.mixer {
                Mixer::Mamba(m) => {
                    m.staged.is_none()
                        && m.committed.as_ref().map_or(0, |s| s.attended()) == position
                }
                Mixer::Attention(a) => {
                    !a.is_poisoned() && !a.has_pending() && a.attended() == position
                }
                Mixer::Moe(m) => !m.is_poisoned(),
            };
            if !ready {
                return Err(format!(
                    "layer {:?} is not at common committed boundary",
                    layer.id
                ));
            }
        }
        Ok(())
    }
    /// Synchronous API; cancellation is polled by caller BEFORE this method or
    /// AFTER its completed chunk. Do not discard an in-flight future to cancel.
    /// All IDs (including EOS when intentionally attended) are ordinary inputs;
    /// a generator must keep emitted versus attended IDs separate.
    pub fn append_ids(&mut self, ids: &[u32]) -> Result<NextLogits<'_>> {
        self.stream
            .executes(|| self.append_on_stream(ids, &[], false, true))?;
        Ok(self.last_logits().expect("nonempty completed chunk"))
    }
    /// Append up to `MAX_CHUNK` tokens, scattering device-resident BF16 image
    /// embeddings directly into `[rows, H]` hidden states on GPU after token
    /// embedding lookup. All image spans are validated upfront before poisoning
    /// or launching any kernel.
    pub fn append_ids_with_images(
        &mut self,
        ids: &[u32],
        images: &[ImageEmbedding<'_>],
    ) -> Result<NextLogits<'_>> {
        self.stream
            .executes(|| self.append_on_stream(ids, images, true, true))?;
        Ok(self.last_logits().expect("nonempty completed chunk"))
    }
    pub(super) fn append_on_stream(
        &mut self,
        ids: &[u32],
        images: &[ImageEmbedding<'_>],
        require_complete_coverage: bool,
        compute_logits: bool,
    ) -> Result<()> {
        let spans = self.preflight(ids, images, require_complete_coverage)?;
        // A chunk landing on a pending seal boundary must project last_logits
        // so publish_seed_if_complete can archive a complete Prefix boundary.
        let compute_logits = compute_logits
            || self.pending_seals.first().copied() == Some(self.committed.len() + ids.len());
        // Poison BEFORE dispatch: even unwinding cannot expose a Ready prefix.
        self.status = Status::Poisoned;
        #[cfg(feature = "nemotron-timing")]
        let mut timing = super::host_timing::start();
        let result = self.run(
            ids,
            images,
            compute_logits,
            #[cfg(feature = "nemotron-timing")]
            timing.as_mut().map(|(_, timing)| timing),
        );
        #[cfg(feature = "nemotron-timing")]
        if let Some((started, timing)) = timing {
            timing.emit(
                started.elapsed(),
                ids.len(),
                self.committed.len(),
                result.is_ok(),
            );
        }
        match result {
            Ok(logits) => {
                for layer in &mut self.layers {
                    if let Mixer::Mamba(m) = &mut layer.mixer {
                        m.committed = m.staged.take().map(Arc::new);
                    }
                }
                let base = self.committed.len();
                self.committed.extend_from_slice(ids);
                for span in spans {
                    self.committed_images.push(RenderedImageSpan {
                        start: base + span.start,
                        len: span.len,
                        digest: span.digest,
                    });
                }
                match logits {
                    Some(values) => self.logits = values,
                    None => self.logits.clear(),
                }
                self.pending.clear();
                self.status = Status::Ready;
                if let Err(error) = self.publish_seed_if_complete() {
                    self.invalidate();
                    return Err(error);
                }
                Ok(())
            }
            Err(error) => {
                self.invalidate();
                Err(error)
            }
        }
    }
    fn run(
        &mut self,
        ids: &[u32],
        images: &[ImageEmbedding<'_>],
        compute_logits: bool,
        #[cfg(feature = "nemotron-timing")] mut timing: Option<&mut super::host_timing::Timings>,
    ) -> Result<Option<Vec<f32>>> {
        let t = ids.len();
        let h = self.model.client.create_from_slice(u32::as_bytes(ids));
        self.pending.push(CudaTensor::new_contiguous(
            self.model.client.clone(),
            self.model.device.clone(),
            [t].into(),
            h.clone(),
            DType::U32,
        ));
        let x = empty(&self.model.client, &self.model.device, t, H);
        self.pending.push(x.clone());
        unsafe {
            embedding_kernel::launch_unchecked::<CudaRuntime>(
                &self.model.client,
                CubeCount::new_1d((t * H).div_ceil(128) as u32),
                CubeDim::new_1d(128),
                ArrayArg::from_raw_parts(h, t),
                ArrayArg::from_raw_parts(
                    self.model.embedding.handle.clone(),
                    self.model.config.vocab_size * H,
                ),
                ArrayArg::from_raw_parts(x.handle.clone(), t * H),
                t * H,
            );
        }
        for img in images {
            let rows = img.len();
            self.pending.push(img.embeddings.clone());
            scatter_bf16_rows(img.embeddings, &x, 0, img.start, rows)?;
        }
        // One-token decode: every MoE layer writes its route record and finite
        // flag into its slot of `checks` instead of reading them back, and
        // skips its own fence; all are checked once, after the logits read
        // and before any commit, and the owners are released only after the
        // final fence. Any error after such launches settles the queued work
        // (a fence) before returning; every intermediate is in `pending`.
        let decode = compute_logits && t == 1 && self.deferred_decode;
        #[cfg(feature = "nemotron-timing")]
        let decode = decode && timing.is_none();
        let moe_layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Moe(_)))
            .count();
        let checks = (decode && moe_layers > 0).then(|| {
            self.model
                .client
                .empty(moe_layers * moe::DEFERRED_SLOT_BYTES)
        });
        if let Some(c) = &checks {
            self.pending.push(CudaTensor::new_contiguous(
                self.model.client.clone(),
                self.model.device.clone(),
                [moe_layers * moe::DEFERRED_SLOT_BYTES / 4].into(),
                c.clone(),
                DType::U32,
            ));
        }
        let result = self.run_layers(
            x,
            checks.as_ref(),
            moe_layers,
            compute_logits,
            #[cfg(feature = "nemotron-timing")]
            timing,
        );
        if result.is_err() && checks.is_some() {
            if let Err(fence) = self.fence() {
                return Err(format!(
                    "{}; additionally settling deferred MoE work: {fence}",
                    result.err().unwrap()
                ));
            }
        }
        result
    }

    fn run_layers(
        &mut self,
        mut x: CudaTensor,
        checks: Option<&Handle>,
        moe_layers: usize,
        compute_logits: bool,
        #[cfg(feature = "nemotron-timing")] mut timing: Option<&mut super::host_timing::Timings>,
    ) -> Result<Option<Vec<f32>>> {
        let mut slot = 0usize;
        for (_index, layer) in self.layers.iter_mut().enumerate() {
            #[cfg(test)]
            if self.fault == Some(Fault::NanBefore(_index)) {
                let t = x.meta.shape().as_slice()[1];
                let nan = vec![0x7fc0u16; t * H];
                x = CudaTensor::new_contiguous(
                    self.model.client.clone(),
                    self.model.device.clone(),
                    [1, t, H].into(),
                    self.model.client.create_from_slice(u16::as_bytes(&nan)),
                    DType::BF16,
                );
                self.pending.push(x.clone());
            }
            let deferred = match (checks, &layer.mixer) {
                (Some(c), Mixer::Moe(_)) => {
                    let bytes = moe::DEFERRED_SLOT_BYTES;
                    let view = c
                        .clone()
                        .offset_start((slot * bytes) as u64)
                        .offset_end(((moe_layers - 1 - slot) * bytes) as u64);
                    slot += 1;
                    Some(view)
                }
                _ => None,
            };
            x = enqueue_layer_tile(
                layer,
                &x,
                self.committed.len(),
                self.limits,
                self.model.config.layer_norm_epsilon as f32,
                &mut self.pending,
                deferred.as_ref(),
                #[cfg(feature = "nemotron-timing")]
                timing.as_deref_mut(),
            )?;
            #[cfg(test)]
            {
                inject(self.fault, Fault::AfterLayer(_index))?;
                if self.fault == Some(Fault::PanicAfterLayer(_index)) {
                    panic!("injected session unwind");
                }
            }
        }
        let values = if compute_logits {
            let logits = self.enqueue_last_logits(&x)?;
            let data = self
                .model
                .client
                .read_one(logits)
                .map_err(|e| format!("session logits read: {e:?}"))?;
            if let Some(c) = checks {
                // Already complete: the logits read above waited for everything.
                let raw = self
                    .model
                    .client
                    .read_one(c.clone())
                    .map_err(|e| format!("deferred MoE readback: {e:?}"))?;
                for (index, record) in raw
                    .chunks(moe::DEFERRED_SLOT_BYTES)
                    .take(moe_layers)
                    .enumerate()
                {
                    moe::check_deferred(record)
                        .map_err(|e| format!("MoE layer {index} of this token: {e}"))?;
                }
            }
            Some(self.decode_logits(&data)?)
        } else {
            None
        };
        for (_index, layer) in self.layers.iter_mut().enumerate() {
            if let Mixer::Attention(a) = &mut layer.mixer {
                a.commit()?;
                #[cfg(test)]
                inject(self.fault, Fault::AfterCommit(_index))?;
            }
        }
        self.fence()?; // Even a no-attention chain needs an explicit completion.
        if checks.is_some() {
            for layer in &mut self.layers {
                if let Mixer::Moe(m) = &mut layer.mixer {
                    m.complete_deferred();
                }
            }
        }
        Ok(values)
    }
    fn project_last_logits(&mut self, x: &CudaTensor) -> Result<Vec<f32>> {
        let logits = self.enqueue_last_logits(x)?;
        let data = self
            .model
            .client
            .read_one(logits)
            .map_err(|e| format!("session logits read: {e:?}"))?;
        self.decode_logits(&data)
    }
    fn enqueue_last_logits(&mut self, x: &CudaTensor) -> Result<Handle> {
        let t = x.meta.shape().as_slice()[1];
        let norm = normalized(
            x,
            &self.model.final_norm,
            self.model.config.layer_norm_epsilon as f32,
        );
        self.pending.push(norm.clone());
        // Copy the final row rather than manufacture an offset alias accepted
        // by neither Projection's zero-offset contract nor every downstream op.
        let row = empty(&self.model.client, &self.model.device, 1, H);
        self.pending.push(row.clone());
        unsafe {
            last_row_kernel::launch_unchecked::<CudaRuntime>(
                &self.model.client,
                CubeCount::new_1d(32),
                CubeDim::new_1d(128),
                ArrayArg::from_raw_parts(norm.handle.clone(), t * H),
                ArrayArg::from_raw_parts(row.handle.clone(), H),
                (t - 1) * H,
            );
        }
        let logits = self.model.head.project(&row, self.limits.max_chunk_bytes)?;
        self.pending.push(logits.clone());
        Ok(logits.handle.clone())
    }
    fn decode_logits(&self, data: &[u8]) -> Result<Vec<f32>> {
        if data.len() < self.model.config.vocab_size * 2 {
            return Err("short session logits read".into());
        }
        let values: Vec<f32> = data[..self.model.config.vocab_size * 2]
            .chunks_exact(2)
            .map(|v| bf16::from_bits(u16::from_le_bytes([v[0], v[1]])).to_f32())
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite session logits".into());
        }
        Ok(values)
    }
    fn fence(&self) -> Result<()> {
        cubecl::future::block_on(self.model.client.sync())
            .map_err(|e| format!("session CUDA completion: {e:?}"))
    }
    fn invalidate(&mut self) {
        self.status = Status::Poisoned;
        for layer in &mut self.layers {
            match &mut layer.mixer {
                Mixer::Attention(a) => a.invalidate(),
                Mixer::Moe(m) => m.invalidate(),
                Mixer::Mamba(_) => {}
            }
        }
    }
    /// Attempts ALL component resets even if one fails. On any error no Ready
    /// state is published, no Mamba/pending/prefix owner is cleared. Attention
    /// may have individually reset: the hybrid remains poisoned, not rolled back.
    pub fn reset(&mut self) -> Result<()> {
        let capacity = self.limits.capacity;
        self.stream.executes(|| self.reset_on_stream(capacity))
    }
    /// `attention_capacity`: private KV rows each attention layer holds after
    /// the reset. The full capacity, or exactly a pending seed's length, as
    /// `from_state` reserves for a seeded owner until its prefix publishes.
    fn reset_on_stream(&mut self, attention_capacity: usize) -> Result<()> {
        self.model.health.check()?;
        self.invalidate();
        let mut errors = Vec::new();
        if let Err(e) = self.fence() {
            errors.push(e);
        }
        #[cfg(test)]
        if let Err(e) = inject(self.fault, Fault::Reset) {
            errors.push(e);
        }
        for layer in &mut self.layers {
            let result = match &mut layer.mixer {
                Mixer::Attention(a) => a.reset_capacity(attention_capacity),
                Mixer::Moe(m) => m.reset(),
                Mixer::Mamba(_) => Ok(()),
            };
            if let Err(e) = result {
                errors.push(e);
            }
        }
        if !errors.is_empty() {
            self.invalidate();
            return Err(errors.join("; "));
        }
        if self.seed.is_some()
            || !self.prefixes.is_empty()
            || self.publishing.is_some()
            || !self.pending_seals.is_empty()
        {
            self.fence()?;
        }
        for layer in &mut self.layers {
            if let Mixer::Mamba(m) = &mut layer.mixer {
                m.committed = None;
                m.staged = None;
            }
        }
        self.pending.clear();
        self.seed = None;
        self.seed_images = None;
        self.pending_seals.clear();
        self.prefixes.clear();
        self.publishing = None;
        self.span_pending = None;
        self.committed.clear();
        self.committed_images.clear();
        self.logits.clear();
        self.status = Status::Ready;
        Ok(())
    }
}

/// Dropping a session that still owns queued work (poisoned after an error
/// or unwind, or with pending intermediates) first attempts to settle it: a
/// fence on the session's stream while every retained buffer is still owned.
/// When the fence succeeds, no launch can still be reading or writing a
/// buffer this drop frees. When it fails, the error is logged (never raised)
/// and the buffers are dropped anyway, so settlement is then NOT established.
/// Buffers a nested helper held only locally are not covered if that helper
/// itself unwinds before returning them.
impl<S> Drop for Session<S> {
    fn drop(&mut self) {
        if self.status == Status::Ready && self.pending.is_empty() && self.span_pending.is_none() {
            return;
        }
        let client = &self.model.client;
        let settled = self
            .stream
            .executes(|| cubecl::future::block_on(client.sync()));
        #[cfg(test)]
        DROP_DRAINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Err(error) = settled {
            tracing::warn!(target: "mary.nemotron.session",
                "dropping a session with queued work: settling fence failed: {error:?}");
        }
    }
}
#[cfg(test)]
pub(super) static DROP_DRAINS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

// Both ordinary short append and span prefill share this exact layer dispatch.
// Caller owns publication and chooses when a successful tile may be retired.
fn enqueue_layer_tile(
    layer: &mut Layer,
    x: &CudaTensor,
    start: usize,
    limits: Limits,
    epsilon: f32,
    pending: &mut Vec<CudaTensor>,
    deferred: Option<&Handle>,
    #[cfg(feature = "nemotron-timing")] mut timing: Option<&mut super::host_timing::Timings>,
) -> Result<CudaTensor> {
    let norm = normalized(x, &layer.norm, epsilon);
    pending.push(norm.clone());
    let y = match &mut layer.mixer {
        Mixer::Attention(a) => a.enqueue(&norm, start)?.values,
        Mixer::Moe(m) if deferred.is_some() => {
            m.forward_deferred(&norm, deferred.unwrap(), pending)?
        }
        Mixer::Moe(m) => {
            #[cfg(feature = "nemotron-timing")]
            let result = match timing.as_deref_mut() {
                Some(timing) => m.forward_timed(&norm, timing),
                None => m.forward(&norm),
            };
            #[cfg(not(feature = "nemotron-timing"))]
            let result = m.forward(&norm);
            result?.values
        }
        Mixer::Mamba(m) => {
            let projected = m.weights.input.project(&norm, limits.max_chunk_bytes)?;
            pending.push(projected.clone());
            let out = gpu::chunk(
                m.weights.config,
                &gpu::Parameters {
                    conv_weight: &m.weights.conv,
                    conv_bias: m.weights.bias.as_ref(),
                    a_log: &m.weights.a_log,
                    dt_bias: &m.weights.dt,
                    d: &m.weights.d,
                    norm_gain: &m.weights.gain,
                },
                &projected,
                m.committed.as_deref(),
                limits.max_chunk_bytes,
            )?;
            m.staged = Some(out.state);
            pending.push(out.values.clone());
            m.weights
                .output
                .project(&out.values, limits.max_chunk_bytes)?
        }
    };
    pending.push(y.clone());
    let output = residual(x, &y);
    pending.push(output.clone());
    Ok(output)
}

fn empty(
    client: &ComputeClient<CudaRuntime>,
    device: &CudaDevice,
    t: usize,
    n: usize,
) -> CudaTensor {
    CudaTensor::new_contiguous(
        client.clone(),
        device.clone(),
        [1, t, n].into(),
        client.empty(t * n * 2),
        DType::BF16,
    )
}
#[cube(launch_unchecked)]
fn embedding_kernel(ids: &Array<u32>, weight: &Array<bf16>, out: &mut Array<bf16>, len: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < len {
        out[i] = weight[ids[i / 4096usize] as usize * 4096usize + i % 4096usize];
    }
}
#[cube(launch_unchecked)]
fn scatter_bf16_rows_kernel(
    input: &Array<bf16>,
    output: &mut Array<bf16>,
    input_offset: usize,
    output_offset: usize,
    len: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i < len {
        output[output_offset + i] = input[input_offset + i];
    }
}
pub(super) fn scatter_bf16_rows(
    src: &CudaTensor,
    dst: &CudaTensor,
    src_row: usize,
    dst_row: usize,
    rows: usize,
) -> Result<()> {
    let s = src.meta.shape().as_slice();
    let d = dst.meta.shape().as_slice();
    if s.len() != 2
        || d.len() != 3
        || d[0] != 1
        || s[1] != H
        || d[2] != H
        || src.dtype != DType::BF16
        || dst.dtype != DType::BF16
        || src.device != dst.device
        || !std::ptr::eq(src.client.properties(), dst.client.properties())
        || rows == 0
        || src_row.checked_add(rows).is_none_or(|n| n > s[0])
        || dst_row.checked_add(rows).is_none_or(|n| n > d[1])
    {
        return Err("image embedding scatter shape/device/range mismatch".into());
    }
    let src_elems = s[0]
        .checked_mul(H)
        .filter(|&n| n <= u32::MAX as usize)
        .ok_or("image embedding source extent overflow")?;
    let dst_elems = d[1]
        .checked_mul(H)
        .filter(|&n| n <= u32::MAX as usize)
        .ok_or("image embedding destination extent overflow")?;
    let len = rows
        .checked_mul(H)
        .filter(|&n| n <= u32::MAX as usize)
        .ok_or("image embedding scatter length overflow")?;
    unsafe {
        scatter_bf16_rows_kernel::launch_unchecked::<CudaRuntime>(
            &dst.client,
            CubeCount::new_1d(len.div_ceil(128) as u32),
            CubeDim::new_1d(128),
            ArrayArg::from_raw_parts(src.handle.clone(), src_elems),
            ArrayArg::from_raw_parts(dst.handle.clone(), dst_elems),
            src_row * H,
            dst_row * H,
            len,
        );
    }
    Ok(())
}
#[cube(launch_unchecked)]
fn last_row_kernel(x: &Array<bf16>, out: &mut Array<bf16>, offset: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < 4096usize {
        out[i] = x[offset + i];
    }
}
#[cube(launch_unchecked)]
fn norm_kernel(x: &Array<bf16>, gain: &Array<bf16>, out: &mut Array<bf16>, epsilon: f32) {
    let row = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let mut sums = SharedMemory::<f32>::new(64usize);
    let mut sum = 0.0f32;
    for j in 0usize..64usize {
        let v = f32::cast_from(x[row * 4096usize + lane + j * 64usize]);
        sum += v * v;
    }
    sums[lane] = sum;
    sync_cube();
    let mut step = 32usize;
    while step > 0usize {
        if lane < step {
            sums[lane] += sums[lane + step];
        }
        sync_cube();
        step /= 2usize;
    }
    let inverse = 1.0f32 / (sums[0usize] / 4096.0f32 + epsilon).sqrt();
    for j in 0usize..64usize {
        let col = lane + j * 64usize;
        let rounded = bf16::cast_from(f32::cast_from(x[row * 4096usize + col]) * inverse);
        out[row * 4096usize + col] =
            bf16::cast_from(f32::cast_from(rounded) * f32::cast_from(gain[col]));
    }
}
#[cube(launch_unchecked)]
fn add_kernel(x: &Array<bf16>, y: &Array<bf16>, out: &mut Array<bf16>, len: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < len {
        out[i] = bf16::cast_from(f32::cast_from(x[i]) + f32::cast_from(y[i]));
    }
}
fn normalized(x: &CudaTensor, gain: &CudaTensor, eps: f32) -> CudaTensor {
    let t = x.meta.shape().as_slice()[1];
    let out = empty(&x.client, &x.device, t, H);
    unsafe {
        norm_kernel::launch_unchecked::<CudaRuntime>(
            &x.client,
            CubeCount::new_1d(t as u32),
            CubeDim::new_1d(64),
            ArrayArg::from_raw_parts(x.handle.clone(), t * H),
            ArrayArg::from_raw_parts(gain.handle.clone(), H),
            ArrayArg::from_raw_parts(out.handle.clone(), t * H),
            eps,
        );
    }
    out
}
fn residual(x: &CudaTensor, y: &CudaTensor) -> CudaTensor {
    let t = x.meta.shape().as_slice()[1];
    let out = empty(&x.client, &x.device, t, H);
    unsafe {
        add_kernel::launch_unchecked::<CudaRuntime>(
            &x.client,
            CubeCount::new_1d((t * H).div_ceil(128) as u32),
            CubeDim::new_1d(128),
            ArrayArg::from_raw_parts(x.handle.clone(), t * H),
            ArrayArg::from_raw_parts(y.handle.clone(), t * H),
            ArrayArg::from_raw_parts(out.handle.clone(), t * H),
            t * H,
        );
    }
    out
}

#[cfg(test)]
#[path = "session_tests.rs"]
pub(super) mod tests;
