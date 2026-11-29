//! Bounded native Nemotron attention mixer, not an assembled hybrid session.
//!
//! Normalized BF16 [1,T,4096] -> four separately scaled static FP8 projections
//! -> K and V quantized to NVFP4 rows on append -> tensor-core online attention
//! (Q quantized to NVFP4 in the kernel, block-scaled FP4 Q K^T, V decoded to
//! BF16 for the PV product, F32 accumulation) -> BF16 mixer output.
//! No RoPE, Q/K norm, gate, sink, outer norm or residual. FP4 K/V and Q and F32
//! online reduction are declared native precision choices, judged by model
//! capability, not by numerical agreement with eager-BF16 attention.
//!
//! The cache is `inkling::kvpages::Fp4Rows`' layout, written by the same
//! `fp4quant::quantize_nvfp4_bf16` rule: per row, `u32` E2M1 code words and one
//! E4M3 scale byte per 16 features, no second level. Quantization runs along
//! features, so an append writes only its own rows and never re-quantizes an
//! earlier one, and a prefix is shared by handle as before.
//!
//! The owner privately binds uploaded weights, cache, device and provenance.
//! Enqueue stages only beyond the committed KV prefix. Commit fences device
//! work; any uncertain post-dispatch failure/cancellation requires reset.
//! A hybrid owner must stage ALL mixers before committing, and invalidate ALL
//! layer states if any commit/reset fails. Mamba state and the common attended
//! count must be reset together; this component cannot enforce that externally.

use super::attention_mma;
use super::fp8::{CudaTensor, Projection};
use crate::models::inkling::{flash::KeyRun, fp4quant};
use burn::tensor::DType;
use cubecl::{
    cuda::{CudaDevice, CudaRuntime},
    prelude::*,
    server::Handle,
};
use half::bf16;
use std::sync::Arc;
use triblespace::prelude::Id;

type Result<T> = std::result::Result<T, String>;
pub const HIDDEN: usize = 4096;
pub const HEADS: usize = 32;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const MAX_CHUNK: usize = 256;
const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
/// NVFP4 code bytes per cached K (or V) row: two E2M1 codes a byte.
pub const CODE_ROW_BYTES: usize = KV_WIDTH / 2;
/// E4M3 block-scale bytes per cached K (or V) row: one per 16 features.
pub const SCALE_ROW_BYTES: usize = KV_WIDTH / fp4quant::GROUP;
/// Cache bytes per token per attention layer, K and V together:
/// 2 x (128 + 16) = 288, against 1,024 as BF16.
pub const KV_ROW_BYTES: usize = 2 * (CODE_ROW_BYTES + SCALE_ROW_BYTES);
const SHAPES: [[usize; 2]; 4] = [
    [HIDDEN, HIDDEN],
    [KV_WIDTH, HIDDEN],
    [KV_WIDTH, HIDDEN],
    [HIDDEN, HIDDEN],
];

/// The one attention algorithm this owner runs, as checkpoint provenance
/// records it: NVFP4 K/V rows, Q quantized to NVFP4 in the kernel, S on the
/// block-scaled FP4 MMA (phase B2), V decoded to BF16, P split into BF16 hi +
/// lo, NK32, two cp.async stages, B4, at every T including T1 decode. A fixed
/// identity, not a choice. It differs from every retired profile
/// (`scalar-f32-v1`, `mma-bf16-p-v1`, `mma-hilo-p-v1` and `mma-hilo-p-t1-v1`,
/// all over BF16 K/V), so state recorded under any of them is refused.
pub const EXECUTION: &str = "mma-b2-nvfp4-kv-fp4-qk-hilo-p-v1";

/// Caller-selected provenance, not an assertion about an upstream checkpoint.
/// Bytes/scales must be selected together from one frozen native observation.
/// The runtime binding is this owner's immutable uploaded operands, not a hash
/// or equality check on these opaque graph IDs. Cache transfer is not exposed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceBinding {
    pub model_root: Id,
    pub layer: Id,
    pub operations: [Id; 4], // Q, K, V, O in that order
}

/// One already selected typed E4M3 operation. This is not a file/pile importer.
pub struct Operation<'a> {
    pub e4m3fn: &'a [u8],
    pub input_scale: f32,
    pub weight_scale: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Caller supplies the configured model limit; no implicit 1024-token cap.
    pub context_limit: usize,
    pub capacity: usize,
    /// Four packed projection weights plus the reserved NVFP4 K/V rows.
    pub max_resident_bytes: usize,
    /// Conservative sum of fresh projection/cast/online-attention allocations.
    pub max_working_bytes: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Admission {
    pub weight_bytes: usize,
    pub kv_bytes: usize,
    pub resident_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Ready,
    Pending(usize),
    Poisoned,
}

struct Sequence {
    attended: usize,
    phase: Phase,
}
impl Default for Sequence {
    fn default() -> Self {
        Self {
            attended: 0,
            phase: Phase::Ready,
        }
    }
}
impl Sequence {
    fn ready(&self, start: usize) -> Result<()> {
        if self.phase != Phase::Ready {
            return Err("attention has pending work or is poisoned; commit/reset required".into());
        }
        if start != self.attended {
            return Err("attention absolute start differs from committed history".into());
        }
        Ok(())
    }
    fn commit(&mut self, fence: impl FnOnce() -> Result<()>) -> Result<()> {
        let Phase::Pending(end) = self.phase else {
            return Err("no committable attention work".into());
        };
        self.phase = Phase::Poisoned;
        fence()?;
        self.attended = end;
        self.phase = Phase::Ready;
        Ok(())
    }
    fn reset(&mut self, fence: impl FnOnce() -> Result<()>) -> Result<()> {
        self.phase = Phase::Poisoned;
        fence()?;
        *self = Self::default();
        Ok(())
    }
}

pub(super) struct Weights {
    source: SourceBinding,
    client: ComputeClient<CudaRuntime>,
    device: CudaDevice,
    projections: [Projection; 4],
}

/// One tensor's NVFP4 rows, `kvpages::Fp4Rows`' two planes: `codes` is
/// `[rows, 256 / 8]` `u32` E2M1 words, `scales` `[rows, 256 / 16]` E4M3 bytes.
#[derive(Clone)]
pub(super) struct Rows {
    pub(super) codes: Handle,
    pub(super) scales: Handle,
}
impl Rows {
    /// KV rows at their own size on every path (a new Session, a published
    /// seed, a restored checkpoint, a capacity reset): in CubeCL's default
    /// pool a 1M private tail would sit in ~8 GB pages.
    pub(super) fn reserve(client: &ComputeClient<CudaRuntime>, rows: usize) -> Self {
        crate::nn::exact_alloc::exact(client, || Self {
            codes: client.empty(rows * CODE_ROW_BYTES),
            scales: client.empty(rows * SCALE_ROW_BYTES),
        })
    }
    /// Views of rows `start .. start + rows` (bounded by the caller).
    fn rows(&self, start: usize, rows: usize) -> Result<Self> {
        let slice = |h: &Handle, width: usize| -> Result<Handle> {
            let hi = checked_elements(&[start + rows, width], 1)?;
            if h.size_in_used() < hi as u64 {
                return Err("short KV backing".into());
            }
            Ok(h.clone()
                .offset_start((start * width) as u64)
                .offset_end(h.size_in_used() - hi as u64))
        };
        Ok(Self {
            codes: slice(&self.codes, CODE_ROW_BYTES)?,
            scales: slice(&self.scales, SCALE_ROW_BYTES)?,
        })
    }
}

pub struct Attention {
    pub(super) weights: Arc<Weights>,
    keys: Rows,
    values: Rows,
    private_rows: usize,
    prefix: Option<Arc<KvPrefix>>,
    limits: Limits,
    admission: Admission,
    sequence: Sequence,
}

/// One immutable contiguous chunk of sealed NVFP4 K/V rows, shared by `Arc`
/// across every nested `KvPrefix` boundary that includes it.
pub(super) struct KvSegment {
    keys: Rows,
    values: Rows,
    rows: usize,
}

#[cfg(test)]
impl KvSegment {
    pub(super) fn diagnostic_handles(&self) -> [&Handle; 4] {
        [
            &self.keys.codes,
            &self.keys.scales,
            &self.values.codes,
            &self.values.scales,
        ]
    }
}

impl KvSegment {
    /// Validate exact backing extents for one imported immutable KV segment.
    pub(super) fn imported(rows: usize, keys: Rows, values: Rows) -> Result<Arc<Self>> {
        let codes = checked_elements(&[rows, CODE_ROW_BYTES], 1)? as u64;
        let scales = checked_elements(&[rows, SCALE_ROW_BYTES], 1)? as u64;
        if [&keys, &values]
            .iter()
            .any(|r| r.codes.size_in_used() != codes || r.scales.size_in_used() != scales)
        {
            return Err("imported KV backing differs from prefix extent".into());
        }
        Ok(Arc::new(Self { keys, values, rows }))
    }

    /// Owning handles over `[start, start + rows)` within this segment, `[keys, values]`.
    pub(super) fn import_range(&self, start: usize, rows: usize) -> Result<[Rows; 2]> {
        let end = start.checked_add(rows).ok_or("KV import range overflow")?;
        if rows == 0 || end > self.rows {
            return Err("KV import outside prefix".into());
        }
        Ok([self.keys.rows(start, rows)?, self.values.rows(start, rows)?])
    }
}

/// Sealed NVFP4 K/V rows as a chain of immutable segments covering `[0, rows)`.
/// Nested boundaries share all prior `Arc<KvSegment>`s with zero duplicate KV
/// rows. Never writable through a Session. The exact uploaded projection owner
/// is part of compatibility.
pub(super) struct KvPrefix {
    weights: Arc<Weights>,
    segments: Vec<Arc<KvSegment>>,
    rows: usize,
}

impl KvPrefix {
    #[cfg(test)]
    pub(super) fn segments(&self) -> &[Arc<KvSegment>] {
        &self.segments
    }

    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn same_weights(&self, weights: &Arc<Weights>) -> bool {
        Arc::ptr_eq(&self.weights, weights)
    }

    /// True iff `self` strictly extends `earlier` on the exact same uploaded
    /// weights, sharing every segment of `earlier` by `Arc::ptr_eq`.
    pub(super) fn extends(&self, earlier: &Self) -> bool {
        Arc::ptr_eq(&self.weights, &earlier.weights)
            && !earlier.segments.is_empty()
            && earlier.segments.len() < self.segments.len()
            && earlier.rows < self.rows
            && earlier
                .segments
                .iter()
                .zip(&self.segments)
                .all(|(a, b)| Arc::ptr_eq(a, b))
    }

    pub(super) fn segment_lengths(&self) -> Vec<usize> {
        self.segments.iter().map(|s| s.rows).collect()
    }

    /// Append one newly sealed segment onto this prefix, sharing every prior
    /// segment by `Arc` with zero duplicate KV rows.
    pub(super) fn extend(&self, segment: Arc<KvSegment>) -> Result<Arc<Self>> {
        if segment.rows == 0 {
            return Err("KV segment must have positive row count".into());
        }
        let rows = self
            .rows
            .checked_add(segment.rows)
            .ok_or("KV prefix row count overflow")?;
        let mut segments = Vec::with_capacity(self.segments.len() + 1);
        segments.extend(self.segments.iter().cloned());
        segments.push(segment);
        Ok(Arc::new(Self {
            weights: self.weights.clone(),
            segments,
            rows,
        }))
    }

    /// Owning handles over one exact logical token range `[start, start + rows)`,
    /// split along immutable segment boundaries. The caller keeps this prefix
    /// alive and reads on its fenced origin stream.
    pub(super) fn export_slices(
        &self,
        start: usize,
        rows: usize,
    ) -> Result<Vec<([Rows; 2], usize)>> {
        let end = start.checked_add(rows).ok_or("KV export range overflow")?;
        if rows == 0 || end > self.rows {
            return Err("KV export outside prefix".into());
        }
        let mut slices = Vec::new();
        let mut pos = 0usize;
        for seg in &self.segments {
            let seg_end = pos + seg.rows;
            let ov_start = start.max(pos);
            let ov_end = end.min(seg_end);
            if ov_start < ov_end {
                let take = ov_end - ov_start;
                let rel = ov_start - pos;
                slices.push((
                    [seg.keys.rows(rel, take)?, seg.values.rows(rel, take)?],
                    take,
                ));
            }
            pos = seg_end;
        }
        Ok(slices)
    }

    /// Owning handles over one contiguous token range of a single-segment
    /// imported prefix, `[keys, values]`.
    pub(super) fn import_range(&self, start: usize, rows: usize) -> Result<[Rows; 2]> {
        let [seg] = self.segments.as_slice() else {
            return Err("KV import requires a single contiguous target segment".into());
        };
        seg.import_range(start, rows)
    }

    /// Construct a single-segment prefix from an already validated segment.
    pub(super) fn from_segment(
        weights: Arc<Weights>,
        segment: Arc<KvSegment>,
    ) -> Result<Arc<Self>> {
        if segment.rows == 0 {
            return Err("KV segment must have positive row count".into());
        }
        let rows = segment.rows;
        Ok(Arc::new(Self {
            weights,
            segments: vec![segment],
            rows,
        }))
    }

    /// The hybrid importer owns/fences every upload before publishing Prefix.
    pub(super) fn imported(
        weights: Arc<Weights>,
        rows: usize,
        keys: Rows,
        values: Rows,
    ) -> Result<Arc<Self>> {
        Self::from_segment(weights, KvSegment::imported(rows, keys, values)?)
    }
}

pub struct Output {
    /// Queued BF16 [1,T,4096], before the caller's outer residual addition.
    pub values: CudaTensor,
    pub working_bytes: usize,
    #[cfg(test)]
    pub(super) stages: Stages,
}
#[cfg(test)]
pub(super) struct Stages {
    pub(super) q: CudaTensor,
    pub(super) k: CudaTensor,
    pub(super) v: CudaTensor,
    pub(super) attention: CudaTensor,
}

fn checked_elements(dims: &[usize], bytes: usize) -> Result<usize> {
    let n = dims
        .iter()
        .try_fold(1usize, |n, &d| if d == 0 { None } else { n.checked_mul(d) })
        .ok_or("empty/overflowing attention extent")?;
    if n.checked_mul(bytes).is_none_or(|v| v > u32::MAX as usize) {
        return Err("attention buffer exceeds bounded u32 byte extent".into());
    }
    Ok(n)
}

pub(super) fn admission(limits: Limits) -> Result<Admission> {
    if limits.capacity == 0 || limits.capacity > limits.context_limit {
        return Err("attention capacity must be positive and within explicit context limit".into());
    }
    let kv_bytes = checked_elements(&[limits.capacity, KV_ROW_BYTES], 1)?;
    let weight_bytes = SHAPES.iter().try_fold(0usize, |sum, s| -> Result<usize> {
        sum.checked_add(checked_elements(s, 1)?)
            .ok_or("weight byte sum overflow".into())
    })?;
    let resident_bytes = weight_bytes
        .checked_add(kv_bytes)
        .ok_or("resident byte sum overflow")?;
    if resident_bytes > limits.max_resident_bytes {
        return Err("attention exceeds logical resident budget".into());
    }
    Ok(Admission {
        weight_bytes,
        kv_bytes,
        resident_bytes,
    })
}

struct Plan {
    end: usize,
    tokens: usize,
    mma: attention_mma::Plan,
    working_bytes: usize,
}
#[cfg(test)]
fn plan(start: usize, tokens: usize, limits: Limits) -> Result<Plan> {
    plan_with_prefix(start, tokens, limits, &[])
}
fn plan_with_prefix(
    start: usize,
    tokens: usize,
    limits: Limits,
    prefix_segments: &[usize],
) -> Result<Plan> {
    if !(1..=MAX_CHUNK).contains(&tokens) {
        return Err("attention requires B1 and T in 1..=256".into());
    }
    let end = start
        .checked_add(tokens)
        .ok_or("attention position overflow")?;
    if end > limits.capacity || end > u32::MAX as usize {
        return Err("attention append exceeds reserved capacity/position range".into());
    }
    let mut prefix_total = 0usize;
    for &seg in prefix_segments {
        if seg == 0 {
            return Err("attention prefix segment must be positive".into());
        }
        prefix_total = prefix_total
            .checked_add(seg)
            .ok_or("attention prefix length overflow")?;
    }
    if prefix_total > start {
        return Err("attention prefix exceeds committed position".into());
    }
    // The launcher's actual per-run split rounding across all sealed segments
    // plus the active/private suffix run. No full-capacity tail is counted.
    let mut spans = Vec::with_capacity(prefix_segments.len() + 1);
    spans.extend_from_slice(prefix_segments);
    spans.push(end - prefix_total);
    // K and V are quantized straight into the reserved rows: no staging copy.
    let mma = attention_mma::Plan::new(&spans, tokens, start)?;
    let mut working = mma.working_bytes;
    for [n, k] in SHAPES {
        // Peer Projection::working_bytes = FP8 input + F32 accumulator + BF16 output.
        let bytes = checked_elements(&[tokens, k], 2)?
            .checked_add(checked_elements(&[tokens, n], 4)? * 6)
            .ok_or("projection working sum overflow")?;
        working = working
            .checked_add(bytes)
            .ok_or("attention working sum overflow")?;
    }
    if working > limits.max_working_bytes {
        return Err("attention exceeds logical working budget".into());
    }
    Ok(Plan {
        end,
        tokens,
        mma,
        working_bytes: working,
    })
}

fn validate_operations(operations: &[Operation<'_>; 4]) -> Result<()> {
    for (op, shape) in operations.iter().zip(SHAPES) {
        let product = op.input_scale * op.weight_scale;
        if op.e4m3fn.len() != checked_elements(&shape, 1)?
            || !op.input_scale.is_finite()
            || op.input_scale <= 0.0
            || !op.weight_scale.is_finite()
            || op.weight_scale <= 0.0
            || !product.is_finite()
            || product <= 0.0
        {
            return Err("attention operation length/scales invalid".into());
        }
    }
    Ok(())
}

impl Attention {
    pub(super) fn planned_prefix_working_bytes(
        start: usize,
        tokens: usize,
        limits: Limits,
        prefix_segments: &[usize],
    ) -> Result<usize> {
        Ok(plan_with_prefix(start, tokens, limits, prefix_segments)?.working_bytes)
    }
    /// Upload each operation once onto ONE client/device and reserve KV once.
    /// All host geometry, scale and aggregate resident checks precede device
    /// allocation. Source finite-value semantics remain the loader's contract;
    /// no host dequantization/NaN replacement is hidden here.
    pub fn upload(
        device: CudaDevice,
        source: SourceBinding,
        operations: [Operation<'_>; 4],
        limits: Limits,
    ) -> Result<Self> {
        let admission = admission(limits)?;
        validate_operations(&operations)?;
        let [q, k, v, o] = operations;
        let upload = |op: Operation<'_>, shape: [usize; 2]| {
            Projection::upload(
                device.clone(),
                shape,
                op.e4m3fn,
                op.input_scale,
                op.weight_scale,
                shape[0] * shape[1],
            )
        };
        let projections = [
            upload(q, SHAPES[0])?,
            upload(k, SHAPES[1])?,
            upload(v, SHAPES[2])?,
            upload(o, SHAPES[3])?,
        ];
        let client = CudaRuntime::client(&device);
        let keys = Rows::reserve(&client, limits.capacity);
        let values = Rows::reserve(&client, limits.capacity);
        Ok(Self {
            weights: Arc::new(Weights {
                source,
                client,
                device,
                projections,
            }),
            keys,
            values,
            private_rows: limits.capacity,
            prefix: None,
            limits,
            admission,
            sequence: Sequence::default(),
        })
    }
    /// Fresh KV and sequence state on the caller's current stream. The fixed
    /// projections remain bound to the exact uploaded owner.
    pub(super) fn from_weights(weights: Arc<Weights>, limits: Limits) -> Result<Self> {
        let admission = admission(limits)?;
        let keys = Rows::reserve(&weights.client, limits.capacity);
        let values = Rows::reserve(&weights.client, limits.capacity);
        Ok(Self {
            weights,
            keys,
            values,
            private_rows: limits.capacity,
            prefix: None,
            limits,
            admission,
            sequence: Sequence::default(),
        })
    }
    /// Caller fences the whole hybrid before publication. Requiring a full
    /// private segment buffer prevents accidentally retaining an unused tail.
    /// Works both for the first sealed segment and for extending an existing
    /// segmented prefix (sharing all prior segments by `Arc`, zero duplicate KV).
    pub(super) fn seal_kv(&self) -> Result<Arc<KvPrefix>> {
        let prefix_len = self.prefix_len();
        let expected = prefix_len
            .checked_add(self.private_rows)
            .ok_or("attention sealed row count overflow")?;
        if self.sequence.phase != Phase::Ready
            || self.private_rows == 0
            || self.sequence.attended != expected
        {
            return Err("attention prefix needs a completed exact-size seed".into());
        }
        let segment = Arc::new(KvSegment {
            keys: self.keys.clone(),
            values: self.values.clone(),
            rows: self.private_rows,
        });
        match &self.prefix {
            Some(prev) => prev.extend(segment),
            None => Ok(Arc::new(KvPrefix {
                weights: self.weights.clone(),
                segments: vec![segment],
                rows: self.private_rows,
            })),
        }
    }
    pub(super) fn from_prefix(
        weights: Arc<Weights>,
        prefix: Arc<KvPrefix>,
        limits: Limits,
    ) -> Result<Self> {
        let admission = admission(limits)?;
        if !Arc::ptr_eq(&weights, &prefix.weights) || prefix.rows > limits.capacity {
            return Err("attention prefix owner or capacity differs".into());
        }
        let private_rows = limits.capacity - prefix.rows;
        // At P=C no append is possible. These owning placeholders are never
        // passed as writable bindings; no zero-byte allocation is manufactured.
        let placeholder = prefix
            .segments
            .last()
            .ok_or("attention prefix has no sealed KV segments")?;
        let keys = if private_rows == 0 {
            placeholder.keys.clone()
        } else {
            Rows::reserve(&weights.client, private_rows)
        };
        let values = if private_rows == 0 {
            placeholder.values.clone()
        } else {
            Rows::reserve(&weights.client, private_rows)
        };
        let sequence = Sequence {
            attended: prefix.rows,
            phase: Phase::Ready,
        };
        Ok(Self {
            weights,
            keys,
            values,
            private_rows,
            prefix: Some(prefix),
            limits,
            admission,
            sequence,
        })
    }
    pub(super) fn prefix_len(&self) -> usize {
        self.prefix.as_ref().map_or(0, |p| p.rows)
    }
    pub(super) fn prefix_segments(&self) -> Vec<usize> {
        self.prefix
            .as_ref()
            .map_or_else(Vec::new, |p| p.segment_lengths())
    }
    pub(super) fn private_kv_bytes(&self) -> usize {
        self.private_rows * KV_ROW_BYTES
    }
    pub(super) fn restore_to_prefix(
        &mut self,
        prefix: Arc<KvPrefix>,
        limits: Limits,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.weights, &prefix.weights) || prefix.rows > limits.capacity {
            return Err("attention prefix owner or capacity differs".into());
        }
        let admission = admission(limits)?;
        self.reset()?;
        let target_private = limits.capacity - prefix.rows;
        if self
            .prefix
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(cur, &prefix))
            && self.private_rows == target_private
        {
            self.limits = limits;
            self.admission = admission;
            self.sequence.attended = prefix.rows;
            return Ok(());
        }
        let placeholder = prefix
            .segments
            .last()
            .ok_or("attention prefix has no sealed KV segments")?;
        // Drain succeeded; poison until replacement backing is completely installed.
        self.sequence.phase = Phase::Poisoned;
        self.keys = if target_private == 0 {
            placeholder.keys.clone()
        } else {
            Rows::reserve(&self.weights.client, target_private)
        };
        self.values = if target_private == 0 {
            placeholder.values.clone()
        } else {
            Rows::reserve(&self.weights.client, target_private)
        };
        self.private_rows = target_private;
        self.prefix = Some(prefix.clone());
        self.limits = limits;
        self.admission = admission;
        self.sequence = Sequence {
            attended: prefix.rows,
            phase: Phase::Ready,
        };
        Ok(())
    }
    pub(super) fn reset_capacity(&mut self, capacity: usize) -> Result<()> {
        self.reset()?;
        let limits = Limits {
            capacity,
            ..self.limits
        };
        let admission = admission(limits)?;
        if self.prefix.is_some() || self.private_rows != capacity {
            // The old state is drained. Partial allocation failure/unwind must
            // not advertise a Ready attention owner with insufficient backing.
            self.sequence.phase = Phase::Poisoned;
            self.keys = Rows::reserve(&self.weights.client, capacity);
            self.values = Rows::reserve(&self.weights.client, capacity);
            self.private_rows = capacity;
            self.prefix = None;
            self.limits = limits;
            self.admission = admission;
            self.sequence = Sequence::default();
        }
        Ok(())
    }
    pub fn source(&self) -> SourceBinding {
        self.weights.source
    }
    pub fn admission(&self) -> Admission {
        self.admission
    }
    pub fn limits(&self) -> Limits {
        self.limits
    }
    pub fn attended(&self) -> usize {
        self.sequence.attended
    }
    pub fn has_pending(&self) -> bool {
        matches!(self.sequence.phase, Phase::Pending(_))
    }
    pub fn is_poisoned(&self) -> bool {
        self.sequence.phase == Phase::Poisoned
    }

    fn preflight(&self, input: &CudaTensor, expected_start: usize) -> Result<Plan> {
        self.sequence.ready(expected_start)?;
        let dims = input.meta.shape().as_slice();
        if dims.len() != 3
            || dims[0] != 1
            || dims[2] != HIDDEN
            || input.dtype != DType::BF16
            || input.qparams.is_some()
            || input.device != self.weights.device
            || !std::ptr::eq(input.client.properties(), self.weights.client.properties())
        {
            return Err(
                "attention needs contiguous BF16 [1,T,4096] on its owning client/device".into(),
            );
        }
        let prefix_segments = self.prefix_segments();
        let p = plan_with_prefix(expected_start, dims[1], self.limits, &prefix_segments)?;
        let elements = checked_elements(dims, 2)?;
        let mut stride = 1usize;
        if input.meta.strides().len() != 3 {
            return Err("attention input strides have wrong rank".into());
        }
        for (axis, &d) in dims.iter().enumerate().rev() {
            if d > 1 && input.meta.strides()[axis] != stride {
                return Err("attention input is not contiguous".into());
            }
            stride *= d;
        }
        let available = input
            .handle
            .size()
            .checked_sub(input.handle.offset_end.unwrap_or(0));
        if input.handle.offset_start.unwrap_or(0) != 0
            || available.is_none_or(|n| n < (elements * 2) as u64)
        {
            return Err("attention input start offset or logical buffer span invalid".into());
        }
        // Recheck the peer's exact admitted sizes before any of its launches.
        for projection in &self.weights.projections {
            projection.working_bytes(p.tokens)?;
        }
        Ok(p)
    }

    /// No host read/sync. A successful return is QUEUED, not committed.
    /// Refusals before dispatch leave history intact. After dispatch, any Err
    /// or panic leaves this owner poisoned; never consume its cache again until
    /// reset succeeds. The caller also invalidates every other hybrid state.
    pub fn enqueue(&mut self, input: &CudaTensor, expected_start: usize) -> Result<Output> {
        let p = self.preflight(input, expected_start)?;
        self.sequence.phase = Phase::Poisoned;
        let q = self.weights.projections[0].project(input, self.limits.max_working_bytes)?;
        let k = self.weights.projections[1].project(input, self.limits.max_working_bytes)?;
        let v = self.weights.projections[2].project(input, self.limits.max_working_bytes)?;
        // The new rows only, quantized straight into the private tail.
        let at = expected_start - self.prefix_len();
        for (rows, x) in [(&self.keys, &k), (&self.values, &v)] {
            let tail = rows.rows(at, p.tokens)?;
            fp4quant::quantize_nvfp4_bf16_into(
                &self.weights.client,
                &x.handle,
                p.tokens,
                KV_WIDTH,
                &tail.codes,
                &tail.scales,
            );
        }
        let seg_count = self.prefix.as_ref().map_or(0, |p| p.segments.len());
        let mut runs = Vec::with_capacity(seg_count + 1);
        if let Some(prefix) = &self.prefix {
            let mut base = 0usize;
            for seg in &prefix.segments {
                runs.push(KeyRun {
                    k: &seg.keys.codes,
                    v: &seg.values.codes,
                    k_scales: Some(&seg.keys.scales),
                    v_scales: Some(&seg.values.scales),
                    rows: seg.rows,
                    base,
                    lo: 0,
                    hi: seg.rows,
                    row0: 0,
                });
                base += seg.rows;
            }
        }
        runs.push(KeyRun {
            k: &self.keys.codes,
            v: &self.values.codes,
            k_scales: Some(&self.keys.scales),
            v_scales: Some(&self.values.scales),
            rows: self.private_rows,
            base: self.prefix_len(),
            lo: 0,
            hi: p.end - self.prefix_len(),
            row0: 0,
        });
        let handle = attention_mma::launch_planned(
            &self.weights.client,
            &q.handle,
            &runs,
            1.0 / (HEAD_DIM as f32).sqrt(),
            &p.mma,
        )?;
        let attention = burn_cubecl::kernel::cast(
            CudaTensor::new_contiguous(
                self.weights.client.clone(),
                self.weights.device.clone(),
                [1, p.tokens, HIDDEN].into(),
                handle,
                DType::F32,
            ),
            DType::BF16,
        );
        let values =
            self.weights.projections[3].project(&attention, self.limits.max_working_bytes)?;
        self.sequence.phase = Phase::Pending(p.end);
        Ok(Output {
            values,
            working_bytes: p.working_bytes,
            #[cfg(test)]
            stages: Stages { q, k, v, attention },
        })
    }

    /// Batched one-token enqueue over `1..=16` sessions sharing the same
    /// uploaded attention weights: projects Q, K, V, and O once across `[1, N, H]`
    /// while updating each session's private KV tail and running each session's
    /// attention MMA unfenced on the shared stream. Every transient buffer is
    /// pushed into `held` BEFORE any kernel reading or writing it launches.
    pub(super) fn enqueue_projected_batch(
        attentions: &mut [&mut Attention],
        input: &CudaTensor,
        expected_starts: &[usize],
        max_working_bytes: usize,
        held: &mut Vec<CudaTensor>,
    ) -> Result<CudaTensor> {
        let n = attentions.len();
        if !(1..=16).contains(&n) || expected_starts.len() != n {
            return Err("batched attention requires 1..=16 matching sessions".into());
        }
        let weights = attentions[0].weights.clone();
        let dims = input.meta.shape().as_slice();
        if dims != [1, n, HIDDEN]
            || input.dtype != DType::BF16
            || input.qparams.is_some()
            || input.device != weights.device
            || !std::ptr::eq(input.client.properties(), weights.client.properties())
            || input.handle.offset_start.unwrap_or(0) != 0
        {
            return Err("batched attention expects zero-offset BF16 [1,N,4096]".into());
        }
        let mut plans = Vec::with_capacity(n);
        for (a, &start) in attentions.iter().zip(expected_starts) {
            if !Arc::ptr_eq(&a.weights, &weights) {
                return Err("batched attention requires identical weight bank".into());
            }
            a.sequence.ready(start)?;
            let segs = a.prefix_segments();
            plans.push(plan_with_prefix(start, 1, a.limits, &segs)?);
        }
        for projection in &weights.projections {
            if projection.working_bytes(n)? > max_working_bytes {
                return Err("batched attention projection exceeds working budget".into());
            }
        }
        for a in attentions.iter_mut() {
            a.sequence.phase = Phase::Poisoned;
        }
        let client = &weights.client;
        let q_all = weights.projections[0].project_staged_rows(input, max_working_bytes, held)?;
        let k_all = weights.projections[1].project_staged_rows(input, max_working_bytes, held)?;
        let v_all = weights.projections[2].project_staged_rows(input, max_working_bytes, held)?;
        let attn_all = CudaTensor::new_contiguous(
            client.clone(),
            weights.device.clone(),
            [1, n, HIDDEN].into(),
            client.empty(n * HIDDEN * 2),
            DType::BF16,
        );
        held.push(attn_all.clone());

        let kv_row_bytes = (KV_WIDTH * 2) as u64;
        for (i, (a, p)) in attentions.iter_mut().zip(&plans).enumerate() {
            let start = expected_starts[i];
            let at = start - a.prefix_len();
            let k_slice = k_all
                .handle
                .clone()
                .offset_start((i as u64) * kv_row_bytes)
                .offset_end(k_all.handle.size_in_used() - ((i + 1) as u64) * kv_row_bytes);
            let v_slice = v_all
                .handle
                .clone()
                .offset_start((i as u64) * kv_row_bytes)
                .offset_end(v_all.handle.size_in_used() - ((i + 1) as u64) * kv_row_bytes);
            for (rows, x_handle) in [(&a.keys, &k_slice), (&a.values, &v_slice)] {
                let tail = rows.rows(at, 1)?;
                fp4quant::quantize_nvfp4_bf16_into(
                    client,
                    x_handle,
                    1,
                    KV_WIDTH,
                    &tail.codes,
                    &tail.scales,
                );
            }
            // attention_mma requires a zero-offset q handle; row 0 already has one.
            let q_row = if i == 0 {
                q_all.handle.clone()
            } else {
                let q_copy = client.empty(HIDDEN * 2);
                held.push(CudaTensor::new_contiguous(
                    client.clone(),
                    weights.device.clone(),
                    [1, 1, HIDDEN].into(),
                    q_copy.clone(),
                    DType::BF16,
                ));
                unsafe {
                    copy_bf16_row_kernel::launch_unchecked::<CudaRuntime>(
                        client,
                        CubeCount::new_1d((HIDDEN / 128) as u32),
                        CubeDim::new_1d(128),
                        ArrayArg::from_raw_parts(q_all.handle.clone(), n * HIDDEN),
                        ArrayArg::from_raw_parts(q_copy.clone(), HIDDEN),
                        i * HIDDEN,
                        0,
                        HIDDEN,
                    );
                }
                q_copy
            };
            let seg_count = a.prefix.as_ref().map_or(0, |pr| pr.segments.len());
            let mut runs = Vec::with_capacity(seg_count + 1);
            if let Some(prefix) = &a.prefix {
                let mut base = 0usize;
                for seg in &prefix.segments {
                    runs.push(KeyRun {
                        k: &seg.keys.codes,
                        v: &seg.values.codes,
                        k_scales: Some(&seg.keys.scales),
                        v_scales: Some(&seg.values.scales),
                        rows: seg.rows,
                        base,
                        lo: 0,
                        hi: seg.rows,
                        row0: 0,
                    });
                    base += seg.rows;
                }
            }
            runs.push(KeyRun {
                k: &a.keys.codes,
                v: &a.values.codes,
                k_scales: Some(&a.keys.scales),
                v_scales: Some(&a.values.scales),
                rows: a.private_rows,
                base: a.prefix_len(),
                lo: 0,
                hi: p.end - a.prefix_len(),
                row0: 0,
            });
            let handle = attention_mma::launch_planned(
                client,
                &q_row,
                &runs,
                1.0 / (HEAD_DIM as f32).sqrt(),
                &p.mma,
            )?;
            held.push(CudaTensor::new_contiguous(
                client.clone(),
                weights.device.clone(),
                [1, 1, HIDDEN].into(),
                handle.clone(),
                DType::F32,
            ));
            unsafe {
                cast_f32_row_to_bf16_kernel::launch_unchecked::<CudaRuntime>(
                    client,
                    CubeCount::new_1d((HIDDEN / 128) as u32),
                    CubeDim::new_1d(128),
                    ArrayArg::from_raw_parts(handle, HIDDEN),
                    ArrayArg::from_raw_parts(attn_all.handle.clone(), n * HIDDEN),
                    i * HIDDEN,
                    HIDDEN,
                );
            }
            a.sequence.phase = Phase::Pending(p.end);
        }
        weights.projections[3].project_staged_rows(&attn_all, max_working_bytes, held)
    }

    /// Advance this layer's committed length after the caller has ALREADY
    /// fenced the shared stream and verified completion.
    pub(super) fn commit_after_fence(&mut self) -> Result<()> {
        self.sequence.commit(|| Ok(()))
    }

    /// Fence the shared client before advancing this layer's committed length.
    /// This advances this layer's PRIVATE position, not a hybrid usable prefix.
    /// Short append commits after all layers; layer-major prefill may advance
    /// private tiles while Session stays unavailable. On any failure invalidate
    /// all owners and reset all state families together; no rollback is implied.
    pub fn commit(&mut self) -> Result<()> {
        let client = &self.weights.client;
        self.sequence.commit(|| {
            cubecl::future::block_on(client.sync())
                .map_err(|e| format!("attention completion: {e:?}"))
        })
    }
    /// Logical cancellation only, NOT cancellation of already queued GPU work.
    pub fn invalidate(&mut self) {
        self.sequence.phase = Phase::Poisoned;
    }
    /// Drain outstanding work, empty logical history, retain weights/capacity.
    /// Stale bytes are inaccessible behind hi=0 and overwritten on next append.
    /// Fatal device errors can prevent reset and require owner reconstruction.
    pub fn reset(&mut self) -> Result<()> {
        let client = &self.weights.client;
        self.sequence.reset(|| {
            cubecl::future::block_on(client.sync()).map_err(|e| format!("attention reset: {e:?}"))
        })
    }
    /// Test-only inspection of the active sealed KV prefix, if any.
    #[cfg(test)]
    pub(super) fn diagnostic_prefix(&self) -> Option<&Arc<KvPrefix>> {
        self.prefix.as_ref()
    }
    /// Test-only inspection of private tail KV buffer handles
    /// `[key codes, key scales, value codes, value scales]`.
    #[cfg(test)]
    pub(super) fn diagnostic_private_handles(&self) -> [&Handle; 4] {
        [
            &self.keys.codes,
            &self.keys.scales,
            &self.values.codes,
            &self.values.scales,
        ]
    }
    /// Test-only committed readback, `[key codes, key scales, value codes,
    /// value scales]` of every committed row; never exports uninitialized tail.
    #[cfg(test)]
    pub(super) fn diagnostic_kv(&self) -> Result<[Vec<u8>; 4]> {
        if self.sequence.phase != Phase::Ready {
            return Err("diagnostic KV read requires committed ready state".into());
        }
        let read = |h: &Handle, bytes: usize| -> Result<Vec<u8>> {
            self.weights
                .client
                .read_one(h.clone())
                .map(|v| v[..bytes].to_vec())
                .map_err(|e| format!("diagnostic KV read: {e:?}"))
        };
        let planes = |r: &Rows, rows: usize| -> Result<[Vec<u8>; 2]> {
            Ok([
                read(&r.codes, rows * CODE_ROW_BYTES)?,
                read(&r.scales, rows * SCALE_ROW_BYTES)?,
            ])
        };
        let mut result: [Vec<u8>; 4] = Default::default();
        let mut push = |keys: [Vec<u8>; 2], values: [Vec<u8>; 2]| {
            for (out, bytes) in result.iter_mut().zip(keys.into_iter().chain(values)) {
                out.extend(bytes);
            }
        };
        if let Some(prefix) = &self.prefix {
            for seg in &prefix.segments {
                push(planes(&seg.keys, seg.rows)?, planes(&seg.values, seg.rows)?);
            }
        }
        let suffix = self.sequence.attended - self.prefix_len();
        if suffix > 0 {
            push(planes(&self.keys, suffix)?, planes(&self.values, suffix)?);
        }
        Ok(result)
    }
}

#[cube(launch_unchecked)]
fn copy_bf16_row_kernel(
    src: &Array<bf16>,
    dst: &mut Array<bf16>,
    src_offset: usize,
    dst_offset: usize,
    len: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i < len {
        dst[dst_offset + i] = src[src_offset + i];
    }
}

#[cube(launch_unchecked)]
fn cast_f32_row_to_bf16_kernel(
    src: &Array<f32>,
    dst: &mut Array<bf16>,
    dst_offset: usize,
    len: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i < len {
        dst[dst_offset + i] = bf16::cast_from(src[i]);
    }
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
