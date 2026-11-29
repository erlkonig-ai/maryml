//! Explicit, immutable hybrid checkpoints arranged as a nested prefix stack.
//! No lookup catalogue, eviction or cross-process identity. Tokens, image spans,
//! and exact uploaded ownership decide reuse. Nested boundaries share all prior
//! sealed `Arc<KvSegment>` chunks with zero duplicate KV rows.
use super::*;

pub(super) enum Boundary {
    Mamba(Arc<gpu::State<CudaRuntime>>),
    Attention(Arc<attention::KvPrefix>),
    Stateless,
}

/// Published only after successful origin-stream completion. Private fields
/// prevent unfenced device state from being relabelled as a usable prefix.
/// Portable import goes through the model-owned restore contract, not these
/// process-local Arc/stream/Handle descriptors.
pub struct Prefix<S> {
    pub(super) model: Arc<DeviceModel<S>>,
    pub(super) stream: StreamId,
    pub(super) ids: Arc<[u32]>,
    pub(super) images: Arc<[RenderedImageSpan]>,
    pub(super) logits: Arc<[f32]>,
    pub(super) layers: Vec<Boundary>,
}
impl<S> Prefix<S> {
    pub fn token_ids(&self) -> &[u32] {
        &self.ids
    }
    pub fn images(&self) -> &[RenderedImageSpan] {
        &self.images
    }
    pub fn device_model(&self) -> &Arc<DeviceModel<S>> {
        &self.model
    }
    pub fn compatible_with(&self, model: &Arc<DeviceModel<S>>) -> bool {
        Arc::ptr_eq(&self.model, model)
    }
    pub(super) fn mamba(&self, index: usize) -> Option<Arc<gpu::State<CudaRuntime>>> {
        match &self.layers[index] {
            Boundary::Mamba(s) => Some(s.clone()),
            _ => None,
        }
    }
    pub(super) fn attention(&self, index: usize) -> Result<Arc<attention::KvPrefix>> {
        match &self.layers[index] {
            Boundary::Attention(a) => Ok(a.clone()),
            _ => Err("prefix layer kind differs".into()),
        }
    }
    pub(super) fn segment_lengths(&self) -> Vec<usize> {
        for layer in &self.layers {
            if let Boundary::Attention(kv) = layer {
                return kv.segment_lengths();
            }
        }
        if self.ids.is_empty() {
            Vec::new()
        } else {
            vec![self.ids.len()]
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixOwnership {
    pub boundary_count: usize,
    pub prefix_tokens: usize,
    pub shared_kv_bytes: usize,
    pub private_kv_bytes: usize,
    pub shared_mamba_bytes: usize,
    pub private_mamba_bytes: usize,
    pub shared_logits_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixAllocation {
    pub segments: Vec<PrefillAllocation>,
    pub suffix: Option<PrefillAllocation>,
    /// Logical payload after private advancement; excludes fixed weights (the
    /// expert bank included), temporary allocations and allocator/runtime overhead.
    pub after_advance: PrefixOwnership,
}

pub(super) fn mamba_bytes(c: &TextConfig) -> Result<usize> {
    let e = mamba_config(c).extents(1, 1)?;
    let one = add(bytes(&[e.conv], 2)?, bytes(&[e.recurrent], 4)?)?;
    one.checked_mul(
        c.layers_block_type
            .iter()
            .filter(|k| matches!(k, LayerKind::Mamba))
            .count(),
    )
    .ok_or("prefix Mamba byte overflow".into())
}

pub(super) fn logits_bytes(c: &TextConfig) -> Result<usize> {
    bytes(&[c.vocab_size], 4)
}

pub(super) fn boundary_bytes(c: &TextConfig) -> Result<usize> {
    add(mamba_bytes(c)?, logits_bytes(c)?)
}

fn images_clean_at(imgs: &[RenderedImageSpan], boundary: usize) -> bool {
    imgs.iter().all(|span| {
        span.start >= boundary
            || span
                .start
                .checked_add(span.len)
                .is_some_and(|end| end <= boundary)
    })
}

pub(super) fn kv_row_bytes(c: &TextConfig) -> Result<usize> {
    c.layers_block_type
        .iter()
        .filter(|k| matches!(k, LayerKind::Attention))
        .count()
        .checked_mul(attention::KV_ROW_BYTES)
        .ok_or("prefix KV row overflow".into())
}

fn ownership(c: &TextConfig, l: Limits, seals: &[usize]) -> Result<PrefixOwnership> {
    if seals.is_empty() {
        return Err("prefix requires at least one boundary".into());
    }
    let mut prev = 0usize;
    for &seal in seals {
        if seal <= prev || seal > l.capacity {
            return Err("prefix boundaries must be strictly increasing within capacity".into());
        }
        prev = seal;
    }
    let prefix = prev;
    let boundary_count = seals.len();
    let row = kv_row_bytes(c)?;
    let one_mamba = mamba_bytes(c)?;
    let one_logits = logits_bytes(c)?;
    Ok(PrefixOwnership {
        boundary_count,
        prefix_tokens: prefix,
        shared_kv_bytes: prefix.checked_mul(row).ok_or("prefix KV overflow")?,
        private_kv_bytes: (l.capacity - prefix)
            .checked_mul(row)
            .ok_or("suffix KV overflow")?,
        shared_mamba_bytes: boundary_count
            .checked_mul(one_mamba)
            .ok_or("prefix Mamba overflow")?,
        private_mamba_bytes: if prefix == l.capacity { 0 } else { one_mamba },
        shared_logits_bytes: boundary_count
            .checked_mul(one_logits)
            .ok_or("prefix logits overflow")?,
    })
}

/// Every actual sealed segment span plus optional suffix span, with exact
/// multi-run attention scratch (`k + 1` runs after `k` segments). The
/// complete-model resident allowance must still admit the model. Each retained
/// boundary adds Mamba state + logits bytes and 0 extra KV bytes.
pub fn prefix_admission(
    c: &TextConfig,
    l: Limits,
    prompt: usize,
    seals: &[usize],
) -> Result<PrefixAllocation> {
    validate_config(c, l)?;
    resident_ownership(c, l)?;
    if prompt == 0 || prompt > l.capacity || seals.is_empty() {
        return Err("prefix/prompt outside context capacity".into());
    }
    let mut segments = Vec::with_capacity(seals.len());
    let mut prefix_segments = Vec::with_capacity(seals.len());
    let mut prev = 0usize;
    for &seal in seals {
        if seal <= prev || seal > prompt {
            return Err("seal boundaries must be strictly increasing within prompt".into());
        }
        let seg_len = seal - prev;
        segments.push(prefill::admission_with_prefix(
            c,
            l,
            prev,
            seg_len,
            &prefix_segments,
        )?);
        prefix_segments.push(seg_len);
        prev = seal;
    }
    let suffix = if prompt == prev {
        None
    } else {
        Some(prefill::admission_with_prefix(
            c,
            l,
            prev,
            prompt - prev,
            &prefix_segments,
        )?)
    };
    Ok(PrefixAllocation {
        segments,
        suffix,
        after_advance: ownership(c, l, seals)?,
    })
}

fn admit_forward_seals(
    c: &TextConfig,
    l: Limits,
    prompt: usize,
    restored_tokens: usize,
    existing_segments: &[usize],
    forward: &[usize],
) -> Result<()> {
    validate_config(c, l)?;
    resident_ownership(c, l)?;
    if prompt == 0 || prompt > l.capacity || forward.is_empty() {
        return Err("forward seals outside context capacity".into());
    }
    let mut sim_segments = existing_segments.to_vec();
    let mut prev = restored_tokens;
    for &seal in forward {
        if seal <= prev || seal > prompt {
            return Err("forward seals must be strictly increasing within prompt".into());
        }
        let seg_len = seal - prev;
        prefill::admission_with_prefix(c, l, prev, seg_len, &sim_segments)?;
        sim_segments.push(seg_len);
        prev = seal;
    }
    if prompt > prev {
        prefill::admission_with_prefix(c, l, prev, prompt - prev, &sim_segments)?;
    }
    Ok(())
}

pub(super) fn validate_seed_boundaries(
    c: &TextConfig,
    l: Limits,
    ids: &[u32],
    imgs: &[RenderedImageSpan],
    seals: &[usize],
) -> Result<()> {
    if ids.is_empty() || ids.len() > l.capacity || ids.iter().any(|&id| id as usize >= c.vocab_size)
    {
        return Err("empty/oversized prefix or invalid token ID".into());
    }
    validate_image_spans(ids, imgs, !imgs.is_empty())?;
    if seals.is_empty() {
        return Err("prepared prefix requires at least one seal boundary".into());
    }
    let mut prev = 0usize;
    for &seal in seals {
        if seal <= prev || seal > ids.len() {
            return Err("seal boundaries must be strictly increasing within seed".into());
        }
        if !images_clean_at(imgs, seal) {
            return Err("image span crosses prepared prefix seal boundary".into());
        }
        prev = seal;
    }
    if prev != ids.len() {
        return Err("last seal boundary must equal seed token length".into());
    }
    Ok(())
}

pub(super) fn validate_prefixes<S>(
    model: &Arc<DeviceModel<S>>,
    l: Limits,
    prefixes: &[Arc<Prefix<S>>],
    seal_budget: Option<usize>,
) -> Result<()> {
    if prefixes.is_empty() {
        return Err("forked session requires at least one saved prefix".into());
    }
    match seal_budget {
        None => {
            if prefixes.len() != 1 {
                return Err("unbudgeted prefix fork requires exactly one prefix".into());
            }
        }
        Some(max_boundaries) => {
            if max_boundaries < prefixes.len() || max_boundaries > l.capacity {
                return Err("boundary budget must be in prefixes.len()..=capacity".into());
            }
        }
    }
    let stream = prefixes[0].stream;
    let mut prev: Option<&Prefix<S>> = None;
    for prefix in prefixes {
        if !prefix.compatible_with(model) {
            return Err("prefix exact model owner differs".into());
        }
        if prefix.stream != stream {
            return Err("retained prefixes must share the same origin stream".into());
        }
        let len = prefix.ids.len();
        if len == 0
            || len > l.capacity
            || prefix
                .ids
                .iter()
                .any(|&id| id as usize >= model.config.vocab_size)
        {
            return Err("empty/oversized prefix or invalid token ID".into());
        }
        if prefix.logits.len() != model.config.vocab_size {
            return Err("prefix logits extent differs from model vocabulary".into());
        }
        validate_image_spans(&prefix.ids, &prefix.images, !prefix.images.is_empty())?;
        if prefix.layers.len() != model.layers.len() {
            return Err("prefix layer count differs from model".into());
        }
        let mut expected_segments: Option<Vec<usize>> = None;
        for (layer_weights, boundary) in model.layers.iter().zip(&prefix.layers) {
            match (&layer_weights.mixer, boundary) {
                (MixerWeights::Mamba(_), Boundary::Mamba(state)) => {
                    if state.attended() != len {
                        return Err("prefix Mamba boundary differs from token length".into());
                    }
                }
                (MixerWeights::Attention(w), Boundary::Attention(kv)) => {
                    let seg_lens = kv.segment_lengths();
                    let seg_sum = seg_lens.iter().try_fold(0usize, |acc, &r| {
                        (r > 0).then(|| acc.checked_add(r)).flatten()
                    });
                    if !kv.same_weights(w)
                        || seg_lens.is_empty()
                        || kv.rows() != len
                        || seg_sum != Some(len)
                    {
                        return Err("prefix attention KV owner or extent differs".into());
                    }
                    match &expected_segments {
                        Some(expected) if expected != &seg_lens => {
                            return Err(
                                "prefix attention segment layout differs across layers".into()
                            );
                        }
                        None => expected_segments = Some(seg_lens),
                        _ => {}
                    }
                }
                (MixerWeights::Moe(_), Boundary::Stateless) => {}
                _ => return Err("prefix layer kind differs from model".into()),
            }
        }
        if let Some(earlier) = prev {
            if len <= earlier.ids.len() {
                return Err("retained prefixes must have strictly ascending token lengths".into());
            }
            if !prefix.ids.starts_with(&earlier.ids) {
                return Err("retained prefixes must share exact token prefix ancestry".into());
            }
            if !image_spans_match_prefix(&prefix.images, earlier.ids.len(), &earlier.images) {
                return Err("retained prefixes must have consistent monotonic image spans".into());
            }
            for (index, layer_weights) in model.layers.iter().enumerate() {
                if matches!(layer_weights.mixer, MixerWeights::Attention(_)) {
                    let earlier_kv = earlier.attention(index)?;
                    let current_kv = prefix.attention(index)?;
                    if !current_kv.extends(&earlier_kv) {
                        return Err(
                            "retained prefixes must share monotonic KvPrefix segment ancestry"
                                .into(),
                        );
                    }
                }
            }
        }
        prev = Some(prefix);
    }
    Ok(())
}

pub(super) fn validate_initial<S>(
    model: &Arc<DeviceModel<S>>,
    l: Limits,
    seed: Option<(&[u32], &[RenderedImageSpan], &[usize])>,
    prefixes: &[Arc<Prefix<S>>],
    seal_budget: Option<usize>,
) -> Result<()> {
    if seed.is_some() && !prefixes.is_empty() {
        return Err("initial state cannot specify both a seed and retained prefixes".into());
    }
    if let Some(max_boundaries) = seal_budget {
        if max_boundaries > l.capacity {
            return Err("boundary budget exceeds session capacity".into());
        }
    }
    if let Some((ids, imgs, seals)) = seed {
        validate_seed_boundaries(&model.config, l, ids, imgs, seals)?;
        let max_boundaries = seal_budget.unwrap_or(0);
        if max_boundaries < seals.len() {
            return Err("boundary budget smaller than initial seed boundaries".into());
        }
    }
    if !prefixes.is_empty() {
        validate_prefixes(model, l, prefixes, seal_budget)?;
    }
    Ok(())
}

impl<S: BlobStoreGet> Session<S> {
    /// Cold source loading admitting an explicit reseal boundary budget (up to
    /// `max_boundaries` concurrently sealed boundaries) with no initial seed.
    pub fn from_snapshot_with_seal_budget(
        snapshot: Arc<ModelSnapshot<S>>,
        source: Source,
        layers: &[Id],
        device: CudaDevice,
        limits: Limits,
        max_boundaries: usize,
    ) -> Result<Self> {
        if max_boundaries == 0 || max_boundaries > limits.capacity {
            return Err("boundary budget must be in 1..=capacity".into());
        }
        source::load(
            snapshot,
            source,
            layers,
            device,
            limits,
            None,
            max_boundaries,
            #[cfg(test)]
            |_, _, _| {},
        )
    }

    /// Cold source loading with a single prepared prefix boundary at `ids.len()`.
    pub fn from_snapshot_seed(
        snapshot: Arc<ModelSnapshot<S>>,
        source: Source,
        layers: &[Id],
        device: CudaDevice,
        limits: Limits,
        ids: &[u32],
    ) -> Result<Self> {
        if ids.is_empty() || ids.len() > limits.capacity {
            return Err("empty/oversized prepared prefix".into());
        }
        Self::from_snapshot_seeds(snapshot, source, layers, device, limits, ids, &[ids.len()])
    }

    /// Cold source loading with multiple strictly-increasing sealed boundaries
    /// inside `ids` (the last boundary must equal `ids.len()`). Only `seals[0]`
    /// KV rows are reserved until the first boundary seals; each subsequent
    /// segment allocates exact delta rows with zero duplicate KV.
    pub fn from_snapshot_seeds(
        snapshot: Arc<ModelSnapshot<S>>,
        source: Source,
        layers: &[Id],
        device: CudaDevice,
        limits: Limits,
        ids: &[u32],
        seals: &[usize],
    ) -> Result<Self> {
        Self::from_snapshot_seeds_with_budget(
            snapshot,
            source,
            layers,
            device,
            limits,
            ids,
            seals,
            seals.len(),
        )
    }

    /// [`Self::from_snapshot_seeds`] admitting an explicit `max_boundaries`
    /// budget (`>= seals.len()`) so later dynamic reseals can add more cover
    /// levels without exceeding startup admission.
    #[allow(clippy::too_many_arguments)]
    pub fn from_snapshot_seeds_with_budget(
        snapshot: Arc<ModelSnapshot<S>>,
        source: Source,
        layers: &[Id],
        device: CudaDevice,
        limits: Limits,
        ids: &[u32],
        seals: &[usize],
        max_boundaries: usize,
    ) -> Result<Self> {
        if ids.is_empty() || ids.len() > limits.capacity || seals.is_empty() {
            return Err("empty/oversized prepared prefix".into());
        }
        source::load(
            snapshot,
            source,
            layers,
            device,
            limits,
            Some((Arc::from(ids), Arc::from([]), seals.to_vec())),
            max_boundaries,
            #[cfg(test)]
            |_, _, _| {},
        )
    }

    pub fn from_snapshot_multimodal_seed(
        snapshot: Arc<ModelSnapshot<S>>,
        source: Source,
        layers: &[Id],
        device: CudaDevice,
        limits: Limits,
        ids: &[u32],
        images: &[RenderedImageSpan],
    ) -> Result<Self> {
        if ids.is_empty() || ids.len() > limits.capacity {
            return Err("empty/oversized prepared prefix".into());
        }
        Self::from_snapshot_multimodal_seeds(
            snapshot,
            source,
            layers,
            device,
            limits,
            ids,
            images,
            &[ids.len()],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_snapshot_multimodal_seeds(
        snapshot: Arc<ModelSnapshot<S>>,
        source: Source,
        layers: &[Id],
        device: CudaDevice,
        limits: Limits,
        ids: &[u32],
        images: &[RenderedImageSpan],
        seals: &[usize],
    ) -> Result<Self> {
        Self::from_snapshot_multimodal_seeds_with_budget(
            snapshot,
            source,
            layers,
            device,
            limits,
            ids,
            images,
            seals,
            seals.len(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_snapshot_multimodal_seeds_with_budget(
        snapshot: Arc<ModelSnapshot<S>>,
        source: Source,
        layers: &[Id],
        device: CudaDevice,
        limits: Limits,
        ids: &[u32],
        images: &[RenderedImageSpan],
        seals: &[usize],
        max_boundaries: usize,
    ) -> Result<Self> {
        if ids.is_empty() || ids.len() > limits.capacity || seals.is_empty() {
            return Err("empty/oversized prepared prefix".into());
        }
        validate_image_spans(ids, images, true)?;
        source::load(
            snapshot,
            source,
            layers,
            device,
            limits,
            Some((Arc::from(ids), Arc::from(images), seals.to_vec())),
            max_boundaries,
            #[cfg(test)]
            |_, _, _| {},
        )
    }

    /// Fresh private Session over an uploaded model admitting up to
    /// `max_boundaries` concurrently sealed boundaries with no initial seed.
    pub fn from_device_model_with_seal_budget(
        model: Arc<DeviceModel<S>>,
        limits: Limits,
        max_boundaries: usize,
    ) -> Result<Self> {
        if max_boundaries == 0 || max_boundaries > limits.capacity {
            return Err("boundary budget must be in 1..=capacity".into());
        }
        Self::from_state(model, limits, None, Vec::new(), Some(max_boundaries))
    }

    pub fn from_device_model_seed(
        model: Arc<DeviceModel<S>>,
        limits: Limits,
        ids: &[u32],
    ) -> Result<Self> {
        if ids.is_empty() || ids.len() > limits.capacity {
            return Err("empty/oversized prepared prefix".into());
        }
        Self::from_device_model_seeds(model, limits, ids, &[ids.len()])
    }

    pub fn from_device_model_seeds(
        model: Arc<DeviceModel<S>>,
        limits: Limits,
        ids: &[u32],
        seals: &[usize],
    ) -> Result<Self> {
        Self::from_device_model_seeds_with_budget(model, limits, ids, seals, seals.len())
    }

    pub fn from_device_model_seeds_with_budget(
        model: Arc<DeviceModel<S>>,
        limits: Limits,
        ids: &[u32],
        seals: &[usize],
        max_boundaries: usize,
    ) -> Result<Self> {
        Self::from_state(
            model,
            limits,
            Some((Arc::from(ids), Arc::from([]), seals.to_vec())),
            Vec::new(),
            Some(max_boundaries),
        )
    }

    pub fn from_device_model_multimodal_seed(
        model: Arc<DeviceModel<S>>,
        limits: Limits,
        ids: &[u32],
        images: &[RenderedImageSpan],
    ) -> Result<Self> {
        if ids.is_empty() || ids.len() > limits.capacity {
            return Err("empty/oversized prepared prefix".into());
        }
        Self::from_device_model_multimodal_seeds(model, limits, ids, images, &[ids.len()])
    }

    pub fn from_device_model_multimodal_seeds(
        model: Arc<DeviceModel<S>>,
        limits: Limits,
        ids: &[u32],
        images: &[RenderedImageSpan],
        seals: &[usize],
    ) -> Result<Self> {
        Self::from_device_model_multimodal_seeds_with_budget(
            model,
            limits,
            ids,
            images,
            seals,
            seals.len(),
        )
    }

    pub fn from_device_model_multimodal_seeds_with_budget(
        model: Arc<DeviceModel<S>>,
        limits: Limits,
        ids: &[u32],
        images: &[RenderedImageSpan],
        seals: &[usize],
        max_boundaries: usize,
    ) -> Result<Self> {
        validate_image_spans(ids, images, true)?;
        Self::from_state(
            model,
            limits,
            Some((Arc::from(ids), Arc::from(images), seals.to_vec())),
            Vec::new(),
            Some(max_boundaries),
        )
    }

    /// Exact same uploaded model/client/device and native execution profile.
    /// Forks use the sealed origin stream, not concurrent kernel scheduling.
    /// Retains one fixed prefix without a reseal budget (`priced_boundaries() == 0`).
    pub fn from_prefix(
        model: Arc<DeviceModel<S>>,
        prefix: Arc<Prefix<S>>,
        limits: Limits,
    ) -> Result<Self> {
        Self::from_state(model, limits, None, vec![prefix], None)
    }

    /// Fork a Session from an ordered stack of nested sealed prefixes on the
    /// exact same uploaded model and origin stream, admitting a reseal budget
    /// equal to `prefixes.len()` so partial edits can restore the deepest
    /// matching retained boundary and reseal forward in place.
    pub fn from_prefixes(
        model: Arc<DeviceModel<S>>,
        prefixes: &[Arc<Prefix<S>>],
        limits: Limits,
    ) -> Result<Self> {
        Self::from_prefixes_with_budget(model, prefixes, limits, prefixes.len())
    }

    /// [`Self::from_prefixes`] admitting an explicit `max_boundaries` reseal
    /// budget (`prefixes.len()..=limits.capacity`). Validates non-empty slice,
    /// exact model/stream ownership, strictly ascending token prefixes,
    /// monotonic `KvPrefix` segment ancestry, and consistent image spans before
    /// allocating any device memory.
    pub fn from_prefixes_with_budget(
        model: Arc<DeviceModel<S>>,
        prefixes: &[Arc<Prefix<S>>],
        limits: Limits,
        max_boundaries: usize,
    ) -> Result<Self> {
        if prefixes.is_empty() {
            return Err("forked session requires at least one saved prefix".into());
        }
        Self::from_state(model, limits, None, prefixes.to_vec(), Some(max_boundaries))
    }

    pub fn saved_prefix(&self) -> Option<&Arc<Prefix<S>>> {
        self.saved_prefixes().last()
    }

    pub fn saved_prefixes(&self) -> &[Arc<Prefix<S>>] {
        if self.status() == Status::Ready && self.publishing.is_none() {
            &self.prefixes
        } else {
            &[]
        }
    }

    pub fn priced_boundaries(&self) -> usize {
        self.priced_boundaries
    }

    pub fn prefix_ownership(&self) -> Result<PrefixOwnership> {
        let row = kv_row_bytes(&self.model.config)?;
        let one_mamba = mamba_bytes(&self.model.config)?;
        let one_logits = logits_bytes(&self.model.config)?;
        let boundary_count = self.prefixes.len();
        let prefix_tokens = self.prefixes.last().map_or(0, |p| p.ids.len());
        let mut result = PrefixOwnership {
            boundary_count,
            prefix_tokens,
            shared_kv_bytes: prefix_tokens.checked_mul(row).ok_or("prefix KV overflow")?,
            private_kv_bytes: 0,
            shared_mamba_bytes: boundary_count
                .checked_mul(one_mamba)
                .ok_or("prefix Mamba overflow")?,
            private_mamba_bytes: 0,
            shared_logits_bytes: boundary_count
                .checked_mul(one_logits)
                .ok_or("prefix logits overflow")?,
        };
        let c = mamba_config(&self.model.config).extents(1, 1)?;
        let state_bytes = add(bytes(&[c.conv], 2)?, bytes(&[c.recurrent], 4)?)?;
        for (index, layer) in self.layers.iter().enumerate() {
            match &layer.mixer {
                Mixer::Attention(a) => {
                    result.private_kv_bytes = add(result.private_kv_bytes, a.private_kv_bytes())?
                }
                Mixer::Mamba(m) => {
                    if let Some(state) = &m.committed {
                        let shared = self.prefixes.iter().any(|p| {
                            p.mamba(index)
                                .is_some_and(|boundary| Arc::ptr_eq(state, &boundary))
                        });
                        if !shared {
                            result.private_mamba_bytes =
                                add(result.private_mamba_bytes, state_bytes)?;
                        }
                    }
                }
                Mixer::Moe(_) => {}
            }
        }
        Ok(result)
    }

    pub(super) fn observe_prefix(&self, outcome: &'static str, reused: usize) {
        if let Ok(bytes) = self.prefix_ownership() {
            // No IDs, prompt text or hashes. The fields describe only this
            // completed transition, not allocator reservation/physical fit.
            let _observation = tracing::info_span!(target: "mary.nemotron.progress", "native_prefix",
                outcome, reused_prefix_tokens = reused, saved_prefix_tokens = bytes.prefix_tokens,
                boundary_count = bytes.boundary_count,
                shared_kv_bytes = bytes.shared_kv_bytes, private_kv_bytes = bytes.private_kv_bytes,
                shared_mamba_bytes = bytes.shared_mamba_bytes, private_mamba_bytes = bytes.private_mamba_bytes,
                shared_logits_bytes = bytes.shared_logits_bytes,
                session_ready = self.status() == Status::Ready).entered();
        }
    }

    // generation is a sibling of session; pub(super) here only reaches session.
    pub(in crate::models::nemotron_h) fn observe_reuse(&self) {
        if self.status() == Status::Ready {
            let outcome = if !self.prefixes.is_empty() {
                "continued"
            } else if self.seed.is_some() {
                "seed_pending"
            } else {
                "no_saved_prefix"
            };
            self.observe_prefix(outcome, self.prefixes.last().map_or(0, |p| p.ids.len()));
        }
    }

    pub(super) fn publish_seed_if_complete(&mut self) -> Result<()> {
        let Some(&target) = self.pending_seals.first() else {
            return Ok(());
        };
        if self.committed.len() != target {
            return Ok(());
        }
        let seed = self
            .seed
            .clone()
            .ok_or("pending seal missing prepared prefix tokens")?;
        if seed.len() < target || self.committed.as_slice() != &seed[..target] {
            return Err("committed tokens differ from prepared prefix boundary".into());
        }
        self.stream.executes(|| {
            if self.status() != Status::Ready
                || self.span_pending.is_some()
                || !self.pending.is_empty()
            {
                return Err("prefix publication needs a completed hybrid boundary".into());
            }
            if self.logits.len() != self.model.config.vocab_size {
                return Err("prefix publication requires next logits at seal boundary".into());
            }
            self.check_boundary(target)?;
            self.status = Status::Poisoned;
            #[cfg(test)]
            if self.fault == Some(Fault::PrefixUpload) {
                tests::enqueue_rejected_upload(
                    &self.model.device,
                    self.model.embedding.handle.clone(),
                );
            }
            self.fence()?; // origin error/completion before ANY shareable owner
            let layers = self
                .layers
                .iter()
                .map(|layer| {
                    Ok(match &layer.mixer {
                        Mixer::Mamba(m) => {
                            Boundary::Mamba(m.committed.clone().ok_or("missing Mamba boundary")?)
                        }
                        Mixer::Attention(a) => Boundary::Attention(a.seal_kv()?),
                        Mixer::Moe(_) => Boundary::Stateless,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let expected_images: Vec<RenderedImageSpan> = self
                .seed_images
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .copied()
                .filter(|span| span.start < target)
                .collect();
            if expected_images.iter().any(|span| {
                span.start
                    .checked_add(span.len)
                    .is_none_or(|end| end > target)
            }) || self.committed_images.as_slice() != expected_images.as_slice()
            {
                return Err("committed image spans differ from prepared prefix".into());
            }
            let prefix = Arc::new(Prefix {
                model: self.model.clone(),
                stream: self.stream,
                ids: Arc::from(&seed[..target]),
                images: Arc::from(self.committed_images.as_slice()),
                logits: Arc::from(self.logits.as_slice()),
                layers,
            });
            // Retain sealed inputs even if private suffix allocation fails or
            // unwinds. saved_prefixes cannot expose an incomplete transition.
            self.publishing = Some(prefix.clone());
            let next_capacity = self
                .pending_seals
                .get(1)
                .copied()
                .unwrap_or(self.limits.capacity);
            let next_limits = attention_limits(
                &self.model.config,
                Limits {
                    capacity: next_capacity,
                    ..self.limits
                },
            );
            for (index, layer) in self.layers.iter_mut().enumerate() {
                if let Mixer::Attention(a) = &mut layer.mixer {
                    *a = attention::Attention::from_prefix(
                        a.weights.clone(),
                        prefix.attention(index)?,
                        next_limits,
                    )?;
                }
            }
            self.fence()?;
            self.prefixes.push(prefix);
            self.publishing = None;
            self.pending_seals.remove(0);
            if self.pending_seals.is_empty() {
                self.seed = None;
                self.seed_images = None;
            }
            self.status = Status::Ready;
            self.observe_prefix("published", 0);
            Ok(())
        })
    }

    /// Restore the deepest saved boundary, never an inferred shorter prefix.
    /// Failure leaves the private owner poisoned and all uncertain operands
    /// retained. A fatal shared CUDA-context failure is not recovered here.
    pub fn restore_prefix(&mut self) -> Result<()> {
        if self.publishing.is_some() || self.prefixes.is_empty() {
            return Err("no successfully published prefix".into());
        }
        let index = self.prefixes.len() - 1;
        self.restore_prefix_at(index)
    }

    /// Restore saved boundary `index`, dropping any deeper saved boundaries
    /// while keeping segments `0..=index` untouched.
    pub fn restore_prefix_at(&mut self, index: usize) -> Result<()> {
        self.restore_prefix_at_with_seals(index, None)
    }

    fn restore_prefix_at_with_seals(
        &mut self,
        index: usize,
        forward_seed: Option<(Arc<[u32]>, Arc<[RenderedImageSpan]>, Vec<usize>)>,
    ) -> Result<()> {
        self.model.health.check()?;
        if self.publishing.is_some() {
            return Err("no successfully published prefix".into());
        }
        let prefix = self
            .prefixes
            .get(index)
            .cloned()
            .ok_or("saved prefix index out of bounds")?;
        let next_capacity = forward_seed
            .as_ref()
            .map_or(self.limits.capacity, |(_, _, seals)| seals[0]);
        let next_limits = attention_limits(
            &self.model.config,
            Limits {
                capacity: next_capacity,
                ..self.limits
            },
        );
        self.stream.executes(|| {
            self.invalidate();
            let mut errors = Vec::new();
            if let Err(e) = self.fence() {
                errors.push(e);
            }
            #[cfg(test)]
            if let Err(e) = inject(self.fault, Fault::Reset) {
                errors.push(e);
            }
            for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
                let result = match &mut layer.mixer {
                    Mixer::Attention(a) => match prefix.attention(layer_idx) {
                        Ok(kv) => a.restore_to_prefix(kv, next_limits),
                        Err(e) => Err(e),
                    },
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
            self.fence()?;
            for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
                if let Mixer::Mamba(m) = &mut layer.mixer {
                    m.committed = prefix.mamba(layer_idx);
                    m.staged = None;
                }
            }
            self.prefixes.truncate(index + 1);
            self.publishing = None;
            let (seed, seed_images, pending_seals) = match forward_seed {
                Some((ids, imgs, seals)) => (Some(ids), Some(imgs), seals),
                None => (None, None, Vec::new()),
            };
            self.seed = seed;
            self.seed_images = seed_images;
            self.pending_seals = pending_seals;
            self.pending.clear();
            self.span_pending = None;
            self.committed = prefix.ids.to_vec();
            self.committed_images = prefix.images.to_vec();
            self.logits = prefix.logits.to_vec();
            self.status = Status::Ready;
            self.observe_prefix("restored", prefix.ids.len());
            Ok(())
        })
    }

    fn admit_reseal(
        &self,
        prompt: usize,
        restored_tokens: usize,
        forward: &[usize],
        images: &[RenderedImageSpan],
    ) -> bool {
        if !self.reseedable || forward.is_empty() {
            return false;
        }
        if forward.iter().any(|&s| !images_clean_at(images, s)) {
            return false;
        }
        let (kept_boundaries, existing_segments) = if restored_tokens == 0 {
            (0usize, Vec::new())
        } else {
            let Some((idx, prefix)) = self
                .prefixes
                .iter()
                .enumerate()
                .find(|(_, p)| p.ids.len() == restored_tokens)
            else {
                return false;
            };
            (idx + 1, prefix.segment_lengths())
        };
        let Some(total_boundaries) = kept_boundaries.checked_add(forward.len()) else {
            return false;
        };
        if total_boundaries > self.priced_boundaries {
            return false;
        }
        admit_forward_seals(
            &self.model.config,
            self.limits,
            prompt,
            restored_tokens,
            &existing_segments,
            forward,
        )
        .is_ok()
    }

    /// Complete caller-side prompt validation precedes reset/restore. Restores
    /// the deepest matching text-only saved prefix; a mismatch (or saved
    /// prefixes containing images) gets full-C empty backing.
    pub fn reset_for_prompt(&mut self, ids: &[u32]) -> Result<()> {
        self.reset_for_prompt_sealed(ids, &[]).map(|_| ())
    }

    /// [`Self::reset_for_prompt`] with ordered offered `seals`: token boundaries
    /// inside `ids` that the caller wants sealed as nested prefix checkpoints.
    ///
    /// Restores the deepest text-only saved boundary that is an exact token
    /// prefix of `ids`, drops any deeper invalidated boundaries while keeping
    /// earlier KV segments untouched, and schedules forward sealing for offered
    /// boundaries strictly greater than the restored position when `reseedable`
    /// and admitted within `self.limits` and `self.priced_boundaries`.
    /// Otherwise clears and, when admitted, schedules sealing for `seals`. All
    /// validation and admission precede any mutation.
    pub fn reset_for_prompt_sealed(&mut self, ids: &[u32], seals: &[usize]) -> Result<PromptReset> {
        self.model.health.check()?;
        if ids.is_empty()
            || ids.len() > self.capacity()
            || ids.iter().any(|&id| id as usize >= self.vocab_size())
        {
            return Err("invalid prompt before prefix reset".into());
        }
        let eligible: Vec<(usize, &[u32])> = self
            .prefixes
            .iter()
            .enumerate()
            .filter(|(_, p)| p.images.is_empty())
            .map(|(i, p)| (i, p.ids.as_ref()))
            .collect();
        let saved_slices: Vec<&[u32]> = eligible.iter().map(|(_, ids)| *ids).collect();
        let plan = reseal_plan(
            &saved_slices,
            self.publishing.is_some(),
            self.reseedable,
            ids,
            seals,
            |prompt, restored_tokens, forward| {
                self.admit_reseal(prompt, restored_tokens, forward, &[])
            },
        );
        match &plan {
            PromptReset::Restored { tokens, seals } => {
                let &(idx, _) = eligible
                    .iter()
                    .find(|(_, p_ids)| p_ids.len() == *tokens)
                    .expect("restored boundary came from eligible prefixes");
                let forward_seed = (!seals.is_empty()).then(|| {
                    let last = *seals.last().unwrap();
                    (Arc::from(&ids[..last]), Arc::from([]), seals.clone())
                });
                self.restore_prefix_at_with_seals(idx, forward_seed)?;
            }
            PromptReset::Resealed { seals } => {
                let first = seals[0];
                let last = *seals.last().unwrap();
                self.stream.executes(|| self.reset_on_stream(first))?;
                self.seed = Some(Arc::from(&ids[..last]));
                self.seed_images = Some(Arc::from([]));
                self.pending_seals = seals.clone();
                self.observe_prefix("resealed", 0);
            }
            PromptReset::Cleared => {
                let reason = if !self.prefixes.is_empty()
                    || self.seed.is_some()
                    || self.publishing.is_some()
                {
                    "token_mismatch"
                } else {
                    "no_saved_prefix"
                };
                self.reset()?;
                self.observe_prefix(reason, 0);
            }
        }
        Ok(plan)
    }

    /// Multimodal counterpart to [`Self::reset_for_prompt`]: restores the
    /// deepest saved prefix whose tokens AND image spans (`start`, `len`,
    /// `digest`) match `ids`/`images`; otherwise resets to empty.
    pub fn reset_for_multimodal_prompt(
        &mut self,
        ids: &[u32],
        images: &[RenderedImageSpan],
    ) -> Result<()> {
        self.reset_for_multimodal_prompt_sealed(ids, images, &[])
            .map(|_| ())
    }

    /// Multimodal counterpart to [`Self::reset_for_prompt_sealed`]: restores the
    /// deepest matching token-and-image boundary first, then schedules forward
    /// sealing for valid non-straddling boundaries strictly past it (or full
    /// reseal from 0 on miss) when admitted within `self.limits` and
    /// `self.priced_boundaries`.
    pub fn reset_for_multimodal_prompt_sealed(
        &mut self,
        ids: &[u32],
        images: &[RenderedImageSpan],
        seals: &[usize],
    ) -> Result<PromptReset> {
        self.model.health.check()?;
        if ids.is_empty()
            || ids.len() > self.capacity()
            || ids.iter().any(|&id| id as usize >= self.vocab_size())
        {
            return Err("invalid prompt before prefix reset".into());
        }
        validate_image_spans(ids, images, true)?;
        let eligible: Vec<(usize, &[u32])> = self
            .prefixes
            .iter()
            .enumerate()
            .filter(|(_, p)| image_spans_match_prefix(images, p.ids.len(), &p.images))
            .map(|(i, p)| (i, p.ids.as_ref()))
            .collect();
        let saved_slices: Vec<&[u32]> = eligible.iter().map(|(_, ids)| *ids).collect();
        let plan = reseal_plan(
            &saved_slices,
            self.publishing.is_some(),
            self.reseedable,
            ids,
            seals,
            |prompt, restored_tokens, forward| {
                self.admit_reseal(prompt, restored_tokens, forward, images)
            },
        );
        match &plan {
            PromptReset::Restored { tokens, seals } => {
                let &(idx, _) = eligible
                    .iter()
                    .find(|(_, p_ids)| p_ids.len() == *tokens)
                    .expect("restored boundary came from eligible prefixes");
                let forward_seed = (!seals.is_empty()).then(|| {
                    let last = *seals.last().unwrap();
                    let seal_images: Vec<RenderedImageSpan> = images
                        .iter()
                        .copied()
                        .filter(|span| span.start < last)
                        .collect();
                    (
                        Arc::from(&ids[..last]),
                        Arc::from(seal_images),
                        seals.clone(),
                    )
                });
                self.restore_prefix_at_with_seals(idx, forward_seed)?;
            }
            PromptReset::Resealed { seals } => {
                let first = seals[0];
                let last = *seals.last().unwrap();
                let seal_images: Vec<RenderedImageSpan> = images
                    .iter()
                    .copied()
                    .filter(|span| span.start < last)
                    .collect();
                self.stream.executes(|| self.reset_on_stream(first))?;
                self.seed = Some(Arc::from(&ids[..last]));
                self.seed_images = Some(Arc::from(seal_images));
                self.pending_seals = seals.clone();
                self.observe_prefix("resealed", 0);
            }
            PromptReset::Cleared => {
                let reason = if !self.prefixes.is_empty()
                    || self.seed.is_some()
                    || self.publishing.is_some()
                {
                    "token_mismatch"
                } else {
                    "no_saved_prefix"
                };
                self.reset()?;
                self.observe_prefix(reason, 0);
            }
        }
        Ok(plan)
    }
}

/// What [`Session::reset_for_prompt_sealed`] did, in tokens of the prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptReset {
    /// The deepest matching saved prefix was restored at `tokens`; any forward
    /// boundaries in `seals` (strictly `> tokens`) are installed as pending
    /// seals for the next prefill.
    Restored { tokens: usize, seals: Vec<usize> },
    /// Cleared, with `seals` installed as the ordered pending boundaries the
    /// next prefill will publish.
    Resealed { seals: Vec<usize> },
    /// Cleared with no pending seals: nothing is saved until a later reseal.
    Cleared,
}

fn valid_offered_seals(seals: &[usize], prompt_len: usize) -> bool {
    let mut prev = 0usize;
    for &s in seals {
        if s <= prev || s > prompt_len {
            return false;
        }
        prev = s;
    }
    true
}

/// The decision alone, host-visible so it can be tested without a device.
///
/// Restores the deepest saved prefix in `saved` that is an exact token prefix
/// of `ids` (unless `seed_pending` marks an incomplete publication). When
/// restored, any strictly-deeper boundaries from a well-formed `seals` slice
/// are scheduled for forward sealing iff `reseedable` and `admitted(prompt,
/// restored_tokens, forward)` accepts them. On a miss, reseals at `seals` iff
/// `reseedable`, `seals` is non-empty and strictly increasing within
/// `1..=ids.len()`, and `admitted(prompt, 0, seals)` accepts them; otherwise
/// clears.
pub fn reseal_plan(
    saved: &[&[u32]],
    seed_pending: bool,
    reseedable: bool,
    ids: &[u32],
    seals: &[usize],
    admitted: impl FnOnce(usize, usize, &[usize]) -> bool,
) -> PromptReset {
    let valid_seals = valid_offered_seals(seals, ids.len());
    let restored = (!seed_pending)
        .then(|| {
            saved
                .iter()
                .copied()
                .filter(|prefix| !prefix.is_empty() && ids.starts_with(prefix))
                .max_by_key(|prefix| prefix.len())
        })
        .flatten();
    if let Some(best) = restored {
        let tokens = best.len();
        let forward: Vec<usize> = if reseedable && valid_seals {
            seals.iter().copied().filter(|&s| s > tokens).collect()
        } else {
            Vec::new()
        };
        let seals = if !forward.is_empty() && admitted(ids.len(), tokens, &forward) {
            forward
        } else {
            Vec::new()
        };
        return PromptReset::Restored { tokens, seals };
    }
    if reseedable && valid_seals && !seals.is_empty() && admitted(ids.len(), 0, seals) {
        PromptReset::Resealed {
            seals: seals.to_vec(),
        }
    } else {
        PromptReset::Cleared
    }
}
