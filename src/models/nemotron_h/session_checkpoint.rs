//! Portable values at the existing completed common-memory prefix boundary.
//! This is neither a pile schema nor a second transport. Typed payload handles
//! and inspectable metadata are the future collection adapter's ordinary facts.
//! Keep them under the source's private access/custody policy, including handles.
use super::prefix::Boundary;
use super::*;
use crate::leaf;
use triblespace::core::blob::{
    encodings::tensor::{
        elements::{BF16, F32, NVFP4},
        Tensor, TensorElement, TensorView,
    },
    Blob,
};
use triblespace::core::inline::{encodings::hash::Handle as BlobHandle, Inline};

/// The state interpretation implemented here, not a general cross-device
/// numerical-equivalence promise. Caller policy must approve the producer's
/// arithmetic/kernel profile for the destination execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixExecution {
    /// B1, NVFP4 KV, F32 Mamba state, and the one attention algorithm,
    /// [`attention::EXECUTION`]. A manifest records both; state recorded under
    /// any other attention name, every retired profile included, is refused.
    NativeB1Nvfp4KvF32Mamba,
}

/// Exact loader selections, not an authenticated portable operand fingerprint.
/// DeviceModel retains a frozen ModelSnapshot; it does not retain a portable
/// descriptor of every uploaded expert. IDs are opaque lookup keys.
#[derive(Clone)]
pub struct PrefixProvenance {
    pub source: Source,
    pub config: TextConfig,
    pub layers: Vec<Id>,
    pub execution: PrefixExecution,
}

#[derive(Clone)]
pub struct KvChunk {
    pub start: usize,
    pub rows: usize,
    /// Contiguous logical [rows, KV heads=2, head dimension=128] as NVFP4: the
    /// cache's own E2M1 code bytes (low nibble first), its E4M3 block scales
    /// (one per 16 features), and a global scale of exactly 1.0, which this
    /// cache never applies and restore requires.
    pub keys: Inline<BlobHandle<Tensor<NVFP4, 3>>>,
    pub values: Inline<BlobHandle<Tensor<NVFP4, 3>>>,
}

#[derive(Clone)]
pub enum PrefixLayer {
    Attention(Vec<KvChunk>),
    Mamba {
        position: usize,
        /// [1, conv_channels, conv_kernel], oldest sample first.
        conv: Inline<BlobHandle<Tensor<BF16, 3>>>,
        /// [1, heads, head_dim, state_dim], F32, without conversion to BF16.
        recurrent: Inline<BlobHandle<Tensor<F32, 4>>>,
    },
    Stateless,
}

/// One selected checkpoint's essential values, not a catalogue of checkpoints.
/// Payloads remain in the caller's store; no whole-KV host assembly is required.
/// Public fields permit construction from typed pile queries. A malformed or
/// incomplete selection is rejected by validate/restore, not made Ready.
#[derive(Clone)]
pub struct PrefixCheckpoint {
    pub provenance: PrefixProvenance,
    pub position: usize,
    pub tokens: Arc<[u32]>,
    pub last_logits: Inline<BlobHandle<Tensor<F32, 1>>>,
    pub layers: Vec<PrefixLayer>,
}

/// One ordered boundary inside a multi-boundary [`PrefixStackCheckpoint`].
///
/// Attention layers hold ONLY the segment-aligned KV chunks covering the delta
/// range `[prev_position, position)` added by this boundary (`[0, position)` for
/// boundary 0), so each KV segment blob is stored once and uploaded to the GPU
/// once across the entire stack.
#[derive(Clone)]
pub struct PrefixStackBoundary {
    pub position: usize,
    pub last_logits: Inline<BlobHandle<Tensor<F32, 1>>>,
    pub layers: Vec<PrefixLayer>,
}

/// One selected multi-boundary prefix stack's essential values, not a catalogue.
///
/// Boundaries have strictly ascending token positions
/// `0 < s_0 < s_1 < ... < s_{k-1} == tokens.len()`, with each boundary `i`
/// holding its Mamba state, logits, and ONLY the new KV segment `[s_{i-1}, s_i)`.
/// `seal_boundary_budget` preserves the session's reseal boundary budget
/// (`boundaries.len()..=capacity`).
#[derive(Clone)]
pub struct PrefixStackCheckpoint {
    pub provenance: PrefixProvenance,
    pub seal_boundary_budget: usize,
    pub tokens: Arc<[u32]>,
    pub boundaries: Vec<PrefixStackBoundary>,
}

/// Restored multi-boundary prefix stack bound to one uploaded [`DeviceModel<S>`],
/// ready for [`Session::from_prefixes`] or [`Session::from_prefixes_with_budget`].
/// Nested boundaries share every earlier `Arc<KvSegment>` on the GPU with zero
/// duplicate KV bytes.
pub struct RestoredPrefixStack<S> {
    prefixes: Vec<Arc<Prefix<S>>>,
    seal_boundary_budget: usize,
}

impl<S> RestoredPrefixStack<S> {
    pub fn prefixes(&self) -> &[Arc<Prefix<S>>] {
        &self.prefixes
    }

    pub fn into_prefixes(self) -> Vec<Arc<Prefix<S>>> {
        self.prefixes
    }

    pub fn seal_boundary_budget(&self) -> usize {
        self.seal_boundary_budget
    }

    pub fn deepest(&self) -> &Arc<Prefix<S>> {
        self.prefixes
            .last()
            .expect("restored prefix stack is non-empty")
    }
}

fn put<T: TensorElement, const R: usize, B: BlobStorePut>(
    store: &mut B,
    dims: [usize; R],
    payload: anybytes::Bytes,
) -> Result<Inline<BlobHandle<Tensor<T, R>>>> {
    let elements = dims
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or("checkpoint extent overflow")?;
    let expected = T::payload_len(elements).ok_or("checkpoint extent overflow")?;
    if payload.len() != expected {
        return Err("checkpoint payload extent differs".into());
    }
    let blob =
        leaf::leaf_blob::<T, R>(dims.map(|n| n as u64), payload).map_err(|e| e.to_string())?;
    store.put(blob).map_err(|e| format!("checkpoint put: {e}"))
}

/// One KV chunk's NVFP4 payload as the cache's two planes: the code bytes
/// and the scale bytes. Refuses a global scale other than exactly 1.0 (the
/// device rows carry none) and an E4M3 NaN scale (the quantizer never writes
/// one); the codes are finite by construction.
fn kv_planes(view: &TensorView, rows: usize) -> Result<(&[u8], &[u8])> {
    let payload = view.payload();
    let (codes, rest) = payload.split_at(rows * attention::CODE_ROW_BYTES);
    let (scales, global) = rest.split_at(rows * attention::SCALE_ROW_BYTES);
    if global != 1.0f32.to_le_bytes() {
        return Err("checkpoint KV global scale is not 1.0".into());
    }
    if scales.iter().any(|b| b & 0x7f == 0x7f) {
        return Err("checkpoint KV NaN block scale".into());
    }
    Ok((codes, scales))
}

/// The shared typed decoder validates all extent arithmetic before exposing
/// its owning view. This layer checks only the model's expected geometry.
fn read<T: TensorElement, const R: usize, B: BlobStoreGet>(
    store: &B,
    handle: Inline<BlobHandle<Tensor<T, R>>>,
    dims: [usize; R],
) -> Result<TensorView> {
    let blob: Blob<Tensor<T, R>> = store
        .get(handle)
        .map_err(|e| format!("checkpoint get: {e}"))?;
    let view = leaf::read_leaf(blob).map_err(|e| e.to_string())?;
    if view.dims() != dims.map(|d| d as u64).as_slice() {
        return Err("checkpoint typed shape differs".into());
    }
    Ok(view)
}

fn validate_layer_range<B: BlobStoreGet>(
    store: &B,
    config: &TextConfig,
    layers: &[PrefixLayer],
    range_start: usize,
    position: usize,
) -> Result<()> {
    if layers.len() != config.layers_block_type.len() {
        return Err("checkpoint layer count differs".into());
    }
    for (kind, layer) in config.layers_block_type.iter().zip(layers) {
        match (kind, layer) {
            (LayerKind::Attention, PrefixLayer::Attention(chunks)) => {
                let mut next = range_start;
                for chunk in chunks {
                    let end = chunk
                        .start
                        .checked_add(chunk.rows)
                        .ok_or("checkpoint KV range overflow")?;
                    if chunk.rows == 0 || chunk.start != next || end > position {
                        return Err("checkpoint KV has gap/overlap/empty/outside range".into());
                    }
                    let shape = [chunk.rows, attention::KV_HEADS, attention::HEAD_DIM];
                    for handle in [chunk.keys, chunk.values] {
                        kv_planes(&read::<NVFP4, 3, _>(store, handle, shape)?, chunk.rows)?;
                    }
                    next = end;
                }
                if next != position {
                    return Err("incomplete checkpoint KV prefix".into());
                }
            }
            (
                LayerKind::Mamba,
                PrefixLayer::Mamba {
                    position: mamba_pos,
                    conv,
                    recurrent,
                },
            ) => {
                if *mamba_pos != position {
                    return Err("checkpoint Mamba boundary differs".into());
                }
                let m = mamba_config(config);
                read::<BF16, 3, _>(store, *conv, [1, m.layout()?.conv_channels, m.conv_kernel])?;
                read::<F32, 4, _>(store, *recurrent, [1, m.heads, m.head_dim, m.state_dim])?;
            }
            (LayerKind::Moe, PrefixLayer::Stateless) => {}
            _ => return Err("checkpoint layer kind differs".into()),
        }
    }
    Ok(())
}

fn validate_logits<B: BlobStoreGet>(
    store: &B,
    handle: Inline<BlobHandle<Tensor<F32, 1>>>,
    vocab_size: usize,
) -> Result<()> {
    let logits = read::<F32, 1, _>(store, handle, [vocab_size])?;
    if logits
        .payload()
        .chunks_exact(4)
        .any(|v| !f32::from_le_bytes(v.try_into().unwrap()).is_finite())
    {
        return Err("nonfinite checkpoint last logits".into());
    }
    Ok(())
}

impl PrefixCheckpoint {
    /// CPU-only structural and complete typed-payload validation. This does NOT
    /// verify operand equivalence, authority, durability or device readiness.
    /// The exact token slice is the caller's selected common prefix, not the
    /// full divergent prompt. A later Mamba boundary cannot serve a shorter one.
    pub fn validate<B: BlobStoreGet>(
        &self,
        store: &B,
        config: &TextConfig,
        layer_ids: &[Id],
        limits: Limits,
        expected_tokens: &[u32],
    ) -> Result<()> {
        validate_config(config, limits)?;
        resident_ownership(config, limits)?;
        prefix::validate_seed_boundaries(config, limits, &self.tokens, &[], &[self.tokens.len()])?;
        if self.position != self.tokens.len() || self.tokens.as_ref() != expected_tokens {
            return Err("checkpoint token sequence or absolute position differs".into());
        }
        if self.provenance.config != *config
            || self.provenance.layers != layer_ids
            || self.layers.len() != config.layers_block_type.len()
            || layer_ids.len() != self.layers.len()
            || self.provenance.execution != PrefixExecution::NativeB1Nvfp4KvF32Mamba
        {
            return Err("checkpoint config/layer order/execution contract differs".into());
        }
        validate_layer_range(store, config, &self.layers, 0, self.position)?;
        validate_logits(store, self.last_logits, config.vocab_size)?;
        Ok(())
    }
}

impl PrefixStackCheckpoint {
    /// CPU-only structural and complete typed-payload validation of every
    /// boundary, its delta KV segment `[prev_position, position)`, Mamba state,
    /// logits, monotonic boundary positions, and `seal_boundary_budget`.
    pub fn validate<B: BlobStoreGet>(
        &self,
        store: &B,
        config: &TextConfig,
        layer_ids: &[Id],
        limits: Limits,
        expected_tokens: &[u32],
    ) -> Result<()> {
        validate_config(config, limits)?;
        resident_ownership(config, limits)?;
        if self.boundaries.is_empty() {
            return Err("checkpoint stack requires at least one boundary".into());
        }
        if self.seal_boundary_budget < self.boundaries.len()
            || self.seal_boundary_budget > limits.capacity
        {
            return Err(
                "checkpoint stack boundary budget must be in boundaries.len()..=capacity".into(),
            );
        }
        let seals: Vec<usize> = self.boundaries.iter().map(|b| b.position).collect();
        prefix::validate_seed_boundaries(config, limits, &self.tokens, &[], &seals)?;
        if self.tokens.as_ref() != expected_tokens {
            return Err("checkpoint stack token sequence differs".into());
        }
        if self.provenance.config != *config
            || self.provenance.layers != layer_ids
            || layer_ids.len() != config.layers_block_type.len()
            || self.provenance.execution != PrefixExecution::NativeB1Nvfp4KvF32Mamba
        {
            return Err("checkpoint config/layer order/execution contract differs".into());
        }
        let mut prev_pos = 0usize;
        for boundary in &self.boundaries {
            validate_layer_range(store, config, &boundary.layers, prev_pos, boundary.position)?;
            validate_logits(store, boundary.last_logits, config.vocab_size)?;
            prev_pos = boundary.position;
        }
        Ok(())
    }

    /// Materialize a single-boundary [`PrefixCheckpoint`] view at `index` by
    /// concatenating the cumulative KV chunk handles from `0..=index` without
    /// duplicating any blob bytes.
    pub fn boundary_checkpoint(&self, index: usize) -> Result<PrefixCheckpoint> {
        let target = self
            .boundaries
            .get(index)
            .ok_or("checkpoint stack boundary index out of bounds")?;
        if target.position > self.tokens.len() {
            return Err("checkpoint stack boundary exceeds token length".into());
        }
        let layer_count = target.layers.len();
        let mut layers = Vec::with_capacity(layer_count);
        for layer_idx in 0..layer_count {
            match &target.layers[layer_idx] {
                PrefixLayer::Attention(_) => {
                    let mut cumulative = Vec::new();
                    for boundary in &self.boundaries[..=index] {
                        match boundary.layers.get(layer_idx) {
                            Some(PrefixLayer::Attention(chunks)) => {
                                cumulative.extend(chunks.iter().cloned());
                            }
                            _ => return Err("checkpoint stack boundary layer kind differs".into()),
                        }
                    }
                    layers.push(PrefixLayer::Attention(cumulative));
                }
                PrefixLayer::Mamba {
                    position,
                    conv,
                    recurrent,
                } => layers.push(PrefixLayer::Mamba {
                    position: *position,
                    conv: *conv,
                    recurrent: *recurrent,
                }),
                PrefixLayer::Stateless => layers.push(PrefixLayer::Stateless),
            }
        }
        Ok(PrefixCheckpoint {
            provenance: self.provenance.clone(),
            position: target.position,
            tokens: Arc::from(&self.tokens[..target.position]),
            last_logits: target.last_logits,
            layers,
        })
    }

    /// Restore this multi-boundary prefix stack directly onto an uploaded
    /// [`DeviceModel<S>`], uploading each unique KV segment to the GPU ONCE and
    /// building the shared cumulative `Vec<Arc<Prefix<S>>>` stack with zero
    /// duplicate GPU KV bytes and preserved `seal_boundary_budget`.
    ///
    /// Policy, config/position, physical fit and every payload are checked
    /// before any GPU allocation. The returned [`RestoredPrefixStack<S>`] can
    /// be passed directly to [`Session::from_prefixes`] or
    /// [`Session::from_prefixes_with_budget`] for one or multiple forked
    /// sessions sharing the exact same GPU KV segments.
    pub fn restore<S, B: BlobStoreGet>(
        &self,
        model: Arc<DeviceModel<S>>,
        store: &B,
        limits: Limits,
        expected_tokens: &[u32],
        caller_policy: impl FnOnce(&PrefixProvenance, &DeviceModel<S>) -> Result<()>,
    ) -> Result<RestoredPrefixStack<S>> {
        self.restore_inner(
            model,
            store,
            limits,
            expected_tokens,
            caller_policy,
            #[cfg(test)]
            |_, _| {},
        )
    }

    fn restore_inner<S, B: BlobStoreGet>(
        &self,
        model: Arc<DeviceModel<S>>,
        store: &B,
        limits: Limits,
        expected_tokens: &[u32],
        caller_policy: impl FnOnce(&PrefixProvenance, &DeviceModel<S>) -> Result<()>,
        #[cfg(test)] before_fence: impl FnOnce(&DeviceModel<S>, &[Arc<Prefix<S>>]),
    ) -> Result<RestoredPrefixStack<S>> {
        model.health.check()?;
        caller_policy(&self.provenance, &model)?;
        self.validate(
            store,
            &model.config,
            &model.layer_ids().collect::<Vec<_>>(),
            limits,
            expected_tokens,
        )?;
        let kv_bytes = self
            .tokens
            .len()
            .checked_mul(prefix::kv_row_bytes(&model.config)?)
            .ok_or("checkpoint stack KV byte overflow")?;
        let boundaries_bytes = self
            .boundaries
            .len()
            .checked_mul(prefix::boundary_bytes(&model.config)?)
            .ok_or("checkpoint stack boundary byte overflow")?;
        let required = add(kv_bytes, boundaries_bytes)?;
        source::fits(required, source::allocatable_bytes(&model.device)?)?;

        let stream = StreamId::current();
        stream.executes(|| {
            fence(&model.client)?;
            let mut running_kv: Vec<Option<Arc<attention::KvPrefix>>> =
                vec![None; model.layers.len()];
            let mut prefixes: Vec<Arc<Prefix<S>>> = Vec::with_capacity(self.boundaries.len());
            let mut prev_pos = 0usize;

            for boundary in &self.boundaries {
                let seg_rows = boundary.position - prev_pos;
                let mut layers = Vec::with_capacity(model.layers.len());
                for (layer_idx, (weights, state)) in
                    model.layers.iter().zip(&boundary.layers).enumerate()
                {
                    let layer_boundary = match (&weights.mixer, state) {
                        (MixerWeights::Attention(w), PrefixLayer::Attention(chunks)) => {
                            let keys = attention::Rows::reserve(&model.client, seg_rows);
                            let values = attention::Rows::reserve(&model.client, seg_rows);
                            let segment = attention::KvSegment::imported(seg_rows, keys, values)?;
                            for chunk in chunks {
                                let rel_start = chunk.start - prev_pos;
                                let targets = segment.import_range(rel_start, chunk.rows)?;
                                for (target, handle) in
                                    targets.into_iter().zip([chunk.keys, chunk.values])
                                {
                                    let view = read::<NVFP4, 3, _>(
                                        store,
                                        handle,
                                        [chunk.rows, attention::KV_HEADS, attention::HEAD_DIM],
                                    )?;
                                    let (codes, scales) = kv_planes(&view, chunk.rows)?;
                                    write(&model, target.codes, codes)?;
                                    write(&model, target.scales, scales)?;
                                }
                            }
                            let kv_prefix = match &running_kv[layer_idx] {
                                None => attention::KvPrefix::from_segment(w.clone(), segment)?,
                                Some(earlier) => earlier.extend(segment)?,
                            };
                            running_kv[layer_idx] = Some(kv_prefix.clone());
                            Boundary::Attention(kv_prefix)
                        }
                        (
                            MixerWeights::Mamba(_),
                            PrefixLayer::Mamba {
                                position,
                                conv,
                                recurrent,
                            },
                        ) => {
                            let m = mamba_config(&model.config);
                            let conv_shape = [1, m.layout()?.conv_channels, m.conv_kernel];
                            let recurrent_shape = [1, m.heads, m.head_dim, m.state_dim];
                            let conv_view = read::<BF16, 3, _>(store, *conv, conv_shape)?;
                            let conv = crate::nn::exact_alloc::exact(&model.client, || {
                                CudaTensor::new_contiguous(
                                    model.client.clone(),
                                    model.device.clone(),
                                    conv_shape.into(),
                                    model.client.create_from_slice(conv_view.payload()),
                                    DType::BF16,
                                )
                            });
                            fence(&model.client)?;
                            let rec_view = read::<F32, 4, _>(store, *recurrent, recurrent_shape)?;
                            let recurrent = crate::nn::exact_alloc::exact(&model.client, || {
                                CudaTensor::new_contiguous(
                                    model.client.clone(),
                                    model.device.clone(),
                                    recurrent_shape.into(),
                                    model.client.create_from_slice(rec_view.payload()),
                                    DType::F32,
                                )
                            });
                            fence(&model.client)?;
                            Boundary::Mamba(Arc::new(gpu::State::imported(
                                m, *position, conv, recurrent,
                            )?))
                        }
                        (MixerWeights::Moe(_), PrefixLayer::Stateless) => Boundary::Stateless,
                        _ => return Err("checkpoint layer kind differs from uploaded owner".into()),
                    };
                    layers.push(layer_boundary);
                }

                let view =
                    read::<F32, 1, _>(store, boundary.last_logits, [model.config.vocab_size])?;
                let logits: Vec<f32> = view
                    .payload()
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                    .collect();
                prefixes.push(Arc::new(Prefix {
                    model: model.clone(),
                    stream,
                    ids: Arc::from(&self.tokens[..boundary.position]),
                    images: Arc::from([]),
                    logits: Arc::from(logits),
                    layers,
                }));
                prev_pos = boundary.position;
            }

            #[cfg(test)]
            before_fence(&model, &prefixes);
            fence(&model.client)?;
            prefix::validate_prefixes(&model, limits, &prefixes, Some(self.seal_boundary_budget))?;
            Ok(RestoredPrefixStack {
                prefixes,
                seal_boundary_budget: self.seal_boundary_budget,
            })
        })
    }
}

fn fence(client: &ComputeClient<CudaRuntime>) -> Result<()> {
    cubecl::future::block_on(client.sync())
        .map_err(|e| format!("checkpoint CUDA completion: {e:?}"))
}

fn export_kv_range<B: BlobStorePut>(
    client: &ComputeClient<CudaRuntime>,
    kv: &attention::KvPrefix,
    range_start: usize,
    range_end: usize,
    chunk_rows: usize,
    store: &mut B,
) -> Result<Vec<KvChunk>> {
    if range_start >= range_end || range_end > kv.rows() {
        return Err("checkpoint KV export range invalid".into());
    }
    let mut chunks = Vec::new();
    let mut start = range_start;
    while start < range_end {
        let rows = chunk_rows.min(range_end - start);
        let slices = kv.export_slices(start, rows)?;
        // The cache's two planes across all slices (all codes, then all scales),
        // then the global scale 1.0.
        let mut capture = |plane_idx: usize| -> Result<_> {
            let mut codes = Vec::with_capacity(rows * attention::CODE_ROW_BYTES);
            let mut scales = Vec::with_capacity(rows * attention::SCALE_ROW_BYTES);
            for (pair, _take) in &slices {
                let rows_plane = &pair[plane_idx];
                codes.extend_from_slice(
                    &client
                        .read_one(rows_plane.codes.clone())
                        .map_err(|e| format!("checkpoint KV read: {e:?}"))?,
                );
                scales.extend_from_slice(
                    &client
                        .read_one(rows_plane.scales.clone())
                        .map_err(|e| format!("checkpoint KV read: {e:?}"))?,
                );
            }
            let mut payload = Vec::with_capacity(codes.len() + scales.len() + 4);
            payload.extend_from_slice(&codes);
            payload.extend_from_slice(&scales);
            payload.extend_from_slice(&1.0f32.to_le_bytes());
            put::<NVFP4, 3, _>(
                store,
                [rows, attention::KV_HEADS, attention::HEAD_DIM],
                anybytes::Bytes::from_source(payload),
            )
        };
        chunks.push(KvChunk {
            start,
            rows,
            keys: capture(0)?,
            values: capture(1)?,
        });
        start += rows;
    }
    Ok(chunks)
}

fn export_mamba_state<B: BlobStorePut>(
    client: &ComputeClient<CudaRuntime>,
    config: &TextConfig,
    state: &gpu::State<CudaRuntime>,
    expected_position: usize,
    store: &mut B,
) -> Result<PrefixLayer> {
    if state.attended() != expected_position {
        return Err("Mamba export boundary differs".into());
    }
    let m = mamba_config(config);
    let conv = client
        .read_one(state.conv().handle.clone())
        .map_err(|e| format!("checkpoint convolution read: {e:?}"))?;
    let conv = put::<BF16, 3, _>(
        store,
        [1, m.layout()?.conv_channels, m.conv_kernel],
        anybytes::Bytes::from_source(conv.to_vec()),
    )?;
    let recurrent = client
        .read_one(state.recurrent().handle.clone())
        .map_err(|e| format!("checkpoint recurrence read: {e:?}"))?;
    let recurrent = put::<F32, 4, _>(
        store,
        [1, m.heads, m.head_dim, m.state_dim],
        anybytes::Bytes::from_source(recurrent.to_vec()),
    )?;
    Ok(PrefixLayer::Mamba {
        position: state.attended(),
        conv,
        recurrent,
    })
}

fn export_logits<B: BlobStorePut>(
    logits: &[f32],
    store: &mut B,
) -> Result<Inline<BlobHandle<Tensor<F32, 1>>>> {
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    put::<F32, 1, _>(store, [logits.len()], anybytes::Bytes::from_source(bytes))
}

/// Export an ordered, nested multi-boundary prefix stack (`&[Arc<Prefix<S>>]`)
/// plus its `seal_boundary_budget` into `store` using segment-aligned KV blobs
/// (`[0..s_0]`, `[s_0..s_1]`, ..., `[s_{k-2}..s_{k-1}]`).
///
/// Each KV segment is read from the GPU and written to `store` ONCE (sub-chunked
/// by `chunk_rows` strictly within each boundary delta without crossing any
/// boundary), so total stored KV bytes across all `k` boundaries equal the
/// single deepest prefix's KV bytes rather than the cumulative sum.
pub fn export_prefix_stack<S, B: BlobStorePut>(
    prefixes: &[Arc<Prefix<S>>],
    seal_boundary_budget: usize,
    store: &mut B,
    chunk_rows: usize,
) -> Result<PrefixStackCheckpoint> {
    if chunk_rows == 0 {
        return Err("checkpoint chunk rows must be positive".into());
    }
    if prefixes.is_empty() {
        return Err("prefix stack export requires at least one boundary".into());
    }
    let model = &prefixes[0].model;
    let stream = prefixes[0].stream;
    let capacity = model.config.max_position_embeddings;
    if seal_boundary_budget < prefixes.len() || seal_boundary_budget > capacity {
        return Err(
            "prefix stack boundary budget must be in prefixes.len()..=context_limit".into(),
        );
    }
    let mut prev: Option<&Prefix<S>> = None;
    for prefix in prefixes {
        if !prefix.compatible_with(model) {
            return Err("prefix stack exact model owner differs".into());
        }
        if prefix.stream != stream {
            return Err("prefix stack must share the same origin stream".into());
        }
        if !prefix.images.is_empty() {
            return Err("cannot export multimodal prefix into text-only checkpoint".into());
        }
        let len = prefix.ids.len();
        if len == 0
            || len > capacity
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
        if prefix.layers.len() != model.layers.len() {
            return Err("prefix layer count differs from model".into());
        }
        for (layer_weights, boundary) in model.layers.iter().zip(&prefix.layers) {
            match (&layer_weights.mixer, boundary) {
                (MixerWeights::Mamba(_), Boundary::Mamba(state)) => {
                    if state.attended() != len {
                        return Err("Mamba export boundary differs".into());
                    }
                }
                (MixerWeights::Attention(w), Boundary::Attention(kv)) => {
                    if !kv.same_weights(w) || kv.rows() != len {
                        return Err("prefix attention KV owner or extent differs".into());
                    }
                }
                (MixerWeights::Moe(_), Boundary::Stateless) => {}
                _ => return Err("prefix layer kind differs from model".into()),
            }
        }
        if let Some(earlier) = prev {
            if len <= earlier.ids.len() {
                return Err(
                    "prefix stack boundaries must have strictly ascending token lengths".into(),
                );
            }
            if !prefix.ids.starts_with(&earlier.ids) {
                return Err("prefix stack must share exact token prefix ancestry".into());
            }
            for (index, layer_weights) in model.layers.iter().enumerate() {
                if matches!(layer_weights.mixer, MixerWeights::Attention(_)) {
                    let earlier_kv = earlier.attention(index)?;
                    let current_kv = prefix.attention(index)?;
                    if !current_kv.extends(&earlier_kv) {
                        return Err(
                            "prefix stack must share monotonic KvPrefix segment ancestry".into(),
                        );
                    }
                }
            }
        }
        prev = Some(prefix);
    }

    stream.executes(|| {
        fence(&model.client)?;
        let mut boundaries = Vec::with_capacity(prefixes.len());
        let mut prev_pos = 0usize;
        for prefix in prefixes {
            let cur_pos = prefix.ids.len();
            let mut layers = Vec::with_capacity(prefix.layers.len());
            for boundary in &prefix.layers {
                layers.push(match boundary {
                    Boundary::Attention(kv) => PrefixLayer::Attention(export_kv_range(
                        &model.client,
                        kv,
                        prev_pos,
                        cur_pos,
                        chunk_rows,
                        store,
                    )?),
                    Boundary::Mamba(state) => {
                        export_mamba_state(&model.client, &model.config, state, cur_pos, store)?
                    }
                    Boundary::Stateless => PrefixLayer::Stateless,
                });
            }
            let last_logits = export_logits(&prefix.logits, store)?;
            boundaries.push(PrefixStackBoundary {
                position: cur_pos,
                last_logits,
                layers,
            });
            prev_pos = cur_pos;
        }
        fence(&model.client)?;
        Ok(PrefixStackCheckpoint {
            provenance: PrefixProvenance {
                source: model.source,
                config: model.config.clone(),
                layers: model.layer_ids().collect(),
                execution: PrefixExecution::NativeB1Nvfp4KvF32Mamba,
            },
            seal_boundary_budget,
            tokens: prefixes.last().expect("non-empty stack").ids.clone(),
            boundaries,
        })
    })
}

impl<S> Prefix<S> {
    /// Export only this already completed immutable boundary. Successful put
    /// does not publish checkpoint facts or imply durable flush/custody. Failed
    /// export leaves prior checkpoints unchanged; partial blobs may be retained.
    /// Store each owning typed chunk immediately: temporary host memory scales
    /// with chunk_rows (plus one Mamba boundary), not the full attention prefix.
    /// Tensor construction currently copies its header/payload once.
    pub fn export<B: BlobStorePut>(
        &self,
        store: &mut B,
        chunk_rows: usize,
    ) -> Result<PrefixCheckpoint> {
        if chunk_rows == 0 {
            return Err("checkpoint chunk rows must be positive".into());
        }
        if !self.images.is_empty() {
            return Err("cannot export multimodal prefix into text-only checkpoint".into());
        }
        self.stream.executes(|| {
            fence(&self.model.client)?;
            let mut layers = Vec::with_capacity(self.layers.len());
            for boundary in &self.layers {
                layers.push(match boundary {
                    Boundary::Attention(kv) => PrefixLayer::Attention(export_kv_range(
                        &self.model.client,
                        kv,
                        0,
                        self.ids.len(),
                        chunk_rows,
                        store,
                    )?),
                    Boundary::Mamba(state) => export_mamba_state(
                        &self.model.client,
                        &self.model.config,
                        state,
                        self.ids.len(),
                        store,
                    )?,
                    Boundary::Stateless => PrefixLayer::Stateless,
                });
            }
            let last_logits = export_logits(&self.logits, store)?;
            fence(&self.model.client)?;
            Ok(PrefixCheckpoint {
                provenance: PrefixProvenance {
                    source: self.model.source,
                    config: self.model.config.clone(),
                    layers: self.model.layer_ids().collect(),
                    execution: PrefixExecution::NativeB1Nvfp4KvF32Mamba,
                },
                position: self.ids.len(),
                tokens: self.ids.clone(),
                last_logits,
                layers,
            })
        })
    }
}

impl<S: BlobStoreGet> Session<S> {
    /// Export this session's ordered multi-boundary prefix stack and reseal
    /// boundary budget using segment-aligned KV blobs (each KV segment stored
    /// once).
    pub fn export_prefix_stack<B: BlobStorePut>(
        &self,
        store: &mut B,
        chunk_rows: usize,
    ) -> Result<PrefixStackCheckpoint> {
        if self.status() != Status::Ready || self.publishing.is_some() {
            return Err("cannot export prefix stack while session is not ready".into());
        }
        let prefixes = self.saved_prefixes();
        if prefixes.is_empty() {
            return Err("no saved prefix stack to export".into());
        }
        let budget = self.priced_boundaries.max(prefixes.len());
        export_prefix_stack(prefixes, budget, store, chunk_rows)
    }

    /// Construct a fresh [`Session<S>`] over `model` by restoring a
    /// multi-boundary [`PrefixStackCheckpoint`] (uploading each unique KV
    /// segment to the GPU once) and binding it via
    /// [`Session::from_prefixes_with_budget`] with its preserved
    /// `seal_boundary_budget`.
    pub fn from_checkpoint_stack<B: BlobStoreGet>(
        model: Arc<DeviceModel<S>>,
        checkpoint: &PrefixStackCheckpoint,
        store: &B,
        limits: Limits,
        expected_tokens: &[u32],
        caller_policy: impl FnOnce(&PrefixProvenance, &DeviceModel<S>) -> Result<()>,
    ) -> Result<Self> {
        let restored =
            checkpoint.restore(model.clone(), store, limits, expected_tokens, caller_policy)?;
        Self::from_prefixes_with_budget(
            model,
            restored.prefixes(),
            limits,
            restored.seal_boundary_budget(),
        )
    }

    /// Replace this context with the observed checkpoint on its existing model.
    /// Its completed Prefix is then available through saved_prefix/from_prefix.
    /// The mandatory caller policy must approve actual selected operand content,
    /// codec/token meaning and compatible producer/destination arithmetic. The
    /// supplied provenance and DeviceModel::snapshot/source/config/layer_ids
    /// are inspectable for that query-boundary decision; ID equality by itself
    /// is NOT such verification. This is a numerical trust contract, not Rust
    /// memory unsafety or authentication. No general cross-device parity claim.
    ///
    /// Policy, config/position and every payload are checked before mutation or
    /// allocation. Subsequent error/unwind leaves this Session poisoned, with
    /// staged device tensors in its existing pending owner list. reset() can
    /// release them only after successful fences; dropping an error does not.
    /// StreamId::executes restores the caller's stream even during unwinding.
    ///
    /// Host views are never borrowed by CUDA: create/write owns a staging copy
    /// in the runtime's stream drop queue. Ordinary Session Drop retains the
    /// existing managed-allocation semantics, NOT proof of a drained/lost CUDA
    /// context. No external/mapped pointer is registered or freed here.
    ///
    /// Old context overlaps imported P rows. After successful import fencing,
    /// attention layers replace old buffers one at a time with C-P rows; no
    /// second full-C context or second expert bank is constructed. Limits keep
    /// their logical meaning, not physical admission for temporary overlap.
    pub fn restore_checkpoint<B: BlobStoreGet>(
        &mut self,
        checkpoint: &PrefixCheckpoint,
        store: &B,
        expected_tokens: &[u32],
        caller_policy: impl FnOnce(&PrefixProvenance, &DeviceModel<S>) -> Result<()>,
    ) -> Result<()> {
        self.restore_checkpoint_inner(
            checkpoint,
            store,
            expected_tokens,
            caller_policy,
            #[cfg(test)]
            |_, _| {},
        )
    }

    fn restore_checkpoint_inner<B: BlobStoreGet>(
        &mut self,
        checkpoint: &PrefixCheckpoint,
        store: &B,
        expected_tokens: &[u32],
        caller_policy: impl FnOnce(&PrefixProvenance, &DeviceModel<S>) -> Result<()>,
        #[cfg(test)] before_fence: impl FnOnce(&DeviceModel<S>, &[Boundary]),
    ) -> Result<()> {
        self.model.health.check()?;
        caller_policy(&checkpoint.provenance, &self.model)?;
        checkpoint.validate(
            store,
            &self.model.config,
            &self.model.layer_ids().collect::<Vec<_>>(),
            self.limits,
            expected_tokens,
        )?;
        let stream = self.stream;
        stream.executes(|| {
            self.invalidate();
            self.fence()?;
            self.pending.clear();
            self.span_pending = None;
            let model = self.model.clone();
            let mut layers = Vec::with_capacity(model.layers.len());
            for (weights, state) in model.layers.iter().zip(&checkpoint.layers) {
                let boundary = match (&weights.mixer, state) {
                    (MixerWeights::Attention(w), PrefixLayer::Attention(chunks)) => {
                        let rows = checkpoint.position;
                        let mut plane = |width: usize,
                                         unit: usize,
                                         dtype: DType|
                         -> Result<cubecl::server::Handle> {
                            let size = bytes(&[rows, width], 1)?;
                            let shape = [rows, width / unit];
                            let owner = CudaTensor::new_contiguous(
                                model.client.clone(),
                                model.device.clone(),
                                shape.into(),
                                model.client.empty(size),
                                dtype,
                            );
                            self.pending.push(owner.clone());
                            Ok(owner.handle)
                        };
                        // Session owns destinations across every failed fence
                        // or unwind, independently of these local wrappers.
                        let mut rows_of = || -> Result<attention::Rows> {
                            Ok(attention::Rows {
                                codes: plane(attention::CODE_ROW_BYTES, 4, DType::U32)?,
                                scales: plane(attention::SCALE_ROW_BYTES, 1, DType::U8)?,
                            })
                        };
                        let (keys, values) = (rows_of()?, rows_of()?);
                        let kv = attention::KvPrefix::imported(w.clone(), rows, keys, values)?;
                        for chunk in chunks {
                            let targets = kv.import_range(chunk.start, chunk.rows)?;
                            for (target, handle) in
                                targets.into_iter().zip([chunk.keys, chunk.values])
                            {
                                let view = read::<NVFP4, 3, _>(
                                    store,
                                    handle,
                                    [chunk.rows, attention::KV_HEADS, attention::HEAD_DIM],
                                )?;
                                let (codes, scales) = kv_planes(&view, chunk.rows)?;
                                write(&model, target.codes, codes)?;
                                write(&model, target.scales, scales)?;
                            }
                        }
                        Boundary::Attention(kv)
                    }
                    (
                        MixerWeights::Mamba(_),
                        PrefixLayer::Mamba {
                            position,
                            conv,
                            recurrent,
                        },
                    ) => {
                        let m = mamba_config(&model.config);
                        let conv_shape = [1, m.layout()?.conv_channels, m.conv_kernel];
                        let recurrent_shape = [1, m.heads, m.head_dim, m.state_dim];
                        let conv = read::<BF16, 3, _>(store, *conv, conv_shape)?;
                        let conv = CudaTensor::new_contiguous(
                            model.client.clone(),
                            model.device.clone(),
                            conv_shape.into(),
                            model.client.create_from_slice(conv.payload()),
                            DType::BF16,
                        );
                        self.pending.push(conv.clone());
                        // Fence each bounded staging operation. A failed sync
                        // is not called a drain; managed owners retain normal
                        // CubeCL stream lifetime, with no external pointer free.
                        fence(&model.client)?;
                        let recurrent = read::<F32, 4, _>(store, *recurrent, recurrent_shape)?;
                        let recurrent = CudaTensor::new_contiguous(
                            model.client.clone(),
                            model.device.clone(),
                            recurrent_shape.into(),
                            model.client.create_from_slice(recurrent.payload()),
                            DType::F32,
                        );
                        self.pending.push(recurrent.clone());
                        fence(&model.client)?;
                        Boundary::Mamba(Arc::new(gpu::State::imported(
                            m, *position, conv, recurrent,
                        )?))
                    }
                    (MixerWeights::Moe(_), PrefixLayer::Stateless) => Boundary::Stateless,
                    _ => return Err("checkpoint layer kind differs from uploaded owner".into()),
                };
                layers.push(boundary);
            }
            let view = read::<F32, 1, _>(store, checkpoint.last_logits, [model.config.vocab_size])?;
            let logits: Vec<f32> = view
                .payload()
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect();
            #[cfg(test)]
            before_fence(&model, &layers);
            fence(&model.client)?;
            let prefix = Arc::new(Prefix {
                model: model.clone(),
                stream,
                ids: checkpoint.tokens.clone(),
                images: Arc::from([]),
                logits: Arc::from(logits),
                layers,
            });
            // Retain imported operands even if private suffix allocation fails
            // or unwinds. Replace one layer at a time, not a second full-C
            // Session. The model's shared expert bank is untouched.
            self.publishing = Some(prefix.clone());
            for (index, layer) in self.layers.iter_mut().enumerate() {
                match &mut layer.mixer {
                    Mixer::Mamba(m) => {
                        m.committed = prefix.mamba(index);
                        m.staged = None;
                    }
                    Mixer::Attention(a) => {
                        *a = attention::Attention::from_prefix(
                            a.weights.clone(),
                            prefix.attention(index)?,
                            attention_limits(&model.config, self.limits),
                        )?;
                    }
                    Mixer::Moe(m) => m.reset()?,
                }
            }
            fence(&model.client)?;
            self.prefixes = vec![prefix.clone()];
            self.publishing = None;
            self.pending.clear();
            self.seed = None;
            self.seed_images = None;
            self.pending_seals.clear();
            self.committed = prefix.ids.to_vec();
            self.committed_images.clear();
            self.logits = prefix.logits.to_vec();
            self.status = Status::Ready;
            self.observe_prefix("imported", prefix.ids.len());
            Ok(())
        })
    }
}

/// Same owning server.write path used by ComputeClient::create, targeting a
/// validated range of already allocated contiguous KV. No raw CUDA pointer or
/// new copy kernel. The server owns staging bytes and the binding through its
/// queued write; the caller retains the full destination and observes errors
/// on THIS stream. Per-chunk fence bounds queued host staging.
fn write<S>(model: &DeviceModel<S>, target: cubecl::server::Handle, payload: &[u8]) -> Result<()> {
    use cubecl::{
        device::Device,
        device_handle::DeviceHandle,
        server::{ComputeServer, CopyDescriptor},
    };
    if target.size_in_used() != payload.len() as u64 {
        return Err("checkpoint upload range differs".into());
    }
    let stream = StreamId::current();
    let descriptor = CopyDescriptor::new(
        target.clone().binding(),
        [payload.len()].into(),
        [1].into(),
        1,
    );
    let data = cubecl::bytes::Bytes::from_bytes_vec(payload.to_vec());
    let service = DeviceHandle::<<CudaRuntime as Runtime>::Server>::new(model.device.to_id());
    service
        .submit_blocking(move |server| server.write(vec![(descriptor, data)], stream))
        .map_err(|e| format!("checkpoint upload submission: {e:?}"))?;
    fence(&model.client)
}

#[cfg(test)]
#[path = "session_checkpoint_tests.rs"]
pub(super) mod tests;
