//! Unfenced grouped multi-session T=1 decode over borrowed, private Sessions.
//!
//! Runs `1..=MAX_GROUPED_BATCH` ready sessions sharing one uploaded
//! `DeviceModel` and `StreamId` in a single unfenced GPU pass:
//! - Batched embedding, RMSNorm, residual adds, Mamba/Attention FP8 dense
//!   projections, final norm, and `lm_head` over `[1, N, *]`.
//! - Device-side multi-session MoE routing, compact active-expert scheduling,
//!   and multi-row grouped W4A4 expert GEMMs (`1..=16` rows per active expert
//!   group in one `MTILE=16` MMA tile with zero host syncs).
//! - Private Mamba recurrent updates and private Attention KV/MMA updates run
//!   per session unfenced on the shared stream.
//! - ONE deferred completion barrier at the end of the whole N-session step,
//!   followed by `check_deferred_batch` across every MoE layer and session
//!   before committing any state or returning logits.
//! - On any post-dispatch error or panic unwind, terminally latches the shared
//!   `DeviceModel`'s `ExecutionHealth` and poisons all participating sessions.

use super::*;

/// Maximum concurrent sessions per grouped decode step (matches `MTILE=16`
/// so every active expert group runs in one W4A4 MMA tile).
pub const MAX_GROUPED_BATCH: usize = moe::MAX_DEFERRED_BATCH;

/// Validate caller-supplied batch invariants before touching any device state.
fn validate_batch_identity(
    bank_ids: &[usize],
    stream_ids: &[StreamId],
    owner_ids: &[usize],
    token_count: usize,
) -> Result<()> {
    let n = owner_ids.len();
    if n == 0 || n > MAX_GROUPED_BATCH {
        return Err(format!(
            "grouped decode requires 1..={MAX_GROUPED_BATCH} sessions, got {n}"
        ));
    }
    if bank_ids.len() != n || stream_ids.len() != n || token_count != n {
        return Err("grouped decode session/token count mismatch".into());
    }
    let bank0 = bank_ids[0];
    let stream0 = stream_ids[0];
    if bank_ids.iter().any(|&b| b != bank0) {
        return Err(
            "grouped decode requires all sessions to share one uploaded DeviceModel".into(),
        );
    }
    if stream_ids.iter().any(|&s| s != stream0) {
        return Err("grouped decode requires all sessions on one shared stream".into());
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if owner_ids[i] == owner_ids[j] {
                return Err("grouped decode requires distinct Session owners".into());
            }
        }
    }
    Ok(())
}

/// Logical transient working bytes for one unfenced N-session decode step.
fn grouped_batch_working_bytes<S>(model: &DeviceModel<S>, n: usize) -> Result<usize> {
    let c = &model.config;
    let mut total = add(bytes(&[n], 4)?, bytes(&[n, H], 4)?)?;
    total = add(
        total,
        super::super::fp8::working_bytes(n, [c.vocab_size, H])?,
    )?;
    let mut moe_layers = 0usize;
    for kind in &c.layers_block_type {
        total = add(total, bytes(&[n, H], 6)?)?;
        let layer_bytes = match kind {
            LayerKind::Moe => {
                moe_layers += 1;
                moe::batch_working_bytes(n)?
            }
            LayerKind::Attention => {
                let q = super::super::fp8::working_bytes(n, [H, H])?;
                let k = super::super::fp8::working_bytes(n, [256, H])?;
                let v = super::super::fp8::working_bytes(n, [256, H])?;
                let o = super::super::fp8::working_bytes(n, [H, H])?;
                let rows = bytes(&[n, H], 2)?;
                add(add(add(q, k)?, add(v, o)?)?, rows)?
            }
            LayerKind::Mamba => {
                let m = mamba_config(c);
                let g = m.layout()?;
                let e = m.extents(1, 1)?;
                let proj = super::super::fp8::working_bytes(n, [g.projected, H])?;
                let out = super::super::fp8::working_bytes(n, [H, g.inner])?;
                let per_sess = add(
                    add(bytes(&[g.projected], 2)?, bytes(&[e.output], 6)?)?,
                    add(
                        bytes(&[g.conv_channels], 2)?,
                        add(bytes(&[e.conv], 2)?, bytes(&[e.recurrent], 4)?)?,
                    )?,
                )?;
                let all_sess = per_sess
                    .checked_mul(n)
                    .ok_or("grouped decode Mamba working byte overflow")?;
                add(add(proj, out)?, add(bytes(&[n, g.inner], 2)?, all_sess)?)?
            }
        };
        total = add(total, layer_bytes)?;
    }
    if moe_layers > 0 {
        let (_, _, stride) = moe::deferred_batch_layout(n);
        let check_bytes = moe_layers
            .checked_mul(stride)
            .ok_or("grouped decode check buffer overflow")?;
        total = add(total, check_bytes)?;
    }
    Ok(total)
}

#[cfg(test)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct MoeLayerStats {
    pub total_routed_slots: usize,
    pub distinct_experts: usize,
    pub experts_with_ge2_rows: usize,
    pub max_rows_per_expert: usize,
    pub grouped_moe_launches: usize,
}

#[cfg(test)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct GroupedStepStats {
    pub sessions: usize,
    pub layers: Vec<MoeLayerStats>,
    pub total_routed_slots: usize,
    pub distinct_experts: usize,
    pub experts_with_ge2_rows: usize,
    pub max_rows_per_expert: usize,
    pub grouped_moe_launches: usize,
    pub host_fences: usize,
}

#[cfg(test)]
fn summarize_routing(routing: &moe::Routing) -> MoeLayerStats {
    let mut counts = [0usize; moe::EXPERTS];
    for &e in &routing.ids {
        counts[e] += 1;
    }
    let distinct_experts = counts.iter().filter(|&&c| c > 0).count();
    let experts_with_ge2_rows = counts.iter().filter(|&&c| c >= 2).count();
    let max_rows_per_expert = counts.iter().copied().max().unwrap_or(0);
    MoeLayerStats {
        total_routed_slots: routing.ids.len(),
        distinct_experts,
        experts_with_ge2_rows,
        max_rows_per_expert,
        // Two grouped W4A4 expert GEMM launches per MoE layer (up + down).
        grouped_moe_launches: 2,
    }
}

/// Advance `1..=MAX_GROUPED_BATCH` ready sessions by one generated token each
/// in a single unfenced grouped GPU pass on their shared `DeviceModel` and
/// stream. Returns each session's updated [`NextLogits`] on success.
///
/// Pre-dispatch validation failures return `Err` without mutating any session
/// or latching the shared model's execution health. Any post-dispatch error or
/// panic unwind terminally stops the shared `DeviceModel` and poisons all
/// participating sessions.
pub fn decode_grouped<'a, 'b, S: BlobStoreGet>(
    sessions: &'a mut [&'b mut Session<S>],
    tokens: &[u32],
) -> Result<Vec<NextLogits<'a>>> {
    decode_grouped_inner(
        sessions,
        tokens,
        #[cfg(test)]
        None,
    )?;
    Ok(sessions
        .iter()
        .map(|s| s.last_logits().expect("nonempty completed grouped step"))
        .collect())
}

#[cfg(test)]
pub(super) fn decode_grouped_with_stats<'a, 'b, S: BlobStoreGet>(
    sessions: &'a mut [&'b mut Session<S>],
    tokens: &[u32],
) -> Result<(Vec<NextLogits<'a>>, GroupedStepStats)> {
    let mut stats = GroupedStepStats::default();
    decode_grouped_inner(sessions, tokens, Some(&mut stats))?;
    let logits = sessions
        .iter()
        .map(|s| s.last_logits().expect("nonempty completed grouped step"))
        .collect();
    Ok((logits, stats))
}

fn decode_grouped_inner<S: BlobStoreGet>(
    sessions: &mut [&mut Session<S>],
    tokens: &[u32],
    #[cfg(test)] mut stats: Option<&mut GroupedStepStats>,
) -> Result<()> {
    let n = sessions.len();
    let bank_ids: Vec<usize> = sessions
        .iter()
        .map(|s| Arc::as_ptr(&s.model) as usize)
        .collect();
    let stream_ids: Vec<StreamId> = sessions.iter().map(|s| s.stream).collect();
    let owner_ids: Vec<usize> = sessions
        .iter()
        .map(|s| (*s as *const Session<S>) as usize)
        .collect();
    validate_batch_identity(&bank_ids, &stream_ids, &owner_ids, tokens.len())?;

    let model = sessions[0].model.clone();
    let stream = sessions[0].stream;
    model.health.check()?;

    let mut total_budget = 0usize;
    for (s, &tok) in sessions.iter().zip(tokens) {
        if s.status() != Status::Ready || s.span_pending.is_some() {
            return Err("grouped decode requires ready sessions with no pending span".into());
        }
        if !s.deferred_decode {
            return Err("grouped decode requires deferred_decode enabled".into());
        }
        for layer in &s.layers {
            if let Mixer::Moe(m) = &layer.mixer {
                if !m.grouped_decode {
                    return Err(
                        "grouped decode requires grouped_decode enabled on all MoE layers".into(),
                    );
                }
            }
        }
        s.preflight(&[tok], &[], false)?;
        total_budget = total_budget.saturating_add(s.limits.max_chunk_bytes);
    }
    let batch_bytes = grouped_batch_working_bytes(&model, n)?;
    if batch_bytes > total_budget {
        return Err("grouped decode exceeds aggregate chunk working budget".into());
    }

    stream.executes(|| {
        let health = model.health.dispatch();
        for s in sessions.iter_mut() {
            s.status = Status::Poisoned;
        }
        let step_result = run_grouped_step(
            &model,
            sessions,
            tokens,
            total_budget,
            #[cfg(test)]
            stats.as_deref_mut(),
        );
        match step_result {
            Ok(all_logits) => {
                for ((s, &tok), logits) in
                    sessions.iter_mut().zip(tokens).zip(all_logits.into_iter())
                {
                    for layer in &mut s.layers {
                        if let Mixer::Mamba(m) = &mut layer.mixer {
                            m.committed = m.staged.take().map(Arc::new);
                        }
                    }
                    s.committed.push(tok);
                    s.logits = logits;
                    s.pending.clear();
                    s.status = Status::Ready;
                }
                for s in sessions.iter_mut() {
                    if let Err(error) = s.publish_seed_if_complete() {
                        for sess in sessions.iter_mut() {
                            sess.invalidate();
                        }
                        return Err(error);
                    }
                }
                health.complete();
                Ok(())
            }
            Err(error) => {
                // Attempt to settle queued GPU work while all transient buffers
                // remain alive in `sessions[*].pending`. `health` drops
                // uncompleted, terminally latching `model.health`.
                let settle = cubecl::future::block_on(model.client.sync())
                    .map_err(|e| format!("grouped decode settle fence: {e:?}"));
                for s in sessions.iter_mut() {
                    s.invalidate();
                }
                match settle {
                    Ok(()) => Err(error),
                    Err(fence_err) => Err(format!("{error}; additionally {fence_err}")),
                }
            }
        }
    })
}

fn run_grouped_step<S: BlobStoreGet>(
    model: &Arc<DeviceModel<S>>,
    sessions: &mut [&mut Session<S>],
    tokens: &[u32],
    batch_budget: usize,
    #[cfg(test)] mut stats: Option<&mut GroupedStepStats>,
) -> Result<Vec<Vec<f32>>> {
    let n = sessions.len();
    let client = &model.client;
    let device = &model.device;
    let eps = model.config.layer_norm_epsilon as f32;

    // Retain all batch-wide intermediates in `sessions[0].pending` BEFORE
    // launching any kernel that reads or writes them, so even a panic unwind
    // keeps every device handle alive until `Session::drop` drains the stream.
    let ids_handle = client.create_from_slice(u32::as_bytes(tokens));
    sessions[0].pending.push(CudaTensor::new_contiguous(
        client.clone(),
        device.clone(),
        [n].into(),
        ids_handle.clone(),
        DType::U32,
    ));
    let n_rows_handle = client.create_from_slice(u32::as_bytes(&[n as u32]));
    sessions[0].pending.push(CudaTensor::new_contiguous(
        client.clone(),
        device.clone(),
        [1].into(),
        n_rows_handle.clone(),
        DType::U32,
    ));
    let mut x = empty(client, device, n, H);
    sessions[0].pending.push(x.clone());
    unsafe {
        embedding_kernel::launch_unchecked::<CudaRuntime>(
            client,
            CubeCount::new_1d((n * H).div_ceil(128) as u32),
            CubeDim::new_1d(128),
            ArrayArg::from_raw_parts(ids_handle, n),
            ArrayArg::from_raw_parts(model.embedding.handle.clone(), model.config.vocab_size * H),
            ArrayArg::from_raw_parts(x.handle.clone(), n * H),
            n * H,
        );
    }

    let moe_layers = model
        .config
        .layers_block_type
        .iter()
        .filter(|k| matches!(k, LayerKind::Moe))
        .count();
    let (routes_bytes, _flags_bytes, layer_stride) = moe::deferred_batch_layout(n);
    let checks = (moe_layers > 0).then(|| client.empty(moe_layers * layer_stride));
    if let Some(c) = &checks {
        sessions[0].pending.push(CudaTensor::new_contiguous(
            client.clone(),
            device.clone(),
            [moe_layers * layer_stride / 4].into(),
            c.clone(),
            DType::U32,
        ));
    }

    let mut moe_slot = 0usize;
    for (layer_idx, layer_weights) in model.layers.iter().enumerate() {
        #[cfg(test)]
        for row in 0..sessions.len() {
            if sessions[row].fault == Some(Fault::NanBefore(layer_idx)) {
                let nan = vec![0x7fc0u16; H];
                let src = client.create_from_slice(u16::as_bytes(&nan));
                sessions[0].pending.push(CudaTensor::new_contiguous(
                    client.clone(),
                    device.clone(),
                    [H].into(),
                    src.clone(),
                    DType::BF16,
                ));
                unsafe {
                    copy_bf16_slice_kernel::launch_unchecked::<CudaRuntime>(
                        client,
                        CubeCount::new_1d((H / 128) as u32),
                        CubeDim::new_1d(128),
                        ArrayArg::from_raw_parts(src, H),
                        ArrayArg::from_raw_parts(x.handle.clone(), n * H),
                        0,
                        row * H,
                        H,
                    );
                }
            }
        }

        let norm = normalized(&x, &layer_weights.norm, eps);
        sessions[0].pending.push(norm.clone());

        let y = match &layer_weights.mixer {
            MixerWeights::Mamba(weights) => {
                let g = weights.config.layout()?;
                let projected_all = weights.input.project_staged_rows(
                    &norm,
                    batch_budget,
                    &mut sessions[0].pending,
                )?;
                let inner_all = empty(client, device, n, g.inner);
                sessions[0].pending.push(inner_all.clone());
                let params = gpu::Parameters {
                    conv_weight: &weights.conv,
                    conv_bias: weights.bias.as_ref(),
                    a_log: &weights.a_log,
                    dt_bias: &weights.dt,
                    d: &weights.d,
                    norm_gain: &weights.gain,
                };
                for (i, s) in sessions.iter_mut().enumerate() {
                    let proj_i = empty(client, device, 1, g.projected);
                    s.pending.push(proj_i.clone());
                    unsafe {
                        copy_bf16_slice_kernel::launch_unchecked::<CudaRuntime>(
                            client,
                            CubeCount::new_1d(g.projected.div_ceil(128) as u32),
                            CubeDim::new_1d(128),
                            ArrayArg::from_raw_parts(projected_all.handle.clone(), n * g.projected),
                            ArrayArg::from_raw_parts(proj_i.handle.clone(), g.projected),
                            i * g.projected,
                            0,
                            g.projected,
                        );
                    }
                    let Mixer::Mamba(m) = &mut s.layers[layer_idx].mixer else {
                        return Err("session layer kind mismatch at Mamba".into());
                    };
                    let out = gpu::chunk(
                        m.weights.config,
                        &params,
                        &proj_i,
                        m.committed.as_deref(),
                        s.limits.max_chunk_bytes,
                    )?;
                    m.staged = Some(out.state);
                    s.pending.push(out.values.clone());
                    unsafe {
                        copy_bf16_slice_kernel::launch_unchecked::<CudaRuntime>(
                            client,
                            CubeCount::new_1d(g.inner.div_ceil(128) as u32),
                            CubeDim::new_1d(128),
                            ArrayArg::from_raw_parts(out.values.handle.clone(), g.inner),
                            ArrayArg::from_raw_parts(inner_all.handle.clone(), n * g.inner),
                            0,
                            i * g.inner,
                            g.inner,
                        );
                    }
                }
                weights.output.project_staged_rows(
                    &inner_all,
                    batch_budget,
                    &mut sessions[0].pending,
                )?
            }
            MixerWeights::Attention(_) => {
                let expected_starts: Vec<usize> =
                    sessions.iter().map(|s| s.committed.len()).collect();
                let (first, rest) = sessions
                    .split_first_mut()
                    .ok_or("grouped decode requires at least one session")?;
                let held = &mut first.pending;
                let mut attns: Vec<&mut attention::Attention> = Vec::with_capacity(n);
                match &mut first.layers[layer_idx].mixer {
                    Mixer::Attention(a) => attns.push(a),
                    _ => return Err("session layer kind mismatch at Attention".into()),
                }
                for s in rest.iter_mut() {
                    match &mut s.layers[layer_idx].mixer {
                        Mixer::Attention(a) => attns.push(a),
                        _ => return Err("session layer kind mismatch at Attention".into()),
                    }
                }
                attention::Attention::enqueue_projected_batch(
                    &mut attns,
                    &norm,
                    &expected_starts,
                    batch_budget,
                    held,
                )?
            }
            MixerWeights::Moe(_) => {
                let c = checks
                    .as_ref()
                    .ok_or("missing deferred check buffer for MoE layer")?;
                let total_bytes = (moe_layers * layer_stride) as u64;
                let base = (moe_slot * layer_stride) as u64;
                let routes_slot = c
                    .clone()
                    .offset_start(base)
                    .offset_end(total_bytes - (base + routes_bytes as u64));
                let flags_slot = c
                    .clone()
                    .offset_start(base + routes_bytes as u64)
                    .offset_end(total_bytes - (base + layer_stride as u64));
                moe_slot += 1;
                let (first, rest) = sessions
                    .split_first_mut()
                    .ok_or("grouped decode requires at least one session")?;
                let held = &mut first.pending;
                let mut moes: Vec<&mut moe::Moe> = Vec::with_capacity(n);
                match &mut first.layers[layer_idx].mixer {
                    Mixer::Moe(m) => moes.push(m),
                    _ => return Err("session layer kind mismatch at MoE".into()),
                }
                for s in rest.iter_mut() {
                    match &mut s.layers[layer_idx].mixer {
                        Mixer::Moe(m) => moes.push(m),
                        _ => return Err("session layer kind mismatch at MoE".into()),
                    }
                }
                moe::Moe::forward_deferred_batch(
                    &mut moes,
                    &norm,
                    &routes_slot,
                    &flags_slot,
                    &n_rows_handle,
                    held,
                )?
            }
        };

        x = residual(&x, &y);
        sessions[0].pending.push(x.clone());

        #[cfg(test)]
        for s in sessions.iter() {
            inject(s.fault, Fault::AfterLayer(layer_idx))?;
            if s.fault == Some(Fault::PanicAfterLayer(layer_idx)) {
                panic!("injected grouped decode unwind");
            }
        }
    }

    // Batched final RMSNorm + lm_head over [1, N, H].
    let final_norm = normalized(&x, &model.final_norm, eps);
    sessions[0].pending.push(final_norm.clone());
    let logits_tensor =
        model
            .head
            .project_staged_rows(&final_norm, batch_budget, &mut sessions[0].pending)?;

    // ONE deferred completion barrier for the entire N-session step.
    let logits_raw = client
        .read_one(logits_tensor.handle.clone())
        .map_err(|e| format!("grouped decode logits read: {e:?}"))?;

    #[cfg(test)]
    if let Some(st) = stats.as_deref_mut() {
        st.sessions = n;
        st.host_fences = 1;
    }

    if let Some(c) = checks {
        // Already complete on device: the logits read above waited for everything.
        let checks_raw = client
            .read_one(c)
            .map_err(|e| format!("grouped decode deferred MoE readback: {e:?}"))?;
        for m in 0..moe_layers {
            let base = m * layer_stride;
            let routing = moe::check_deferred_batch(
                &checks_raw[base..base + routes_bytes],
                &checks_raw[base + routes_bytes..base + layer_stride],
                n,
            )
            .map_err(|e| format!("grouped decode MoE layer {m}: {e}"))?;
            #[cfg(test)]
            if let Some(st) = stats.as_deref_mut() {
                let ls = summarize_routing(&routing);
                st.total_routed_slots += ls.total_routed_slots;
                st.distinct_experts += ls.distinct_experts;
                st.experts_with_ge2_rows += ls.experts_with_ge2_rows;
                st.max_rows_per_expert = st.max_rows_per_expert.max(ls.max_rows_per_expert);
                st.grouped_moe_launches += ls.grouped_moe_launches;
                st.layers.push(ls);
            }
            let _ = routing;
        }
    }

    let vocab = model.config.vocab_size;
    let row_bytes = vocab * 2;
    if logits_raw.len() < n * row_bytes {
        return Err("short grouped decode logits read".into());
    }
    let mut all_logits = Vec::with_capacity(n);
    for i in 0..n {
        let slice = &logits_raw[i * row_bytes..(i + 1) * row_bytes];
        let values: Vec<f32> = slice
            .chunks_exact(2)
            .map(|v| bf16::from_bits(u16::from_le_bytes([v[0], v[1]])).to_f32())
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(format!("nonfinite grouped decode logits for session {i}"));
        }
        all_logits.push(values);
    }

    // Stream is already fenced by `read_one` above; advance Attention and clear
    // deferred MoE poison flags across every participating session.
    for s in sessions.iter_mut() {
        for (_layer_idx, layer) in s.layers.iter_mut().enumerate() {
            match &mut layer.mixer {
                Mixer::Attention(a) => {
                    a.commit_after_fence()?;
                    #[cfg(test)]
                    inject(s.fault, Fault::AfterCommit(_layer_idx))?;
                }
                Mixer::Moe(m) => m.complete_deferred(),
                Mixer::Mamba(_) => {}
            }
        }
    }

    Ok(all_logits)
}

#[cube(launch_unchecked)]
fn copy_bf16_slice_kernel(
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Host reference of the exact device `schedule_batch_kernel` algorithm for
    /// unit-testing grouping, ascending expert order, overlap counts, and
    /// canonical per-token slot mapping without CUDA.
    struct HostBatchPlan {
        active_count: usize,
        group_expert: Vec<u32>,
        group_offset: Vec<u32>,
        group_len: Vec<u32>,
        slot_token: Vec<u32>,
        slot_expert: Vec<u32>,
        slot_weight: Vec<f32>,
        tok_rows: Vec<u32>,
    }

    fn host_schedule_batch(routes: &[[(u32, f32); moe::TOP_K]]) -> HostBatchPlan {
        let n = routes.len();
        let mut sorted: Vec<[(u32, f32); moe::TOP_K]> = routes.to_vec();
        for row in &mut sorted {
            row.sort_by_key(|&(e, _)| e);
        }
        let mut group_expert = Vec::new();
        let mut group_offset = Vec::new();
        let mut group_len = Vec::new();
        let mut slot_token = vec![0u32; n * moe::TOP_K];
        let mut slot_expert = vec![0u32; n * moe::TOP_K];
        let mut slot_weight = vec![0.0f32; n * moe::TOP_K];
        let mut tok_rows = vec![0u32; n * moe::TOP_K];

        let mut offset = 0u32;
        for e in 0..moe::EXPERTS as u32 {
            let mut cnt = 0u32;
            for (t, row) in sorted.iter().enumerate() {
                for (j, &(id, w)) in row.iter().enumerate() {
                    if id == e {
                        let slot = (offset + cnt) as usize;
                        slot_token[slot] = t as u32;
                        slot_expert[slot] = e;
                        slot_weight[slot] = w;
                        tok_rows[t * moe::TOP_K + j] = slot as u32;
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                group_expert.push(e);
                group_offset.push(offset);
                group_len.push(cnt);
                offset += cnt;
            }
        }
        HostBatchPlan {
            active_count: group_expert.len(),
            group_expert,
            group_offset,
            group_len,
            slot_token,
            slot_expert,
            slot_weight,
            tok_rows,
        }
    }

    #[test]
    fn grouped_batch_identity_refuses_empty_oversized_mismatched_and_duplicate() {
        let s0 = StreamId::current();
        assert!(validate_batch_identity(&[], &[], &[], 0).is_err());
        assert!(validate_batch_identity(
            &[1; MAX_GROUPED_BATCH + 1],
            &[s0; MAX_GROUPED_BATCH + 1],
            &(0..MAX_GROUPED_BATCH + 1).collect::<Vec<_>>(),
            MAX_GROUPED_BATCH + 1,
        )
        .is_err());
        // Token count mismatch
        assert!(validate_batch_identity(&[1, 1], &[s0, s0], &[10, 20], 1).is_err());
        // Mismatched shared bank
        assert!(validate_batch_identity(&[1, 2], &[s0, s0], &[10, 20], 2).is_err());
        // Duplicate session owner
        assert!(validate_batch_identity(&[1, 1], &[s0, s0], &[10, 10], 2).is_err());
        // Valid N=1..=16
        for n in 1..=MAX_GROUPED_BATCH {
            let banks = vec![7usize; n];
            let streams = vec![s0; n];
            let owners: Vec<usize> = (100..100 + n).collect();
            assert!(validate_batch_identity(&banks, &streams, &owners, n).is_ok());
        }
    }

    #[test]
    fn grouped_execution_health_latches_terminally_on_drop_and_unwind() {
        let health = ExecutionHealth::default();
        assert!(health.check().is_ok());
        health.dispatch().complete();
        assert!(health.check().is_ok());

        // Dropping an uncompleted DispatchHealth (error or unwind) latches terminally.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = health.dispatch();
            panic!("simulated mid-step unwind");
        }));
        assert!(panicked.is_err());
        assert!(health.check().is_err());

        // Terminal: even a later completed guard cannot clear the latch.
        health.dispatch().complete();
        assert!(health.check().is_err());
    }

    #[test]
    fn grouped_host_schedule_preserves_canonical_ascending_order_and_overlap() {
        let mut r0 = [(0u32, 0.0f32); moe::TOP_K];
        let mut r1 = [(0u32, 0.0f32); moe::TOP_K];
        for j in 0..moe::TOP_K {
            // Unsorted input order with 6 overlapping experts (0..6).
            r0[j] = ((moe::TOP_K - 1 - j) as u32, (j + 1) as f32 * 0.1);
            let e1 = if j < 6 { j as u32 } else { (100 + j) as u32 };
            r1[j] = (e1, (j + 1) as f32 * 0.2);
        }
        let plan = host_schedule_batch(&[r0, r1]);
        assert_eq!(plan.active_count, 2 * moe::TOP_K - 6);
        assert!(plan.group_expert.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(plan.group_offset[0], 0);
        for g in 1..plan.active_count {
            assert_eq!(
                plan.group_offset[g],
                plan.group_offset[g - 1] + plan.group_len[g - 1]
            );
        }
        assert_eq!(plan.group_len.iter().sum::<u32>() as usize, 2 * moe::TOP_K);
        assert_eq!(plan.group_len.iter().filter(|&&c| c >= 2).count(), 6);
        assert_eq!(*plan.group_len.iter().max().unwrap(), 2);

        // Verify every token's tok_rows walks strictly ascending expert IDs
        // and recovers its exact weight.
        for t in 0..2 {
            let mut prev_e = None;
            for j in 0..moe::TOP_K {
                let slot = plan.tok_rows[t * moe::TOP_K + j] as usize;
                assert_eq!(plan.slot_token[slot] as usize, t);
                let e = plan.slot_expert[slot];
                if let Some(pe) = prev_e {
                    assert!(e > pe);
                }
                prev_e = Some(e);
                assert!(plan.slot_weight[slot] > 0.0);
            }
        }
    }

    #[test]
    fn grouped_deferred_batch_layout_is_256b_aligned_for_all_n() {
        for n in 1..=MAX_GROUPED_BATCH {
            let (r, f, s) = moe::deferred_batch_layout(n);
            assert_eq!(r % 256, 0);
            assert_eq!(f % 256, 0);
            assert_eq!(s, r + f);
            assert!(r >= n * 47 * 4);
            assert!(f >= n * 4);
            assert!(moe::batch_working_bytes(n).unwrap() > 0);
        }
        assert!(moe::batch_working_bytes(0).is_err());
        assert!(moe::batch_working_bytes(MAX_GROUPED_BATCH + 1).is_err());
    }
}
