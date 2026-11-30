//! Up to four private prompt chunks meet only at their shared expert bank.
use super::*;

/// Observed dispatch membership, not a prediction from the prompt lengths.
#[derive(Clone, Debug, Default)]
pub struct PrefillLayerStats {
    pub layer: usize,
    pub routed_rows: usize,
    pub active_experts: usize,
    pub shared_experts: usize,
    pub expert_tiles: usize,
    pub cross_session_tiles: usize,
}

#[derive(Clone, Debug, Default)]
pub struct GroupedPrefillStats {
    pub tokens: Vec<usize>,
    pub layers: Vec<PrefillLayerStats>,
    pub working_bytes: usize,
}

/// Advance one to four text-only prompt chunks. Each chunk is independently
/// bounded by `next_prefill_chunk_len`, including its next pending seal.
/// One owner uses the unchanged single-session path. Multiple owners share expert
/// tiles, while attention positions, KV, recurrent state and seals stay private.
/// Cancellation belongs between completed calls. Preflight errors mutate
/// nothing; any error or unwind after dispatch terminally stops the shared bank.
pub fn prefill_grouped<S: BlobStoreGet>(
    sessions: &mut [&mut Session<S>],
    chunks: &[&[u32]],
    compute_logits: &[bool],
) -> Result<GroupedPrefillStats> {
    let n = sessions.len();
    if !(1..=4).contains(&n) || chunks.len() != n || compute_logits.len() != n {
        return Err("grouped prefill requires one to four matching owners/chunks/flags".into());
    }
    let model = sessions[0].model.clone();
    model.health.check()?;
    let stream = sessions[0].stream;
    let mut budget = 0usize;
    let mut working = 0usize;
    let mut stats = GroupedPrefillStats::default();
    for (s, ids) in sessions.iter().zip(chunks) {
        if !Arc::ptr_eq(&s.model, &model) || s.stream != stream {
            return Err("grouped prefill requires one uploaded model and stream".into());
        }
        if s.status() != Status::Ready || s.span_pending.is_some() {
            return Err("grouped prefill requires ready owners without pending spans".into());
        }
        s.preflight(ids, &[], false)?;
        working = add(working, s.chunk_bytes(ids.len())?)?;
        budget = add(budget, s.limits.max_chunk_bytes)?;
        stats.tokens.push(ids.len());
    }
    if n == 1 {
        sessions[0].prefill_chunk_ids(chunks[0], compute_logits[0])?;
        stats.working_bytes = working;
        return Ok(stats);
    }
    // Every expert tile is retained until its MoE layer completes. Account
    // for all selected rows, padding each expert tile to a 16-row MMA tile,
    // plus the pooled latent/accumulator and their copies. Existing per-owner
    // chunk inventories cover stateful layers, routing and shared experts.
    let rows = stats.tokens.iter().sum::<usize>();
    let padded_slots = add(rows * moe::TOP_K, moe::EXPERTS * 15)?;
    let expert_row_bytes =
        4 * moe::LATENT + 4 * moe::INTERMEDIATE + 9 * (moe::LATENT + moe::INTERMEDIATE) / 16 + 8;
    working = add(working, bytes(&[padded_slots], expert_row_bytes)?)?;
    working = add(working, bytes(&[rows, moe::LATENT], 12)?)?;
    if working > budget {
        return Err("grouped prefill exceeds aggregate transient allowance".into());
    }
    stats.working_bytes = working;
    stream.executes(|| {
        let health = model.health.dispatch();
        for s in sessions.iter_mut() {
            s.status = Status::Poisoned;
        }
        let result = run_group(sessions, chunks, compute_logits, &mut stats);
        match result {
            Ok(()) => {
                health.complete();
                Ok(stats)
            }
            Err(error) => {
                let fence = sessions[0].fence();
                for s in sessions.iter_mut() {
                    s.invalidate();
                }
                match fence {
                    Ok(()) => Err(error),
                    Err(e) => Err(format!("{error}; grouped prefill drain: {e}")),
                }
            }
        }
    })
}

fn run_group<S: BlobStoreGet>(
    sessions: &mut [&mut Session<S>],
    chunks: &[&[u32]],
    logits: &[bool],
    stats: &mut GroupedPrefillStats,
) -> Result<()> {
    let mut hidden = Vec::new();
    for (s, ids) in sessions.iter_mut().zip(chunks) {
        let t = ids.len();
        let handle = s.model.client.create_from_slice(u32::as_bytes(ids));
        s.pending.push(CudaTensor::new_contiguous(
            s.model.client.clone(),
            s.model.device.clone(),
            [t].into(),
            handle.clone(),
            DType::U32,
        ));
        let x = empty(&s.model.client, &s.model.device, t, H);
        s.pending.push(x.clone());
        unsafe {
            embedding_kernel::launch_unchecked::<CudaRuntime>(
                &s.model.client,
                CubeCount::new_1d((t * H).div_ceil(128) as u32),
                CubeDim::new_1d(128),
                ArrayArg::from_raw_parts(handle, t),
                ArrayArg::from_raw_parts(
                    s.model.embedding.handle.clone(),
                    s.model.config.vocab_size * H,
                ),
                ArrayArg::from_raw_parts(x.handle.clone(), t * H),
                t * H,
            );
        }
        hidden.push(x);
    }
    for index in 0..sessions[0].layers.len() {
        if matches!(sessions[0].layers[index].mixer, Mixer::Moe(_)) {
            hidden = shared_moe(sessions, &hidden, index, stats)?;
        } else {
            for (s, x) in sessions.iter_mut().zip(hidden.iter_mut()) {
                *x = enqueue_layer_tile(
                    &mut s.layers[index],
                    x,
                    s.committed.len(),
                    s.limits,
                    s.model.config.layer_norm_epsilon as f32,
                    &mut s.pending,
                    None,
                    #[cfg(feature = "nemotron-timing")]
                    None,
                )?;
            }
        }
        #[cfg(test)]
        for s in sessions.iter() {
            inject(s.fault, Fault::AfterLayer(index))?;
            if s.fault == Some(Fault::PanicAfterLayer(index)) {
                panic!("injected grouped prefill unwind");
            }
        }
        sessions[0].fence()?;
        // Keep the next layer's inputs owned even through unwind. Private
        // state remains staged and unavailable until the whole group succeeds.
        for (s, x) in sessions.iter_mut().zip(&hidden) {
            s.pending.clear();
            s.pending.push(x.clone());
        }
    }
    let mut outputs = Vec::new();
    for (((s, x), ids), requested) in sessions.iter_mut().zip(&hidden).zip(chunks).zip(logits) {
        let seal = s.pending_seals.first().copied() == Some(s.committed.len() + ids.len());
        outputs.push(if *requested || seal {
            s.project_last_logits(x)?
        } else {
            Vec::new()
        });
    }
    sessions[0].fence()?;
    for s in sessions.iter_mut() {
        for layer in &mut s.layers {
            if let Mixer::Attention(a) = &mut layer.mixer {
                a.commit()?;
            }
        }
    }
    for ((s, ids), values) in sessions.iter_mut().zip(chunks).zip(outputs) {
        for layer in &mut s.layers {
            if let Mixer::Mamba(m) = &mut layer.mixer {
                m.committed = m.staged.take().map(Arc::new);
            }
        }
        s.committed.extend_from_slice(ids);
        s.logits = values;
        s.status = Status::Ready;
    }
    // The completed fence permits retiring scratch; the prefix publisher
    // requires this ordinary completed-boundary invariant before sealing.
    for s in sessions.iter_mut() {
        s.pending.clear();
    }
    for s in sessions.iter_mut() {
        s.publish_seed_if_complete()?;
    }
    Ok(())
}

fn shared_moe<S: BlobStoreGet>(
    sessions: &mut [&mut Session<S>],
    hidden: &[CudaTensor],
    index: usize,
    stats: &mut GroupedPrefillStats,
) -> Result<Vec<CudaTensor>> {
    let counts: Vec<_> = hidden
        .iter()
        .map(|x| x.meta.shape().as_slice()[1])
        .collect();
    let total: usize = counts.iter().sum();
    let mut routes = Routes::new(total)?;
    let latent = tensor(
        &sessions[0].model.client,
        &sessions[0].model.device,
        total,
        moe::LATENT,
        DType::BF16,
    )?;
    let accumulator = tensor(
        &sessions[0].model.client,
        &sessions[0].model.device,
        total,
        moe::LATENT,
        DType::F32,
    )?;
    sessions[0]
        .pending
        .extend([latent.clone(), accumulator.clone()]);
    let mut norms = Vec::new();
    let mut offset = 0;
    for (s, x) in sessions.iter_mut().zip(hidden) {
        let norm = normalized(
            x,
            &s.layers[index].norm,
            s.model.config.layer_norm_epsilon as f32,
        );
        s.pending.push(norm.clone());
        let Mixer::Moe(m) = &mut s.layers[index].mixer else {
            unreachable!()
        };
        m.prefill_begin()?;
        let (routing, tile) = m.prefill_route(&norm, &mut s.pending)?;
        let t = routing.tokens;
        routes.append(routing)?;
        copy_rows(&tile, &latent, 0, offset, t)?;
        offset += t;
        norms.push(norm);
    }
    unsafe {
        zero_rows::launch_unchecked::<CudaRuntime>(
            &sessions[0].model.client,
            CubeCount::new_1d((total * moe::LATENT).div_ceil(128) as u32),
            CubeDim::new_1d(128),
            ArrayArg::from_raw_parts(accumulator.handle.clone(), total * moe::LATENT),
            0,
            total * moe::LATENT,
        );
    }
    let mut layer_stats = PrefillLayerStats {
        layer: index,
        routed_rows: total * moe::TOP_K,
        ..Default::default()
    };
    let s = &mut sessions[0];
    let Mixer::Moe(m) = &s.layers[index].mixer else {
        unreachable!()
    };
    for expert in 0..moe::EXPERTS {
        let rows: Vec<_> = routes.rows(expert).collect();
        if rows.is_empty() {
            continue;
        }
        layer_stats.active_experts += 1;
        layer_stats.shared_experts += usize::from(crosses_owner_boundary(&rows, &counts));
        for tile in rows.chunks(MAX_CHUNK) {
            layer_stats.expert_tiles += 1;
            layer_stats.cross_session_tiles += usize::from(crosses_owner_boundary(tile, &counts));
            m.prefill_expert_tile(expert, &latent, &accumulator, tile, &mut s.pending)?;
        }
    }
    let mut result = Vec::new();
    offset = 0;
    for ((s, norm), (x, &count)) in sessions
        .iter_mut()
        .zip(norms)
        .zip(hidden.iter().zip(&counts))
    {
        let combined = copied_tile(&accumulator, offset, count, &mut s.pending)?;
        let Mixer::Moe(m) = &mut s.layers[index].mixer else {
            unreachable!()
        };
        let out = m.prefill_finish(&norm, &combined, &mut s.pending)?;
        let out = residual(x, &out);
        s.pending.push(out.clone());
        m.prefill_done();
        result.push(out);
        offset += count;
    }
    stats.layers.push(layer_stats);
    Ok(result)
}

// Routes yields strictly increasing pooled row indices. A tile spans owners
// exactly when some private chunk boundary lies between its first and last row.
fn crosses_owner_boundary(rows: &[(i32, f32)], counts: &[usize]) -> bool {
    let (Some(first), Some(last)) = (rows.first(), rows.last()) else {
        return false;
    };
    let mut boundary = 0;
    counts
        .iter()
        .take(counts.len().saturating_sub(1))
        .any(|&count| {
            boundary += count;
            (first.0 as usize) < boundary && (last.0 as usize) >= boundary
        })
}

#[test]
fn later_owner_boundaries_count_without_the_first_owner() {
    let counts = [256, 128, 256, 64];
    assert!(crosses_owner_boundary(&[(383, 1.0), (384, 1.0)], &counts));
    assert!(crosses_owner_boundary(&[(639, 1.0), (640, 1.0)], &counts));
    assert!(crosses_owner_boundary(&[(255, 1.0), (640, 1.0)], &counts));
    assert!(!crosses_owner_boundary(&[(384, 1.0), (639, 1.0)], &counts));
    assert!(!crosses_owner_boundary(&[(640, 1.0)], &counts));
    assert!(!crosses_owner_boundary(&[], &counts));
}
