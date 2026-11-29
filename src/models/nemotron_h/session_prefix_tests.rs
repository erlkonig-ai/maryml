//! Tiny synthetic hybrid only. These tests do not open a checkpoint or certify
//! whole-model numerics, simultaneous kernels, throughput or physical admission.
use super::*;

#[test]
#[ignore = "reserved CUDA: synthetic prefix fork/restore/segmented parity, no checkpoint"]
fn session_gpu_prefix_forks_restore_and_keep_independent_suffixes() {
    let (snapshot, source, layers) = fixture();
    let l = limits();
    let o = resident_ownership(&config(), l).unwrap();
    // Conservative logical live payload bound: two fixed uploads (each with its
    // expert bank), six private states, one extra saved state, and one active
    // chunk. Runtime/JIT pool reservation and host source bytes are outside.
    assert!(2 * o.fixed_model_bytes + 7 * o.private_state_bytes + l.max_chunk_bytes < 4 << 30);
    let mut parent = Session::from_snapshot_seed(
        snapshot.clone(),
        source,
        &layers,
        CudaDevice { index: 0 },
        l,
        &[1, 5, 7],
    )
    .unwrap();
    assert_eq!(
        parent.prefix_ownership().unwrap().private_kv_bytes,
        3 * attention::KV_ROW_BYTES
    );
    assert!(parent.saved_prefix().is_none());
    assert!(parent.append_ids(&[1, 5, 6]).is_err());
    assert!(parent.committed_ids().is_empty());
    assert_eq!(
        parent.prefill_ids(&[1, 5, 7, 3], &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    let model = parent.device_model().clone();
    let saved = parent.saved_prefix().unwrap().clone();
    assert_eq!(saved.token_ids(), [1, 5, 7]);
    assert_eq!(
        parent.prefix_ownership().unwrap().shared_kv_bytes,
        3 * attention::KV_ROW_BYTES
    );
    assert_eq!(
        parent.prefix_ownership().unwrap().private_kv_bytes,
        5 * attention::KV_ROW_BYTES
    );
    let mut a = Session::from_prefix(model.clone(), saved.clone(), l).unwrap();
    let mut b = Session::from_prefix(model.clone(), saved.clone(), l).unwrap();
    let boundary = state_bytes(&a);
    let boundary_logits = a.last_logits().unwrap().values.to_vec();
    assert_eq!(a.prefix_ownership().unwrap().private_mamba_bytes, 0);
    a.append_ids(&[4, 6]).unwrap();
    let a_state = state_bytes(&a);
    let a_logits = a.last_logits().unwrap().values.to_vec();
    b.append_ids(&[9]).unwrap();
    assert_eq!(
        state_bytes(&a),
        a_state,
        "another fork cannot overwrite private state"
    );
    assert_eq!(a.last_logits().unwrap().values, a_logits);
    assert!(a.prefix_ownership().unwrap().private_mamba_bytes > 0);
    let b_state = state_bytes(&b);
    let b_logits = b.last_logits().unwrap().values.to_vec();
    a.restore_prefix().unwrap();
    assert_eq!(state_bytes(&a), boundary);
    assert_eq!(a.last_logits().unwrap().values, boundary_logits);
    a.append_ids(&[9]).unwrap();
    assert_eq!(state_bytes(&a), b_state);
    assert_eq!(a.last_logits().unwrap().values, b_logits);
    a.reset_for_prompt(&[1, 5, 7]).unwrap();
    assert_eq!(a.committed_ids(), [1, 5, 7]);
    assert_eq!(a.last_logits().unwrap().values, boundary_logits);
    assert!(a.reset_for_prompt(&[32]).is_err()); // validation before mutation
    assert_eq!(state_bytes(&a), boundary);
    for fault in [Fault::AfterLayer(1), Fault::PanicAfterLayer(1)] {
        a.fault = Some(fault);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            a.append_ids(&[9]).map(|_| ())
        }));
        if fault == Fault::PanicAfterLayer(1) {
            assert!(result.is_err());
        } else {
            assert!(result.unwrap().is_err());
        }
        assert_eq!(a.status(), Status::Poisoned);
        assert!(a.saved_prefix().is_none() && !a.pending.is_empty());
        let held = a.pending.len();
        a.fault = Some(Fault::Reset);
        assert!(a.restore_prefix().is_err());
        assert_eq!(a.pending.len(), held, "uncertain restore retains operands");
        a.fault = None;
        a.restore_prefix().unwrap();
        assert_eq!(state_bytes(&a), boundary);
    }

    // A later Mamba state cannot serve a shorter common prefix. Miss restores
    // genuinely empty full-capacity storage, not a C-P buffer labelled C.
    b.reset_for_prompt(&[1, 5]).unwrap();
    assert!(b.saved_prefix().is_none() && b.committed_ids().is_empty());
    assert_eq!(
        b.prefix_ownership().unwrap().private_kv_bytes,
        8 * attention::KV_ROW_BYTES
    );
    b.append_ids(&[1, 5, 7, 9]).unwrap();
    for (&reference, &segmented) in b.last_logits().unwrap().values.iter().zip(&b_logits) {
        assert!((reference - segmented).abs() <= 0.02 + 0.02 * reference.abs());
    }
    // One-run versus two-run grouping is a numerical comparison, not a claim
    // of bitwise equality. Same-layout forks above compare exact state/output.
    let mut full =
        Session::from_prefix(model.clone(), saved.clone(), Limits { capacity: 3, ..l }).unwrap();
    assert_eq!(full.prefix_ownership().unwrap().private_kv_bytes, 0);
    assert_eq!(full.last_logits().unwrap().values, boundary_logits);
    assert!(full.append_ids(&[2]).is_err());
    full.reset().unwrap();
    assert_eq!(
        full.prefix_ownership().unwrap().private_kv_bytes,
        3 * attention::KV_ROW_BYTES
    );
    full.append_ids(&[2, 3, 4]).unwrap();
    drop(full);

    let other =
        Session::from_snapshot(snapshot, source, &layers, CudaDevice { index: 0 }, l).unwrap();
    // Same source labels and device are insufficient: this is another uploaded
    // model owner. Rejection precedes any new fork allocation.
    assert!(!saved.compatible_with(other.device_model()));
    assert!(Session::from_prefix(other.device_model().clone(), saved.clone(), l).is_err());
    drop(other);
    drop(parent);
    drop(b);
    let origin = a.stream;
    let a = std::thread::spawn(move || {
        let caller = StreamId::current();
        assert_ne!(caller, origin);
        a.restore_prefix().unwrap();
        a.append_ids(&[9]).unwrap();
        assert_eq!(
            StreamId::current(),
            caller,
            "stream binding restores the caller"
        );
        a
    })
    .join()
    .unwrap();
    assert_eq!(state_bytes(&a), b_state);
    drop(a);
    let mut survivor = Session::from_prefix(model, saved, l).unwrap();
    survivor.append_ids(&[9]).unwrap();
    assert_eq!(survivor.last_logits().unwrap().values, b_logits);
}

#[test]
#[ignore = "reserved CUDA: synthetic cancelled/failed seed and origin rejection; no checkpoint"]
fn session_gpu_prefix_never_publishes_partial_or_failed_completion() {
    let l = Limits {
        capacity: 512,
        ..limits()
    };
    let mut c = config();
    c.max_position_embeddings = 512;
    let o = resident_ownership(&c, l).unwrap();
    assert!(o.fixed_model_bytes + 2 * o.private_state_bytes + l.max_chunk_bytes < 2 << 30);
    let (snapshot, source, layers) = fixture_capacity(512);
    let ids: Vec<_> = (0..257).map(|i| (i % 31) as u32).collect();
    let mut session =
        Session::from_snapshot_seed(snapshot, source, &layers, CudaDevice { index: 0 }, l, &ids)
            .unwrap();
    assert_eq!(
        session.prefill_ids(&ids, &mut || true).unwrap(),
        PrefillOutcome::Cancelled
    );
    assert!(session.saved_prefix().is_none());
    assert_eq!(session.status(), Status::Ready);
    let mut calls = 0;
    assert_eq!(
        session
            .prefill_ids(&ids, &mut || {
                calls += 1;
                calls >= 6
            })
            .unwrap(),
        PrefillOutcome::Cancelled
    );
    assert_eq!(session.status(), Status::Poisoned);
    assert!(session.saved_prefix().is_none() && session.span_pending.is_some());
    let model = session.device_model().clone();
    session.reset().unwrap();
    drop(session);
    // The last callback for an exact >256-token seed is the post-span check.
    // Count it on this same deterministic fixture instead of guessing a tile or
    // expert-loop count. Cancel exactly there on a fresh owner: the completely
    // fenced seed is retained, but the operation still reports cancellation.
    let mut completed = Session::from_device_model_seed(model.clone(), l, &ids).unwrap();
    let mut checkpoints = 0;
    assert_eq!(
        completed
            .prefill_ids(&ids, &mut || {
                checkpoints += 1;
                false
            })
            .unwrap(),
        PrefillOutcome::Completed
    );
    let boundary_logits = completed.last_logits().unwrap().values.to_vec();
    assert!(completed.saved_prefix().is_some() && checkpoints > 2);
    drop(completed);
    let mut resumed = Session::from_device_model_seed(model.clone(), l, &ids).unwrap();
    let mut visits = 0;
    assert_eq!(
        resumed
            .prefill_ids(&ids, &mut || {
                visits += 1;
                visits == checkpoints
            })
            .unwrap(),
        PrefillOutcome::Cancelled
    );
    assert_eq!(visits, checkpoints);
    assert_eq!(resumed.status(), Status::Ready);
    assert_eq!(resumed.committed_ids(), ids);
    assert!(resumed.saved_prefix().is_some() && resumed.can_reuse_prefix(&ids));
    assert_eq!(resumed.last_logits().unwrap().values, boundary_logits);
    // Exact-seed resume skips prefill in generation. Its next decode append
    // must have real C-P storage and cannot hit "crosses prepared prefix".
    resumed.append_ids(&[9]).unwrap();
    assert_eq!(resumed.committed_ids().len(), ids.len() + 1);
    drop(resumed);
    for fault in [Fault::AfterLayer(1), Fault::PanicAfterLayer(1)] {
        let mut failed = Session::from_device_model_seed(model.clone(), l, &ids).unwrap();
        failed.fault = Some(fault);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            failed.prefill_ids(&ids, &mut || false)
        }));
        if fault == Fault::PanicAfterLayer(1) {
            assert!(result.is_err());
        } else {
            assert!(result.unwrap().is_err());
        }
        assert!(failed.saved_prefix().is_none());
        assert_eq!(failed.status(), Status::Poisoned);
        assert!(failed.span_pending.is_some());
        failed.fault = Some(Fault::Reset);
        assert!(failed.reset().is_err());
        assert!(failed.span_pending.is_some());
        failed.fault = None;
        failed.reset().unwrap();
    }
    // A checked UnsupportedStrides rejection on an existing valid buffer,
    // queued exactly before prefix publication's origin fence. No invalid
    // pointer/OOB copy and no inference after this terminal observation.
    let mut failed = Session::from_device_model_seed(model, l, &[1, 5, 7]).unwrap();
    failed.fault = Some(Fault::PrefixUpload);
    let error = failed.prefill_ids(&[1, 5, 7], &mut || false).unwrap_err();
    assert!(error.contains("session CUDA completion"));
    assert!(failed.saved_prefix().is_none());
    assert_eq!(failed.status(), Status::Poisoned);
}

#[test]
#[ignore = "reserved CUDA: synthetic in-place reseal against a fresh seeded owner, bit for bit; no checkpoint"]
fn session_gpu_reseal_in_place_equals_a_fresh_seeded_owner() {
    let (snapshot, source, layers) = fixture();
    let l = limits();
    let mut s = Session::from_snapshot_seed(
        snapshot,
        source,
        &layers,
        CudaDevice { index: 0 },
        l,
        &[1, 5, 7],
    )
    .unwrap();
    assert_eq!(
        s.prefill_ids(&[1, 5, 7, 3], &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    let model = s.device_model().clone();
    // A young-region change: the head [1, 5, 7] restores, whatever the seal.
    assert_eq!(
        s.reset_for_prompt_sealed(&[1, 5, 7, 4, 2], &[3]).unwrap(),
        PromptReset::Restored {
            tokens: 3,
            seals: vec![]
        }
    );
    assert_eq!(s.committed_ids(), [1, 5, 7]);
    s.append_ids(&[4, 2]).unwrap();
    // A head change: cleared, with the new head pending as the seed. Only its
    // P rows are reserved, exactly as for a startup seed.
    assert_eq!(
        s.reset_for_prompt_sealed(&[1, 6, 7, 4, 2], &[3]).unwrap(),
        PromptReset::Resealed { seals: vec![3] }
    );
    assert!(s.saved_prefix().is_none() && s.committed_ids().is_empty());
    assert_eq!(
        s.prefix_ownership().unwrap().private_kv_bytes,
        3 * attention::KV_ROW_BYTES
    );
    assert!(
        s.append_ids(&[1, 6, 6]).is_err(),
        "the pending seed admits only its own IDs"
    );
    assert_eq!(
        s.prefill_ids(&[1, 6, 7, 4, 2], &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(s.saved_prefix().unwrap().token_ids(), [1, 6, 7]);
    let (resealed_state, resealed_logits) =
        (state_bytes(&s), s.last_logits().unwrap().values.to_vec());
    // Reference: a FRESH seeded owner on the same uploaded model, same spans.
    let mut r = Session::from_device_model_seed(model.clone(), l, &[1, 6, 7]).unwrap();
    assert_eq!(
        r.prefill_ids(&[1, 6, 7, 4, 2], &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(
        state_bytes(&r),
        resealed_state,
        "in-place reseal state is bit-identical"
    );
    assert_eq!(r.last_logits().unwrap().values, resealed_logits);
    assert_eq!(s.prefix_ownership().unwrap(), r.prefix_ownership().unwrap());
    // The resealed prefix then restores to the reference boundary exactly.
    assert_eq!(
        s.reset_for_prompt_sealed(&[1, 6, 7, 9], &[3]).unwrap(),
        PromptReset::Restored {
            tokens: 3,
            seals: vec![]
        }
    );
    r.restore_prefix().unwrap();
    assert_eq!(state_bytes(&s), state_bytes(&r));
    assert_eq!(
        s.last_logits().unwrap().values,
        r.last_logits().unwrap().values
    );
    s.append_ids(&[9]).unwrap();
    r.append_ids(&[9]).unwrap();
    assert_eq!(
        s.last_logits().unwrap().values,
        r.last_logits().unwrap().values
    );
    // An owner admitted unseeded never reseals: its reservation never priced it.
    let mut plain = Session::from_device_model(model, l).unwrap();
    plain.append_ids(&[1, 5]).unwrap();
    assert_eq!(
        plain.reset_for_prompt_sealed(&[2, 2, 2, 4], &[3]).unwrap(),
        PromptReset::Cleared
    );
    assert!(plain.saved_prefix().is_none() && plain.committed_ids().is_empty());
    assert_eq!(
        plain.prefix_ownership().unwrap().private_kv_bytes,
        8 * attention::KV_ROW_BYTES
    );
    // Validation precedes mutation.
    assert!(s.reset_for_prompt_sealed(&[32], &[1]).is_err());
    assert_eq!(s.committed_ids(), [1, 6, 7, 9]);
}

fn greedy_argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap()
}

fn assert_logits_parity(reference: &[f32], candidate: &[f32], label: &str) -> f32 {
    assert_eq!(reference.len(), candidate.len(), "{label}: len mismatch");
    let mut max_diff = 0.0f32;
    for (&r, &c) in reference.iter().zip(candidate) {
        let diff = (r - c).abs();
        max_diff = max_diff.max(diff);
        assert!(
            diff <= 0.02 + 0.02 * r.abs(),
            "{label}: ref={r} cand={c} diff={diff}"
        );
    }
    assert_eq!(
        greedy_argmax(reference),
        greedy_argmax(candidate),
        "{label}: greedy argmax mismatch"
    );
    max_diff
}

#[test]
#[ignore = "reserved CUDA: 1-segment segmented KV equals single prefix and fresh unseeded owner (text + multimodal)"]
fn session_gpu_multiseal_one_segment_matches_single_prefix_and_fresh_owner() {
    let l = Limits {
        capacity: 24,
        ..limits()
    };
    let (snapshot, source, layers) = fixture_capacity(l.capacity);
    let device = CudaDevice { index: 0 };
    let mut fresh = Session::from_snapshot(snapshot, source, &layers, device.clone(), l).unwrap();
    let model = fresh.device_model().clone();

    // Text prompt: fresh vs single-seed vs 1-element seeds slice.
    let text_prompt = [1u32, 5, 7, 3, 2, 9, 4, 6, 8, 10];
    assert_eq!(
        fresh.prefill_ids(&text_prompt, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    let fresh_text_logits = fresh.last_logits().unwrap().values.to_vec();

    let mut single = Session::from_device_model_seed(model.clone(), l, &text_prompt[..6]).unwrap();
    assert_eq!(
        single.prefill_ids(&text_prompt, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    let mut seg1 =
        Session::from_device_model_seeds(model.clone(), l, &text_prompt[..6], &[6]).unwrap();
    assert_eq!(
        seg1.prefill_ids(&text_prompt, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(state_bytes(&single), state_bytes(&seg1));
    assert_eq!(
        single.last_logits().unwrap().values,
        seg1.last_logits().unwrap().values
    );
    assert_logits_parity(
        &fresh_text_logits,
        seg1.last_logits().unwrap().values,
        "text 1-segment vs fresh",
    );

    // Multimodal prompt: fresh vs single-seed vs 1-element seeds slice.
    let img_a = upload_bf16_image_tensor(&device, 2, H, 11);
    let digest_a = [0x21u8; 32];
    let mm_prompt = [
        1u32,
        IMG_CONTEXT_TOKEN_ID,
        IMG_CONTEXT_TOKEN_ID,
        4,
        5,
        6,
        7,
        8,
    ];
    let span_a = RenderedImageSpan {
        start: 1,
        len: 2,
        digest: digest_a,
    };
    let emb_a = [ImageEmbedding {
        start: 1,
        digest: digest_a,
        embeddings: &img_a,
    }];
    fresh.reset().unwrap();
    assert_eq!(
        fresh
            .prefill_ids_with_images(&mm_prompt, &emb_a, &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    let fresh_mm_logits = fresh.last_logits().unwrap().values.to_vec();

    let mut mm_single =
        Session::from_device_model_multimodal_seed(model.clone(), l, &mm_prompt[..5], &[span_a])
            .unwrap();
    assert_eq!(
        mm_single
            .prefill_ids_with_images(&mm_prompt, &emb_a, &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    let mut mm_seg1 =
        Session::from_device_model_multimodal_seeds(model, l, &mm_prompt[..5], &[span_a], &[5])
            .unwrap();
    assert_eq!(
        mm_seg1
            .prefill_ids_with_images(&mm_prompt, &emb_a, &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(state_bytes(&mm_single), state_bytes(&mm_seg1));
    assert_eq!(
        mm_single.last_logits().unwrap().values,
        mm_seg1.last_logits().unwrap().values
    );
    assert_logits_parity(
        &fresh_mm_logits,
        mm_seg1.last_logits().unwrap().values,
        "multimodal 1-segment vs fresh",
    );
}

#[test]
#[ignore = "reserved CUDA: 3-boundary young/mid/old edits and single-head vs per-level comparison"]
fn session_gpu_multiseal_three_level_edits_and_single_head_comparison() {
    let l = Limits {
        capacity: 32,
        ..limits()
    };
    let (snapshot, source, layers) = fixture_capacity(l.capacity);
    let device = CudaDevice { index: 0 };
    let mut fresh = Session::from_snapshot(snapshot, source, &layers, device, l).unwrap();
    let model = fresh.device_model().clone();

    // Base prompt with 3 cover boundaries: B0=4, B1=8, B2=12 (len 15).
    let prompt1 = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut single =
        Session::from_device_model_seeds_with_budget(model.clone(), l, &prompt1[..12], &[12], 1)
            .unwrap();
    let mut multi = Session::from_device_model_seeds_with_budget(
        model.clone(),
        l,
        &prompt1[..12],
        &[4, 8, 12],
        3,
    )
    .unwrap();

    // Before first seal, only B0=4 KV rows are allocated on multi.
    assert_eq!(
        multi.prefix_ownership().unwrap().private_kv_bytes,
        4 * attention::KV_ROW_BYTES
    );
    assert_eq!(
        single.prefill_ids(&prompt1, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(
        multi.prefill_ids(&prompt1, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(
        fresh.prefill_ids(&prompt1, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );

    // Verify 3 boundaries published, zero duplicate KV rows, and Arc<KvSegment> sharing.
    assert_eq!(multi.saved_prefixes().len(), 3);
    assert_eq!(multi.saved_prefixes()[0].token_ids(), &prompt1[..4]);
    assert_eq!(multi.saved_prefixes()[1].token_ids(), &prompt1[..8]);
    assert_eq!(multi.saved_prefixes()[2].token_ids(), &prompt1[..12]);
    let own = multi.prefix_ownership().unwrap();
    assert_eq!(own.boundary_count, 3);
    assert_eq!(own.prefix_tokens, 12);
    assert_eq!(own.shared_kv_bytes, 12 * attention::KV_ROW_BYTES);
    assert_eq!(
        own.private_kv_bytes,
        (l.capacity - 12) * attention::KV_ROW_BYTES
    );
    assert_eq!(
        own.shared_mamba_bytes,
        3 * prefix::mamba_bytes(&config()).unwrap()
    );
    assert_eq!(
        own.shared_logits_bytes,
        3 * prefix::logits_bytes(&config()).unwrap()
    );
    let kv0 = multi.saved_prefixes()[0].attention(1).unwrap();
    let kv1 = multi.saved_prefixes()[1].attention(1).unwrap();
    let kv2 = multi.saved_prefixes()[2].attention(1).unwrap();
    assert_eq!(kv0.segments().len(), 1);
    assert_eq!(kv1.segments().len(), 2);
    assert_eq!(kv2.segments().len(), 3);
    assert!(Arc::ptr_eq(&kv0.segments()[0], &kv1.segments()[0]));
    assert!(Arc::ptr_eq(&kv0.segments()[0], &kv2.segments()[0]));
    assert!(Arc::ptr_eq(&kv1.segments()[1], &kv2.segments()[1]));
    let seg0_arc = kv0.segments()[0].clone();
    let seg1_arc = kv1.segments()[1].clone();

    let fresh_p1 = fresh.last_logits().unwrap().values.to_vec();
    let p1_argmax = greedy_argmax(&fresh_p1);
    let p1_single_diff =
        assert_logits_parity(&fresh_p1, single.last_logits().unwrap().values, "p1 single");
    let p1_multi_diff =
        assert_logits_parity(&fresh_p1, multi.last_logits().unwrap().values, "p1 multi");

    // (b) Append-only past deepest boundary B2=12: both single-head and multi-level hit B2.
    let prompt1_append = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 27, 28, 29];
    assert_eq!(
        single
            .reset_for_prompt_sealed(&prompt1_append, &[12])
            .unwrap(),
        PromptReset::Restored {
            tokens: 12,
            seals: vec![]
        }
    );
    assert_eq!(
        multi
            .reset_for_prompt_sealed(&prompt1_append, &[4, 8, 12])
            .unwrap(),
        PromptReset::Restored {
            tokens: 12,
            seals: vec![]
        }
    );
    let s_reused_1b = single.committed_ids().len();
    let m_reused_1b = multi.committed_ids().len();
    assert_eq!((s_reused_1b, m_reused_1b), (12, 12));
    assert_eq!(
        single
            .prefill_ids(&prompt1_append[s_reused_1b..], &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(
        multi
            .prefill_ids(&prompt1_append[m_reused_1b..], &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    fresh.reset().unwrap();
    assert_eq!(
        fresh.prefill_ids(&prompt1_append, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    let fresh_p1b = fresh.last_logits().unwrap().values.to_vec();
    let p1b_argmax = greedy_argmax(&fresh_p1b);
    let p1b_single_diff = assert_logits_parity(
        &fresh_p1b,
        single.last_logits().unwrap().values,
        "append-only single vs fresh",
    );
    let p1b_multi_diff = assert_logits_parity(
        &fresh_p1b,
        multi.last_logits().unwrap().values,
        "append-only multi vs fresh",
    );

    // (c) Young-bucket edit (change between B1=8 and B2=12; new seals [4, 8, 13], len 16).
    let prompt2 = [1u32, 2, 3, 4, 5, 6, 7, 8, 20, 21, 11, 12, 22, 13, 14, 15];
    let s_reset_2 = single.reset_for_prompt_sealed(&prompt2, &[13]).unwrap();
    assert_eq!(s_reset_2, PromptReset::Resealed { seals: vec![13] });
    let s_reused_2 = single.committed_ids().len();
    assert_eq!(s_reused_2, 0);
    // Over-budget offer (4 seals on budget 3) must restore B1 with empty forward seals.
    let over = multi
        .reset_for_prompt_sealed(&prompt2, &[4, 8, 10, 13])
        .unwrap();
    assert_eq!(
        over,
        PromptReset::Restored {
            tokens: 8,
            seals: vec![]
        }
    );
    // Admitted offer [4, 8, 13] restores B1=8, drops B2, schedules forward seal 13.
    let m_reset_2 = multi
        .reset_for_prompt_sealed(&prompt2, &[4, 8, 13])
        .unwrap();
    assert_eq!(
        m_reset_2,
        PromptReset::Restored {
            tokens: 8,
            seals: vec![13]
        }
    );
    let m_reused_2 = multi.committed_ids().len();
    assert_eq!(m_reused_2, 8);
    assert_eq!(multi.saved_prefixes().len(), 2);
    assert_eq!(
        multi.prefix_ownership().unwrap().private_kv_bytes,
        (13 - 8) * attention::KV_ROW_BYTES
    );

    assert_eq!(
        single
            .prefill_ids(&prompt2[s_reused_2..], &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(
        multi
            .prefill_ids(&prompt2[m_reused_2..], &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    fresh.reset().unwrap();
    assert_eq!(
        fresh.prefill_ids(&prompt2, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(multi.saved_prefixes().len(), 3);
    assert_eq!(multi.saved_prefixes()[2].token_ids(), &prompt2[..13]);
    let kv2_new = multi.saved_prefixes()[2].attention(1).unwrap();
    assert_eq!(kv2_new.segment_lengths(), vec![4, 4, 5]);
    assert!(Arc::ptr_eq(&kv2_new.segments()[0], &seg0_arc));
    assert!(Arc::ptr_eq(&kv2_new.segments()[1], &seg1_arc));

    let fresh_p2 = fresh.last_logits().unwrap().values.to_vec();
    let p2_argmax = greedy_argmax(&fresh_p2);
    let p2_single_diff = assert_logits_parity(
        &fresh_p2,
        single.last_logits().unwrap().values,
        "young edit single vs fresh",
    );
    let p2_multi_diff = assert_logits_parity(
        &fresh_p2,
        multi.last_logits().unwrap().values,
        "young edit multi vs fresh",
    );

    // (d) Mid-bucket edit (change between B0=4 and B1=8; new seals [4, 9, 13], len 16).
    let prompt3 = [1u32, 2, 3, 4, 25, 26, 7, 8, 20, 21, 11, 12, 22, 13, 14, 15];
    let s_reset_3 = single.reset_for_prompt_sealed(&prompt3, &[13]).unwrap();
    assert_eq!(s_reset_3, PromptReset::Resealed { seals: vec![13] });
    let s_reused_3 = single.committed_ids().len();
    assert_eq!(s_reused_3, 0);
    let m_reset_3 = multi
        .reset_for_prompt_sealed(&prompt3, &[4, 9, 13])
        .unwrap();
    assert_eq!(
        m_reset_3,
        PromptReset::Restored {
            tokens: 4,
            seals: vec![9, 13]
        }
    );
    let m_reused_3 = multi.committed_ids().len();
    assert_eq!(m_reused_3, 4);
    assert_eq!(multi.saved_prefixes().len(), 1);
    assert_eq!(
        multi.prefix_ownership().unwrap().private_kv_bytes,
        (9 - 4) * attention::KV_ROW_BYTES
    );

    assert_eq!(
        single
            .prefill_ids(&prompt3[s_reused_3..], &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(
        multi
            .prefill_ids(&prompt3[m_reused_3..], &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    fresh.reset().unwrap();
    assert_eq!(
        fresh.prefill_ids(&prompt3, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(multi.saved_prefixes().len(), 3);
    assert_eq!(multi.saved_prefixes()[1].token_ids(), &prompt3[..9]);
    assert_eq!(multi.saved_prefixes()[2].token_ids(), &prompt3[..13]);
    let kv3 = multi.saved_prefixes()[2].attention(1).unwrap();
    assert_eq!(kv3.segment_lengths(), vec![4, 5, 4]);
    assert!(Arc::ptr_eq(&kv3.segments()[0], &seg0_arc));
    let fresh_p3 = fresh.last_logits().unwrap().values.to_vec();
    let p3_argmax = greedy_argmax(&fresh_p3);
    let p3_single_diff = assert_logits_parity(
        &fresh_p3,
        single.last_logits().unwrap().values,
        "mid edit single vs fresh",
    );
    let p3_multi_diff = assert_logits_parity(
        &fresh_p3,
        multi.last_logits().unwrap().values,
        "mid edit multi vs fresh",
    );

    // (e) Old-bucket edit (change before B0=4; new seals [5, 9, 13], len 16).
    let prompt4 = [29u32, 2, 3, 4, 25, 26, 7, 8, 20, 21, 11, 12, 22, 13, 14, 15];
    let s_reset_4 = single.reset_for_prompt_sealed(&prompt4, &[13]).unwrap();
    assert_eq!(s_reset_4, PromptReset::Resealed { seals: vec![13] });
    let s_reused_4 = single.committed_ids().len();
    assert_eq!(s_reused_4, 0);
    let m_reset_4 = multi
        .reset_for_prompt_sealed(&prompt4, &[5, 9, 13])
        .unwrap();
    assert_eq!(
        m_reset_4,
        PromptReset::Resealed {
            seals: vec![5, 9, 13]
        }
    );
    let m_reused_4 = multi.committed_ids().len();
    assert_eq!(m_reused_4, 0);
    assert!(multi.saved_prefixes().is_empty());
    assert_eq!(
        multi.prefix_ownership().unwrap().private_kv_bytes,
        5 * attention::KV_ROW_BYTES
    );

    assert_eq!(
        single
            .prefill_ids(&prompt4[s_reused_4..], &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(
        multi
            .prefill_ids(&prompt4[m_reused_4..], &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    fresh.reset().unwrap();
    assert_eq!(
        fresh.prefill_ids(&prompt4, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(multi.saved_prefixes().len(), 3);
    assert_eq!(
        multi.saved_prefixes()[2]
            .attention(1)
            .unwrap()
            .segment_lengths(),
        vec![5, 4, 4]
    );
    let fresh_p4 = fresh.last_logits().unwrap().values.to_vec();
    let p4_argmax = greedy_argmax(&fresh_p4);
    let p4_single_diff = assert_logits_parity(
        &fresh_p4,
        single.last_logits().unwrap().values,
        "old edit single vs fresh",
    );
    let p4_multi_diff = assert_logits_parity(
        &fresh_p4,
        multi.last_logits().unwrap().values,
        "old edit multi vs fresh",
    );

    // Explicit dynamic budget growth: start with 1 initial seal, budget 3, then grow to 3.
    let mut growing =
        Session::from_device_model_seeds_with_budget(model, l, &prompt1[..4], &[4], 3).unwrap();
    assert_eq!(growing.priced_boundaries(), 3);
    assert_eq!(
        growing.prefill_ids(&prompt1, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(growing.saved_prefixes().len(), 1);
    assert_eq!(
        growing
            .reset_for_prompt_sealed(&prompt1, &[4, 8, 12])
            .unwrap(),
        PromptReset::Restored {
            tokens: 4,
            seals: vec![8, 12]
        }
    );
    assert_eq!(
        growing.prefill_ids(&prompt1[4..], &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(growing.saved_prefixes().len(), 3);
    assert_logits_parity(
        &fresh_p1,
        growing.last_logits().unwrap().values,
        "budget-grown 3-boundary vs fresh",
    );

    let total_single_replayed = (prompt1_append.len() - s_reused_1b)
        + (prompt2.len() - s_reused_2)
        + (prompt3.len() - s_reused_3)
        + (prompt4.len() - s_reused_4);
    let total_multi_replayed = (prompt1_append.len() - m_reused_1b)
        + (prompt2.len() - m_reused_2)
        + (prompt3.len() - m_reused_3)
        + (prompt4.len() - m_reused_4);
    println!(
        "SINGLE_VS_MULTILEVEL_GPU {}",
        json!({
            "initial": {
                "prompt_len": prompt1.len(),
                "seals_single": [12],
                "seals_multi": [4, 8, 12],
                "single_max_abs_diff": p1_single_diff,
                "multi_max_abs_diff": p1_multi_diff,
                "greedy_argmax": p1_argmax,
                "greedy_match": true,
            },
            "append_only": {
                "prompt_len": prompt1_append.len(),
                "single_boundary_hit": "B2",
                "multi_boundary_hit": "B2",
                "single_reused": s_reused_1b,
                "single_replayed": prompt1_append.len() - s_reused_1b,
                "single_max_abs_diff": p1b_single_diff,
                "multi_reused": m_reused_1b,
                "multi_replayed": prompt1_append.len() - m_reused_1b,
                "tokens_avoided": m_reused_1b - s_reused_1b,
                "multi_max_abs_diff": p1b_multi_diff,
                "greedy_argmax": p1b_argmax,
                "greedy_match": true,
            },
            "young_bucket_edit": {
                "prompt_len": prompt2.len(),
                "single_boundary_hit": serde_json::Value::Null,
                "multi_boundary_hit": "B1",
                "single_reused": s_reused_2,
                "single_replayed": prompt2.len() - s_reused_2,
                "single_max_abs_diff": p2_single_diff,
                "multi_reused": m_reused_2,
                "multi_replayed": prompt2.len() - m_reused_2,
                "tokens_avoided": m_reused_2 - s_reused_2,
                "multi_max_abs_diff": p2_multi_diff,
                "greedy_argmax": p2_argmax,
                "greedy_match": true,
            },
            "mid_bucket_edit": {
                "prompt_len": prompt3.len(),
                "single_boundary_hit": serde_json::Value::Null,
                "multi_boundary_hit": "B0",
                "single_reused": s_reused_3,
                "single_replayed": prompt3.len() - s_reused_3,
                "single_max_abs_diff": p3_single_diff,
                "multi_reused": m_reused_3,
                "multi_replayed": prompt3.len() - m_reused_3,
                "tokens_avoided": m_reused_3 - s_reused_3,
                "multi_max_abs_diff": p3_multi_diff,
                "greedy_argmax": p3_argmax,
                "greedy_match": true,
            },
            "old_bucket_edit": {
                "prompt_len": prompt4.len(),
                "single_boundary_hit": serde_json::Value::Null,
                "multi_boundary_hit": serde_json::Value::Null,
                "single_reused": s_reused_4,
                "single_replayed": prompt4.len() - s_reused_4,
                "single_max_abs_diff": p4_single_diff,
                "multi_reused": m_reused_4,
                "multi_replayed": prompt4.len() - m_reused_4,
                "tokens_avoided": m_reused_4 - s_reused_4,
                "multi_max_abs_diff": p4_multi_diff,
                "greedy_argmax": p4_argmax,
                "greedy_match": true,
            },
            "totals_over_4_followup_turns": {
                "single_replayed": total_single_replayed,
                "multi_replayed": total_multi_replayed,
                "tokens_avoided": total_single_replayed - total_multi_replayed,
            },
        })
    );
}

#[test]
#[ignore = "reserved CUDA: multimodal 3-boundary prompt with prefix image + young-bucket edit"]
fn session_gpu_multiseal_multimodal_young_bucket_edit_preserves_prefix_images() {
    let l = Limits {
        capacity: 32,
        ..limits()
    };
    let (snapshot, source, layers) = fixture_capacity(l.capacity);
    let device = CudaDevice { index: 0 };
    let mut fresh = Session::from_snapshot(snapshot, source, &layers, device.clone(), l).unwrap();
    let model = fresh.device_model().clone();

    let img_prefix = upload_bf16_image_tensor(&device, 2, H, 17);
    let img_young = upload_bf16_image_tensor(&device, 2, H, 29);
    let d_prefix = [0x31u8; 32];
    let d_young = [0x42u8; 32];

    // Prompt 1 (len 15): image A at 1..3 (inside B0=4), B1=8, B2=12.
    let prompt1 = [
        1u32,
        IMG_CONTEXT_TOKEN_ID,
        IMG_CONTEXT_TOKEN_ID,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
    ];
    let span_prefix = RenderedImageSpan {
        start: 1,
        len: 2,
        digest: d_prefix,
    };
    let emb1 = [ImageEmbedding {
        start: 1,
        digest: d_prefix,
        embeddings: &img_prefix,
    }];

    // Straddling boundary at startup (boundary 2 splits image at 1..3) must fail.
    assert!(Session::from_device_model_multimodal_seeds(
        model.clone(),
        l,
        &prompt1[..12],
        &[span_prefix],
        &[2, 8, 12],
    )
    .is_err());

    let mut multi = Session::from_device_model_multimodal_seeds(
        model,
        l,
        &prompt1[..12],
        &[span_prefix],
        &[4, 8, 12],
    )
    .unwrap();
    assert_eq!(
        multi
            .prefill_ids_with_images(&prompt1, &emb1, &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(multi.saved_prefixes().len(), 3);
    assert_eq!(multi.saved_prefixes()[1].images(), &[span_prefix]);

    // Prompt 2 (len 16): unchanged through B1=8 (including img_prefix at 1..3),
    // young-bucket edit adds img_young at 9..11, new B2'=13.
    let prompt2 = [
        1u32,
        IMG_CONTEXT_TOKEN_ID,
        IMG_CONTEXT_TOKEN_ID,
        4,
        5,
        6,
        7,
        8,
        20,
        IMG_CONTEXT_TOKEN_ID,
        IMG_CONTEXT_TOKEN_ID,
        22,
        23,
        13,
        14,
        15,
    ];
    let span_young = RenderedImageSpan {
        start: 9,
        len: 2,
        digest: d_young,
    };
    let imgs2 = [span_prefix, span_young];

    // Straddling offered forward seal at 10 (splits img_young at 9..11) must NOT reseal across it.
    let straddle = multi
        .reset_for_multimodal_prompt_sealed(&prompt2, &imgs2, &[4, 8, 10])
        .unwrap();
    assert_eq!(
        straddle,
        PromptReset::Restored {
            tokens: 8,
            seals: vec![]
        }
    );
    assert_eq!(multi.committed_images(), &[span_prefix]);

    // Clean offered seals [4, 8, 13]: restores B1=8 with intact span_prefix, schedules forward seal 13.
    let clean = multi
        .reset_for_multimodal_prompt_sealed(&prompt2, &imgs2, &[4, 8, 13])
        .unwrap();
    assert_eq!(
        clean,
        PromptReset::Restored {
            tokens: 8,
            seals: vec![13]
        }
    );
    assert_eq!(multi.committed_ids(), &prompt2[..8]);
    assert_eq!(multi.committed_images(), &[span_prefix]);

    // Prefill only suffix &prompt2[8..] with ONLY img_young (at relative start 9 - 8 = 1).
    let suffix_emb = [ImageEmbedding {
        start: 1,
        digest: d_young,
        embeddings: &img_young,
    }];
    assert_eq!(
        multi
            .prefill_ids_with_images(&prompt2[8..], &suffix_emb, &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(multi.saved_prefixes().len(), 3);
    assert_eq!(multi.saved_prefixes()[2].token_ids(), &prompt2[..13]);
    assert_eq!(multi.saved_prefixes()[2].images(), &imgs2);

    // Compare against fresh unseeded multimodal owner on full prompt2.
    let full_emb = [
        ImageEmbedding {
            start: 1,
            digest: d_prefix,
            embeddings: &img_prefix,
        },
        ImageEmbedding {
            start: 9,
            digest: d_young,
            embeddings: &img_young,
        },
    ];
    assert_eq!(
        fresh
            .prefill_ids_with_images(&prompt2, &full_emb, &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_logits_parity(
        fresh.last_logits().unwrap().values,
        multi.last_logits().unwrap().values,
        "multimodal young-bucket edit vs fresh",
    );
}
