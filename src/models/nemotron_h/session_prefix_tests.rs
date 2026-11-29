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

fn handle_memory_id(handle: &Handle) -> u64 {
    let dbg = format!("{:?}", handle.memory);
    let marker = "ManagedMemoryId { value: ";
    let start = dbg
        .find(marker)
        .unwrap_or_else(|| panic!("ManagedMemoryId missing in Handle debug output: {dbg}"))
        + marker.len();
    let rest = &dbg[start..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end]
        .parse::<u64>()
        .unwrap_or_else(|e| panic!("invalid ManagedMemoryId in {dbg}: {e}"))
}

fn handle_quad_ids(handles: [&Handle; 4]) -> [u64; 4] {
    [
        handle_memory_id(handles[0]),
        handle_memory_id(handles[1]),
        handle_memory_id(handles[2]),
        handle_memory_id(handles[3]),
    ]
}

fn mamba_committed<S>(
    session: &Session<S>,
    layer_idx: usize,
) -> Option<Arc<gpu::State<CudaRuntime>>> {
    match &session.layers[layer_idx].mixer {
        Mixer::Mamba(m) => m.committed.clone(),
        _ => panic!("layer {layer_idx} is not Mamba"),
    }
}

fn attention_mixer<S>(session: &Session<S>, layer_idx: usize) -> &attention::Attention {
    match &session.layers[layer_idx].mixer {
        Mixer::Attention(a) => a,
        _ => panic!("layer {layer_idx} is not Attention"),
    }
}

fn weights_shared<S>(a: &Session<S>, b: &Session<S>) -> (bool, bool, bool, bool) {
    let model_eq = Arc::ptr_eq(&a.model, &b.model);
    let mamba_eq = match (&a.layers[0].mixer, &b.layers[0].mixer) {
        (Mixer::Mamba(ma), Mixer::Mamba(mb)) => Arc::ptr_eq(&ma.weights, &mb.weights),
        _ => false,
    };
    let attn_eq = match (&a.layers[1].mixer, &b.layers[1].mixer) {
        (Mixer::Attention(aa), Mixer::Attention(ab)) => Arc::ptr_eq(&aa.weights, &ab.weights),
        _ => false,
    };
    let moe_eq = match (&a.layers[2].mixer, &b.layers[2].mixer) {
        (Mixer::Moe(ma), Mixer::Moe(mb)) => Arc::ptr_eq(&ma.weights, &mb.weights),
        _ => false,
    };
    (model_eq, mamba_eq, attn_eq, moe_eq)
}

fn cuda_mem_info(device: &CudaDevice) -> (usize, usize) {
    use cudarc::driver::result;
    result::init().unwrap();
    // SAFETY: valid device ordinal; primary context is retained only for this query
    // and the caller's previous context is restored immediately after.
    unsafe {
        let handle = result::device::get(i32::try_from(device.index).unwrap()).unwrap();
        let previous = result::ctx::get_current().unwrap();
        let ctx = result::primary_ctx::retain(handle).unwrap();
        result::ctx::set_current(ctx).unwrap();
        let info = result::mem_get_info().unwrap();
        result::ctx::set_current(previous.unwrap_or(std::ptr::null_mut())).unwrap();
        result::primary_ctx::release(handle).unwrap();
        info
    }
}

fn mem_snap(client: &ComputeClient<CudaRuntime>, device: &CudaDevice) -> Value {
    cubecl::future::block_on(client.sync()).unwrap();
    let usage = client.memory_usage().unwrap();
    let (cu_free, cu_total) = cuda_mem_info(device);
    json!({
        "cubecl_in_use_bytes": usage.bytes_in_use,
        "cubecl_reserved_bytes": usage.bytes_reserved,
        "cubecl_padding_bytes": usage.bytes_padding,
        "cubecl_allocs": usage.number_allocs,
        "cuda_free_bytes": cu_free,
        "cuda_total_bytes": cu_total,
        "cuda_used_bytes": cu_total.saturating_sub(cu_free),
        "mem_available_bytes": meminfo_kib("MemAvailable") * 1024,
        "rss_anon_bytes": rss_anon_bytes(),
    })
}

fn synth_tokens(len: usize, seed: usize) -> Vec<u32> {
    (0..len)
        .map(|i| (((i * 7 + seed * 13 + 3) % 30) + 1) as u32)
        .collect()
}

fn run_independent_ref<S: BlobStoreGet>(
    model: &Arc<DeviceModel<S>>,
    l: Limits,
    ids: &[u32],
) -> (Vec<u32>, Vec<f32>) {
    let mut r = Session::from_device_model(model.clone(), l).unwrap();
    assert_eq!(
        r.prefill_ids(ids, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    let committed = r.committed_ids().to_vec();
    let logits = r.last_logits().unwrap().values.to_vec();
    drop(r);
    (committed, logits)
}

#[test]
#[ignore = "reserved CUDA: multi-boundary fork validation, sub-stack/budget growth, single-prefix compat, and multimodal fork"]
fn session_gpu_multiboundary_fork_validation_and_semantics() {
    let l = Limits {
        capacity: 32,
        ..limits()
    };
    let (snapshot, source, layers) = fixture_capacity(l.capacity);
    let device = CudaDevice { index: 0 };
    let prompt1 = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

    let mut parent = Session::from_snapshot_seeds_with_budget(
        snapshot.clone(),
        source,
        &layers,
        device.clone(),
        l,
        &prompt1[..12],
        &[4, 8, 12],
        3,
    )
    .unwrap();
    assert_eq!(
        parent.prefill_ids(&prompt1, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    let model = parent.device_model().clone();
    let p0 = parent.saved_prefixes()[0].clone();
    let p1 = parent.saved_prefixes()[1].clone();
    let p2 = parent.saved_prefixes()[2].clone();
    let parent_state_0 = state_bytes(&parent);

    // Independent session on same DeviceModel + same StreamId + identical tokens:
    // its KvSegments are distinct allocations (not Arc::ptr_eq with parent's).
    let mut sibling_independent = Session::from_device_model_seeds_with_budget(
        model.clone(),
        l,
        &prompt1[..12],
        &[4, 8, 12],
        3,
    )
    .unwrap();
    assert_eq!(
        sibling_independent
            .prefill_ids(&prompt1, &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    let p1_unrelated = sibling_independent.saved_prefixes()[1].clone();
    drop(sibling_independent);

    // Prefix built on a DIFFERENT StreamId on the same DeviceModel.
    let p1_other_stream = {
        let model_clone = model.clone();
        std::thread::spawn(move || {
            let mut s = Session::from_device_model_seeds_with_budget(
                model_clone,
                l,
                &prompt1[..8],
                &[4, 8],
                2,
            )
            .unwrap();
            assert_eq!(
                s.prefill_ids(&prompt1[..8], &mut || false).unwrap(),
                PrefillOutcome::Completed
            );
            s.saved_prefixes()[1].clone()
        })
        .join()
        .unwrap()
    };

    // Negative validation tests: every invalid prefix stack/budget/model/stream must fail.
    assert!(Session::from_prefixes(model.clone(), &[], l).is_err());
    assert!(Session::from_prefixes_with_budget(model.clone(), &[], l, 3).is_err());
    assert!(
        Session::from_prefixes_with_budget(
            model.clone(),
            &[p0.clone(), p1.clone(), p2.clone()],
            l,
            2,
        )
        .is_err()
    );
    assert!(Session::from_prefixes_with_budget(model.clone(), &[p0.clone()], l, 0).is_err());
    assert!(
        Session::from_prefixes_with_budget(
            model.clone(),
            &[p0.clone(), p1.clone()],
            l,
            l.capacity + 1,
        )
        .is_err()
    );
    assert!(
        Session::from_prefixes(
            model.clone(),
            &[p0.clone(), p1.clone(), p2.clone()],
            Limits { capacity: 8, ..l },
        )
        .is_err()
    );
    assert!(
        Session::from_prefixes(
            model.clone(),
            &[p0.clone(), p1.clone()],
            Limits {
                max_resident_bytes: 1,
                ..l
            },
        )
        .is_err()
    );
    assert!(Session::from_prefixes(model.clone(), &[p1.clone(), p0.clone()], l).is_err());
    assert!(Session::from_prefixes(model.clone(), &[p1.clone(), p1.clone()], l).is_err());
    assert!(
        Session::from_prefixes(model.clone(), &[p0.clone(), p2.clone(), p1.clone()], l).is_err()
    );
    assert!(
        Session::from_prefixes(model.clone(), &[p0.clone(), p1_unrelated], l).is_err(),
        "unrelated KvPrefix segment ancestry must be rejected even with identical tokens"
    );
    assert!(
        Session::from_prefixes(model.clone(), &[p0.clone(), p1_other_stream], l).is_err(),
        "prefixes from different origin streams must be rejected"
    );

    // Mismatched DeviceModel must be rejected before any fork allocation.
    let other = Session::from_snapshot(snapshot, source, &layers, device.clone(), l).unwrap();
    assert!(
        Session::from_prefixes(
            other.device_model().clone(),
            &[p0.clone(), p1.clone(), p2.clone()],
            l,
        )
        .is_err()
    );
    drop(other);

    // Single-prefix compatibility: Session::from_prefix remains non-reseedable with budget 0.
    let mut single_fork = Session::from_prefix(model.clone(), p2.clone(), l).unwrap();
    assert!(!single_fork.reseedable && single_fork.priced_boundaries() == 0);
    assert_eq!(single_fork.saved_prefixes().len(), 1);
    let prompt_b1_edit = [1u32, 2, 3, 4, 5, 6, 7, 8, 20, 21, 11, 12, 22, 13, 14, 15];
    assert_eq!(
        single_fork
            .reset_for_prompt_sealed(&prompt_b1_edit, &[4, 8, 13])
            .unwrap(),
        PromptReset::Cleared
    );
    drop(single_fork);

    // Sub-stack fork: retain only [p0, p2] (skipping p1).
    // An edit between b1..b2 can only fall back to the deepest RETAINED matching boundary (p0).
    let mut sub_fork = Session::from_prefixes(model.clone(), &[p0.clone(), p2.clone()], l).unwrap();
    assert!(sub_fork.reseedable && sub_fork.priced_boundaries() == 2);
    assert_eq!(sub_fork.saved_prefixes().len(), 2);
    assert_eq!(
        sub_fork
            .reset_for_prompt_sealed(&prompt_b1_edit, &[4, 13])
            .unwrap(),
        PromptReset::Restored {
            tokens: 4,
            seals: vec![13],
        }
    );
    assert_eq!(
        sub_fork
            .prefill_ids(&prompt_b1_edit[4..], &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(sub_fork.saved_prefixes().len(), 2);
    assert!(Arc::ptr_eq(
        &sub_fork.saved_prefixes()[1]
            .attention(1)
            .unwrap()
            .segments()[0],
        &p0.attention(1).unwrap().segments()[0]
    ));
    let (ref_ids, ref_logits) = run_independent_ref(&model, l, &prompt_b1_edit);
    assert_eq!(sub_fork.committed_ids(), ref_ids.as_slice());
    let sub_diff = assert_logits_parity(
        &ref_logits,
        sub_fork.last_logits().unwrap().values,
        "sub-stack fork partial reseal",
    );
    assert_eq!(sub_diff, 0.0);
    drop(sub_fork);

    // Budget-grown fork: start with [p0, p1] and budget 3, grow to 3 boundaries,
    // reject over-budget 4-boundary offer, and verify before-b0 Cleared vs Resealed.
    let mut grown =
        Session::from_prefixes_with_budget(model.clone(), &[p0.clone(), p1.clone()], l, 3).unwrap();
    assert!(grown.reseedable && grown.priced_boundaries() == 3);
    assert_eq!(grown.saved_prefixes().len(), 2);
    assert_eq!(
        grown
            .reset_for_prompt_sealed(&prompt_b1_edit, &[4, 8, 10, 13])
            .unwrap(),
        PromptReset::Restored {
            tokens: 8,
            seals: vec![],
        }
    );
    assert_eq!(
        grown
            .reset_for_prompt_sealed(&prompt_b1_edit, &[4, 8, 13])
            .unwrap(),
        PromptReset::Restored {
            tokens: 8,
            seals: vec![13],
        }
    );
    assert_eq!(
        grown
            .prefill_ids(&prompt_b1_edit[8..], &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(grown.saved_prefixes().len(), 3);
    let grown_kv2 = grown.saved_prefixes()[2].attention(1).unwrap();
    assert!(Arc::ptr_eq(
        &grown_kv2.segments()[0],
        &p1.attention(1).unwrap().segments()[0]
    ));
    assert!(Arc::ptr_eq(
        &grown_kv2.segments()[1],
        &p1.attention(1).unwrap().segments()[1]
    ));
    assert_eq!(
        assert_logits_parity(
            &ref_logits,
            grown.last_logits().unwrap().values,
            "budget-grown fork partial reseal",
        ),
        0.0
    );

    // Edit before b0: reset_for_prompt (seals=&[]) -> PromptReset::Cleared.
    let prompt_before_b0 = [29u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    assert_eq!(
        grown
            .reset_for_prompt_sealed(&prompt_before_b0, &[])
            .unwrap(),
        PromptReset::Cleared
    );
    assert!(grown.saved_prefixes().is_empty() && grown.committed_ids().is_empty());
    assert_eq!(
        grown.prefix_ownership().unwrap().private_kv_bytes,
        l.capacity * attention::KV_ROW_BYTES
    );
    assert_eq!(
        grown.prefill_ids(&prompt_before_b0, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    let (ref_b0_ids, ref_b0_logits) = run_independent_ref(&model, l, &prompt_before_b0);
    assert_eq!(grown.committed_ids(), ref_b0_ids.as_slice());
    assert_eq!(
        assert_logits_parity(
            &ref_b0_logits,
            grown.last_logits().unwrap().values,
            "before-b0 cleared fork",
        ),
        0.0
    );
    drop(grown);
    assert_eq!(
        state_bytes(&parent),
        parent_state_0,
        "parent session state must remain bit-identical across all fork operations"
    );
    drop(parent);

    // Multimodal multi-boundary fork: restore b1 with prefix image intact, reseal b2',
    // share seg0/seg1 via Arc::ptr_eq, clear on changed digest before b0, reject mismatched images.
    let img_prefix = upload_bf16_image_tensor(&device, 2, H, 17);
    let img_young = upload_bf16_image_tensor(&device, 2, H, 29);
    let d_prefix = [0x31u8; 32];
    let d_young = [0x42u8; 32];
    let d_changed = [0x53u8; 32];
    let mm_prompt1 = [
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
    let mut mm_parent = Session::from_device_model_multimodal_seeds(
        model.clone(),
        l,
        &mm_prompt1[..12],
        &[span_prefix],
        &[4, 8, 12],
    )
    .unwrap();
    assert_eq!(
        mm_parent
            .prefill_ids_with_images(&mm_prompt1, &emb1, &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    let mm_parent_state_0 = state_bytes(&mm_parent);

    // Mixing text-only p0 with multimodal mm_p1 (image inside 0..4) must fail validation.
    assert!(
        Session::from_prefixes(
            model.clone(),
            &[p0.clone(), mm_parent.saved_prefixes()[1].clone()],
            l,
        )
        .is_err()
    );

    let mut mm_fork = Session::from_prefixes(model.clone(), mm_parent.saved_prefixes(), l).unwrap();
    assert!(mm_fork.reseedable && mm_fork.priced_boundaries() == 3);
    assert_eq!(mm_fork.saved_prefixes().len(), 3);
    assert_eq!(mm_fork.committed_images(), &[span_prefix]);
    assert!(!mm_fork.can_reuse_prefix(&mm_prompt1));
    assert!(mm_fork.can_reuse_multimodal_prefix(&mm_prompt1, &[span_prefix]));

    let mm_prompt2 = [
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
    assert_eq!(
        mm_fork
            .reset_for_multimodal_prompt_sealed(&mm_prompt2, &imgs2, &[4, 8, 13])
            .unwrap(),
        PromptReset::Restored {
            tokens: 8,
            seals: vec![13],
        }
    );
    assert_eq!(mm_fork.committed_ids(), &mm_prompt2[..8]);
    assert_eq!(mm_fork.committed_images(), &[span_prefix]);
    let suffix_emb = [ImageEmbedding {
        start: 1,
        digest: d_young,
        embeddings: &img_young,
    }];
    assert_eq!(
        mm_fork
            .prefill_ids_with_images(&mm_prompt2[8..], &suffix_emb, &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(mm_fork.saved_prefixes().len(), 3);
    let mm_p_kv = mm_parent.saved_prefixes()[2].attention(1).unwrap();
    let mm_f_kv = mm_fork.saved_prefixes()[2].attention(1).unwrap();
    assert!(Arc::ptr_eq(&mm_p_kv.segments()[0], &mm_f_kv.segments()[0]));
    assert!(Arc::ptr_eq(&mm_p_kv.segments()[1], &mm_f_kv.segments()[1]));
    assert!(!Arc::ptr_eq(&mm_p_kv.segments()[2], &mm_f_kv.segments()[2]));

    let mut mm_ref = Session::from_device_model(model, l).unwrap();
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
        mm_ref
            .prefill_ids_with_images(&mm_prompt2, &full_emb, &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(
        assert_logits_parity(
            mm_ref.last_logits().unwrap().values,
            mm_fork.last_logits().unwrap().values,
            "multimodal multi-boundary fork partial reseal",
        ),
        0.0
    );

    // Changed digest before b0 -> full PromptReset::Cleared while mm_parent stays untouched.
    let span_changed = RenderedImageSpan {
        start: 1,
        len: 2,
        digest: d_changed,
    };
    assert_eq!(
        mm_fork
            .reset_for_multimodal_prompt_sealed(&mm_prompt1, &[span_changed], &[])
            .unwrap(),
        PromptReset::Cleared
    );
    assert!(mm_fork.saved_prefixes().is_empty() && mm_fork.committed_ids().is_empty());
    assert!(mm_fork.committed_images().is_empty());
    assert_eq!(state_bytes(&mm_parent), mm_parent_state_0);
}

#[test]
#[ignore = "reserved CUDA: two-session multi-boundary fork and single-session reseal sizing, sharing proof, and independent parity"]
fn session_gpu_two_session_shared_prefix_and_single_reseal_sizing() {
    // Run on a fresh thread so this measurement owns an isolated stream and
    // clean CubeCL pool baseline.
    std::thread::spawn(|| {
        const CAP: usize = 65_536;
        const B0: usize = 64;
        const B1: usize = 128;
        const B2: usize = 192;
        const B2_NEW: usize = 208;
        const B2_B_NEW: usize = 200;
        let l = Limits {
            capacity: CAP,
            max_resident_bytes: 2 << 30,
            max_chunk_bytes: 2 << 30,
        };
        let mut cfg = config();
        cfg.max_position_embeddings = CAP;
        let own_cfg = resident_ownership(&cfg, l).unwrap();
        let one_mamba_bytes = prefix::mamba_bytes(&cfg).unwrap();
        let one_logits_bytes = prefix::logits_bytes(&cfg).unwrap();
        let single_session_req = session_requirement(&cfg, l, 3).unwrap();
        let full_kv_bytes = CAP * attention::KV_ROW_BYTES;
        assert_eq!(full_kv_bytes, 65_536 * 288);
        assert_eq!(one_mamba_bytes, 81_952);
        assert_eq!(one_logits_bytes, 128);

        let (snapshot, source, layers) = fixture_capacity(CAP);
        let device = CudaDevice { index: 0 };
        let client = CudaRuntime::client(&device);
        client.memory_cleanup();
        let snap_0_before_load = mem_snap(&client, &device);

        // Exact same deterministic synthetic token sequences as baseline 28a50068 (all <= MAX_CHUNK = 256).
        let prefix_192 = synth_tokens(B2, 1);
        let mut prompt_a1 = prefix_192.clone();
        prompt_a1.extend_from_slice(&synth_tokens(8, 2)); // len 200
        let mut prompt_b1 = prefix_192.clone();
        prompt_b1.extend_from_slice(&synth_tokens(8, 5)); // len 200 (different suffix)
        assert_ne!(&prompt_a1[B2..], &prompt_b1[B2..]);
        let mut prompt_b2 = prefix_192.clone();
        prompt_b2.extend_from_slice(&synth_tokens(10, 9)); // len 202 (suffix-only change)
        assert_ne!(&prompt_b1[B2..], &prompt_b2[B2..]);

        // Partial reseal prompt for Session A: matches [0..B1), replaces B2 -> B2_NEW=208 + 8 suffix.
        let mut prompt_a2 = prefix_192[..B1].to_vec();
        prompt_a2.extend_from_slice(&synth_tokens(B2_NEW - B1 + 8, 17)); // len 216
        assert_ne!(prompt_a2[B1], prefix_192[B1]);

        // Between-boundaries edit prompt for forked Session B: matches [0..B1), diverges at B1.
        let mut prompt_b3 = prefix_192[..B1].to_vec();
        prompt_b3.extend_from_slice(&synth_tokens(82, 23)); // len 210
        assert_ne!(prompt_b3[B1], prefix_192[B1]);
        assert_ne!(prompt_b3[B1], prompt_a2[B1]);

        // Edit before b0 for forked Session B: diverges at token 0 -> full PromptReset::Cleared.
        let mut prompt_b4 = synth_tokens(205, 31);
        if prompt_b4[0] == prefix_192[0] {
            prompt_b4[0] = (prompt_b4[0] % 30) + 1;
        }
        assert_ne!(prompt_b4[0], prefix_192[0]);

        // =========================================================================
        // Stage 1: Single-session baseline + single-session partial reseal
        // =========================================================================
        let mut a0 = Session::from_snapshot_seeds_with_budget(
            snapshot,
            source,
            &layers,
            device.clone(),
            l,
            &prefix_192,
            &[B0, B1, B2],
            3,
        )
        .unwrap();
        assert_eq!(
            a0.prefix_ownership().unwrap().private_kv_bytes,
            B0 * attention::KV_ROW_BYTES
        );
        let snap_1a_after_load = mem_snap(&client, &device);

        assert_eq!(
            a0.prefill_ids(&prompt_a1, &mut || false).unwrap(),
            PrefillOutcome::Completed
        );
        let own_1b = a0.prefix_ownership().unwrap();
        assert_eq!(own_1b.boundary_count, 3);
        assert_eq!(own_1b.shared_kv_bytes, B2 * attention::KV_ROW_BYTES);
        assert_eq!(
            own_1b.private_kv_bytes,
            (CAP - B2) * attention::KV_ROW_BYTES
        );
        assert_eq!(own_1b.shared_mamba_bytes, 3 * one_mamba_bytes);
        assert_eq!(own_1b.private_mamba_bytes, one_mamba_bytes);
        let snap_1b_single_raw = mem_snap(&client, &device);
        client.memory_cleanup();
        let snap_1b_single_clean = mem_snap(&client, &device);

        assert_eq!(
            a0.reset_for_prompt_sealed(&prompt_a2, &[B0, B1, B2_NEW])
                .unwrap(),
            PromptReset::Restored {
                tokens: B1,
                seals: vec![B2_NEW],
            }
        );
        let snap_1c_single_mid_reseal_raw = mem_snap(&client, &device);
        assert_eq!(
            a0.prefill_ids(&prompt_a2[B1..], &mut || false).unwrap(),
            PrefillOutcome::Completed
        );
        let snap_1d_single_after_reseal_raw = mem_snap(&client, &device);
        client.memory_cleanup();
        let snap_1d_single_after_reseal_clean = mem_snap(&client, &device);

        let model = a0.device_model().clone();
        drop(a0);
        client.memory_cleanup();
        let snap_1e_model_only_clean = mem_snap(&client, &device);

        // =========================================================================
        // Stage 2: Two-session multi-boundary fork + partial reseal + before-b0 clear
        // =========================================================================
        let mut a = Session::from_device_model_seeds_with_budget(
            model.clone(),
            l,
            &prefix_192,
            &[B0, B1, B2],
            3,
        )
        .unwrap();
        assert_eq!(
            a.prefill_ids(&prompt_a1, &mut || false).unwrap(),
            PrefillOutcome::Completed
        );
        let snap_2a_one_session_raw = mem_snap(&client, &device);
        client.memory_cleanup();
        let snap_2a_one_session_clean = mem_snap(&client, &device);

        // Fork Session B on the exact same DeviceModel retaining all 3 boundaries.
        let mut b = Session::from_prefixes(model.clone(), a.saved_prefixes(), l).unwrap();

        // Immediate post-fork sharing checks (use Weak handles so the test
        // never pins GPU buffers alive past their owning Session's drop).
        let (w_model, w_mamba, w_attn, w_moe) = weights_shared(&a, &b);
        assert!(w_model && w_mamba && w_attn && w_moe);
        assert!(a.reseedable && a.priced_boundaries() == 3 && a.saved_prefixes().len() == 3);
        assert!(b.reseedable && b.priced_boundaries() == 3 && b.saved_prefixes().len() == 3);
        for idx in 0..3 {
            assert!(Arc::ptr_eq(
                &a.saved_prefixes()[idx],
                &b.saved_prefixes()[idx]
            ));
        }

        {
            let a_kv_p2 = a.saved_prefixes()[2].attention(1).unwrap();
            let b_kv_p2 = b.saved_prefixes()[2].attention(1).unwrap();
            assert_eq!(a_kv_p2.segment_lengths(), vec![B0, B1 - B0, B2 - B1]);
            assert_eq!(b_kv_p2.segment_lengths(), vec![B0, B1 - B0, B2 - B1]);
            for seg_idx in 0..3 {
                assert!(Arc::ptr_eq(
                    &a_kv_p2.segments()[seg_idx],
                    &b_kv_p2.segments()[seg_idx]
                ));
                assert_eq!(
                    handle_quad_ids(a_kv_p2.segments()[seg_idx].diagnostic_handles()),
                    handle_quad_ids(b_kv_p2.segments()[seg_idx].diagnostic_handles())
                );
            }
        }
        let p2_mamba_weak = Arc::downgrade(&b.saved_prefixes()[2].mamba(0).unwrap());
        let a_mamba_at_fork_weak = Arc::downgrade(&mamba_committed(&a, 0).unwrap());
        assert!(Arc::ptr_eq(
            &mamba_committed(&b, 0).unwrap(),
            &p2_mamba_weak.upgrade().unwrap()
        ));
        assert!(!Arc::ptr_eq(
            &mamba_committed(&a, 0).unwrap(),
            &p2_mamba_weak.upgrade().unwrap()
        ));
        assert_eq!(b.prefix_ownership().unwrap().private_mamba_bytes, 0);
        assert_eq!(
            b.prefix_ownership().unwrap().private_kv_bytes,
            (CAP - B2) * attention::KV_ROW_BYTES
        );
        let a_tail_ids_0 = handle_quad_ids(attention_mixer(&a, 1).diagnostic_private_handles());
        let b_tail_ids_0 = handle_quad_ids(attention_mixer(&b, 1).diagnostic_private_handles());
        for lane in 0..4 {
            assert_ne!(
                a_tail_ids_0[lane], b_tail_ids_0[lane],
                "private KV tail plane {lane} must be distinct"
            );
        }
        let snap_2b_two_after_fork_raw = mem_snap(&client, &device);

        // --- Case (i): Suffix-only divergence + suffix-only restore on forked B ---
        assert_eq!(
            b.prefill_ids(&prompt_b1[B2..], &mut || false).unwrap(),
            PrefillOutcome::Completed
        );
        a.append_ids(&[3]).unwrap();
        assert_eq!(
            a_mamba_at_fork_weak.strong_count(),
            0,
            "A's previous live Mamba state must drop after advancing"
        );
        let a_initial_ids = a.committed_ids().to_vec();
        let a_initial_logits = a.last_logits().unwrap().values.to_vec();
        let b_pre_suffix_ids = b.committed_ids().to_vec();
        let b_pre_suffix_logits = b.last_logits().unwrap().values.to_vec();
        let a_state_before_b_suffix = state_bytes(&a);

        let b_mamba_div_weak = {
            let a_m = mamba_committed(&a, 0).unwrap();
            let b_m = mamba_committed(&b, 0).unwrap();
            let p2_m = p2_mamba_weak.upgrade().unwrap();
            assert!(!Arc::ptr_eq(&b_m, &p2_m));
            assert!(!Arc::ptr_eq(&a_m, &b_m));
            Arc::downgrade(&b_m)
        };
        assert_eq!(
            b.prefix_ownership().unwrap().private_mamba_bytes,
            one_mamba_bytes
        );
        let snap_2c_two_diverged_raw = mem_snap(&client, &device);

        let b_suffix_reset = b
            .reset_for_prompt_sealed(&prompt_b2, &[B0, B1, B2])
            .unwrap();
        assert_eq!(
            b_suffix_reset,
            PromptReset::Restored {
                tokens: B2,
                seals: vec![],
            }
        );
        assert_eq!(
            b_mamba_div_weak.strong_count(),
            0,
            "B's pre-reset live Mamba state must drop on suffix-only restore"
        );
        let b_tail_after_suffix_reset =
            handle_quad_ids(attention_mixer(&b, 1).diagnostic_private_handles());
        assert_eq!(
            b_tail_after_suffix_reset, b_tail_ids_0,
            "suffix-only restore must reuse B's private KV tail buffer in place"
        );
        assert!(Arc::ptr_eq(
            &mamba_committed(&b, 0).unwrap(),
            &p2_mamba_weak.upgrade().unwrap()
        ));
        assert_eq!(
            b.prefill_ids(&prompt_b2[B2..], &mut || false).unwrap(),
            PrefillOutcome::Completed
        );
        assert_eq!(
            state_bytes(&a),
            a_state_before_b_suffix,
            "Session A must be untouched by Session B suffix-only restore"
        );
        let snap_2d_after_b_suffix_raw = mem_snap(&client, &device);
        client.memory_cleanup();
        let snap_2d_after_b_suffix_clean = mem_snap(&client, &device);

        // --- Case (iii): Single-session partial reseal on Session A (b2=192 -> b2'=208) ---
        let orig_p0_weak = Arc::downgrade(&a.saved_prefixes()[0]);
        let orig_p1_weak = Arc::downgrade(&a.saved_prefixes()[1]);
        let orig_p2_weak = Arc::downgrade(&a.saved_prefixes()[2]);
        let (orig_seg0_weak, orig_seg1_weak, orig_seg2_weak) = {
            let kv = a.saved_prefixes()[2].attention(1).unwrap();
            (
                Arc::downgrade(&kv.segments()[0]),
                Arc::downgrade(&kv.segments()[1]),
                Arc::downgrade(&kv.segments()[2]),
            )
        };
        let b_state_before_a_reseal = state_bytes(&b);

        let a_partial_reset = a
            .reset_for_prompt_sealed(&prompt_a2, &[B0, B1, B2_NEW])
            .unwrap();
        assert_eq!(
            a_partial_reset,
            PromptReset::Restored {
                tokens: B1,
                seals: vec![B2_NEW],
            }
        );
        assert_eq!(a.saved_prefixes().len(), 2);
        assert_eq!(
            a.prefix_ownership().unwrap().private_kv_bytes,
            (B2_NEW - B1) * attention::KV_ROW_BYTES
        );
        let snap_2e_mid_a_partial_reseal_raw = mem_snap(&client, &device);

        assert_eq!(
            a.prefill_ids(&prompt_a2[B1..], &mut || false).unwrap(),
            PrefillOutcome::Completed
        );
        let snap_2f_after_a_partial_reseal_raw = mem_snap(&client, &device);
        client.memory_cleanup();
        let snap_2f_after_a_partial_reseal_clean = mem_snap(&client, &device);

        // Programmatic sharing & divergence proof after A's partial reseal.
        assert_eq!(a.saved_prefixes().len(), 3);
        assert_eq!(b.saved_prefixes().len(), 3);
        assert!(Arc::ptr_eq(
            &a.saved_prefixes()[0],
            &orig_p0_weak.upgrade().unwrap()
        ));
        assert!(Arc::ptr_eq(
            &a.saved_prefixes()[1],
            &orig_p1_weak.upgrade().unwrap()
        ));
        assert!(!Arc::ptr_eq(
            &a.saved_prefixes()[2],
            &orig_p2_weak.upgrade().unwrap()
        ));
        assert!(Arc::ptr_eq(
            &b.saved_prefixes()[0],
            &orig_p0_weak.upgrade().unwrap()
        ));
        assert!(Arc::ptr_eq(
            &b.saved_prefixes()[1],
            &orig_p1_weak.upgrade().unwrap()
        ));
        assert!(Arc::ptr_eq(
            &b.saved_prefixes()[2],
            &orig_p2_weak.upgrade().unwrap()
        ));

        let (seg0_shared_after_a, seg1_shared_after_a, seg2_diverged_after_a) = {
            let a_kv_new = a.saved_prefixes()[2].attention(1).unwrap();
            let b_kv_still = b.saved_prefixes()[2].attention(1).unwrap();
            assert_eq!(a_kv_new.segment_lengths(), vec![B0, B1 - B0, B2_NEW - B1]);
            assert_eq!(b_kv_still.segment_lengths(), vec![B0, B1 - B0, B2 - B1]);
            let s0 = Arc::ptr_eq(&a_kv_new.segments()[0], &b_kv_still.segments()[0])
                && Arc::ptr_eq(&a_kv_new.segments()[0], &orig_seg0_weak.upgrade().unwrap());
            let s1 = Arc::ptr_eq(&a_kv_new.segments()[1], &b_kv_still.segments()[1])
                && Arc::ptr_eq(&a_kv_new.segments()[1], &orig_seg1_weak.upgrade().unwrap());
            let s2 = !Arc::ptr_eq(&a_kv_new.segments()[2], &b_kv_still.segments()[2])
                && Arc::ptr_eq(
                    &b_kv_still.segments()[2],
                    &orig_seg2_weak.upgrade().unwrap(),
                );
            (s0, s1, s2)
        };
        assert!(seg0_shared_after_a && seg1_shared_after_a && seg2_diverged_after_a);

        assert_eq!(
            state_bytes(&b),
            b_state_before_a_reseal,
            "Session B state must be bit-identical after Session A partial reseal"
        );

        // Interleaved post-reseal decode on BOTH Session B and Session A.
        b.append_ids(&[7]).unwrap();
        a.append_ids(&[9]).unwrap();
        b.append_ids(&[11]).unwrap();
        a.append_ids(&[13]).unwrap();
        let b_post_interleave_ids = b.committed_ids().to_vec();
        let b_post_interleave_logits = b.last_logits().unwrap().values.to_vec();
        let a_state_post_interleave = state_bytes(&a);

        // --- Case (ii): Between-boundaries edit (b1..b2) on forked Session B ---
        // Previously fell back to PromptReset::Cleared in 28a50068; now restores b1=128
        // and reseals b2'=200 while sharing seg0/seg1 with Session A.
        let b_partial_reset = b
            .reset_for_prompt_sealed(&prompt_b3, &[B0, B1, B2_B_NEW])
            .unwrap();
        assert_eq!(
            b_partial_reset,
            PromptReset::Restored {
                tokens: B1,
                seals: vec![B2_B_NEW],
            }
        );
        // Dropping old p2 on B frees old seg2 and old m2 (B was their sole owner
        // after A resealed), while seg0 and seg1 remain alive and shared via A and B.
        assert_eq!(orig_p2_weak.strong_count(), 0);
        assert_eq!(orig_seg2_weak.strong_count(), 0);
        assert_eq!(p2_mamba_weak.strong_count(), 0);
        assert!(orig_seg0_weak.strong_count() > 0 && orig_seg1_weak.strong_count() > 0);
        assert_eq!(b.saved_prefixes().len(), 2);
        assert_eq!(b.committed_ids(), &prompt_b3[..B1]);
        let b_own_mid_partial = b.prefix_ownership().unwrap();
        assert_eq!(
            b_own_mid_partial.shared_kv_bytes,
            B1 * attention::KV_ROW_BYTES
        );
        assert_eq!(
            b_own_mid_partial.private_kv_bytes,
            (B2_B_NEW - B1) * attention::KV_ROW_BYTES
        );
        let snap_2g_after_b_partial_reset_raw = mem_snap(&client, &device);

        // Prefill ONLY the 82-token suffix [B1..] instead of all 210 tokens!
        assert_eq!(
            b.prefill_ids(&prompt_b3[B1..], &mut || false).unwrap(),
            PrefillOutcome::Completed
        );
        let snap_2h_after_b_partial_prefill_raw = mem_snap(&client, &device);
        client.memory_cleanup();
        let snap_2h_after_b_partial_prefill_clean = mem_snap(&client, &device);

        assert_eq!(b.saved_prefixes().len(), 3);
        let (seg0_shared_after_b, seg1_shared_after_b, seg2_diverged_after_b, b_seg2_weak) = {
            let a_kv = a.saved_prefixes()[2].attention(1).unwrap();
            let b_kv = b.saved_prefixes()[2].attention(1).unwrap();
            assert_eq!(b_kv.segment_lengths(), vec![B0, B1 - B0, B2_B_NEW - B1]);
            let s0 = Arc::ptr_eq(&a_kv.segments()[0], &b_kv.segments()[0])
                && Arc::ptr_eq(&b_kv.segments()[0], &orig_seg0_weak.upgrade().unwrap());
            let s1 = Arc::ptr_eq(&a_kv.segments()[1], &b_kv.segments()[1])
                && Arc::ptr_eq(&b_kv.segments()[1], &orig_seg1_weak.upgrade().unwrap());
            let s2 = !Arc::ptr_eq(&a_kv.segments()[2], &b_kv.segments()[2]);
            (s0, s1, s2, Arc::downgrade(&b_kv.segments()[2]))
        };
        assert!(seg0_shared_after_b && seg1_shared_after_b && seg2_diverged_after_b);
        let b_own_after_partial = b.prefix_ownership().unwrap();
        assert_eq!(
            b_own_after_partial.shared_kv_bytes,
            B2_B_NEW * attention::KV_ROW_BYTES
        );
        assert_eq!(
            b_own_after_partial.private_kv_bytes,
            (CAP - B2_B_NEW) * attention::KV_ROW_BYTES
        );

        assert_eq!(
            state_bytes(&a),
            a_state_post_interleave,
            "Session A must be untouched by Session B partial reseal"
        );
        a.append_ids(&[15]).unwrap();
        let a_final_ids = a.committed_ids().to_vec();
        let a_final_logits = a.last_logits().unwrap().values.to_vec();
        let a_state_before_b_clear = state_bytes(&a);
        let b_partial_reseal_ids = b.committed_ids().to_vec();
        let b_partial_reseal_logits = b.last_logits().unwrap().values.to_vec();

        // --- Case (iv): Edit before b0 on forked Session B -> full PromptReset::Cleared ---
        let b_before_b0_reset = b.reset_for_prompt_sealed(&prompt_b4, &[]).unwrap();
        assert_eq!(b_before_b0_reset, PromptReset::Cleared);
        assert_eq!(b_seg2_weak.strong_count(), 0);
        assert!(orig_seg0_weak.strong_count() > 0 && orig_seg1_weak.strong_count() > 0);
        assert!(b.saved_prefixes().is_empty() && b.committed_ids().is_empty());
        assert!(attention_mixer(&b, 1).diagnostic_prefix().is_none());
        let b_own_cleared = b.prefix_ownership().unwrap();
        assert_eq!(b_own_cleared.shared_kv_bytes, 0);
        assert_eq!(b_own_cleared.private_kv_bytes, full_kv_bytes);
        let snap_2i_after_b_before_b0_cleared_raw = mem_snap(&client, &device);

        assert_eq!(
            b.prefill_ids(&prompt_b4, &mut || false).unwrap(),
            PrefillOutcome::Completed
        );
        let snap_2j_after_b_before_b0_prefill_raw = mem_snap(&client, &device);
        client.memory_cleanup();
        let snap_2j_after_b_before_b0_prefill_clean = mem_snap(&client, &device);

        assert_eq!(
            state_bytes(&a),
            a_state_before_b_clear,
            "Session A must be untouched by Session B before-b0 Cleared fallback"
        );
        let b_cleared_ids = b.committed_ids().to_vec();
        let b_cleared_logits = b.last_logits().unwrap().values.to_vec();

        // Release both sessions and clean pools before Stage 3 independent references.
        drop(a);
        drop(b);
        client.memory_cleanup();
        let snap_2k_after_drop_clean = mem_snap(&client, &device);

        // =========================================================================
        // Stage 3: Independent single-session reference parity on SAME DeviceModel
        // =========================================================================
        let parity_cases: [(&str, &[u32], &[f32]); 6] = [
            ("a_initial", &a_initial_ids, &a_initial_logits),
            (
                "b_pre_suffix_reseal",
                &b_pre_suffix_ids,
                &b_pre_suffix_logits,
            ),
            (
                "b_post_suffix_and_interleave",
                &b_post_interleave_ids,
                &b_post_interleave_logits,
            ),
            (
                "a_post_partial_reseal_and_interleave",
                &a_final_ids,
                &a_final_logits,
            ),
            (
                "b_post_partial_reseal",
                &b_partial_reseal_ids,
                &b_partial_reseal_logits,
            ),
            (
                "b_post_before_b0_cleared",
                &b_cleared_ids,
                &b_cleared_logits,
            ),
        ];
        let mut parity_report = serde_json::Map::new();
        for (label, ids, cand_logits) in parity_cases {
            let (ref_ids, ref_logits) = run_independent_ref(&model, l, ids);
            assert_eq!(ref_ids.as_slice(), ids, "{label}: committed_ids mismatch");
            let max_abs_diff = assert_logits_parity(&ref_logits, cand_logits, label);
            assert_eq!(
                max_abs_diff, 0.0,
                "{label}: expected exact 0.0 max_abs_diff against independent reference"
            );
            parity_report.insert(
                label.to_string(),
                json!({
                    "tokens": ids.len(),
                    "committed_ids_match": true,
                    "greedy_argmax": greedy_argmax(&ref_logits),
                    "greedy_match": true,
                    "max_abs_diff": max_abs_diff,
                }),
            );
        }

        println!(
            "TWO_SESSION_MULTIBOUNDARY_FORK_SIZING {}",
            json!({
                "fixture": {
                    "capacity": CAP,
                    "boundaries_initial": [B0, B1, B2],
                    "boundaries_after_a_partial_reseal": [B0, B1, B2_NEW],
                    "boundaries_after_b_partial_reseal": [B0, B1, B2_B_NEW],
                    "fixed_model_bytes": own_cfg.fixed_model_bytes,
                    "expert_bank_bytes": own_cfg.expert_bank_bytes,
                    "full_kv_bytes": full_kv_bytes,
                    "one_mamba_bytes": one_mamba_bytes,
                    "one_logits_bytes": one_logits_bytes,
                    "session_requirement_3_boundaries_bytes": single_session_req,
                },
                "sharing_proof": {
                    "device_model_shared": w_model,
                    "mamba_weights_shared": w_mamba,
                    "attention_weights_shared": w_attn,
                    "moe_weights_and_bank_shared": w_moe,
                    "fork_b_reseedable": true,
                    "fork_b_priced_boundaries": 3,
                    "fork_b_saved_prefixes_count": 3,
                    "fork_b_suffix_restore_reused_tail_handles": true,
                    "after_a_partial_reseal": {
                        "seg0_shared": seg0_shared_after_a,
                        "seg1_shared": seg1_shared_after_a,
                        "seg2_diverged_old_retained_by_b": seg2_diverged_after_a,
                        "b_state_untouched_bit_identical": true,
                    },
                    "after_b_partial_reseal": {
                        "reset_result": "PromptReset::Restored { tokens: 128, seals: [200] }",
                        "mid_private_kv_bytes": b_own_mid_partial.private_kv_bytes,
                        "post_shared_kv_bytes": b_own_after_partial.shared_kv_bytes,
                        "post_private_kv_bytes": b_own_after_partial.private_kv_bytes,
                        "replayed_tokens": prompt_b3.len() - B1,
                        "seg0_shared": seg0_shared_after_b,
                        "seg1_shared": seg1_shared_after_b,
                        "seg2_diverged": seg2_diverged_after_b,
                        "a_state_untouched_bit_identical": true,
                    },
                    "after_b_before_b0_cleared": {
                        "reset_result": "PromptReset::Cleared",
                        "cleared_private_kv_bytes": b_own_cleared.private_kv_bytes,
                        "a_state_untouched_bit_identical": true,
                    },
                },
                "memory_snapshots": {
                    "0_before_load": snap_0_before_load,
                    "1a_after_load": snap_1a_after_load,
                    "1b_single_raw": snap_1b_single_raw,
                    "1b_single_clean": snap_1b_single_clean,
                    "1c_single_mid_reseal_raw": snap_1c_single_mid_reseal_raw,
                    "1d_single_after_reseal_raw": snap_1d_single_after_reseal_raw,
                    "1d_single_after_reseal_clean": snap_1d_single_after_reseal_clean,
                    "1e_model_only_clean": snap_1e_model_only_clean,
                    "2a_one_session_raw": snap_2a_one_session_raw,
                    "2a_one_session_clean": snap_2a_one_session_clean,
                    "2b_two_after_fork_raw": snap_2b_two_after_fork_raw,
                    "2c_two_diverged_raw": snap_2c_two_diverged_raw,
                    "2d_after_b_suffix_raw": snap_2d_after_b_suffix_raw,
                    "2d_after_b_suffix_clean": snap_2d_after_b_suffix_clean,
                    "2e_mid_a_partial_reseal_raw": snap_2e_mid_a_partial_reseal_raw,
                    "2f_after_a_partial_reseal_raw": snap_2f_after_a_partial_reseal_raw,
                    "2f_after_a_partial_reseal_clean": snap_2f_after_a_partial_reseal_clean,
                    "2g_after_b_partial_reset_raw": snap_2g_after_b_partial_reset_raw,
                    "2h_after_b_partial_prefill_raw": snap_2h_after_b_partial_prefill_raw,
                    "2h_after_b_partial_prefill_clean": snap_2h_after_b_partial_prefill_clean,
                    "2i_after_b_before_b0_cleared_raw": snap_2i_after_b_before_b0_cleared_raw,
                    "2j_after_b_before_b0_prefill_raw": snap_2j_after_b_before_b0_prefill_raw,
                    "2j_after_b_before_b0_prefill_clean": snap_2j_after_b_before_b0_prefill_clean,
                    "2k_after_drop_clean": snap_2k_after_drop_clean,
                },
                "independent_parity": parity_report,
            })
        );
    })
    .join()
    .unwrap();
}

#[test]
fn session_host_two_session_full_model_120b_sizing_table() {
    // Pure CPU analytical verification against Mary's real Nemotron-3-Super
    // TextConfig dimensions (40 Mamba + 40 MoE + 8 Attention = 88 layers).
    const CAP: usize = 1 << 20; // 1,048,576
    const COVER: usize = 800_000;
    // Representative 6-level geometric cover boundaries ending at 800K:
    // oldest-to-newest segment lengths: 200K, 200K, 160K, 120K, 80K, 40K.
    const SEALS: [usize; 6] = [200_000, 400_000, 560_000, 680_000, 760_000, 800_000];
    let c = full_config(CAP);
    let l = Limits {
        capacity: CAP,
        max_resident_bytes: 96 << 30,
        max_chunk_bytes: 16 << 30,
    };

    let n_mamba = c
        .layers_block_type
        .iter()
        .filter(|k| matches!(k, LayerKind::Mamba))
        .count();
    let n_moe = c
        .layers_block_type
        .iter()
        .filter(|k| matches!(k, LayerKind::Moe))
        .count();
    let n_attn = c
        .layers_block_type
        .iter()
        .filter(|k| matches!(k, LayerKind::Attention))
        .count();
    assert_eq!((n_mamba, n_moe, n_attn), (40, 40, 8));

    let own = resident_ownership(&c, l).unwrap();
    let one_mamba = prefix::mamba_bytes(&c).unwrap();
    let one_logits = prefix::logits_bytes(&c).unwrap();
    let one_boundary = prefix::boundary_bytes(&c).unwrap();
    let kv_row_nvfp4 = n_attn * attention::KV_ROW_BYTES; // 8 * 288 = 2,304 B/tok
    let kv_row_bf16 = n_attn * (2 * c.num_key_value_heads * c.head_dim * 2); // 8 * 1,024 = 8,192 B/tok

    assert_eq!(own.expert_bank_bytes, 63_417_876_480);
    assert_eq!(one_mamba, 171_048_960);
    assert_eq!(one_logits, 524_288);
    assert_eq!(one_boundary, 171_573_248);
    assert_eq!(kv_row_nvfp4, 2_304);
    assert_eq!(kv_row_bf16, 8_192);

    let p6 = prefix_admission(&c, l, COVER + 100, &SEALS).unwrap();
    let after = p6.after_advance;
    assert_eq!(after.boundary_count, 6);
    assert_eq!(after.shared_kv_bytes, COVER * kv_row_nvfp4);
    assert_eq!(after.private_kv_bytes, (CAP - COVER) * kv_row_nvfp4);
    assert_eq!(after.shared_mamba_bytes, 6 * one_mamba);
    assert_eq!(after.private_mamba_bytes, one_mamba);
    assert_eq!(after.shared_logits_bytes, 6 * one_logits);

    let s1_device_state = after.shared_kv_bytes
        + after.private_kv_bytes
        + after.shared_mamba_bytes
        + after.private_mamba_bytes;
    let s2_marginal_device_at_fork = after.private_kv_bytes;
    let s2_marginal_device_after_advance = after.private_kv_bytes + one_mamba;

    let mut scenarios = Vec::new();
    for (name, dropped_boundaries, replaced_tokens) in [
        ("tail_only_keep_all_6", 0usize, 0usize),
        ("replace_newest_1_b5_40k", 1, 40_000),
        ("replace_newest_2_b4_b5_120k", 2, 120_000),
        ("replace_newest_3_b3_b5_240k", 3, 240_000),
        ("replace_newest_4_b2_b5_400k", 4, 400_000),
        ("replace_newest_5_b1_b5_600k", 5, 600_000),
        ("full_miss_replace_all_6_800k", 6, 800_000),
    ] {
        let extra_retained_kv = replaced_tokens * kv_row_nvfp4;
        let extra_retained_mamba = dropped_boundaries * one_mamba;
        let extra_retained_logits = dropped_boundaries * one_logits;
        let extra_retained_device = extra_retained_kv + extra_retained_mamba;

        let max_seg_tokens = match dropped_boundaries {
            0 => 0,
            1 => 40_000,
            2 => 80_000,
            3 => 120_000,
            4 => 160_000,
            5 | 6 => 200_000,
            _ => unreachable!(),
        };
        let prefill_working = if max_seg_tokens == 0 {
            0
        } else {
            prefill_admission(&c, l, COVER - replaced_tokens, max_seg_tokens)
                .unwrap()
                .device_working_bytes
        };
        let kv_tail_overlap = if dropped_boundaries == 0 {
            0
        } else {
            after.private_kv_bytes
        };
        scenarios.push(json!({
            "scenario": name,
            "dropped_boundaries": dropped_boundaries,
            "replaced_tokens": replaced_tokens,
            "extra_retained_kv_nvfp4_bytes": extra_retained_kv,
            "extra_retained_kv_bf16_comparison_bytes": replaced_tokens * kv_row_bf16,
            "extra_retained_mamba_bytes": extra_retained_mamba,
            "extra_retained_logits_host_bytes": extra_retained_logits,
            "extra_retained_device_bytes": extra_retained_device,
            "transient_kv_tail_overlap_bytes": kv_tail_overlap,
            "transient_largest_segment_prefill_working_bytes": prefill_working,
            "transient_peak_delta_over_2sess_device_bytes": extra_retained_device + kv_tail_overlap + prefill_working,
        }));
    }

    let cleared_extra_kv = COVER * kv_row_nvfp4;
    let cleared_prefill_working = prefill_admission(&c, l, 0, COVER)
        .unwrap()
        .device_working_bytes;

    println!(
        "FULL_MODEL_120B_SIZING {}",
        json!({
            "config": {
                "layers_mamba": n_mamba,
                "layers_moe": n_moe,
                "layers_attention": n_attn,
                "capacity": CAP,
                "cover_tokens": COVER,
                "seals": SEALS,
                "kv_row_nvfp4_bytes": kv_row_nvfp4,
                "kv_row_bf16_comparison_bytes": kv_row_bf16,
                "one_mamba_state_bytes": one_mamba,
                "one_logits_host_bytes": one_logits,
            },
            "fixed_shared_device_model": {
                "fixed_model_bytes": own.fixed_model_bytes,
                "expert_bank_bytes": own.expert_bank_bytes,
                "non_bank_fixed_bytes": own.fixed_model_bytes - own.expert_bank_bytes,
            },
            "admission_helpers": {
                "load_requirement_6_boundaries_bytes": load_requirement(&c, l, 6).unwrap(),
                "session_requirement_6_boundaries_bytes": session_requirement(&c, l, 6).unwrap(),
                "session_requirement_0_boundaries_bytes": session_requirement(&c, l, 0).unwrap(),
            },
            "steady_state_device_payload": {
                "session_1_with_6_boundaries_bytes": s1_device_state,
                "session_2_marginal_at_fork_bytes": s2_marginal_device_at_fork,
                "session_2_marginal_after_advance_bytes": s2_marginal_device_after_advance,
                "two_sessions_shared_prefix_total_device_state_bytes": s1_device_state + s2_marginal_device_after_advance,
            },
            "single_session_reseal_scenarios": scenarios,
            "bb4713a9_from_prefix_cleared_fallback_on_any_prefix_edit": {
                "extra_retained_kv_nvfp4_bytes": cleared_extra_kv,
                "full_cover_prefill_working_bytes": cleared_prefill_working,
                "transient_kv_overlap_bytes": after.private_kv_bytes,
                "transient_peak_delta_over_2sess_device_bytes": cleared_extra_kv + after.private_kv_bytes + cleared_prefill_working,
            },
        })
    );
}
