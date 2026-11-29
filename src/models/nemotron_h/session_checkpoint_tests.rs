//! Synthetic host blobs and reserved native fixtures; no live pile/checkpoint.
use super::super::tests::{
    config, enqueue_rejected_upload, fixture, fixture_capacity, fixture_layers, limits, state_bytes,
};
use super::*;
use crate::jsonfacts;
use std::collections::HashSet;
use std::ops::ControlFlow;
use triblespace::core::{
    blob::{
        encodings::{simplearchive::SimpleArchive, tensor::TENSOR_HEADER_LEN},
        MemoryBlobStore, MemoryBlobStoreSnapshot,
    },
    collection::{AdmissionPolicy, CollectionPolicy, CollectionSnapshotExt, CollectionStoreExt},
    repo::{pile::Pile, SnapshotSource},
};

pub(in crate::models::nemotron_h::session) fn host_checkpoint(
) -> (PrefixCheckpoint, MemoryBlobStore) {
    let mut store = MemoryBlobStore::new();
    let c = config();
    let ids: Vec<_> = (0..3).map(|_| *genid()).collect();
    // Lookup coordinates only; the host fixture does not claim an admitted
    // model collection or ask this empty descriptor to authenticate anything.
    let collection =
        Blob::<SimpleArchive>::new(anybytes::Bytes::from_source(Vec::<u8>::new())).get_handle();
    let source = Source {
        collection,
        root: *genid(),
        config: *genid(),
        tokenizer_binding: *genid(),
        tokenizer_base: *genid(),
        pre_tokenizer: *genid(),
    };
    let m = mamba_config(&c);
    let zeros = |dims: &[usize], width: usize| {
        anybytes::Bytes::from_source(vec![0u8; dims.iter().product::<usize>() * width])
    };
    let conv_shape = [1, m.layout().unwrap().conv_channels, m.conv_kernel];
    let recurrent_shape = [1, m.heads, m.head_dim, m.state_dim];
    let conv = put::<BF16, 3, _>(&mut store, conv_shape, zeros(&conv_shape, 2)).unwrap();
    let recurrent_payload: Vec<u8> = (0..recurrent_shape.iter().product::<usize>())
        .flat_map(|_| 0x3f80_0001u32.to_le_bytes())
        .collect();
    let recurrent = put::<F32, 4, _>(
        &mut store,
        recurrent_shape,
        anybytes::Bytes::from_source(recurrent_payload),
    )
    .unwrap();
    let mut chunks = Vec::new();
    for (start, rows) in [(0, 2), (2, 1)] {
        let shape = [rows, 2, 128];
        let payload =
            anybytes::Bytes::from_source(nvfp4_kv_payload(&(0..rows).collect::<Vec<_>>(), 0));
        let keys = put::<NVFP4, 3, _>(&mut store, shape, payload.clone()).unwrap();
        let values = put::<NVFP4, 3, _>(&mut store, shape, payload).unwrap();
        chunks.push(KvChunk {
            start,
            rows,
            keys,
            values,
        });
    }
    let last_logits =
        put::<F32, 1, _>(&mut store, [c.vocab_size], zeros(&[c.vocab_size], 4)).unwrap();
    (
        PrefixCheckpoint {
            provenance: PrefixProvenance {
                source,
                config: c,
                layers: ids,
                execution: PrefixExecution::NativeB1Nvfp4KvF32Mamba,
            },
            position: 3,
            tokens: Arc::from([1, 5, 7]),
            last_logits,
            layers: vec![
                PrefixLayer::Mamba {
                    position: 3,
                    conv,
                    recurrent,
                },
                PrefixLayer::Attention(chunks),
                PrefixLayer::Stateless,
            ],
        },
        store,
    )
}

/// Synthetic cache rows (`rows` names each row's pattern) as a typed NVFP4
/// payload: every code byte pattern (the `-0.0` code 8 included, `xor` to
/// tell K from V), finite scale bytes (never the E4M3 NaN), global 1.0.
pub(in crate::models::nemotron_h::session) fn nvfp4_kv_payload(rows: &[usize], xor: u8) -> Vec<u8> {
    let (c, s) = (attention::CODE_ROW_BYTES, attention::SCALE_ROW_BYTES);
    let mut payload: Vec<u8> = rows
        .iter()
        .flat_map(|&r| (0..c).map(move |i| ((r * c + i) as u8) ^ 0x80 ^ xor))
        .collect();
    payload.extend(
        rows.iter()
            .flat_map(|&r| (0..s).map(move |j| ((r * s + j) % 0x7f) as u8)),
    );
    payload.extend_from_slice(&1.0f32.to_le_bytes());
    payload
}

fn valid(c: &PrefixCheckpoint, store: &MemoryBlobStoreSnapshot) -> Result<()> {
    c.validate(store, &config(), &c.provenance.layers, limits(), &[1, 5, 7])
}

#[test]
fn checkpoint_host_typed_chunks_preserve_bits_and_own_views() {
    let (checkpoint, mut store) = host_checkpoint();
    let snapshot = store.snapshot().unwrap();
    valid(&checkpoint, &snapshot).unwrap();
    let PrefixLayer::Attention(chunks) = &checkpoint.layers[1] else {
        panic!()
    };
    assert_eq!(
        (
            chunks[0].start,
            chunks[0].rows,
            chunks[1].start,
            chunks[1].rows
        ),
        (0, 2, 2, 1)
    );
    assert_eq!(
        chunks[0].keys, chunks[0].values,
        "identical typed bytes share a handle, without model salt"
    );
    let view = read::<NVFP4, 3, _>(&snapshot, chunks[0].keys, [2, 2, 128]).unwrap();
    let PrefixLayer::Mamba { recurrent, .. } = &checkpoint.layers[0] else {
        panic!()
    };
    let m = mamba_config(&config());
    let recurrence =
        read::<F32, 4, _>(&snapshot, *recurrent, [1, m.heads, m.head_dim, m.state_dim]).unwrap();
    let expected = nvfp4_kv_payload(&[0, 1], 0);
    drop(snapshot);
    drop(store);
    assert_eq!(
        view.payload().as_ref(),
        expected.as_slice(),
        "owning view outlives the store and snapshot"
    );
    // Codes, scales and the 1.0 global as stored: no host decode/requantization.
    assert_eq!(view.payload().len(), 2 * 128 + 2 * 16 + 4);
    assert_eq!(&view.payload()[..4], &[0x80, 0x81, 0x82, 0x83]);
    assert_eq!(&view.payload()[2 * 144..], &1.0f32.to_le_bytes());
    assert!(
        recurrence
            .payload()
            .chunks_exact(4)
            .all(|v| v == 0x3f80_0001u32.to_le_bytes()),
        "F32 recurrent bits not representable as BF16 must survive unchanged"
    );
}

#[test]
fn checkpoint_host_rejects_kv_gaps_overlaps_empty_and_overflow_ranges() {
    let (checkpoint, mut store) = host_checkpoint();
    let snapshot = store.snapshot().unwrap();
    for (start, rows) in [(1, 1), (3, 1), (2, 0), (usize::MAX, 2), (2, 2)] {
        let mut wrong = checkpoint.clone();
        let PrefixLayer::Attention(chunks) = &mut wrong.layers[1] else {
            panic!()
        };
        chunks[1].start = start;
        chunks[1].rows = rows;
        assert!(valid(&wrong, &snapshot).is_err());
    }
    let mut incomplete = checkpoint.clone();
    let PrefixLayer::Attention(chunks) = &mut incomplete.layers[1] else {
        panic!()
    };
    chunks.pop();
    assert!(valid(&incomplete, &snapshot).is_err());
    valid(&checkpoint, &snapshot).unwrap();
}

#[test]
fn checkpoint_host_requires_exact_tokens_config_layers_and_hybrid_boundary() {
    let (checkpoint, mut store) = host_checkpoint();
    let snapshot = store.snapshot().unwrap();
    assert!(checkpoint
        .validate(
            &snapshot,
            &config(),
            &checkpoint.provenance.layers,
            limits(),
            &[1, 5]
        )
        .is_err());
    let mut empty_tokens = checkpoint.clone();
    empty_tokens.position = 0;
    empty_tokens.tokens = Arc::from([]);
    assert!(empty_tokens
        .validate(
            &snapshot,
            &config(),
            &checkpoint.provenance.layers,
            limits(),
            &[]
        )
        .is_err());
    for change in 0..7 {
        let mut wrong = checkpoint.clone();
        match change {
            0 => wrong.position = 2,
            1 => wrong.tokens = Arc::from([1, 5, 32]),
            2 => wrong.provenance.config.layer_norm_epsilon *= 2.0,
            3 => wrong.provenance.layers.swap(0, 1),
            4 => wrong.layers.swap(0, 1),
            5 => {
                wrong.layers.pop();
            }
            6 => {
                if let PrefixLayer::Mamba { position, .. } = &mut wrong.layers[0] {
                    *position = 2;
                }
            }
            _ => unreachable!(),
        }
        assert!(wrong
            .validate(
                &snapshot,
                &config(),
                &checkpoint.provenance.layers,
                limits(),
                &[1, 5, 7]
            )
            .is_err());
    }
    valid(&checkpoint, &snapshot).unwrap();
}

#[test]
fn checkpoint_host_rejects_missing_malformed_shape_dtype_and_logits() {
    let (checkpoint, mut store) = host_checkpoint();
    let empty = MemoryBlobStore::new().snapshot().unwrap();
    assert!(valid(&checkpoint, &empty).is_err());
    let mut wrong = checkpoint.clone();
    // Same byte width does not imply same dimensions; no flatten-and-relabel.
    let conv = put::<BF16, 3, _>(
        &mut store,
        [1, 1, mamba_config(&config()).extents(1, 1).unwrap().conv],
        anybytes::Bytes::from_source(vec![
            0u8;
            mamba_config(&config()).extents(1, 1).unwrap().conv * 2
        ]),
    )
    .unwrap();
    if let PrefixLayer::Mamba { conv: target, .. } = &mut wrong.layers[0] {
        *target = conv;
    }
    assert!(valid(&wrong, &store.snapshot().unwrap()).is_err());
    // A deliberately mislabelled F32 payload cannot enter the BF16 shape.
    // Same-width F16/BF16 provenance is the typed query boundary's contract;
    // the raw bytes cannot prove their own interpretation.
    let fp32 =
        leaf::leaf_blob::<F32, 3>([2, 2, 128], anybytes::Bytes::from_source(vec![0u8; 2048]))
            .unwrap();
    let bad = store.insert(fp32.transmute::<Tensor<NVFP4, 3>>());
    wrong = checkpoint.clone();
    if let PrefixLayer::Attention(chunks) = &mut wrong.layers[1] {
        chunks[0].keys = bad;
    }
    assert!(valid(&wrong, &store.snapshot().unwrap()).is_err());
    // Exact-length malicious header, rejected before decoder multiplication.
    let mut raw = vec![0; TENSOR_HEADER_LEN + 1024];
    for offset in [0, 8, 16] {
        raw[offset..offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    }
    let bad = store.insert(Blob::<Tensor<NVFP4, 3>>::new(anybytes::Bytes::from_source(
        raw,
    )));
    if let PrefixLayer::Attention(chunks) = &mut wrong.layers[1] {
        chunks[0].keys = bad;
    }
    assert!(valid(&wrong, &store.snapshot().unwrap()).is_err());
    // The device rows carry no global scale and no NaN block scale: a
    // well-typed payload with either is refused before anything is uploaded.
    for (at, byte) in [
        (2 * 144 + 3, 0x40u8),
        (2 * 128 + 5, 0x7f),
        (2 * 128 + 5, 0xff),
    ] {
        let mut payload = nvfp4_kv_payload(&[0, 1], 0);
        payload[at] = byte;
        let bad = put::<NVFP4, 3, _>(
            &mut store,
            [2, 2, 128],
            anybytes::Bytes::from_source(payload),
        )
        .unwrap();
        wrong = checkpoint.clone();
        if let PrefixLayer::Attention(chunks) = &mut wrong.layers[1] {
            chunks[0].values = bad;
        }
        assert!(
            valid(&wrong, &store.snapshot().unwrap()).is_err(),
            "payload byte {at} = {byte:#04x}"
        );
    }
    wrong = checkpoint.clone();
    let values: Vec<u8> = vec![f32::NAN; config().vocab_size]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    wrong.last_logits = put::<F32, 1, _>(
        &mut store,
        [config().vocab_size],
        anybytes::Bytes::from_source(values),
    )
    .unwrap();
    assert!(valid(&wrong, &store.snapshot().unwrap()).is_err());
    valid(&checkpoint, &store.snapshot().unwrap()).unwrap();
}

#[test]
fn checkpoint_host_new_tensor_preserves_previous_immutable_selection() {
    let (old, mut store) = host_checkpoint();
    let before = store.snapshot().unwrap();
    let mut newer = old.clone();
    newer.last_logits = put::<F32, 1, _>(
        &mut store,
        [config().vocab_size],
        anybytes::Bytes::from_source(
            vec![1f32; config().vocab_size]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
    )
    .unwrap();
    assert_ne!(newer.last_logits, old.last_logits);
    valid(&old, &before).unwrap();
    assert!(valid(&newer, &before).is_err());
    valid(&newer, &store.snapshot().unwrap()).unwrap();
    valid(&old, &store.snapshot().unwrap()).unwrap();
}

#[test]
#[ignore = "reserved CUDA: typed prefix export/restore across two local model owners and private continuation"]
fn checkpoint_gpu_restores_exact_state_and_independent_continuation() {
    checkpoint_roundtrip(&[1, 5, 7], limits(), 2);
}

#[test]
#[ignore = "reserved CUDA: same-recipe full-256 ROW48 seed checkpoint and private continuation"]
fn checkpoint_gpu_full_tile_restores_exact_state_and_independent_continuation() {
    let seed: Vec<_> = (0..MAX_CHUNK).map(|i| [1, 5, 7][i % 3]).collect();
    checkpoint_roundtrip(
        &seed,
        Limits {
            capacity: 260,
            max_chunk_bytes: 256 << 20,
            ..limits()
        },
        128,
    );
}

fn checkpoint_roundtrip(seed: &[u32], l: Limits, export_rows: usize) {
    let (snapshot, source, ids) = fixture_capacity(l.capacity);
    let mut c = config();
    c.max_position_embeddings = l.capacity;
    let o = resident_ownership(&c, l).unwrap();
    assert!(2 * o.fixed_model_bytes + 5 * o.private_state_bytes + l.max_chunk_bytes < 4 << 30);
    let mut producer = Session::from_snapshot_seed(
        snapshot.clone(),
        source,
        &ids,
        CudaDevice { index: 0 },
        l,
        seed,
    )
    .unwrap();
    assert!(
        producer.saved_prefix().is_none(),
        "partial seed has no exportable Prefix"
    );
    producer.append_ids(seed).unwrap();
    let prefix = producer.saved_prefix().unwrap().clone();
    let expected = state_bytes(&producer);
    let expected_logits = producer.last_logits().unwrap().values.to_vec();
    let mut blobs = MemoryBlobStore::new();
    assert!(prefix.export(&mut blobs, 0).is_err());
    let checkpoint = prefix.export(&mut blobs, export_rows).unwrap();
    let blobs = blobs.snapshot().unwrap();
    let mut other =
        Session::from_snapshot(snapshot, source, &ids, CudaDevice { index: 0 }, l).unwrap();
    let destination = other.device_model().clone();
    assert!(!prefix.compatible_with(&destination));
    let rejected = other.restore_checkpoint(&checkpoint, &blobs, seed, |_, _| {
        Err("caller rejects arithmetic profile".into())
    });
    assert!(rejected.err().unwrap().contains("caller rejects"));
    assert_eq!(other.status(), Status::Ready);
    assert!(other.committed_ids().is_empty() && other.pending.is_empty());
    other
        .restore_checkpoint(&checkpoint, &blobs, seed, |provenance, model| {
            // Concrete policy for this fixture: both loaders used the SAME held
            // immutable snapshot and selections, with the same native executable.
            assert!(std::ptr::eq(
                model.snapshot(),
                producer.device_model().snapshot()
            ));
            assert_eq!(provenance.source, model.source());
            Ok(())
        })
        .unwrap();
    let restored = other.saved_prefix().unwrap().clone();
    assert!(restored.compatible_with(&destination));
    let mut a = other;
    assert_eq!(state_bytes(&a), expected);
    assert_eq!(a.last_logits().unwrap().values, expected_logits);
    assert_eq!(
        a.prefix_ownership().unwrap().shared_kv_bytes,
        seed.len() * attention::KV_ROW_BYTES
    );
    assert_eq!(
        a.prefix_ownership().unwrap().private_kv_bytes,
        (l.capacity - seed.len()) * attention::KV_ROW_BYTES
    );
    let mut b = Session::from_prefix(destination, restored, l).unwrap();
    producer.append_ids(&[9]).unwrap();
    a.append_ids(&[9]).unwrap();
    assert_eq!(state_bytes(&a), state_bytes(&producer));
    assert_eq!(
        a.last_logits().unwrap().values,
        producer.last_logits().unwrap().values
    );
    assert_eq!(
        state_bytes(&b),
        expected,
        "private continuation cannot overwrite shared checkpoint"
    );
    b.append_ids(&[2]).unwrap();
    a.restore_prefix().unwrap();
    assert_eq!(state_bytes(&a), expected);
    drop(producer);
    drop(prefix);
    drop(checkpoint);
    drop(blobs);
    // Destination state owns its allocations independently of host blob views.
    a.append_ids(&[2]).unwrap();
    assert_eq!(state_bytes(&a), state_bytes(&b));
}

#[test]
#[ignore = "reserved CUDA: checked origin upload rejection cannot publish restored Prefix"]
fn checkpoint_gpu_failed_origin_upload_never_publishes_restore() {
    let (snapshot, source, ids) = fixture();
    let mut producer = Session::from_snapshot_seed(
        snapshot,
        source,
        &ids,
        CudaDevice { index: 0 },
        limits(),
        &[1, 5, 7],
    )
    .unwrap();
    producer.append_ids(&[1, 5, 7]).unwrap();
    let mut blobs = MemoryBlobStore::new();
    let checkpoint = producer
        .saved_prefix()
        .unwrap()
        .export(&mut blobs, 1)
        .unwrap();
    let snapshot = blobs.snapshot().unwrap();
    let caller = StreamId::current();
    let origin = std::thread::spawn(StreamId::current).join().unwrap();
    let mut destination = origin
        .executes(|| Session::from_device_model(producer.device_model().clone(), limits()))
        .unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        destination.restore_checkpoint_inner(
            &checkpoint,
            &snapshot,
            &[1, 5, 7],
            |_, _| Ok(()),
            |_, _| {
                assert_eq!(StreamId::current(), origin);
                panic!("injected restore unwind after actual uploads");
            },
        )
    }));
    assert!(result.is_err());
    assert_eq!(StreamId::current(), caller);
    assert_eq!(destination.status(), Status::Poisoned);
    assert!(destination.saved_prefix().is_none() && destination.pending.len() == 6);
    let retained = destination.pending.len();
    destination.fault = Some(Fault::Reset);
    assert!(destination.reset().is_err());
    assert_eq!(
        destination.pending.len(),
        retained,
        "failed reset cannot retire uncertain restore operands"
    );
    destination.fault = None;
    destination.reset().unwrap();
    assert!(destination.pending.is_empty());
    let result = destination.restore_checkpoint_inner(
        &checkpoint,
        &snapshot,
        &[1, 5, 7],
        |_, _| Ok(()),
        |model, boundaries| {
            let Boundary::Mamba(state) = &boundaries[0] else {
                panic!()
            };
            enqueue_rejected_upload(&model.device, state.conv().handle.clone());
        },
    );
    assert!(result.err().unwrap().contains("checkpoint CUDA completion"));
    assert_eq!(StreamId::current(), caller);
    assert_eq!(destination.status(), Status::Poisoned);
    assert!(destination.saved_prefix().is_none() && destination.pending.len() == 6);
    // No inference/recovery after the defined checked descriptor rejection.
    // The caller still owns the original immutable checkpoint and host blobs.
    assert_eq!(checkpoint.tokens.as_ref(), &[1, 5, 7]);
    // Ordinary owner Drop uses the established managed stream/drop-queue path;
    // it is not a successful recovery or a claimed drain of a failed context.
    drop(destination);
}

#[test]
#[ignore = "reserved CUDA: segmented multi-boundary prefix export/restore across segment seams"]
fn checkpoint_gpu_multiseal_segmented_prefix_exports_and_restores_across_segments() {
    let l = Limits {
        capacity: 16,
        ..limits()
    };
    let (snapshot, source, ids) = fixture_capacity(l.capacity);
    let seed = [1u32, 5, 7, 3, 2, 4];
    let seals = [2usize, 4, 6];
    let mut producer = Session::from_snapshot_seeds(
        snapshot.clone(),
        source,
        &ids,
        CudaDevice { index: 0 },
        l,
        &seed,
        &seals,
    )
    .unwrap();
    assert!(producer.saved_prefix().is_none());
    assert!(producer.saved_prefixes().is_empty());
    assert_eq!(
        producer.prefill_ids(&seed, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(producer.saved_prefixes().len(), 3);
    let prefix = producer.saved_prefix().unwrap().clone();
    assert_eq!(prefix.token_ids(), &seed);
    assert_eq!(prefix.segment_lengths(), vec![2, 2, 2]);
    let expected_state = state_bytes(&producer);
    let expected_logits = producer.last_logits().unwrap().values.to_vec();

    // Chunk size 3 crosses BOTH segment seams (2 and 4): chunk 0 spans [0..2]+[2..3],
    // chunk 1 spans [3..4]+[4..6].
    let mut blobs = MemoryBlobStore::new();
    let checkpoint = prefix.export(&mut blobs, 3).unwrap();
    let blobs = blobs.snapshot().unwrap();
    let PrefixLayer::Attention(chunks) = &checkpoint.layers[1] else {
        panic!("expected attention layer at index 1");
    };
    assert_eq!(chunks.len(), 2);
    assert_eq!((chunks[0].start, chunks[0].rows), (0, 3));
    assert_eq!((chunks[1].start, chunks[1].rows), (3, 3));

    let mut other =
        Session::from_snapshot(snapshot, source, &ids, CudaDevice { index: 0 }, l).unwrap();
    other
        .restore_checkpoint(&checkpoint, &blobs, &seed, |provenance, model| {
            assert_eq!(provenance.source, model.source());
            Ok(())
        })
        .unwrap();
    assert_eq!(state_bytes(&other), expected_state);
    assert_eq!(other.last_logits().unwrap().values, expected_logits);
    assert_eq!(
        other.prefix_ownership().unwrap().shared_kv_bytes,
        seed.len() * attention::KV_ROW_BYTES
    );

    // Continuation after restored contiguous checkpoint agrees with segmented producer
    // (NVFP4 multi-run vs single-run grouping tolerance + exact greedy argmax).
    producer.append_ids(&[9]).unwrap();
    other.append_ids(&[9]).unwrap();
    let prod_logits = producer.last_logits().unwrap().values;
    let rest_logits = other.last_logits().unwrap().values;
    for (&a, &b) in prod_logits.iter().zip(rest_logits) {
        assert!((a - b).abs() <= 0.02 + 0.02 * a.abs(), "a={a} b={b}");
    }
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.total_cmp(y))
            .map(|(i, _)| i)
            .unwrap()
    };
    assert_eq!(argmax(prod_logits), argmax(rest_logits));
}

// ---------------------------------------------------------------------------
// Multi-boundary prefix stack host & GPU tests
// ---------------------------------------------------------------------------

struct CheckpointTestPile(std::path::PathBuf);
impl CheckpointTestPile {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("mary-stack-ckpt-{}.pile", *genid()));
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        Self(path)
    }
}
impl Drop for CheckpointTestPile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn host_stack_checkpoint() -> (PrefixStackCheckpoint, MemoryBlobStore) {
    let mut store = MemoryBlobStore::new();
    let mut c = config();
    c.max_position_embeddings = 16;
    let ids: Vec<_> = (0..3).map(|_| *genid()).collect();
    let collection =
        Blob::<SimpleArchive>::new(anybytes::Bytes::from_source(Vec::<u8>::new())).get_handle();
    let source = Source {
        collection,
        root: *genid(),
        config: *genid(),
        tokenizer_binding: *genid(),
        tokenizer_base: *genid(),
        pre_tokenizer: *genid(),
    };
    let m = mamba_config(&c);
    let conv_shape = [1, m.layout().unwrap().conv_channels, m.conv_kernel];
    let rec_shape = [1, m.heads, m.head_dim, m.state_dim];
    let tokens: Arc<[u32]> = Arc::from([1u32, 5, 7, 3, 2, 4, 9, 6, 8]);
    let positions = [3usize, 6, 9];
    let mut boundaries = Vec::new();
    let mut prev = 0usize;
    for (idx, &pos) in positions.iter().enumerate() {
        let rows = pos - prev;
        let row_pat: Vec<usize> = (prev..pos).collect();
        let keys = put::<NVFP4, 3, _>(
            &mut store,
            [rows, 2, 128],
            anybytes::Bytes::from_source(nvfp4_kv_payload(&row_pat, 0)),
        )
        .unwrap();
        let values = put::<NVFP4, 3, _>(
            &mut store,
            [rows, 2, 128],
            anybytes::Bytes::from_source(nvfp4_kv_payload(&row_pat, 0x22)),
        )
        .unwrap();
        let conv = put::<BF16, 3, _>(
            &mut store,
            conv_shape,
            anybytes::Bytes::from_source(vec![
                (idx as u8) + 1;
                conv_shape.iter().product::<usize>() * 2
            ]),
        )
        .unwrap();
        let rec_bits = 0x3f80_0010u32 + idx as u32;
        let recurrent = put::<F32, 4, _>(
            &mut store,
            rec_shape,
            anybytes::Bytes::from_source(
                (0..rec_shape.iter().product::<usize>())
                    .flat_map(|_| rec_bits.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
        )
        .unwrap();
        let last_logits = put::<F32, 1, _>(
            &mut store,
            [c.vocab_size],
            anybytes::Bytes::from_source(
                (0..c.vocab_size)
                    .flat_map(|i| ((idx * 32 + i) as f32).to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
        )
        .unwrap();
        boundaries.push(PrefixStackBoundary {
            position: pos,
            last_logits,
            layers: vec![
                PrefixLayer::Mamba {
                    position: pos,
                    conv,
                    recurrent,
                },
                PrefixLayer::Attention(vec![KvChunk {
                    start: prev,
                    rows,
                    keys,
                    values,
                }]),
                PrefixLayer::Stateless,
            ],
        });
        prev = pos;
    }
    (
        PrefixStackCheckpoint {
            provenance: PrefixProvenance {
                source,
                config: c,
                layers: ids,
                execution: PrefixExecution::NativeB1Nvfp4KvF32Mamba,
            },
            seal_boundary_budget: 4,
            tokens,
            boundaries,
        },
        store,
    )
}

#[test]
fn checkpoint_host_stack_validates_dedup_and_refuses_invalid_structures() {
    let (stack, mut store) = host_stack_checkpoint();
    let l = Limits {
        capacity: 16,
        ..limits()
    };
    let snap = store.snapshot().unwrap();
    let c = stack.provenance.config.clone();
    let lids = stack.provenance.layers.clone();
    let toks = stack.tokens.clone();
    stack.validate(&snap, &c, &lids, l, &toks).unwrap();

    // boundary_checkpoint materializes each boundary cleanly with cumulative chunks.
    for (i, expected_len) in [3usize, 6, 9].into_iter().enumerate() {
        let single = stack.boundary_checkpoint(i).unwrap();
        assert_eq!(single.position, expected_len);
        assert_eq!(single.tokens.as_ref(), &toks[..expected_len]);
        single
            .validate(&snap, &c, &lids, l, &toks[..expected_len])
            .unwrap();
        let PrefixLayer::Attention(chunks) = &single.layers[1] else {
            panic!();
        };
        assert_eq!(chunks.len(), i + 1);
    }

    // Refuse empty boundaries.
    let mut empty = stack.clone();
    empty.boundaries.clear();
    assert!(empty.validate(&snap, &c, &lids, l, &toks).is_err());

    // Refuse non-monotonic boundary lengths (duplicate or decreasing).
    let mut dup_pos = stack.clone();
    dup_pos.boundaries[1].position = 3;
    assert!(dup_pos.validate(&snap, &c, &lids, l, &toks).is_err());
    let mut dec_pos = stack.clone();
    dec_pos.boundaries[1].position = 2;
    assert!(dec_pos.validate(&snap, &c, &lids, l, &toks).is_err());

    // Refuse budget < boundaries.len() or > capacity.
    let mut small_budget = stack.clone();
    small_budget.seal_boundary_budget = 2;
    assert!(small_budget.validate(&snap, &c, &lids, l, &toks).is_err());
    let mut huge_budget = stack.clone();
    huge_budget.seal_boundary_budget = 17;
    assert!(huge_budget.validate(&snap, &c, &lids, l, &toks).is_err());

    // Refuse KV segment gap / wrong start (e.g. boundary 1 starting at 0 instead of 3).
    let mut overlap = stack.clone();
    if let PrefixLayer::Attention(chunks) = &mut overlap.boundaries[1].layers[1] {
        chunks[0].start = 0;
    }
    assert!(overlap.validate(&snap, &c, &lids, l, &toks).is_err());

    // Refuse missing KV blob.
    let empty_store = MemoryBlobStore::new().snapshot().unwrap();
    assert!(stack.validate(&empty_store, &c, &lids, l, &toks).is_err());

    // Refuse corrupt KV segment (global scale != 1.0).
    let mut bad_payload = nvfp4_kv_payload(&[3, 4, 5], 0);
    let len = bad_payload.len();
    bad_payload[len - 1] = 0x40;
    let bad_h = put::<NVFP4, 3, _>(
        &mut store,
        [3, 2, 128],
        anybytes::Bytes::from_source(bad_payload),
    )
    .unwrap();
    let mut corrupt = stack.clone();
    if let PrefixLayer::Attention(chunks) = &mut corrupt.boundaries[1].layers[1] {
        chunks[0].keys = bad_h;
    }
    assert!(corrupt
        .validate(&store.snapshot().unwrap(), &c, &lids, l, &toks)
        .is_err());

    // Refuse config / layer order mismatch.
    let mut wrong_cfg = c.clone();
    wrong_cfg.layer_norm_epsilon *= 2.0;
    assert!(stack.validate(&snap, &wrong_cfg, &lids, l, &toks).is_err());
    let mut swapped_lids = lids.clone();
    swapped_lids.swap(0, 1);
    assert!(stack.validate(&snap, &c, &swapped_lids, l, &toks).is_err());
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn handle_memory_id(handle: &cubecl::server::Handle) -> u64 {
    let dbg = format!("{handle:?}");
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

fn handle_quad_ids(handles: [&cubecl::server::Handle; 4]) -> [u64; 4] {
    [
        handle_memory_id(handles[0]),
        handle_memory_id(handles[1]),
        handle_memory_id(handles[2]),
        handle_memory_id(handles[3]),
    ]
}

#[test]
#[ignore = "reserved CUDA: 3-boundary stack pile export/restore, 0-dup GPU KV, 0.0 diff parity, fork and partial reseal"]
fn checkpoint_gpu_multiboundary_stack_pile_roundtrip_parity_dedup_and_reseal() {
    const CAP: usize = 32;
    const S0: usize = 4;
    const S1: usize = 8;
    const S2: usize = 12;
    const BUDGET: usize = 4;

    let l = Limits {
        capacity: CAP,
        max_resident_bytes: 4 << 30,
        max_chunk_bytes: 256 << 20,
    };
    // 5-layer synthetic Nemotron-H fixture: 2 Mamba, 2 Attention, 1 MoE.
    let (snapshot, source, layer_ids) = fixture_layers(
        CAP,
        512,
        Some(&["mamba", "attention", "moe", "mamba", "attention"]),
    );
    let attn_layers = [1usize, 4usize];
    let seed = [1u32, 5, 7, 3, 2, 4, 9, 6, 8, 10, 12, 14];
    let seals = [S0, S1, S2];

    let mut live_a = Session::from_snapshot_seeds_with_budget(
        snapshot.clone(),
        source,
        &layer_ids,
        CudaDevice { index: 0 },
        l,
        &seed,
        &seals,
        BUDGET,
    )
    .unwrap();
    assert_eq!(
        live_a.prefill_ids(&seed, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(live_a.saved_prefixes().len(), 3);
    assert_eq!(live_a.priced_boundaries(), BUDGET);

    // Live in-memory fork sharing the 3 sealed boundaries.
    let mut live_b = Session::from_prefixes_with_budget(
        live_a.device_model().clone(),
        live_a.saved_prefixes(),
        l,
        BUDGET,
    )
    .unwrap();

    // Capture live intermediate boundary states & logits via temporary forks
    // before any continuations, so we can check byte-equal parity at EVERY boundary.
    let live_state_s2 = state_bytes(&live_a);
    let live_logits_s2 = live_a.last_logits().unwrap().values.to_vec();
    let (live_state_s0, live_logits_s0) = {
        let mut tmp = Session::from_prefixes_with_budget(
            live_a.device_model().clone(),
            live_a.saved_prefixes(),
            l,
            BUDGET,
        )
        .unwrap();
        tmp.restore_prefix_at(0).unwrap();
        (
            state_bytes(&tmp),
            tmp.last_logits().unwrap().values.to_vec(),
        )
    };
    let (live_state_s1, live_logits_s1) = {
        let mut tmp = Session::from_prefixes_with_budget(
            live_a.device_model().clone(),
            live_a.saved_prefixes(),
            l,
            BUDGET,
        )
        .unwrap();
        tmp.restore_prefix_at(1).unwrap();
        (
            state_bytes(&tmp),
            tmp.last_logits().unwrap().values.to_vec(),
        )
    };

    // Export the 3-boundary stack into a real scratch Pile with manifest.
    let pile_path = CheckpointTestPile::new();
    let mut pile = Pile::open(&pile_path.0).unwrap();
    let signer = ed25519_dalek::SigningKey::from_bytes(&[0x64; 32]);
    let policy = CollectionPolicy::new(
        AdmissionPolicy::direct(signer.verifying_key()),
        AdmissionPolicy::direct(signer.verifying_key()),
    );
    let ckpt_collection = pile
        .collection("multiboundary-stack-gpu-test", policy)
        .unwrap();

    // Persist the model config JSON facts into the scratch pile so encode_stack
    // / visit_selected_stack read model_facts natively from the reopened pile.
    let cfg_json = jsonfacts::load_json(snapshot.facts(), snapshot.store(), source.config).unwrap();
    let mut cfg_facts = Fragment::empty();
    let saved_cfg_id = jsonfacts::save_json(&cfg_json, &mut pile, &mut cfg_facts).unwrap();
    assert_eq!(saved_cfg_id, source.config);
    let model_facts = pile
        .put::<SimpleArchive, _>(cfg_facts.into_facts())
        .unwrap();

    // Export using chunk_rows = 16 (>= max segment length 4) -> 1 blob per segment plane.
    let exported = live_a.export_prefix_stack(&mut pile, 16).unwrap();
    assert_eq!(exported.seal_boundary_budget, BUDGET);
    assert_eq!(exported.boundaries.len(), 3);
    let reader = pile.snapshot().unwrap();
    let manifest_frag =
        checkpoint_manifest::encode_stack(&reader, &mut pile, &exported, model_facts, l).unwrap();
    let stack_root = manifest_frag.root().unwrap();
    drop(reader);
    pile.commit(ckpt_collection, &signer, manifest_frag)
        .unwrap();
    pile.flush().unwrap();
    pile.close().unwrap();

    // Reopen the scratch pile cleanly from disk and decode via visit_selected_stack.
    let mut reopened = Pile::open(&pile_path.0).unwrap();
    let pile_reader = reopened.snapshot().unwrap();
    let observed = pile_reader.collection(ckpt_collection).unwrap();
    let pile_facts = observed.view::<TribleSet>().unwrap();
    let mut decoded_stacks = Vec::new();
    let flow = checkpoint_manifest::visit_selected_stack(
        &pile_reader,
        &pile_facts,
        stack_root,
        l,
        |actual_img, res| {
            assert_eq!(actual_img, model_facts);
            decoded_stacks.push(res);
            ControlFlow::Continue(())
        },
    );
    assert!(flow.is_continue());
    assert_eq!(decoded_stacks.len(), 1);
    let decoded = decoded_stacks.pop().unwrap().unwrap();
    assert_eq!(decoded.seal_boundary_budget, BUDGET);
    assert_eq!(decoded.boundaries.len(), 3);

    // Proof 1: Disk/Pile KV blob deduplication across all 3 boundaries & 2 attention layers.
    // Every segment [0..S0], [S0..S1], [S1..S2] is stored ONCE across all 3 boundaries, so
    // total referenced KV row bytes across all 3 boundaries equal the single deepest prefix
    // (S2 * KV_ROW_BYTES * attn_layers), NOT the cumulative sum ((S0 + S1 + S2) * ...).
    // (In this synthetic fixture k_proj and v_proj share identical weights, so content-addressed
    // deduplication collapses K and V handles too, yielding 6 unique blobs across 12 K/V slots.)
    let mut referenced_kv_slots = 0usize;
    let mut referenced_kv_row_bytes = 0usize;
    let mut distinct_kv_blobs = HashSet::new();
    let mut distinct_kv_row_bytes = 0usize;
    let mut original_b0_b1_handles = Vec::new();
    for (b_idx, b) in decoded.boundaries.iter().enumerate() {
        for &layer_idx in &attn_layers {
            let PrefixLayer::Attention(chunks) = &b.layers[layer_idx] else {
                panic!("expected attention layer at {layer_idx}");
            };
            assert_eq!(chunks.len(), 1);
            if b_idx < 2 {
                original_b0_b1_handles.push((chunks[0].keys, chunks[0].values));
            }
            for handle in [chunks[0].keys, chunks[0].values] {
                referenced_kv_slots += 1;
                let blob: Blob<Tensor<NVFP4, 3>> = pile_reader.get(handle).unwrap();
                let view = leaf::read_leaf(blob).unwrap();
                let plane_bytes = view.payload().len() - 4;
                referenced_kv_row_bytes += plane_bytes;
                if distinct_kv_blobs.insert(handle) {
                    distinct_kv_row_bytes += plane_bytes;
                }
            }
        }
    }
    let expected_kv_slots = 3 * 2 * attn_layers.len(); // 3 segments * (K,V) * 2 attn layers = 12
    let expected_deepest_kv_bytes = S2 * attention::KV_ROW_BYTES * attn_layers.len();
    let naive_cumulative_kv_bytes = (S0 + S1 + S2) * attention::KV_ROW_BYTES * attn_layers.len();
    assert_eq!(referenced_kv_slots, expected_kv_slots);
    assert_eq!(referenced_kv_row_bytes, expected_deepest_kv_bytes);
    assert_eq!(referenced_kv_row_bytes * 2, naive_cumulative_kv_bytes);
    assert!(distinct_kv_blobs.len() <= expected_kv_slots);
    assert!(distinct_kv_row_bytes <= expected_deepest_kv_bytes);

    // Load a completely separate DeviceModel<S> for restore.
    let dest_base = Session::from_snapshot(
        snapshot.clone(),
        source,
        &layer_ids,
        CudaDevice { index: 0 },
        l,
    )
    .unwrap();
    let dest_model = dest_base.device_model().clone();
    let dest_client = dest_model.client.clone();
    drop(dest_base);
    dest_client.memory_cleanup();
    assert!(!live_a.saved_prefixes()[0].compatible_with(&dest_model));

    let reserved_before_restore = dest_client.memory_usage().unwrap().bytes_reserved;
    let restored = decoded
        .restore(dest_model.clone(), &pile_reader, l, &seed, |prov, model| {
            assert_eq!(prov.source, model.source());
            Ok(())
        })
        .unwrap();
    let reserved_after_restore = dest_client.memory_usage().unwrap().bytes_reserved;
    assert_eq!(restored.prefixes().len(), 3);
    assert_eq!(restored.seal_boundary_budget(), BUDGET);

    // Proof 2: Zero duplicate GPU KV bytes across all 3 restored boundaries.
    let mut gpu_unique_quads = HashSet::new();
    let mut gpu_unique_kv_bytes = 0usize;
    let mut gpu_logical_sum_kv_bytes = 0usize;
    for &layer_idx in &attn_layers {
        let kv0 = restored.prefixes()[0].attention(layer_idx).unwrap();
        let kv1 = restored.prefixes()[1].attention(layer_idx).unwrap();
        let kv2 = restored.prefixes()[2].attention(layer_idx).unwrap();
        assert_eq!(kv0.segment_lengths(), vec![S0]);
        assert_eq!(kv1.segment_lengths(), vec![S0, S1 - S0]);
        assert_eq!(kv2.segment_lengths(), vec![S0, S1 - S0, S2 - S1]);
        assert!(kv1.extends(&kv0));
        assert!(kv2.extends(&kv1));
        assert!(Arc::ptr_eq(&kv0.segments()[0], &kv1.segments()[0]));
        assert!(Arc::ptr_eq(&kv0.segments()[0], &kv2.segments()[0]));
        assert!(Arc::ptr_eq(&kv1.segments()[1], &kv2.segments()[1]));
        for kv in [&kv0, &kv1, &kv2] {
            for (seg, seg_len) in kv.segments().iter().zip(kv.segment_lengths()) {
                gpu_logical_sum_kv_bytes += seg_len * attention::KV_ROW_BYTES;
                if gpu_unique_quads.insert(handle_quad_ids(seg.diagnostic_handles())) {
                    gpu_unique_kv_bytes += seg_len * attention::KV_ROW_BYTES;
                }
            }
        }
    }
    let gpu_duplicate_kv_bytes = gpu_unique_kv_bytes - expected_deepest_kv_bytes;
    assert_eq!(gpu_unique_quads.len(), 3 * attn_layers.len());
    assert_eq!(gpu_unique_kv_bytes, expected_deepest_kv_bytes);
    assert_eq!(gpu_duplicate_kv_bytes, 0);
    assert_eq!(gpu_logical_sum_kv_bytes, naive_cumulative_kv_bytes);

    // Construct single restored session A and forked second session B via from_prefixes_with_budget.
    let mut restored_a = Session::from_prefixes_with_budget(
        dest_model.clone(),
        restored.prefixes(),
        l,
        restored.seal_boundary_budget(),
    )
    .unwrap();
    let reserved_after_session_a = dest_client.memory_usage().unwrap().bytes_reserved;
    let mut restored_b = Session::from_prefixes_with_budget(
        dest_model.clone(),
        restored.prefixes(),
        l,
        restored.seal_boundary_budget(),
    )
    .unwrap();
    let reserved_after_fork_b = dest_client.memory_usage().unwrap().bytes_reserved;

    // Verify both restored sessions share every Prefix and every GPU KvSegment by Arc::ptr_eq.
    assert_eq!(restored_a.priced_boundaries(), BUDGET);
    assert_eq!(restored_b.priced_boundaries(), BUDGET);
    for b_idx in 0..3 {
        assert!(Arc::ptr_eq(
            &restored_a.saved_prefixes()[b_idx],
            &restored_b.saved_prefixes()[b_idx]
        ));
    }
    assert_eq!(
        restored_a.prefix_ownership().unwrap().shared_kv_bytes,
        expected_deepest_kv_bytes
    );
    assert_eq!(
        restored_a.prefix_ownership().unwrap().private_kv_bytes,
        (CAP - S2) * attention::KV_ROW_BYTES * attn_layers.len()
    );

    // Verify from_checkpoint_stack convenience entry point produces identical state.
    {
        let convenience = Session::from_checkpoint_stack(
            dest_model.clone(),
            &decoded,
            &pile_reader,
            l,
            &seed,
            |prov, model| {
                assert_eq!(prov.source, model.source());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(convenience.priced_boundaries(), BUDGET);
        assert_eq!(convenience.saved_prefixes().len(), 3);
        assert_eq!(state_bytes(&convenience), live_state_s2);
        assert_eq!(
            max_abs_diff(convenience.last_logits().unwrap().values, &live_logits_s2),
            0.0
        );
    }

    // Drop pile reader & restored wrapper to prove GPU sessions own their buffers independently.
    drop(restored);
    drop(observed);
    drop(pile_reader);
    reopened.close().unwrap();

    // Proof 3: Exact 0.0 max_abs_diff & byte-equal Mamba+KV at s2, s0, s1.
    let mut worst_diff = 0.0f32;
    assert_eq!(state_bytes(&restored_a), live_state_s2);
    assert_eq!(state_bytes(&restored_b), live_state_s2);
    worst_diff = worst_diff.max(max_abs_diff(
        restored_a.last_logits().unwrap().values,
        &live_logits_s2,
    ));
    worst_diff = worst_diff.max(max_abs_diff(
        restored_b.last_logits().unwrap().values,
        &live_logits_s2,
    ));

    for (b_idx, expected_state, expected_logits) in [
        (0usize, &live_state_s0, &live_logits_s0),
        (1usize, &live_state_s1, &live_logits_s1),
    ] {
        let mut tmp = Session::from_prefixes_with_budget(
            dest_model.clone(),
            restored_a.saved_prefixes(),
            l,
            BUDGET,
        )
        .unwrap();
        tmp.restore_prefix_at(b_idx).unwrap();
        assert_eq!(state_bytes(&tmp), *expected_state);
        worst_diff = worst_diff.max(max_abs_diff(
            tmp.last_logits().unwrap().values,
            expected_logits,
        ));
    }

    // Proof 4: Exact 0.0 max_abs_diff & byte-equal state across divergent continuations
    // on both restored_a vs live_a and forked restored_b vs live_b.
    for tok in [15u32, 3, 11] {
        live_a.append_ids(&[tok]).unwrap();
        restored_a.append_ids(&[tok]).unwrap();
        assert_eq!(state_bytes(&restored_a), state_bytes(&live_a));
        worst_diff = worst_diff.max(max_abs_diff(
            restored_a.last_logits().unwrap().values,
            live_a.last_logits().unwrap().values,
        ));
    }
    // Divergent multi-token continuation on forked B.
    let b_cont = [21u32, 7, 19, 2];
    live_b.append_ids(&b_cont).unwrap();
    restored_b.append_ids(&b_cont).unwrap();
    assert_eq!(state_bytes(&restored_b), state_bytes(&live_b));
    worst_diff = worst_diff.max(max_abs_diff(
        restored_b.last_logits().unwrap().values,
        live_b.last_logits().unwrap().values,
    ));

    // Proof 5: Partial-prefix reseal down to intermediate boundary S1 without PromptReset::Cleared,
    // exercising the preserved seal_boundary_budget = 4 by sealing forward to [4, 8, 12, 16].
    let mut edited_prompt = seed[..S1].to_vec();
    edited_prompt.extend_from_slice(&[25u32, 26, 27, 28, 29, 30, 1, 2, 3, 4]); // 18 tokens total
    let new_seals = [S0, S1, 12usize, 16usize];
    let live_reset = live_a
        .reset_for_prompt_sealed(&edited_prompt, &new_seals)
        .unwrap();
    let rest_reset = restored_a
        .reset_for_prompt_sealed(&edited_prompt, &new_seals)
        .unwrap();
    assert_eq!(
        rest_reset,
        PromptReset::Restored {
            tokens: S1,
            seals: vec![12, 16],
        },
        "restored multi-boundary session must partially restore to S1 and reseal forward, never PromptReset::Cleared"
    );
    assert_eq!(live_reset, rest_reset);
    assert_eq!(state_bytes(&restored_a), state_bytes(&live_a));
    worst_diff = worst_diff.max(max_abs_diff(
        restored_a.last_logits().unwrap().values,
        live_a.last_logits().unwrap().values,
    ));

    assert_eq!(
        live_a
            .prefill_ids(&edited_prompt[S1..], &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(
        restored_a
            .prefill_ids(&edited_prompt[S1..], &mut || false)
            .unwrap(),
        PrefillOutcome::Completed
    );
    assert_eq!(restored_a.saved_prefixes().len(), 4);
    // Earlier segments [0..S0] and [S0..S1] remain shared by Arc::ptr_eq with untouched fork B!
    for &layer_idx in &attn_layers {
        let a_kv = restored_a.saved_prefixes()[3].attention(layer_idx).unwrap();
        let b_kv = restored_b.saved_prefixes()[2].attention(layer_idx).unwrap();
        assert_eq!(a_kv.segment_lengths(), vec![4, 4, 4, 4]);
        assert!(Arc::ptr_eq(&a_kv.segments()[0], &b_kv.segments()[0]));
        assert!(Arc::ptr_eq(&a_kv.segments()[1], &b_kv.segments()[1]));
    }
    assert_eq!(state_bytes(&restored_a), state_bytes(&live_a));
    worst_diff = worst_diff.max(max_abs_diff(
        restored_a.last_logits().unwrap().values,
        live_a.last_logits().unwrap().values,
    ));

    // One more token on both A (post-reseal) and untouched fork B.
    live_a.append_ids(&[5]).unwrap();
    restored_a.append_ids(&[5]).unwrap();
    assert_eq!(state_bytes(&restored_a), state_bytes(&live_a));
    worst_diff = worst_diff.max(max_abs_diff(
        restored_a.last_logits().unwrap().values,
        live_a.last_logits().unwrap().values,
    ));
    live_b.append_ids(&[13]).unwrap();
    restored_b.append_ids(&[13]).unwrap();
    assert_eq!(state_bytes(&restored_b), state_bytes(&live_b));
    worst_diff = worst_diff.max(max_abs_diff(
        restored_b.last_logits().unwrap().values,
        live_b.last_logits().unwrap().values,
    ));
    assert_eq!(
        worst_diff, 0.0,
        "expected exact 0.0 max_abs_diff everywhere"
    );

    // Exporting the post-reseal 4-boundary stack into a store produces bit-identical
    // content-addressed handles for the unchanged [0..S0] and [S0..S1] segments.
    let mut post_reseal_store = MemoryBlobStore::new();
    let post_reseal_exported = restored_a
        .export_prefix_stack(&mut post_reseal_store, 16)
        .unwrap();
    let mut post_reseal_b0_b1_handles = Vec::new();
    for b in &post_reseal_exported.boundaries[..2] {
        for &layer_idx in &attn_layers {
            let PrefixLayer::Attention(chunks) = &b.layers[layer_idx] else {
                panic!();
            };
            post_reseal_b0_b1_handles.push((chunks[0].keys, chunks[0].values));
        }
    }
    assert_eq!(post_reseal_b0_b1_handles, original_b0_b1_handles);

    drop(restored_a);
    drop(restored_b);
    dest_client.memory_cleanup();
    let reserved_after_drop = dest_client.memory_usage().unwrap().bytes_reserved;

    println!(
        "MULTIBOUNDARY_CHECKPOINT_RECEIPT {}",
        serde_json::json!({
            "layers": 5,
            "attention_layers": attn_layers.len(),
            "boundaries": [S0, S1, S2],
            "seal_boundary_budget": BUDGET,
            "referenced_kv_slots": referenced_kv_slots,
            "referenced_kv_row_bytes": referenced_kv_row_bytes,
            "distinct_kv_blobs": distinct_kv_blobs.len(),
            "distinct_kv_row_bytes": distinct_kv_row_bytes,
            "naive_cumulative_kv_row_bytes": naive_cumulative_kv_bytes,
            "post_reseal_shared_handles_identical": true,
            "gpu_unique_kv_segments": gpu_unique_quads.len(),
            "gpu_unique_kv_bytes": gpu_unique_kv_bytes,
            "gpu_duplicate_kv_bytes": gpu_duplicate_kv_bytes,
            "bytes_reserved_before_restore": reserved_before_restore,
            "bytes_reserved_after_restore": reserved_after_restore,
            "bytes_reserved_after_session_a": reserved_after_session_a,
            "bytes_reserved_after_fork_b": reserved_after_fork_b,
            "bytes_reserved_after_drop_clean": reserved_after_drop,
            "max_abs_diff": worst_diff,
            "state_bytes_equal": true,
            "partial_reseal_restored_tokens": S1,
            "partial_reseal_forward_seals": [12, 16],
        })
    );
}

#[test]
#[ignore = "reserved CUDA: multi-boundary restore refuses policy/mismatch/corrupt/failed upload without leaking"]
fn checkpoint_gpu_multiboundary_restore_refusals_and_failed_upload() {
    let l = Limits {
        capacity: 16,
        ..limits()
    };
    let (snapshot, source, ids) = fixture_capacity(l.capacity);
    let seed = [1u32, 5, 7, 3, 2, 4];
    let seals = [2usize, 4, 6];
    let mut producer = Session::from_snapshot_seeds_with_budget(
        snapshot,
        source,
        &ids,
        CudaDevice { index: 0 },
        l,
        &seed,
        &seals,
        3,
    )
    .unwrap();
    assert_eq!(
        producer.prefill_ids(&seed, &mut || false).unwrap(),
        PrefillOutcome::Completed
    );
    let mut blobs = MemoryBlobStore::new();
    let exported = producer.export_prefix_stack(&mut blobs, 4).unwrap();
    let snap = blobs.snapshot().unwrap();
    let model = producer.device_model().clone();
    let client = model.client.clone();
    drop(producer);
    client.memory_cleanup();
    let before = client.memory_usage().unwrap().bytes_reserved;

    // 1. Caller policy rejection before any GPU allocation.
    let err = exported
        .restore(model.clone(), &snap, l, &seed, |_, _| {
            Err("policy rejected".into())
        })
        .err()
        .unwrap();
    assert!(err.contains("policy rejected"));

    // 2. Non-monotonic boundary lengths refused before allocation.
    let mut bad_order = exported.clone();
    bad_order.boundaries[1].position = 2;
    assert!(bad_order
        .restore(model.clone(), &snap, l, &seed, |_, _| Ok(()))
        .is_err());

    // 3. Missing segment blob refused before allocation.
    let empty_snap = MemoryBlobStore::new().snapshot().unwrap();
    assert!(exported
        .restore(model.clone(), &empty_snap, l, &seed, |_, _| Ok(()))
        .is_err());

    // 4. Config mismatch refused before allocation.
    let mut bad_cfg = exported.clone();
    bad_cfg.provenance.config.layer_norm_epsilon *= 2.0;
    assert!(bad_cfg
        .restore(model.clone(), &snap, l, &seed, |_, _| Ok(()))
        .is_err());

    assert_eq!(
        client.memory_usage().unwrap().bytes_reserved,
        before,
        "pre-allocation validation refusals must not grow GPU bytes_reserved"
    );

    // 5. Failed CUDA upload in before_fence refuses restore and restores caller StreamId.
    let caller = StreamId::current();
    let origin = std::thread::spawn(StreamId::current).join().unwrap();
    let failed = origin.executes(|| {
        exported.restore_inner(
            model.clone(),
            &snap,
            l,
            &seed,
            |_, _| Ok(()),
            |m, prefixes| {
                let Boundary::Mamba(state) = &prefixes[0].layers[0] else {
                    panic!();
                };
                enqueue_rejected_upload(&m.device, state.conv().handle.clone());
            },
        )
    });
    assert!(failed.err().unwrap().contains("checkpoint CUDA completion"));
    assert_eq!(StreamId::current(), caller);
}
