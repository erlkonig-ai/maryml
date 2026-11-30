//! Unfenced grouped multi-session Nemotron-H decode GPU tests:
//! - Fault and panic unwind isolation (terminal `ExecutionHealth` latch).
//! - N=2 mechanism, GPU counters, and Step 0 + 6/6 continuation bit-parity
//!   against default grouped/deferred serial decode.
//! - Warmed, uninstrumented both-order crossover sweep at N=2, 4, 8, 16 on the
//!   exact 6-layer full-120B-MoE-width fixture (plus a clearly labelled
//!   skewed-router overlap arm).

use super::*;
use std::time::Instant;

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_f32_signed(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap()
}

fn dense_seeded(
    repo: &mut MemoryRepo,
    role: &str,
    n: usize,
    k: usize,
    rng: &mut SplitMix64,
) -> Fragment {
    const E4M3_CODES: [u8; 4] = [0x30, 0x38, 0xb0, 0xb8];
    let mut w = vec![0u8; n * k];
    for row in 0..n {
        for j in 0..4 {
            let col = (row * 17 + j * 131 + (rng.next_u64() as usize)) % k;
            w[row * k + col] = E4M3_CODES[(rng.next_u64() as usize) & 3];
        }
    }
    let w = tensor::<E4M3, 2>(repo, [n as u64, k as u64], w);
    let mut scales = operation::<F32, 0>(
        repo,
        native::INPUT_SCALE,
        [],
        (1.0f32 / 64.0).to_le_bytes().to_vec(),
    );
    scales += operation::<F32, 0>(
        repo,
        native::FP8_WEIGHT_SCALE,
        [],
        (1.0f32 / 32.0).to_le_bytes().to_vec(),
    );
    entity! {attrs::kind:role,attrs::weight*:w,attrs::member*:scales}
}

fn packed_seeded_blob(n: usize, k: usize, rng: &mut SplitMix64) -> Vec<u8> {
    const PACKED_BYTES: [u8; 8] = [0x12, 0x23, 0x9a, 0xab, 0x1a, 0x2b, 0x39, 0x92];
    const SCALE_BYTES: [u8; 3] = [0x34, 0x38, 0x3c];
    let mut w = vec![0u8; n * k / 2];
    for row in 0..n {
        let base = row * (k / 2);
        for step in 0..4 {
            let off = (row * 13 + step * 37 + (rng.next_u64() as usize)) % (k / 2);
            w[base + off] = PACKED_BYTES[(rng.next_u64() as usize) & 7];
        }
    }
    let scale_byte = SCALE_BYTES[(rng.next_u64() as usize) % SCALE_BYTES.len()];
    w.extend(vec![scale_byte; n * k / 16]);
    w.extend((1.0f32 / 32.0).to_le_bytes());
    w
}

fn packed_seeded_op(
    repo: &mut MemoryRepo,
    role: &str,
    n: usize,
    k: usize,
    weight_bytes: Vec<u8>,
    input_scale: f32,
) -> Fragment {
    let w = tensor::<NVFP4, 2>(repo, [n as u64, k as u64], weight_bytes);
    let scale = operation::<F32, 0>(
        repo,
        native::INPUT_SCALE,
        [],
        input_scale.to_le_bytes().to_vec(),
    );
    entity! {attrs::kind:role,attrs::weight*:w,attrs::member*:scale}
}

#[derive(Clone, Copy)]
enum RouterBiasProfile {
    /// Baseline profile: modest bias +0.35 on 12 experts, matching the
    /// two-session cooperative decode reference fixture.
    Baseline,
    /// Skewed-router overlap arm: strong bias +1.5 on 32 experts so N=2..16
    /// collide heavily onto a smaller active expert subset.
    Skewed32,
}

/// Seeded 6-layer full-120B-MoE-width Nemotron-H hybrid fixture:
/// `["mamba", "moe", "attention", "mamba", "moe", "attention"]`,
/// 512 experts, top_k=22, latent=1024, intermediate=2688, shared=5376,
/// NVFP4/W4A4 MoE, FP8 projections, NVFP4 KV cache, vocab=32, capacity=128.
fn seeded_hybrid_fixture(
    capacity: usize,
    bias_profile: RouterBiasProfile,
) -> (
    Arc<ModelSnapshot<impl BlobStoreGet + Send + Sync>>,
    Source,
    Vec<Id>,
    TextConfig,
) {
    let mut rng = SplitMix64(0x5e7d_c0de_2026_0001);
    let mut repo = MemoryRepo::default();
    let key = SigningKey::generate(&mut rand::rngs::OsRng);
    let policy = CollectionPolicy::new(
        AdmissionPolicy::direct(key.verifying_key()),
        AdmissionPolicy::direct(key.verifying_key()),
    );
    let collection: model_collection::ModelCollection =
        repo.collection("synthetic-grouped-hybrid", policy).unwrap();
    let mut value = configuration();
    value["max_position_embeddings"] = json!(capacity);
    value["layers_block_type"] = json!(["mamba", "moe", "attention", "mamba", "moe", "attention"]);
    let c: TextConfig = serde_json::from_value(value.clone()).unwrap();
    let g = mamba_config(&c).layout().unwrap();
    let mut layer_ids = Vec::new();
    let mut members = Fragment::empty();

    for (index, kind) in c.layers_block_type.iter().enumerate() {
        let mut ops = operation::<BF16, 1>(&mut repo, "pre-norm", [H as u64], bf(1.0, H));
        match kind {
            LayerKind::Mamba => {
                ops += dense_seeded(&mut repo, "mamba.in_proj", g.projected, H, &mut rng);
                ops += dense_seeded(&mut repo, "mamba.out_proj", H, g.inner, &mut rng);
                ops += operation::<BF16, 3>(
                    &mut repo,
                    "mamba.conv1d.weight",
                    [g.conv_channels as u64, 1, 2],
                    bf(0.45, g.conv_channels * 2),
                );
                ops += operation::<BF16, 1>(
                    &mut repo,
                    "mamba.conv1d.bias",
                    [g.conv_channels as u64],
                    bf(0.01, g.conv_channels),
                );
                ops += operation::<BF16, 1>(
                    &mut repo,
                    "mamba.norm",
                    [g.inner as u64],
                    bf(1.0, g.inner),
                );
                for (role, v) in [
                    ("mamba.A_log", -1.0f32),
                    ("mamba.D", 1.0),
                    ("mamba.dt_bias", -1.0),
                ] {
                    ops += operation::<F32, 1>(&mut repo, role, [64], v.to_le_bytes().repeat(64));
                }
            }
            LayerKind::Attention => {
                for (role, n, k) in [
                    ("attention.q_proj", H, H),
                    ("attention.k_proj", 256, H),
                    ("attention.v_proj", 256, H),
                    ("attention.o_proj", H, H),
                ] {
                    ops += dense_seeded(&mut repo, role, n, k, &mut rng);
                }
            }
            LayerKind::Moe => {
                let mut router = Vec::with_capacity(512 * H * 2);
                for _ in 0..512 * H {
                    let v = rng.next_f32_signed() * 0.08;
                    router.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
                ops += operation::<BF16, 2>(&mut repo, "moe.router", [512, H as u64], router);
                let bias: Vec<u8> = (0..512)
                    .flat_map(|e| {
                        let b: f32 = match bias_profile {
                            RouterBiasProfile::Baseline => {
                                if e < 12 {
                                    0.35
                                } else {
                                    0.0
                                }
                            }
                            RouterBiasProfile::Skewed32 => {
                                if e < 32 {
                                    1.50
                                } else {
                                    0.0
                                }
                            }
                        };
                        b.to_le_bytes()
                    })
                    .collect();
                ops += operation::<F32, 1>(&mut repo, "moe.router-bias", [512], bias);
                ops += operation::<BF16, 2>(
                    &mut repo,
                    "moe.fc1_latent_proj",
                    [1024, H as u64],
                    sparse_bf(1024, H),
                );
                ops += operation::<BF16, 2>(
                    &mut repo,
                    "moe.fc2_latent_proj",
                    [H as u64, 1024],
                    sparse_bf(H, 1024),
                );
                let sh_up = packed_seeded_blob(5376, H, &mut rng);
                let sh_down = packed_seeded_blob(H, 5376, &mut rng);
                ops +=
                    packed_seeded_op(&mut repo, "moe.shared.up_proj", 5376, H, sh_up, 1.0 / 64.0);
                ops += packed_seeded_op(
                    &mut repo,
                    "moe.shared.down_proj",
                    H,
                    5376,
                    sh_down,
                    1.0 / 64.0,
                );

                let templates: Vec<(Fragment, Fragment)> = (0..32)
                    .map(|_| {
                        let up_blob = packed_seeded_blob(2688, 1024, &mut rng);
                        let down_blob = packed_seeded_blob(1024, 2688, &mut rng);
                        let up_w = tensor::<NVFP4, 2>(&mut repo, [2688, 1024], up_blob);
                        let down_w = tensor::<NVFP4, 2>(&mut repo, [1024, 2688], down_blob);
                        (up_w, down_w)
                    })
                    .collect();
                for expert_idx in 0..512u64 {
                    let (ref up_w, ref down_w) = templates[(expert_idx as usize) % templates.len()];
                    let up_scale = 1.0f32 / (48.0 + ((expert_idx % 64) as f32) * 0.5);
                    let down_scale = 1.0f32 / (52.0 + ((expert_idx % 48) as f32) * 0.5);
                    let up_sc = operation::<F32, 0>(
                        &mut repo,
                        native::INPUT_SCALE,
                        [],
                        up_scale.to_le_bytes().to_vec(),
                    );
                    let down_sc = operation::<F32, 0>(
                        &mut repo,
                        native::INPUT_SCALE,
                        [],
                        down_scale.to_le_bytes().to_vec(),
                    );
                    let up_op = entity! {
                        attrs::kind:"moe.up_proj",
                        attrs::weight*:up_w.clone(),
                        attrs::member*:up_sc
                    };
                    let down_op = entity! {
                        attrs::kind:"moe.down_proj",
                        attrs::weight*:down_w.clone(),
                        attrs::member*:down_sc
                    };
                    let pair = up_op + down_op;
                    ops += entity! {
                        attrs::kind:pile::EXPERT,
                        attrs::index:expert_idx,
                        attrs::member*:pair
                    };
                }
            }
        }
        let layer = entity! {
            attrs::kind:pile::LAYER,
            attrs::index:index as u64,
            attrs::member*:ops
        };
        layer_ids.push(layer.root().unwrap());
        members += layer;
    }

    let mut emb = Vec::with_capacity(32 * H * 2);
    for _ in 0..32 * H {
        let v = rng.next_f32_signed() * 0.6;
        emb.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    members += operation::<BF16, 2>(&mut repo, "embedding", [32, H as u64], emb);
    members += operation::<BF16, 1>(&mut repo, "final-norm", [H as u64], bf(1.0, H));
    members += dense_seeded(&mut repo, "lm-head", 32, H, &mut rng);

    let mut facts = Fragment::empty();
    let cfg_id = jsonfacts::save_json(&json!({"text": value}), &mut repo, &mut facts).unwrap();
    members += entity! {attrs::kind:"nemotron-h-config",attrs::member:cfg_id};
    let base = *genid();
    let base_node = entity! {attrs::kind:tokenizer_binding::BASE,attrs::member:base};
    let pre = entity! {attrs::kind:tokenizer_binding::PRE_TOKENIZER};
    let pre_id = pre.root().unwrap();
    let nodes = base_node + pre;
    let tok_bind = entity! {attrs::kind:tokenizer_binding::BINDING,attrs::member*:nodes};
    let tok_id = tok_bind.root().unwrap();
    members += tok_bind;
    let mut root = entity! {
        attrs::kind:"nemotron-h",
        attrs::member*:members,
        tokenizer::attrs::tokenizer:tok_id
    };
    let root_id = root.root().unwrap();
    root += facts;
    repo.commit(collection, &key, root).unwrap();
    let snapshot =
        model_collection::snapshot_model_collection_for(&repo.snapshot().unwrap(), collection)
            .unwrap();
    (
        Arc::new(snapshot),
        Source {
            collection: collection.handle(),
            root: root_id,
            config: cfg_id,
            tokenizer_binding: tok_id,
            tokenizer_base: base,
            pre_tokenizer: pre_id,
        },
        layer_ids,
        c,
    )
}

fn fixture_limits(c: &TextConfig, capacity: usize) -> Limits {
    let ro = resident_ownership(
        c,
        Limits {
            capacity,
            max_resident_bytes: usize::MAX,
            max_chunk_bytes: usize::MAX,
        },
    )
    .unwrap();
    let adm = admission(
        c,
        Limits {
            capacity,
            max_resident_bytes: usize::MAX,
            max_chunk_bytes: usize::MAX,
        },
        capacity,
    )
    .unwrap();
    Limits {
        capacity,
        max_resident_bytes: ro.fixed_model_bytes + ro.private_state_bytes + (64 << 20),
        max_chunk_bytes: adm
            .prefill
            .device_working_bytes
            .max(adm.max_capacity_chunk_bytes)
            .max(512 << 20),
    }
}

fn capture_state_bytes<S: BlobStoreGet>(session: &Session<S>) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for layer in &session.layers {
        match &layer.mixer {
            Mixer::Attention(a) => {
                let kv = a.diagnostic_kv().unwrap();
                out.extend(kv);
            }
            Mixer::Mamba(m) => {
                let st = m.committed.as_ref().expect("committed Mamba state");
                let conv = session
                    .model
                    .client
                    .read_one(st.conv().handle.clone())
                    .unwrap();
                let rec = session
                    .model
                    .client
                    .read_one(st.recurrent().handle.clone())
                    .unwrap();
                out.push(conv.to_vec());
                out.push(rec.to_vec());
            }
            Mixer::Moe(_) => {}
        }
    }
    out
}

fn meminfo_kib(key: &str) -> u64 {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            if let Some(num) = rest.split_whitespace().nth(1) {
                return num.parse().unwrap_or(0);
            }
        }
    }
    0
}

fn summarize(samples: &[f64]) -> Value {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let mean = sorted.iter().sum::<f64>() / (n as f64);
    json!({
        "n": n,
        "median": median,
        "mean": mean,
        "min": sorted[0],
        "max": sorted[n - 1],
    })
}

fn median_of(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

struct SharedPrefixFixture<S> {
    model: Arc<DeviceModel<S>>,
    prefixes: Vec<Arc<Prefix<S>>>,
    limits: Limits,
    config: TextConfig,
}

/// Build the shared `[32, 64]` multi-boundary prefix on a fresh model.
fn build_shared_prefix(
    bias_profile: RouterBiasProfile,
) -> SharedPrefixFixture<impl BlobStoreGet + Send + Sync> {
    let capacity = 128;
    let (snapshot, source, layer_ids, c) = seeded_hybrid_fixture(capacity, bias_profile);
    let limits = fixture_limits(&c, capacity);
    let prefix_tokens: Vec<u32> = (0..64u32).map(|i| (i * 5 + 1) % 32).collect();
    let mut builder = Session::from_snapshot_seeds_with_budget(
        snapshot,
        source,
        &layer_ids,
        CudaDevice { index: 0 },
        limits,
        &prefix_tokens,
        &[32, 64],
        4,
    )
    .unwrap();
    builder.append_ids(&prefix_tokens[..32]).unwrap();
    builder.append_ids(&prefix_tokens[32..64]).unwrap();
    let prefixes = builder.saved_prefixes().to_vec();
    assert_eq!(prefixes.len(), 2);
    let model = builder.device_model().clone();
    drop(builder);
    SharedPrefixFixture {
        model,
        prefixes,
        limits,
        config: c,
    }
}

/// Private suffix for owner `idx` (distinct lengths and distinct tokens).
/// Owner 0 = 8 tokens, Owner 1 = 6 tokens (exact match to the two-session reference).
fn owner_suffix(idx: usize) -> Vec<u32> {
    if idx == 0 {
        vec![2, 5, 11, 17, 23, 3, 9, 14]
    } else if idx == 1 {
        vec![4, 13, 19, 27, 6, 21]
    } else {
        let len = 6 + (idx % 8);
        (0..len)
            .map(|k| ((idx * 11 + k * 5 + 3) % 32) as u32)
            .collect()
    }
}

/// Step-0 decode token for owner `idx` (Owner 0 = 15, Owner 1 = 26).
fn owner_step0_token(idx: usize) -> u32 {
    if idx == 0 {
        15
    } else if idx == 1 {
        26
    } else {
        ((idx * 7 + 9) % 32) as u32
    }
}

#[test]
#[ignore = "requires GB10/SM121 CUDA GPU"]
fn session_gpu_grouped_fault_stops_bank_and_poisons_sessions() {
    let SharedPrefixFixture {
        model,
        prefixes,
        limits,
        ..
    } = build_shared_prefix(RouterBiasProfile::Baseline);
    let mut a = Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap();
    let mut b = Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap();
    let mut bystander =
        Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap();
    a.append_ids(&owner_suffix(0)).unwrap();
    b.append_ids(&owner_suffix(1)).unwrap();

    // Pre-dispatch refusals leave all sessions Ready and bank healthy.
    assert!(decode_grouped(&mut [&mut a][..0], &[]).is_err());
    assert!(decode_grouped(&mut [&mut a, &mut b], &[15]).is_err());
    assert!(decode_grouped(&mut [&mut a, &mut b], &[15, 999]).is_err());
    assert_eq!(a.status(), Status::Ready);
    assert_eq!(b.status(), Status::Ready);
    assert_eq!(bystander.status(), Status::Ready);

    // Inject mid-step failure between grouped expert launches on MoE layer 1.
    if let Mixer::Moe(m) = &mut b.layers[1].mixer {
        m.fail_between_grouped = true;
    }
    let err = decode_grouped(&mut [&mut a, &mut b], &[15, 26])
        .err()
        .expect("injected mid-step failure must fail");
    assert!(err.contains("injected failure between the grouped expert launches"));

    // All participating AND omitted same-bank sessions are terminally stopped.
    assert_eq!(a.status(), Status::Poisoned);
    assert_eq!(b.status(), Status::Poisoned);
    assert_eq!(bystander.status(), Status::Poisoned);
    assert!(a.last_logits().is_none());
    assert!(b.last_logits().is_none());
    assert!(bystander.last_logits().is_none());
    assert!(a.reset().is_err());
    assert!(b.reset().is_err());
    assert!(bystander.reset().is_err());
    assert!(bystander.append_ids(&[3]).is_err());
    assert!(Session::from_device_model(model.clone(), limits).is_err());
    assert!(Session::from_prefixes_with_budget(model, &prefixes, limits, 4).is_err());
}

#[test]
#[ignore = "requires GB10/SM121 CUDA GPU"]
fn session_gpu_grouped_deferred_nan_stops_bank_and_poisons_sessions() {
    let SharedPrefixFixture {
        model,
        prefixes,
        limits,
        ..
    } = build_shared_prefix(RouterBiasProfile::Baseline);
    let mut a = Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap();
    let mut b = Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap();
    a.append_ids(&owner_suffix(0)).unwrap();
    b.append_ids(&owner_suffix(1)).unwrap();

    // Inject NaN before MoE layer 1 on session B: device schedule falls back
    // safely in-bounds, and post-step check_deferred_batch rejects and latches bank.
    b.fault = Some(Fault::NanBefore(1));
    let err = decode_grouped(&mut [&mut a, &mut b], &[15, 26])
        .err()
        .expect("NaN before MoE must fail check_deferred_batch");
    assert!(err.contains("MoE"));
    assert_eq!(a.status(), Status::Poisoned);
    assert_eq!(b.status(), Status::Poisoned);
    assert!(a.reset().is_err());
    assert!(Session::from_device_model(model, limits).is_err());
}

#[test]
#[ignore = "requires GB10/SM121 CUDA GPU"]
fn session_gpu_grouped_unwind_stops_bank() {
    let SharedPrefixFixture {
        model,
        prefixes,
        limits,
        ..
    } = build_shared_prefix(RouterBiasProfile::Baseline);
    let mut a = Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap();
    let mut b = Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap();
    let mut bystander =
        Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap();
    a.append_ids(&owner_suffix(0)).unwrap();
    b.append_ids(&owner_suffix(1)).unwrap();

    a.fault = Some(Fault::PanicAfterLayer(1));
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = decode_grouped(&mut [&mut a, &mut b], &[15, 26]);
    }));
    assert!(panicked.is_err());

    assert_eq!(a.status(), Status::Poisoned);
    assert_eq!(b.status(), Status::Poisoned);
    assert_eq!(bystander.status(), Status::Poisoned);
    assert!(a.reset().is_err());
    assert!(b.reset().is_err());
    assert!(bystander.reset().is_err());
    assert!(Session::from_device_model(model, limits).is_err());
}

#[test]
#[ignore = "requires GB10/SM121 CUDA GPU"]
fn session_gpu_grouped_n2_mechanism_and_parity() {
    let SharedPrefixFixture {
        model,
        prefixes,
        limits,
        config: c,
    } = build_shared_prefix(RouterBiasProfile::Baseline);
    let ro = resident_ownership(&c, limits).unwrap();

    let suffix_a = owner_suffix(0);
    let suffix_b = owner_suffix(1);
    let step0_a = owner_step0_token(0);
    let step0_b = owner_step0_token(1);

    // Fork two pairs from the exact same [32, 64] multi-boundary prefix.
    let mut grp_a =
        Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap();
    let mut grp_b =
        Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap();
    let mut ser_a =
        Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap();
    let mut ser_b =
        Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap();

    grp_a.append_ids(&suffix_a).unwrap();
    grp_b.append_ids(&suffix_b).unwrap();
    ser_a.append_ids(&suffix_a).unwrap();
    ser_b.append_ids(&suffix_b).unwrap();

    // Default serial grouped_decode=true, forward_deferred=true.
    let ser_logits_a = ser_a.append_ids(&[step0_a]).unwrap().values.to_vec();
    let ser_logits_b = ser_b.append_ids(&[step0_b]).unwrap().values.to_vec();
    let ser_state_a = capture_state_bytes(&ser_a);
    let ser_state_b = capture_state_bytes(&ser_b);

    // Unfenced grouped N=2 decode.
    let (grp_logits_a, grp_logits_b, stats) = {
        let mut batch = [&mut grp_a, &mut grp_b];
        let (logits, stats) =
            grouped_decode::decode_grouped_with_stats(&mut batch, &[step0_a, step0_b]).unwrap();
        (logits[0].values.to_vec(), logits[1].values.to_vec(), stats)
    };
    let grp_state_a = capture_state_bytes(&grp_a);
    let grp_state_b = capture_state_bytes(&grp_b);

    let diff_a = max_abs_diff(&grp_logits_a, &ser_logits_a);
    let diff_b = max_abs_diff(&grp_logits_b, &ser_logits_b);
    let state_eq_a = grp_state_a == ser_state_a;
    let state_eq_b = grp_state_b == ser_state_b;

    assert_eq!(argmax(&grp_logits_a), argmax(&ser_logits_a));
    assert_eq!(argmax(&grp_logits_b), argmax(&ser_logits_b));
    assert_eq!(diff_a, 0.0, "N=2 Step 0 Owner A max_abs_diff={diff_a}");
    assert_eq!(diff_b, 0.0, "N=2 Step 0 Owner B max_abs_diff={diff_b}");
    assert!(state_eq_a, "Owner A state bytes diverged vs default serial");
    assert!(state_eq_b, "Owner B state bytes diverged vs default serial");
    assert_eq!(stats.host_fences, 1);
    assert_eq!(stats.total_routed_slots, 2 * 2 * moe::TOP_K);
    assert_eq!(stats.grouped_moe_launches, 4);

    // 3 independent continuations per session (6 total).
    let cont_a = [7u32, 19, 29];
    let cont_b = [11u32, 22, 4];
    let mut cont_report_a = Vec::new();
    let mut cont_report_b = Vec::new();
    for &tok in &cont_a {
        let g = grp_a.append_ids(&[tok]).unwrap().values.to_vec();
        let s = ser_a.append_ids(&[tok]).unwrap().values.to_vec();
        let d = max_abs_diff(&g, &s);
        assert_eq!(argmax(&g), argmax(&s));
        assert_eq!(d, 0.0, "Owner A continuation tok={tok} diff={d}");
        cont_report_a.push(json!({ "tok": tok, "argmax": argmax(&g), "max_abs_diff": d }));
    }
    for &tok in &cont_b {
        let g = grp_b.append_ids(&[tok]).unwrap().values.to_vec();
        let s = ser_b.append_ids(&[tok]).unwrap().values.to_vec();
        let d = max_abs_diff(&g, &s);
        assert_eq!(argmax(&g), argmax(&s));
        assert_eq!(d, 0.0, "Owner B continuation tok={tok} diff={d}");
        cont_report_b.push(json!({ "tok": tok, "argmax": argmax(&g), "max_abs_diff": d }));
    }

    println!(
        "GROUPED_N2_MECHANISM_PARITY {}",
        json!({
            "geometry": {
                "layers": ["Mamba", "Moe", "Attention", "Mamba", "Moe", "Attention"],
                "experts": moe::EXPERTS,
                "top_k": moe::TOP_K,
                "vocab_size": c.vocab_size,
                "capacity": limits.capacity,
                "fixed_model_bytes": ro.fixed_model_bytes,
                "expert_bank_bytes": ro.expert_bank_bytes,
                "private_state_bytes_per_session": ro.private_state_bytes,
            },
            "counters": {
                "sessions": stats.sessions,
                "total_routed_slots": stats.total_routed_slots,
                "distinct_experts": stats.distinct_experts,
                "experts_with_ge2_rows": stats.experts_with_ge2_rows,
                "max_rows_per_expert": stats.max_rows_per_expert,
                "grouped_moe_launches": stats.grouped_moe_launches,
                "host_fences": stats.host_fences,
                "layers": stats.layers.iter().map(|l| json!({
                    "total_routed_slots": l.total_routed_slots,
                    "distinct_experts": l.distinct_experts,
                    "experts_with_ge2_rows": l.experts_with_ge2_rows,
                    "max_rows_per_expert": l.max_rows_per_expert,
                    "grouped_moe_launches": l.grouped_moe_launches,
                })).collect::<Vec<_>>(),
            },
            "step0": {
                "owner_a": {
                    "token": step0_a,
                    "argmax_grouped": argmax(&grp_logits_a),
                    "argmax_serial": argmax(&ser_logits_a),
                    "max_abs_diff": diff_a,
                    "state_bytes_equal_vs_default_serial": state_eq_a,
                },
                "owner_b": {
                    "token": step0_b,
                    "argmax_grouped": argmax(&grp_logits_b),
                    "argmax_serial": argmax(&ser_logits_b),
                    "max_abs_diff": diff_b,
                    "state_bytes_equal_vs_default_serial": state_eq_b,
                },
            },
            "continuations": {
                "owner_a": cont_report_a,
                "owner_b": cont_report_b,
            },
            "mem_available_bytes": meminfo_kib("MemAvailable") * 1024,
        })
    );
}

fn run_crossover_sweep(label: &str, bias_profile: RouterBiasProfile, warmup: usize, iters: usize) {
    let SharedPrefixFixture {
        model,
        prefixes,
        limits,
        config: c,
    } = build_shared_prefix(bias_profile);
    let ro = resident_ownership(&c, limits).unwrap();
    let alloc_cfg = std::env::var("CUBECL_MEMORY_CONFIG").unwrap_or_else(|_| "default".to_string());

    let mut sweep_rows = Vec::new();
    for &n in &[2usize, 4, 8, 16] {
        let suffixes: Vec<Vec<u32>> = (0..n).map(owner_suffix).collect();
        let step0_tokens: Vec<u32> = (0..n).map(owner_step0_token).collect();

        let mut sessions: Vec<Session<_>> = (0..n)
            .map(|_| {
                Session::from_prefixes_with_budget(model.clone(), &prefixes, limits, 4).unwrap()
            })
            .collect();

        let reset_all = |sessions: &mut [Session<_>]| {
            for (s, suf) in sessions.iter_mut().zip(&suffixes) {
                s.restore_prefix_at(1).unwrap();
                s.append_ids(suf).unwrap();
            }
        };

        // 1. Verify Step 0 exact parity and capture GPU routing counters at this N.
        reset_all(&mut sessions);
        let mut ser_logits = Vec::with_capacity(n);
        let mut ser_states = Vec::with_capacity(n);
        for (s, &tok) in sessions.iter_mut().zip(&step0_tokens) {
            ser_logits.push(s.append_ids(&[tok]).unwrap().values.to_vec());
            ser_states.push(capture_state_bytes(s));
        }

        reset_all(&mut sessions);
        let (grp_logits, stats) = {
            let mut refs: Vec<&mut Session<_>> = sessions.iter_mut().collect();
            let (logits, stats) =
                grouped_decode::decode_grouped_with_stats(&mut refs, &step0_tokens).unwrap();
            let vals: Vec<Vec<f32>> = logits.iter().map(|l| l.values.to_vec()).collect();
            (vals, stats)
        };
        let mut max_diff = 0.0f32;
        let mut all_argmax_eq = true;
        let mut all_states_eq = true;
        for i in 0..n {
            let d = max_abs_diff(&grp_logits[i], &ser_logits[i]);
            max_diff = max_diff.max(d);
            if argmax(&grp_logits[i]) != argmax(&ser_logits[i]) {
                all_argmax_eq = false;
            }
            if capture_state_bytes(&sessions[i]) != ser_states[i] {
                all_states_eq = false;
            }
        }
        assert!(all_argmax_eq, "{label} N={n}: argmax mismatch");
        assert_eq!(max_diff, 0.0, "{label} N={n}: max_abs_diff={max_diff}");
        assert!(all_states_eq, "{label} N={n}: state bytes diverged");

        // 2. Warmed, uninstrumented timing closures.
        let run_serial = |sessions: &mut [Session<_>]| -> (f64, Vec<f64>) {
            let mut owner_ms = Vec::with_capacity(n);
            let t0 = Instant::now();
            for (s, &tok) in sessions.iter_mut().zip(&step0_tokens) {
                let _ = s.append_ids(&[tok]).unwrap();
                owner_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            (wall_ms, owner_ms)
        };
        let run_grouped = |sessions: &mut [Session<_>]| -> (f64, Vec<f64>) {
            let mut refs: Vec<&mut Session<_>> = sessions.iter_mut().collect();
            let t0 = Instant::now();
            let _ = decode_grouped(&mut refs, &step0_tokens).unwrap();
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            (wall_ms, vec![wall_ms; n])
        };

        for _ in 0..warmup {
            reset_all(&mut sessions);
            let _ = run_serial(&mut sessions);
            reset_all(&mut sessions);
            let _ = run_grouped(&mut sessions);
        }

        let mut orders = Vec::new();
        for (order_name, grouped_first) in [
            ("serial_then_grouped", false),
            ("grouped_then_serial", true),
        ] {
            let (mut s_wall, mut s_tps, mut s_o0, mut s_omed, mut s_omax) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut g_wall, mut g_tps, mut g_o0, mut g_omed, mut g_omax) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

            for _ in 0..iters {
                if !grouped_first {
                    reset_all(&mut sessions);
                    let (sw, so) = run_serial(&mut sessions);
                    s_wall.push(sw);
                    s_tps.push((n as f64) * 1000.0 / sw);
                    s_o0.push(so[0]);
                    s_omed.push(median_of(&so));
                    s_omax.push(*so.last().unwrap());

                    reset_all(&mut sessions);
                    let (gw, go) = run_grouped(&mut sessions);
                    g_wall.push(gw);
                    g_tps.push((n as f64) * 1000.0 / gw);
                    g_o0.push(go[0]);
                    g_omed.push(median_of(&go));
                    g_omax.push(*go.last().unwrap());
                } else {
                    reset_all(&mut sessions);
                    let (gw, go) = run_grouped(&mut sessions);
                    g_wall.push(gw);
                    g_tps.push((n as f64) * 1000.0 / gw);
                    g_o0.push(go[0]);
                    g_omed.push(median_of(&go));
                    g_omax.push(*go.last().unwrap());

                    reset_all(&mut sessions);
                    let (sw, so) = run_serial(&mut sessions);
                    s_wall.push(sw);
                    s_tps.push((n as f64) * 1000.0 / sw);
                    s_o0.push(so[0]);
                    s_omed.push(median_of(&so));
                    s_omax.push(*so.last().unwrap());
                }
            }

            let s_tps_med = median_of(&s_tps);
            let g_tps_med = median_of(&g_tps);
            orders.push(json!({
                "order": order_name,
                "iterations": iters,
                "speedup_ratio_vs_serial": g_tps_med / s_tps_med,
                "serial": {
                    "agg_tok_per_s": summarize(&s_tps),
                    "batch_wall_ms": summarize(&s_wall),
                    "owner0_ms": summarize(&s_o0),
                    "owner_median_ms": summarize(&s_omed),
                    "owner_max_ms": summarize(&s_omax),
                },
                "grouped": {
                    "agg_tok_per_s": summarize(&g_tps),
                    "batch_wall_ms": summarize(&g_wall),
                    "owner0_ms": summarize(&g_o0),
                    "owner_median_ms": summarize(&g_omed),
                    "owner_max_ms": summarize(&g_omax),
                },
            }));
        }

        let row = json!({
            "n": n,
            "parity": {
                "all_argmax_equal": all_argmax_eq,
                "max_abs_diff": max_diff,
                "all_state_bytes_equal": all_states_eq,
            },
            "counters": {
                "total_routed_slots": stats.total_routed_slots,
                "distinct_experts": stats.distinct_experts,
                "experts_with_ge2_rows": stats.experts_with_ge2_rows,
                "max_rows_per_expert": stats.max_rows_per_expert,
                "grouped_moe_launches": stats.grouped_moe_launches,
                "host_fences": stats.host_fences,
            },
            "mem_available_bytes": meminfo_kib("MemAvailable") * 1024,
            "orders": orders,
        });
        println!("{label}_ROW {row}");
        sweep_rows.push(row);

        drop(sessions);
        model.client.memory_cleanup();
    }

    println!(
        "{label}_SUMMARY {}",
        json!({
            "cubecl_memory_config": alloc_cfg,
            "warmup_batches": warmup,
            "measured_batches_per_order": iters,
            "geometry": {
                "layers": ["Mamba", "Moe", "Attention", "Mamba", "Moe", "Attention"],
                "experts": moe::EXPERTS,
                "top_k": moe::TOP_K,
                "vocab_size": c.vocab_size,
                "capacity": limits.capacity,
                "fixed_model_bytes": ro.fixed_model_bytes,
                "expert_bank_bytes": ro.expert_bank_bytes,
                "private_state_bytes_per_session": ro.private_state_bytes,
            },
            "mem_available_bytes": meminfo_kib("MemAvailable") * 1024,
            "rows": sweep_rows,
        })
    );
}

#[test]
#[ignore = "requires GB10/SM121 CUDA GPU"]
fn session_gpu_grouped_crossover_sweep() {
    run_crossover_sweep("GROUPED_SWEEP_BASELINE", RouterBiasProfile::Baseline, 5, 15);
}

#[test]
#[ignore = "requires GB10/SM121 CUDA GPU"]
fn session_gpu_grouped_skewed_overlap_sweep() {
    run_crossover_sweep("GROUPED_SWEEP_SKEWED32", RouterBiasProfile::Skewed32, 3, 12);
}

#[path = "session_grouped_prefill_tests.rs"]
mod grouped_prefill;
