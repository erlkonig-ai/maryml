//! Fixed synthetic data only. Keep the production layer schedule, head
//! dimensions and 512-expert addressing. Tie banks and use a 256-entry vocab.
use super::*;

fn noise(n: usize) -> Vec<u8> {
    let mut x = 1729u32;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as u8
        })
        .collect()
}

fn fixture() -> DeviceModel {
    let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
    let mut vectors = HashMap::new();
    let mut matrices = HashMap::new();
    let random = noise(1048583);
    let bf: Vec<_> = random.iter().flat_map(|x| [*x, 0x3c | (x & 128)]).collect();
    let weights = g.upload(&bf.repeat(55));
    let mx: Vec<_> = random.iter().map(|x| 0x38 | (x & 135)).collect();
    let packed = g.upload(&mx.repeat(37));
    let scales = g.upload(&vec![120; 12288 * 3072 / 32]);
    let expert = g.upload(&random.repeat(768));
    let expert_scale = g.upload(&vec![119; 512 * 4096 * 768 / 32]);
    let ones = g.upload(&0x3f80u16.to_le_bytes().repeat(36864));
    let zero = g.upload(&vec![0; 6144]);
    let shapes = expected_shapes();
    for (name, (_, dims)) in &shapes {
        if name.contains("vision")
            || name.contains("projector")
            || name.contains("merger")
            || name.contains(".experts.")
            || name.ends_with("qscale_weight")
        {
            continue;
        }
        if let [n, k] = dims[..]
            && k % 32 == 0
            && name != "tok_embeddings.weight"
        {
            let key = name.strip_suffix(".weight").unwrap();
            let scaled = shapes.contains_key(&format!("{key}.qscale_weight"));
            let w = if scaled {
                packed.clone()
            } else {
                weights.clone()
            };
            let n = if key == "output" { 256 } else { n as usize };
            let k = k as usize;
            assert!(n * k * (if scaled { 1 } else { 2 }) <= w.size() as usize);
            matrices.insert(
                key.to_owned(),
                Matrix {
                    w,
                    s: scaled.then(|| scales.clone()),
                    n,
                    k,
                },
            );
        } else {
            let h = if name.contains("norm.weight") || name.starts_with("mtp_norm_") {
                &ones
            } else if name.contains("conv1d") || name == "tok_embeddings.weight" {
                &weights
            } else {
                &zero
            };
            assert!(
                (if name == "tok_embeddings.weight" {
                    256 * 3072
                } else {
                    dims.iter().product::<u64>()
                }) * if name.ends_with("router_biases") {
                    4
                } else {
                    2
                } <= h.size(),
                "{name}"
            );
            vectors.insert(name.clone(), h.clone());
        }
    }
    for p in slots()
        .filter(|s| s.2)
        .map(|(i, _, _)| format!("layers.{i}"))
        .chain(["mtp_layers.0".to_owned()])
    {
        for (key, n, k) in [("w1", 4096, 768), ("w2", 768, 4096)] {
            matrices.insert(
                format!("{p}.experts.{key}"),
                Matrix {
                    w: expert.clone(),
                    s: Some(expert_scale.clone()),
                    n,
                    k,
                },
            );
        }
    }
    let tokenizer =
        crate::tiktoken::Tiktoken::new((0..256).map(|i| (vec![i as u8], i)), [], ".").unwrap();
    DeviceModel {
        g,
        vectors,
        matrices,
        tokenizer: Arc::new(tokenizer),
    }
}

fn seeded(m: &DeviceModel, i: usize) -> Session<&DeviceModel> {
    let mut s = m.session(2100).unwrap();
    // Simulate a known zero prefix, then advance once with a distinct real row.
    for h in s
        .state
        .iter()
        .filter(|layer| layer.len() == 1)
        .map(|layer| &layer[0])
        .chain([&s.draft_cache])
    {
        let n = h.size() as usize / 4;
        m.g.run("zero_u32", n.div_ceil(256), 1, 256, &[h], &[n]);
    }
    s.pos = [2045, 2051, 8, 2046][i];
    s.append(&[i as u32 + 10]).unwrap();
    s
}

fn same(a: &Session<&DeviceModel>, b: &Session<&DeviceModel>) {
    let read = |h: &Handle| a.model.g.0.read_one(h.clone()).unwrap();
    assert_eq!(a.pos, b.pos);
    assert!(read(a.last.as_ref().unwrap()) == read(b.last.as_ref().unwrap()));
    let mut count = 0;
    for (x, y) in a.state.iter().zip(&b.state) {
        if x.len() == 4 {
            for (p, q) in x.iter().zip(y) {
                assert!(read(p) == read(q), "GDP buffer {count}");
                count += 1;
            }
        } else if x.len() == 1 {
            let n = a.pos * 660;
            assert!(read(&x[0])[..n] == read(&y[0])[..n]);
        }
    }
    assert_eq!(count, 128);
    let n = (a.pos - 1) * 1156;
    assert!(read(&a.draft_cache)[..n] == read(&b.draft_cache)[..n]);
}

#[test]
#[ignore = "GB10 synthetic tied weights"]
fn staggered_sessions() -> Result<()> {
    // Run this filter alone with CUBECL_MEMORY_CONFIG=exclusive.
    let pool = BoundedDevicePool::install(std::num::NonZeroU64::new(8 << 30).unwrap()).unwrap();
    let m = fixture();
    for n in [2, 4] {
        let mut group: Vec<_> = (0..n).map(|i| seeded(&m, i)).collect();
        let ids = [
            [21, 22, 23, 24],
            [31, 32, 33, 34],
            [41, 42, 43, 44],
            [51, 52, 53, 54],
        ];
        let lens = [4, 4, 1, 3];
        let accepted = [2, 4, 1, 2];
        let mut requests: Vec<_> = group
            .iter_mut()
            .enumerate()
            .map(|(i, s)| (s, &ids[i][..lens[i]]))
            .collect();
        let got = DeviceModel::forward_grouped(&mut requests, true)?;
        assert!(got[0][0].iter().any(|&v| v != 0.0));
        assert_ne!(got[0][0], got[1][0]);
        for s in &mut group {
            assert!(s.commit_speculative(0).is_err());
        }
        let mut commits: Vec<_> = group.iter_mut().zip(accepted).collect();
        DeviceModel::commit_grouped(&mut commits)?;
        let mut clean: Vec<_> = (0..n).map(|i| seeded(&m, i)).collect();
        for (i, s) in clean.iter_mut().enumerate() {
            let mut independent = seeded(&m, i);
            let expected = independent.speculative_verify(&ids[i][..lens[i]])?;
            assert!(
                got[i]
                    .iter()
                    .flatten()
                    .map(|x| x.to_bits())
                    .eq(expected.iter().flatten().map(|x| x.to_bits())),
                "verification {i}"
            );
            s.append(&ids[i][..accepted[i]])?;
            same(s, &group[i]);
        }
        let mut drafts: Vec<_> = group
            .iter_mut()
            .enumerate()
            .map(|(i, s)| (s, 80 + i as u32, [3, 3, 1, 2][i]))
            .collect();
        let proposed = DeviceModel::draft_grouped(&mut drafts)?;
        for (i, s) in clean.iter_mut().enumerate() {
            assert_eq!(
                s.draft_propose(80 + i as u32, [3, 3, 1, 2][i])?,
                proposed[i]
            );
        }
        let lens = [1, 3, 4, 1];
        let mut requests: Vec<_> = group
            .iter_mut()
            .enumerate()
            .map(|(i, s)| (s, &ids[i][..lens[i]]))
            .collect();
        let got = DeviceModel::forward_grouped(&mut requests, false)?;
        for (i, s) in clean.iter_mut().enumerate() {
            assert_eq!(s.append(&ids[i][..lens[i]])?, got[i][0]);
            same(s, &group[i]);
        }
        eprintln!("N={n} staggered exact verify, accepted state, draft proposals and mixed append");
    }
    packed_timings(&m)?;
    eprintln!("synthetic pool peak {} bytes", pool.reserved_peak().unwrap());
    Ok(())
}

// Median synchronized wall time per group. Alternate serial and packed order
// after warming both shapes. Keep serial and packed histories in lockstep.
fn measure(mut step: impl FnMut(usize), repeats: usize) -> [f64; 2] {
    let mut arms = [vec![], vec![]];
    for round in 0..6 {
        for arm in [round % 2, 1 - round % 2] {
            let start = Instant::now();
            for _ in 0..repeats {
                step(arm);
            }
            if round != 0 {
                arms[arm].push(start.elapsed().as_secs_f64() * 1000. / repeats as f64);
            }
        }
    }
    arms.map(|mut times| {
        times.sort_by(f64::total_cmp);
        times[2]
    })
}

fn packed_timings(m: &DeviceModel) -> Result<()> {
    let g = &m.g;
    let dense = &m.matrices["layers.1.ffn.ffn.w1"];
    let p = "mtp_layers.0";
    for n in [1, 2, 4] {
        for same in [true, false] {
            let ids: Vec<_> = (0..n)
                .map(|i| {
                    if same {
                        [1u32, 2, 3, 4]
                    } else {
                        [1, 2, 3, 4].map(|x| x + 17 * i as u32)
                    }
                })
                .collect();
            for len in [1, 4] {
                let rows = n * len;
                let noise = noise(rows * 3072);
                let vals: Vec<_> = (0..rows)
                    .flat_map(|i| {
                        let start = (if same { i % len } else { i }) * 3072;
                        noise[start..start + 3072]
                            .iter()
                            .flat_map(|&v| [v, 0x3f | (v & 128)])
                    })
                    .collect();
                let x = g.upload(&vals);
                let gate = m.matrices["mtp_layers.0.gate"].apply_rows(g, &x, rows);
                let routes = g.buf(rows * 80);
                g.run(
                    "select_route",
                    rows,
                    1,
                    32,
                    &[&gate, &m.vectors["mtp_layers.0.router_biases"], &routes],
                    &[],
                );
                let data = g.0.read_one(routes.clone()).unwrap();
                let unique = data
                    .chunks_exact(80)
                    .flat_map(|row| row[..40].chunks_exact(4))
                    .collect::<std::collections::HashSet<_>>()
                    .len();
                let down = m.project_rows("mtp_layers.0.routed_expert_down_proj", &x, rows, false);
                let fence = g.upload(&[0; 4]);
                for stage in ["dense", "routed"] {
                    let [serial, packed] = measure(
                        |arm| {
                            let width = if arm == 0 { len } else { rows };
                            for offset in (0..rows).step_by(width) {
                                let span = Span {
                                    offset,
                                    len: width,
                                    pos: 0,
                                };
                                if stage == "dense" {
                                    dense.apply_rows(g, &span.view(&x, 6144), width);
                                } else {
                                    m.routed(
                                        p,
                                        &span.view(&down, 1536),
                                        &span.view(&routes, 80),
                                        width,
                                    );
                                }
                            }
                            g.0.read_one(fence.clone()).unwrap();
                        },
                        5,
                    );
                    eprintln!("STAGE {n} {same} {len} {unique} {stage} {serial:.4} {packed:.4}");
                }
            }
            let mut arms = [0, 1].map(|_| {
                (0..n)
                    .map(|i| {
                        let mut s = m.session(128).unwrap();
                        s.append(&ids[i]).unwrap();
                        s
                    })
                    .collect::<Vec<_>>()
            });
            for op in ["decode", "verify", "draft"] {
                let [serial, packed] = measure(
                    |arm| {
                        let width = if arm == 0 { 1 } else { n };
                        for (states, tokens) in arms[arm].chunks_mut(width).zip(ids.chunks(width)) {
                            if op == "draft" {
                                let mut requests: Vec<_> = states
                                    .iter_mut()
                                    .zip(tokens)
                                    .map(|(s, t)| (s, t[0], 3))
                                    .collect();
                                DeviceModel::draft_grouped(&mut requests).unwrap();
                            } else {
                                let verify = op == "verify";
                                let mut requests: Vec<_> = states
                                    .iter_mut()
                                    .zip(tokens)
                                    .map(|(s, t)| (s, &t[..if verify { 4 } else { 1 }]))
                                    .collect();
                                DeviceModel::forward_grouped(&mut requests, verify).unwrap();
                                if verify {
                                    let mut commits: Vec<_> =
                                        states.iter_mut().map(|s| (s, 4)).collect();
                                    DeviceModel::commit_grouped(&mut commits).unwrap();
                                    g.0.read_one(g.upload(&[0; 4])).unwrap();
                                }
                            }
                        }
                    },
                    1,
                );
                eprintln!("STEP {n} {same} {op} {serial:.3} {packed:.3}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn rewind_checkpoint_matches_clean_suffix_and_empty_boundary_draft() -> Result<()> {
    let m = Arc::new(fixture());
    let g = &m.g;
    let prefix = [3u32, 7, 11, 15, 19];
    let suffix_a = [23u32, 27, 31];
    let suffix_b = [41u32, 45, 49];

    // Negative control: capture at pos 0 fails cleanly.
    let s_zero = m.session(64)?;
    assert!(s_zero.capture_rewind().is_err());

    // Arm 1: P -> A -> rewind(P) -> B -> draft_propose -> speculative_verify -> commit -> append
    let mut rewound = m.session(64)?;
    rewound.append(&prefix)?;
    let ckpt_p = rewound.capture_rewind()?;
    assert_eq!(ckpt_p.position(), prefix.len());
    assert_eq!(ckpt_p.byte_len(), 28_416_000);

    rewound.append(&suffix_a)?;
    assert_eq!(rewound.position(), prefix.len() + suffix_a.len());
    let ckpt_after_a = rewound.capture_rewind()?;
    assert_eq!(ckpt_after_a.position(), prefix.len() + suffix_a.len());

    rewound.restore_rewind(&ckpt_p)?;
    assert_eq!(rewound.position(), prefix.len());
    // Negative control: restoring a future checkpoint (> current pos) fails without mutating pos.
    assert!(rewound.restore_rewind(&ckpt_after_a).is_err());
    assert_eq!(rewound.position(), prefix.len());

    let logits_b_rew = rewound.append(&suffix_b)?;
    let draft_b_rew = rewound.draft_propose(53, 3)?;
    let verify_ids_b = [53u32, draft_b_rew[0], draft_b_rew[1], draft_b_rew[2]];
    let verify_b_rew = rewound.speculative_verify(&verify_ids_b)?;
    // Negative control: capture/restore rejected while speculative batch is pending.
    assert!(rewound.capture_rewind().is_err());
    assert!(rewound.restore_rewind(&ckpt_p).is_err());
    rewound.commit_speculative(2)?;
    let after_b_rew = rewound.append(&[61])?;
    let draft_cache_rew = g.0.read_one(rewound.draft_cache.clone()).unwrap();

    let mut clean = m.session(64)?;
    clean.append(&prefix)?;
    let logits_b_cln = clean.append(&suffix_b)?;
    let draft_b_cln = clean.draft_propose(53, 3)?;
    let verify_b_cln =
        clean.speculative_verify(&[53, draft_b_cln[0], draft_b_cln[1], draft_b_cln[2]])?;
    clean.commit_speculative(2)?;
    let after_b_cln = clean.append(&[61])?;
    let draft_cache_cln = g.0.read_one(clean.draft_cache.clone()).unwrap();

    assert_eq!(logits_b_rew, logits_b_cln, "forked suffix B target logits diverged");
    assert_eq!(draft_b_rew, draft_b_cln, "forked suffix B MTP draft proposals diverged");
    assert_eq!(verify_b_rew, verify_b_cln, "forked suffix B speculative_verify logits diverged");
    assert_eq!(after_b_rew, after_b_cln, "forked suffix B post-commit logits diverged");
    // Explicitly verify draft row P - 1 (= 4) and all populated draft rows [0..pos - 1) match byte-for-byte.
    let valid_draft_bytes = (rewound.position() - 1) * 1156;
    assert_eq!(
        &draft_cache_rew[4 * 1156..5 * 1156],
        &draft_cache_cln[4 * 1156..5 * 1156],
        "draft cache row P-1 diverged after rewind + replacement suffix B"
    );
    assert_eq!(
        &draft_cache_rew[..valid_draft_bytes],
        &draft_cache_cln[..valid_draft_bytes],
        "populated draft cache prefix diverged after rewind + replacement suffix B"
    );

    // Arm 2: Empty-suffix exact-boundary reuse (P -> A -> rewind(P) -> draft_propose directly).
    let mut rewound2 = m.session(64)?;
    rewound2.append(&prefix)?;
    let ckpt2 = rewound2.capture_rewind()?;
    rewound2.append(&suffix_a)?;
    rewound2.restore_rewind(&ckpt2)?;
    let draft2_rew = rewound2.draft_propose(53, 3)?;
    let verify2_rew =
        rewound2.speculative_verify(&[53, draft2_rew[0], draft2_rew[1], draft2_rew[2]])?;
    rewound2.commit_speculative(3)?;
    let after2_rew = rewound2.append(&[67])?;
    let dc2_rew = g.0.read_one(rewound2.draft_cache.clone()).unwrap();

    let mut clean2 = m.session(64)?;
    clean2.append(&prefix)?;
    let draft2_cln = clean2.draft_propose(53, 3)?;
    let verify2_cln =
        clean2.speculative_verify(&[53, draft2_cln[0], draft2_cln[1], draft2_cln[2]])?;
    clean2.commit_speculative(3)?;
    let after2_cln = clean2.append(&[67])?;
    let dc2_cln = g.0.read_one(clean2.draft_cache.clone()).unwrap();

    assert_eq!(draft2_rew, draft2_cln, "empty-suffix rewind draft proposals diverged");
    assert_eq!(verify2_rew, verify2_cln, "empty-suffix rewind speculative_verify diverged");
    assert_eq!(after2_rew, after2_cln, "empty-suffix rewind post-commit logits diverged");
    let valid2 = (rewound2.position() - 1) * 1156;
    assert_eq!(
        &dc2_rew[..valid2],
        &dc2_cln[..valid2],
        "empty-suffix rewind draft cache diverged"
    );
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn dense_m256_and_moe_m64_match_reference_and_multichunk_append() -> Result<()> {
    let m = Arc::new(fixture());
    let g = &m.g;
    // 1. dense_m256 vs dense on non-tile-aligned rows (131, 257) and non-aligned N (273).
    for &(rows, n, k) in &[(131usize, 273usize, 128usize), (257, 3072, 256)] {
        let x_bytes = noise(rows * k * 2)
            .chunks_exact(2)
            .flat_map(|c| [c[0], 0x3c | (c[1] & 128)])
            .collect::<Vec<_>>();
        let w_bytes = noise(n * k * 2)
            .chunks_exact(2)
            .flat_map(|c| [c[0], 0x3c | (c[1] & 128)])
            .collect::<Vec<_>>();
        let x = g.upload(&x_bytes);
        let w = g.upload(&w_bytes);
        let y_ref = g.buf(rows * n * 4);
        let y_256 = g.buf(rows * n * 4);
        g.run("dense", n.div_ceil(64), rows.div_ceil(16), 256, &[&x, &w, &y_ref], &[k, n, rows]);
        g.run("dense_m256", n.div_ceil(32), rows.div_ceil(256), 256, &[&x, &w, &y_256], &[k, n, rows]);
        let r_ref = g.0.read_one(y_ref).unwrap();
        let r_256 = g.0.read_one(y_256).unwrap();
        assert_eq!(r_ref, r_256, "dense_m256 diverged for rows={rows} n={n} k={k}");
    }

    // 2. linear_moe_grouped multi-tile (expert 7 gets 67 tokens -> 64 + 3 across two outer loops;
    //    expert 13 gets 19 tokens -> 16 + 3; others 1..5 tokens) vs single-token routed(rows=1).
    let (moe_i, _, _) = slots().find(|s| s.2).unwrap();
    let moe_p = format!("layers.{moe_i}");
    let rows = 67usize;
    let x_bytes = noise(rows * 768 * 2)
        .chunks_exact(2)
        .flat_map(|c| [c[0], 0x3c | (c[1] & 128)])
        .collect::<Vec<_>>();
    let x = g.upload(&x_bytes);
    let mut rbytes = Vec::with_capacity(rows * 80);
    for tok in 0..rows {
        let mut ids = [0u32; 10];
        ids[0] = 7; // all 67 tokens hit expert 7 -> 4 full tiles + 1 partial tile of 3!
        ids[1] = if tok < 19 { 13 } else { 100 + (tok as u32) };
        for s in 2..10 {
            ids[s] = ((tok * 7 + s * 19 + 20) % 512) as u32;
            while ids[..s].contains(&ids[s]) {
                ids[s] = (ids[s] + 1) % 512;
            }
        }
        for id in ids {
            rbytes.extend_from_slice(&id.to_le_bytes());
        }
        for _ in 0..10 {
            rbytes.extend_from_slice(&0.316f32.to_le_bytes());
        }
    }
    let routes = g.upload(&rbytes);
    let out_grp = g.0.read_one(m.routed(&moe_p, &x, &routes, rows)).unwrap();
    for tok in [0usize, 15, 16, 18, 31, 63, 64, 66] {
        let x1 = g.upload(&x_bytes[tok * 768 * 2..(tok + 1) * 768 * 2]);
        let r1 = g.upload(&rbytes[tok * 80..(tok + 1) * 80]);
        let out_1 = g.0.read_one(m.routed(&moe_p, &x1, &r1, 1)).unwrap();
        let slice_grp = &out_grp[tok * 10 * 768 * 4..(tok + 1) * 10 * 768 * 4];
        assert_eq!(slice_grp, &out_1[..], "linear_moe_grouped m64 diverged at tok={tok}");
    }

    // 3. End-to-end 1171-token append (exercises 1024 + 128 + 19 chunk ladder across
    //    all layers) matches feeding the same tokens in 100-token chunks.
    let ids: Vec<u32> = (0..1171).map(|i| ((i * 37 + 5) % 256) as u32).collect();
    let mut s_big = m.session(1280)?;
    let logits_big = s_big.append(&ids)?;
    let mut s_ref = m.session(1280)?;
    let mut logits_ref = Vec::new();
    for chunk in ids.chunks(100) {
        logits_ref = s_ref.append(chunk)?;
    }
    assert_eq!(s_big.position(), s_ref.position());
    assert_eq!(
        logits_big, logits_ref,
        "1024+128+19 prefill chunk ladder diverged from 100-token chunks"
    );
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn attend_mqa8_and_mixed_grouped_prefill_match_reference() -> Result<()> {
    let m = Arc::new(fixture());
    let g = &m.g;

    // 1. attend_mqa8 vs attend at s = 64 (both target FP8 and draft BF16 caches)
    for draft in 0..=1usize {
        let row_bytes = if draft == 1 { 1156 } else { 660 };
        let stride = 2112usize; // > 2048, exercises indexed sparse path
        let s = 64usize;
        let start_pos = stride - s;
        let mut cache_bytes = noise(stride * row_bytes);
        for row in cache_bytes.chunks_exact_mut(row_bytes) {
            for b in &mut row[..128] {
                *b &= 0x7eu8;
            }
            row[128..132].copy_from_slice(&1.0f32.to_le_bytes());
            if draft == 1 {
                for pair in row[132..].chunks_exact_mut(2) {
                    pair[1] = 0x3c | (pair[1] & 128);
                }
            } else {
                for g_idx in 1..5 {
                    let grp = &mut row[g_idx * 132..(g_idx + 1) * 132];
                    for b in &mut grp[..128] {
                        *b &= 0x7eu8;
                    }
                    grp[128..132].copy_from_slice(&1.0f32.to_le_bytes());
                }
            }
        }
        let cache = g.upload(&cache_bytes);
        let q_code = g.upload(&noise(s * 512));
        let qw = g.upload(
            &vec![0x3f800000u32; s * 4]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let scores = g.buf(s * stride * 4);
        let ids = g.buf(s * 2048 * 4);
        g.run(
            "index_scores_tc",
            stride.div_ceil(64),
            1,
            (s.div_ceil(4) * 32) as u32,
            &[&q_code, &qw, &cache, &scores],
            &[start_pos, stride, (s << 1) | draft, 0],
        );
        g.run("choose", 1, s, 256, &[&scores, &ids], &[start_pos, stride]);
        let wq = g.upload(&vec![0x3cu8; s * 8192]);
        let y_ref = g.buf(s * 8192);
        let y_mqa = g.buf(s * 8192);
        g.run("attend", 16, s, 256, &[&wq, &cache, &ids, &y_ref], &[start_pos, draft, 1, 0]);
        g.run("attend_mqa8", 2, s, 256, &[&wq, &cache, &ids, &y_mqa], &[start_pos, draft, 1, 0]);
        let r_ref = g.0.read_one(y_ref).unwrap();
        let r_mqa = g.0.read_one(y_mqa).unwrap();
        let mut max_rel = 0.0f32;
        for (a, b) in r_ref.chunks_exact(2).zip(r_mqa.chunks_exact(2)) {
            let fa = f32::from_bits((u16::from_le_bytes([a[0], a[1]]) as u32) << 16);
            let fb = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            max_rel = max_rel.max((fa - fb).abs() / fa.abs().max(1.0));
        }
        assert!(
            max_rel <= 1e-2,
            "attend_mqa8 diverged from attend (draft={draft}): max_rel={max_rel}"
        );
    }

    // 2. Mixed grouped append: short 5-token request alongside a 1171-token prefill (Pisib 45057b35):
    //    after the short request finishes on chunk 0, active_count drops to 1 and the surviving prefill
    //    steps cleanly through the 1024+tail ladder, matching two independent sessions bit-for-bit
    //    (5 tokens keeps both arms on MMA so dense_small's warp-reduction order doesn't confound parity).
    let long_ids: Vec<u32> = (0..1171).map(|i| ((i * 29 + 3) % 256) as u32).collect();
    let short_ids = [42u32, 43, 44, 45, 46];
    let mut s_short_g = m.session(64)?;
    let mut s_long_g = m.session(1280)?;
    let grp_out = DeviceModel::forward_grouped(
        &mut [
            (&mut s_short_g, &short_ids[..]),
            (&mut s_long_g, &long_ids[..]),
        ],
        false,
    )?;
    let mut s_short_r = m.session(64)?;
    let mut s_long_r = m.session(1280)?;
    let ref_short = s_short_r.append(&short_ids)?;
    let ref_long = s_long_r.append(&long_ids)?;
    assert_eq!(grp_out[0][0], ref_short, "mixed grouped short request diverged");
    assert_eq!(grp_out[1][0], ref_long, "mixed grouped long prefill diverged");
    Ok(())
}
