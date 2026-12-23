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
        .filter(|layer| layer.len() == 3)
        .flat_map(|layer| layer.iter())
        .chain(s.draft_cache.iter())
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
        } else if x.len() == 3 {
            assert!(read(&x[0])[..a.pos * 128] == read(&y[0])[..a.pos * 128]);
            assert!(read(&x[1])[..a.pos * 4] == read(&y[1])[..a.pos * 4]);
            assert!(read(&x[2])[..a.pos * 528] == read(&y[2])[..a.pos * 528]);
        }
    }
    assert_eq!(count, 128);
    let d = a.pos - 1;
    assert!(read(&a.draft_cache[0])[..d * 128] == read(&b.draft_cache[0])[..d * 128]);
    assert!(read(&a.draft_cache[1])[..d * 4] == read(&b.draft_cache[1])[..d * 4]);
    assert!(read(&a.draft_cache[2])[..d * 1024] == read(&b.draft_cache[2])[..d * 1024]);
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
    let draft_rew: Vec<_> = rewound.draft_cache.iter().map(|h| g.0.read_one(h.clone()).unwrap()).collect();

    let mut clean = m.session(64)?;
    clean.append(&prefix)?;
    let logits_b_cln = clean.append(&suffix_b)?;
    let draft_b_cln = clean.draft_propose(53, 3)?;
    let verify_b_cln =
        clean.speculative_verify(&[53, draft_b_cln[0], draft_b_cln[1], draft_b_cln[2]])?;
    clean.commit_speculative(2)?;
    let after_b_cln = clean.append(&[61])?;
    let draft_cln: Vec<_> = clean.draft_cache.iter().map(|h| g.0.read_one(h.clone()).unwrap()).collect();

    assert_eq!(logits_b_rew, logits_b_cln, "forked suffix B target logits diverged");
    assert_eq!(draft_b_rew, draft_b_cln, "forked suffix B MTP draft proposals diverged");
    assert_eq!(verify_b_rew, verify_b_cln, "forked suffix B speculative_verify logits diverged");
    assert_eq!(after_b_rew, after_b_cln, "forked suffix B post-commit logits diverged");
    // Explicitly verify draft row P - 1 (= 4) and all populated draft rows [0..pos - 1) match byte-for-byte.
    let valid_rows = rewound.position() - 1;
    for (idx, stride) in [(0usize, 128usize), (1, 4), (2, 1024)] {
        assert_eq!(
            &draft_rew[idx][4 * stride..5 * stride],
            &draft_cln[idx][4 * stride..5 * stride],
            "draft cache buf {idx} row P-1 diverged after rewind + replacement suffix B"
        );
        assert_eq!(
            &draft_rew[idx][..valid_rows * stride],
            &draft_cln[idx][..valid_rows * stride],
            "populated draft cache buf {idx} prefix diverged after rewind + replacement suffix B"
        );
    }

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
    let dc2_rew: Vec<_> = rewound2.draft_cache.iter().map(|h| g.0.read_one(h.clone()).unwrap()).collect();

    let mut clean2 = m.session(64)?;
    clean2.append(&prefix)?;
    let draft2_cln = clean2.draft_propose(53, 3)?;
    let verify2_cln =
        clean2.speculative_verify(&[53, draft2_cln[0], draft2_cln[1], draft2_cln[2]])?;
    clean2.commit_speculative(3)?;
    let after2_cln = clean2.append(&[67])?;
    let dc2_cln: Vec<_> = clean2.draft_cache.iter().map(|h| g.0.read_one(h.clone()).unwrap()).collect();

    assert_eq!(draft2_rew, draft2_cln, "empty-suffix rewind draft proposals diverged");
    assert_eq!(verify2_rew, verify2_cln, "empty-suffix rewind speculative_verify diverged");
    assert_eq!(after2_rew, after2_cln, "empty-suffix rewind post-commit logits diverged");
    let valid2_rows = rewound2.position() - 1;
    for (idx, stride) in [(0usize, 128usize), (1, 4), (2, 1024)] {
        assert_eq!(
            &dc2_rew[idx][..valid2_rows * stride],
            &dc2_cln[idx][..valid2_rows * stride],
            "empty-suffix rewind draft cache buf {idx} diverged"
        );
    }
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

    // 2. linear_moe_w1_pack + linear_moe_w2 multi-tile (expert 7 gets 67 tokens -> 64 + 3 across two
    //    outer loops; expert 13 gets 19 tokens -> 16 + 3; others 1..5 tokens) vs single-token routed(rows=1).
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
        assert_eq!(slice_grp, &out_1[..], "linear_moe_w1_pack + linear_moe_w2 diverged at tok={tok}");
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

    // 1. attend_mqa8 vs attend at s = 64 (both target FP8 and draft BF16 Split-IK caches)
    //    with distinct per-head queries across all 16 heads (exercising blockIdx.x * 8 + w
    //    head routing) plus explicit is_finite() and BF16 ULP + relative error assertions
    //    (Pisib e1b26124, note 5d85de90).
    let bf16_ordered = |u: u16| -> i32 {
        if (u & 0x8000) != 0 {
            -((u & 0x7fff) as i32)
        } else {
            u as i32
        }
    };
    for draft in 0..=1usize {
        let kv_row_bytes = if draft == 1 { 1024 } else { 528 };
        let stride = 2112usize; // > 2048, exercises indexed sparse path
        let s = 64usize;
        let start_pos = stride - s;
        let mut ik_code_bytes = noise(stride * 128);
        for b in &mut ik_code_bytes {
            *b &= 0x7eu8;
        }
        let ik_scale_bytes = 1.0f32.to_le_bytes().repeat(stride);
        let mut kv_bytes = noise(stride * kv_row_bytes);
        for row in kv_bytes.chunks_exact_mut(kv_row_bytes) {
            if draft == 1 {
                for pair in row.chunks_exact_mut(2) {
                    pair[1] = 0x3c | (pair[1] & 128);
                }
            } else {
                for g_idx in 0..4 {
                    let grp = &mut row[g_idx * 132..(g_idx + 1) * 132];
                    for b in &mut grp[..128] {
                        *b &= 0x7eu8;
                    }
                    grp[128..132].copy_from_slice(&1.0f32.to_le_bytes());
                }
            }
        }
        let ik_code = g.upload(&ik_code_bytes);
        let ik_scale = g.upload(&ik_scale_bytes);
        let kv = g.upload(&kv_bytes);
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
            &[&q_code, &qw, &ik_code, &ik_scale, &scores],
            &[start_pos, stride, s, 0],
        );
        g.run("choose", 1, s, 256, &[&scores, &ids], &[start_pos, stride]);
        // Distinct per-head, per-row, per-coord BF16 queries so swapping any head fails immediately.
        let mut wq_bytes = Vec::with_capacity(s * 16 * 256 * 2);
        for r in 0..s {
            for h in 0..16usize {
                for d in 0..256usize {
                    let sign = if ((r + h * 3 + d) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    let mag = 0.25 + (((h * 17 + d * 5 + r) % 13) as f32) * 0.125;
                    let bits = ((sign * mag).to_bits() >> 16) as u16;
                    wq_bytes.extend_from_slice(&bits.to_le_bytes());
                }
            }
        }
        let wq = g.upload(&wq_bytes);
        let y_ref = g.buf(s * 8192);
        let y_mqa = g.buf(s * 8192);
        g.run("attend", 16, s, 256, &[&wq, &kv, &ids, &y_ref], &[start_pos, draft, 1, 0]);
        g.run("attend_mqa8", 2, s, 256, &[&wq, &kv, &ids, &y_mqa], &[start_pos, draft, 1, 0]);
        let r_ref = g.0.read_one(y_ref).unwrap();
        let r_mqa = g.0.read_one(y_mqa).unwrap();
        // Verify distinct heads actually produced distinct reference outputs.
        let row0_h0 = &r_ref[0..512];
        let row0_h9 = &r_ref[9 * 512..10 * 512];
        assert_ne!(
            row0_h0, row0_h9,
            "per-head wq failed to produce distinct reference outputs across head blocks (draft={draft})"
        );
        let mut max_rel = 0.0f32;
        let mut max_abs = 0.0f32;
        let mut max_ulp = 0u32;
        for (idx, (a, b)) in r_ref.chunks_exact(2).zip(r_mqa.chunks_exact(2)).enumerate() {
            let ua = u16::from_le_bytes([a[0], a[1]]);
            let ub = u16::from_le_bytes([b[0], b[1]]);
            let fa = f32::from_bits((ua as u32) << 16);
            let fb = f32::from_bits((ub as u32) << 16);
            assert!(
                fa.is_finite() && fb.is_finite(),
                "non-finite attend output at elem {idx} (draft={draft}): ref={fa} mqa8={fb}"
            );
            let abs_e = (fa - fb).abs();
            let ulp = bf16_ordered(ua).abs_diff(bf16_ordered(ub));
            assert!(
                abs_e <= 1e-4 || ulp <= 2,
                "attend_mqa8 diverged at elem {idx} (draft={draft}): ref={fa} mqa8={fb} abs={abs_e} ulp={ulp}"
            );
            max_abs = max_abs.max(abs_e);
            max_rel = max_rel.max(abs_e / fa.abs().max(1.0));
            max_ulp = max_ulp.max(ulp);
        }
        eprintln!(
            "attend_mqa8 vs attend (draft={draft}, 16 distinct heads x s={s}): max_ulp={max_ulp} max_abs={max_abs:.3e} max_rel={max_rel:.3e}"
        );
        assert!(
            max_abs <= 1e-2 && max_rel <= 1e-3,
            "attend_mqa8 diverged from attend (draft={draft}): max_ulp={max_ulp} max_abs={max_abs} max_rel={max_rel}"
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

#[test]
#[ignore = "GB10"]
fn fused_bf16_proj_matches_f32_plus_cast() -> Result<()> {
    let m = Arc::new(fixture());
    let g = &m.g;
    // Bit-exact parity across ALL 6 projection kernels x {Identity, Shared}:
    // rows = 1, 4 (dense_small / linear_mxfp8), 16 (dense / linear_mxfp8),
    // 19 (dense_m64 / linear_mxfp8_m64), 131 (dense_m256 / linear_mxfp8_m64),
    // plus odd n = 273 and k = 256.
    for &(rows, n, k) in &[
        (1usize, 273usize, 256usize),
        (4, 273, 256),
        (16, 273, 256),
        (19, 273, 256),
        (131, 273, 256),
    ] {
        let x_raw = noise(rows * k * 2)
            .chunks_exact(2)
            .flat_map(|c| [c[0], 0x3c | (c[1] & 128)])
            .collect::<Vec<_>>();
        let w_raw = noise(n * k * 2)
            .chunks_exact(2)
            .flat_map(|c| [c[0], 0x3b | (c[1] & 128)])
            .collect::<Vec<_>>();
        let x = g.upload(&x_raw);
        let w_bf = g.upload(&w_raw);
        let dense_m = Matrix { w: w_bf.clone(), s: None, n, k };
        let (wq, ws) = g.pack(&w_bf, n * k, None);
        let mxfp8_m = Matrix { w: wq, s: Some(ws), n, k };
        for (name, mat) in [("dense", &dense_m), ("mxfp8", &mxfp8_m)] {
            for (relu, out_kind, act) in [
                (false, ProjOut::Bf16, Activation::Identity),
                (true, ProjOut::Bf16Shared, Activation::Shared),
            ] {
                let ref_f32 = mat.apply_rows(g, &x, rows);
                let ref_bf = g.cast(&ref_f32, rows * n, act);
                let fused_bf = mat.apply_rows_out(g, &x, rows, out_kind);
                let b_ref = g.0.read_one(ref_bf).unwrap();
                let b_fus = g.0.read_one(fused_bf).unwrap();
                assert_eq!(
                    b_fus, b_ref,
                    "fused bf16 diverged for {name} rows={rows} n={n} k={k} relu={relu}"
                );
            }
        }
    }

    // Explicitly exercise strong +/-16, +/-32, and +/-64 dot products across all
    // dispatch arms (rows = 4 dense_small/mxfp8, 16 dense/mxfp8, 19 dense_m64/mxfp8_m64,
    // 131 dense_m256/mxfp8_m64 at n = 256) so `16 * tanh(v / 16)` saturation in
    // `ProjOut::Bf16Shared` is verified bit-exact (closing 603898e1 & Astra 5b568487).
    {
        let bf_bytes = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        let (n, k) = (256usize, 256usize);
        let mut w_raw = Vec::with_capacity(n * k * 2);
        for col in 0..n {
            let val = if col % 2 == 0 { 0.5f32 } else { -0.5f32 };
            for _ in 0..k {
                w_raw.extend_from_slice(&bf_bytes(val));
            }
        }
        let w_bf = g.upload(&w_raw);
        let dense_m = Matrix { w: w_bf.clone(), s: None, n, k };
        let (wq, ws) = g.pack(&w_bf, n * k, None);
        let mxfp8_m = Matrix { w: wq, s: Some(ws), n, k };
        for &rows in &[4usize, 16, 19, 131] {
            let mut x_raw = Vec::with_capacity(rows * k * 2);
            for r in 0..rows {
                // With k = 256 and alternating w = +/-0.5 across columns, rows 0..3 already
                // exercise all six of +/-16, +/-32, and +/-64 on every tested batch size (incl. rows = 4).
                let val = match r % 4 {
                    0 => 0.125f32,
                    1 => 0.25f32,
                    2 => 0.5f32,
                    _ => -0.5f32,
                };
                for _ in 0..k {
                    x_raw.extend_from_slice(&bf_bytes(val));
                }
            }
            let x = g.upload(&x_raw);
            for (name, mat) in [("dense_sat", &dense_m), ("mxfp8_sat", &mxfp8_m)] {
                let ref_f32 = mat.apply_rows(g, &x, rows);
                let ref_bf = g.cast(&ref_f32, rows * n, Activation::Shared);
                let fused_bf = mat.apply_rows_out(g, &x, rows, ProjOut::Bf16Shared);
                assert_eq!(
                    g.0.read_one(fused_bf).unwrap(),
                    g.0.read_one(ref_bf).unwrap(),
                    "saturated shared_act diverged for {name} rows={rows}"
                );
            }
        }
    }

    // End-to-end bit-exact parity of zero-sync device-chained draft_grouped (rows=1 & rows=2,
    // steps=3) vs step-by-step draft_step + argmax_rows, plus unified routed(rows=1) check.
    {
        let mut s1 = m.session(64)?;
        let mut s2 = m.session(64)?;
        let _ = s1.append(&[1, 2, 3])?;
        let _ = s2.append(&[4, 5, 6])?;
        let mut ref1 = Vec::new();
        let mut h1 = s1.last.clone().unwrap();
        let mut id1 = 7u32;
        for step in 0..3 {
            let parts = [(Span { offset: 0, len: 1, pos: s1.pos - 1 + step }, s1.draft_cache.as_slice())];
            h1 = m.draft_step(&[id1], &h1, &parts, s1.capacity);
            id1 = m.argmax_rows(&h1, 1)?[0];
            ref1.push(id1);
        }
        let chained1 = DeviceModel::draft_grouped(&mut [(&mut s1, 7u32, 3)])?;
        assert_eq!(chained1[0], ref1, "device-chained single-session draft_grouped diverged");

        let mut ref2 = Vec::new();
        let mut h2 = s2.last.clone().unwrap();
        let mut id2 = 9u32;
        for step in 0..3 {
            let parts = [(Span { offset: 0, len: 1, pos: s2.pos - 1 + step }, s2.draft_cache.as_slice())];
            h2 = m.draft_step(&[id2], &h2, &parts, s2.capacity);
            id2 = m.argmax_rows(&h2, 1)?[0];
            ref2.push(id2);
        }
        let chained2 = DeviceModel::draft_grouped(&mut [(&mut s1, 7u32, 3), (&mut s2, 9u32, 3)])?;
        assert_eq!(chained2[0], ref1, "device-chained batch[0] diverged");
        assert_eq!(chained2[1], ref2, "device-chained batch[1] diverged");
    }
    Ok(())
}

/// Teacher-forced (zero sampled turns) end-to-end implementation parity check across the
/// full 36-layer production schedule + MTP draft layer on fixed synthetic inputs crossing
/// the 2,048-token sparse-attention threshold:
///   1. Part 1 (`0..60`): `rows=1` vs `rows=4` (both `dense_small + attend`) -> exact `0.0` endpoint logits.
///   2. Part 2 (`0..2104` crossing `pos=2048`): `chunk=8` (`dense`, `linear_mxfp8`, `choose`,
///      `attend_mqa8`) vs full `1024+1016+64` prefill (`dense_m256`, `dense_m64`, `linear_mxfp8_m64`,
///      fused MoE multi-tile, `choose`, `attend_mqa8`) -> exact `0.0` endpoint logits at `2040` and `2104`
///      (`choose_par` requires `stride >= 131_072` and is tested separately).
///   3. Part 3 (`2104..2120` strictly `>2048` sparse, starting from the verified `pos=2104` state):
///      `1-by-1` (`rows=1`) vs 6 rounds of constructed `speculative_verify(4)` batches (forced accepted
///      prefix + perturbed suffix, `accepted: 4, 2, 1, 3, 4, 2`) + `commit_speculative` rollback
///      -> exact `0.0` on all 16 accepted logit rows, plus matching final `draft_propose` IDs and `draft_logits`.
#[test]
#[ignore = "GB10"]
fn full_session_sparse_and_speculative_matches_serial_one_by_one() -> Result<()> {
    let m = Arc::new(fixture());
    let ids: Vec<u32> = (0..2124).map(|i| ((i * 53 + 11) % 256) as u32).collect();

    let stats = |a: &[f32], b: &[f32]| -> (f32, f32, f32, f64) {
        assert_eq!(a.len(), b.len());
        let mut max_abs = 0.0f32;
        let mut max_mag = 0.0f32;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            assert!(x.is_finite() && y.is_finite(), "non-finite logit: {x} vs {y}");
            max_abs = max_abs.max((x - y).abs());
            max_mag = max_mag.max(x.abs()).max(y.abs());
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        let rel = max_abs / max_mag.max(1.0);
        let cos = if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            1.0
        };
        (max_abs, max_mag, rel, cos)
    };
    let argmax = |v: &[f32]| -> usize {
        v.iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                if x > bv { (i, x) } else { (bi, bv) }
            })
            .0
    };

    // --- Part 1: rows=1 vs rows=4 (both dense_small+attend) ---
    {
        let mut s_one = m.session(128)?;
        let mut s_four = m.session(128)?;
        let mut l_one = Vec::new();
        for &id in &ids[..60] {
            l_one = s_one.append(&[id])?;
        }
        let mut l_four = Vec::new();
        for chunk in ids[..60].chunks(4) {
            l_four = s_four.append(chunk)?;
        }
        let (d14, m14, r14, c14) = stats(&l_one, &l_four);
        eprintln!(
            "Part 1 (0..60, rows=1 vs rows=4, both dense_small+attend): max_abs={d14:.4e} max_mag={m14:.4e} rel={r14:.4e} cos={c14:.8} argmax=({},{})",
            argmax(&l_one),
            argmax(&l_four)
        );
        assert_eq!(d14, 0.0, "Part 1 (rows=1 vs rows=4) diverged: {d14}");
    }

    // --- Part 2: Exact endpoint-logit parity across 0..2104 (crossing pos=2048 sparse boundary) ---
    // Arm A: 263 x 8-token chunks (dense, linear_mxfp8, choose [stride < 131_072], attend_mqa8 [rows=8 >= 8]).
    // Arm B: 1024 + 1016 + 64 (dense_m256, dense_m64, linear_mxfp8_m64, fused MoE multi-tile, choose, attend_mqa8).
    let mut s_ref = m.session(2200)?;
    let mut s_acc = m.session(2200)?;
    let mut l_ref_2040 = Vec::new();
    for chunk in ids[..2040].chunks(8) {
        l_ref_2040 = s_ref.append(chunk)?;
    }
    let l_acc_2040 = s_acc.append(&ids[..2040])?;
    let (d2a, m2a, r2a, c2a) = stats(&l_ref_2040, &l_acc_2040);
    eprintln!(
        "Part 2a (0..2040, chunk=8 vs 1024+1016 dense_m256+MoE): max_abs={d2a:.4e} max_mag={m2a:.4e} rel={r2a:.4e} cos={c2a:.8} argmax=({},{})",
        argmax(&l_ref_2040),
        argmax(&l_acc_2040)
    );

    let mut l_ref_2104 = Vec::new();
    for chunk in ids[2040..2104].chunks(8) {
        l_ref_2104 = s_ref.append(chunk)?;
    }
    let l_acc_2104 = s_acc.append(&ids[2040..2104])?;
    let (d2b, m2b, r2b, c2b) = stats(&l_ref_2104, &l_acc_2104);
    eprintln!(
        "Part 2b (2040..2104 crossing 2048, chunk=8 vs batch=64 sparse choose+m64): max_abs={d2b:.4e} max_mag={m2b:.4e} rel={r2b:.4e} cos={c2b:.8} argmax=({},{})",
        argmax(&l_ref_2104),
        argmax(&l_acc_2104)
    );
    assert_eq!(d2a, 0.0, "Part 2a (0..2040 chunk=8 vs dense_m256) diverged: {d2a}");
    assert_eq!(d2b, 0.0, "Part 2b (2040..2104 sparse crossing chunk=8 vs batch=64) diverged: {d2b}");

    // --- Part 3: Strictly >2048 sparse decode: 1-by-1 serial vs speculative_verify(4) + rollbacks ---
    // Both s_ref and s_acc are now bit-identical at pos=2104 (verified above!).
    let mut serial_rows = Vec::with_capacity(16);
    for &id in &ids[2104..2120] {
        serial_rows.push(s_ref.append(&[id])?);
    }

    let plan: &[usize] = &[4, 2, 1, 3, 4, 2];
    let mut cursor = 2104usize;
    let mut max_spec_diff = 0.0f32;
    let mut spec_argmax_mismatches = 0usize;
    for &accept in plan {
        let primary = ids[cursor];
        let drafts = s_acc.draft_propose(primary, 3)?;
        assert_eq!(drafts.len(), 3);
        let mut batch = Vec::with_capacity(4);
        batch.push(primary);
        for k in 1..4 {
            if k < accept {
                batch.push(ids[cursor + k]);
            } else {
                batch.push((ids[cursor + k] + 17) % 256);
            }
        }
        let verified = s_acc.speculative_verify(&batch)?;
        assert_eq!(verified.len(), 4);
        for k in 0..accept {
            let rel = (cursor + k) - 2104;
            let (d, _, _, _) = stats(&serial_rows[rel], &verified[k]);
            max_spec_diff = max_spec_diff.max(d);
            if argmax(&serial_rows[rel]) != argmax(&verified[k]) {
                spec_argmax_mismatches += 1;
            }
        }
        s_acc.commit_speculative(accept)?;
        cursor += accept;
    }
    assert_eq!(cursor, 2120);
    assert_eq!(s_acc.position(), s_ref.position());

    let probe_seed = 77u32;
    let serial_draft_ids = s_ref.draft_propose(probe_seed, 3)?;
    let accel_draft_ids = s_acc.draft_propose(probe_seed, 3)?;
    let serial_draft_logits = s_ref.draft_logits([11, 22, 33])?;
    let accel_draft_logits = s_acc.draft_logits([11, 22, 33])?;
    let draft_diff = serial_draft_logits
        .iter()
        .zip(&accel_draft_logits)
        .map(|(a, b)| stats(a, b).0)
        .fold(0.0f32, f32::max);
    eprintln!(
        "Part 3 (2104..2120 sparse >2048, 1-by-1 vs 6 spec/rollback rounds): max_spec_diff={max_spec_diff:.6e} argmax_mismatches={spec_argmax_mismatches} post_draft_diff={draft_diff:.6e} draft_ids=({serial_draft_ids:?},{accel_draft_ids:?})"
    );
    assert_eq!(max_spec_diff, 0.0, "Part 3 (spec/rollback >2048) diverged: {max_spec_diff}");
    assert_eq!(spec_argmax_mismatches, 0, "Part 3 argmax mismatches");
    assert_eq!(serial_draft_ids, accel_draft_ids, "post-2120 draft_propose diverged");
    assert_eq!(draft_diff, 0.0, "post-2120 draft_logits diverged: {draft_diff}");
    Ok(())
}
