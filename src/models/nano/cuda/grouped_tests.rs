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
    let cleanup = CudaPoolCleanupGuard::new(&g.0);
    DeviceModel {
        g,
        instance_id: Arc::new(()),
        vectors,
        matrices,
        tokenizer: Arc::new(tokenizer),
        loaded_scope: LoadedScope::Full,
        _cleanup: cleanup,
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
    // 1. dense_m128n128 vs dense on non-tile-aligned rows (131, 257) and non-aligned N (273).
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
        let y_128 = g.buf(rows * n * 4);
        g.run("dense", n.div_ceil(64), rows.div_ceil(16), 256, &[&x, &w, &y_ref], &[k, n, rows]);
        g.run("dense_m128n128", n.div_ceil(128), rows.div_ceil(128), 256, &[&x, &w, &y_128], &[k, n, rows]);
        let r_ref = g.0.read_one(y_ref).unwrap();
        let r_128 = g.0.read_one(y_128).unwrap();
        assert_eq!(r_ref, r_128, "dense_m128n128 diverged for rows={rows} n={n} k={k}");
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
    // 2a. Verify small-batch routed (rows=4 vs rows=1) is 0-ULP bit-exact within the small regime,
    //     and matches rows=67 MMA routed numerically (different FP32 K-reduction order).
    let x4 = g.upload(&x_bytes[0..4 * 768 * 2]);
    let r4 = g.upload(&rbytes[0..4 * 80]);
    let out_4 = g.0.read_one(m.routed(&moe_p, &x4, &r4, 4)).unwrap();
    for tok in [0usize, 1, 2, 3, 15, 16, 18, 31, 63, 64, 66] {
        let x1 = g.upload(&x_bytes[tok * 768 * 2..(tok + 1) * 768 * 2]);
        let r1 = g.upload(&rbytes[tok * 80..(tok + 1) * 80]);
        let out_1 = g.0.read_one(m.routed(&moe_p, &x1, &r1, 1)).unwrap();
        if tok < 4 {
            let slice_4 = &out_4[tok * 10 * 768 * 4..(tok + 1) * 10 * 768 * 4];
            assert_eq!(slice_4, &out_1[..], "routed small-batch rows=4 vs rows=1 diverged at tok={tok}");
        }
        let slice_grp = &out_grp[tok * 10 * 768 * 4..(tok + 1) * 10 * 768 * 4];
        let grp_f: Vec<f32> = slice_grp.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let one_f: Vec<f32> = out_1.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (cos, max_abs) = cosine_and_max_abs(&grp_f, &one_f);
        let max_mag = grp_f.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            cos > 0.99999 && max_abs / max_mag < 5e-3,
            "routed rows=67 MMA vs rows=1 small diverged at tok={tok}: cos={cos} max_abs={max_abs} max_mag={max_mag}"
        );
    }
    // 2b. Preserve exact 0-ULP multi-tile MMA check: rows=67 vs rows=1 via MMA kernels directly.
    {
        let w1 = &m.matrices[&format!("{moe_p}.experts.w1")];
        let w2 = &m.matrices[&format!("{moe_p}.experts.w2")];
        let x1 = g.upload(&x_bytes[66 * 768 * 2..67 * 768 * 2]);
        let r1 = g.upload(&rbytes[66 * 80..67 * 80]);
        let offsets = g.buf(1026 * 4);
        let pairs = g.buf(10 * 4);
        g.run("bucket_routes", 1, 1, 256, &[&r1, &offsets, &pairs], &[1]);
        let (xq, xs) = g.pack(&x1, w1.k, None);
        let mq = g.buf(10 * w1.n);
        let ms = g.buf(10 * w1.n / 32);
        let out_mma1 = g.buf(10 * w2.n * 4);
        g.run("linear_moe_w1_pack", w1.n.div_ceil(64), 10, 256,
              &[&xq, &xs, &w1.w, w1.s.as_ref().unwrap(), &offsets, &pairs, &mq, &ms], &[w1.k, w1.n]);
        g.run("linear_moe_w2", w2.n.div_ceil(64), 10, 256,
              &[&mq, &ms, &w2.w, w2.s.as_ref().unwrap(), &offsets, &pairs, &out_mma1], &[w2.k, w2.n]);
        let mma1_bytes = g.0.read_one(out_mma1).unwrap();
        let slice_66 = &out_grp[66 * 10 * 768 * 4..67 * 10 * 768 * 4];
        assert_eq!(slice_66, &mma1_bytes[..], "linear_moe_w1_pack + linear_moe_w2 MMA diverged at tok=66");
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
        let s_stride = stride.next_multiple_of(8);
        let (scores_hi, scores_lo) = g.split_scores(s, s_stride);
        let ids = g.buf(s * 2048 * 4);
        g.index_scores(&q_code, &qw, &ik_code, &ik_scale, &scores_hi, &scores_lo, start_pos, s_stride, s, 0, 0, stride);
        g.run("choose", 1, s, 256, &[&scores_hi, &scores_lo, &ids], &[start_pos, s_stride]);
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
        g.run("attend", 16, s, 256, &[&wq, &kv, &kv, &ids, &y_ref], &[start_pos, draft, 1, 0, 0]);
        g.run("attend_mqa8", 2, s, 256, &[&wq, &kv, &kv, &ids, &y_mqa], &[start_pos, draft, 1, 0, 0]);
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
            let parts = [(Span { offset: 0, len: 1, pos: s1.pos - 1 + step }, s1.draft_cache_ref())];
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
            let parts = [(Span { offset: 0, len: 1, pos: s2.pos - 1 + step }, s2.draft_cache_ref())];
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


#[test]
#[ignore = "GB10"]
fn shared_prefix_cow_kv_split_sparse_and_batched_index_exact() -> Result<()> {
    let m = Arc::new(fixture());
    let m_other = Arc::new(fixture());

    let make_tokens = |seed: u32, len: usize| -> Vec<u32> {
        (0..len)
            .map(|i| ((i as u32).wrapping_mul(37).wrapping_add(seed)) % 128)
            .collect()
    };

    // 1. Boundary sweep: p = 1 (draft_prefix = 0 / None), p = 9 (short <= 2048),
    //    p = 2048 (target boundary, draft = 2047), p = 2049 (target > 2048, draft = 2048),
    //    and non-page-aligned p = 2051 (neither multiple of 8, 64, nor 1024).
    for &p in &[1usize, 9, 2048, 2049, 2051] {
        let cap = p + 32;
        let prefix_toks = make_tokens(11, p);
        let suf_a1 = make_tokens(73, 5);
        let suf_a2 = make_tokens(97, 9); // exercises attend_mqa8 (s >= 8)
        let suf_b = make_tokens(41, 11);
        let draft_ids = [17u32, 23, 59];

        // Independent unshared reference replays for A1, A2, and B.
        let mut ref_a1 = m.owned_session(cap)?;
        ref_a1.append(&prefix_toks)?;
        let ref_a1_logits = ref_a1.append(&suf_a1)?;
        let ref_a1_dlogits = ref_a1.draft_logits(draft_ids)?;
        let ref_a1_dprop = ref_a1.draft_propose(13, 3)?;

        let mut ref_a2 = m.owned_session(cap)?;
        ref_a2.append(&prefix_toks)?;
        let ref_a2_logits = ref_a2.append(&suf_a2)?;
        let ref_a2_dlogits = ref_a2.draft_logits(draft_ids)?;

        let mut ref_b = m.owned_session(cap)?;
        ref_b.append(&prefix_toks)?;
        let ref_b_logits = ref_b.append(&suf_b)?;
        let ref_b_dlogits = ref_b.draft_logits(draft_ids)?;
        let ref_b_dprop = ref_b.draft_propose(19, 3)?;
        let ref_b_ver = ref_b.speculative_verify(&[19, ref_b_dprop[0], ref_b_dprop[1], ref_b_dprop[2]])?;
        ref_b.commit_speculative(2)?;
        let ref_b_post = ref_b.append(&[5, 7, 9])?;
        let ref_b_post_d = ref_b.draft_logits([3, 4, 5])?;

        // Seed prefix on `orig`, seal it, fork `sess_a` and `sess_b`, then DROP `orig` FIRST!
        let mut orig = m.owned_session(cap)?;
        orig.append(&prefix_toks)?;
        let prefix = orig.seal_prefix()?;
        assert_eq!(prefix.position(), p);
        assert_eq!(prefix.draft_position(), p.saturating_sub(1));
        assert_eq!(orig.shared_prefix_position(), p);

        // Exact byte accounting check (shared token KV vs per-session Product state).
        let exp_shared_kv = 8 * p * 660 + if p > 1 { (p - 1) * 1156 } else { 0 };
        let exp_priv_kv = 8 * (cap - p) * 660 + (cap - (p - 1)) * 1156;
        assert_eq!(prefix.device_bytes(), exp_shared_kv);
        assert_eq!(orig.private_kv_bytes(), exp_priv_kv);
        assert_eq!(orig.product_state_bytes(), 32 * GDP_STATE_BYTES.iter().sum::<usize>());
        assert_eq!(prefix.host_bytes(), 28_416_000);

        // Cross-model adoption must fail cleanly.
        assert!(m_other.owned_session_from_prefix(cap, &prefix).is_err());

        // Adopt onto A (via `adopt_prefix` on empty session) and B (directly via `owned_session_from_prefix`).
        let mut sess_a = m.owned_session(cap)?;
        sess_a.adopt_prefix(&prefix)?;
        let mut sess_b = m.owned_session_from_prefix(cap, &prefix)?;
        assert_eq!(sess_b.private_kv_bytes(), exp_priv_kv);

        // Append on original seeder, then release/drop the original seeder FIRST (Astra 1a87b227).
        let orig_logits = orig.append(&suf_a1)?;
        assert_eq!(orig_logits, ref_a1_logits, "seeder target mismatch at p={p}");
        drop(orig);

        // Now run A (with rewind back to p and re-branch A2!) and B (target + draft + speculative verify/commit).
        let ckpt_p = sess_a.capture_rewind()?;
        assert_eq!(ckpt_p.position(), p);
        let a1_logits = sess_a.append(&suf_a1)?;
        let a1_dlogits = sess_a.draft_logits(draft_ids)?;
        let a1_dprop = sess_a.draft_propose(13, 3)?;
        assert_eq!(a1_logits, ref_a1_logits, "A1 target mismatch at p={p}");
        assert_eq!(a1_dlogits, ref_a1_dlogits, "A1 draft_logits mismatch at p={p}");
        assert_eq!(a1_dprop, ref_a1_dprop, "A1 draft_propose mismatch at p={p}");

        // Rewind A back to exact boundary `p` and branch into A2 (Pisib a9ff93aa).
        sess_a.restore_rewind(&ckpt_p)?;
        assert_eq!(sess_a.position(), p);
        let a2_logits = sess_a.append(&suf_a2)?;
        let a2_dlogits = sess_a.draft_logits(draft_ids)?;
        assert_eq!(a2_logits, ref_a2_logits, "A2 post-rewind target mismatch at p={p}");
        assert_eq!(a2_dlogits, ref_a2_dlogits, "A2 post-rewind draft_logits mismatch at p={p}");

        // Rewinding before shared prefix must be rejected when p > 1.
        if p > 1 {
            let mut tmp = m.owned_session(cap)?;
            tmp.append(&prefix_toks[..p - 1])?;
            let earlier = tmp.capture_rewind()?;
            assert!(sess_a.restore_rewind(&earlier).is_err());
        }

        // B: full target + draft_logits + draft_propose + speculative_verify + commit_speculative(2) + follow-up.
        let b_logits = sess_b.append(&suf_b)?;
        let b_dlogits = sess_b.draft_logits(draft_ids)?;
        let b_dprop = sess_b.draft_propose(19, 3)?;
        let b_ver = sess_b.speculative_verify(&[19, b_dprop[0], b_dprop[1], b_dprop[2]])?;
        sess_b.commit_speculative(2)?;
        let b_post = sess_b.append(&[5, 7, 9])?;
        let b_post_d = sess_b.draft_logits([3, 4, 5])?;
        assert_eq!(b_logits, ref_b_logits, "B target mismatch at p={p}");
        assert_eq!(b_dlogits, ref_b_dlogits, "B draft_logits mismatch at p={p}");
        assert_eq!(b_dprop, ref_b_dprop, "B draft_propose mismatch at p={p}");
        assert_eq!(b_ver, ref_b_ver, "B speculative_verify mismatch at p={p}");
        assert_eq!(b_post, ref_b_post, "B post-commit target mismatch at p={p}");
        assert_eq!(b_post_d, ref_b_post_d, "B post-commit draft_logits mismatch at p={p}");

        // Reset restores unshared full-capacity session cleanly.
        sess_a.reset()?;
        assert_eq!(sess_a.position(), 0);
        assert_eq!(sess_a.shared_prefix_position(), 0);
        assert_eq!(sess_a.private_kv_bytes(), 8 * cap * 660 + cap * 1156);
    }

    // 2. Mixed batched multi-resident forward_grouped + draft_grouped + commit_grouped
    //    with 3 sessions sharing non-aligned p=2051 at staggered private lengths + 1 unshared
    //    session in the middle (tests non-contiguous shared batch gathering + batched prefix
    //    index_scores_tc + nested seal_prefix!).
    {
        let p = 2051usize;
        let cap = p + 64;
        let pref_toks = make_tokens(19, p);
        let unsh_toks = make_tokens(31, p + 7);
        let mut seed = m.owned_session(cap)?;
        seed.append(&pref_toks)?;
        let pref = seed.seal_prefix()?;
        drop(seed);

        let mut s0 = m.owned_session_from_prefix(cap, &pref)?;
        let mut s1 = m.owned_session_from_prefix(cap, &pref)?;
        let mut s2 = m.owned_session_from_prefix(cap, &pref)?;
        let mut su = m.owned_session(cap)?;
        su.append(&unsh_toks)?;

        // Stagger private lengths before batched decode.
        let init0 = make_tokens(101, 2);
        let init1 = make_tokens(103, 9);
        let init2 = make_tokens(107, 17);
        s0.append(&init0)?;
        s1.append(&init1)?;
        s2.append(&init2)?;

        // Independent unshared references.
        let mut r0 = m.owned_session(cap)?;
        r0.append(&pref_toks)?;
        r0.append(&init0)?;
        let mut r1 = m.owned_session(cap)?;
        r1.append(&pref_toks)?;
        r1.append(&init1)?;
        let mut r2 = m.owned_session(cap)?;
        r2.append(&pref_toks)?;
        r2.append(&init2)?;
        let mut ru = m.owned_session(cap)?;
        ru.append(&unsh_toks)?;

        // Interleave [s0, su, s1, s2] so shared sessions are non-contiguous in `parts`!
        let step0 = [11u32, 12, 13, 14];
        let stepu = [21u32, 22, 23, 24];
        let step1 = [31u32, 32, 33, 34];
        let step2 = [41u32, 42, 43, 44];
        let got_ver = DeviceModel::forward_grouped(
            &mut [
                (&mut s0, &step0[..]),
                (&mut su, &stepu[..]),
                (&mut s1, &step1[..]),
                (&mut s2, &step2[..]),
            ],
            true,
        )?;
        let exp_ver = DeviceModel::forward_grouped(
            &mut [
                (&mut r0, &step0[..]),
                (&mut ru, &stepu[..]),
                (&mut r1, &step1[..]),
                (&mut r2, &step2[..]),
            ],
            true,
        )?;
        assert_eq!(got_ver[0], exp_ver[0], "batched shared s0 verify mismatch vs unshared batch");
        assert_eq!(got_ver[1], exp_ver[1], "batched mixed unshared su verify mismatch vs unshared batch");
        assert_eq!(got_ver[2], exp_ver[2], "batched shared s1 verify mismatch vs unshared batch");
        assert_eq!(got_ver[3], exp_ver[3], "batched shared s2 verify mismatch vs unshared batch");

        DeviceModel::commit_grouped(&mut [
            (&mut s0, 2),
            (&mut su, 3),
            (&mut s1, 4),
            (&mut s2, 1),
        ])?;
        DeviceModel::commit_grouped(&mut [
            (&mut r0, 2),
            (&mut ru, 3),
            (&mut r1, 4),
            (&mut r2, 1),
        ])?;

        let got_drafts = DeviceModel::draft_grouped(&mut [
            (&mut s0, 5, 3),
            (&mut su, 6, 3),
            (&mut s1, 7, 3),
            (&mut s2, 8, 3),
        ])?;
        let exp_drafts = DeviceModel::draft_grouped(&mut [
            (&mut r0, 5, 3),
            (&mut ru, 6, 3),
            (&mut r1, 7, 3),
            (&mut r2, 8, 3),
        ])?;
        assert_eq!(got_drafts[0], exp_drafts[0], "batched shared s0 draft mismatch vs unshared batch");
        assert_eq!(got_drafts[1], exp_drafts[1], "batched mixed su draft mismatch vs unshared batch");
        assert_eq!(got_drafts[2], exp_drafts[2], "batched shared s1 draft mismatch vs unshared batch");
        assert_eq!(got_drafts[3], exp_drafts[3], "batched shared s2 draft mismatch vs unshared batch");

        // Nested seal_prefix atop an already-shared session (`s1` at p + 9 + 4 = 2064,
        // OldPrefix::Shared because s0/s2/pref also hold the base prefix).
        let nested_pref = s1.seal_prefix()?;
        assert_eq!(nested_pref.position(), p + 13);
        assert_eq!(
            SharedPrefix::device_bytes_for_position(442_679),
            2_849_080_888
        );
        assert_eq!(
            nested_pref.device_bytes(),
            SharedPrefix::device_bytes_for_position(p + 13)
        );
        let mut s_nested = m.owned_session_from_prefix(cap, &nested_pref)?;
        let tail = [61u32, 62, 63];
        assert_eq!(s_nested.append(&tail)?, r1.append(&tail)?, "nested seal_prefix target mismatch");
        assert_eq!(
            s_nested.draft_logits([1, 2, 3])?,
            r1.draft_logits([1, 2, 3])?,
            "nested seal_prefix draft mismatch"
        );

        // Nested seal_prefix when the session is the SOLE owner of its previous SharedPrefix
        // (`OldPrefix::Unique` layer-by-layer drop path: drop the returned handle before resealing).
        let mut s_uniq = m.owned_session(cap)?;
        let mut r_uniq = m.owned_session(cap)?;
        let base_toks = make_tokens(97, p);
        let step_toks = [71u32, 72, 73, 74];
        let tail_toks = [75u32, 76, 77];
        s_uniq.append(&base_toks)?;
        r_uniq.append(&base_toks)?;
        let first_pref = s_uniq.seal_prefix()?;
        drop(first_pref); // `s_uniq` is now the unique owner (`Arc::strong_count == 1`).
        s_uniq.append(&step_toks)?;
        r_uniq.append(&step_toks)?;
        let second_pref = s_uniq.seal_prefix()?;
        assert_eq!(second_pref.position(), p + step_toks.len());
        let mut s_uniq_adopter = m.owned_session_from_prefix(cap, &second_pref)?;
        let exp_uniq_tail = r_uniq.append(&tail_toks)?;
        assert_eq!(
            s_uniq.append(&tail_toks)?,
            exp_uniq_tail,
            "unique nested seal_prefix seeder target mismatch"
        );
        assert_eq!(
            s_uniq_adopter.append(&tail_toks)?,
            exp_uniq_tail,
            "unique nested seal_prefix adopter target mismatch"
        );
        let exp_uniq_draft = r_uniq.draft_logits([1, 2, 3])?;
        assert_eq!(
            s_uniq.draft_logits([1, 2, 3])?,
            exp_uniq_draft,
            "unique nested seal_prefix seeder draft mismatch"
        );
        assert_eq!(
            s_uniq_adopter.draft_logits([1, 2, 3])?,
            exp_uniq_draft,
            "unique nested seal_prefix adopter draft mismatch"
        );
    }

    // 3. Astra 63d560b9: A retains earlier checkpoint q=2047 before sealing at p=2051;
    //    rewinding across seal is rejected; A.reset() + rebuild at q + different suffix
    //    must leave B's original q..p target and draft q-1 completely intact.
    {
        let q = 2047usize;
        let p = 2051usize;
        let cap = p + 32;
        let pref_toks = make_tokens(29, p);
        let alt_suf = make_tokens(83, 6);
        let b_suf = make_tokens(53, 5);

        let mut ref_b = m.owned_session(cap)?;
        ref_b.append(&pref_toks[..q])?;
        ref_b.append(&pref_toks[q..p])?;
        let exp_b_t = ref_b.append(&b_suf)?;
        let exp_b_d = ref_b.draft_logits([9, 10, 11])?;

        let mut ref_alt = m.owned_session(cap)?;
        ref_alt.append(&pref_toks[..q])?;
        let exp_alt_t = ref_alt.append(&alt_suf)?;

        let mut sess_a = m.owned_session(cap)?;
        sess_a.append(&pref_toks[..q])?;
        let ckpt_q = sess_a.capture_rewind()?;
        sess_a.append(&pref_toks[q..p])?;
        let pref = sess_a.seal_prefix()?;
        let mut sess_b = m.owned_session_from_prefix(cap, &pref)?;

        // Rewind across immutable seal must be rejected.
        assert!(sess_a.restore_rewind(&ckpt_q).is_err());

        // Reset + rebuild A on q + alt_suf, then verify B still matches ref_b bit-exact!
        sess_a.reset()?;
        sess_a.append(&pref_toks[..q])?;
        let got_alt_t = sess_a.append(&alt_suf)?;
        assert_eq!(got_alt_t, exp_alt_t, "A reset+rebuild mismatch");

        let got_b_t = sess_b.append(&b_suf)?;
        let got_b_d = sess_b.draft_logits([9, 10, 11])?;
        assert_eq!(got_b_t, exp_b_t, "B target perturbed after A reset+rebuild");
        assert_eq!(got_b_d, exp_b_d, "B draft perturbed after A reset+rebuild");
    }

    // 4. Pisib beebfb73: heterogeneous draft_grouped [(A, idA, 1), (B, idB, 3)] right at
    //    p = 2048 so B moves from batch offset 1 -> 0 as its draft write crosses 2047 -> 2048.
    {
        let p = 2048usize;
        let cap = p + 32;
        let pref_toks = make_tokens(43, p);
        let mut seed = m.owned_session(cap)?;
        seed.append(&pref_toks)?;
        let pref = seed.seal_prefix()?;
        drop(seed);

        let mut a = m.owned_session_from_prefix(cap, &pref)?;
        let mut b = m.owned_session_from_prefix(cap, &pref)?;
        let mut ra = m.owned_session(cap)?;
        ra.append(&pref_toks)?;
        let mut rb = m.owned_session(cap)?;
        rb.append(&pref_toks)?;

        let exp_a = ra.draft_propose(21, 1)?;
        let exp_b = rb.draft_propose(34, 3)?;
        let got = DeviceModel::draft_grouped(&mut [(&mut a, 21, 1), (&mut b, 34, 3)])?;
        assert_eq!(got[0], exp_a, "heterogeneous draft_grouped A(count=1) at p=2048 mismatch");
        assert_eq!(got[1], exp_b, "heterogeneous draft_grouped B(count=3) at p=2048 mismatch");
    }

    // 5. Pisib 034fec30 / Astra 92e27e53: Arc<()> model identity survives moving the same
    //    DeviceModel to a new address AND rejects a distinct DeviceModel placed at the exact
    //    same stack/slot address via std::mem::replace.
    {
        let mut slot_model = fixture();
        let pref = {
            let mut s = slot_model.session(16)?;
            s.append(&[1, 2, 3, 4])?;
            s.seal_prefix()?
        };
        // Move to a new heap address (Box): must still adopt cleanly!
        let moved_model = Box::new(slot_model);
        let s_moved = moved_model.session_from_prefix(16, &pref)?;
        assert_eq!(s_moved.position(), 4);
        drop(s_moved);
        let mut slot_model = *moved_model;
        // Replace in-place at the exact same address with a fresh DeviceModel: must reject!
        let _old = std::mem::replace(&mut slot_model, fixture());
        assert!(
            slot_model.session_from_prefix(16, &pref).is_err(),
            "in-place replaced DeviceModel at same address must reject old SharedPrefix"
        );
    }

    eprintln!("shared_prefix_cow_kv_split_sparse_and_batched_index_exact: ALL BIT-EXACT GREEN");
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn on_demand_growing_private_kv_1m_window_and_pool_cleanup_exact() -> Result<()> {
    let m = Arc::new(fixture());
    m.memory_cleanup();
    let (base_in_use, base_reserved) = m.memory_usage_bytes()?;

    let cap = CONTEXT; // full 1,048,576-token logical window!
    let init_kv = 8 * INITIAL_PRIVATE_KV_ROWS * 660 + INITIAL_PRIVATE_KV_ROWS * 1156;
    let make_tokens = |seed: u64, n: usize| -> Vec<u32> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((x >> 32) as usize % 64) as u32
            })
            .collect()
    };

    // 1. Open 1M-window session -> 100.56 MiB private KV (not 6.29 GiB).
    let mut s = m.owned_session(cap)?;
    assert_eq!(s.private_kv_bytes(), init_kv);
    let (open_in_use, _) = m.memory_usage_bytes()?;
    assert!(
        open_in_use.saturating_sub(base_in_use) < 256 * 1024 * 1024,
        "1M-window open must allocate <256 MiB on device, got {} MiB",
        open_in_use.saturating_sub(base_in_use) / (1024 * 1024)
    );

    // 2. Astra 0cbd06da Case A: Speculative batch straddling 16,384 private rows where ONLY
    //    the first token commits (commit_speculative(1)), rewind & diverge, while a grouped
    //    peer `s_peer` keeps going without growing!
    let toks_16k = make_tokens(101, INITIAL_PRIVATE_KV_ROWS);
    let ckpt_pos = INITIAL_PRIVATE_KV_ROWS - 16;
    for chunk in toks_16k[..ckpt_pos].chunks(1024) {
        s.append(chunk)?;
    }
    let ckpt_before_straddle = s.capture_rewind()?;
    s.append(&toks_16k[ckpt_pos..INITIAL_PRIVATE_KV_ROWS - 1])?;
    assert_eq!(s.position(), INITIAL_PRIVATE_KV_ROWS - 1);
    assert_eq!(s.private_kv_bytes(), init_kv);

    let mut s_peer = m.owned_session(cap)?;
    let peer_init = make_tokens(404, 12);
    s_peer.append(&peer_init)?;
    assert_eq!(s_peer.private_kv_bytes(), init_kv);

    let straddle_batch = [toks_16k[INITIAL_PRIVATE_KV_ROWS - 1], 11, 12, 13];
    let peer_batch = [21u32, 22];
    // Pre-allocate `r_straddle` at pos=0 so it behaves identically to an eager slab (zero growth/copies)
    // and feed identical chunk boundaries + grouped batch width so bit-exact 0-ULP parity holds.
    let mut r_straddle = m.owned_session(cap)?;
    r_straddle.ensure_private_sparse_rows(INITIAL_PRIVATE_KV_ROWS * 2);
    r_straddle.ensure_private_draft_rows(INITIAL_PRIVATE_KV_ROWS * 2);
    for chunk in toks_16k[..ckpt_pos].chunks(1024) {
        r_straddle.append(chunk)?;
    }
    r_straddle.append(&toks_16k[ckpt_pos..INITIAL_PRIVATE_KV_ROWS - 1])?;
    let mut r_peer = m.owned_session(cap)?;
    r_peer.append(&peer_init)?;

    // Pisib 0ed0ec9a: group-wide argument check must run BEFORE first grow (invalid last member
    // must NOT reallocate the first member!).
    let mut s_invalid = m.owned_session(cap)?;
    assert!(
        DeviceModel::forward_grouped(
            &mut [(&mut s, &straddle_batch), (&mut s_invalid, &[])],
            true,
        )
        .is_err()
    );
    assert_eq!(
        s.private_kv_bytes(),
        init_kv,
        "invalid last member in forward_grouped must not grow first member"
    );
    drop(s_invalid);

    let (before_grow_in_use, before_grow_reserved) = m.memory_usage_bytes()?;
    let got_spec = DeviceModel::forward_grouped(
        &mut [(&mut s, &straddle_batch), (&mut s_peer, &peer_batch)],
        true,
    )?;
    // Capture peak right after growth (before explicit outer cleanup, while per-layer cleanup ran inside grow)
    let (after_grow_in_use, after_grow_reserved) = m.memory_usage_bytes()?;
    let exp_spec = DeviceModel::forward_grouped(
        &mut [(&mut r_straddle, &straddle_batch), (&mut r_peer, &peer_batch)],
        true,
    )?;
    assert_eq!(got_spec[0], exp_spec[0], "straddle speculative verify target mismatch");
    assert_eq!(got_spec[1], exp_spec[1], "grouped non-growing peer verify mismatch");

    // `s` grew Sparse to 32,768 (Draft still 16,384!), while `s_peer` stayed at 16,384!
    let sparse_only_grown_kv =
        8 * (INITIAL_PRIVATE_KV_ROWS * 2) * 660 + INITIAL_PRIVATE_KV_ROWS * 1156;
    assert_eq!(s.private_kv_bytes(), sparse_only_grown_kv);
    assert_eq!(s_peer.private_kv_bytes(), init_kv, "grouped peer must NOT grow");

    // Commit ONLY 1 token on `s` (pos -> 16,384, draft row 16,382 written -> Draft still 16,384!)
    // and 2 tokens on `s_peer`.
    DeviceModel::commit_grouped(&mut [(&mut s, 1), (&mut s_peer, 2)])?;
    r_straddle.commit_speculative(1)?;
    r_peer.commit_speculative(2)?;
    assert_eq!(s.position(), INITIAL_PRIVATE_KV_ROWS);
    assert_eq!(s.private_kv_bytes(), sparse_only_grown_kv);
    assert_eq!(s_peer.private_kv_bytes(), init_kv);

    // Exact draft boundary at pos == 16,384 (writes draft rows 16,383..16,385 -> grows Draft only!)
    assert_eq!(s.draft_propose(7, 3)?, r_straddle.draft_propose(7, 3)?);
    assert_eq!(s.draft_logits([7, 8, 9])?, r_straddle.draft_logits([7, 8, 9])?);
    let grown_kv = 8 * (INITIAL_PRIVATE_KV_ROWS * 2) * 660 + (INITIAL_PRIVATE_KV_ROWS * 2) * 1156;
    assert_eq!(s.private_kv_bytes(), grown_kv);
    drop(r_straddle);

    // Rewind `s` back before the straddle and diverge, while `s_peer` keeps advancing un-grown!
    s.restore_rewind(&ckpt_before_straddle)?;
    let div_toks = make_tokens(505, 24);
    let peer_next = [31u32, 32, 33];
    let mut r_div = m.owned_session(cap)?;
    r_div.ensure_private_sparse_rows(INITIAL_PRIVATE_KV_ROWS * 2);
    r_div.ensure_private_draft_rows(INITIAL_PRIVATE_KV_ROWS * 2);
    for chunk in toks_16k[..ckpt_pos].chunks(1024) {
        r_div.append(chunk)?;
    }
    let got_div = DeviceModel::forward_grouped(
        &mut [(&mut s, &div_toks), (&mut s_peer, &peer_next)],
        false,
    )?;
    let exp_div = DeviceModel::forward_grouped(
        &mut [(&mut r_div, &div_toks), (&mut r_peer, &peer_next)],
        false,
    )?;
    assert_eq!(got_div[0][0], exp_div[0][0], "post-rewind diverged target mismatch");
    assert_eq!(got_div[1][0], exp_div[1][0], "non-growing peer post-commit mismatch");
    assert_eq!(s.draft_logits([1, 2, 3])?, r_div.draft_logits([1, 2, 3])?);
    assert_eq!(s_peer.draft_logits([4, 5, 6])?, r_peer.draft_logits([4, 5, 6])?);
    assert_eq!(s_peer.private_kv_bytes(), init_kv, "peer stayed un-grown throughout");
    drop(r_div);
    drop(r_peer);
    drop(s_peer);
    m.memory_cleanup();

    // 3. Seal `s` at pos = 16,392 -> private tail shrinks back to 16,384 (100.56 MiB)!
    //    Fork 2 more 1M-window sessions -> 3 full 1M-window sessions coexist in < 600 MiB!
    let pref = s.seal_prefix()?;
    assert_eq!(pref.position(), ckpt_pos + div_toks.len());
    assert_eq!(s.private_kv_bytes(), init_kv);
    let s2 = m.owned_session_from_prefix(cap, &pref)?;
    let s3 = m.owned_session_from_prefix(cap, &pref)?;
    assert_eq!(s2.private_kv_bytes(), init_kv);
    assert_eq!(s3.private_kv_bytes(), init_kv);
    m.memory_cleanup();
    let (three_in_use, three_reserved) = m.memory_usage_bytes()?;
    let delta_in_use = three_in_use.saturating_sub(base_in_use);
    let delta_reserved = three_reserved.saturating_sub(base_reserved);
    // Theoretical per-layer old+new overlap at 16K->32K is 1 Sparse layer = 16K*660 + 32K*660 = 30.9 MiB.
    let derived_eager_kv_gdp_mib =
        (3usize * (6_436 * cap + 32 * GDP_STATE_BYTES.iter().sum::<usize>())) as f64
            / (1024.0 * 1024.0);
    eprintln!(
        "on-demand 1M KV: grow_delta in_use={:.1}->{:.1} MiB reserved={:.1}->{:.1} MiB | 3x 1M-window shared (p={}) above weights: in_use={:.1} MiB reserved={:.1} MiB (derived eager logical KV+Product={:.1} MiB)",
        before_grow_in_use.saturating_sub(base_in_use) as f64 / (1024.0 * 1024.0),
        after_grow_in_use.saturating_sub(base_in_use) as f64 / (1024.0 * 1024.0),
        before_grow_reserved.saturating_sub(base_reserved) as f64 / (1024.0 * 1024.0),
        after_grow_reserved.saturating_sub(base_reserved) as f64 / (1024.0 * 1024.0),
        pref.position(),
        delta_in_use as f64 / (1024.0 * 1024.0),
        delta_reserved as f64 / (1024.0 * 1024.0),
        derived_eager_kv_gdp_mib,
    );
    assert!(
        delta_in_use < 600 * 1024 * 1024,
        "3x 1M-window shared sessions must use <600 MiB above weights, got {} MiB",
        delta_in_use / (1024 * 1024)
    );
    drop(s2);
    drop(s3);

    // 4. Astra 0cbd06da Case B: Non-power-of-two remaining suffix after sealing
    //    (cap - p = 16,385 -> Sparse max = 16,385, Draft max = cap - (p - 1) = 16,386)!
    let p_npt = 2051usize;
    let cap_npt = p_npt + INITIAL_PRIVATE_KV_ROWS + 1; // cap - p = 16,385!
    let mut s_npt = m.owned_session(cap_npt)?;
    let npt_base = make_tokens(606, p_npt);
    let npt_tail = make_tokens(707, INITIAL_PRIVATE_KV_ROWS + 1);
    s_npt.append(&npt_base)?;
    let pref_npt = s_npt.seal_prefix()?;
    assert_eq!(s_npt.private_kv_bytes(), init_kv);
    let mut s_npt_b = m.owned_session_from_prefix(cap_npt, &pref_npt)?;
    assert_eq!(s_npt_b.private_kv_bytes(), init_kv);
    let got_npt = s_npt_b.append(&npt_tail)?;
    // Must clamp strictly to (16,385 Sparse, 16,386 Draft) — NOT 32,768!
    let exp_npt_kv =
        8 * (INITIAL_PRIVATE_KV_ROWS + 1) * 660 + (INITIAL_PRIVATE_KV_ROWS + 2) * 1156;
    assert_eq!(
        s_npt_b.private_kv_bytes(),
        exp_npt_kv,
        "non-power-of-two remaining suffix must clamp to (cap-p, cap-p+1)"
    );
    let mut r_npt = m.owned_session(cap_npt)?;
    r_npt.ensure_private_sparse_rows(cap_npt);
    r_npt.ensure_private_draft_rows(cap_npt);
    r_npt.append(&npt_base)?;
    assert_eq!(got_npt, r_npt.append(&npt_tail)?, "non-power-of-two suffix target mismatch");
    drop(s_npt);
    drop(s_npt_b);
    drop(r_npt);
    drop(pref_npt);

    // 5. Astra 0cbd06da Case C: Single append jumping over TWO growth thresholds
    //    (16,384 -> 65,536 in ONE hop in `forward_observed`) + reset shrink-back!
    assert_eq!(next_priv_rows(INITIAL_PRIVATE_KV_ROWS, 33_000, cap), 65_536);
    let mut s_jump = m.owned_session(cap)?;
    let jump_toks = make_tokens(808, INITIAL_PRIVATE_KV_ROWS * 2 + 16); // 32,784 > 32,768!
    let got_jump = s_jump.append(&jump_toks)?;
    let jump_kv = 8 * (INITIAL_PRIVATE_KV_ROWS * 4) * 660 + (INITIAL_PRIVATE_KV_ROWS * 4) * 1156;
    assert_eq!(
        s_jump.private_kv_bytes(),
        jump_kv,
        "single append jumping over 16K & 32K thresholds must grow directly to 64K"
    );
    let mut r_jump = m.owned_session(cap)?;
    r_jump.ensure_private_sparse_rows(INITIAL_PRIVATE_KV_ROWS * 4);
    r_jump.ensure_private_draft_rows(INITIAL_PRIVATE_KV_ROWS * 4);
    let exp_jump = r_jump.append(&jump_toks)?;
    assert_eq!(got_jump, exp_jump, "double-threshold single-append target mismatch");
    assert_eq!(s_jump.draft_logits([3, 4, 5])?, r_jump.draft_logits([3, 4, 5])?);

    // Reset shrinks 64K -> 16K and releases pool pages.
    s_jump.reset()?;
    assert_eq!(s_jump.position(), 0);
    assert_eq!(s_jump.private_kv_bytes(), init_kv);
    drop(s_jump);
    drop(r_jump);

    // 6. Pisib 0ed0ec9a: p=1 sealed (`draft_prefix_len == 0`) vs unsealed p=0, BOTH with
    //    16,382 private target tokens, then draft 3 before verify!
    //    - At p=1 (`pos=16,383`): draft writes private rows [16,382, 16,383, 16,384] -> MUST grow Draft!
    //    - At p=0 (`pos=16,382`): draft writes private rows [16,381, 16,382, 16,383] -> STILL FITS!
    //    Also verify invalid-last-member in draft_grouped does NOT grow the first member.
    {
        let t_p1_base = make_tokens(909, 1);
        let t_priv = make_tokens(910, INITIAL_PRIVATE_KV_ROWS - 2); // 16,382 tokens

        let mut s_p1 = m.owned_session(cap)?;
        s_p1.append(&t_p1_base)?;
        let pref_1 = s_p1.seal_prefix()?;
        assert_eq!(pref_1.position(), 1);
        assert_eq!(pref_1.draft_position(), 0);
        for chunk in t_priv.chunks(1024) {
            s_p1.append(chunk)?;
        }
        assert_eq!(s_p1.position(), INITIAL_PRIVATE_KV_ROWS - 1);
        assert_eq!(s_p1.private_kv_bytes(), init_kv);

        // Invalid last member in draft_grouped must NOT grow s_p1!
        let mut s_bad_draft = m.owned_session(cap)?;
        assert!(
            DeviceModel::draft_grouped(&mut [(&mut s_p1, 5, 3), (&mut s_bad_draft, 5, 1)]).is_err()
        );
        assert_eq!(
            s_p1.private_kv_bytes(),
            init_kv,
            "invalid last member in draft_grouped must not grow first member"
        );
        drop(s_bad_draft);

        let mut r_p1 = m.owned_session(cap)?;
        r_p1.ensure_private_sparse_rows(INITIAL_PRIVATE_KV_ROWS * 2);
        r_p1.ensure_private_draft_rows(INITIAL_PRIVATE_KV_ROWS * 2);
        r_p1.append(&t_p1_base)?;
        for chunk in t_priv.chunks(1024) {
            r_p1.append(chunk)?;
        }
        let d_p1 = s_p1.draft_propose(5, 3)?;
        assert_eq!(d_p1, r_p1.draft_propose(5, 3)?, "p=1 draft_propose at 16,382 priv mismatch");
        let exp_draft_only_grown =
            8 * INITIAL_PRIVATE_KV_ROWS * 660 + (INITIAL_PRIVATE_KV_ROWS * 2) * 1156;
        assert_eq!(
            s_p1.private_kv_bytes(),
            exp_draft_only_grown,
            "p=1 at 16,382 private tokens must grow Draft to 32,768 while Sparse stays 16,384"
        );

        let mut s_p0 = m.owned_session(cap)?;
        let mut r_p0 = m.owned_session(cap)?;
        r_p0.ensure_private_sparse_rows(INITIAL_PRIVATE_KV_ROWS * 2);
        r_p0.ensure_private_draft_rows(INITIAL_PRIVATE_KV_ROWS * 2);
        for chunk in t_priv.chunks(1024) {
            s_p0.append(chunk)?;
            r_p0.append(chunk)?;
        }
        assert_eq!(s_p0.position(), INITIAL_PRIVATE_KV_ROWS - 2);
        let d_p0 = s_p0.draft_propose(5, 3)?;
        assert_eq!(d_p0, r_p0.draft_propose(5, 3)?, "p=0 draft_propose at 16,382 priv mismatch");
        assert_eq!(
            s_p0.private_kv_bytes(),
            init_kv,
            "p=0 at 16,382 private tokens must STILL FIT without growing Draft"
        );

        // Pisib ee83b0d6: exercise vision.rs direct ImageGridSlice forward_chunk path straddling 16,384
        // (pos=16,383 + 2 image tokens [feature, IMG_END] -> 16,385 in one call).
        s_p0.append(&[42])?; // pos -> 16,383
        assert_eq!(s_p0.position(), INITIAL_PRIVATE_KV_ROWS - 1);
        assert_eq!(s_p0.private_kv_bytes(), init_kv);
        let fake_features = m.g.upload(&vec![0u8; 6144]); // 1 merged 2x2 patch (3072 BF16)
        Session::forward_chunk(
            &mut [(&mut s_p0, &[10, 13])],
            false,
            cap,
            Some(ImageGridSlice {
                features: &fake_features,
                start_tok: 0,
                cols: 1,
                rows: 1,
            }),
            &mut |_, _, _| {},
        )?;
        assert_eq!(s_p0.position(), INITIAL_PRIVATE_KV_ROWS + 1);
        assert_eq!(
            s_p0.private_kv_bytes(),
            sparse_only_grown_kv,
            "ImageGridSlice crossing 16,384 -> 16,385 via direct forward_chunk must grow Sparse cleanly"
        );
    }
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn bench_shared_prefix_sparse_442k_gb10() {
    use std::time::Instant;
    let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
    let sync_buf = g.buf(4);
    let sync = |b: &Handle| {
        let _ = g.0.read_one(b.clone()).unwrap();
    };
    let mut state = 0x5A17_94A3_C0DE_1234u64;
    let mut next_u32 = || -> u32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    let bf = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();

    // Realistic Stars 2.2M-char wake geometry (non-page-aligned prefix_len = 442,679)
    // plus staggered private suffixes [18_433, 14_337, 9_217, 4_097], s = 4 verify rows/resident.
    let prefix_len = 442_679usize;
    let priv_lens = [18_433usize, 14_337, 9_217, 4_097];
    let s = 4usize;
    let max_n = 4usize;
    let max_stride = (prefix_len + priv_lens[0] + s).next_multiple_of(4);

    // Build high-entropy shared prefix cache [0..prefix_len)
    let mut pref_ik_b = vec![0u8; prefix_len * 128];
    let mut pref_is_b = vec![0u8; prefix_len * 4];
    let mut pref_kv_b = vec![0u8; prefix_len * 528];
    for pos in 0..prefix_len {
        for j in 0..32 {
            let v = next_u32().to_le_bytes();
            let base = pos * 128 + j * 4;
            for k in 0..4 {
                let raw = v[k];
                let e = (raw >> 3) & 0x0f;
                let clamped = if e >= 12 { (raw & 0x87) | (10 << 3) } else { raw };
                pref_ik_b[base + k] = clamped;
            }
        }
        let sc = 0.25f32 + ((next_u32() & 0xff) as f32) * (1.5 / 255.0);
        pref_is_b[pos * 4..pos * 4 + 4].copy_from_slice(&sc.to_le_bytes());
        // Populate scale floats in target Group kv slots so attend is finite & distinct
        for grp in 0..4 {
            let off = pos * 528 + grp * 132 + 128;
            pref_kv_b[off..off + 4].copy_from_slice(&0.5f32.to_le_bytes());
        }
    }
    let pref_ik = g.upload(&pref_ik_b);
    let pref_is = g.upload(&pref_is_b);
    let pref_kv = g.upload(&pref_kv_b);

    // Build per-resident private suffixes and unshared full copies for bit-exact parity + A/B timing.
    let mut priv_caches = Vec::new();
    let mut full_caches = Vec::new();
    for &pl in &priv_lens {
        let priv_rows = pl + s;
        let mut pik = vec![0u8; priv_rows * 128];
        let mut pis = vec![0u8; priv_rows * 4];
        let mut pkv = vec![0u8; priv_rows * 528];
        for r in 0..priv_rows {
            for j in 0..32 {
                let v = next_u32().to_le_bytes();
                for k in 0..4 {
                    let raw = v[k];
                    let e = (raw >> 3) & 0x0f;
                    pik[r * 128 + j * 4 + k] = if e >= 12 { (raw & 0x87) | (10 << 3) } else { raw };
                }
            }
            let sc = 0.25f32 + ((next_u32() & 0xff) as f32) * (1.5 / 255.0);
            pis[r * 4..r * 4 + 4].copy_from_slice(&sc.to_le_bytes());
            for grp in 0..4 {
                let off = r * 528 + grp * 132 + 128;
                pkv[off..off + 4].copy_from_slice(&0.5f32.to_le_bytes());
            }
        }
        let h_pik = g.upload(&pik);
        let h_pis = g.upload(&pis);
        let h_pkv = g.upload(&pkv);

        // Full unshared contiguous copy for exact A/B comparison
        let tot = prefix_len + priv_rows;
        let h_fik = g.persistent(tot * 128);
        let h_fis = g.persistent(tot * 4);
        let h_fkv = g.persistent(tot * 528);
        g.copy_bytes_range(&pref_ik, 0, &h_fik, 0, prefix_len * 128);
        g.copy_bytes_range(&h_pik, 0, &h_fik, prefix_len * 128, priv_rows * 128);
        g.copy_bytes_range(&pref_is, 0, &h_fis, 0, prefix_len * 4);
        g.copy_bytes_range(&h_pis, 0, &h_fis, prefix_len * 4, priv_rows * 4);
        g.copy_bytes_range(&pref_kv, 0, &h_fkv, 0, prefix_len * 528);
        g.copy_bytes_range(&h_pkv, 0, &h_fkv, prefix_len * 528, priv_rows * 528);

        priv_caches.push((h_pik, h_pis, h_pkv, priv_rows));
        full_caches.push((h_fik, h_fis, h_fkv, tot));
    }

    // Build queries for all 4 residents x s=4 rows
    let total_rows = max_n * s;
    let mut iq_b = Vec::with_capacity(total_rows * 4 * 128 * 2);
    let mut wp_b = Vec::with_capacity(total_rows * 4 * 2);
    let mut wq_b = Vec::with_capacity(total_rows * 16 * 256 * 2);
    for _ in 0..total_rows * 4 * 128 {
        let v = ((next_u32() as i32) as f32) / (i32::MAX as f32);
        iq_b.extend_from_slice(&bf(v));
    }
    for _ in 0..total_rows * 4 {
        let v = 0.25 + ((next_u32() & 0xff) as f32) / 255.0;
        wp_b.extend_from_slice(&bf(v));
    }
    for _ in 0..total_rows * 16 * 256 {
        let v = ((next_u32() as i32) as f32) / (i32::MAX as f32) * 0.25;
        wq_b.extend_from_slice(&bf(v));
    }
    let iq = g.upload(&iq_b);
    let wp = g.upload(&wp_b);
    let wq = g.upload(&wq_b);
    let q_code = g.buf(total_rows * 512);
    let qw = g.buf(total_rows * 16);
    g.run("pack_index_q", (total_rows * 4).div_ceil(8), 1, 256, &[&iq, &wp, &q_code, &qw], &[total_rows * 4]);
    sync(&sync_buf);

    let (scores_hi_buf, scores_lo_buf) = g.split_scores(total_rows, max_stride.next_multiple_of(8));
    let y_unsh = g.buf(total_rows * 8192);
    let y_sh = g.buf(total_rows * 8192);
    let ids_bufs: Vec<Handle> = (0..max_n).map(|_| g.buf(s * 2048 * 4)).collect();

    eprintln!("\n=== NANO SHARED-PREFIX SPARSE BENCH (prefix={prefix_len}, priv={priv_lens:?}, s={s}) ===");
    for &n in &[1usize, 2, 4] {
        let batch_rows = n * s;
        let batch_stride = (prefix_len + priv_lens[0] + s).next_multiple_of(8);
        let run_unshared = |out_y: &Handle| {
            for r in 0..n {
                let (ref fik, ref fis, ref fkv, tot) = full_caches[r];
                let start_pos = tot - s;
                let tot_s = tot.next_multiple_of(8);
                let sp = Span { offset: r * s, len: s, pos: start_pos };
                let qc = sp.view(&q_code, 512);
                let qw_r = sp.view(&qw, 16);
                let wq_r = sp.view(&wq, 8192);
                let y_r = sp.view(out_y, 8192);
                let hi_r = scores_hi_buf.clone().offset_end(scores_hi_buf.size_in_used() - (s * tot_s * 2) as u64);
                let lo_r = scores_lo_buf.clone().offset_end(scores_lo_buf.size_in_used() - (s * tot_s * 2) as u64);
                g.index_scores(&qc, &qw_r, fik, fis, &hi_r, &lo_r, start_pos, tot_s, s, 0, 0, tot);
                g.choose(&hi_r, &lo_r, &ids_bufs[r], start_pos, tot_s, s);
                g.run("attend", 16, s, 256, &[&wq_r, fkv, fkv, &ids_bufs[r], &y_r], &[start_pos, 0, 1, 0, 0]);
            }
        };
        let run_shared = |out_y: &Handle| {
            let b_bytes = batch_rows * batch_stride * 2;
            let b_hi = scores_hi_buf.clone().offset_end(scores_hi_buf.size_in_used() - b_bytes as u64);
            let b_lo = scores_lo_buf.clone().offset_end(scores_lo_buf.size_in_used() - b_bytes as u64);
            let sp_all = Span { offset: 0, len: batch_rows, pos: 0 };
            g.index_scores(&sp_all.view(&q_code, 512), &sp_all.view(&qw, 16), &pref_ik, &pref_is, &b_hi, &b_lo, prefix_len, batch_stride, batch_rows, 0, 0, prefix_len);
            let row_pitch = batch_stride * 2;
            for r in 0..n {
                let (ref pik, ref pis, ref pkv, priv_rows) = priv_caches[r];
                let start_pos = prefix_len + priv_rows - s;
                let sp = Span { offset: r * s, len: s, pos: start_pos };
                let qc = sp.view(&q_code, 512);
                let qw_r = sp.view(&qw, 16);
                let wq_r = sp.view(&wq, 8192);
                let y_r = sp.view(out_y, 8192);
                let hi_r = b_hi.clone().offset_start((r * s * row_pitch) as u64).offset_end(b_hi.size_in_used() - (((r + 1) * s) * row_pitch) as u64);
                let lo_r = b_lo.clone().offset_start((r * s * row_pitch) as u64).offset_end(b_lo.size_in_used() - (((r + 1) * s) * row_pitch) as u64);
                g.index_scores(&qc, &qw_r, pik, pis, &hi_r, &lo_r, start_pos, batch_stride, s, 0, prefix_len, priv_rows);
                g.choose(&hi_r, &lo_r, &ids_bufs[r], start_pos, batch_stride, s);
                g.run("attend", 16, s, 256, &[&wq_r, &pref_kv, pkv, &ids_bufs[r], &y_r], &[start_pos, 0, 1, 0, prefix_len]);
            }
        };

        run_unshared(&y_unsh);
        run_shared(&y_sh);
        sync(&sync_buf);
        let bu = g.0.read_one(Span { offset: 0, len: batch_rows, pos: 0 }.view(&y_unsh, 8192)).unwrap();
        let bs = g.0.read_one(Span { offset: 0, len: batch_rows, pos: 0 }.view(&y_sh, 8192)).unwrap();
        assert_eq!(bu, bs, "BIT-EXACT mismatch at N={n}");

        let iters = 8usize;
        run_unshared(&y_unsh);
        sync(&sync_buf);
        let t0 = Instant::now();
        for _ in 0..iters { run_unshared(&y_unsh); }
        sync(&sync_buf);
        let unsh_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        run_shared(&y_sh);
        sync(&sync_buf);
        let t1 = Instant::now();
        for _ in 0..iters { run_shared(&y_sh); }
        sync(&sync_buf);
        let sh_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t2 = Instant::now();
        for _ in 0..iters {
            for r in 0..n {
                let (ref fik, ref fis, _, tot) = full_caches[r];
                let start_pos = tot - s;
                let tot_s = tot.next_multiple_of(8);
                let sp = Span { offset: r * s, len: s, pos: start_pos };
                let hi_r = scores_hi_buf.clone().offset_end(scores_hi_buf.size_in_used() - (s * tot_s * 2) as u64);
                let lo_r = scores_lo_buf.clone().offset_end(scores_lo_buf.size_in_used() - (s * tot_s * 2) as u64);
                g.index_scores(&sp.view(&q_code, 512), &sp.view(&qw, 16), fik, fis, &hi_r, &lo_r, start_pos, tot_s, s, 0, 0, tot);
            }
        }
        sync(&sync_buf);
        let idx_unsh_ms = t2.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t3 = Instant::now();
        for _ in 0..iters {
            let b_bytes = batch_rows * batch_stride * 2;
            let b_hi = scores_hi_buf.clone().offset_end(scores_hi_buf.size_in_used() - b_bytes as u64);
            let b_lo = scores_lo_buf.clone().offset_end(scores_lo_buf.size_in_used() - b_bytes as u64);
            let sp_all = Span { offset: 0, len: batch_rows, pos: 0 };
            g.index_scores(&sp_all.view(&q_code, 512), &sp_all.view(&qw, 16), &pref_ik, &pref_is, &b_hi, &b_lo, prefix_len, batch_stride, batch_rows, 0, 0, prefix_len);
            let row_pitch = batch_stride * 2;
            for r in 0..n {
                let (ref pik, ref pis, _, priv_rows) = priv_caches[r];
                let start_pos = prefix_len + priv_rows - s;
                let sp = Span { offset: r * s, len: s, pos: start_pos };
                let hi_r = b_hi.clone().offset_start((r * s * row_pitch) as u64).offset_end(b_hi.size_in_used() - (((r + 1) * s) * row_pitch) as u64);
                let lo_r = b_lo.clone().offset_start((r * s * row_pitch) as u64).offset_end(b_lo.size_in_used() - (((r + 1) * s) * row_pitch) as u64);
                g.index_scores(&sp.view(&q_code, 512), &sp.view(&qw, 16), pik, pis, &hi_r, &lo_r, start_pos, batch_stride, s, 0, prefix_len, priv_rows);
            }
        }
        sync(&sync_buf);
        let idx_sh_ms = t3.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let saved_gib = ((n - 1) as f64) * ((8 * prefix_len * 660 + (prefix_len - 1) * 1156) as f64) / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "  N={n} | index_tc: {idx_unsh_ms:.3} -> {idx_sh_ms:.3} ms/L ({:.2}x, x8: {:.2} -> {:.2} ms) | full_sparse: {unsh_ms:.3} -> {sh_ms:.3} ms/L ({:.2}x, x8: {:.2} -> {:.2} ms) | KV_saved={saved_gib:.2} GiB | BIT-EXACT=OK",
            idx_unsh_ms / idx_sh_ms,
            idx_unsh_ms * 8.0,
            idx_sh_ms * 8.0,
            unsh_ms / sh_ms,
            unsh_ms * 8.0,
            sh_ms * 8.0,
        );
    }
}

fn fixture_with_vision() -> DeviceModel {
    let mut m = fixture();
    let weights = m.vectors["tok_embeddings.weight"].clone();
    let ones = m.vectors["layers.0.attention_norm.weight"].clone();
    let shapes = expected_shapes();
    for (name, (_, dims)) in &shapes {
        if !(name.contains("vision") || name.contains("projector") || name.contains("merger")) {
            continue;
        }
        if name == "vision_encoder.patch_conv.weight" {
            assert!(2048 * 588 * 2 <= weights.size() as usize);
            m.vectors.insert(name.clone(), weights.clone());
        } else if let [n, k] = dims[..] {
            let key = name.strip_suffix(".weight").unwrap();
            let (n, k) = (n as usize, k as usize);
            assert!(n * k * 2 <= weights.size() as usize, "{name}");
            m.matrices.insert(
                key.to_owned(),
                Matrix {
                    w: weights.clone(),
                    s: None,
                    n,
                    k,
                },
            );
        } else {
            let h = if name.contains("norm") { &ones } else { &weights };
            assert!(dims.iter().product::<u64>() * 2 <= h.size(), "{name}");
            m.vectors.insert(name.clone(), h.clone());
        }
    }
    m
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f32_to_bf16_rn(v: f32) -> u16 {
    let u = v.to_bits();
    let lsb = (u >> 16) & 1;
    let rounding = 0x7fff + lsb;
    ((u.wrapping_add(rounding)) >> 16) as u16
}

fn make_bf16_vec(seed: u32, len: usize, scale: f32) -> Vec<u16> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let u = ((x as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
            f32_to_bf16_rn(u * scale)
        })
        .collect()
}

fn vision_attn_cpu_ref(q: &[u16], k: &[u16], v: &[u16], n: usize) -> Vec<f32> {
    let scale = 1.0f32 / (128.0f32).sqrt();
    let mut out = vec![0.0f32; n * 2048];
    for head in 0..16 {
        let h_off = head * 128;
        for qi in 0..n {
            let q_base = qi * 2048 + h_off;
            let mut scores = vec![0.0f32; n];
            let mut mx = f32::NEG_INFINITY;
            for ki in 0..n {
                let k_base = ki * 2048 + h_off;
                let mut dot = 0.0f32;
                for d in 0..128 {
                    dot += bf16_to_f32(q[q_base + d]) * bf16_to_f32(k[k_base + d]);
                }
                let s = dot * scale;
                scores[ki] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut den = 0.0f32;
            let mut acc = [0.0f32; 128];
            for ki in 0..n {
                let w = (scores[ki] - mx).exp();
                den += w;
                let v_base = ki * 2048 + h_off;
                for d in 0..128 {
                    acc[d] += w * bf16_to_f32(v[v_base + d]);
                }
            }
            for d in 0..128 {
                out[q_base + d] = acc[d] / den;
            }
        }
    }
    out
}

fn cosine_and_max_abs(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite value: {x} vs {y}");
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-30), max_abs)
}

fn append_image_row_by_row_ref<M: Deref<Target = DeviceModel>>(
    s: &mut Session<M>,
    features: &Handle,
    cols: usize,
    rows: usize,
) -> Result<Vec<f32>> {
    let score_cap = s.capacity;
    let dummy_row = vec![10u32; cols];
    for row in 0..rows {
        Session::forward_chunk(
            &mut [(s, &dummy_row)],
            false,
            score_cap,
            Some(ImageGridSlice {
                features,
                start_tok: row * (cols + 1),
                cols,
                rows,
            }),
            &mut |_, _, _| {},
        )?;
        let marker = if row + 1 == rows { 13 } else { 12 };
        Session::forward_chunk(&mut [(s, &[marker])], false, score_cap, None, &mut |_, _, _| {})?;
    }
    s.model.logits(s.last.as_ref().unwrap())
}

#[test]
#[ignore = "GB10"]
fn nano_vision_attn_and_chunked_append_image_exact() -> Result<()> {
    let m = Arc::new(fixture_with_vision());
    let g = &m.g;

    // 1. Tiled m16n8k16 FlashAttention-2 vision_attn vs independent CPU FP32 reference:
    //    n = 4 (sub-tile), 17 (odd < 64), 67 (crosses 64-block boundary), 256 (multi-block),
    //    plus sharp-softmax high-magnitude stress (|dot| ~ 20..40).
    for (label, n, qk_scale) in [
        ("n4_small", 4usize, 0.8f32),
        ("n17_odd", 17, 0.8),
        ("n67_cross64", 67, 0.8),
        ("n256_multi", 256, 0.8),
        ("n67_sharp_softmax", 67, 3.0),
    ] {
        let q_u16 = make_bf16_vec(100 + n as u32, n * 2048, qk_scale);
        let k_u16 = make_bf16_vec(200 + n as u32, n * 2048, qk_scale);
        let v_u16 = make_bf16_vec(300 + n as u32, n * 2048, 1.0);
        let q_h = g.upload(&q_u16.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        let k_h = g.upload(&k_u16.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        let v_h = g.upload(&v_u16.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        let out_h = g.buf(n * 2048 * 2);
        g.run("vision_attn", n.div_ceil(64), 16, 128, &[&q_h, &k_h, &v_h, &out_h], &[n]);
        let raw = g.0.read_one(out_h).unwrap();
        let got: Vec<f32> = raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let expected = vision_attn_cpu_ref(&q_u16, &k_u16, &v_u16, n);
        let (cos, max_abs) = cosine_and_max_abs(&got, &expected);
        eprintln!("vision_attn {label}: cos={cos:.6} max_abs={max_abs:.6}");
        assert!(
            cos > 0.9999 && max_abs < 0.025,
            "vision_attn {label} mismatch: cos={cos} max_abs={max_abs}"
        );
    }

    // 2. Direct 0-ULP bit-exact check of image_grid_rows on BOTH x (all 3 streams) AND emb
    //    across Astra (7e23789f) & Pisib (67fcc832) 1024-offset boundary trio + 48x82/48x84!
    let tok_emb_raw = g.0.read_one(m.vectors["tok_embeddings.weight"].clone()).unwrap();
    let tok_emb_12 = &tok_emb_raw[12 * 6144..13 * 6144];
    let tok_emb_13 = &tok_emb_raw[13 * 6144..14 * 6144];
    for (label, w, h) in [
        ("80x50_end_alone_at_1024", 80usize, 50usize),
        ("80x52_break_at_1024", 80, 52),
        ("62x66_break_1023_feat_1024", 62, 66),
        ("48x82_end_alone_at_1024", 48, 82),
        ("48x84_break_at_1024", 48, 84),
    ] {
        let cols = w / 2;
        let rows = h / 2;
        let total = rows * (cols + 1);
        let num_feat = rows * cols;
        // Distinct byte pattern per feature row so any off-by-one fails loudly.
        let mut feat_bytes = vec![0u8; num_feat * 6144];
        for fi in 0..num_feat {
            let tag = ((fi as u16).wrapping_mul(37).wrapping_add(1)) | 0x3c00;
            let b = tag.to_le_bytes();
            let row_slice = &mut feat_bytes[fi * 6144..(fi + 1) * 6144];
            for c in row_slice.chunks_exact_mut(2) {
                c[0] = b[0];
                c[1] = b[1];
            }
            // Stamp exact feature index into first 4 bytes
            row_slice[0..4].copy_from_slice(&(fi as u32).to_le_bytes());
        }
        let feat_h = g.upload(&feat_bytes);
        let mut off = 0;
        while off < total {
            let chunk = (total - off).min(PREFILL_BATCH);
            let x_h = g.buf(chunk * 3 * 6144);
            let emb_h = g.buf(chunk * 6144);
            g.run(
                "image_grid_rows",
                36,
                chunk,
                256,
                &[&feat_h, &m.vectors["tok_embeddings.weight"], &x_h, &emb_h],
                &[off, cols, rows],
            );
            let x_bytes = g.0.read_one(x_h).unwrap();
            let emb_bytes = g.0.read_one(emb_h).unwrap();
            for r in 0..chunk {
                let t = off + r;
                let gr = t / (cols + 1);
                let gc = t % (cols + 1);
                let exp: &[u8] = if gc < cols {
                    let fi = gr * cols + gc;
                    &feat_bytes[fi * 6144..(fi + 1) * 6144]
                } else if gr + 1 == rows {
                    tok_emb_13
                } else {
                    tok_emb_12
                };
                assert_eq!(
                    &emb_bytes[r * 6144..(r + 1) * 6144],
                    exp,
                    "{label} emb mismatch at t={t} (gr={gr}, gc={gc})"
                );
                for stream in 0..3 {
                    let xs = r * 3 * 6144 + stream * 6144;
                    assert_eq!(
                        &x_bytes[xs..xs + 6144],
                        exp,
                        "{label} x stream={stream} mismatch at t={t} (gr={gr}, gc={gc})"
                    );
                }
            }
            off += chunk;
        }
        eprintln!("image_grid_rows {label}: total={total} x(3-stream)+emb BIT-EXACT OK");
    }

    // 3a. 0-ULP bit-exact append_image vs exact row-by-row reference when both paths stay in
    //     dense_small (total <= 4: 2x2 has IMG_END; 2x4 has 2 rows = IMG_BREAK + IMG_END!).
    for (label, prefix, w, h) in [
        ("empty_2x2", &[][..], 2usize, 2usize),
        ("empty_2x4_break_and_end", &[][..], 2, 4),
        ("nonempty_2x4_break_and_end", &[1u32, 2, 3, 4][..], 2, 4),
    ] {
        let patches = make_bf16_vec(500 + (w * h) as u32, w * h * 588, 0.4);
        let cols = w / 2;
        let rows = h / 2;
        let total = rows * (cols + 1);
        let cap = prefix.len() + total + 16;
        let mut s_fast = m.session(cap)?;
        let mut s_ref = m.session(cap)?;
        if !prefix.is_empty() {
            s_fast.append(prefix)?;
            s_ref.append(prefix)?;
        }
        let got_logits = s_fast.append_image(&patches, w, h)?;
        let features = m.vision(&patches, w, h)?;
        let exp_logits = append_image_row_by_row_ref(&mut s_ref, &features, cols, rows)?;
        assert_eq!(s_fast.position(), prefix.len() + total);
        assert_eq!(got_logits, exp_logits, "{label} target logits must match row-by-row 0-ULP");
        assert_eq!(
            s_fast.draft_logits([3, 4, 5])?,
            s_ref.draft_logits([3, 4, 5])?,
            "{label} draft_logits must match row-by-row 0-ULP"
        );
        eprintln!("append_image 0-ULP vs row-by-row {label} ({w}x{h}, {total} tok): BIT-EXACT OK");
    }

    // 3b. 0-ULP bit-exact chunking invariance across 1024-token splits (comparing append_image's
    //     [1024, rem] chunks vs 50-token MMA chunks — both stay strictly in MMA > 4 so every
    //     layer, causal Sparse KV, Product GDP, and draft_cache_fill must match 0-ULP!).
    for (label, prefix, w, h) in [
        ("empty_46x36_vga", &[][..], 46usize, 36usize),
        ("nonempty_46x36_vga", &[1u32, 2, 3, 4][..], 46, 36),
        ("nonempty_80x52_break_at_1024", &[1u32, 2, 3, 4][..], 80, 52),
        ("nonempty_62x66_break_1023_feat_1024", &[1u32, 2, 3, 4][..], 62, 66),
    ] {
        let patches = make_bf16_vec(600 + (w * h) as u32, w * h * 588, 0.4);
        let cols = w / 2;
        let rows = h / 2;
        let total = rows * (cols + 1);
        let cap = prefix.len() + total + 16;
        let mut s_fast = m.session(cap)?;
        let mut s_mma = m.session(cap)?;
        if !prefix.is_empty() {
            s_fast.append(prefix)?;
            s_mma.append(prefix)?;
        }
        let got_logits = s_fast.append_image(&patches, w, h)?;
        let features = m.vision(&patches, w, h)?;
        let dummy = vec![10u32; 50];
        let mut off = 0;
        while off < total {
            let rem = total - off;
            let ch = if rem > 50 && rem - 50 < 16 { rem } else { rem.min(50) };
            let d = vec![10u32; ch];
            Session::forward_chunk(
                &mut [(&mut s_mma, if ch <= 50 { &dummy[..ch] } else { &d[..] })],
                false,
                cap,
                Some(ImageGridSlice {
                    features: &features,
                    start_tok: off,
                    cols,
                    rows,
                }),
                &mut |_, _, _| {},
            )?;
            off += ch;
        }
        let exp_logits = m.logits(s_mma.last.as_ref().unwrap())?;
        assert_eq!(s_fast.position(), prefix.len() + total);
        assert_eq!(got_logits, exp_logits, "{label} target logits must match 50-tok MMA chunks 0-ULP");
        assert_eq!(
            s_fast.draft_logits([3, 4, 5])?,
            s_mma.draft_logits([3, 4, 5])?,
            "{label} draft_logits must match 50-tok MMA chunks 0-ULP"
        );
        eprintln!("append_image 0-ULP chunk-invariance {label} ({w}x{h}, {total} tok): BIT-EXACT OK");
    }

    // 3c. 0-ULP bit-exact check for IMG_END landing ALONE at offset 1024 (80x50 and 48x82,
    //     total=1,025 = 1,024 + 1): reference runs the first 1,024 tokens in 50/24-tok MMA chunks
    //     followed by an explicit text `embed_rows(&[13])` IMG_END call (exact same dense_small arm).
    for (label, prefix, w, h) in [
        ("empty_80x50_end_alone_at_1024", &[][..], 80usize, 50usize),
        ("nonempty_80x50_end_alone_at_1024", &[1u32, 2, 3, 4][..], 80, 50),
        ("nonempty_48x82_end_alone_at_1024", &[1u32, 2, 3, 4][..], 48, 82),
    ] {
        let patches = make_bf16_vec(700 + (w * h) as u32, w * h * 588, 0.4);
        let cols = w / 2;
        let rows = h / 2;
        let total = rows * (cols + 1);
        assert_eq!(total, PREFILL_BATCH + 1);
        let cap = prefix.len() + total + 16;
        let mut s_fast = m.session(cap)?;
        let mut s_ref = m.session(cap)?;
        if !prefix.is_empty() {
            s_fast.append(prefix)?;
            s_ref.append(prefix)?;
        }
        let got_logits = s_fast.append_image(&patches, w, h)?;
        let features = m.vision(&patches, w, h)?;
        let dummy = vec![10u32; 50];
        let mut off = 0;
        while off < PREFILL_BATCH {
            let rem = PREFILL_BATCH - off;
            let ch = if rem > 50 && rem - 50 < 16 { rem } else { rem.min(50) };
            let d = vec![10u32; ch];
            Session::forward_chunk(
                &mut [(&mut s_ref, if ch <= 50 { &dummy[..ch] } else { &d[..] })],
                false,
                cap,
                Some(ImageGridSlice {
                    features: &features,
                    start_tok: off,
                    cols,
                    rows,
                }),
                &mut |_, _, _| {},
            )?;
            off += ch;
        }
        // Final token 1024 via explicit embed_rows(&[13]) IMG_END!
        Session::forward_chunk(&mut [(&mut s_ref, &[13u32])], false, cap, None, &mut |_, _, _| {})?;
        let exp_logits = m.logits(s_ref.last.as_ref().unwrap())?;
        assert_eq!(s_fast.position(), prefix.len() + total);
        assert_eq!(got_logits, exp_logits, "{label} target logits must match 0-ULP");
        assert_eq!(
            s_fast.draft_logits([3, 4, 5])?,
            s_ref.draft_logits([3, 4, 5])?,
            "{label} draft_logits must match 0-ULP"
        );
        eprintln!("append_image 0-ULP end-alone-1024 {label} ({w}x{h}, {total} tok): BIT-EXACT OK");
    }

    // 4. Real append_image slab straddle across 16,384 (pos=16,383 + 6 tok -> 16,389),
    //    sealed-prefix + RewindCheckpoint, and invalid-input zero-mutation preflight.
    {
        let cap = INITIAL_PRIVATE_KV_ROWS + 64;
        let mut s_inv = m.session(16)?;
        s_inv.append(&[1, 2])?;
        let kv_before = s_inv.private_kv_bytes();
        assert!(s_inv.append_image(&vec![0u16; 3 * 2 * 588], 3, 2).is_err());
        assert!(s_inv.append_image(&vec![0u16; 4 * 588], 2, 2).is_ok()); // pos -> 4
        assert!(s_inv.append_image(&vec![0u16; 8 * 8 * 588], 8, 8).is_err()); // 20 > 12 remaining
        assert_eq!(s_inv.position(), 4);
        assert_eq!(s_inv.private_kv_bytes(), kv_before);

        let mut s_strad = m.owned_session(cap)?;
        let mut r_strad = m.owned_session(cap)?;
        r_strad.ensure_private_sparse_rows(cap);
        r_strad.ensure_private_draft_rows(cap);
        let fill: Vec<u32> = (0..INITIAL_PRIVATE_KV_ROWS - 1).map(|i| (i % 251) as u32).collect();
        for ch in fill.chunks(1024) {
            s_strad.append(ch)?;
            r_strad.append(ch)?;
        }
        let ckpt = s_strad.capture_rewind()?;
        let patches4 = make_bf16_vec(909, 4 * 4 * 588, 0.4);
        let got_s = s_strad.append_image(&patches4, 4, 4)?;
        let exp_s = r_strad.append_image(&patches4, 4, 4)?;
        assert_eq!(s_strad.position(), INITIAL_PRIVATE_KV_ROWS + 5);
        assert_eq!(got_s, exp_s, "straddling append_image must match eager pre-allocated session bit-exact");
        assert_eq!(s_strad.draft_logits([3, 4, 5])?, r_strad.draft_logits([3, 4, 5])?);
        s_strad.restore_rewind(&ckpt)?;
        assert_eq!(s_strad.position(), INITIAL_PRIVATE_KV_ROWS - 1);
        assert_eq!(s_strad.append_image(&patches4, 4, 4)?, exp_s);
        eprintln!("append_image slab-straddle + rewind + preflight OK");
    }

    // 5. ExclusivePages mixed-size repeat sweep (Pisib 67fcc832 & Astra ba9cfba2):
    //    1024 text -> 432 VGA (46x36) -> 700 mid (50x56) -> 1222 HD (92x52) -> 3080 max (110x110) -> repeat!
    {
        let mut s_pool = m.session(16_384)?;
        let txt1024: Vec<u32> = (0..1024).map(|i| (i % 251) as u32).collect();
        let p_vga = make_bf16_vec(11, 46 * 36 * 588, 0.3);
        let p_mid = make_bf16_vec(12, 50 * 56 * 588, 0.3);
        let p_hd = make_bf16_vec(13, 92 * 52 * 588, 0.3);
        let p_max = make_bf16_vec(14, 110 * 110 * 588, 0.3);
        let mut run_pass = |pass: usize| -> Result<(u64, u64)> {
            s_pool.reset()?;
            s_pool.append(&txt1024)?;
            s_pool.append_image(&p_vga, 46, 36)?;
            s_pool.append_image(&p_mid, 50, 56)?;
            s_pool.append_image(&p_hd, 92, 52)?;
            s_pool.append_image(&p_max, 110, 110)?;
            let (in_use, reserved) = m.memory_usage_bytes()?;
            eprintln!(
                "ExclusivePages mixed-size pass {pass}: pos={} in_use={:.2} MiB reserved={:.2} MiB",
                s_pool.position(),
                in_use as f64 / (1024.0 * 1024.0),
                reserved as f64 / (1024.0 * 1024.0),
            );
            Ok((in_use, reserved))
        };
        let (_, res1) = run_pass(1)?;
        let (_, res2) = run_pass(2)?;
        assert_eq!(res1, res2, "mixed-size repeat must reach flat steady-state reserved pool");
    }
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn bench_nano_vision_gb10() -> Result<()> {
    use std::time::Instant;
    let m = fixture_with_vision();
    let g = &m.g;
    let sync_buf = g.buf(4);
    let sync = || {
        let _ = g.0.read_one(sync_buf.clone()).unwrap();
    };
    let make_patches = |w: usize, h: usize| -> Vec<u16> {
        let total = w * h * 588;
        let mut x = 0x1234_5678u32;
        (0..total)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let sign = (x & 1) << 15;
                let exp = (124 + ((x >> 1) & 3)) << 7;
                let mant = (x >> 3) & 0x7f;
                (sign | exp | mant) as u16
            })
            .collect()
    };

    for (label, n) in [("46x36_vga", 46 * 36), ("92x52_hd", 92 * 52), ("110x110_max", 110 * 110)] {
        let q = m.vectors["tok_embeddings.weight"].clone();
        let q_buf = g.buf(n * 2048 * 2);
        let k_buf = g.buf(n * 2048 * 2);
        let v_buf = g.buf(n * 2048 * 2);
        let out_buf = g.buf(n * 2048 * 2);
        g.copy_bytes_range(&q, 0, &q_buf, 0, n * 2048 * 2);
        g.copy_bytes_range(&q, 4096, &k_buf, 0, n * 2048 * 2);
        g.copy_bytes_range(&q, 8192, &v_buf, 0, n * 2048 * 2);
        g.run("vision_attn", n.div_ceil(64), 16, 128, &[&q_buf, &k_buf, &v_buf, &out_buf], &[n]);
        sync();
        let mut times = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..30 {
                g.run("vision_attn", n.div_ceil(64), 16, 128, &[&q_buf, &k_buf, &v_buf, &out_buf], &[n]);
            }
            sync();
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        eprintln!("AFTER vision_attn_30L {label} n={n}: median={:.2} ms (all={:.2?})", times[1], times);
    }

    for (label, w, h) in [("46x36_vga", 46, 36), ("92x52_hd", 92, 52), ("110x110_max", 110, 110)] {
        let patches = make_patches(w, h);
        let _ = m.vision(&patches, w, h)?;
        sync();
        let mut times = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            let _ = m.vision(&patches, w, h)?;
            sync();
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        eprintln!("AFTER full_vision {label} ({w}x{h}): median={:.2} ms (all={:.2?})", times[1], times);
    }

    for (label, w, h) in [
        ("46x36_vga_432tok", 46, 36),
        ("92x52_hd_1222tok", 92, 52),
        ("110x110_max_3080tok", 110, 110),
    ] {
        let patches = make_patches(w, h);
        let mut s = m.session(4096)?;
        s.append(&[1, 2, 3, 4])?;
        let _ = s.append_image(&patches, w, h)?;
        sync();
        let mut times = Vec::new();
        for _ in 0..3 {
            s.reset()?;
            s.append(&[1, 2, 3, 4])?;
            sync();
            let t0 = Instant::now();
            let _ = s.append_image(&patches, w, h)?;
            sync();
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        eprintln!("AFTER append_image {label} ({w}x{h}): median={:.2} ms (all={:.2?})", times[1], times);
    }
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn tiled_gemm_m128n128_exact_gb10() -> Result<()> {
    let m = fixture_with_vision();
    let g = &m.g;

    // 1. 0-ULP bit-exact parity for dense_m128n128 vs dense_m64 across {F32, Bf16, Bf16Shared},
    //    odd/non-tile-aligned (rows, n), large-magnitude ±16/±64 shared_act saturation
    //    (Pisib 8242eee2), rows=1023 (first empty-prefix draft MTP shape), and sentinel guard.
    for &(rows, n, k, scale) in &[
        (131usize, 273usize, 128usize, 0.8f32),
        (257, 3072, 256, 0.8),
        (129, 131, 64, 4.0),
        (1023, 257, 128, 0.8),
    ] {
        let x_u16 = make_bf16_vec(1001 + rows as u32, rows * k, scale);
        let w_u16 = make_bf16_vec(2002 + n as u32, n * k, scale);
        let x = g.upload(&x_u16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let w = g.upload(&w_u16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        for (k_ref, k_new, eb) in [
            ("dense_m64", "dense_m128n128", 4usize),
            ("dense_m64_bf", "dense_m128n128_bf", 2),
            ("dense_m64_act_bf", "dense_m128n128_act_bf", 2),
        ] {
            let sentinel_bytes = 64usize;
            let y_ref = g.upload(&vec![0xA5u8; rows * n * eb + sentinel_bytes]);
            let y_new = g.upload(&vec![0xA5u8; rows * n * eb + sentinel_bytes]);
            g.run(k_ref, n.div_ceil(64), rows.div_ceil(64), 256, &[&x, &w, &y_ref], &[k, n, rows]);
            g.run(k_new, n.div_ceil(128), rows.div_ceil(128), 256, &[&x, &w, &y_new], &[k, n, rows]);
            let r_ref = g.0.read_one(y_ref).unwrap();
            let r_new = g.0.read_one(y_new).unwrap();
            assert_eq!(r_new, r_ref, "{k_new} diverged from {k_ref} at ({rows},{n},{k})");
            assert!(r_new[rows * n * eb..].iter().all(|&b| b == 0xA5), "{k_new} overwrote sentinel");
        }
        eprintln!("dense_m128n128 0-ULP BIT-EXACT OK ({rows},{n},{k}) scale={scale}");
    }

    // 2. Astra cc9b48bc & Pisib 6b8e9311 adversarial nonperiodic per-row & per-32-half MXFP8
    //    scale test across (129, 257, 128) and (1023, 257, 128) with distinct xs and ws across
    //    row 8/64/128 and both halves of every 64-wide K tile, nonzero last 32, and large-magnitude
    //    shared_act saturation across {F32, Bf16, Bf16Shared}.
    for &(rows, n, k, sc_bias) in &[
        (129usize, 257usize, 128usize, 118u8),
        (129, 131, 64, 124), // high-magnitude saturation for 16*tanh(v/16)
        (1023, 257, 128, 118),
    ] {
        let xq_raw = noise(rows * k).into_iter().map(|b| (b & 0x77) | 0x30).collect::<Vec<_>>();
        let wq_raw = noise(n * k + 17)[17..].iter().map(|&b| (b & 0x77) | 0x30).collect::<Vec<_>>();
        let mut xs_raw = Vec::with_capacity(rows * (k / 32));
        for r in 0..rows {
            for kb in 0..(k / 32) {
                xs_raw.push(sc_bias + (((r * 11 + kb * 7 + (r / 8) * 5 + (r / 64) * 3) % 13) as u8));
            }
        }
        let mut ws_raw = Vec::with_capacity(n * (k / 32));
        for r in 0..n {
            for kb in 0..(k / 32) {
                ws_raw.push(sc_bias - 1 + (((r * 11 + kb * 19 + (r / 8) * 7 + (r / 64) * 5) % 15) as u8));
            }
        }
        let xq = g.upload(&xq_raw);
        let xs = g.upload(&xs_raw);
        let wq = g.upload(&wq_raw);
        let ws = g.upload(&ws_raw);
        for (k_ref, k_new, eb) in [
            ("linear_mxfp8_m64", "linear_mxfp8_m128n128", 4usize),
            ("linear_mxfp8_m64_bf", "linear_mxfp8_m128n128_bf", 2),
            ("linear_mxfp8_m64_act_bf", "linear_mxfp8_m128n128_act_bf", 2),
        ] {
            let sentinel = 64usize;
            let y_ref = g.upload(&vec![0x3Cu8; rows * n * eb + sentinel]);
            let y_new = g.upload(&vec![0x3Cu8; rows * n * eb + sentinel]);
            g.run(k_ref, n.div_ceil(64), rows.div_ceil(64), 256, &[&xq, &xs, &wq, &ws, &y_ref], &[k, n, rows]);
            g.run(k_new, n.div_ceil(128), rows.div_ceil(128), 256, &[&xq, &xs, &wq, &ws, &y_new], &[k, n, rows]);
            let r_ref = g.0.read_one(y_ref).unwrap();
            let r_new = g.0.read_one(y_new).unwrap();
            assert_eq!(r_new, r_ref, "adversarial scales ({rows},{n},{k}): {k_new} diverged from {k_ref}");
            assert!(r_new[rows * n * eb..].iter().all(|&b| b == 0x3C), "adversarial scales: sentinel overwritten");
        }
        eprintln!("linear_mxfp8_m128n128 adversarial nonperiodic scales ({rows},{n},{k}) bias={sc_bias}: 0-ULP BIT-EXACT OK");
    }

    // 3. Direct Matrix::dense_out (k=48, not %32) and Matrix::apply_packed_mxfp8_out (k=96, not %64)
    //    fallback controls at rows=129, n=257 (Pisib 6b8e9311 & Astra cc9b48bc).
    {
        let (rows, n, k_bf) = (129usize, 257usize, 48usize);
        let x_u16 = make_bf16_vec(5005, rows * k_bf, 0.8);
        let w_u16 = make_bf16_vec(6006, n * k_bf, 0.8);
        let x = g.upload(&x_u16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let w = g.upload(&w_u16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let mat = Matrix { w: w.clone(), s: None, n, k: k_bf };
        let got = mat.dense_out(g, &x, rows, ProjOut::Bf16);
        let y_ref = g.buf(rows * n * 2);
        g.run("dense_bf", n.div_ceil(64), rows.div_ceil(16), 256, &[&x, &w, &y_ref], &[k_bf, n, rows]);
        assert_eq!(
            &g.0.read_one(got).unwrap()[..rows * n * 2],
            &g.0.read_one(y_ref).unwrap()[..rows * n * 2],
            "BF16 k=48 fallback diverged from dense_bf"
        );
        eprintln!("Matrix::dense_out k=48 fallback (129,257,48): 0-ULP BIT-EXACT OK");

        let k_mx = 96usize;
        let xq_raw = noise(rows * k_mx).into_iter().map(|b| (b & 0x77) | 0x30).collect::<Vec<_>>();
        let wq_raw = noise(n * k_mx + 23)[23..].iter().map(|&b| (b & 0x77) | 0x30).collect::<Vec<_>>();
        let xs_raw: Vec<u8> = (0..rows * (k_mx / 32)).map(|i| 118 + ((i * 7) % 11) as u8).collect();
        let ws_raw: Vec<u8> = (0..n * (k_mx / 32)).map(|i| 117 + ((i * 11) % 13) as u8).collect();
        let xq = g.upload(&xq_raw);
        let xs = g.upload(&xs_raw);
        let wq = g.upload(&wq_raw);
        let ws = g.upload(&ws_raw);
        let mat_mx = Matrix { w: wq.clone(), s: Some(ws.clone()), n, k: k_mx };
        let got_mx = mat_mx.apply_packed_mxfp8_out(g, &xq, &xs, rows, ProjOut::Bf16);
        let y_mx_ref = g.buf(rows * n * 2);
        g.run("linear_mxfp8_bf", n.div_ceil(64), rows.div_ceil(16), 256, &[&xq, &xs, &wq, &ws, &y_mx_ref], &[k_mx, n, rows]);
        assert_eq!(
            &g.0.read_one(got_mx).unwrap()[..rows * n * 2],
            &g.0.read_one(y_mx_ref).unwrap()[..rows * n * 2],
            "MXFP8 k=96 fallback diverged from linear_mxfp8_bf"
        );
        eprintln!("Matrix::apply_packed_mxfp8_out k=96 fallback (129,257,96): 0-ULP BIT-EXACT OK");
    }
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn bench_nano_prefill_1024_gb10() -> Result<()> {
    use std::time::Instant;
    let m = fixture_with_vision();
    let g = &m.g;
    let sync_buf = g.buf(4);
    let sync = || {
        let _ = g.0.read_one(sync_buf.clone()).unwrap();
    };
    let mut s = m.session(4096)?;
    let ids: Vec<u32> = (0..1024).map(|i| ((i * 37 + 5) % 256) as u32).collect();
    let _ = s.append(&ids)?;
    sync();
    let mut ts = Vec::new();
    for _ in 0..3 {
        s.reset()?;
        sync();
        let t0 = Instant::now();
        let _ = s.append(&ids)?;
        sync();
        ts.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    eprintln!("AFTER prefill_1024 (44L): median={:.2} ms ({:.1} tok/s, all={:.2?})", ts[1], 1024e3 / ts[1], ts);
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn read_wide_norm_exact_and_decode_bench_gb10() -> Result<()> {
    use std::time::Instant;
    let m = fixture_with_vision();
    let g = &m.g;
    let sync_buf = g.buf(4);
    let sync = || {
        let _ = g.0.read_one(sync_buf.clone()).unwrap();
    };

    // 1. CPU FP32 reference check for fused read_wide_norm across rows = 1, 4, 131, 1024
    for &rows in &[1usize, 4, 131, 1024] {
        let x_u16 = make_bf16_vec(7100 + rows as u32, rows * 9216, 1.2);
        let r_u16 = make_bf16_vec(7200 + rows as u32, 3, 1.0);
        let w_u16 = make_bf16_vec(7300 + rows as u32, 3072, 1.0);
        let x = g.upload(&x_u16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let r = g.upload(&r_u16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let w = g.upload(&w_u16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let y_h = g.buf(rows * 6144);
        g.run("read_wide_norm", 1, rows, 256, &[&x, &r, &w, &y_h], &[]);
        let raw = g.0.read_one(y_h).unwrap();
        let got: Vec<f32> = raw[..rows * 6144]
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();

        // Independent CPU reference preserving BF16 rounding of wide-read before RMSNorm
        let sig = |z: f32| 1.0f32 / (1.0f32 + (-z).exp());
        let r0 = sig(bf16_to_f32(r_u16[0]));
        let r1 = sig(bf16_to_f32(r_u16[1]));
        let r2 = sig(bf16_to_f32(r_u16[2]));
        let mut expected = vec![0.0f32; rows * 3072];
        for row in 0..rows {
            let base = row * 9216;
            let mut mid = [0.0f32; 3072];
            let mut ss = 0.0f32;
            for col in 0..3072 {
                let sum = bf16_to_f32(x_u16[base + col]) * r0
                    + bf16_to_f32(x_u16[base + 3072 + col]) * r1
                    + bf16_to_f32(x_u16[base + 6144 + col]) * r2;
                let v = bf16_to_f32(f32_to_bf16_rn(sum));
                mid[col] = v;
                ss += v * v;
            }
            let factor = 1.0f32 / (ss / 3072.0 + 1e-5).sqrt();
            for col in 0..3072 {
                expected[row * 3072 + col] =
                    bf16_to_f32(f32_to_bf16_rn(mid[col] * factor * bf16_to_f32(w_u16[col])));
            }
        }
        let (cos, max_abs) = cosine_and_max_abs(&got, &expected);
        assert!(
            cos > 0.9999999 && max_abs <= 0.02,
            "read_wide_norm CPU ref mismatch rows={rows}: cos={cos} max_abs={max_abs}"
        );
        eprintln!("read_wide_norm CPU ref rows={rows}: cos={cos:.7} max_abs={max_abs:.2e} OK");
    }

    // 2. Matched AFTER mtp_cycle_4tok (draft_propose(3) + speculative_verify(4) + commit(4))
    {
        let mut s = m.session(4096)?;
        s.append(&[1, 2, 3, 4, 5, 6, 7, 8])?;
        let d0 = s.draft_propose(9, 3)?;
        let _ = s.speculative_verify(&[9, d0[0], d0[1], d0[2]])?;
        s.commit_speculative(4)?;
        sync();
        let mut ts = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let d = s.draft_propose(10, 3)?;
            let _ = s.speculative_verify(&[10, d[0], d[1], d[2]])?;
            s.commit_speculative(4)?;
            sync();
            ts.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ts.sort_by(|a, b| a.total_cmp(b));
        eprintln!("AFTER mtp_cycle_4tok (44L fixture): median={:.2} ms (all={:.2?})", ts[2], ts);
    }
    Ok(())
}


#[test]
#[ignore = "GB10"]
fn bench_and_verify_decode_small_gb10() -> Result<()> {
    use std::time::Instant;
    let m = fixture_with_vision();
    let g = &m.g;
    let sync_buf = g.buf(4);
    let sync = || {
        let _ = g.0.read_one(sync_buf.clone()).unwrap();
    };

    // Helper: make deterministic packed E4M3 bytes & nonperiodic UE8M0 scales
    let make_mxfp8 = |seed: u32, rows: usize, k: usize, sc_bias: u8| -> (Handle, Handle) {
        let mut q = vec![0u8; rows * k];
        let mut s = vec![0u8; rows * (k / 32)];
        let mut st = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        for v in &mut q {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            // keep away from E4M3 NaN (0x7f, 0xff) and keep magnitudes moderate
            let mag = ((st >> 24) & 0x3fu32) as u8;
            let sgn = (((st >> 31) & 1) as u8) << 7;
            *v = sgn | mag;
        }
        for r in 0..rows {
            for kb in 0..(k / 32) {
                s[r * (k / 32) + kb] = sc_bias + (((r * 11 + kb * 7 + (r / 8) * 5) % 13) as u8);
            }
        }
        (g.upload(&q), g.upload(&s))
    };

    // 1. PARITY: linear_mxfp8_small vs linear_mxfp8 across rows=1..=4, odd n, all 3 ProjOut modes, + ue8m0=0 edge
    for &(rows, n, k, sc_x, sc_w) in &[
        (1usize, 257usize, 128usize, 118u8, 120u8),
        (2, 257, 256, 120, 119),
        (3, 513, 3072, 118, 118),
        (4, 3072, 3072, 119, 118),
        (4, 257, 128, 0u8, 240u8), // ue8m0=0 (2^-127) * 2^113 = 2^-14 nonzero edge!
    ] {
        let (xq, xs) = make_mxfp8(100 + rows as u32 + n as u32, rows, k, sc_x);
        let (wq, ws) = make_mxfp8(200 + rows as u32 + n as u32, n, k, sc_w);
        // F32
        let y_old = g.buf(rows * n * 4);
        let y_new = g.buf(rows * n * 4);
        g.run("linear_mxfp8", n.div_ceil(64), rows.div_ceil(16), 256, &[&xq, &xs, &wq, &ws, &y_old], &[k, n, rows]);
        g.run("linear_mxfp8_small", n.div_ceil(4), 1, 128, &[&xq, &xs, &wq, &ws, &y_new], &[k, n, rows]);
        let old_f: Vec<f32> = g.0.read_one(y_old).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let new_f: Vec<f32> = g.0.read_one(y_new).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (cos, max_abs) = cosine_and_max_abs(&old_f, &new_f);
        let max_mag = old_f.iter().map(|v| v.abs()).fold(1.0f32, f32::max); assert!(cos > 0.9999999 && max_abs / max_mag < 1e-5, "mxfp8_small f32 mismatch ({rows},{n},{k}) sc=({sc_x},{sc_w}): cos={cos} max_abs={max_abs} max_mag={max_mag}");
        // BF16 + Act
        for (old_k, new_k, label) in [
            ("linear_mxfp8_bf", "linear_mxfp8_small_bf", "bf"),
            ("linear_mxfp8_act_bf", "linear_mxfp8_small_act_bf", "act_bf"),
        ] {
            let yo = g.buf(rows * n * 2);
            let yn = g.buf(rows * n * 2);
            g.run(old_k, n.div_ceil(64), rows.div_ceil(16), 256, &[&xq, &xs, &wq, &ws, &yo], &[k, n, rows]);
            g.run(new_k, n.div_ceil(4), 1, 128, &[&xq, &xs, &wq, &ws, &yn], &[k, n, rows]);
            let ob: Vec<f32> = g.0.read_one(yo).unwrap().chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
            let nb: Vec<f32> = g.0.read_one(yn).unwrap().chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
            let (cb, mab) = cosine_and_max_abs(&ob, &nb);
            let mmb = ob.iter().map(|v| v.abs()).fold(1.0f32, f32::max); assert!(cb > 0.999999 && mab / mmb < 1e-2, "mxfp8_small {label} mismatch ({rows},{n},{k}): cos={cb} max_abs={mab} mmb={mmb}");
        }
        eprintln!("PARITY linear_mxfp8_small ({rows}x{n}x{k}) sc=({sc_x},{sc_w}): f32 cos={cos:.7} max_abs={max_abs:.2e} + bf/act OK");
    }

    // 2. PARITY: linear_moe_w1_pack_small & linear_moe_w2_small vs existing MMA kernels
    // Test rows=1, rows=4 (10 shared permuted, 40 distinct permuted), and cnt=6 (>4 multi-tile stress)
    {
        let n_exp = 64usize;
        let k1 = 768usize;
        let n1 = 512usize; // multiple of 64 & 32
        let k2 = 512usize;
        let n2 = 768usize;
        let mut w1_raw = vec![0u8; n_exp * n1 * (k1 / 2)];
        let mut w1s_raw = vec![0u8; n_exp * n1 * (k1 / 32)];
        let mut w2_raw = vec![0u8; n_exp * n2 * (k2 / 2)];
        let mut w2s_raw = vec![0u8; n_exp * n2 * (k2 / 32)];
        let mut st = 99991u32;
        for b in &mut w1_raw { st = st.wrapping_mul(1664525).wrapping_add(1013904223); *b = (st >> 24) as u8; }
        for (i, b) in w1s_raw.iter_mut().enumerate() { *b = 118 + (((i * 11 + (i / 24) * 7) % 11) as u8); }
        for b in &mut w2_raw { st = st.wrapping_mul(1664525).wrapping_add(1013904223); *b = (st >> 24) as u8; }
        for (i, b) in w2s_raw.iter_mut().enumerate() { *b = 118 + (((i * 13 + (i / 16) * 5) % 11) as u8); }
        let w1_h = g.upload(&w1_raw);
        let w1s_h = g.upload(&w1s_raw);
        let w2_h = g.upload(&w2_raw);
        let w2s_h = g.upload(&w2s_raw);

        let build_routes = |rows: usize, pattern: &str| -> Handle {
            let mut bytes = Vec::with_capacity(rows * 80);
            for r in 0..rows {
                let mut ids = [0u32; 10];
                for s in 0..10 {
                    let ps = (s + r * 3) % 10; // non-identity slot permutation!
                    ids[ps] = match pattern {
                        "shared10" => (s * 5 + 3) as u32,
                        "distinct40" => (r * 10 + s) as u32,
                        "stress6" => (s * 3) as u32, // all 6 rows hit same 10 experts -> cnt=6 > 4
                        _ => unreachable!(),
                    };
                }
                for id in ids { bytes.extend_from_slice(&id.to_le_bytes()); }
                for s in 0..10 { bytes.extend_from_slice(&(0.1f32 + 0.01 * s as f32).to_le_bytes()); }
            }
            g.upload(&bytes)
        };

        for &(rows, pat) in &[(1usize, "shared10"), (4, "shared10"), (4, "distinct40"), (6, "stress6")] {
            let routes = build_routes(rows, pat);
            let (xq, xs) = make_mxfp8(500 + rows as u32, rows, k1, 119);
            let offsets = g.buf(1026 * 4);
            let pairs = g.buf(rows * 10 * 4);
            g.run("bucket_routes", 1, 1, 256, &[&routes, &offsets, &pairs], &[rows]);
            let max_active = (rows * 10).min(512);

            let mq_old = g.buf(rows * 10 * n1);
            let ms_old = g.buf(rows * 10 * n1 / 32);
            let mq_new = g.buf(rows * 10 * n1);
            let ms_new = g.buf(rows * 10 * n1 / 32);
            g.run("linear_moe_w1_pack", n1.div_ceil(64), max_active, 256,
                  &[&xq, &xs, &w1_h, &w1s_h, &offsets, &pairs, &mq_old, &ms_old], &[k1, n1]);
            g.run("linear_moe_w1_pack_small", n1 / 32, max_active, 256,
                  &[&xq, &xs, &w1_h, &w1s_h, &offsets, &pairs, &mq_new, &ms_new], &[k1, n1]);

            let y_old = g.buf(rows * 10 * n2 * 4);
            let y_new = g.buf(rows * 10 * n2 * 4);
            let y_w2_only = g.buf(rows * 10 * n2 * 4);
            g.run("linear_moe_w2", n2.div_ceil(64), max_active, 256,
                  &[&mq_old, &ms_old, &w2_h, &w2s_h, &offsets, &pairs, &y_old], &[k2, n2]);
            g.run("linear_moe_w2_small", n2.div_ceil(8), max_active, 256,
                  &[&mq_old, &ms_old, &w2_h, &w2s_h, &offsets, &pairs, &y_w2_only], &[k2, n2]);
            g.run("linear_moe_w2_small", n2.div_ceil(8), max_active, 256,
                  &[&mq_new, &ms_new, &w2_h, &w2s_h, &offsets, &pairs, &y_new], &[k2, n2]);

            let old_v: Vec<f32> = g.0.read_one(y_old).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let w2_v: Vec<f32> = g.0.read_one(y_w2_only).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let new_v: Vec<f32> = g.0.read_one(y_new).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let (c_w2, m_w2) = cosine_and_max_abs(&old_v, &w2_v);
            let (c_e2e, m_e2e) = cosine_and_max_abs(&old_v, &new_v);
            let mm2 = old_v.iter().map(|v| v.abs()).fold(1.0f32, f32::max); assert!(c_w2 > 0.9999999 && m_w2 / mm2 < 1e-5, "moe_w2_small mismatch rows={rows} pat={pat}: cos={c_w2} max_abs={m_w2} mm2={mm2}");
            let mme = old_v.iter().map(|v| v.abs()).fold(1.0f32, f32::max); assert!(c_e2e > 0.99999 && m_e2e / mme < 5e-3, "moe_e2e_small mismatch rows={rows} pat={pat}: cos={c_e2e} max_abs={m_e2e} mme={mme}");
            eprintln!("PARITY moe_small rows={rows} pat={pat}: w2_only cos={c_w2:.7} max_abs={m_w2:.2e} | e2e cos={c_e2e:.7} max_abs={m_e2e:.2e} OK");
        }
    }
    g.0.memory_cleanup();

    // 3. PHASE A: DRAM-COLD MXFP8 BEFORE vs AFTER (distinct weights > 150 MB + distinct inputs)
    {
        let n_mats = 4usize;
        let k = 3072usize;
        let n = 12288usize;
        let mats: Vec<(Handle, Handle)> = (0..n_mats).map(|i| make_mxfp8(1000 + i as u32, n, k, 118)).collect();
        let xs_in: Vec<(Handle, Handle)> = (0..n_mats).map(|i| make_mxfp8(2000 + i as u32, 4, k, 119)).collect();
        let y = g.buf(4 * n * 2);
        let bytes_per_call = (n * k + n * (k / 32)) as f64;
        for &rows in &[1usize, 4usize] {
            // warmup
            for i in 0..n_mats {
                g.run("linear_mxfp8_bf", n.div_ceil(64), 1, 256, &[&xs_in[i].0, &xs_in[i].1, &mats[i].0, &mats[i].1, &y], &[k, n, rows]);
                g.run("linear_mxfp8_small_bf", n.div_ceil(4), 1, 128, &[&xs_in[i].0, &xs_in[i].1, &mats[i].0, &mats[i].1, &y], &[k, n, rows]);
            }
            sync();
            let mut t_old = Vec::new();
            let mut t_new = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                for i in 0..n_mats {
                    g.run("linear_mxfp8_bf", n.div_ceil(64), 1, 256, &[&xs_in[i].0, &xs_in[i].1, &mats[i].0, &mats[i].1, &y], &[k, n, rows]);
                }
                sync();
                t_old.push(t0.elapsed().as_secs_f64() * 1e3);
                let t1 = Instant::now();
                for i in 0..n_mats {
                    g.run("linear_mxfp8_small_bf", n.div_ceil(4), 1, 128, &[&xs_in[i].0, &xs_in[i].1, &mats[i].0, &mats[i].1, &y], &[k, n, rows]);
                }
                sync();
                t_new.push(t1.elapsed().as_secs_f64() * 1e3);
            }
            t_old.sort_by(|a, b| a.total_cmp(b));
            t_new.sort_by(|a, b| a.total_cmp(b));
            let tot_gb = (n_mats as f64 * bytes_per_call) / 1e9;
            eprintln!(
                "COLD_MXFP8 4x(12288x3072) rows={rows}: old={:.2}ms ({:.1} GB/s) -> new={:.2}ms ({:.1} GB/s) speedup={:.2}x",
                t_old[2], tot_gb / (t_old[2] * 1e-3), t_new[2], tot_gb / (t_new[2] * 1e-3), t_old[2] / t_new[2]
            );
        }
        // Also 8 distinct 4096x3072 (shared_w1, 104 MB cold) + 8 distinct 256x3072 (sparse_wk)
        drop(mats);
        drop(xs_in);
        drop(y);
        g.0.memory_cleanup();

        let n_m8 = 8usize;
        let n_sh = 4096usize;
        let mats8: Vec<(Handle, Handle)> = (0..n_m8).map(|i| make_mxfp8(3000 + i as u32, n_sh, k, 118)).collect();
        let xs8: Vec<(Handle, Handle)> = (0..n_m8).map(|i| make_mxfp8(4000 + i as u32, 4, k, 119)).collect();
        let y8 = g.buf(4 * n_sh * 2);
        let bytes8 = (n_m8 * (n_sh * k + n_sh * (k / 32))) as f64 / 1e9;
        for &rows in &[1usize, 4usize] {
            for i in 0..n_m8 {
                g.run("linear_mxfp8_act_bf", n_sh.div_ceil(64), 1, 256, &[&xs8[i].0, &xs8[i].1, &mats8[i].0, &mats8[i].1, &y8], &[k, n_sh, rows]);
                g.run("linear_mxfp8_small_act_bf", n_sh.div_ceil(4), 1, 128, &[&xs8[i].0, &xs8[i].1, &mats8[i].0, &mats8[i].1, &y8], &[k, n_sh, rows]);
            }
            sync();
            let mut t_old = Vec::new();
            let mut t_new = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                for i in 0..n_m8 {
                    g.run("linear_mxfp8_act_bf", n_sh.div_ceil(64), 1, 256, &[&xs8[i].0, &xs8[i].1, &mats8[i].0, &mats8[i].1, &y8], &[k, n_sh, rows]);
                }
                sync();
                t_old.push(t0.elapsed().as_secs_f64() * 1e3);
                let t1 = Instant::now();
                for i in 0..n_m8 {
                    g.run("linear_mxfp8_small_act_bf", n_sh.div_ceil(4), 1, 128, &[&xs8[i].0, &xs8[i].1, &mats8[i].0, &mats8[i].1, &y8], &[k, n_sh, rows]);
                }
                sync();
                t_new.push(t1.elapsed().as_secs_f64() * 1e3);
            }
            t_old.sort_by(|a, b| a.total_cmp(b));
            t_new.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "COLD_MXFP8 8x(4096x3072) rows={rows}: old={:.2}ms ({:.1} GB/s) -> new={:.2}ms ({:.1} GB/s) speedup={:.2}x",
                t_old[2], bytes8 / (t_old[2] * 1e-3), t_new[2], bytes8 / (t_new[2] * 1e-3), t_old[2] / t_new[2]
            );
        }
        // Small-N occupancy: 8x sparse_wk (256x3072) at rows=4
        let n_sk = 256usize;
        let mats_sk: Vec<(Handle, Handle)> = (0..n_m8).map(|i| make_mxfp8(5000 + i as u32, n_sk, k, 118)).collect();
        let y_sk = g.buf(4 * n_sk * 2);
        sync();
        let mut t_old = Vec::new();
        let mut t_new = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            for i in 0..n_m8 {
                g.run("linear_mxfp8_bf", n_sk.div_ceil(64), 1, 256, &[&xs8[i].0, &xs8[i].1, &mats_sk[i].0, &mats_sk[i].1, &y_sk], &[k, n_sk, 4]);
            }
            sync();
            t_old.push(t0.elapsed().as_secs_f64() * 1e3);
            let t1 = Instant::now();
            for i in 0..n_m8 {
                g.run("linear_mxfp8_small_bf", n_sk.div_ceil(4), 1, 128, &[&xs8[i].0, &xs8[i].1, &mats_sk[i].0, &mats_sk[i].1, &y_sk], &[k, n_sk, 4]);
            }
            sync();
            t_new.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        t_old.sort_by(|a, b| a.total_cmp(b));
        t_new.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "COLD_MXFP8 8x(256x3072) rows=4: old={:.2}ms -> new={:.2}ms speedup={:.2}x",
            t_old[2], t_new[2], t_old[2] / t_new[2]
        );
    }
    g.0.memory_cleanup();

    // 4. PHASE B: REAL 512-EXPERT DRAM-COLD MXFP4 MoE (1.594 GiB total, rotating disjoint expert windows)
    {
        let n_exp = 512usize;
        let k1 = 768usize;
        let n1 = 4096usize;
        let k2 = 4096usize;
        let n2 = 768usize;
        // Allocate directly on GPU (0-filled/reused upload chunks keep host RAM low, GPU memory 1.594 GiB)
        let w1_h = g.buf(n_exp * n1 * (k1 / 2));
        let w1s_h = g.buf(n_exp * n1 * (k1 / 32));
        let w2_h = g.buf(n_exp * n2 * (k2 / 2));
        let w2s_h = g.buf(n_exp * n2 * (k2 / 32));
        // Zero-init scales/weights via zero_u32 so GPU pages are backed & clean (UE8M0=0 is valid finite!)
        g.run("zero_u32", (n_exp * n1 * (k1 / 2) / 4).div_ceil(256), 1, 256, &[&w1_h], &[n_exp * n1 * (k1 / 2) / 4]);
        g.run("zero_u32", (n_exp * n1 * (k1 / 32) / 4).div_ceil(256), 1, 256, &[&w1s_h], &[n_exp * n1 * (k1 / 32) / 4]);
        g.run("zero_u32", (n_exp * n2 * (k2 / 2) / 4).div_ceil(256), 1, 256, &[&w2_h], &[n_exp * n2 * (k2 / 2) / 4]);
        g.run("zero_u32", (n_exp * n2 * (k2 / 32) / 4).div_ceil(256), 1, 256, &[&w2s_h], &[n_exp * n2 * (k2 / 32) / 4]);

        let make_window_routes = |rows: usize, shared: bool, base_exp: usize| -> Handle {
            let mut bytes = Vec::with_capacity(rows * 80);
            for r in 0..rows {
                let mut ids = [0u32; 10];
                for s in 0..10 {
                    let ps = (s + r * 3) % 10;
                    ids[ps] = if shared { (base_exp + s) as u32 } else { (base_exp + r * 10 + s) as u32 };
                }
                for id in ids { bytes.extend_from_slice(&id.to_le_bytes()); }
                for s in 0..10 { bytes.extend_from_slice(&(0.1f32).to_le_bytes()); }
            }
            g.upload(&bytes)
        };

        let n_win = 10usize; // 10 disjoint windows of 40 experts = 400 distinct experts (1.25 GiB unique -> 100% DRAM cold!)
        let xs_win: Vec<(Handle, Handle)> = (0..n_win).map(|i| make_mxfp8(6000 + i as u32, 4, k1, 119)).collect();
        let offsets = g.buf(1026 * 4);
        let pairs = g.buf(4 * 10 * 4);
        let mq = g.buf(4 * 10 * n1);
        let ms = g.buf(4 * 10 * n1 / 32);
        let y_out = g.buf(4 * 10 * n2 * 4);

        for &(label, rows, shared, n_active) in &[
            ("r1_10exp", 1usize, true, 10usize),
            ("r4_10shared", 4usize, true, 10usize),
            ("r4_40distinct", 4usize, false, 40usize),
        ] {
            let rts: Vec<Handle> = (0..n_win).map(|w| make_window_routes(rows, shared, w * 40)).collect();
            let max_active = (rows * 10).min(512);
            // bytes of 1 expert w1+w1s = 4096*768*(1/2 + 1/32) = 1,671,168 B; w2+w2s = 1,671,168 B
            let exp_bytes_half = (n1 * k1 / 2 + n1 * k1 / 32) as f64;
            let tot_gb_half = (n_win * n_active) as f64 * exp_bytes_half / 1e9;
            // warmup
            g.run("bucket_routes", 1, 1, 256, &[&rts[0], &offsets, &pairs], &[rows]);
            g.run("linear_moe_w1_pack", n1.div_ceil(64), max_active, 256, &[&xs_win[0].0, &xs_win[0].1, &w1_h, &w1s_h, &offsets, &pairs, &mq, &ms], &[k1, n1]);
            g.run("linear_moe_w2", n2.div_ceil(64), max_active, 256, &[&mq, &ms, &w2_h, &w2s_h, &offsets, &pairs, &y_out], &[k2, n2]);
            g.run("linear_moe_w1_pack_small", n1 / 32, max_active, 256, &[&xs_win[0].0, &xs_win[0].1, &w1_h, &w1s_h, &offsets, &pairs, &mq, &ms], &[k1, n1]);
            g.run("linear_moe_w2_small", n2.div_ceil(8), max_active, 256, &[&mq, &ms, &w2_h, &w2s_h, &offsets, &pairs, &y_out], &[k2, n2]);
            sync();

            let mut old_w1 = Vec::new();
            let mut new_w1 = Vec::new();
            let mut old_w2 = Vec::new();
            let mut new_w2 = Vec::new();
            for _ in 0..3 {
                // old w1
                let t0 = Instant::now();
                for i in 0..n_win {
                    g.run("bucket_routes", 1, 1, 256, &[&rts[i], &offsets, &pairs], &[rows]);
                    g.run("linear_moe_w1_pack", n1.div_ceil(64), max_active, 256, &[&xs_win[i].0, &xs_win[i].1, &w1_h, &w1s_h, &offsets, &pairs, &mq, &ms], &[k1, n1]);
                }
                sync();
                old_w1.push(t0.elapsed().as_secs_f64() * 1e3);
                // new w1
                let t1 = Instant::now();
                for i in 0..n_win {
                    g.run("bucket_routes", 1, 1, 256, &[&rts[i], &offsets, &pairs], &[rows]);
                    g.run("linear_moe_w1_pack_small", n1 / 32, max_active, 256, &[&xs_win[i].0, &xs_win[i].1, &w1_h, &w1s_h, &offsets, &pairs, &mq, &ms], &[k1, n1]);
                }
                sync();
                new_w1.push(t1.elapsed().as_secs_f64() * 1e3);
                // old w2
                let t2 = Instant::now();
                for i in 0..n_win {
                    g.run("bucket_routes", 1, 1, 256, &[&rts[i], &offsets, &pairs], &[rows]);
                    g.run("linear_moe_w2", n2.div_ceil(64), max_active, 256, &[&mq, &ms, &w2_h, &w2s_h, &offsets, &pairs, &y_out], &[k2, n2]);
                }
                sync();
                old_w2.push(t2.elapsed().as_secs_f64() * 1e3);
                // new w2
                let t3 = Instant::now();
                for i in 0..n_win {
                    g.run("bucket_routes", 1, 1, 256, &[&rts[i], &offsets, &pairs], &[rows]);
                    g.run("linear_moe_w2_small", n2.div_ceil(8), max_active, 256, &[&mq, &ms, &w2_h, &w2s_h, &offsets, &pairs, &y_out], &[k2, n2]);
                }
                sync();
                new_w2.push(t3.elapsed().as_secs_f64() * 1e3);
            }
            old_w1.sort_by(|a, b| a.total_cmp(b));
            new_w1.sort_by(|a, b| a.total_cmp(b));
            old_w2.sort_by(|a, b| a.total_cmp(b));
            new_w2.sort_by(|a, b| a.total_cmp(b));
            let ow1_l = old_w1[1] / n_win as f64;
            let nw1_l = new_w1[1] / n_win as f64;
            let ow2_l = old_w2[1] / n_win as f64;
            let nw2_l = new_w2[1] / n_win as f64;
            eprintln!(
                "COLD_MOE_W1 {label}: old={:.2}ms/L ({:.1}ms/28L, {:.1} GB/s) -> new={:.2}ms/L ({:.1}ms/28L, {:.1} GB/s) speedup={:.2}x",
                ow1_l, ow1_l * 28.0, tot_gb_half / (old_w1[1] * 1e-3),
                nw1_l, nw1_l * 28.0, tot_gb_half / (new_w1[1] * 1e-3),
                ow1_l / nw1_l
            );
            eprintln!(
                "COLD_MOE_W2 {label}: old={:.2}ms/L ({:.1}ms/28L, {:.1} GB/s) -> new={:.2}ms/L ({:.1}ms/28L, {:.1} GB/s) speedup={:.2}x",
                ow2_l, ow2_l * 28.0, tot_gb_half / (old_w2[1] * 1e-3),
                nw2_l, nw2_l * 28.0, tot_gb_half / (new_w2[1] * 1e-3),
                ow2_l / nw2_l
            );
        }
    }
    g.0.memory_cleanup();

    // 5. PHASE C: REAL 262,144x3072 BF16 output (1.5 GiB cold) + D2H/check split + GDN product/write_wide
    {
        let vocab = VOCAB;
        let k = 3072usize;
        let w_out = g.buf(vocab * k * 2);
        g.run("zero_u32", (vocab * k / 2).div_ceil(256), 1, 256, &[&w_out], &[vocab * k / 2]);
        let x_in = g.upload(&vec![0u8; 4 * k * 2]);
        let logits_h = g.buf(4 * vocab * 4);
        let argmax_out = g.buf(4 * 4);
        let bytes_gb = (vocab * k * 2) as f64 / 1e9;
        for &rows in &[1usize, 4usize] {
            g.run("dense_small", vocab.div_ceil(8), 1, 256, &[&x_in, &w_out, &logits_h], &[k, vocab, rows]);
            sync();
            let mut ts = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                g.run("dense_small", vocab.div_ceil(8), 1, 256, &[&x_in, &w_out, &logits_h], &[k, vocab, rows]);
                sync();
                ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            eprintln!("COLD_OUTPUT dense_small ({rows}x{vocab}x{k}): median={:.2}ms ({:.1} GB/s)", ts[2], bytes_gb / (ts[2] * 1e-3));
        }
        // Separate timing of 4-row logits D2H + CPU f32 decode/is_finite check vs device argmax_row
        let mut t_d2h = Vec::new();
        let mut t_dev_am = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let bytes = g.0.read_one(logits_h.clone()).unwrap();
            let ok = bytes.chunks_exact(4).all(|c| f32::from_le_bytes(c.try_into().unwrap()).is_finite());
            assert!(ok);
            t_d2h.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            g.run("argmax_row", 1, 4, 256, &[&logits_h, &argmax_out], &[vocab]);
            let _ = g.0.read_one(argmax_out.clone()).unwrap();
            t_dev_am.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        t_d2h.sort_by(|a, b| a.total_cmp(b));
        t_dev_am.sort_by(|a, b| a.total_cmp(b));
        eprintln!("OUTPUT_HOST_READBACK 4x262144 (4 MiB D2H + is_finite): median={:.2}ms | argmax_row(4x262k)+16B D2H: median={:.2}ms", t_d2h[2], t_dev_am[2]);
    }
    g.0.memory_cleanup();

    // 6. PHASE D: GDN product (32L), conv_batch (96 calls), write_wide (101 calls) at rows=4
    {
        let cq = g.buf(4 * 3072 * 2);
        let ck = g.buf(4 * 9216 * 2);
        let cv = g.buf(4 * 4608 * 2);
        let wd = g.buf(4 * 24 * 2);
        let wb = g.buf(4 * 72 * 2);
        let wg = g.buf(4 * 1536 * 2);
        let alog = g.buf(24 * 2);
        let bias = g.buf(24 * 2);
        let state = g.buf(1536 * 128 * 4);
        let y = g.buf(4 * 1536 * 2);
        let xw = g.buf(4 * 9216 * 2);
        let wlog = g.buf(3 * 2);
        let rlog = g.buf(3 * 2);
        let upd = g.buf(4 * 3072 * 2);
        g.run("product", 192, 1, 256, &[&cq, &ck, &cv, &wd, &wb, &alog, &bias, &wg, &state, &y], &[4]);
        g.run("write_wide", 36, 4, 256, &[&xw, &wlog, &rlog, &upd], &[]);
        sync();
        let mut t_prod = Vec::new();
        let mut t_ww = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..32 {
                g.run("product", 192, 1, 256, &[&cq, &ck, &cv, &wd, &wb, &alog, &bias, &wg, &state, &y], &[4]);
            }
            sync();
            t_prod.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            for _ in 0..101 {
                g.run("write_wide", 36, 4, 256, &[&xw, &wlog, &rlog, &upd], &[]);
            }
            sync();
            t_ww.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        t_prod.sort_by(|a, b| a.total_cmp(b));
        t_ww.sort_by(|a, b| a.total_cmp(b));
        eprintln!("OTHER_OPS rows=4: product(x32)={:.2}ms | write_wide(x101)={:.2}ms", t_prod[2], t_ww[2]);
    }
    Ok(())
}


#[test]
#[ignore = "GB10"]
fn nano_drop_cross_thread_and_loader_pool_cleanup_exact_gb10() -> Result<()> {
    let client = CudaRuntime::client(&CudaDevice::default());
    client.memory_cleanup();
    use cubecl::stream_id::StreamId;
    let stream_a = StreamId::current();
    let usage_a = || -> (u64, u64) {
        let u = client.memory_usage().unwrap();
        (u.bytes_in_use, u.bytes_reserved)
    };

    // 1. Retain an unrelated live allocation on the same CubeCL client (simulating
    //    co-resident WeMM / voice tensors inside erlkonig-owner) and verify it
    //    survives every Nano cleanup intact.
    let keep_pattern: Vec<u8> = (0u32..(4 << 20))
        .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) & 0xff) as u8)
        .collect();
    let keep_alive = client.create_from_slice(&keep_pattern);
    client.memory_cleanup();
    let (base_in, base_res) = usage_a();
    assert!(base_in >= (4 << 20), "keep_alive expected >=4 MiB, got {base_in}");
    eprintln!("DROP_TEST baseline_with_keep_alive (stream_a={stream_a:?}): in_use={base_in} reserved={base_res}");

    // 2. Allocate DeviceModel + Session (grown KV + speculative checkpoints) + SharedPrefix
    //    on Thread A, then send ALL THREE to a separate Thread B (distinct StreamId!)
    //    for drop in reverse order (Session -> DeviceModel -> SharedPrefix) and measure
    //    back on Thread A!
    let m = Arc::new(fixture());
    m.memory_cleanup();
    let (m_in, m_res) = usage_a();
    assert!(m_in > base_in + 500_000_000, "fixture model expected >500 MiB over baseline, got {m_in}");
    eprintln!("DROP_TEST model_only: in_use={m_in} reserved={m_res}");

    let mut s = m.owned_session(1 << 20)?;
    let prompt: Vec<u32> = (0..64).map(|i| (i % 256) as u32).collect();
    let _ = s.append(&prompt)?;
    let d = s.draft_propose(5, 3)?;
    let _ = s.speculative_verify(&[5, d[0], d[1], d[2]])?;
    s.commit_speculative(4)?;
    let shared = s.seal_prefix()?;
    let prefix_bytes = shared.device_bytes() as u64;
    let (with_all_in, with_all_res) = usage_a();
    assert!(with_all_in > m_in + 100_000_000, "session + spec_ckpts expected >100 MiB over model");
    eprintln!("DROP_TEST with_model_session_prefix: in_use={with_all_in} reserved={with_all_res}");

    // Cross-thread drop witness: Thread B drops Session, then DeviceModel, then SharedPrefix!
    let (tx_step, rx_step) = std::sync::mpsc::channel::<&'static str>();
    let (tx_go, rx_go) = std::sync::mpsc::channel::<()>();
    let drop_thread = std::thread::spawn(move || -> StreamId {
        let stream_b = StreamId::current();
        drop(s);
        tx_step.send("session_dropped").unwrap();
        rx_go.recv().unwrap();
        drop(m);
        tx_step.send("model_dropped").unwrap();
        rx_go.recv().unwrap();
        drop(shared);
        tx_step.send("prefix_dropped").unwrap();
        stream_b
    });

    assert_eq!(rx_step.recv().unwrap(), "session_dropped");
    let (after_s_in, after_s_res) = usage_a();
    eprintln!("DROP_TEST after_B_session_drop (measured on A): in_use={after_s_in} reserved={after_s_res}");
    assert!(
        after_s_res <= m_res + prefix_bytes + (32 << 20),
        "cross-thread Session drop left stale slabs on A: after_s_res={after_s_res} vs m_res={m_res} + prefix={prefix_bytes}"
    );
    tx_go.send(()).unwrap();

    assert_eq!(rx_step.recv().unwrap(), "model_dropped");
    let (after_m_in, after_m_res) = usage_a();
    eprintln!("DROP_TEST after_B_model_drop_before_prefix (measured on A): in_use={after_m_in} reserved={after_m_res}");
    assert!(
        after_m_res <= base_res + prefix_bytes + (32 << 20),
        "cross-thread DeviceModel drop before SharedPrefix left model slabs on A: after_m_res={after_m_res} vs base_res={base_res} + prefix={prefix_bytes}"
    );
    tx_go.send(()).unwrap();

    assert_eq!(rx_step.recv().unwrap(), "prefix_dropped");
    let stream_b = drop_thread.join().unwrap();
    assert_ne!(stream_a, stream_b, "cross-thread witness must observe distinct StreamIds");
    let (after_all_in, after_all_res) = usage_a();
    eprintln!("DROP_TEST after_B_prefix_drop (stream_b={stream_b:?}, measured on A): in_use={after_all_in} reserved={after_all_res}");
    assert_eq!(after_all_in, base_in, "in_use on A did not return to keep_alive baseline");
    assert_eq!(after_all_res, base_res, "reserved on A did not return to keep_alive baseline after cross-thread drops");

    // Verify keep_alive bytes remain 100% intact after all Nano cross-thread drops!
    let readback = client.read_one(keep_alive.clone()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    assert_eq!(&readback[..], keep_pattern.as_slice(), "keep_alive slab corrupted after Nano drops");
    eprintln!("DROP_TEST keep_alive_readback 4 MiB BIT-EXACT OK");

    // 3. Early Err path witness (matches Loader::upload_timed guard bound before vectors/matrices)
    let err_res: Result<()> = (|| {
        let g = Gpu(client.clone());
        let _upload_cleanup = CudaPoolCleanupGuard::new(&g.0);
        let mut partial_vecs = Vec::new();
        for _ in 0..4 {
            partial_vecs.push(g.buf(32 << 20));
        }
        let (mid_in, _) = usage_a();
        assert!(mid_in >= base_in + (128 << 20));
        anyhow::bail!("simulated mid-upload error before DeviceModel exists");
    })();
    assert!(err_res.is_err());
    let (after_err_in, after_err_res) = usage_a();
    eprintln!("DROP_TEST after_early_err_cleanup: in_use={after_err_in} reserved={after_err_res}");
    assert_eq!(after_err_in, base_in);
    assert_eq!(after_err_res, base_res);

    // 4. Scaled BF16->MXFP8 packing transient cleanup (matches Loader::upload_timed per-batch loop)
    {
        let g = Gpu(client.clone());
        let _guard = CudaPoolCleanupGuard::new(&g.0);
        let bf_bytes = vec![0x3cu8; 4096 * 3072 * 2];
        let sc_bytes = vec![0u8; 4096 * (3072 / 32) * 4];
        let mut kept = Vec::new();
        let mut peak_overshoot = 0u64;
        for _ in 0..8 {
            let h = g.upload(&bf_bytes);
            let sc = g.upload(&sc_bytes);
            let (w, s) = g.pack(&h, 4096 * 3072, Some(&sc));
            drop(h);
            drop(sc);
            g.0.memory_cleanup();
            kept.push((w, s));
            let (ci, cr) = usage_a();
            peak_overshoot = peak_overshoot.max(cr.saturating_sub(ci));
        }
        let (end_in, end_res) = usage_a();
        let end_overshoot = end_res.saturating_sub(end_in);
        eprintln!(
            "DROP_TEST pack_cleanup_8x(4096x3072): end_in={end_in} end_res={end_res} end_overshoot={end_overshoot} peak_overshoot={peak_overshoot}"
        );
        assert!(end_overshoot <= (16 << 20), "per-batch memory_cleanup left >16 MiB overshoot: {end_overshoot}");
    }
    let (after_pack_in, after_pack_res) = usage_a();
    assert_eq!(after_pack_in, base_in);
    assert_eq!(after_pack_res, base_res);
    let readback2 = client.read_one(keep_alive).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    assert_eq!(&readback2[..], keep_pattern.as_slice());
    client.memory_cleanup();
    eprintln!("DROP_TEST all_checks_clean OK");
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn bench_nano_prefill_breakdown_gb10() -> Result<()> {
    use std::time::Instant;
    let client = CudaRuntime::client(&CudaDevice::default());
    client.memory_cleanup();

    // PHASE A: 44-layer fixture_with_vision component breakdown at rows=1024
    {
        let m = fixture_with_vision();
        let g = &m.g;
        let sync_buf = g.buf(4);
        let sync = || {
            let _ = g.0.read_one(sync_buf.clone()).unwrap();
        };

        // 1. Full 44L prefill_1024
        let mut s = m.session(4096)?;
        let ids: Vec<u32> = (0..1024).map(|i| ((i * 37 + 5) % 256) as u32).collect();
        let _ = s.append(&ids)?;
        sync();
        let mut t_full = Vec::new();
        for _ in 0..3 {
            s.reset()?;
            sync();
            let t0 = Instant::now();
            let _ = s.append(&ids)?;
            sync();
            t_full.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        t_full.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "PHASE_A full_prefill_1024 (44L): median={:.2} ms ({:.1} tok/s, all={:.2?})",
            t_full[1],
            1024e3 / t_full[1],
            t_full
        );
        drop(s);

        let rows = 1024usize;
        let x_bf = g.buf(rows * 3072 * 2);
        let x_wide = g.buf(rows * 9216 * 2);
        g.run("zero_u32", (rows * 3072 / 2).div_ceil(256), 1, 256, &[&x_bf], &[rows * 3072 / 2]);
        g.run("zero_u32", (rows * 9216 / 2).div_ceil(256), 1, 256, &[&x_wide], &[rows * 9216 / 2]);

        // 2. 28x moe() (full) and 28x routed() (alone, uniform routes)
        let mut route_bytes = vec![0u8; rows * 80];
        let mut rng = 0x517cc1b727220a95u64;
        for tok in 0..rows {
            let mut chosen = [0u32; 10];
            for sl in 0..10 {
                loop {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let e = ((rng >> 33) as u32) % 512;
                    if !chosen[..sl].contains(&e) {
                        chosen[sl] = e;
                        break;
                    }
                }
            }
            let base = tok * 80;
            for sl in 0..10 {
                route_bytes[base + sl * 4..base + sl * 4 + 4].copy_from_slice(&chosen[sl].to_le_bytes());
                route_bytes[base + 40 + sl * 4..base + 40 + sl * 4 + 4].copy_from_slice(&0.1f32.to_le_bytes());
            }
        }
        let routes_h = g.upload(&route_bytes);
        let x_down = g.buf(rows * 768 * 2);
        g.run("zero_u32", (rows * 768 / 2).div_ceil(256), 1, 256, &[&x_down], &[rows * 768 / 2]);
        // Warmup
        let _ = m.moe("layers.5", &x_bf, &x_bf, rows);
        let _ = m.routed("layers.5", &x_down, &routes_h, rows);
        sync();
        let mut t_moe = Vec::new();
        let mut t_routed = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..28 {
                let _ = m.moe("layers.5", &x_bf, &x_bf, rows);
            }
            sync();
            t_moe.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            for _ in 0..28 {
                let _ = m.routed("layers.5", &x_down, &routes_h, rows);
            }
            sync();
            t_routed.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        t_moe.sort_by(|a, b| a.total_cmp(b));
        t_routed.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "PHASE_A 28x moe_1024 (tied): median={:.2} ms | 28x routed_1024 (tied, uniform): median={:.2} ms",
            t_moe[1], t_routed[1]
        );

        // 3. 32x product() full + 32x product kernel alone + 96x conv_batch alone
        let p_state = [
            g.buf(3072 * 3 * 2),
            g.buf(9216 * 3 * 2),
            g.buf(4608 * 3 * 2),
            g.buf(1536 * 128 * 4),
        ];
        for (h, bytes) in p_state.iter().zip([3072 * 6, 9216 * 6, 4608 * 6, 1536 * 128 * 4]) {
            let words = bytes / 4;
            g.run("zero_u32", words.div_ceil(256), 1, 256, &[h], &[words]);
        }
        let span = Span { offset: 0, len: rows, pos: 0 };
        let parts = [(span, p_state.as_slice(), None)];
        let _ = m.product("layers.0.attention", &x_bf, &parts, rows);
        sync();
        let mut t_prod_full = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..32 {
                let _ = m.product("layers.0.attention", &x_bf, &parts, rows);
            }
            sync();
            t_prod_full.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        t_prod_full.sort_by(|a, b| a.total_cmp(b));

        // Clean matched BEFORE (stock product 192x256) vs AFTER (product_prefill 48x512)
        // on identical initialized finite inputs with state reset between arms!
        {
            let to_bytes = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let cq = g.upload(&to_bytes(&make_bf16_vec(5101, rows * 3072, 1.1)));
            let ck = g.upload(&to_bytes(&make_bf16_vec(5102, rows * 9216, 1.0)));
            let cv = g.upload(&to_bytes(&make_bf16_vec(5103, rows * 4608, 0.9)));
            let wd = g.upload(&to_bytes(&make_bf16_vec(5104, rows * 24, 0.6)));
            let wb = g.upload(&to_bytes(&make_bf16_vec(5105, rows * 72, 0.7)));
            let wg = g.upload(&to_bytes(&make_bf16_vec(5106, rows * 1536, 0.8)));
            let out_p = g.buf(rows * 3072);
            let st_init: Vec<u8> = (0..(1536 * 128))
                .map(|i| (((i * 2654435761usize) >> 16) % 1000) as f32 * 1e-3 - 0.5)
                .flat_map(|x| x.to_le_bytes())
                .collect();
            let st_src = g.upload(&st_init);
            let st_work = g.buf(1536 * 128 * 4);
            let a_log = &m.vectors["layers.0.attention.decay.A_log"];
            let dt_bias = &m.vectors["layers.0.attention.decay.dt_bias"];
            for &r_cnt in &[128usize, 1024usize] {
                let mut t_old = Vec::new();
                let mut t_new = Vec::new();
                g.run("copy_u32", (1536 * 128).div_ceil(256), 1, 256, &[&st_src, &st_work], &[1536 * 128, 0]);
                g.run("product", 192, 1, 256, &[&cq, &ck, &cv, &wd, &wb, a_log, dt_bias, &wg, &st_work, &out_p], &[r_cnt]);
                g.run("copy_u32", (1536 * 128).div_ceil(256), 1, 256, &[&st_src, &st_work], &[1536 * 128, 0]);
                g.run("product_prefill", 48, 1, 512, &[&cq, &ck, &cv, &wd, &wb, a_log, dt_bias, &wg, &st_work, &out_p], &[r_cnt]);
                sync();
                for _ in 0..3 {
                    g.run("copy_u32", (1536 * 128).div_ceil(256), 1, 256, &[&st_src, &st_work], &[1536 * 128, 0]);
                    sync();
                    let t0 = Instant::now();
                    for _ in 0..32 {
                        g.run("product", 192, 1, 256, &[&cq, &ck, &cv, &wd, &wb, a_log, dt_bias, &wg, &st_work, &out_p], &[r_cnt]);
                    }
                    sync();
                    t_old.push(t0.elapsed().as_secs_f64() * 1e3);

                    g.run("copy_u32", (1536 * 128).div_ceil(256), 1, 256, &[&st_src, &st_work], &[1536 * 128, 0]);
                    sync();
                    let t1 = Instant::now();
                    for _ in 0..32 {
                        g.run("product_prefill", 48, 1, 512, &[&cq, &ck, &cv, &wd, &wb, a_log, dt_bias, &wg, &st_work, &out_p], &[r_cnt]);
                    }
                    sync();
                    t_new.push(t1.elapsed().as_secs_f64() * 1e3);
                }
                t_old.sort_by(|a, b| a.total_cmp(b));
                t_new.sort_by(|a, b| a.total_cmp(b));
                eprintln!(
                    "MATCHED_PRODUCT_32L rows={r_cnt}: stock(192x256)={:.2} ms -> product_prefill(48x512)={:.2} ms (speedup={:.2}x)",
                    t_old[1], t_new[1], t_old[1] / t_new[1]
                );
            }
        }
        eprintln!("PHASE_A 32x product_full_1024: median={:.2} ms", t_prod_full[1]);

        // 4. 4x dense_mlp + 101x read_wide_norm + 101x write_wide
        let mut t_dmlp = Vec::new();
        let mut t_wide = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..4 {
                let h = m.project_rows("layers.1.ffn.ffn.w1", &x_bf, rows, true);
                let _ = m.project_rows("layers.1.ffn.ffn.w2", &h, rows, false);
            }
            sync();
            t_dmlp.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            for _ in 0..101 {
                let y = m.read(&x_wide, "wide_residual_readout.read_logit", "norm.weight", rows);
                m.write(&x_wide, "layers.0.attention_connection.writer", &y, rows);
            }
            sync();
            t_wide.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        t_dmlp.sort_by(|a, b| a.total_cmp(b));
        t_wide.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "PHASE_A 4x dense_mlp_1024: median={:.2} ms | 101x (read_wide_norm+write_wide)_1024: median={:.2} ms",
            t_dmlp[1], t_wide[1]
        );
    }
    client.memory_cleanup();

    // PHASE B: REAL COLD-DRAM 512-expert MXFP4 bank (1.71 GB total, >> L2) at prefill batch sizes
    {
        let g = Gpu(client.clone());
        let sync_buf = g.buf(4);
        let sync = || {
            let _ = g.0.read_one(sync_buf.clone()).unwrap();
        };
        let n1 = 4096usize;
        let k1 = 768usize;
        let n2 = 768usize;
        let k2 = 4096usize;
        let e_tot = 512usize;
        let pat_w: Vec<u8> = (0..(n1 * k1 / 2)).map(|i| ((i * 73 + 17) & 0xff) as u8).collect();
        let pat_s: Vec<u8> = (0..(n1 * k1 / 32)).map(|i| (124 + (i % 7)) as u8).collect();
        let pat_w_h = g.upload(&pat_w);
        let pat_s_h = g.upload(&pat_s);
        let w1_h = g.buf(e_tot * n1 * k1 / 2);
        let w1s_h = g.buf(e_tot * n1 * k1 / 32);
        let w2_h = g.buf(e_tot * n2 * k2 / 2);
        let w2s_h = g.buf(e_tot * n2 * k2 / 32);
        let w_words = n1 * k1 / 8;
        let s_words = n1 * k1 / 128;
        for e in 0..e_tot {
            g.run("copy_u32_range", 256, 1, 256, &[&pat_w_h, &w1_h], &[w_words, 0, e * w_words]);
            g.run("copy_u32_range", 64, 1, 256, &[&pat_s_h, &w1s_h], &[s_words, 0, e * s_words]);
            g.run("copy_u32_range", 256, 1, 256, &[&pat_w_h, &w2_h], &[w_words, 0, e * w_words]);
            g.run("copy_u32_range", 64, 1, 256, &[&pat_s_h, &w2s_h], &[s_words, 0, e * s_words]);
        }
        let offsets = g.buf(1026 * 4);
        let pairs = g.buf(1024 * 10 * 4);
        let xq = g.buf(1024 * k1);
        let xs = g.buf(1024 * k1 / 32);
        let mq = g.buf(1024 * 10 * n1);
        let ms = g.buf(1024 * 10 * n1 / 32);
        let y_out = g.buf(1024 * 10 * n2 * 4);
        let x_bf_init = g.upload(&make_bf16_vec(5201, 1024 * k1, 1.0).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let (xq, xs) = g.pack(&x_bf_init, 1024 * k1, None);

        let make_counts_routes = |counts: &[usize]| -> Vec<u8> {
            let mut flat = Vec::with_capacity(10240);
            for (e, &c) in counts.iter().enumerate() {
                for _ in 0..c {
                    flat.push(e as u32);
                }
            }
            assert_eq!(flat.len(), 10240);
            let mut out = vec![0u8; 1024 * 80];
            for (pos, &e) in flat.iter().enumerate() {
                let row = pos % 1024;
                let sl = pos / 1024;
                let base = row * 80;
                out[base + sl * 4..base + sl * 4 + 4].copy_from_slice(&e.to_le_bytes());
                out[base + 40 + sl * 4..base + 40 + sl * 4 + 4].copy_from_slice(&0.1f32.to_le_bytes());
            }
            out
        };
        let mut pisib_a = Vec::with_capacity(512);
        pisib_a.push(1024usize);
        pisib_a.extend(std::iter::repeat(19usize).take(18));
        pisib_a.extend(std::iter::repeat(18usize).take(493));
        let mut pisib_b = Vec::with_capacity(512);
        pisib_b.extend(std::iter::repeat(97usize).take(2));
        pisib_b.extend(std::iter::repeat(96usize).take(13));
        pisib_b.extend(std::iter::repeat(18usize).take(349));
        pisib_b.extend(std::iter::repeat(17usize).take(148));
        let astra_a_counts = vec![20usize; 512];
        let mut astra_b_counts = vec![24usize; 256];
        astra_b_counts.extend(std::iter::repeat(16usize).take(256));

        let mut cases: Vec<(&str, usize, usize, Vec<u8>)> = Vec::new();
        for &(label, rows, skewed) in &[
            ("r32_unif", 32usize, false),
            ("r128_unif", 128usize, false),
            ("r1024_unif", 1024usize, false),
            ("r1024_skew", 1024usize, true),
        ] {
            let mut rbytes = vec![0u8; rows * 80];
            let mut rng = 0x9e3779b97f4a7c15u64 ^ (rows as u64);
            let mut active_set = std::collections::BTreeSet::new();
            for tok in 0..rows {
                let mut chosen = [0u32; 10];
                for sl in 0..10 {
                    loop {
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let e = if skewed && sl < 5 {
                            ((rng >> 33) as u32) % 16
                        } else {
                            ((rng >> 33) as u32) % 512
                        };
                        if !chosen[..sl].contains(&e) {
                            chosen[sl] = e;
                            active_set.insert(e);
                            break;
                        }
                    }
                }
                let base = tok * 80;
                for sl in 0..10 {
                    rbytes[base + sl * 4..base + sl * 4 + 4].copy_from_slice(&chosen[sl].to_le_bytes());
                    rbytes[base + 40 + sl * 4..base + 40 + sl * 4 + 4].copy_from_slice(&0.1f32.to_le_bytes());
                }
            }
            cases.push((label, rows, active_set.len(), rbytes));
        }
        cases.push(("astra_A_1024t", 1024, 512, make_counts_routes(&astra_a_counts)));
        cases.push(("astra_B_768t", 1024, 512, make_counts_routes(&astra_b_counts)));
        cases.push(("pisib_A_tail16", 1024, 512, make_counts_routes(&pisib_a)));
        cases.push(("pisib_B_tail2", 1024, 512, make_counts_routes(&pisib_b)));
        let mut pisib_a_last = pisib_a.clone();
        pisib_a_last.reverse();
        cases.push(("pisib_A_tail16_last", 1024, 512, make_counts_routes(&pisib_a_last)));

        for (label, rows, active_cnt, rbytes) in cases {
            let rt_h = g.upload(&rbytes);
            let max_active = (rows * 10).min(512);
            let gb_half = (active_cnt * n1 * k1 * 17 / 32) as f64 / 1e9;
            g.run("bucket_routes", 1, 1, 256, &[&rt_h, &offsets, &pairs], &[rows]);
            g.run("linear_moe_w1_pack", n1.div_ceil(64), max_active, 256, &[&xq, &xs, &w1_h, &w1s_h, &offsets, &pairs, &mq, &ms], &[k1, n1]);
            g.run("linear_moe_w2", n2.div_ceil(64), max_active, 256, &[&mq, &ms, &w2_h, &w2s_h, &offsets, &pairs, &y_out], &[k2, n2]);
            sync();

            let mut t_w1 = Vec::new();
            let mut t_w2 = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                g.run("linear_moe_w1_pack", n1.div_ceil(64), max_active, 256, &[&xq, &xs, &w1_h, &w1s_h, &offsets, &pairs, &mq, &ms], &[k1, n1]);
                sync();
                t_w1.push(t0.elapsed().as_secs_f64() * 1e3);

                let t1 = Instant::now();
                g.run("linear_moe_w2", n2.div_ceil(64), max_active, 256, &[&mq, &ms, &w2_h, &w2s_h, &offsets, &pairs, &y_out], &[k2, n2]);
                sync();
                t_w2.push(t1.elapsed().as_secs_f64() * 1e3);
            }
            t_w1.sort_by(|a, b| a.total_cmp(b));
            t_w2.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "PHASE_B COLD_MOE {label} (active={active_cnt}): w1={:.2}ms/L ({:.1}ms/28L, {:.1} GB/s) | w2={:.2}ms/L ({:.1}ms/28L, {:.1} GB/s) | sum28L={:.1}ms",
                t_w1[2], t_w1[2] * 28.0, gb_half / (t_w1[2] * 1e-3),
                t_w2[2], t_w2[2] * 28.0, gb_half / (t_w2[2] * 1e-3),
                (t_w1[2] + t_w2[2]) * 28.0
            );
        }
    }
    client.memory_cleanup();
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn prefill_product_and_moe_smem_exact_gb10() -> Result<()> {
    let client = CudaRuntime::client(&CudaDevice::default());
    client.memory_cleanup();
    let g = Gpu(client.clone());

    // 1. product_prefill vs product 0-ULP bit-exact across rows = 16, 17, 131 (both out and final state)
    for &rows in &[16usize, 17, 131] {
        let q_u16 = make_bf16_vec(8100 + rows as u32, rows * 3072, 1.3);
        let k_u16 = make_bf16_vec(8200 + rows as u32, rows * 9216, 1.1);
        let v_u16 = make_bf16_vec(8300 + rows as u32, rows * 4608, 0.9);
        let d_u16 = make_bf16_vec(8400 + rows as u32, rows * 24, 0.8);
        let b_u16 = make_bf16_vec(8500 + rows as u32, rows * 72, 0.7);
        let g_u16 = make_bf16_vec(8600 + rows as u32, rows * 1536, 1.0);
        let al_u16 = make_bf16_vec(8700, 24, 0.5);
        let db_u16 = make_bf16_vec(8800, 24, 0.3);
        let st_f32: Vec<f32> = (0..(1536 * 128))
            .map(|i| (((i * 2654435761usize) >> 16) % 1000) as f32 * 1e-3 - 0.5)
            .collect();
        let to_bytes = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let st_bytes: Vec<u8> = st_f32.iter().flat_map(|x| x.to_le_bytes()).collect();

        let q = g.upload(&to_bytes(&q_u16));
        let k = g.upload(&to_bytes(&k_u16));
        let v = g.upload(&to_bytes(&v_u16));
        let wd = g.upload(&to_bytes(&d_u16));
        let wb = g.upload(&to_bytes(&b_u16));
        let wg = g.upload(&to_bytes(&g_u16));
        let al = g.upload(&to_bytes(&al_u16));
        let db = g.upload(&to_bytes(&db_u16));
        let st_ref = g.upload(&st_bytes);
        let st_new = g.upload(&st_bytes);
        let out_ref = g.buf(rows * 3072);
        let out_new = g.buf(rows * 3072);

        g.run("product", 192, 1, 256, &[&q, &k, &v, &wd, &wb, &al, &db, &wg, &st_ref, &out_ref], &[rows]);
        g.run("product_prefill", 48, 1, 512, &[&q, &k, &v, &wd, &wb, &al, &db, &wg, &st_new, &out_new], &[rows]);

        let ob_ref = g.0.read_one(out_ref).unwrap();
        let ob_new = g.0.read_one(out_new).unwrap();
        assert_eq!(ob_ref[..rows * 3072], ob_new[..rows * 3072], "product_prefill out mismatch rows={rows}");
        let sb_ref = g.0.read_one(st_ref).unwrap();
        let sb_new = g.0.read_one(st_new).unwrap();
        assert_eq!(sb_ref[..1536 * 128 * 4], sb_new[..1536 * 128 * 4], "product_prefill state mismatch rows={rows}");
        eprintln!("PRODUCT_PREFILL_EXACT rows={rows}: out=0-ULP state=0-ULP OK");
    }

    // 2. linear_moe_w1_pack & linear_moe_w2 K_STEP=128 SMEM path vs exact linear_moe_w1_pack_small / linear_moe_w2_small
    //    across real (k1=768,n1=4096 / k2=4096,n2=768) and half-block (k1=128,n1=96 / k2=128,n2=131 odd-N)
    //    and multi-pass rem=67 (>64) & rem=17!
    for &(label, rows, k1, n1, n2) in &[
        ("k64_fallback_rem19", 19usize, 64usize, 96usize, 131usize),
        ("half_block_odd_n_rem67", 67usize, 128usize, 96usize, 131usize),
        ("real_dims_rem19", 19usize, 768usize, 4096usize, 768usize),
    ] {
        let e_tot = 4usize;
        let x_u16 = make_bf16_vec(9100 + rows as u32, rows * k1, 1.5);
        let x_h = g.upload(&x_u16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let (xq, xs) = g.pack(&x_h, rows * k1, None);
        let w1_bytes: Vec<u8> = (0..(e_tot * n1 * k1 / 2)).map(|i| ((i * 73 + 17) & 0xff) as u8).collect();
        let w1s_bytes: Vec<u8> = (0..(e_tot * n1 * k1 / 32)).map(|i| (124 + (i % 7)) as u8).collect();
        let w2_bytes: Vec<u8> = (0..(e_tot * n2 * n1 / 2)).map(|i| ((i * 41 + 29) & 0xff) as u8).collect();
        let w2s_bytes: Vec<u8> = (0..(e_tot * n2 * n1 / 32)).map(|i| (124 + (i % 7)) as u8).collect();
        let w1_h = g.upload(&w1_bytes);
        let w1s_h = g.upload(&w1s_bytes);
        let w2_h = g.upload(&w2_bytes);
        let w2s_h = g.upload(&w2s_bytes);

        let mut rbytes = vec![0u8; rows * 80];
        for r in 0..rows {
            let base = r * 80;
            for sl in 0..10 {
                // Route slot 0 to expert 0 for all `rows` tokens (so expert 0 hits rem=rows=67 > 64!),
                // and remaining slots across experts 1..3.
                let e = if sl == 0 { 0u32 } else { 1 + ((r + sl) % 3) as u32 };
                rbytes[base + sl * 4..base + sl * 4 + 4].copy_from_slice(&e.to_le_bytes());
                rbytes[base + 40 + sl * 4..base + 40 + sl * 4 + 4].copy_from_slice(&0.1f32.to_le_bytes());
            }
        }
        let rt_h = g.upload(&rbytes);
        let offsets = g.buf(1026 * 4);
        let pairs = g.buf(rows * 10 * 4);
        g.run("bucket_routes", 1, 1, 256, &[&rt_h, &offsets, &pairs], &[rows]);

        let mq_smem = g.buf(rows * 10 * n1);
        let ms_smem = g.buf(rows * 10 * n1 / 32);
        let mq_ref = g.buf(rows * 10 * n1);
        let ms_ref = g.buf(rows * 10 * n1 / 32);
        g.run("linear_moe_w1_pack", n1.div_ceil(64), e_tot, 256, &[&xq, &xs, &w1_h, &w1s_h, &offsets, &pairs, &mq_smem, &ms_smem], &[k1, n1]);
        g.run("linear_moe_w1_pack_small", n1 / 32, e_tot, 256, &[&xq, &xs, &w1_h, &w1s_h, &offsets, &pairs, &mq_ref, &ms_ref], &[k1, n1]);

        let mq_s_b = g.0.read_one(mq_smem.clone()).unwrap();
        let mq_r_b = g.0.read_one(mq_ref.clone()).unwrap();
        let ms_s_b = g.0.read_one(ms_smem.clone()).unwrap();
        let ms_r_b = g.0.read_one(ms_ref.clone()).unwrap();
        let mut diff_ms = 0usize;
        for (&a, &b) in ms_s_b[..rows * 10 * n1 / 32].iter().zip(&ms_r_b[..rows * 10 * n1 / 32]) {
            if a != b { diff_ms += 1; }
        }
        assert_eq!(diff_ms, 0, "moe w1 ms mismatch {label}: {diff_ms}");
        let mut diff_mq = 0usize;
        for (&a, &b) in mq_s_b[..rows * 10 * n1].iter().zip(&mq_r_b[..rows * 10 * n1]) {
            if a != b { diff_mq += 1; }
        }
        assert!(diff_mq <= (rows * 10 * n1) / 500, "moe w1 mq mismatch {label}: {diff_mq}");

        // w2: only if n1 (k2) is divisible by 32
        if n1 % 32 == 0 {
            let y_smem = g.buf(rows * 10 * n2 * 4);
            let y_ref = g.buf(rows * 10 * n2 * 4);
            g.run("linear_moe_w2", n2.div_ceil(64), e_tot, 256, &[&mq_smem, &ms_smem, &w2_h, &w2s_h, &offsets, &pairs, &y_smem], &[n1, n2]);
            g.run("linear_moe_w2_small", n2.div_ceil(8), e_tot, 256, &[&mq_smem, &ms_smem, &w2_h, &w2s_h, &offsets, &pairs, &y_ref], &[n1, n2]);
            let ys_b = g.0.read_one(y_smem).unwrap();
            let yr_b = g.0.read_one(y_ref).unwrap();
            let ys: Vec<f32> = ys_b[..rows * 10 * n2 * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let yr: Vec<f32> = yr_b[..rows * 10 * n2 * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let (cos, max_abs) = cosine_and_max_abs(&ys, &yr);
            let max_mag = yr.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            assert!(cos > 0.9999999 && max_abs <= 1e-3 * max_mag.max(1.0), "moe w2 mismatch {label}: cos={cos} max_abs={max_abs} max_mag={max_mag}");
            eprintln!("MOE_SMEM_EXACT {label}: w1_ms_diff={diff_ms} w1_mq_diff={diff_mq} w2_cos={cos:.7} w2_max_abs={max_abs:.2e} OK");
        }
    }
    client.memory_cleanup();
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn split_plane_sparse_crossing_and_long_prefill_gb10() -> Result<()> {
    use std::time::Instant;
    let client = CudaRuntime::client(&CudaDevice::default());
    client.memory_cleanup();
    let g = Gpu(client.clone());
    let sync_buf = g.buf(4);
    let sync = || {
        let _ = g.0.read_one(sync_buf.clone()).unwrap();
    };

    let mut rng = 0x243f6a8885a308d3u64;
    let mut next_u32 = || -> u32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 32) as u32
    };
    let max_pos = 786_432usize;
    let rows_max = 1024usize;
    let sub = SPARSE_SCORE_SUBBATCH;
    let cap = max_pos + rows_max;
    let tile_rows = 4096usize;
    let mut ik_code_tile = vec![0u8; tile_rows * 128];
    for b in &mut ik_code_tile {
        *b = (next_u32() & 0x7e) as u8 | (((next_u32() & 1) as u8) << 7);
    }
    let mut ik_scale_all = vec![0u8; cap * 4];
    for i in 0..cap {
        let u = next_u32();
        let s_f = 0.02f32 + ((u & 0x00ff_ffff) as f32) * (0.20f32 / 16_777_216.0f32);
        ik_scale_all[i * 4..i * 4 + 4].copy_from_slice(&s_f.to_le_bytes());
    }
    let ik_c_t = g.upload(&ik_code_tile);
    let ik_code = g.buf(cap * 128);
    let ik_scale = g.upload(&ik_scale_all);
    for t in 0..cap.div_ceil(tile_rows) {
        let r_start = t * tile_rows;
        let r_cnt = (cap - r_start).min(tile_rows);
        g.run("copy_u32_range", 256, 1, 256, &[&ik_c_t, &ik_code], &[r_cnt * 32, 0, r_start * 32]);
    }
    drop(ik_c_t);

    let mut qc_bytes = vec![0u8; rows_max * 512];
    let mut qw_bytes = vec![0u8; rows_max * 16];
    for b in &mut qc_bytes {
        *b = (next_u32() & 0x3e) as u8 | (((next_u32() & 1) as u8) << 7);
    }
    for i in 0..(rows_max * 4) {
        let w = 0.25f32 + ((next_u32() % 100) as f32) * 1e-3;
        qw_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let q_code = g.upload(&qc_bytes);
    let qw = g.upload(&qw_bytes);
    let max_stride = cap.next_multiple_of(8);
    let (scores_hi, scores_lo) = g.split_scores(sub, max_stride);
    let ids_a = g.buf(sub * 2048 * 4);
    let ids_b = g.buf(sub * 2048 * 4);
    sync();

    for &(label, start_pos, prefix_len, rows) in &[
        ("astra_2041_pref2039_r73", 2041usize, 2039usize, 73usize),
        ("pisib_2045_pref2045_r71", 2045usize, 2045usize, 71usize),
        ("pisib_2045_pref2045_r72", 2045usize, 2045usize, 72usize),
        ("pisib_2045_pref2045_r73", 2045usize, 2045usize, 73usize),
        ("pisib_131008_r72", 131_008usize, 131_000usize, 72usize),
    ] {
        let mut off = 0usize;
        while off < rows {
            let s = (rows - off).min(sub);
            let valid_len = start_pos + off + s;
            let stride = valid_len.next_multiple_of(8);
            g.index_scores(&q_code, &qw, &ik_code, &ik_scale, &scores_hi, &scores_lo, start_pos + off, stride, s, off, 0, valid_len);
            g.choose(&scores_hi, &scores_lo, &ids_a, start_pos + off, stride, s);
            let n_bytes = s * stride * 2;
            let hi_view = scores_hi.clone().offset_end(scores_hi.size_in_used() - n_bytes as u64);
            let lo_view = scores_lo.clone().offset_end(scores_lo.size_in_used() - n_bytes as u64);
            let ref_hi = g.0.read_one(hi_view.clone()).unwrap();
            let ref_lo = g.0.read_one(lo_view.clone()).unwrap();
            let poison_hi: Vec<u8> = ref_hi.iter().map(|&b| !b).collect();
            let poison_lo: Vec<u8> = ref_lo.iter().map(|&b| !b).collect();
            let p_hi = g.upload(&poison_hi);
            let p_lo = g.upload(&poison_lo);
            g.run("copy_u32_range", 256, 1, 256, &[&p_hi, &scores_hi], &[n_bytes / 4, 0, 0]);
            g.run("copy_u32_range", 256, 1, 256, &[&p_lo, &scores_lo], &[n_bytes / 4, 0, 0]);
            drop(p_hi);
            drop(p_lo);
            let pref_c = ik_code.clone().offset_end(ik_code.size_in_used() - (prefix_len * 128) as u64);
            let pref_s = ik_scale.clone().offset_end(ik_scale.size_in_used() - (prefix_len * 4) as u64);
            let priv_c = ik_code.clone().offset_start((prefix_len * 128) as u64);
            let priv_s = ik_scale.clone().offset_start((prefix_len * 4) as u64);
            g.index_scores(&q_code, &qw, &pref_c, &pref_s, &scores_hi, &scores_lo, prefix_len, stride, s, off, 0, prefix_len);
            g.index_scores(&q_code, &qw, &priv_c, &priv_s, &scores_hi, &scores_lo, start_pos + off, stride, s, off, prefix_len, valid_len - prefix_len);
            g.choose(&scores_hi, &scores_lo, &ids_b, start_pos + off, stride, s);
            let got_hi = g.0.read_one(hi_view).unwrap();
            let got_lo = g.0.read_one(lo_view).unwrap();
            let ba = g.0.read_one(ids_a.clone()).unwrap();
            let bb = g.0.read_one(ids_b.clone()).unwrap();
            for r in 0..s {
                let valid_r = start_pos + off + r + 1;
                let s0 = r * stride * 2;
                assert_eq!(ref_hi[s0..s0 + valid_r * 2], got_hi[s0..s0 + valid_r * 2], "split-prefix hi16 mismatch {label} off={off} r={r}");
                assert_eq!(ref_lo[s0..s0 + valid_r * 2], got_lo[s0..s0 + valid_r * 2], "split-prefix lo16 mismatch {label} off={off} r={r}");
                let n_r = valid_r.min(2048);
                let b0 = r * 2048 * 4;
                assert_eq!(ba[b0..b0 + n_r * 4], bb[b0..b0 + n_r * 4], "split-prefix ids mismatch {label} off={off} r={r}");
            }
            off += s;
        }
        eprintln!("SPLIT_PREFIX_CROSSING {label}: poisoned hi16/lo16 + ids 0-ULP bit-exact OK");
    }

    for &pos in &[131_072usize, 393_216usize, 786_432usize] {
        let n_sub = rows_max / sub;
        let run_pipe = || {
            for sb in 0..n_sub {
                let off = sb * sub;
                let valid = pos + off + sub;
                let stride = valid.next_multiple_of(8);
                g.index_scores(&q_code, &qw, &ik_code, &ik_scale, &scores_hi, &scores_lo, pos + off, stride, sub, off, 0, valid);
                g.choose(&scores_hi, &scores_lo, &ids_a, pos + off, stride, sub);
            }
        };
        run_pipe();
        sync();
        let mut t_idx = Vec::new();
        let mut t_ch = Vec::new();
        let mut t_pipe = Vec::new();
        for _ in 0..3 {
            let (mut si, mut sc) = (0.0, 0.0);
            for sb in 0..n_sub {
                let off = sb * sub;
                let valid = pos + off + sub;
                let stride = valid.next_multiple_of(8);
                let t0 = Instant::now();
                g.index_scores(&q_code, &qw, &ik_code, &ik_scale, &scores_hi, &scores_lo, pos + off, stride, sub, off, 0, valid);
                sync();
                si += t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                g.choose(&scores_hi, &scores_lo, &ids_a, pos + off, stride, sub);
                sync();
                sc += t1.elapsed().as_secs_f64() * 1e3;
            }
            t_idx.push(si);
            t_ch.push(sc);
            let t2 = Instant::now();
            run_pipe();
            sync();
            t_pipe.push(t2.elapsed().as_secs_f64() * 1e3);
        }
        t_idx.sort_by(|a, b| a.total_cmp(b));
        t_ch.sort_by(|a, b| a.total_cmp(b));
        t_pipe.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "FINAL_SPLIT_1024 pos={pos}: pipe={:.2}ms ({:.1}ms/8L; idx={:.1} ch={:.1})",
            t_pipe[1], t_pipe[1] * 8.0, t_idx[1] * 8.0, t_ch[1] * 8.0
        );

        let s4 = 4usize;
        let valid4 = pos + s4;
        let stride4 = valid4.next_multiple_of(8);
        let mut t4 = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            g.index_scores(&q_code, &qw, &ik_code, &ik_scale, &scores_hi, &scores_lo, pos, stride4, s4, 0, 0, valid4);
            g.choose(&scores_hi, &scores_lo, &ids_a, pos, stride4, s4);
            sync();
            t4.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        t4.sort_by(|a, b| a.total_cmp(b));
        eprintln!("FINAL_SPLIT_DEC4 pos={pos}: {:.3}ms ({:.2}ms/8L)", t4[2], t4[2] * 8.0);
    }
    client.memory_cleanup();
    Ok(())
}


#[test]
#[ignore = "GB10"]
fn grouped_medium_smem_exact_and_sentinel_gb10() -> Result<()> {
    let m = fixture_with_vision();
    let g = &m.g;

    let make_bf16_buf = |seed: u32, len: usize| -> Handle {
        let mut s = seed as u64 | 1;
        let mut bytes = vec![0u8; len * 2];
        for chunk in bytes.chunks_exact_mut(2) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (((s >> 33) as i32 % 2001) as f32) * 0.0005 - 0.5;
            chunk.copy_from_slice(&f32_to_bf16_rn(v).to_le_bytes());
        }
        g.upload(&bytes)
    };
    let make_mxfp8 = |seed: u32, rows: usize, k: usize, subnormal_row: Option<usize>| -> (Handle, Handle) {
        let mut s = seed as u64 | 1;
        let mut q = vec![0u8; rows * k];
        for b in &mut q {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let raw = (s >> 56) as u8;
            *b = if (raw & 0x7f) == 0x7f { raw & 0xfe } else { raw };
        }
        let mut sc = vec![0u8; rows * (k / 32)];
        for r in 0..rows {
            for b in 0..(k / 32) {
                if subnormal_row == Some(r) && b == 0 {
                    sc[r * (k / 32) + b] = 0;
                } else {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    sc[r * (k / 32) + b] = 115 + ((s >> 56) as u8 % 14);
                }
            }
        }
        (g.upload(&q), g.upload(&sc))
    };

    // 1. 0-ULP bit-exact parity across all Out x Act, odd n, subnormal UE8M0=0, rows 5..127
    for &(rows, n, k) in &[
        (5usize, 77usize, 64usize),
        (8, 256, 256),
        (12, 3072, 3072),
        (16, 129, 128),
        (17, 77, 128),
        (32, 3072, 3072),
        (64, 131, 256),
        (127, 257, 128),
    ] {
        let m64 = rows > 16;
        let gy = rows.div_ceil(if m64 { 64 } else { 16 });
        let x = make_bf16_buf(101 + rows as u32, rows * k);
        let w = make_bf16_buf(202 + n as u32, n * k);
        for &(tag, old_k, new_k, eb) in &[
            ("f32", if m64 { "dense_m64" } else { "dense" }, if m64 { "dense_m64n64" } else { "dense_m16n64" }, 4usize),
            ("bf", if m64 { "dense_m64_bf" } else { "dense_bf" }, if m64 { "dense_m64n64_bf" } else { "dense_m16n64_bf" }, 2),
            ("act_bf", if m64 { "dense_m64_act_bf" } else { "dense_act_bf" }, if m64 { "dense_m64n64_act_bf" } else { "dense_m16n64_act_bf" }, 2),
        ] {
            let y_old = g.buf(rows * n * eb);
            let y_new = g.buf(rows * n * eb);
            g.run(old_k, n.div_ceil(64), gy, 256, &[&x, &w, &y_old], &[k, n, rows]);
            g.run(new_k, n.div_ceil(64), gy, 256, &[&x, &w, &y_new], &[k, n, rows]);
            assert_eq!(
                g.0.read_one(y_old).unwrap(),
                g.0.read_one(y_new).unwrap(),
                "dense_smem 0-ULP mismatch rows={rows} n={n} k={k} {tag}"
            );
        }
        if k % 128 == 0 {
            let (xq, xs) = make_mxfp8(303 + rows as u32, rows, k, Some(rows - 1));
            let (wq, ws) = make_mxfp8(404 + n as u32, n, k, Some(n - 1));
            for &(tag, old_k, new_k, eb) in &[
                ("f32", if m64 { "linear_mxfp8_m64" } else { "linear_mxfp8" }, if m64 { "linear_mxfp8_m64n64" } else { "linear_mxfp8_m16n64" }, 4usize),
                ("bf", if m64 { "linear_mxfp8_m64_bf" } else { "linear_mxfp8_bf" }, if m64 { "linear_mxfp8_m64n64_bf" } else { "linear_mxfp8_m16n64_bf" }, 2),
                ("act_bf", if m64 { "linear_mxfp8_m64_act_bf" } else { "linear_mxfp8_act_bf" }, if m64 { "linear_mxfp8_m64n64_act_bf" } else { "linear_mxfp8_m16n64_act_bf" }, 2),
            ] {
                let y_old = g.buf(rows * n * eb);
                let y_new = g.buf(rows * n * eb);
                g.run(old_k, n.div_ceil(64), gy, 256, &[&xq, &xs, &wq, &ws, &y_old], &[k, n, rows]);
                g.run(new_k, n.div_ceil(64), gy, 256, &[&xq, &xs, &wq, &ws, &y_new], &[k, n, rows]);
                assert_eq!(
                    g.0.read_one(y_old).unwrap(),
                    g.0.read_one(y_new).unwrap(),
                    "linear_mxfp8_smem 0-ULP mismatch rows={rows} n={n} k={k} {tag}"
                );
            }
        }
    }

    // 2. Odd-N sentinel out-of-bounds write guard for both M_TILES=1 (rows=8) and M_TILES=4 (rows=17)
    const SENTINEL_U32: u32 = 0xDEAD_BEEF;
    for &(rows, n, k, dk, mk) in &[
        (8usize, 17usize, 128usize, "dense_m16n64", "linear_mxfp8_m16n64"),
        (17, 17, 128, "dense_m64n64", "linear_mxfp8_m64n64"),
    ] {
        let gy = rows.div_ceil(if rows > 16 { 64 } else { 16 });
        let init_sentinel = |elems: usize| -> Handle {
            let mut v = vec![0u8; (elems + 1) * 4];
            v[elems * 4..(elems + 1) * 4].copy_from_slice(&SENTINEL_U32.to_le_bytes());
            g.upload(&v)
        };
        let x = make_bf16_buf(701 + rows as u32, rows * k);
        let w = make_bf16_buf(702 + rows as u32, n * k);
        let yd = init_sentinel(rows * n);
        g.run(dk, n.div_ceil(64), gy, 256, &[&x, &w, &yd], &[k, n, rows]);
        let bd = g.0.read_one(yd).unwrap();
        let tail_d = u32::from_le_bytes(bd[rows * n * 4..(rows * n + 1) * 4].try_into().unwrap());
        assert_eq!(tail_d, SENTINEL_U32, "{dk} overwrote odd-N sentinel");

        let (xq, xs) = make_mxfp8(703 + rows as u32, rows, k, Some(0));
        let (wq, ws) = make_mxfp8(704 + rows as u32, n, k, Some(0));
        let ym = init_sentinel(rows * n);
        g.run(mk, n.div_ceil(64), gy, 256, &[&xq, &xs, &wq, &ws, &ym], &[k, n, rows]);
        let bm = g.0.read_one(ym).unwrap();
        let tail_m = u32::from_le_bytes(bm[rows * n * 4..(rows * n + 1) * 4].try_into().unwrap());
        assert_eq!(tail_m, SENTINEL_U32, "{mk} overwrote odd-N sentinel");
    }
    Ok(())
}

#[test]
#[ignore = "reserved CUDA: verifies append_visual_features matches append_image bit-exact and append_visual_impression advances position"]
fn append_visual_features_matches_append_image_and_impression_advances_position() {
    let model = fixture_with_vision();
    let patches = make_bf16_vec(0xA11CE, 4 * 4 * 588, 0.25);

    // 1. Run append_image on session A
    let mut s_img = model.session(128).unwrap();
    let logits_img = s_img.append_image(&patches, 4, 4).unwrap();
    assert_eq!(s_img.position(), 2 * (2 + 1)); // rows=2, cols=2 -> 6 tokens

    // 2. Run model.vision -> read BF16 -> append_visual_features on session B
    let feat_h = model.vision(&patches, 4, 4).unwrap();
    let raw = model.g.0.read_one(feat_h).unwrap();
    let feats_bf16: Vec<u16> = raw
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    assert_eq!(feats_bf16.len(), 4 * 3072);

    let mut s_feat = model.session(128).unwrap();
    let logits_feat = s_feat.append_visual_features(&feats_bf16, 2, 2).unwrap();
    assert_eq!(s_feat.position(), s_img.position());
    let max_diff = logits_img
        .iter()
        .zip(&logits_feat)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(max_diff, 0.0, "append_visual_features must match append_image bit-exact");

    // 3. Extract NVFP4 visual impression and attend via append_visual_impression
    let imp = model
        .extract_visual_impression(&patches, 4, 4, crate::models::nano::visual_memory::ImpressionConfig::default())
        .unwrap();
    assert_eq!(imp.tokens, 4); // 2x2 <= 16 retained verbatim
    assert_eq!(imp.as_bytes().len(), 4 * 1728);

    let mut s_imp = model.session(128).unwrap();
    let logits_imp = s_imp.append_visual_impression(imp.as_bytes()).unwrap();
    assert_eq!(s_imp.position(), 4 + 1); // 1x4 grid -> 4 [IMG] + 1 [IMG_END]
    assert!(logits_imp.iter().all(|x| x.is_finite()));
}



fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn steering_gated_kernel_dot_product_last_warp_and_row_offset() {
    // Pisib 9bb2fa2b direct kernel control on `DeviceSteer::apply_rows` (`add_steer_gated_wide`):
    // - zero bias, narrow 3072 gate weight = 3.0 ONLY at col 255 (exercises last warp tid=255
    //   and narrow 1/3 averaging across all 3 residual streams -> dot = +3.0 on row 1, -3.0 on row 2),
    // - narrow 3072 delta = 1.0 ONLY at col 0 (broadcast across all 3 streams), strength = 1.0,
    // - row_start = 1, row_count = 2 so row 0 is an untouched sibling outside the steered row span.
    let model = fixture();
    let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
    let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };

    let mut host_bf16 = vec![0u16; 3 * NANO_WIDE_DIM];
    for s in 0..3 {
        // Row 0: untouched sibling outside [1..3)
        host_bf16[s * NANO_HIDDEN] = f32_to_bf16(0.5);
        host_bf16[s * NANO_HIDDEN + 255] = f32_to_bf16(1.0);
        // Row 1: +1.0 at col 255 in each of the 3 streams -> dot = +3.0 -> sigmoid(+3) ~= 0.953125
        host_bf16[NANO_WIDE_DIM + s * NANO_HIDDEN + 255] = f32_to_bf16(1.0);
        // Row 2: -1.0 at col 255 in each of the 3 streams -> dot = -3.0 -> sigmoid(-3) ~= 0.04736328
        host_bf16[2 * NANO_WIDE_DIM + s * NANO_HIDDEN + 255] = f32_to_bf16(-1.0);
    }
    let bytes: Vec<u8> = host_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x_dev = model.g.upload(&bytes);

    let mut weight = vec![0.0f32; NANO_HIDDEN];
    weight[255] = 3.0;
    let mut delta = vec![0.0f32; NANO_HIDDEN];
    delta[0] = 1.0;
    let spec = NanoSteerSpec {
        target_slot: 30,
        delta,
        strength: 1.0,
        last_token_only: false,
        gate: Some(NanoSteerGate { weight, bias: 0.0 }),
    };
    let dev_steer = steer::DeviceSteer::from_spec(&model, &spec).unwrap();
    assert!(dev_steer.has_device_buffers());
    dev_steer.apply_rows(&model, &x_dev, 1, 2);

    let out_bytes = model.g.0.read_one(x_dev).unwrap();
    let out_bf16: Vec<u16> = out_bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();

    // Row 0 must remain bit-exact untouched.
    assert_eq!(
        &out_bf16[..NANO_WIDE_DIM],
        &host_bf16[..NANO_WIDE_DIM],
        "row 0 outside [row_start=1, row_count=2) must be bit-exact untouched"
    );

    // Row 1 col 0 across all 3 streams: BF16(sigmoid(+3.0)) == 0.953125
    let expected_pos = 1.0f32 / (1.0f32 + (-3.0f32).exp());
    let expected_neg = 1.0f32 / (1.0f32 + (3.0f32).exp());
    for s in 0..3 {
        let got_r1 = bf16_to_f32(out_bf16[NANO_WIDE_DIM + s * NANO_HIDDEN]);
        let got_r2 = bf16_to_f32(out_bf16[2 * NANO_WIDE_DIM + s * NANO_HIDDEN]);
        assert!(
            (got_r1 - expected_pos).abs() < 0.005,
            "row 1 stream {s} col 0 expected ~{expected_pos:.6} (BF16 0.953125), got {got_r1:.6}"
        );
        assert!(
            (got_r2 - expected_neg).abs() < 0.001,
            "row 2 stream {s} col 0 expected ~{expected_neg:.6} (BF16 0.04736), got {got_r2:.6}"
        );
        // Col 255 must remain unchanged (+1.0 / -1.0)
        assert_eq!(bf16_to_f32(out_bf16[NANO_WIDE_DIM + s * NANO_HIDDEN + 255]), 1.0);
        assert_eq!(bf16_to_f32(out_bf16[2 * NANO_WIDE_DIM + s * NANO_HIDDEN + 255]), -1.0);
    }

    // Verify strength == 0.0 sham allocates zero device buffers (true zero overhead).
    let mut sham = spec;
    sham.strength = 0.0;
    let dev_sham = steer::DeviceSteer::from_spec(&model, &sham).unwrap();
    assert!(
        !dev_sham.has_device_buffers(),
        "strength == 0.0 sham must allocate zero GPU buffers"
    );
}

#[test]
fn grouped_steering_zero_bleed_sham_and_gated_shift() {
    let model = fixture();
    // 5-token prompts keep both solo and grouped arms on the MMA path (avoiding the <=4
    // dense_small warp-reduction threshold), while 2-token prompts keep both on dense_small.
    let prompt_a = [3u32, 11, 29, 7, 15];
    let prompt_b = [5u32, 19, 41, 13, 23];
    let short_a = [3u32, 11];
    let short_b = [5u32, 19];

    let delta_3072: Vec<f32> = (0..NANO_HIDDEN)
        .map(|i| if i % 2 == 0 { 0.35 } else { -0.25 })
        .collect();
    let delta_9216: Vec<f32> = (0..NANO_WIDE_DIM)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.04)
        .collect();

    // Unsteered solo baselines for A and B (both MMA 5-tok and dense_small 2-tok).
    let mut base_a = model.session(64).unwrap();
    let mut base_b = model.session(64).unwrap();
    let base_a_logits = base_a.append(&prompt_a).unwrap();
    let base_b_logits = base_b.append(&prompt_b).unwrap();

    let mut base_sb = model.session(64).unwrap();
    let base_sb_logits = base_sb.append(&short_b).unwrap();

    // 1. Sham steering (strength == 0.0) must be bit-identical and leave no steered history.
    let sham_spec = NanoSteerSpec {
        target_slot: 30,
        delta: delta_3072.clone(),
        strength: 0.0,
        last_token_only: false,
        gate: None,
    };
    let mut s_sham = model.session(64).unwrap();
    s_sham.set_steer(Some(&sham_spec)).unwrap();
    assert!(!s_sham.has_active_steer());
    let sham_logits = s_sham.append(&prompt_a).unwrap();
    assert_eq!(max_abs_diff(&sham_logits, &base_a_logits), 0.0);
    assert!(!s_sham.has_steered_history());
    assert!(s_sham.seal_prefix().is_ok());

    // 2a. Concurrent grouped forward on MMA path (5 + 5 = 10 rows): steered A + unsteered B -> 0.0e0 bleed.
    let additive_spec = NanoSteerSpec {
        target_slot: 30,
        delta: delta_3072.clone(),
        strength: 0.8,
        last_token_only: false,
        gate: None,
    };
    let mut sa = model.session(64).unwrap();
    let mut sb = model.session(64).unwrap();
    sa.set_steer(Some(&additive_spec)).unwrap();
    let mut out = DeviceModel::forward_grouped(
        &mut [(&mut sa, &prompt_a[..]), (&mut sb, &prompt_b[..])],
        false,
    )
    .unwrap();
    let sa_logits = out.remove(0).remove(0);
    let sb_logits = out.remove(0).remove(0);
    assert_eq!(
        max_abs_diff(&sb_logits, &base_b_logits),
        0.0,
        "unsteered sibling in MMA forward_grouped must have bit-exact zero bleed"
    );
    let shift_a = max_abs_diff(&sa_logits, &base_a_logits);
    assert!(
        shift_a > 1e-3,
        "nonzero steering must perturb steered session logits (got {shift_a})"
    );
    assert_eq!(sa.first_steered_position(), Some(0));
    assert!(!sb.has_steered_history());

    // 2b. Concurrent grouped forward on dense_small decode path (2 + 2 = 4 rows): 0.0e0 bleed.
    let mut dsa = model.session(64).unwrap();
    let mut dsb = model.session(64).unwrap();
    dsa.set_steer(Some(&additive_spec)).unwrap();
    let mut dout = DeviceModel::forward_grouped(
        &mut [(&mut dsa, &short_a[..]), (&mut dsb, &short_b[..])],
        false,
    )
    .unwrap();
    let dsb_logits = dout.remove(1).remove(0);
    assert_eq!(
        max_abs_diff(&dsb_logits, &base_sb_logits),
        0.0,
        "unsteered sibling in dense_small forward_grouped must have bit-exact zero bleed"
    );

    // 3. Closed-loop gated steering (add_steer_gated_wide): wide 9216 vector with nonzero
    //    gate weights, saturated off (~0) vs saturated on (~1), plus concurrent unsteered sibling.
    let ungated_wide = NanoSteerSpec {
        target_slot: 21,
        delta: delta_9216.clone(),
        strength: 0.75,
        last_token_only: false,
        gate: None,
    };
    let gate_w: Vec<f32> = (0..NANO_WIDE_DIM)
        .map(|i| if i % 256 == 255 { 0.05 } else { 0.0 })
        .collect();
    let gated_off = NanoSteerSpec {
        target_slot: 21,
        delta: delta_9216.clone(),
        strength: 0.75,
        last_token_only: false,
        gate: Some(NanoSteerGate {
            weight: gate_w.clone(),
            bias: -40.0,
        }),
    };
    let gated_on = NanoSteerSpec {
        target_slot: 21,
        delta: delta_9216,
        strength: 0.75,
        last_token_only: false,
        gate: Some(NanoSteerGate {
            weight: gate_w,
            bias: 40.0,
        }),
    };
    let mut s_ungated = model.session(64).unwrap();
    s_ungated.set_steer(Some(&ungated_wide)).unwrap();
    let l_ungated = s_ungated.append(&prompt_a).unwrap();

    let mut s_goff = model.session(64).unwrap();
    let mut s_gon = model.session(64).unwrap();
    let mut s_sib = model.session(64).unwrap();
    s_goff.set_steer(Some(&gated_off)).unwrap();
    s_gon.set_steer(Some(&gated_on)).unwrap();
    let mut gout = DeviceModel::forward_grouped(
        &mut [
            (&mut s_goff, &prompt_a[..]),
            (&mut s_gon, &prompt_a[..]),
            (&mut s_sib, &prompt_b[..]),
        ],
        false,
    )
    .unwrap();
    let l_goff = gout.remove(0).remove(0);
    let l_gon = gout.remove(0).remove(0);
    let l_sib = gout.remove(0).remove(0);
    assert_eq!(max_abs_diff(&l_sib, &base_b_logits), 0.0, "gated sibling zero bleed");
    assert_eq!(max_abs_diff(&l_goff, &base_a_logits), 0.0, "gate bias -40 must yield 0 shift");
    assert!(
        max_abs_diff(&l_gon, &l_ungated) < 1e-4,
        "gate bias +40 must match ungated additive steering (diff={})",
        max_abs_diff(&l_gon, &l_ungated)
    );
}

#[test]
fn steering_speculative_verify_partial_commit_matches_serial_append() {
    // Pisib 2c79a7c7 control: with last_token_only = true, speculative_verify([a, b, c])
    // followed by commit_speculative(1) must steer row `a` identically to serial append([a])
    // and match both first-row logits and the next clean append([d]) bit-for-bit.
    let model = fixture();
    let prefix = [4u32, 9, 17];
    let spec = NanoSteerSpec {
        target_slot: 30,
        delta: (0..NANO_HIDDEN)
            .map(|i| if i % 3 == 0 { 0.4 } else { -0.2 })
            .collect(),
        strength: 0.9,
        last_token_only: true,
        gate: None,
    };

    let mut s_clean = model.session(64).unwrap();
    s_clean.append(&prefix).unwrap();
    let clean_a = s_clean.append(&[21]).unwrap();
    let clean_d = s_clean.append(&[55]).unwrap();

    let mut s_serial = model.session(64).unwrap();
    s_serial.append(&prefix).unwrap();
    s_serial.set_steer(Some(&spec)).unwrap();
    let serial_a = s_serial.append(&[21]).unwrap();
    assert!(
        max_abs_diff(&serial_a, &clean_a) > 1e-3,
        "sanity: steering must actually change row `a`"
    );
    assert_eq!(s_serial.first_steered_position(), Some(prefix.len()));
    s_serial.set_steer(None).unwrap();
    let serial_d = s_serial.append(&[55]).unwrap();
    assert!(
        max_abs_diff(&serial_d, &clean_d) > 1e-3,
        "sanity: steered row `a` must carry into subsequent clean token `d`"
    );

    let mut s_spec = model.session(64).unwrap();
    s_spec.append(&prefix).unwrap();
    s_spec.set_steer(Some(&spec)).unwrap();
    let ver_rows = s_spec.speculative_verify(&[21, 33, 44]).unwrap();
    assert_eq!(ver_rows.len(), 3);
    assert_eq!(s_spec.first_steered_position(), None);
    s_spec.commit_speculative(1).unwrap();
    assert_eq!(s_spec.position(), prefix.len() + 1);
    assert_eq!(s_spec.first_steered_position(), Some(prefix.len()));
    assert_eq!(
        max_abs_diff(&ver_rows[0], &serial_a),
        0.0,
        "speculative_verify row 0 must match serial append([a]) under last_token_only steering"
    );
    s_spec.set_steer(None).unwrap();
    let spec_d = s_spec.append(&[55]).unwrap();
    assert_eq!(
        max_abs_diff(&spec_d, &serial_d),
        0.0,
        "post-partial-commit clean append([d]) must match serial append([a]) -> append([d])"
    );

    let mut s_ser2 = model.session(64).unwrap();
    s_ser2.append(&prefix).unwrap();
    s_ser2.set_steer(Some(&spec)).unwrap();
    let _ = s_ser2.append(&[21]).unwrap();
    let ser2_b = s_ser2.append(&[33]).unwrap();
    s_ser2.set_steer(None).unwrap();
    let ser2_d = s_ser2.append(&[55]).unwrap();

    let mut s_sp2 = model.session(64).unwrap();
    s_sp2.append(&prefix).unwrap();
    s_sp2.set_steer(Some(&spec)).unwrap();
    let ver2 = s_sp2.speculative_verify(&[21, 33, 44]).unwrap();
    s_sp2.commit_speculative(2).unwrap();
    assert_eq!(max_abs_diff(&ver2[1], &ser2_b), 0.0);
    s_sp2.set_steer(None).unwrap();
    let sp2_d = s_sp2.append(&[55]).unwrap();
    assert_eq!(max_abs_diff(&sp2_d, &ser2_d), 0.0);
}

#[test]
fn steering_prefix_seal_history_rewind_and_reset_invariants() {
    // Astra 42675db3 controls:
    let model = fixture();
    let spec = NanoSteerSpec {
        target_slot: 30,
        delta: vec![0.25; NANO_HIDDEN],
        strength: 0.5,
        last_token_only: false,
        gate: None,
    };

    let mut s = model.session(64).unwrap();
    s.set_steer(Some(&spec)).unwrap();
    s.append(&[1, 2, 3]).unwrap();
    assert_eq!(s.first_steered_position(), Some(0));
    s.set_steer(None).unwrap();
    assert!(!s.has_active_steer());
    assert!(s.has_steered_history());
    assert!(
        s.seal_prefix().is_err(),
        "cleared steering must NOT allow sealing historical steered state"
    );

    let mut zero_spec = spec.clone();
    zero_spec.strength = 0.0;
    s.set_steer(Some(&zero_spec)).unwrap();
    assert!(s.seal_prefix().is_err());

    s.set_steer(None).unwrap();
    let ckpt_steered = s.capture_rewind().unwrap();
    s.append(&[4, 5]).unwrap();
    s.restore_rewind(&ckpt_steered).unwrap();
    assert_eq!(s.first_steered_position(), Some(0));
    assert!(
        s.seal_prefix().is_err(),
        "restored steered checkpoint must remain ineligible for seal_prefix"
    );

    s.reset().unwrap();
    assert!(!s.has_steered_history());
    s.append(&[1, 2, 3]).unwrap();
    let clean_prefix = s.seal_prefix().expect("clean replay after reset must seal");

    let mut s_adopt = model.session(64).unwrap();
    s_adopt.set_steer(Some(&spec)).unwrap();
    assert!(
        s_adopt.adopt_prefix(&clean_prefix).is_err(),
        "adopt_prefix must refuse while active steering is enabled"
    );
    s_adopt.set_steer(None).unwrap();
    s_adopt.adopt_prefix(&clean_prefix).unwrap();

    let mut s_rw = model.session(64).unwrap();
    s_rw.append(&[10, 11, 12]).unwrap();
    let ckpt_clean = s_rw.capture_rewind().unwrap();
    s_rw.set_steer(Some(&spec)).unwrap();
    s_rw.append(&[13, 14]).unwrap();
    assert_eq!(s_rw.first_steered_position(), Some(3));
    s_rw.set_steer(None).unwrap();
    assert!(s_rw.seal_prefix().is_err());
    s_rw.restore_rewind(&ckpt_clean).unwrap();
    assert_eq!(s_rw.first_steered_position(), None);
    assert!(
        s_rw.seal_prefix().is_ok(),
        "rewinding strictly before first_steered_pos onto a clean checkpoint restores eligibility"
    );

}

#[test]
fn project_image_patches_f32_and_top4_cosine_on_synthetic_pixtral() {
    let model = fixture_with_vision();
    for (pw, ph) in [(4usize, 4usize), (8usize, 4usize)] {
        let n_tok = (pw / 2) * (ph / 2);
        let n_vals = pw * ph * 588;
        let mut p_a = vec![0u16; n_vals];
        let mut p_b = vec![0u16; n_vals];
        for i in 0..n_vals {
            let v = ((i % 29) as f32 - 14.0) * 0.05;
            p_a[i] = half::bf16::from_f32(v).to_bits();
            p_b[i] = half::bf16::from_f32(-v + 0.15).to_bits();
        }
        let fa1 = model.project_image_patches_f32(&p_a, pw, ph).unwrap();
        let fa2 = model.project_image_patches_f32(&p_a, pw, ph).unwrap();
        let fb = model.project_image_patches_f32(&p_b, pw, ph).unwrap();
        assert_eq!(fa1.len(), n_tok * crate::models::nano::visual_memory::NANO_VISUAL_HIDDEN);
        assert_eq!(fa1, fa2, "deterministic Pixtral projection at {pw}x{ph}");
        assert!(
            fa1.iter().any(|&v| v.abs() > 1e-3),
            "synthetic Pixtral projection at {pw}x{ph} must be non-trivial"
        );
        let d_same = crate::models::inkling2_loop::video_stream::top_k_patch_cosine_distance(
            &fa1,
            &fa2,
            crate::models::nano::visual_memory::NANO_VISUAL_HIDDEN,
            4,
        )
        .unwrap();
        let d_diff = crate::models::inkling2_loop::video_stream::top_k_patch_cosine_distance(
            &fa1,
            &fb,
            crate::models::nano::visual_memory::NANO_VISUAL_HIDDEN,
            4,
        )
        .unwrap();
        assert!(d_same.abs() < 1e-5, "identical frames at {pw}x{ph} must have ~0 distance, got {d_same}");
        assert!(d_diff > 1e-3 && d_diff.is_finite(), "distinct frames at {pw}x{ph} must separate, got {d_diff}");
    }
}

#[test]
fn video_stream_top4_nvfp4_feeds_nano_gpu_session_end_to_end() {
    use crate::models::inkling2_loop::video_stream::{VideoFrameDecision, VideoStreamConfig, VideoStreamEncoder};
    use crate::models::nano::visual_memory::{NANO_VISUAL_HIDDEN, pack_video_decision_nvfp4};

    let model = fixture_with_vision();
    let (pw, ph) = (8usize, 4usize); // 4x2 = 8 merged tokens
    let grid = (ph / 2, pw / 2);
    let n_vals = pw * ph * 588;
    let mut p0 = vec![0u16; n_vals];
    let mut p1 = vec![0u16; n_vals];
    for i in 0..n_vals {
        let v = ((i % 29) as f32 - 14.0) * 0.05;
        p0[i] = half::bf16::from_f32(v).to_bits();
        p1[i] = half::bf16::from_f32(-v + 0.15).to_bits();
    }
    let f0 = model.project_image_patches_f32(&p0, pw, ph).unwrap();
    let f1 = model.project_image_patches_f32(&p1, pw, ph).unwrap();

    let mut enc = VideoStreamEncoder::new(VideoStreamConfig {
        tau_delta: 0.001,
        tau_cut: 1.99,
        delta_top_k: 4,
        keyframe_tokens: 8,
        gist_grid: (2, 2),
        delta_tokens: 4,
        delta_include_gist: true,
    })
    .unwrap();

    // Frame 0 -> Keyframe (8 tok), duplicate Frame 0 -> Dropped (0 tok), Frame 1 -> Delta (8 tok)
    let d0 = enc.step(&f0, grid, NANO_VISUAL_HIDDEN).unwrap();
    assert!(matches!(d0, VideoFrameDecision::Keyframe { tokens: 8, .. }));
    let d0_dup = enc.step(&f0, grid, NANO_VISUAL_HIDDEN).unwrap();
    assert!(matches!(d0_dup, VideoFrameDecision::Dropped { .. }));
    assert!(pack_video_decision_nvfp4(&d0_dup).unwrap().is_none());
    let d1 = enc.step(&f1, grid, NANO_VISUAL_HIDDEN).unwrap();
    assert!(matches!(d1, VideoFrameDecision::Delta { tokens: 8, .. }));

    let imp0 = pack_video_decision_nvfp4(&d0).unwrap().unwrap();
    let imp1 = pack_video_decision_nvfp4(&d1).unwrap().unwrap();

    // Pisib dad391ca: assert exact +9 advance (8 tokens + 1 [IMG_END]) and same-prefix A->A vs A->B comparison!
    let mut sess_aa = model.session(64).unwrap();
    let _ = sess_aa.append(&[1, 3]).unwrap();
    let pos0 = sess_aa.position();
    let lg0 = sess_aa.append_visual_impression(imp0.as_bytes()).unwrap();
    assert_eq!(sess_aa.position() - pos0, 9, "K=8 keyframe must advance by 8 + IMG_END = 9");
    let lg_aa = sess_aa.append_visual_impression(imp0.as_bytes()).unwrap();
    assert_eq!(sess_aa.position() - pos0, 18, "second K=8 impression must advance to +18");

    let mut sess_ab = model.session(64).unwrap();
    let _ = sess_ab.append(&[1, 3]).unwrap();
    let _ = sess_ab.append_visual_impression(imp0.as_bytes()).unwrap();
    let lg_ab = sess_ab.append_visual_impression(imp1.as_bytes()).unwrap();
    assert_eq!(sess_aa.position(), sess_ab.position());
    assert!(lg0.iter().all(|v| v.is_finite()) && lg_aa.iter().all(|v| v.is_finite()) && lg_ab.iter().all(|v| v.is_finite()));
    assert_ne!(lg_aa, lg_ab, "same-prefix A->A vs A->B at identical position must produce distinct logits");
}
