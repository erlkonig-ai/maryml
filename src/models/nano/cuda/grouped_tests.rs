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
