//! Matched two-prompt prefill and decode-tail experiments on the full-width
//! six-layer hybrid fixture. All model arithmetic runs on the CUDA device.
use super::*;

fn available_kib() -> u64 {
    let text = std::fs::read_to_string("/proc/meminfo").expect("read MemAvailable");
    let value = text
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .expect("MemAvailable field")
        .split_whitespace()
        .next()
        .expect("MemAvailable value")
        .parse::<u64>()
        .expect("numeric MemAvailable");
    assert!(
        value > 0,
        "MemAvailable must be observable, not a zero fallback"
    );
    value
}

fn prompt(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = SplitMix64(seed);
    (0..n).map(|_| (rng.next_u64() % 32) as u32).collect()
}

fn hashes(state: &[Vec<u8>]) -> Vec<String> {
    state
        .iter()
        .map(|v| blake3::hash(v).to_hex().to_string())
        .collect()
}

fn drift(a: &[f32], b: &[f32]) -> Value {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().chain(b).all(|v| v.is_finite()));
    let errors: Vec<_> = a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).collect();
    json!({"max_abs_diff":errors.iter().copied().fold(0.0, f64::max),
        "mean_abs_diff":errors.iter().sum::<f64>() / errors.len().max(1) as f64,
        "exact": a == b})
}

fn serial<S: BlobStoreGet>(s: &mut Session<S>, ids: &[u32]) {
    let mut cursor = 0;
    while cursor < ids.len() {
        let take = s.next_prefill_chunk_len(ids.len() - cursor, 256);
        s.prefill_chunk_ids(&ids[cursor..cursor + take], cursor + take == ids.len())
            .unwrap();
        cursor += take;
    }
}

fn advance<S: BlobStoreGet>(
    sessions: &mut [Session<S>],
    prompts: &[Vec<u32>],
    grouped: bool,
    cursor: &mut usize,
) -> Vec<PrefillLayerStats> {
    let ready: Vec<_> = sessions
        .iter()
        .enumerate()
        .filter(|(i, s)| s.committed.len() < prompts[*i].len())
        .map(|(i, _)| i)
        .collect();
    if ready.is_empty() {
        return Vec::new();
    }
    if grouped && ready.len() == 2 {
        let chunks: Vec<_> = sessions
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let start = s.committed.len();
                let take = s.next_prefill_chunk_len(prompts[i].len() - start, 256);
                &prompts[i][start..start + take]
            })
            .collect();
        let flags: Vec<_> = sessions
            .iter()
            .enumerate()
            .map(|(i, s)| s.committed.len() + chunks[i].len() == prompts[i].len())
            .collect();
        let mut owners: Vec<_> = sessions.iter_mut().collect();
        prefill_grouped(&mut owners, &chunks, &flags)
            .unwrap()
            .layers
    } else {
        let id = ready
            .iter()
            .copied()
            .find(|&i| i >= *cursor)
            .unwrap_or(ready[0]);
        *cursor = (id + 1) % sessions.len();
        let s = &mut sessions[id];
        let start = s.committed.len();
        let take = s.next_prefill_chunk_len(prompts[id].len() - start, 256);
        s.prefill_chunk_ids(
            &prompts[id][start..start + take],
            start + take == prompts[id].len(),
        )
        .unwrap();
        Vec::new()
    }
}

fn state_comparison<S: BlobStoreGet>(reference: &Session<S>, candidate: &Session<S>) -> Value {
    let a = capture_state_bytes(reference);
    let b = capture_state_bytes(candidate);
    assert_eq!(a.len(), b.len());
    // Full committed raw state, including every KV code/scale and recurrent
    // element. Byte equality also establishes zero numerical drift without a
    // host-side model or quantization oracle.
    let unequal = a
        .iter()
        .zip(&b)
        .map(|(x, y)| {
            assert_eq!(x.len(), y.len());
            x.iter().zip(y).filter(|(a, b)| a != b).count()
        })
        .sum::<usize>();
    json!({"byte_equal":a==b, "unequal_bytes":unequal,
        "bytes":a.iter().map(Vec::len).sum::<usize>(),
        "reference_hashes":hashes(&a),"candidate_hashes":hashes(&b),
        "max_abs_diff_if_equal":if a==b {Some(0.0)}else{None},
        "mean_abs_diff_if_equal":if a==b {Some(0.0)}else{None}})
}

#[test]
#[ignore = "CUDA full-width synthetic hybrid"]
fn session_gpu_grouped_prefill_parity() {
    let (snapshot, source, layers, config) =
        seeded_hybrid_fixture(1024, RouterBiasProfile::Baseline);
    let limits = fixture_limits(&config, 1024);
    let first =
        Session::from_snapshot(snapshot, source, &layers, CudaDevice { index: 0 }, limits).unwrap();
    let model = first.device_model().clone();
    drop(first);
    for (a_len, b_len) in [(512, 512), (768, 384)] {
        for reverse in [false, true] {
            let mut prompts = vec![prompt(a_len, 123), prompt(b_len, 999)];
            if reverse {
                prompts.reverse();
            }
            let mut refs: Vec<_> = (0..2)
                .map(|_| Session::from_device_model(model.clone(), limits).unwrap())
                .collect();
            let mut pair: Vec<_> = (0..2)
                .map(|_| Session::from_device_model(model.clone(), limits).unwrap())
                .collect();
            for (s, p) in refs.iter_mut().zip(&prompts) {
                serial(s, p);
            }
            let mut cursor = 0;
            let mut stats = Vec::new();
            while pair
                .iter()
                .enumerate()
                .any(|(i, s)| s.committed.len() < prompts[i].len())
            {
                stats.extend(advance(&mut pair, &prompts, true, &mut cursor));
            }
            let observed: Vec<_> = stats
                .iter()
                .map(|s| {
                    json!({"layer":s.layer,"routed_rows":s.routed_rows,
                "active_experts":s.active_experts,"shared_experts":s.shared_experts,
                "expert_tiles":s.expert_tiles,"cross_session_tiles":s.cross_session_tiles})
                })
                .collect();
            assert!(stats
                .iter()
                .all(|s| s.shared_experts > 0 && s.cross_session_tiles > 0));
            for i in 0..2 {
                let compare = drift(&refs[i].logits, &pair[i].logits);
                let state = state_comparison(&refs[i], &pair[i]);
                println!(
                    "PREFILL_PARITY {}",
                    json!({"lengths":[a_len,b_len],"reverse":reverse,"owner":i,
                    "logits":compare,"state":state,"dispatches":observed})
                );
                assert_eq!(compare["max_abs_diff"], json!(0.0));
                assert_eq!(state["byte_equal"], json!(true));
                for step in 0..4 {
                    let ta = argmax(&refs[i].logits) as u32;
                    let tb = argmax(&pair[i].logits) as u32;
                    assert_eq!(ta, tb);
                    refs[i].append_ids(&[ta]).unwrap();
                    pair[i].append_ids(&[tb]).unwrap();
                    let state = state_comparison(&refs[i], &pair[i]);
                    let compare = drift(&refs[i].logits, &pair[i].logits);
                    println!(
                        "PREFILL_CONTINUATION {}",
                        json!({"lengths":[a_len,b_len],"reverse":reverse,
                        "owner":i,"step":step,"token":ta,"logits":compare,"state":state})
                    );
                    assert_eq!(compare["max_abs_diff"], json!(0.0));
                    assert_eq!(state["byte_equal"], json!(true));
                }
            }
        }
    }
    // Each owner publishes different seals, including a short nonfinal chunk.
    let prompts = vec![prompt(410, 55), prompt(333, 66)];
    let seals = [vec![50, 300], vec![110, 301]];
    let mut pair: Vec<_> = (0..2)
        .map(|i| {
            Session::from_device_model_seeds_with_budget(
                model.clone(),
                limits,
                &prompts[i][..*seals[i].last().unwrap()],
                &seals[i],
                2,
            )
            .unwrap()
        })
        .collect();
    let mut refs: Vec<_> = (0..2)
        .map(|i| {
            Session::from_device_model_seeds_with_budget(
                model.clone(),
                limits,
                &prompts[i][..*seals[i].last().unwrap()],
                &seals[i],
                2,
            )
            .unwrap()
        })
        .collect();
    for (s, p) in refs.iter_mut().zip(&prompts) {
        serial(s, p);
    }
    let mut cursor = 0;
    while pair
        .iter()
        .enumerate()
        .any(|(i, s)| s.committed.len() < prompts[i].len())
    {
        advance(&mut pair, &prompts, true, &mut cursor);
    }
    for i in 0..2 {
        assert_eq!(
            pair[i]
                .saved_prefixes()
                .iter()
                .map(|p| p.token_ids().len())
                .collect::<Vec<_>>(),
            seals[i]
        );
        assert_eq!(refs[i].logits, pair[i].logits);
        assert_eq!(capture_state_bytes(&refs[i]), capture_state_bytes(&pair[i]));
    }
    // Invalid inputs and aggregate admission refuse before either owner runs.
    let before = pair[0].committed.clone();
    assert!(prefill_grouped(&mut [&mut pair[0]], &[&[]], &[true]).is_err());
    assert_eq!(pair[0].committed, before);
    let old = pair[1].limits.max_chunk_bytes;
    pair[1].limits.max_chunk_bytes = 0;
    let mut owners: Vec<_> = pair.iter_mut().collect();
    assert!(prefill_grouped(&mut owners, &[&[1], &[2]], &[true, true]).is_err());
    pair[1].limits.max_chunk_bytes = old;
    assert!(pair.iter().all(|s| s.status() == Status::Ready));
    // Both ordinary chunks fit independently but the retained cross-owner
    // expert tiles do not fit their aggregate allowance.
    let old_limits: Vec<_> = pair.iter().map(|s| s.limits.max_chunk_bytes).collect();
    for s in &mut pair {
        s.limits.max_chunk_bytes = s.chunk_bytes(2).unwrap();
    }
    let mut owners: Vec<_> = pair.iter_mut().collect();
    assert!(prefill_grouped(&mut owners, &[&[1, 2], &[3, 4]], &[true, true]).is_err());
    assert!(pair.iter().all(|s| s.status() == Status::Ready));
    for (s, old) in pair.iter_mut().zip(old_limits) {
        s.limits.max_chunk_bytes = old;
    }
    // Returned fault stops the common bank, including a bystander owner.
    let bystander = Session::from_device_model(model.clone(), limits).unwrap();
    pair[1].fault = Some(Fault::AfterLayer(1));
    let mut owners: Vec<_> = pair.iter_mut().collect();
    assert!(prefill_grouped(&mut owners, &[&[1, 2], &[3, 4]], &[true, true]).is_err());
    assert!(pair.iter().all(|s| s.status() == Status::Poisoned));
    assert_eq!(bystander.status(), Status::Poisoned);
}

fn percentiles(values: &[f64]) -> Value {
    if values.is_empty() {
        return json!({"n":0});
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    json!({"n":v.len(),"median_ms":median_of(&v),"p95_ms":v[(v.len()*95).div_ceil(100).saturating_sub(1)],"max_ms":v[v.len()-1]})
}

fn trial<S: BlobStoreGet>(
    model: &Arc<DeviceModel<S>>,
    limits: Limits,
    prompts: &[Vec<u32>],
    grouped: bool,
    peer: bool,
) -> Value {
    let memory_start = available_kib();
    let observing = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let signal = observing.clone();
    let observer = std::thread::spawn(move || {
        let mut minimum = memory_start;
        while signal.load(std::sync::atomic::Ordering::Relaxed) {
            minimum = minimum.min(available_kib());
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        minimum
    });
    let mut sessions: Vec<_> = (0..prompts.len())
        .map(|_| Session::from_device_model(model.clone(), limits).unwrap())
        .collect();
    let mut decoder = peer.then(|| Session::from_device_model(model.clone(), limits).unwrap());
    let mut before = Vec::new();
    let mut during = Vec::new();
    let mut after = Vec::new();
    if let Some(d) = decoder.as_mut() {
        serial(d, &prompt(64, 777));
        for _ in 0..12 {
            let now = Instant::now();
            let tok = argmax(&d.logits) as u32;
            d.append_ids(&[tok]).unwrap();
            before.push(now.elapsed().as_secs_f64() * 1e3);
        }
    }
    let mem_before = available_kib();
    let started = Instant::now();
    let mut cursor = 0;
    let mut ttft = vec![None; prompts.len()];
    let mut grouped_layers = 0;
    while sessions
        .iter()
        .enumerate()
        .any(|(i, s)| s.committed.len() < prompts[i].len())
    {
        let tick = Instant::now();
        grouped_layers += advance(&mut sessions, prompts, grouped, &mut cursor).len();
        // Logits are now usable by the caller; greedy selection is control plane.
        for (i, s) in sessions.iter().enumerate() {
            if s.committed.len() == prompts[i].len() && ttft[i].is_none() {
                let _token = argmax(&s.logits);
                ttft[i] = Some(started.elapsed().as_secs_f64() * 1e3);
            }
        }
        if let Some(d) = decoder.as_mut() {
            let tok = argmax(&d.logits) as u32;
            d.append_ids(&[tok]).unwrap();
            during.push(tick.elapsed().as_secs_f64() * 1e3);
        }
    }
    let pair_wall = started.elapsed().as_secs_f64() * 1e3;
    if let Some(d) = decoder.as_mut() {
        for _ in 0..(24 - during.len()) {
            let now = Instant::now();
            let tok = argmax(&d.logits) as u32;
            d.append_ids(&[tok]).unwrap();
            after.push(now.elapsed().as_secs_f64() * 1e3);
        }
    }
    let workload_wall = started.elapsed().as_secs_f64() * 1e3;
    let peer_tokens = decoder.as_ref().map(|d| d.committed.len() - 64);
    drop(decoder);
    drop(sessions);
    observing.store(false, std::sync::atomic::Ordering::Relaxed);
    let memory_minimum = observer.join().unwrap();
    json!({"grouped":grouped,"peer":peer,"lengths":prompts.iter().map(Vec::len).collect::<Vec<_>>(),
        "ttft_ms":ttft,"both_prompts_ms":pair_wall,"workload_ms":workload_wall,"peer_total_decode_tokens":peer_tokens,"grouped_layers":grouped_layers,
        "peer_before":percentiles(&before),"peer_during":percentiles(&during),"peer_after":percentiles(&after),
        "peer_during_samples_ms":during,"memavailable_before_kib":mem_before,
        "memavailable_after_kib":available_kib(),
        "memavailable_start_kib":memory_start,"memavailable_min_kib":memory_minimum,
        "host_available_peak_delta_kib":memory_start.saturating_sub(memory_minimum),
        "sampling_interval_ms":2})
}

#[test]
#[ignore = "CUDA warmed full-width synthetic timing"]
fn session_gpu_grouped_prefill_timing() {
    let (snapshot, source, layers, config) =
        seeded_hybrid_fixture(1024, RouterBiasProfile::Baseline);
    let limits = fixture_limits(&config, 1024);
    let first =
        Session::from_snapshot(snapshot, source, &layers, CudaDevice { index: 0 }, limits).unwrap();
    let model = first.device_model().clone();
    drop(first);
    println!(
        "PREFILL_FIXTURE {}",
        json!({"layers":6,"hidden":4096,"experts":512,"top_k":22,
        "latent":1024,"expert_intermediate":2688,"vocab":32,"capacity":1024,
        "fixed_model_bytes":resident_ownership(&config,limits).unwrap().fixed_model_bytes})
    );
    let iterations = std::env::var("PREFILL_ITERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4);
    for lengths in [(512, 512), (768, 384)] {
        for reverse in [false, true] {
            let mut prompts = vec![prompt(lengths.0, 123), prompt(lengths.1, 999)];
            if reverse {
                prompts.reverse();
            }
            for peer in [false, true] {
                for grouped in [false, true] {
                    let _ = trial(&model, limits, &prompts, grouped, peer);
                }
                for iteration in 0..iterations {
                    let arms = if iteration % 2 == 0 {
                        [false, true]
                    } else {
                        [true, false]
                    };
                    for grouped in arms {
                        let record = trial(&model, limits, &prompts, grouped, peer);
                        println!(
                            "PREFILL_TIMING {}",
                            json!({"reverse":reverse,"iteration":iteration,
                            "arm_order":if iteration%2==0 {"baseline_first"}else{"candidate_first"},"sample":record})
                        );
                    }
                }
            }
        }
    }
    let prompts = vec![prompt(768, 123)];
    for _ in 0..2 {
        let _ = trial(&model, limits, &prompts, false, true);
    }
    for iteration in 0..iterations {
        println!(
            "PREFILL_SINGLE_PEER {}",
            json!({"iteration":iteration,"sample":trial(&model,limits,&prompts,false,true)})
        );
    }
}

#[test]
#[ignore = "CUDA grouped prefill unwind contract"]
fn session_gpu_grouped_prefill_unwind() {
    let (snapshot, source, layers, config) = seeded_hybrid_fixture(32, RouterBiasProfile::Baseline);
    let limits = fixture_limits(&config, 32);
    let mut a =
        Session::from_snapshot(snapshot, source, &layers, CudaDevice { index: 0 }, limits).unwrap();
    let model = a.device_model().clone();
    let mut b = Session::from_device_model(model.clone(), limits).unwrap();
    let bystander = Session::from_device_model(model, limits).unwrap();
    b.fault = Some(Fault::PanicAfterLayer(1));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = prefill_grouped(&mut [&mut a, &mut b], &[&[1, 2, 3], &[4, 5]], &[true, true]);
    }));
    assert!(caught.is_err());
    assert_eq!(a.status(), Status::Poisoned);
    assert_eq!(b.status(), Status::Poisoned);
    assert_eq!(bystander.status(), Status::Poisoned);
    assert!(!a.pending.is_empty() && !b.pending.is_empty());
    assert!(a.committed.is_empty() && b.committed.is_empty());
    assert!(a.reset().is_err() && b.reset().is_err());
}

#[test]
#[ignore = "CUDA isolated per-arm memory measurement"]
fn session_gpu_grouped_prefill_memory() {
    let grouped = std::env::var("PREFILL_GROUPED").unwrap() == "1";
    let reverse = std::env::var("PREFILL_REVERSE").unwrap() == "1";
    let peer = std::env::var("PREFILL_PEER").unwrap() == "1";
    let asymmetric = std::env::var("PREFILL_ASYMMETRIC").unwrap() == "1";
    let before = available_kib();
    let running = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let flag = running.clone();
    let sampler = std::thread::spawn(move || {
        let mut minimum = before;
        while flag.load(std::sync::atomic::Ordering::Relaxed) {
            minimum = minimum.min(available_kib());
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        minimum
    });
    let (snapshot, source, layers, config) =
        seeded_hybrid_fixture(1024, RouterBiasProfile::Baseline);
    let limits = fixture_limits(&config, 1024);
    let first =
        Session::from_snapshot(snapshot, source, &layers, CudaDevice { index: 0 }, limits).unwrap();
    let model = first.device_model().clone();
    drop(first);
    let mut prompts = if asymmetric {
        vec![prompt(768, 123), prompt(384, 999)]
    } else {
        vec![prompt(512, 123), prompt(512, 999)]
    };
    if reverse {
        prompts.reverse();
    }
    let _warmup = trial(&model, limits, &prompts, grouped, peer);
    let sample = trial(&model, limits, &prompts, grouped, peer);
    drop(model);
    running.store(false, std::sync::atomic::Ordering::Relaxed);
    let minimum = sampler.join().unwrap();
    println!(
        "PREFILL_MEMORY {}",
        json!({"grouped":grouped,"reverse":reverse,"peer":peer,
        "asymmetric":asymmetric,"before_kib":before,"minimum_kib":minimum,"after_kib":available_kib(),
        "host_available_peak_delta_kib":before.saturating_sub(minimum),"sample":sample})
    );
}

// Four private histories, one immutable DeviceModel. Keep this driver usable
// against the original N<=2 implementation as the independent baseline.
fn four_prompts(reverse: bool) -> Vec<Vec<u32>> {
    let mut p = vec![
        prompt(768, 123),
        prompt(512, 999),
        prompt(384, 456),
        prompt(256, 789),
    ];
    if reverse {
        p.reverse();
    }
    p
}

fn four_tick<S: BlobStoreGet>(
    sessions: &mut [Session<S>],
    prompts: &[Vec<u32>],
    width: usize,
    cursor: &mut usize,
) -> (Vec<usize>, Vec<usize>, GroupedPrefillStats, usize) {
    let mut selected: Vec<_> = (0..sessions.len())
        .map(|offset| (*cursor + offset) % sessions.len())
        .filter(|&i| sessions[i].committed.len() < prompts[i].len())
        .take(width)
        .collect();
    assert!(!selected.is_empty());
    *cursor = (selected.last().unwrap() + 1) % sessions.len();
    selected.sort_unstable();
    let starts: Vec<_> = selected
        .iter()
        .map(|&i| sessions[i].committed.len())
        .collect();
    let chunks: Vec<_> = selected
        .iter()
        .zip(&starts)
        .map(|(&i, &start)| {
            let take = sessions[i].next_prefill_chunk_len(prompts[i].len() - start, 256);
            &prompts[i][start..start + take]
        })
        .collect();
    let flags: Vec<_> = selected
        .iter()
        .zip(&starts)
        .zip(&chunks)
        .map(|((&i, &start), chunk)| start + chunk.len() == prompts[i].len())
        .collect();
    let budget = selected
        .iter()
        .map(|&i| sessions[i].limits.max_chunk_bytes)
        .sum();
    let mut owners: Vec<_> = sessions
        .iter_mut()
        .enumerate()
        .filter(|(i, _)| selected.contains(i))
        .map(|(_, s)| s)
        .collect();
    // Report the unchanged reservation equation even on a settling refusal.
    let private: usize = owners
        .iter()
        .zip(&chunks)
        .map(|(s, ids)| s.chunk_bytes(ids.len()).unwrap())
        .sum();
    let rows: usize = chunks.iter().map(|c| c.len()).sum();
    let predicted = if owners.len() == 1 {
        private
    } else {
        let padded_slots = rows * moe::TOP_K + moe::EXPERTS * 15;
        let row_bytes = 4 * moe::LATENT
            + 4 * moe::INTERMEDIATE
            + 9 * (moe::LATENT + moe::INTERMEDIATE) / 16
            + 8;
        private + padded_slots * row_bytes + rows * moe::LATENT * 12
    };
    let stats = prefill_grouped(&mut owners, &chunks, &flags).unwrap_or_else(|error| {
        println!(
            "FOUR_REFUSAL {}",
            json!({"owners":selected,"working_bytes":predicted,"budget":budget,"error":error})
        );
        panic!("four-owner experiment refused: {error}");
    });
    assert_eq!(stats.working_bytes, predicted);
    (selected, starts, stats, budget)
}

fn four_pending<S: BlobStoreGet>(sessions: &[Session<S>], prompts: &[Vec<u32>]) -> bool {
    sessions
        .iter()
        .zip(prompts)
        .any(|(s, p)| s.committed.len() < p.len())
}

fn four_trial<S: BlobStoreGet>(
    model: &Arc<DeviceModel<S>>,
    limits: Limits,
    prompts: &[Vec<u32>],
    width: usize,
) -> Value {
    let mut sessions: Vec<_> = (0..4)
        .map(|_| Session::from_device_model(model.clone(), limits).unwrap())
        .collect();
    let mut ttft = vec![None; 4];
    let mut cursor = 0;
    let mut ticks = Vec::new();
    let start = Instant::now();
    while four_pending(&sessions, prompts) {
        let (owners, starts, stats, budget) = four_tick(&mut sessions, prompts, width, &mut cursor);
        for (i, s) in sessions.iter().enumerate() {
            if s.committed.len() == prompts[i].len() && ttft[i].is_none() {
                let _token = argmax(&s.logits);
                ttft[i] = Some(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        ticks.push((owners, starts, stats, budget));
    }
    let wall = start.elapsed().as_secs_f64() * 1e3;
    // Serialization is outside the measured interval.
    let ticks: Vec<_> = ticks.into_iter().map(|(owners, starts, stats, budget)| json!({
        "owners":owners,"starts":starts,"tokens":stats.tokens,
        "working_bytes":stats.working_bytes,"budget":budget,
        "layers":stats.layers.iter().map(|s| json!({"layer":s.layer,"routed_rows":s.routed_rows,
            "active_experts":s.active_experts,"shared_experts":s.shared_experts,
            "expert_tiles":s.expert_tiles,"cross_session_tiles":s.cross_session_tiles})).collect::<Vec<_>>()
    })).collect();
    json!({"width":width,"lengths":prompts.iter().map(Vec::len).collect::<Vec<_>>(),
        "ttft_ms":ttft,"all_four_ms":wall,"ticks":ticks})
}

fn four_parity<S: BlobStoreGet>(
    model: &Arc<DeviceModel<S>>,
    limits: Limits,
    prompts: &[Vec<u32>],
    width: usize,
    seals: Option<&[Vec<usize>]>,
) {
    let make = || {
        (0..4)
            .map(|i| match seals {
                Some(seals) => Session::from_device_model_seeds_with_budget(
                    model.clone(),
                    limits,
                    &prompts[i][..*seals[i].last().unwrap()],
                    &seals[i],
                    2,
                )
                .unwrap(),
                None => Session::from_device_model(model.clone(), limits).unwrap(),
            })
            .collect::<Vec<_>>()
    };
    let mut refs = make();
    let mut group = make();
    for (s, p) in refs.iter_mut().zip(prompts) {
        serial(s, p);
    }
    let mut cursor = 0;
    while four_pending(&group, prompts) {
        let (owners, starts, stats, budget) = four_tick(&mut group, prompts, width, &mut cursor);
        assert!(stats.working_bytes <= budget);
        // Counts are measured membership, including N=3 tails.
        if owners.len() > 1 {
            assert!(stats.layers.iter().any(|s| s.shared_experts > 0));
            assert!(stats.layers.iter().any(|s| s.cross_session_tiles > 0));
        }
        println!(
            "FOUR_DISPATCH {}",
            json!({"width":width,"seals":seals.is_some(),
            "owners":owners,"starts":starts,"tokens":stats.tokens,"working_bytes":stats.working_bytes,"budget":budget})
        );
    }
    for i in 0..4 {
        if let Some(seals) = seals {
            assert_eq!(
                group[i]
                    .saved_prefixes()
                    .iter()
                    .map(|p| p.token_ids().len())
                    .collect::<Vec<_>>(),
                seals[i]
            );
        }
        for step in 0..=4 {
            let logits = drift(&refs[i].logits, &group[i].logits);
            let state = state_comparison(&refs[i], &group[i]);
            println!(
                "FOUR_PARITY {}",
                json!({"width":width,"lengths":prompts.iter().map(Vec::len).collect::<Vec<_>>(),
                "seals":seals.is_some(),"owner":i,"continuation_steps":step,"logits":logits,"state":state})
            );
            assert_eq!(logits["exact"], json!(true));
            assert_eq!(state["byte_equal"], json!(true));
            if step < 4 {
                let a = argmax(&refs[i].logits) as u32;
                let b = argmax(&group[i].logits) as u32;
                assert_eq!(a, b);
                refs[i].append_ids(&[a]).unwrap();
                group[i].append_ids(&[b]).unwrap();
            }
        }
    }
}

#[test]
#[ignore = "CUDA four-owner numerical baseline/candidate, no sampled turns"]
fn session_gpu_four_prefill_parity() {
    let width: usize = std::env::var("PREFILL_WIDTH").unwrap().parse().unwrap();
    let (snapshot, source, layers, config) =
        seeded_hybrid_fixture(1024, RouterBiasProfile::Baseline);
    let limits = fixture_limits(&config, 1024);
    let first =
        Session::from_snapshot(snapshot, source, &layers, CudaDevice { index: 0 }, limits).unwrap();
    let model = first.device_model().clone();
    drop(first);
    for reverse in [false, true] {
        four_parity(&model, limits, &four_prompts(reverse), width, None);
    }
    let prompts = vec![
        prompt(410, 55),
        prompt(333, 66),
        prompt(390, 77),
        prompt(299, 88),
    ];
    let seals = [vec![50, 300], vec![110, 301], vec![81, 257], vec![129, 277]];
    four_parity(&model, limits, &prompts, width, Some(&seals));
}

#[test]
#[ignore = "CUDA four-owner isolated per-arm process memory"]
fn session_gpu_four_prefill_memory() {
    let width: usize = std::env::var("PREFILL_WIDTH").unwrap().parse().unwrap();
    let reverse = std::env::var("PREFILL_REVERSE").unwrap() == "1";
    let before = available_kib();
    let running = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let flag = running.clone();
    let sampler = std::thread::spawn(move || {
        let mut minimum = before;
        while flag.load(std::sync::atomic::Ordering::Relaxed) {
            minimum = minimum.min(available_kib());
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        minimum
    });
    let (snapshot, source, layers, config) =
        seeded_hybrid_fixture(1024, RouterBiasProfile::Baseline);
    let limits = fixture_limits(&config, 1024);
    let first =
        Session::from_snapshot(snapshot, source, &layers, CudaDevice { index: 0 }, limits).unwrap();
    let model = first.device_model().clone();
    drop(first);
    let prompts = four_prompts(reverse);
    let _warmup = four_trial(&model, limits, &prompts, width);
    let sample = four_trial(&model, limits, &prompts, width);
    drop(model);
    running.store(false, std::sync::atomic::Ordering::Relaxed);
    let minimum = sampler.join().unwrap();
    let cgroup = std::fs::read_to_string("/proc/self/cgroup").unwrap();
    let relative = cgroup
        .lines()
        .find_map(|line| line.strip_prefix("0::"))
        .unwrap();
    let peak: u64 = std::fs::read_to_string(format!("/sys/fs/cgroup{relative}/memory.peak"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    println!(
        "FOUR_MEMORY {}",
        json!({"width":width,"reverse":reverse,"sample":sample,
        "before_kib":before,"minimum_kib":minimum,"host_available_peak_delta_kib":before.saturating_sub(minimum),
        "sampling_interval_ms":2,"cgroup":relative,"cgroup_memory_peak_bytes":peak,
        "max_chunk_bytes":limits.max_chunk_bytes,
        "fixed_model_bytes":resident_ownership(&config,limits).unwrap().fixed_model_bytes})
    );
}

#[test]
#[ignore = "CUDA four-owner warmed alternating timing"]
fn session_gpu_four_prefill_timing() {
    let (snapshot, source, layers, config) =
        seeded_hybrid_fixture(1024, RouterBiasProfile::Baseline);
    let limits = fixture_limits(&config, 1024);
    let first =
        Session::from_snapshot(snapshot, source, &layers, CudaDevice { index: 0 }, limits).unwrap();
    let model = first.device_model().clone();
    drop(first);
    let iters: usize = std::env::var("PREFILL_ITERS").unwrap().parse().unwrap();
    assert!(iters >= 4);
    for reverse in [false, true] {
        let prompts = four_prompts(reverse);
        for width in [2, 4] {
            let _ = four_trial(&model, limits, &prompts, width);
        }
        for iteration in 0..iters {
            let widths = if iteration % 2 == 0 { [2, 4] } else { [4, 2] };
            for width in widths {
                let sample = four_trial(&model, limits, &prompts, width);
                println!(
                    "FOUR_TIMING {}",
                    json!({"reverse":reverse,"iteration":iteration,"arm_order":widths,"sample":sample})
                );
            }
        }
    }
}

#[test]
#[ignore = "CUDA four-owner preflight and shared-bank fault controls"]
fn session_gpu_four_prefill_controls() {
    let (snapshot, source, layers, config) =
        seeded_hybrid_fixture(1024, RouterBiasProfile::Baseline);
    let limits = fixture_limits(&config, 1024);
    let first =
        Session::from_snapshot(snapshot, source, &layers, CudaDevice { index: 0 }, limits).unwrap();
    let model = first.device_model().clone();
    drop(first);
    let mut group: Vec<_> = (0..5)
        .map(|_| Session::from_device_model(model.clone(), limits).unwrap())
        .collect();
    let chunks: Vec<&[u32]> = vec![&[1, 2]; 4];
    let pristine = |group: &[Session<_>]| {
        assert!(group.iter().all(|s| s.status() == Status::Ready
            && s.committed.is_empty()
            && s.pending.is_empty()));
    };
    let mut owners: Vec<_> = group.iter_mut().collect();
    let error = prefill_grouped(&mut owners, &[&[1][..]; 5], &[true; 5]).unwrap_err();
    println!(
        "FOUR_CONTROL {}",
        json!({"case":"five owners","error":error})
    );
    pristine(&group);
    for (label, bad_chunks, flags) in [
        ("mismatched flags", chunks.clone(), vec![true; 3]),
        ("mismatched chunks", vec![&[1][..]; 3], vec![true; 4]),
        (
            "empty fourth",
            vec![&[1][..], &[2], &[3], &[]],
            vec![true; 4],
        ),
        (
            "invalid fourth token",
            vec![&[1][..], &[2], &[3], &[32]],
            vec![true; 4],
        ),
    ] {
        let mut owners: Vec<_> = group[..4].iter_mut().collect();
        let error = prefill_grouped(&mut owners, &bad_chunks, &flags).unwrap_err();
        println!("FOUR_CONTROL {}", json!({"case":label,"error":error}));
        pristine(&group);
    }
    // Each chunk is valid under its own bound, yet extra pooled temporaries
    // exceed their sum. Refusal must happen before any owner is dispatched.
    let mut budget = 0;
    for s in &mut group[..4] {
        s.limits.max_chunk_bytes = s.chunk_bytes(2).unwrap();
        budget += s.limits.max_chunk_bytes;
    }
    let mut owners: Vec<_> = group[..4].iter_mut().collect();
    let error = prefill_grouped(&mut owners, &chunks, &[true; 4]).unwrap_err();
    assert_eq!(
        error,
        "grouped prefill exceeds aggregate transient allowance"
    );
    println!(
        "FOUR_CONTROL {}",
        json!({"case":"aggregate allowance","budget":budget,"error":error})
    );
    pristine(&group);
    for s in &mut group[..4] {
        s.limits = limits;
    }
    group[3].fault = Some(Fault::AfterLayer(1));
    let mut owners: Vec<_> = group[..4].iter_mut().collect();
    let error = prefill_grouped(&mut owners, &chunks, &[true; 4]).unwrap_err();
    assert!(group.iter().all(|s| s.status() == Status::Poisoned));
    assert!(group.iter().all(|s| s.committed.is_empty()));
    println!(
        "FOUR_CONTROL {}",
        json!({"case":"fourth-owner fault poisons all five","error":error})
    );
}
