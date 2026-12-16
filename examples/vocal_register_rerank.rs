//! Goal `1807582a` + `c4460642`: Closed-Loop Vocal Register Proprioception Study,
//! `MeanCos` vs `Top25Cos` Calibration Check, Multi-Seed Variance & Blind A/B Listening Pack.
//!
//! Strictly uses `VocalRegisterBank` (`src/models/voxtral/register.rs`) fit ONLY on the
//! `12` matched-CFG training sentences (`r01..r12`) from `vocal_register_corpus` — ZERO overlap
//! with `r13..r20`, `ref_voice_v2.txt`, or the `6` brand-new everyday sentences `u01..u06`.
//! Zero sampled LLM tokens: Breeze TTS + frozen Voxtral `FastEncoder` + linear LDA projection.

#![recursion_limit = "256"]

use anybytes::Bytes;
use anyhow::{Context, Result, ensure};
use mary::{
    hear,
    model_collection::{open_model_collection, parse_collection_handle, snapshot_model_collection_for},
    models::{
        breeze::{
            generator::GenerationOptions,
            resident::{BreezeResident, BreezeVoiceConfig},
        },
        inkling::dmel::resample,
        voxtral::{
            VoxtralNvfp4,
            config::{DOWNSAMPLE, N_LEFT_PAD_TOKENS, SAMPLES_PER_TOK, delay_tokens},
            fast::{FastEncoder, LoadOptions, Weights},
            mel::VoxtralMel,
            pipeline::pad_audio,
            register::{
                RegisterAxisKind, RegisterReading, ScorePooling, VocalRegisterBank, compare_pair,
            },
            voiceprint::{DEFAULT_ACTIVE_REL_RMS, active_frame_mask},
        },
    },
    nn::nvfp4_gemm::PromptLane,
    persist::read_model_pile_snapshot_read_only,
    speech_options::SpeechOptions,
};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

const IN_RATE: usize = 24_000;
const SR: usize = 16_000;
const DIM: usize = 1280;

struct FreshSent {
    id: &'static str,
    text: &'static str,
}

// 6 completely fresh everyday conversational sentences (disjoint from r01..r20 and ref_voice_v2.txt)
const FRESH_SENTS: &[FreshSent] = &[
    FreshSent { id: "u01", text: "I put a fresh pot of coffee on before checking the morning build logs." },
    FreshSent { id: "u02", text: "Let's walk down to the river once the rain clears up a little." },
    FreshSent { id: "u03", text: "That small change in the cable bracket saved almost half a millimeter." },
    FreshSent { id: "u04", text: "I finished reading the chapter and left a short note in the margin." },
    FreshSent { id: "u05", text: "Can we test the two prints side by side on the workbench tonight?" },
    FreshSent { id: "u06", text: "The garlic and olive oil are already warming up in the pan." },
];

const FRESH_SEEDS: &[u64] = &[11, 23, 37, 53];

fn write_wav_pcm16_mono(path: &Path, pcm: &[f32], sample_rate: u32) -> Result<()> {
    let data_bytes = (pcm.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, out)?;
    Ok(())
}

fn read_wav_mono_16k(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE", "bad wav");
    let mut off = 12usize;
    let (mut fmt, mut ch, mut sr, mut bits) = (0u16, 0u16, 0u32, 0u16);
    let mut data: Option<&[u8]> = None;
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        off += 8;
        let end = (off + sz).min(bytes.len());
        if id == b"fmt " && end - off >= 16 {
            fmt = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap());
            ch = u16::from_le_bytes(bytes[off + 2..off + 4].try_into().unwrap());
            sr = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
            bits = u16::from_le_bytes(bytes[off + 14..off + 16].try_into().unwrap());
        } else if id == b"data" {
            data = Some(&bytes[off..end]);
        }
        off = end + (sz & 1);
    }
    let raw = data.context("missing data chunk")?;
    let mut mono = Vec::new();
    let ch = ch.max(1) as usize;
    if fmt == 1 && bits == 16 {
        let n = raw.len() / (2 * ch);
        mono.reserve(n);
        for i in 0..n {
            let mut sum = 0.0f32;
            for c in 0..ch {
                let p = (i * ch + c) * 2;
                sum += i16::from_le_bytes([raw[p], raw[p + 1]]) as f32 / 32768.0;
            }
            mono.push(sum / ch as f32);
        }
    } else if fmt == 3 && bits == 32 {
        let n = raw.len() / (4 * ch);
        mono.reserve(n);
        for i in 0..n {
            let mut sum = 0.0f32;
            for c in 0..ch {
                let p = (i * ch + c) * 4;
                sum += f32::from_le_bytes(raw[p..p + 4].try_into().unwrap());
            }
            mono.push(sum / ch as f32);
        }
    } else {
        anyhow::bail!("unsupported wav fmt={fmt} bits={bits}");
    }
    let pcm = if sr == SR as u32 { mono } else { resample(mono, sr as usize)? };
    Ok(pcm)
}

struct TapClip {
    stem: Vec<f32>,
    l08: Vec<f32>,
    l16: Vec<f32>,
    active: Vec<bool>,
}

fn extract_taps_3(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
) -> TapClip {
    let n_delay = delay_tokens(480);
    let n_active = pcm.len().div_ceil(SAMPLES_PER_TOK).max(1);
    let padded = pad_audio(pcm, n_delay);
    let mel = mel_ex.forward(&padded, true, device);
    let stem_t = encoder.stem(mel);
    let stem_clone = stem_t.clone();
    let mut caches = encoder.new_caches();
    let (l32_t, layer_taps) = encoder.forward_tapped(stem_t, &mut caches, &[8, 16]);
    let [_, total_enc, _] = l32_t.dims();
    let max_tok = (total_enc / DOWNSAMPLE).saturating_sub(N_LEFT_PAD_TOKENS);
    let n_tok = n_active.min(max_tok).max(1);

    let pool_t = |t: burn::tensor::Tensor<hear::Backend, 3>| -> Vec<f32> {
        t.narrow(1, N_LEFT_PAD_TOKENS * DOWNSAMPLE, n_tok * DOWNSAMPLE)
            .reshape([n_tok, DOWNSAMPLE, DIM])
            .mean_dim(1)
            .reshape([n_tok, DIM])
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap()
    };

    let stem = pool_t(stem_clone);
    let mut l08 = Vec::new();
    let mut l16 = Vec::new();
    for (ly, t) in layer_taps {
        if ly == 8 { l08 = pool_t(t); }
        else if ly == 16 { l16 = pool_t(t); }
    }
    let active = active_frame_mask(pcm, n_tok, SAMPLES_PER_TOK, DEFAULT_ACTIVE_REL_RMS);
    TapClip { stem, l08, l16, active }
}

fn auroc(pos: &[f32], neg: &[f32]) -> f64 {
    let mut wins = 0.0;
    let total = (pos.len() * neg.len()) as f64;
    for &p in pos {
        for &n in neg {
            if p > n { wins += 1.0; } else if p == n { wins += 0.5; }
        }
    }
    if total > 0.0 { wins / total } else { 0.0 }
}

fn pearson_r(xs: &[f32], ys: &[f32]) -> f64 {
    let n = xs.len().min(ys.len()) as f64;
    if n < 2.0 { return 0.0; }
    let mx = xs.iter().map(|&v| v as f64).sum::<f64>() / n;
    let my = ys.iter().map(|&v| v as f64).sum::<f64>() / n;
    let (mut cov, mut vx, mut vy) = (0.0, 0.0, 0.0);
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x as f64 - mx;
        let dy = y as f64 - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    if vx * vy > 1e-18 { cov / (vx * vy).sqrt() } else { 0.0 }
}

fn arg(args: &[String], k: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone())
}

fn run_synth(out_dir: &Path, pile: &Path, collection: &str, ref_wav: &Path, ref_txt: &Path) -> Result<()> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir.join("wav24k"))?;
    fs::create_dir_all(out_dir.join("wav16k"))?;
    let ref_bytes = Bytes::from_source(fs::read(ref_wav)?);
    let ref_text = fs::read_to_string(ref_txt)?.trim().to_string();
    ensure!(!ref_text.is_empty(), "empty reference text");

    let store = mary::persist::read_model_pile_snapshot_read_only(pile)?;
    let col = open_model_collection(&store, parse_collection_handle(collection)?)?;
    let models = snapshot_model_collection_for(&store, col)?;
    let cache_dir = out_dir.join("ref_cache");
    fs::create_dir_all(&cache_dir)?;
    let cfg = BreezeVoiceConfig {
        quantization: "nvfp4".into(),
        lane: PromptLane::parse("w4a4")?,
        reference_wav: ref_bytes,
        reference_text: ref_text,
        reference_cache: Some(cache_dir),
        direction: Some("Clear, conversational, and everyday.".into()),
        options: GenerationOptions {
            max_frames: 160,
            max_context: 1024,
            seed: FRESH_SEEDS[0],
            temperature: 0.75,
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.08,
            do_sample: true,
            cfg_scale: 1.5,
        },
    };
    let mut res = BreezeResident::load(&models, cfg)?;
    drop(models);
    drop(store);
    println!("BREEZE_READY s={:.1}", t0.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let regimes: &[(&str, bool, Option<&str>, f32)] = &[
        ("nodir_cfg10", true, None, 1.0),
        ("ev2a_cfg15", false, Some("Clear, conversational, and everyday."), 1.5),
    ];

    let mut man = String::from("clip_id\tsent_id\tregime\tseed\tcfg\twav24k\twav16k\tdur_s\n");
    for s in FRESH_SENTS {
        for &(rname, clear_dir, dir_opt, cfg_scale) in regimes {
            for &seed in FRESH_SEEDS {
                let cid = format!("{}_{}_s{}", s.id, rname, seed);
                let p24 = out_dir.join("wav24k").join(format!("{cid}.wav"));
                let p16 = out_dir.join("wav16k").join(format!("{cid}.wav"));
                let dur = if !p16.exists() || !p24.exists() {
                    res.set_seed(seed);
                    let sp = SpeechOptions {
                        direction: dir_opt.map(str::to_owned),
                        clear_direction: clear_dir,
                        cfg_scale: Some(cfg_scale),
                    };
                    let mut pcm24 = Vec::new();
                    res.synthesize_stream_with_options(s.text, &sp, |chunk: Vec<f32>| {
                        pcm24.extend_from_slice(&chunk);
                        Ok(())
                    })?;
                    let d = pcm24.len() as f64 / IN_RATE as f64;
                    write_wav_pcm16_mono(&p24, &pcm24, IN_RATE as u32)?;
                    let pcm16 = resample(pcm24, IN_RATE)?;
                    write_wav_pcm16_mono(&p16, &pcm16, SR as u32)?;
                    d
                } else {
                    let pcm16 = read_wav_mono_16k(&p16)?;
                    pcm16.len() as f64 / SR as f64
                };
                man.push_str(&format!("{cid}\t{}\t{rname}\t{seed}\t{cfg_scale:.1}\twav24k/{cid}.wav\twav16k/{cid}.wav\t{dur:.2}\n", s.id));
            }
        }
        println!("  SYNTH_DONE {} elapsed={:.1}s", s.id, t0.elapsed().as_secs_f64());
        let _ = std::io::stdout().flush();
    }
    fs::write(out_dir.join("manifest.tsv"), man)?;
    println!("SYNTH_48_OK total_s={:.1}", t0.elapsed().as_secs_f64());
    Ok(())
}

fn run_score(
    train_corpus: &Path,
    fresh_dir: &Path,
    blind_dir: &Path,
    pile: &Path,
    collection: &str,
    breeze_dir: &Path,
    timbre_dir: &Path,
) -> Result<()> {
    let t0 = Instant::now();
    println!("=== CLOSED-LOOP VOCAL REGISTER PROPRIOCEPTION & BLIND A/B PACK (1807582a + c4460642) ===");
    let store = read_model_pile_snapshot_read_only(pile)?;
    let col = open_model_collection(&store, parse_collection_handle(collection)?)?;
    let snap = snapshot_model_collection_for(&store, col)?;
    let model_nvfp4 = VoxtralNvfp4::from_snapshot(&snap)?;
    let stored = model_nvfp4.nvfp4_count();
    let loader = model_nvfp4.into_loader();
    let device = mary::nn::backend::hear::Device::default();
    let opts = LoadOptions {
        weights: Weights::F16,
        lane: mary::models::voxtral::fast::PromptLane::default(),
        fp4_device: (stored > 0).then(|| cubecl::cuda::CudaDevice { index: 0 }),
    };
    let mel_ex = VoxtralMel::<hear::Backend>::new(&device);
    let encoder = FastEncoder::<hear::Backend>::load(&loader, 2048, &opts, &device);
    drop(loader); drop(snap); drop(store);
    println!("  VOXTRAL_LOADED s={:.1}", t0.elapsed().as_secs_f64());

    // 1. Load r01..r20 (train=r01..r12, test=r13..r20)
    struct CorpRow { sent: String, split: String, reg: String, clip: TapClip }
    let mut corp = Vec::new();
    for (li, line) in fs::read_to_string(train_corpus.join("manifest.tsv"))?.lines().enumerate() {
        if li == 0 || line.trim().is_empty() { continue; }
        let c: Vec<&str> = line.split('\t').collect();
        let pcm = read_wav_mono_16k(&train_corpus.join(c[5]))?;
        corp.push(CorpRow { sent: c[1].into(), split: c[2].into(), reg: c[3].into(), clip: extract_taps_3(&mel_ex, &encoder, &device, &pcm) });
    }
    let collect_tap = |reg: &str, tap: usize| -> Vec<(&[f32], &[bool])> {
        corp.iter().filter(|r| r.split == "train" && r.reg == reg).map(|r| {
            let f: &[f32] = match tap { 0 => &r.clip.stem, 1 => &r.clip.l08, _ => &r.clip.l16 };
            (f, r.clip.active.as_slice())
        }).collect()
    };

    let bank = VocalRegisterBank::fit(
        DIM,
        &collect_tap("everyday", 0), &collect_tap("intimate_hush", 0),
        &collect_tap("everyday", 2), &collect_tap("intimate_hush", 2),
        &collect_tap("warm_playful", 1), &collect_tap("everyday", 1),
    )?;
    let vr_bytes = bank.to_le_bytes();
    let bank = VocalRegisterBank::from_le_bytes(&vr_bytes)?;
    fs::write(fresh_dir.join("vocal_register_bank.vr01"), &vr_bytes)?;
    println!("  BANK_VR01_OK bytes={} dim={}", vr_bytes.len(), bank.dim());

    // 2. Compare MeanCos vs Top25Cos vs UttCos on 8 unseen sentences r13..r20 + historical takes!
    println!("\n--- PART 1: POOLING COMPARISON (MeanCos vs Top25Cos vs UttCos) ON 8 UNSEEN SENTENCES (r13..r20) ---");
    let test_sents: Vec<String> = (13..=20).map(|i| format!("r{i:02}")).collect();
    let score_corp = |r: &CorpRow| bank.score_taps(&r.clip.stem, &r.clip.l08, &r.clip.l16, &r.clip.active).unwrap().unwrap();
    let mut test_reads: Vec<(&CorpRow, RegisterReading)> = corp.iter().filter(|r| r.split == "test").map(|r| (r, score_corp(r))).collect();

    for (albl, axis) in [
        ("EverydayStem", RegisterAxisKind::EverydayStem),
        ("EverydayL16 ", RegisterAxisKind::EverydayL16),
        ("WarmthL08   ", RegisterAxisKind::WarmthL08),
    ] {
        for (plbl, pool) in [
            ("MeanCos ", ScorePooling::MeanCos),
            ("Top25Cos", ScorePooling::Top25Cos),
            ("UttCos  ", ScorePooling::UttCos),
        ] {
            let get_vec = |reg: &str| -> Vec<f32> {
                test_sents.iter().map(|sid| {
                    test_reads.iter().find(|(r, _)| r.sent == *sid && r.reg == reg).unwrap().1.axis(axis).value(pool)
                }).collect()
            };
            let ev = get_vec("everyday");
            let ih = get_vec("intimate_hush");
            let uh = get_vec("undirected_hush");
            let wm = get_vec("warm_playful");
            if matches!(axis, RegisterAxisKind::WarmthL08) {
                let pair_ok = wm.iter().zip(&ev).filter(|(w, e)| w > e).count();
                println!("  {albl} | {plbl} | Warm>Ev={pair_ok}/8 AUC={:.3} | med_Ev={:+.4} med_Warm={:+.4}",
                    auroc(&wm, &ev), median(&ev), median(&wm));
            } else {
                let p_ih = ev.iter().zip(&ih).filter(|(e, h)| e > h).count();
                let p_uh = ev.iter().zip(&uh).filter(|(e, u)| e > u).count();
                let p_uh_gt_ih = uh.iter().zip(&ih).filter(|(u, h)| u > h).count();
                println!("  {albl} | {plbl} | Ev>IntH={p_ih}/8 (AUC={:.3}) | Ev>UndH={p_uh}/8 (AUC={:.3}) | UndH>IntH={p_uh_gt_ih}/8 | med(IH/UH/Ev/W)=({:+.4}/{:+.4}/{:+.4}/{:+.4})",
                    auroc(&ev, &ih), auroc(&ev, &uh), median(&ih), median(&uh), median(&ev), median(&wm));
            }
        }
    }
    test_reads.clear();

    // Historical 2-A vs neutral-float / none-cfg1 check under MeanCos vs Top25Cos
    let h_clips: Vec<(&str, PathBuf)> = vec![
        ("neutral-float", breeze_dir.join("live-reference-20261006/neutral-float.wav")),
        ("none-cfg1", breeze_dir.join("live-reference-20261030/candidates/none-cfg1.wav")),
        ("2-A (A-cfg1)", breeze_dir.join("live-reference-20261030/candidates/A-cfg1.wav")),
        ("g4-orig-p", breeze_dir.join("live-reference-20261116-gen2/g4-orig-p.wav")),
        ("D-cfg4 [glitch-note]", breeze_dir.join("live-reference-20261030/candidates/D-cfg4.wav")),
        ("none-seed1", timbre_dir.join("seeds/none-seed1.wav")),
        ("none-seed2", timbre_dir.join("seeds/none-seed2.wav")),
        ("none-seed42", timbre_dir.join("seeds/none-seed42.wav")),
        ("p-seed1", timbre_dir.join("seeds/p-seed1.wav")),
        ("p-seed2", timbre_dir.join("seeds/p-seed2.wav")),
        ("p-seed3", timbre_dir.join("seeds/p-seed3.wav")),
        ("p-seed4", timbre_dir.join("seeds/p-seed4.wav")),
        ("p-seed42", timbre_dir.join("seeds/p-seed42.wav")),
    ];
    println!("\n--- PART 2: HISTORICAL ANCHORS (MeanCos vs Top25Cos on EverydayStem & EverydayL16) ---");
    for (lbl, path) in &h_clips {
        let pcm = read_wav_mono_16k(path)?;
        let t = extract_taps_3(&mel_ex, &encoder, &device, &pcm);
        let rd = bank.score_taps(&t.stem, &t.l08, &t.l16, &t.active)?.unwrap();
        println!(
            "  {:22} | Stem(mean={:+.4} top25={:+.4}) | L16(mean={:+.4} top25={:+.4}) | WarmL08(mean={:+.4})",
            lbl, rd.everyday_stem.mean_cos, rd.everyday_stem.top25_cos, rd.everyday_l16.mean_cos, rd.everyday_l16.top25_cos, rd.warmth_l08.mean_cos
        );
    }

    // 3. Score ALL 48 fresh takes (u01..u06 x 4 seeds x 2 regimes) and measure latency!
    println!("\n--- PART 3: 48 FRESH TAKES (u01..u06 x 4 SEEDS x NoDir cfg=1.0 & Everyday2A cfg=1.5) ---");
    struct FreshRow {
        cid: String,
        sent: String,
        regime: String,
        seed: u64,
        wav24k: String,
        dur_s: f64,
        rd: RegisterReading,
    }
    let mut fresh_rows = Vec::new();
    let mut lat_ms = Vec::new();
    for (li, line) in fs::read_to_string(fresh_dir.join("manifest.tsv"))?.lines().enumerate() {
        if li == 0 || line.trim().is_empty() { continue; }
        let c: Vec<&str> = line.split('\t').collect();
        let pcm = read_wav_mono_16k(&fresh_dir.join(c[6]))?;
        let ts = Instant::now();
        let t = extract_taps_3(&mel_ex, &encoder, &device, &pcm);
        let rd = bank.score_taps(&t.stem, &t.l08, &t.l16, &t.active)?.context("zero active frames")?;
        lat_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
        fresh_rows.push(FreshRow {
            cid: c[0].into(),
            sent: c[1].into(),
            regime: c[2].into(),
            seed: c[3].parse()?,
            wav24k: c[5].into(),
            dur_s: c[7].parse()?,
            rd,
        });
    }
    lat_ms.sort_by(|a, b| a.total_cmp(b));
    let med_ms = lat_ms[lat_ms.len() / 2];
    let max_ms = *lat_ms.last().unwrap();
    println!("  FROZEN_VOXTRAL_3TAP_SCORE_LATENCY: n={} median={:.1}ms max={:.1}ms (warm clips)", lat_ms.len(), med_ms, max_ms);

    for reg in ["nodir_cfg10", "ev2a_cfg15"] {
        let mut spreads_l16 = Vec::new();
        let mut spreads_stem = Vec::new();
        let mut all_l16 = Vec::new();
        let mut all_stem = Vec::new();
        let mut best_l16 = Vec::new();
        let mut worst_l16 = Vec::new();
        let mut concord_ok = 0usize;
        let mut concord_tot = 0usize;

        println!("\n  Regime: {reg} (MeanCos pooling):");
        for s in FRESH_SENTS {
            let group: Vec<&FreshRow> = fresh_rows.iter().filter(|r| r.sent == s.id && r.regime == reg).collect();
            let mut by_l16 = group.clone();
            by_l16.sort_by(|a, b| a.rd.everyday_l16.mean_cos.total_cmp(&b.rd.everyday_l16.mean_cos));
            let lo = by_l16[0];
            let hi = by_l16[by_l16.len() - 1];
            let sp_l16 = hi.rd.everyday_l16.mean_cos - lo.rd.everyday_l16.mean_cos;
            let s_min = group.iter().map(|r| r.rd.everyday_stem.mean_cos).fold(f32::INFINITY, f32::min);
            let s_max = group.iter().map(|r| r.rd.everyday_stem.mean_cos).fold(f32::NEG_INFINITY, f32::max);
            spreads_l16.push(sp_l16);
            spreads_stem.push(s_max - s_min);
            worst_l16.push(lo.rd.everyday_l16.mean_cos);
            best_l16.push(hi.rd.everyday_l16.mean_cos);
            for r in &group {
                all_l16.push(r.rd.everyday_l16.mean_cos);
                all_stem.push(r.rd.everyday_stem.mean_cos);
            }
            for i in 0..group.len() {
                for j in (i + 1)..group.len() {
                    let c_l16 = compare_pair(&group[i].rd, &group[j].rd, RegisterAxisKind::EverydayL16, ScorePooling::MeanCos);
                    let c_stm = compare_pair(&group[i].rd, &group[j].rd, RegisterAxisKind::EverydayStem, ScorePooling::MeanCos);
                    concord_tot += 1;
                    if c_l16.order == c_stm.order { concord_ok += 1; }
                }
            }
            println!(
                "    {} | L16_mean: lo=s{}({:+.4}) hi=s{}({:+.4}) diff={:+.4} | Stem_mean: lo={:+.4} hi={:+.4} diff={:+.4} | WarmL08(lo/hi)=({:+.4}/{:+.4})",
                s.id, lo.seed, lo.rd.everyday_l16.mean_cos, hi.seed, hi.rd.everyday_l16.mean_cos, sp_l16,
                lo.rd.everyday_stem.mean_cos, hi.rd.everyday_stem.mean_cos, hi.rd.everyday_stem.mean_cos - lo.rd.everyday_stem.mean_cos,
                lo.rd.warmth_l08.mean_cos, hi.rd.warmth_l08.mean_cos
            );
        }
        println!(
            "  SUMMARY {reg}: L16_mean med(worst/all/best)=({:+.4}/{:+.4}/{:+.4}) med_spread={:+.4} | Stem_spread_med={:+.4} | Stem-vs-L16 concordance={concord_ok}/{concord_tot} ({:.1}%) r={:.3}",
            median(&worst_l16), median(&all_l16), median(&best_l16), median(&spreads_l16), median(&spreads_stem),
            100.0 * concord_ok as f64 / concord_tot.max(1) as f64, pearson_r(&all_stem, &all_l16)
        );
    }

    // 4. Export randomized Blind A/B Listening Pack for u01..u04 (NoDir + Everyday2A = 8 pairs = 16 WAVs)
    let audio_dir = blind_dir.join("clips");
    fs::create_dir_all(&audio_dir)?;
    let mut sheet = String::from(
        "BLIND A/B VOCAL REGISTER LISTENING SHEET (1807582a / c4460642)\n\
         No scores or keys are included in this folder.\n\
         For each pair (A vs B of the same sentence), please record:\n\
           1) Which sounds more hushed?   [A | B | can't tell]\n\
           2) Which would you keep?       [A | B | neither]\n\
           3) Any synthesis glitch?       [glitch_A: y/n, glitch_B: y/n]\n\n",
    );
    let mut key = String::from("pair_id\tsent_id\tregime\tA_clip\tB_clip\tA_l16_mean\tB_l16_mean\tdiff_B_minus_A_l16\tA_stem_mean\tB_stem_mean\tA_warm_l08\tB_warm_l08\thigher_everyday_l16\ttext\n");
    let mut pair_idx = 0usize;
    for reg in ["nodir_cfg10", "ev2a_cfg15"] {
        for (si, s) in FRESH_SENTS.iter().take(4).enumerate() {
            pair_idx += 1;
            let mut group: Vec<&FreshRow> = fresh_rows.iter().filter(|r| r.sent == s.id && r.regime == reg).collect();
            group.sort_by(|a, b| a.rd.everyday_l16.mean_cos.total_cmp(&b.rd.everyday_l16.mean_cos));
            let lo = group[0];
            let hi = group[group.len() - 1];
            // Balanced A/B assignment (2 A and 2 B per regime, blind!)
            let flip = ((pair_idx + if reg.starts_with("ev2a") { 1 } else { 0 }) % 2) == 0;
            let (a_row, b_row, higher) = if flip { (hi, lo, "A") } else { (lo, hi, "B") };
            let pid = format!("pair_{pair_idx:02}");
            let fa = format!("{pid}_A.wav");
            let fb = format!("{pid}_B.wav");
            fs::copy(fresh_dir.join(&a_row.wav24k), audio_dir.join(&fa))?;
            fs::copy(fresh_dir.join(&b_row.wav24k), audio_dir.join(&fb))?;
            sheet.push_str(&format!(
                "{pid}: {fa} vs {fb}\n  text: \"{}\"\n  more_hushed: ___ | keep: ___ | glitch_A: ___ | glitch_B: ___\n\n",
                s.text
            ));
            let cmp = compare_pair(&a_row.rd, &b_row.rd, RegisterAxisKind::EverydayL16, ScorePooling::MeanCos);
            key.push_str(&format!(
                "{pid}\t{}\t{reg}\t{}\t{}\t{:+.5}\t{:+.5}\t{:+.5}\t{:+.5}\t{:+.5}\t{:+.5}\t{:+.5}\t{higher}\t{}\n",
                s.id, a_row.cid, b_row.cid,
                cmp.score_a, cmp.score_b, cmp.signed_diff,
                a_row.rd.everyday_stem.mean_cos, b_row.rd.everyday_stem.mean_cos,
                a_row.rd.warmth_l08.mean_cos, b_row.rd.warmth_l08.mean_cos,
                s.text
            ));
        }
    }
    fs::write(audio_dir.join("LISTENING_SHEET.txt"), &sheet)?;
    fs::write(blind_dir.join("KEY.tsv"), &key)?;
    println!("\n  BLIND_AB_PACK_WRITTEN: {} (8 pairs = 16 WAVs + separate KEY.tsv)", blind_dir.display());
    println!("VOCAL_REGISTER_RERANK_OK total_s={:.1}", t0.elapsed().as_secs_f64());
    Ok(())
}

fn median(v: &[f32]) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    if s.is_empty() { 0.0 } else { s[s.len() / 2] }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mode = arg(&args, "--mode").context("pass --mode synth|score")?;
    let pile = PathBuf::from(arg(&args, "--pile").unwrap_or_else(|| "/home/liora/.local/share/triblespace/custody/self.pile".into()));
    let breeze_dir = PathBuf::from(arg(&args, "--breeze-dir").unwrap_or_else(|| "/home/liora/models/breeze-tts2".into()));
    let timbre_dir = PathBuf::from(arg(&args, "--timbre-dir").unwrap_or_else(|| "/home/liora/models/qwen3tts-base-20261116/timbre-receipts".into()));
    let fresh_dir = PathBuf::from(arg(&args, "--fresh-dir").context("pass --fresh-dir")?);

    match mode.as_str() {
        "synth" => {
            let col = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
            let ref_wav = breeze_dir.join("live-reference-20261006/neutral-float.wav");
            let ref_txt = breeze_dir.join("live-reference-20261006/ref_voice_v2.txt");
            run_synth(&fresh_dir, &pile, &col, &ref_wav, &ref_txt)?;
        }
        "score" => {
            let col = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
            let train_corpus = PathBuf::from(arg(&args, "--train-corpus").context("pass --train-corpus")?);
            let blind_dir = PathBuf::from(arg(&args, "--blind-dir").context("pass --blind-dir")?);
            run_score(&train_corpus, &fresh_dir, &blind_dir, &pile, &col, &breeze_dir, &timbre_dir)?;
        }
        other => anyhow::bail!("unknown mode {other}"),
    }
    Ok(())
}
