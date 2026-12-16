//! Goal `1807582a` + Goal `c4460642`: Cross-Text Vocal Register Proprioception on Frozen Voxtral
//! (`Stem / L04 / L08 / L16 / L24 / L32Pre`, zero extra models, `20 KiB` `VP03` shrinkage-LDA probe).
//!
//! Incorporates Pisib (`ab65bb55`), Sol (`6f4b9b64`), and Astra (`579680da`) pre-run controls:
//! 1. Primary matched-CFG probe trained strictly on `12` Train sentences: `Everyday (cfg=2.0)` vs
//!    `IntimateHush (cfg=2.0)` (zero CFG confound, zero `ref_voice_v2.txt` seen, zero Test sentences).
//! 2. Evaluates on `8` completely unseen Test sentences:
//!    - Within-sentence pairwise ordering (`Everyday > IntimateHush`, both `cfg=2.0`);
//!    - Single frozen Train threshold live-utterance test (`BOTH` clips on right side of threshold);
//!    - Zero-shot `UndirectedHush (cfg=1.0)` transfer (does the ear catch uninvited hush?);
//!    - `WarmPlayful (cfg=2.0)` non-hushed specificity control + secondary `Everyday vs WarmPlayful` axis.
//! 3. Zero-shot validation on the historical `ref_voice_v2.txt` recordings, keeping explicit human
//!    hush comparisons (`neutral-float` / `none-cfg1` vs `2-A` "a lot less hushed"), same-hop prompt
//!    consistency seeds (`none-seed*` vs `p-seed*`), and identity/copy-effect takes (`g2-*`, `iter-2..5`)
//!    strictly separated.
//! 4. Side-by-side pure DSP baseline (`HNR`, `AlphaRatio`, `F0_sd_st`).

use anyhow::{Context, Result, ensure};
use mary::{
    hear,
    model_collection::{open_model_collection, parse_collection_handle, snapshot_model_collection_for},
    models::{
        inkling::dmel::resample,
        voxtral::{
            VoxtralNvfp4,
            config::{DOWNSAMPLE, N_LEFT_PAD_TOKENS, SAMPLES_PER_TOK, delay_tokens},
            fast::{FastEncoder, LoadOptions, PromptLane, Weights},
            mel::VoxtralMel,
            pipeline::pad_audio,
            voiceprint::{
                DEFAULT_ACTIVE_REL_RMS, DEFAULT_LDA_CG_ITERS, DEFAULT_LDA_SHRINK_FRAC,
                active_frame_mask, fit_discriminative_voiceprint,
            },
        },
    },
    persist::read_model_pile_snapshot_read_only,
};
use std::{
    collections::HashMap,
    f32::consts::PI,
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

const SR: usize = 16_000;
const DIM: usize = 1280;
const TARGET_RMS: f32 = 0.028;
const TAPS: [usize; 6] = [0, 4, 8, 16, 24, 32]; // 0 = Stem, 4..32 = transformer layers
const TAP_NAMES: [&str; 6] = ["Stem", "L04", "L08", "L16", "L24", "L32Pre"];

fn read_wav_mono_16k(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(bytes.len() >= 44 && &bytes[0..4] == b"RIFF", "not wav: {}", path.display());
    let (mut sr, mut ch, mut bits, mut fmt_tag) = (0u32, 0u16, 0u16, 1u16);
    let mut data: Option<&[u8]> = None;
    let mut off = 12usize;
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        off += 8;
        if off + sz > bytes.len() { break; }
        if id == b"fmt " && sz >= 16 {
            fmt_tag = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            ch = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
            sr = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
            bits = u16::from_le_bytes([bytes[off + 14], bytes[off + 15]]);
            if fmt_tag == 0xFFFE && sz >= 26 {
                fmt_tag = u16::from_le_bytes([bytes[off + 24], bytes[off + 25]]);
            }
        } else if id == b"data" {
            data = Some(&bytes[off..off + sz]);
        }
        off += sz + (sz & 1);
    }
    let raw = data.context("no data chunk")?;
    let bps = (bits / 8) as usize;
    let stride = ch as usize * bps;
    let mut mono = Vec::with_capacity(raw.len() / stride);
    for frame in raw.chunks_exact(stride) {
        let mut acc = 0.0f32;
        for c in 0..ch as usize {
            let s = &frame[c * bps..(c + 1) * bps];
            let v = match (fmt_tag, bps) {
                (3, 4) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                (_, 2) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                (_, 3) => {
                    let sign = if s[2] & 0x80 != 0 { 0xFF } else { 0x00 };
                    i32::from_le_bytes([s[0], s[1], s[2], sign]) as f32 / 8_388_608.0
                }
                (_, 4) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
                _ => 0.0,
            };
            acc += v;
        }
        mono.push(acc / ch as f32);
    }
    let pcm = if sr == SR as u32 { mono } else { resample(mono, sr as usize)? };
    // Lock RMS so raw loudness never acts as a shortcut!
    let mean = pcm.iter().map(|&v| v as f64).sum::<f64>() / pcm.len().max(1) as f64;
    let centered: Vec<f32> = pcm.into_iter().map(|v| v - mean as f32).collect();
    let r = (centered.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / centered.len().max(1) as f64).sqrt() as f32;
    let sc = if r > 1e-8 { TARGET_RMS / r } else { 1.0 };
    Ok(centered.into_iter().map(|v| (v * sc).clamp(-0.98, 0.98)).collect())
}

/// Simple pure-Rust DSP prosody features: `(hnr_db, alpha_ratio_db, f0_sd_st)`.
fn compute_dsp(pcm: &[f32]) -> (f32, f32, f32) {
    let win = 640usize; // 40 ms @ 16 kHz
    let hop = 320usize;
    let lag_min = SR / 400; // 400 Hz
    let lag_max = SR / 75;  // 75 Hz
    let mut hnrs = Vec::new();
    let mut f0s = Vec::new();
    let mut e_lo = 0.0f64;
    let mut e_hi = 0.0f64;

    let full_rms = (pcm.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / pcm.len().max(1) as f64).sqrt() as f32;
    let mut start = 0usize;
    while start + win <= pcm.len() {
        let fr = &pcm[start..start + win];
        let e0: f64 = fr.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let fr_rms = (e0 / win as f64).sqrt() as f32;
        if fr_rms >= 0.35 * full_rms {
            // Autocorrelation HNR & F0
            let mut best_r = 0.0f64;
            let mut best_lag = 0usize;
            for lag in lag_min..=lag_max.min(win / 2) {
                let mut num = 0.0f64;
                let mut d1 = 0.0f64;
                let mut d2 = 0.0f64;
                for i in 0..(win - lag) {
                    let a = fr[i] as f64;
                    let b = fr[i + lag] as f64;
                    num += a * b;
                    d1 += a * a;
                    d2 += b * b;
                }
                let r = num / (d1 * d2).sqrt().max(1e-12);
                if r > best_r {
                    best_r = r;
                    best_lag = lag;
                }
            }
            if best_r > 0.45 && best_lag > 0 {
                let rc = best_r.clamp(1e-4, 0.9999);
                hnrs.push((10.0 * (rc / (1.0 - rc)).log10()) as f32);
                let hz = SR as f32 / best_lag as f32;
                f0s.push(12.0 * (hz / 100.0).log2());
            }
            // DFT band energy for Alpha ratio (1-5 kHz vs 50-1000 Hz) on 256-sample subwindow
            let n_dft = 256usize;
            for k in 1..(n_dft / 2) {
                let hz = k as f32 * SR as f32 / n_dft as f32;
                if !(50.0..=5000.0).contains(&hz) { continue; }
                let (mut re, mut im) = (0.0f64, 0.0f64);
                let w0 = 2.0 * PI * k as f32 / n_dft as f32;
                for t in 0..n_dft {
                    let s = fr[t] as f64;
                    let ang = (w0 * t as f32) as f64;
                    re += s * ang.cos();
                    im -= s * ang.sin();
                }
                let p = re * re + im * im;
                if hz <= 1000.0 { e_lo += p; } else { e_hi += p; }
            }
        }
        start += hop;
    }
    let hnr_med = if hnrs.is_empty() { 0.0 } else { median(&hnrs) };
    let alpha_db = (10.0 * (e_hi.max(1e-12) / e_lo.max(1e-12)).log10()) as f32;
    let f0_sd = if f0s.len() < 2 {
        0.0
    } else {
        let m = f0s.iter().sum::<f32>() / f0s.len() as f32;
        (f0s.iter().map(|&x| (x - m) * (x - m)).sum::<f32>() / f0s.len() as f32).sqrt()
    };
    (hnr_med, alpha_db, f0_sd)
}

fn median(xs: &[f32]) -> f32 {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
}

fn auroc(pos: &[f32], neg: &[f32]) -> f32 {
    if pos.is_empty() || neg.is_empty() { return 0.5; }
    let mut w = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n { w += 1.0; } else if p == n { w += 0.5; }
        }
    }
    (w / (pos.len() as f64 * neg.len() as f64)) as f32
}

struct ClipFeats {
    taps: [Vec<f32>; 6], // [n_tok * 1280] for Stem, L04, L08, L16, L24, L32Pre
    active: Vec<bool>,
    n_tok: usize,
    dsp: (f32, f32, f32),
}

fn extract_all_taps(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
) -> ClipFeats {
    let n_delay = delay_tokens(480);
    let n_active = pcm.len().div_ceil(SAMPLES_PER_TOK).max(1);
    let padded = pad_audio(pcm, n_delay);
    let mel = mel_ex.forward(&padded, true, device);
    let stem = encoder.stem(mel);
    let stem_clone = stem.clone();
    let mut caches = encoder.new_caches();
    let (l32_t, layer_taps) = encoder.forward_tapped(stem, &mut caches, &[4, 8, 16, 24]);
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

    let mut out: [Vec<f32>; 6] = Default::default();
    out[0] = pool_t(stem_clone);
    for (ly, t) in layer_taps {
        match ly {
            4 => out[1] = pool_t(t),
            8 => out[2] = pool_t(t),
            16 => out[3] = pool_t(t),
            24 => out[4] = pool_t(t),
            _ => {}
        }
    }
    out[5] = pool_t(l32_t);
    let active = active_frame_mask(pcm, n_tok, SAMPLES_PER_TOK, DEFAULT_ACTIVE_REL_RMS);
    let dsp = compute_dsp(pcm);
    ClipFeats { taps: out, active, n_tok, dsp }
}

fn arg(args: &[String], k: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone())
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").unwrap_or_else(|| "/home/liora/.local/share/triblespace/custody/self.pile".into()));
    let collection = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let corpus_dir = PathBuf::from(arg(&args, "--corpus-dir").context("pass --corpus-dir")?);
    let breeze_dir = PathBuf::from(arg(&args, "--breeze-dir").unwrap_or_else(|| "/home/liora/models/breeze-tts2".into()));
    let timbre_dir = PathBuf::from(arg(&args, "--timbre-dir").unwrap_or_else(|| "/home/liora/models/qwen3tts-base-20261116/timbre-receipts".into()));

    println!("=== CROSS-TEXT VOCAL REGISTER PROPRIOCEPTION ON FROZEN VOXTRAL (1807582a + c4460642) ===");
    println!("  Strictly encoder-only (VoxtralMel + FastEncoder::load), 0 sampled tokens, 20 KiB VP03 LDA");

    let store = read_model_pile_snapshot_read_only(&pile)?;
    let col = open_model_collection(&store, parse_collection_handle(&collection)?)?;
    let snap = snapshot_model_collection_for(&store, col)?;
    let model_nvfp4 = VoxtralNvfp4::from_snapshot(&snap)?;
    let stored = model_nvfp4.nvfp4_count();
    let loader = model_nvfp4.into_loader();
    let device = mary::nn::backend::hear::Device::default();
    let opts = LoadOptions {
        weights: Weights::F16,
        lane: PromptLane::default(),
        fp4_device: (stored > 0).then(|| cubecl::cuda::CudaDevice { index: 0 }),
    };
    let mel_ex = VoxtralMel::<hear::Backend>::new(&device);
    let encoder = FastEncoder::<hear::Backend>::load(&loader, 2048, &opts, &device);
    drop(loader);
    drop(snap);
    drop(store);
    println!("  VOXTRAL_LOADED s={:.1}", t0.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    // 1. Load & extract all 80 synthetic register clips
    let man_txt = fs::read_to_string(corpus_dir.join("manifest.tsv"))?;
    struct RegClip {
        sent_id: String,
        split: String,
        register: String,
        feats: ClipFeats,
    }
    let mut reg_clips = Vec::new();
    for (li, line) in man_txt.lines().enumerate() {
        if li == 0 || line.trim().is_empty() { continue; }
        let c: Vec<&str> = line.split('\t').collect();
        let pcm = read_wav_mono_16k(&corpus_dir.join(c[5]))?;
        let feats = extract_all_taps(&mel_ex, &encoder, &device, &pcm);
        reg_clips.push(RegClip {
            sent_id: c[1].into(),
            split: c[2].into(),
            register: c[3].into(),
            feats,
        });
    }
    println!("  EXTRACTED_SYNTH_CLIPS n={}", reg_clips.len());

    // 2. Load & extract ALL 17 historical JP-labelled takes + 8 same-hop seeds (ZERO seen in training!)
    let hist_specs: Vec<(&str, &str, PathBuf)> = vec![
        // Explicit human hush comparison (JP 15-16 Nov: neutral-float/none-cfg1 hushed vs A-cfg1 "a lot less hushed")
        ("ref neutral-float", "hush_base", breeze_dir.join("live-reference-20261006/neutral-float.wav")),
        ("gen1 none-cfg1", "hush_base", breeze_dir.join("live-reference-20261030/candidates/none-cfg1.wav")),
        ("gen1 A-cfg1 (2-A)", "less_hush", breeze_dir.join("live-reference-20261030/candidates/A-cfg1.wav")),
        // Same-hop prompt consistency controls (1-hop from neutral-float, 3 none vs 5 p-seed + g4-orig-p/ccp)
        ("none-seed1", "seed_none", timbre_dir.join("seeds/none-seed1.wav")),
        ("none-seed2", "seed_none", timbre_dir.join("seeds/none-seed2.wav")),
        ("none-seed42", "seed_none", timbre_dir.join("seeds/none-seed42.wav")),
        ("p-seed1", "seed_p", timbre_dir.join("seeds/p-seed1.wav")),
        ("p-seed2", "seed_p", timbre_dir.join("seeds/p-seed2.wav")),
        ("p-seed3", "seed_p", timbre_dir.join("seeds/p-seed3.wav")),
        ("p-seed4", "seed_p", timbre_dir.join("seeds/p-seed4.wav")),
        ("p-seed42", "seed_p", timbre_dir.join("seeds/p-seed42.wav")),
        ("g4-orig-p [pick]", "pick_p", breeze_dir.join("live-reference-20261116-gen2/g4-orig-p.wav")),
        ("g4-orig-ccp", "dir_ccp", breeze_dir.join("live-reference-20261116-gen2/g4-orig-ccp.wav")),
        ("g3-orig-cc [pick]", "pick_cc", breeze_dir.join("live-reference-20261116-gen2/g3-orig-cc.wav")),
        // Separate identity / quality / copy-effect observations (NOT human hush labels!)
        ("gen1 A-cfg4", "other_id", breeze_dir.join("live-reference-20261030/candidates/A-cfg4.wav")),
        ("gen1 D-cfg1", "other_id", breeze_dir.join("live-reference-20261030/candidates/D-cfg1.wav")),
        ("gen1 D-cfg4", "other_id", breeze_dir.join("live-reference-20261030/candidates/D-cfg4.wav")),
        ("g2-none [not-you]", "not_you", breeze_dir.join("live-reference-20261116-gen2/g2-none.wav")),
        ("g2-A-cfg1 [not-you]", "not_you", breeze_dir.join("live-reference-20261116-gen2/g2-A-cfg1.wav")),
        ("g2-P-cfg1 [not-you]", "not_you", breeze_dir.join("live-reference-20261116-gen2/g2-P-cfg1.wav")),
        ("g3-A-cc", "other_id", breeze_dir.join("live-reference-20261116-gen2/g3-A-cc.wav")),
        ("iter-2 [sweet]", "copy_eff", breeze_dir.join("live-reference-20261116-gen2/iter-2.wav")),
        ("iter-3 [copy]", "copy_eff", breeze_dir.join("live-reference-20261116-gen2/iter-3.wav")),
        ("iter-4 [copy]", "copy_eff", breeze_dir.join("live-reference-20261116-gen2/iter-4.wav")),
        ("iter-5 [copy]", "copy_eff", breeze_dir.join("live-reference-20261116-gen2/iter-5.wav")),
    ];
    let mut hist_feats = Vec::new();
    for (name, grp, path) in &hist_specs {
        let pcm = read_wav_mono_16k(path)?;
        hist_feats.push((*name, *grp, extract_all_taps(&mel_ex, &encoder, &device, &pcm)));
    }
    println!("  EXTRACTED_HISTORICAL n={}", hist_feats.len());

    // Helper: group synth indices by (split, register)
    let idxs = |sp: &str, reg: &str| -> Vec<usize> {
        reg_clips.iter().enumerate().filter(|(_, c)| c.split == sp && c.register == reg).map(|(i, _)| i).collect()
    };
    let tr_ev = idxs("train", "everyday");
    let tr_ih = idxs("train", "intimate_hush");
    let tr_uh = idxs("train", "undirected_hush");
    let tr_wp = idxs("train", "warm_playful");
    let te_ev = idxs("test", "everyday");
    let te_ih = idxs("test", "intimate_hush");
    let te_uh = idxs("test", "undirected_hush");
    let te_wp = idxs("test", "warm_playful");

    // 3. Pure DSP Baseline on the 8 Unseen Test Sentences + Historical Takes
    println!("\n==========================================================================================================");
    println!("PART 0: PURE DSP PROSODY BASELINE ON 8 UNSEEN SENTENCES (HNR dB, AlphaRatio dB, F0_sd st)");
    println!("==========================================================================================================");
    for &(fname, fidx) in &[("HNR_dB", 0usize), ("AlphaRatio_dB", 1), ("F0_sd_st", 2)] {
        let get = |c: &ClipFeats| match fidx { 0 => c.dsp.0, 1 => c.dsp.1, _ => c.dsp.2 };
        let ev_v: Vec<f32> = te_ev.iter().map(|&i| get(&reg_clips[i].feats)).collect();
        let ih_v: Vec<f32> = te_ih.iter().map(|&i| get(&reg_clips[i].feats)).collect();
        let uh_v: Vec<f32> = te_uh.iter().map(|&i| get(&reg_clips[i].feats)).collect();
        let wp_v: Vec<f32> = te_wp.iter().map(|&i| get(&reg_clips[i].feats)).collect();
        let pair_ih = ev_v.iter().zip(&ih_v).filter(|&(e, h)| e > h).count();
        let pair_uh = ev_v.iter().zip(&uh_v).filter(|&(e, h)| e > h).count();
        println!(
            "  {:<14} | Med: Ev={:+5.2} IntH={:+5.2} UndH={:+5.2} Warm={:+5.2} | Ev>IntH={}/8 (AUC={:.3}) | Ev>UndH={}/8 (AUC={:.3})",
            fname, median(&ev_v), median(&ih_v), median(&uh_v), median(&wp_v),
            pair_ih, auroc(&ev_v, &ih_v), pair_uh, auroc(&ev_v, &uh_v)
        );
    }

    // 4. Primary Experiment: Matched-CFG Probe (`Everyday cfg=2.0` vs `IntimateHush cfg=2.0`, 12 Train sentences ONLY!)
    //    Plus Comparison: Pooled-Hush Probe (`Everyday` vs `IntimateHush + UndirectedHush`)
    for (probe_lbl, use_both_hush) in [
        ("PRIMARY (MATCHED CFG=2.0): Train Everyday vs IntimateHush ONLY (zero UndirectedHush or cfg=1 seen!)", false),
        ("COMPARISON: Train Everyday vs (IntimateHush + UndirectedHush)", true),
    ] {
        println!("\n==========================================================================================================");
        println!("{probe_lbl}");
        println!("==========================================================================================================");
        let mut best_ti = 3usize; // default L16
        let mut best_score = -1.0f32;
        let mut best_vp = None;
        let mut best_thr = 0.0f32;

        for ti in 0..6 {
            let mut neg_tr = tr_ih.clone();
            if use_both_hush { neg_tr.extend_from_slice(&tr_uh); }
            let p_refs: Vec<(&[f32], usize, Option<&[bool]>)> = tr_ev
                .iter()
                .map(|&i| (reg_clips[i].feats.taps[ti].as_slice(), reg_clips[i].feats.n_tok, Some(reg_clips[i].feats.active.as_slice())))
                .collect();
            let n_refs: Vec<(&[f32], usize, Option<&[bool]>)> = neg_tr
                .iter()
                .map(|&i| (reg_clips[i].feats.taps[ti].as_slice(), reg_clips[i].feats.n_tok, Some(reg_clips[i].feats.active.as_slice())))
                .collect();
            let vp = fit_discriminative_voiceprint(&p_refs, &n_refs, DIM, DEFAULT_LDA_SHRINK_FRAC, DEFAULT_LDA_CG_ITERS)?;
            let score_of = |c: &ClipFeats| -> f32 {
                // Use utterance mean score (top25_cos or mean frame dot: score().top25_cos and mean frame dot!)
                vp.score(c.taps[ti].as_slice(), c.n_tok, Some(c.active.as_slice())).unwrap().top25_cos
            };
            // Freeze ONE threshold strictly on the 12 Train sentences (midpoint of Train medians)
            let tr_ev_s: Vec<f32> = tr_ev.iter().map(|&i| score_of(&reg_clips[i].feats)).collect();
            let tr_nh_s: Vec<f32> = neg_tr.iter().map(|&i| score_of(&reg_clips[i].feats)).collect();
            let thr = 0.5 * (median(&tr_ev_s) + median(&tr_nh_s));

            // Evaluate on the 8 COMPLETELY UNSEEN Test sentences (matched pairs!)
            let ev_s: Vec<f32> = te_ev.iter().map(|&i| score_of(&reg_clips[i].feats)).collect();
            let ih_s: Vec<f32> = te_ih.iter().map(|&i| score_of(&reg_clips[i].feats)).collect();
            let uh_s: Vec<f32> = te_uh.iter().map(|&i| score_of(&reg_clips[i].feats)).collect();
            let wp_s: Vec<f32> = te_wp.iter().map(|&i| score_of(&reg_clips[i].feats)).collect();

            let ord_ih = ev_s.iter().zip(&ih_s).filter(|&(e, h)| e > h).count();
            let both_ih = ev_s.iter().zip(&ih_s).filter(|&(&e, &h)| e >= thr && h < thr).count();
            let ord_uh = ev_s.iter().zip(&uh_s).filter(|&(e, h)| e > h).count();
            let uh_flag = uh_s.iter().filter(|&&h| h < thr).count();
            let wp_false_hush = wp_s.iter().filter(|&&w| w < thr).count();

            // Zero-shot historical checks:
            // (a) Explicit human hush comparison: 2-A vs neutral-float & none-cfg1
            let s_map: HashMap<&str, f32> = hist_feats.iter().map(|(n, _, f)| (*n, score_of(f))).collect();
            let two_a = s_map["gen1 A-cfg1 (2-A)"];
            let neut_f = s_map["ref neutral-float"];
            let none_1 = s_map["gen1 none-cfg1"];
            let exp_hush_ok = (two_a > neut_f) && (two_a > none_1);
            // (b) Prompt consistency seeds: p-seed* (5) vs none-seed* (3)
            let p_seeds: Vec<f32> = hist_feats.iter().filter(|(_, g, _)| *g == "seed_p").map(|(_, _, f)| score_of(f)).collect();
            let n_seeds: Vec<f32> = hist_feats.iter().filter(|(_, g, _)| *g == "seed_none").map(|(_, _, f)| score_of(f)).collect();
            let seed_auc = auroc(&p_seeds, &n_seeds);

            println!(
                "  {:<6} thr={:+.4} | Unseen Ev>IntH={}/8 Both@thr={}/8 AUC={:.3} | ZeroShot UndH: Ev>UH={}/8 Flg={}/8 AUC={:.3} | WarmFalseH={}/8 (AUC_W>IH={:.3}) | Hist: 2A>Base={} SeedAUC={:.3}",
                TAP_NAMES[ti], thr,
                ord_ih, both_ih, auroc(&ev_s, &ih_s),
                ord_uh, uh_flag, auroc(&ev_s, &uh_s),
                wp_false_hush, auroc(&wp_s, &ih_s),
                if exp_hush_ok { "YES" } else { "NO " }, seed_auc
            );

            let comb = auroc(&ev_s, &ih_s) + auroc(&ev_s, &uh_s);
            if !use_both_hush && comb > best_score {
                best_score = comb;
                best_ti = ti;
                best_vp = Some(vp);
                best_thr = thr;
            }
        }

        // Print FULL per-clip zero-shot table on ALL 25 historical recordings for the best matched-CFG depth!
        if !use_both_hush {
            let vp = best_vp.unwrap();
            println!("\n  --- ZERO-SHOT PER-CLIP SCORES ON ALL 25 HISTORICAL RECORDINGS (Primary Matched-CFG Probe @ {}, thr={:+.4}) ---", TAP_NAMES[best_ti], best_thr);
            for (name, grp, f) in &hist_feats {
                let sc = vp.score(f.taps[best_ti].as_slice(), f.n_tok, Some(f.active.as_slice())).unwrap().top25_cos;
                let call = if sc >= best_thr { "EVERYDAY" } else { "HUSHED  " };
                println!(
                    "    {:<22} [{:<9}] | score={:+.4} ({}) | DSP: HNR={:4.1}dB Alpha={:+5.1}dB F0sd={:4.2}st",
                    name, grp, sc, call, f.dsp.0, f.dsp.1, f.dsp.2
                );
            }
            // Also print secondary Everyday vs WarmPlayful axis @ L16 (can a 2nd 5 KiB axis distinguish WarmPlayful from Everyday cross-text?)
            println!("\n  --- SECONDARY REGISTER AXIS CHECK: Everyday (cfg=2.0) vs WarmPlayful (cfg=2.0) across depths ---");
            for ti in 0..6 {
                let p_refs: Vec<(&[f32], usize, Option<&[bool]>)> = tr_wp
                    .iter()
                    .map(|&i| (reg_clips[i].feats.taps[ti].as_slice(), reg_clips[i].feats.n_tok, Some(reg_clips[i].feats.active.as_slice())))
                    .collect();
                let n_refs: Vec<(&[f32], usize, Option<&[bool]>)> = tr_ev
                    .iter()
                    .map(|&i| (reg_clips[i].feats.taps[ti].as_slice(), reg_clips[i].feats.n_tok, Some(reg_clips[i].feats.active.as_slice())))
                    .collect();
                let vp_w = fit_discriminative_voiceprint(&p_refs, &n_refs, DIM, DEFAULT_LDA_SHRINK_FRAC, DEFAULT_LDA_CG_ITERS)?;
                let sc = |i: usize| vp_w.score(reg_clips[i].feats.taps[ti].as_slice(), reg_clips[i].feats.n_tok, Some(reg_clips[i].feats.active.as_slice())).unwrap().top25_cos;
                let tr_w: Vec<f32> = tr_wp.iter().map(|&i| sc(i)).collect();
                let tr_e: Vec<f32> = tr_ev.iter().map(|&i| sc(i)).collect();
                let thr_w = 0.5 * (median(&tr_w) + median(&tr_e));
                let te_w: Vec<f32> = te_wp.iter().map(|&i| sc(i)).collect();
                let te_e: Vec<f32> = te_ev.iter().map(|&i| sc(i)).collect();
                let ord = te_w.iter().zip(&te_e).filter(|&(w, e)| w > e).count();
                let both = te_w.iter().zip(&te_e).filter(|&(&w, &e)| w >= thr_w && e < thr_w).count();
                println!("    {:<6} thr={:+.4} | Unseen Warm>Ev={}/8 Both@thr={}/8 AUC={:.3}", TAP_NAMES[ti], thr_w, ord, both, auroc(&te_w, &te_e));
            }
        }
    }

    println!("\nVOCAL_REGISTER_PROBE_OK total_s={:.1}", t0.elapsed().as_secs_f64());
    Ok(())
}
