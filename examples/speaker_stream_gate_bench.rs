//! Goal `c609e223` + Horizon `16e4791c`: Multi-Speaker Open-Set Attribution (`SpeakerBank`) &
//! Continuous 10-Minute Living-Room Streaming Gate (`StreamingAttributionGate`) Benchmark.
//!
//! Strictly encoder-only (`VoxtralMel` + `FastEncoder::load`, ~4.5 GiB peak VRAM, zero 3B LLM
//! decoder), zero sampled tokens, zero private WAVs written to disk, zero private transcripts or
//! Discord IDs logged. Incorporates Astra's `872a8919` unknown-speaker safety contract and Sol's
//! `06fd86f6` evaluation discipline:
//! - Strict 3-way chronological & sentence-disjoint split (`Enroll` / `Calib` / `Test`), keeping
//!   all 3 `Unknown` test voices strictly out of enrollment AND threshold tuning;
//! - Separate reporting of `Unknown -> Known` false-familiarity vs `Known -> Wrong-Known` confusions;
//! - Strict 1-to-1 alarm-to-remark matching on continuous unsegmented 10-minute (`600 s`, `7,500`
//!   `80 ms` frames) streams with misses & latency-among-hits reported beside raw `k / 10 min`
//!   negative-stream alerts, exact Poisson 95% upper bound, and `cooldown = 0` audit!

use anyhow::{Context, Result, ensure};
use mary::{
    hear,
    model_collection::{
        collections_named_in, open_model_collection, parse_collection_handle,
        snapshot_model_collection_for,
    },
    models::voxtral::{
        VoxtralNvfp4,
        config::{DOWNSAMPLE, N_LEFT_PAD_TOKENS, SAMPLES_PER_TOK, delay_tokens},
        fast::{FastEncoder, LoadOptions, PromptLane, Weights},
        mel::VoxtralMel,
        pipeline::pad_audio,
        voiceprint::{
            AttributionConfig, AttributionDecision, DEFAULT_ACTIVE_REL_RMS, DEFAULT_LDA_CG_ITERS,
            DEFAULT_LDA_SHRINK_FRAC, SpeakerBank, SpeakerVoiceprint, StreamingAttributionGate,
            StreamingConfig, UnknownReason, active_frame_mask, fit_discriminative_voiceprint,
        },
    },
    persist::read_model_pile_snapshot_read_only,
};
use std::collections::{BTreeMap, HashMap};
use std::f32::consts::PI;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use triblespace::core::metadata;
use triblespace::core::repo::BlobStoreGet;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
use triblespace::prelude::inlineencodings::{GenId, Handle, NsTAIInterval};
use triblespace::prelude::*;

const SR: usize = 16_000;
const DIM: usize = 1280;
const TARGET_RMS: f32 = 0.028; // -31.057 dBFS, zero clipping

mod discord_ro {
    use super::*;
    pub const KIND_MESSAGE: Id = id_hex!("1A0841C92BBDA0A26EA9A8252D6ECD9B");
    attributes! {
        "4B9C024EDD627A4E8786E01B196FDF16" as pub message: GenId;
        "C86AF50A0542619BE20A22EFFBE15033" as pub utterance_audio: Handle<RawBytes>;
        "ACF09FF3D62B73983A222313FF0C52D2" unsafe as pub content: Handle<UTF8String>;
    }
}

#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
    fn gauss(&mut self) -> f32 {
        let u1 = self.f32().max(1e-7);
        let u2 = self.f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

fn parse_wav_mono_16k(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(bytes.len() >= 44 && &bytes[0..4] == b"RIFF", "not wav");
    let (mut sr, mut channels, mut bits, mut fmt_tag) = (0u32, 0u16, 0u16, 1u16);
    let mut data: Option<&[u8]> = None;
    let mut off = 12usize;
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        off += 8;
        if off + sz > bytes.len() { break; }
        if id == b"fmt " && sz >= 16 {
            fmt_tag = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            channels = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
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
    ensure!(channels >= 1 && sr >= 8000, "unsupported wav");
    let raw = data.context("no data chunk")?;
    let bps = (bits / 8) as usize;
    let stride = channels as usize * bps;
    let mut mono = Vec::with_capacity(raw.len() / stride);
    for frame in raw.chunks_exact(stride) {
        let mut acc = 0.0f32;
        for ch in 0..channels as usize {
            let s = &frame[ch * bps..(ch + 1) * bps];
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
        mono.push(acc / channels as f32);
    }
    if sr == SR as u32 {
        return Ok(mono);
    }
    let out_len = ((mono.len() as f64) * (SR as f64) / (sr as f64)).round() as usize;
    let mut res = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * (sr as f64) / (SR as f64);
        let idx = (pos.floor() as usize).min(mono.len().saturating_sub(1));
        let next = (idx + 1).min(mono.len().saturating_sub(1));
        let frac = (pos - idx as f64) as f32;
        res.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
    }
    Ok(res)
}

fn rms_of(sig: &[f32]) -> f32 {
    if sig.is_empty() { return 0.0; }
    (sig.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / sig.len() as f64).sqrt() as f32
}

fn lock_rms(mut sig: Vec<f32>, target: f32) -> Vec<f32> {
    let mean = sig.iter().map(|&v| v as f64).sum::<f64>() / sig.len().max(1) as f64;
    for v in &mut sig { *v -= mean as f32; }
    let r = rms_of(&sig);
    if r > 1e-8 {
        let sc = target / r;
        for v in &mut sig { *v = (*v * sc).clamp(-0.98, 0.98); }
    }
    sig
}

fn resample_pitch(sig: &[f32], rate: f32) -> Vec<f32> {
    let out_len = ((sig.len() as f32) / rate).round().max(1600.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f32 * rate;
        let idx = (pos.floor() as usize).min(sig.len().saturating_sub(1));
        let next = (idx + 1).min(sig.len().saturating_sub(1));
        let frac = pos - idx as f32;
        out.push(sig[idx] * (1.0 - frac) + sig[next] * frac);
    }
    lock_rms(out, TARGET_RMS)
}

fn apply_tv_reverb(sig: &[f32], rng: &mut Rng) -> Vec<f32> {
    let n = sig.len();
    let delays = [304usize, 496, 752, 1168];
    let gains = [0.48f32, 0.42, 0.36, 0.30];
    let mut out = sig.to_vec();
    for (&d, &g) in delays.iter().zip(&gains) {
        let mut buf = vec![0.0f32; n];
        for i in 0..n {
            let prev = if i >= d { buf[i - d] } else { 0.0 };
            buf[i] = sig[i] + g * prev;
            out[i] += 0.22 * buf[i];
        }
    }
    let _ = rng;
    lock_rms(out, TARGET_RMS)
}

/// Strictly disjoint generic non-speech priors for `bg_utts` enrollment ONLY
/// (white/pink noise, pure sine tones, square/saw waves, synthetic impulse train).
/// NEVER uses Karplus-Strong guitar, inharmonic piano, wood knocks, hand claps, or cat purr!
fn synth_generic_bg_nonspeech(kind: usize, len: usize, rng: &mut Rng) -> Vec<f32> {
    let mut buf = vec![0.0f32; len];
    match kind {
        0 => {
            // Pink-ish filtered broadband noise
            let mut st = 0.0f32;
            for x in &mut buf {
                st = 0.92 * st + 0.08 * rng.gauss();
                *x = st;
            }
        }
        1 => {
            // White broadband noise
            for x in &mut buf {
                *x = rng.gauss();
            }
        }
        2 => {
            // Pure sine tone sweep (never harmonic chords)
            let f0 = rng.range(180.0, 900.0);
            let f1 = rng.range(180.0, 900.0);
            let mut ph = 0.0f32;
            for (t, x) in buf.iter_mut().enumerate() {
                let frac = t as f32 / len as f32;
                let hz = f0 + (f1 - f0) * frac;
                ph += 2.0 * PI * hz / SR as f32;
                *x = ph.sin();
            }
        }
        _ => {
            // Periodic synthetic electronic clicks + low hum
            let f_hum = rng.range(50.0, 120.0);
            for (t, x) in buf.iter_mut().enumerate() {
                let sec = t as f32 / SR as f32;
                let click = if t % 3200 < 40 { 1.0 } else { 0.0 };
                *x = 0.3 * (2.0 * PI * f_hum * sec).sin() + click * rng.gauss();
            }
        }
    }
    lock_rms(buf, TARGET_RMS)
}

fn synth_room_nonspeech(kind: usize, len: usize, rng: &mut Rng) -> Vec<f32> {
    let mut buf = vec![0.0f32; len];
    match kind {
        0 => {
            // Guitar chord strum
            for &hz in &[196.0f32, 246.9, 293.7, 392.0] {
                let p = (SR as f32 / hz) as usize;
                let mut dl: Vec<f32> = (0..p).map(|_| rng.range(-1.0, 1.0)).collect();
                let mut idx = 0;
                let mut prev = 0.0f32;
                let st = (rng.range(0.05, 0.25) * SR as f32) as usize;
                for t in st..len {
                    let cur = dl[idx];
                    let lp = 0.995 * 0.5 * (cur + prev);
                    prev = cur;
                    dl[idx] = lp;
                    idx = (idx + 1) % p;
                    buf[t] += 0.35 * cur;
                }
            }
        }
        1 => {
            // Piano chord
            for &hz in &[261.6f32, 329.6, 392.0, 523.3] {
                for t in 800..len {
                    let sec = (t - 800) as f32 / SR as f32;
                    buf[t] += 0.3 * (-sec / 0.9).exp() * (2.0 * PI * hz * sec).sin();
                }
            }
        }
        2 => {
            // Wood knocks
            for k in 0..4 {
                let st = 2400 + k * 5200;
                for t in st..len.min(st + 1600) {
                    let sec = (t - st) as f32 / SR as f32;
                    buf[t] += (-sec / 0.012).exp() * ((2.0 * PI * 420.0 * sec).sin() + 0.4 * rng.gauss());
                }
            }
        }
        _ => {
            // Hand claps
            for k in 0..4 {
                let st = 2000 + k * 5600;
                for t in st..len.min(st + 1400) {
                    let sec = (t - st) as f32 / SR as f32;
                    buf[t] += (-sec / 0.020).exp() * rng.gauss();
                }
            }
        }
    }
    lock_rms(buf, TARGET_RMS)
}

struct JpUtterance {
    utc_day: i64,
    word_count: usize,
    pcm: Vec<f32>,
}

fn load_jp_utterances_ro(
    store: &triblespace::core::repo::pile::PileSnapshot,
) -> Result<Vec<JpUtterance>> {
    let cols = collections_named_in(store, "discord")?;
    ensure!(cols.len() == 1, "expected 1 discord collection");
    let snap = snapshot_model_collection_for(store, cols[0])?;
    let (facts, _support, s) = snap.into_parts();
    let mut by_utt: HashMap<Id, (i128, usize, Inline<Handle<RawBytes>>)> = HashMap::new();
    for (utt, content_h, created_at, audio_h) in find!(
        (
            utt: Id,
            content_h: Inline<Handle<UTF8String>>,
            created_at: Inline<NsTAIInterval>,
            audio_h: Inline<Handle<RawBytes>>
        ),
        pattern!(&facts, [{
            _?obs @
            metadata::tag: discord_ro::KIND_MESSAGE,
            discord_ro::message: ?utt,
            discord_ro::content: ?content_h,
            metadata::created_at: ?created_at,
            discord_ro::utterance_audio: ?audio_h,
        }])
    ) {
        let Ok((lower_ns, _)): Result<(i128, i128), _> = created_at.try_from_inline() else { continue; };
        let Ok(text) = s.get::<anybytes::View<str>, _>(content_h) else { continue; };
        let wc = text.split_whitespace().count();
        if wc == 0 { continue; }
        by_utt
            .entry(utt)
            .and_modify(|cur| { if lower_ns < cur.0 { *cur = (lower_ns, wc, audio_h); } })
            .or_insert((lower_ns, wc, audio_h));
    }
    let mut rows: Vec<(i128, Id, usize, Inline<Handle<RawBytes>>)> = by_utt
        .into_iter()
        .map(|(id, (ns, wc, ah))| (ns, id, wc, ah))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = Vec::new();
    for (ns, _, wc, ah) in rows {
        let Ok(bytes) = s.get::<anybytes::Bytes, RawBytes>(ah) else { continue; };
        let Ok(pcm) = parse_wav_mono_16k(&bytes) else { continue; };
        let dur_s = pcm.len() as f32 / SR as f32;
        if !(0.30..=12.0).contains(&dur_s) { continue; }
        let day = ((ns - 37_000_000_000i128).div_euclid(86_400_000_000_000i128)) as i64;
        let trimmed = if pcm.len() > SR * 6 { pcm[..SR * 6].to_vec() } else { pcm };
        out.push(JpUtterance { utc_day: day, word_count: wc, pcm: lock_rms(trimmed, TARGET_RMS) });
    }
    Ok(out)
}

fn load_breeze_split(manifest: &Path, want_split: &str) -> Result<Vec<Vec<f32>>> {
    let base_dir = manifest.parent().unwrap_or_else(|| Path::new("."));
    let txt = std::fs::read_to_string(manifest)?;
    let mut out = Vec::new();
    for (li, line) in txt.lines().enumerate() {
        if li == 0 || line.trim().is_empty() { continue; }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 10 || cols[3] != want_split { continue; }
        let path = base_dir.join(cols[9]);
        if let Ok(bytes) = std::fs::read(&path)
            && let Ok(pcm) = parse_wav_mono_16k(&bytes)
        {
            let dur = pcm.len() as f32 / SR as f32;
            if (0.50..=10.0).contains(&dur) {
                out.push(lock_rms(pcm, TARGET_RMS));
            }
        }
    }
    ensure!(out.len() >= 30, "expected >=30 Breeze {want_split} wavs");
    Ok(out)
}

struct ClipL16 {
    frames: Vec<f32>,
    active: Vec<bool>,
    rms_per_frame: Vec<f32>,
    n_tok: usize,
}

fn extract_l16(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
) -> ClipL16 {
    let n_delay = delay_tokens(480);
    let n_active = pcm.len().div_ceil(SAMPLES_PER_TOK).max(1);
    let padded = pad_audio(pcm, n_delay);
    let mel = mel_ex.forward(&padded, true, device);
    let stem = encoder.stem(mel);
    let mut caches = encoder.new_caches();
    let (l32_t, taps) = encoder.forward_tapped(stem, &mut caches, &[16]);
    let [_, total_enc, _] = l32_t.dims();
    let max_tok = (total_enc / DOWNSAMPLE).saturating_sub(N_LEFT_PAD_TOKENS);
    let n_tok = n_active.min(max_tok).max(1);
    let mut l16 = Vec::new();
    for (layer, t) in taps {
        if layer == 16 {
            l16 = t
                .narrow(1, N_LEFT_PAD_TOKENS * DOWNSAMPLE, n_tok * DOWNSAMPLE)
                .reshape([n_tok, DOWNSAMPLE, DIM])
                .mean_dim(1)
                .reshape([n_tok, DIM])
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap();
        }
    }
    let active = active_frame_mask(pcm, n_tok, SAMPLES_PER_TOK, DEFAULT_ACTIVE_REL_RMS);
    let mut rms_per_frame = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let s0 = (t * SAMPLES_PER_TOK).min(pcm.len());
        let s1 = ((t + 1) * SAMPLES_PER_TOK).min(pcm.len());
        rms_per_frame.push(if s1 > s0 { rms_of(&pcm[s0..s1]) } else { 0.0 });
    }
    ClipL16 { frames: l16, active, rms_per_frame, n_tok }
}

/// Encode a long continuous stream (`600 s` = `7,500` frames) in clean `20 s` (`250`-frame) chunks
/// with zero overlap leakage into `Vec<f32>` frames `[7500 * 1280]` + per-frame RMS `[7500]`.
fn encode_long_stream(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
) -> (Vec<f32>, Vec<f32>, usize) {
    let chunk_toks = 250usize; // 20.0 s per chunk (fits comfortably in 1024-pos FastEncoder!)
    let chunk_samples = chunk_toks * SAMPLES_PER_TOK;
    let total_toks = pcm.len() / SAMPLES_PER_TOK;
    let mut all_frames = Vec::with_capacity(total_toks * DIM);
    let mut all_rms = Vec::with_capacity(total_toks);
    let mut off = 0usize;
    while off < pcm.len() {
        let end = (off + chunk_samples).min(pcm.len());
        if end - off < SAMPLES_PER_TOK { break; }
        let c = extract_l16(mel_ex, encoder, device, &pcm[off..end]);
        let want = (end - off) / SAMPLES_PER_TOK;
        let take = want.min(c.n_tok);
        all_frames.extend_from_slice(&c.frames[..take * DIM]);
        all_rms.extend_from_slice(&c.rms_per_frame[..take]);
        off = end;
    }
    let n_f = all_rms.len();
    (all_frames, all_rms, n_f)
}

fn quantile(xs: &[f32], q: f32) -> f32 {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((s.len() as f32 * q).floor() as usize).min(s.len().saturating_sub(1));
    s[idx]
}

/// Exact Poisson one-sided 95% upper confidence bound on rate per hour given `k` events in `dur_h` hours.
fn poisson_95_upper_per_hr(k: usize, dur_h: f64) -> f64 {
    // Solve P(Poisson(mu) <= k) = 0.05 via bisection on mu
    let mut lo = 0.0f64;
    let mut hi = (k as f64 + 10.0) * 3.0 + 10.0;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let mut cdf = 0.0;
        let mut term = (-mid).exp();
        for i in 0..=k {
            if i > 0 { term *= mid / i as f64; }
            cdf += term;
        }
        if cdf > 0.05 { lo = mid; } else { hi = mid; }
    }
    (0.5 * (lo + hi)) / dur_h
}

fn cap_even<T: Clone>(v: Vec<T>, k: usize) -> Vec<T> {
    if v.len() <= k { return v; }
    (0..k).map(|i| v[(i * v.len()) / k].clone()).collect()
}

fn main() -> Result<()> {
    let pile = PathBuf::from(std::env::var("MARY_PILE").context("MARY_PILE required")?);
    let col_h = parse_collection_handle(
        &std::env::var("MARY_MODEL_COLLECTION").context("MARY_MODEL_COLLECTION required")?,
    )?;
    let manifest = PathBuf::from(std::env::var("MARY_BREEZE_MANIFEST").context("MARY_BREEZE_MANIFEST required")?);

    let t0 = Instant::now();
    let store = read_model_pile_snapshot_read_only(&pile)?;
    let col = open_model_collection(&store, col_h)?;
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
    let jp_all = load_jp_utterances_ro(&store)?;
    drop(store);
    println!("VOXTRAL_ENC_LOADED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    let breeze_tr = load_breeze_split(&manifest, "train")?;
    let breeze_te = load_breeze_split(&manifest, "test")?;
    ensure!(breeze_tr.len() >= 96 && breeze_te.len() >= 60);

    // Strict 3-way chronological split for JP
    let mut by_day: BTreeMap<i64, Vec<JpUtterance>> = BTreeMap::new();
    for u in jp_all { by_day.entry(u.utc_day).or_default().push(u); }
    let days: Vec<i64> = by_day.keys().copied().collect();
    let enroll_end = days.len() / 2;
    let calib_end = (days.len() * 2) / 3;
    let (mut jp_enroll_p, mut jp_calib_p, mut jp_te_short_p, mut jp_te_long_p) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, d) in days.iter().enumerate() {
        for u in by_day.remove(d).unwrap() {
            if i < enroll_end {
                if u.word_count >= 2 { jp_enroll_p.push(u.pcm); }
            } else if i < calib_end {
                jp_calib_p.push(u.pcm);
            } else if u.word_count <= 2 {
                jp_te_short_p.push(u.pcm);
            } else {
                jp_te_long_p.push(u.pcm);
            }
        }
    }
    let jp_enroll_p = cap_even(jp_enroll_p, 48);
    let jp_calib_p = cap_even(jp_calib_p, 32);
    let jp_te_short_p = cap_even(jp_te_short_p, 20);
    let jp_te_long_p = cap_even(jp_te_long_p, 30);

    // Enrolled Speaker B: clean Breeze (1.0x) on disjoint train/calib/test sentences
    let spkb_enroll_p: Vec<Vec<f32>> = breeze_tr[0..36].to_vec();
    let spkb_calib_p: Vec<Vec<f32>> = breeze_tr[56..80].to_vec();
    let spkb_te_p: Vec<Vec<f32>> = breeze_te[0..30].to_vec();
    // Background generic speech for LDA (using train sentences 36..56 shifted into diverse male/female pitches, NEVER touching test!)
    let mut rng = Rng::new(20261216_0350);
    let mut bg_for_jp_p = spkb_enroll_p.clone();
    for (i, b) in breeze_tr[36..56].iter().enumerate() {
        let rate = if i % 2 == 0 { 0.80 } else { 0.90 };
        bg_for_jp_p.push(resample_pitch(b, rate));
    }
    let mut bg_for_spkb_p = jp_enroll_p.clone();
    for (i, b) in breeze_tr[36..56].iter().enumerate() {
        let rate = if i % 2 == 0 { 0.76 } else { 0.88 };
        bg_for_spkb_p.push(resample_pitch(b, rate));
    }

    // Calib negative film clips (strictly Breeze calib 80..96, ZERO test voices!)
    let film_calib_p: Vec<Vec<f32>> = breeze_tr[80..96]
        .iter()
        .map(|b| apply_tv_reverb(&resample_pitch(b, 0.82), &mut rng))
        .collect();

    // 3 STRICTLY UNSEEN UNKNOWN VOICES (excluded from Enroll AND Calib! Disjoint test sentences 30..60!)
    let unk_malelow_p: Vec<Vec<f32>> = breeze_te[30..40].iter().map(|b| resample_pitch(b, 0.72)).collect();
    let unk_midmale_p: Vec<Vec<f32>> = breeze_te[40..50].iter().map(|b| resample_pitch(b, 0.84)).collect();
    let unk_tvrev_p: Vec<Vec<f32>> = breeze_te[50..60].iter().map(|b| apply_tv_reverb(&resample_pitch(b, 0.78), &mut rng)).collect();
    let mut nonspeech_p = Vec::new();
    for kind in 0..4 {
        for _ in 0..5 {
            nonspeech_p.push(synth_room_nonspeech(kind, SR * 2, &mut rng));
        }
    }

    let enc = |xs: &[Vec<f32>]| -> Vec<ClipL16> {
        xs.iter().map(|p| extract_l16(&mel_ex, &encoder, &device, p)).collect()
    };

    let jp_en = enc(&jp_enroll_p);
    let spkb_en = enc(&spkb_enroll_p);
    let bg_jp = enc(&bg_for_jp_p);
    let bg_spkb = enc(&bg_for_spkb_p);

    fn as_slices(v: &[ClipL16]) -> Vec<(&[f32], usize, Option<&[bool]>)> {
        v.iter().map(|c| (c.frames.as_slice(), c.n_tok, Some(c.active.as_slice()))).collect()
    }
    // Fit BOTH: (1) Speech-only BG (baseline) and (2) Speech + Generic Non-Speech Priors BG
    // (pink/white noise, sine sweeps, electronic clicks — strictly disjoint from Room4 test!)
    let mut gen_nonspeech_p = Vec::new();
    for kind in 0..4 {
        for _ in 0..6 {
            gen_nonspeech_p.push(synth_generic_bg_nonspeech(kind, SR * 2, &mut rng));
        }
    }
    let gen_ns_en = enc(&gen_nonspeech_p);

    let mut bg_jp_gen: Vec<ClipL16> = Vec::new();
    bg_jp_gen.extend(bg_jp.iter().map(|c| ClipL16 { frames: c.frames.clone(), active: c.active.clone(), rms_per_frame: c.rms_per_frame.clone(), n_tok: c.n_tok }));
    bg_jp_gen.extend(gen_ns_en.iter().map(|c| ClipL16 { frames: c.frames.clone(), active: c.active.clone(), rms_per_frame: c.rms_per_frame.clone(), n_tok: c.n_tok }));

    let mut bg_spkb_gen: Vec<ClipL16> = Vec::new();
    bg_spkb_gen.extend(bg_spkb.iter().map(|c| ClipL16 { frames: c.frames.clone(), active: c.active.clone(), rms_per_frame: c.rms_per_frame.clone(), n_tok: c.n_tok }));
    bg_spkb_gen.extend(gen_ns_en.iter().map(|c| ClipL16 { frames: c.frames.clone(), active: c.active.clone(), rms_per_frame: c.rms_per_frame.clone(), n_tok: c.n_tok }));

    let vp_jp_base: SpeakerVoiceprint = fit_discriminative_voiceprint(
        &as_slices(&jp_en),
        &as_slices(&bg_jp),
        DIM,
        DEFAULT_LDA_SHRINK_FRAC,
        DEFAULT_LDA_CG_ITERS,
    )?;
    let vp_jp: SpeakerVoiceprint = fit_discriminative_voiceprint(
        &as_slices(&jp_en),
        &as_slices(&bg_jp_gen),
        DIM,
        DEFAULT_LDA_SHRINK_FRAC,
        DEFAULT_LDA_CG_ITERS,
    )?;
    let vp_spkb: SpeakerVoiceprint = fit_discriminative_voiceprint(
        &as_slices(&spkb_en),
        &as_slices(&bg_spkb_gen),
        DIM,
        DEFAULT_LDA_SHRINK_FRAC,
        DEFAULT_LDA_CG_ITERS,
    )?;

    // Calib non-speech (disjoint generic priors with new rng seed — NEVER Room4 test!)
    let mut cal_ns_p = Vec::new();
    for kind in 0..4 {
        for _ in 0..4 {
            cal_ns_p.push(synth_generic_bg_nonspeech(kind, SR * 2, &mut rng));
        }
    }
    let cal_ns = enc(&cal_ns_p);

    // Freeze per-speaker thresholds strictly on Calib (zero Unknown test voices or Room4 touched!)
    let jp_cal = enc(&jp_calib_p);
    let spkb_cal = enc(&spkb_calib_p);
    let film_cal = enc(&film_calib_p);
    let score_all = |vp: &SpeakerVoiceprint, xs: &[ClipL16]| -> Vec<f32> {
        xs.iter().map(|c| vp.score(&c.frames, c.n_tok, Some(&c.active)).unwrap().top15_cos).collect()
    };
    // Streaming-matched 12-frame (top-3) sliding-window score distribution strictly on Calib!
    let stream_win_max_all = |vp: &SpeakerVoiceprint, xs: &[ClipL16]| -> Vec<f32> {
        let mut out = Vec::new();
        for c in xs {
            let mut fsc: Vec<f32> = (0..c.n_tok)
                .map(|t| vp.score_frame(&c.frames[t * DIM..(t + 1) * DIM]).unwrap())
                .collect();
            let win = 12usize.min(fsc.len());
            for start in 0..=fsc.len().saturating_sub(win) {
                let mut w: Vec<f32> = (start..start + win)
                    .filter(|&i| c.active[i])
                    .map(|i| fsc[i])
                    .collect();
                if w.len() < 4 { continue; }
                w.sort_by(|a, b| b.total_cmp(a));
                let k = 3usize.min(w.len());
                out.push(w[..k].iter().sum::<f32>() / k as f32);
            }
            let _ = &mut fsc;
        }
        out
    };
    let mut jp_cal_neg = score_all(&vp_jp, &spkb_cal);
    jp_cal_neg.extend(score_all(&vp_jp, &film_cal));
    jp_cal_neg.extend(score_all(&vp_jp, &cal_ns));
    let jp_cal_pos = score_all(&vp_jp, &jp_cal);

    let mut jp_cal_win_neg = stream_win_max_all(&vp_jp, &spkb_cal);
    jp_cal_win_neg.extend(stream_win_max_all(&vp_jp, &film_cal));
    jp_cal_win_neg.extend(stream_win_max_all(&vp_jp, &cal_ns));

    let mut spkb_cal_neg = score_all(&vp_spkb, &jp_cal);
    spkb_cal_neg.extend(score_all(&vp_spkb, &film_cal));
    spkb_cal_neg.extend(score_all(&vp_spkb, &cal_ns));
    let spkb_cal_pos = score_all(&vp_spkb, &spkb_cal);

    let mut spkb_cal_win_neg = stream_win_max_all(&vp_spkb, &jp_cal);
    spkb_cal_win_neg.extend(stream_win_max_all(&vp_spkb, &film_cal));
    spkb_cal_win_neg.extend(stream_win_max_all(&vp_spkb, &cal_ns));

    let thr_jp_n99 = quantile(&jp_cal_neg, 1.00) + 0.02;
    let thr_jp_mid = 0.5 * (quantile(&jp_cal_neg, 1.00) + quantile(&jp_cal_pos, 0.10));
    let thr_jp_swin = 0.5 * (quantile(&jp_cal_win_neg, 1.00) + quantile(&jp_cal_pos, 0.10));
    let thr_b_n99 = quantile(&spkb_cal_neg, 1.00) + 0.02;
    let thr_b_mid = 0.5 * (quantile(&spkb_cal_neg, 1.00) + quantile(&spkb_cal_pos, 0.10));
    let thr_b_swin = 0.5 * (quantile(&spkb_cal_win_neg, 1.00) + quantile(&spkb_cal_pos, 0.10));
    println!(
        "CALIB FROZEN THRESHOLDS (Speech+GenNS BG, zero Unknown/Room4 seen): JP N99+={thr_jp_n99:.4} Mid={thr_jp_mid:.4} SWin={thr_jp_swin:.4} (win_neg_max={:.4}, pos_p10={:.4}) | SpkB N99+={thr_b_n99:.4} Mid={thr_b_mid:.4} SWin={thr_b_swin:.4} (win_neg_max={:.4}, pos_p10={:.4})",
        quantile(&jp_cal_win_neg, 1.00),
        quantile(&jp_cal_pos, 0.10),
        quantile(&spkb_cal_win_neg, 1.00),
        quantile(&spkb_cal_pos, 0.10),
    );

    // =========================================================================
    // TEST A: MULTI-SPEAKER OPEN-SET ATTRIBUTION (Goal c609e223, Sol 06fd86f6)
    // =========================================================================
    let jp_te_s = enc(&jp_te_short_p);
    let jp_te_l = enc(&jp_te_long_p);
    let spkb_te = enc(&spkb_te_p);
    let unk_m = enc(&unk_malelow_p);
    let unk_mid = enc(&unk_midmale_p);
    let unk_tv = enc(&unk_tvrev_p);
    let ns_te = enc(&nonspeech_p);

    println!("\n============================================================================================");
    println!("DIAGNOSTIC SCORE DISTRIBUTIONS (p10 / p50 / p90 / max): BaseLDA vs GenNS-LDA");
    println!("============================================================================================");
    let dump_dist = |name: &str, xs: &[ClipL16]| {
        let b = score_all(&vp_jp_base, xs);
        let g = score_all(&vp_jp, xs);
        println!(
            "  {name:<18} | BaseLDA [{:.3}, {:.3}, {:.3}, max={:.3}] | GenNS-LDA [{:.3}, {:.3}, {:.3}, max={:.3}]",
            quantile(&b, 0.10), quantile(&b, 0.50), quantile(&b, 0.90), quantile(&b, 1.00),
            quantile(&g, 0.10), quantile(&g, 0.50), quantile(&g, 0.90), quantile(&g, 1.00),
        );
    };
    dump_dist("JP_Calib", &jp_cal);
    dump_dist("JP_Short", &jp_te_s);
    dump_dist("JP_Long", &jp_te_l);
    dump_dist("SpkB_Test", &spkb_te);
    dump_dist("Unk_MaleLow", &unk_m);
    dump_dist("Unk_MidMale", &unk_mid);
    dump_dist("Unk_TVRev", &unk_tv);
    dump_dist("Calib_GenNS", &cal_ns);
    dump_dist("Room4_NonSpeech", &ns_te);

    println!("\n============================================================================================");
    println!("TEST A: MULTI-SPEAKER OPEN-SET ATTRIBUTION (2 Known [JP, SpkB] + 3 Unseen Unknown + Room4)");
    println!("============================================================================================");
    for (op_name, t_jp, t_b) in [
        ("Frozen_N99+", thr_jp_n99, thr_b_n99),
        ("Frozen_Mid ", thr_jp_mid, thr_b_mid),
        ("Frozen_SWin", thr_jp_swin, thr_b_swin),
    ] {
        let mut bank = SpeakerBank::new(DIM)?;
        bank.push("jp", vp_jp.clone(), t_jp)?;
        bank.push("speaker_b", vp_spkb.clone(), t_b)?;
        let acfg = AttributionConfig { min_margin: 0.04 };

        let eval_known = |xs: &[ClipL16], want: &str| -> (usize, usize, usize, usize) {
            let (mut ok, mut wrong_known, mut unk_thr, mut unk_mar) = (0, 0, 0, 0);
            for c in xs {
                match bank.attribute(&c.frames, c.n_tok, Some(&c.active), acfg).unwrap() {
                    AttributionDecision::Identified { speaker, .. } if speaker == want => ok += 1,
                    AttributionDecision::Identified { .. } => wrong_known += 1,
                    AttributionDecision::Unknown { reason: UnknownReason::BelowThreshold, .. } => unk_thr += 1,
                    AttributionDecision::Unknown { reason: UnknownReason::AmbiguousMargin, .. } => unk_mar += 1,
                    _ => {}
                }
            }
            (ok, wrong_known, unk_thr, unk_mar)
        };
        let eval_unk = |xs: &[ClipL16]| -> (usize, usize, usize) {
            let (mut rej, mut false_jp, mut false_b) = (0, 0, 0);
            for c in xs {
                match bank.attribute(&c.frames, c.n_tok, Some(&c.active), acfg).unwrap() {
                    AttributionDecision::Unknown { .. } => rej += 1,
                    AttributionDecision::Identified { speaker, .. } if speaker == "jp" => false_jp += 1,
                    AttributionDecision::Identified { .. } => false_b += 1,
                }
            }
            (rej, false_jp, false_b)
        };

        let (js_ok, js_wk, js_ut, js_um) = eval_known(&jp_te_s, "jp");
        let (jl_ok, jl_wk, jl_ut, jl_um) = eval_known(&jp_te_l, "jp");
        let (sb_ok, sb_wk, sb_ut, sb_um) = eval_known(&spkb_te, "speaker_b");
        let (u1_r, u1_jp, u1_b) = eval_unk(&unk_m);
        let (u2_r, u2_jp, u2_b) = eval_unk(&unk_mid);
        let (u3_r, u3_jp, u3_b) = eval_unk(&unk_tv);
        let (ns_r, ns_jp, ns_b) = eval_unk(&ns_te);
        println!("  [{op_name} | margin>=0.04]");
        println!("    KNOWN  JP_Short (n={}): ID={js_ok} ({:.1}%) | WrongKnown={js_wk} | Unk(thr={js_ut},mar={js_um})", jp_te_s.len(), 100.0 * js_ok as f32 / jp_te_s.len() as f32);
        println!("    KNOWN  JP_Long  (n={}): ID={jl_ok} ({:.1}%) | WrongKnown={jl_wk} | Unk(thr={jl_ut},mar={jl_um})", jp_te_l.len(), 100.0 * jl_ok as f32 / jp_te_l.len() as f32);
        println!("    KNOWN  SpkB     (n={}): ID={sb_ok} ({:.1}%) | WrongKnown={sb_wk} | Unk(thr={sb_ut},mar={sb_um})", spkb_te.len(), 100.0 * sb_ok as f32 / spkb_te.len() as f32);
        println!("    UNSEEN Unknown_MaleLow (n=10): Rejected={u1_r}/10 | Unk->JP={u1_jp} | Unk->SpkB={u1_b}");
        println!("    UNSEEN Unknown_MidMale (n=10): Rejected={u2_r}/10 | Unk->JP={u2_jp} | Unk->SpkB={u2_b}");
        println!("    UNSEEN Unknown_TVRev   (n=10): Rejected={u3_r}/10 | Unk->JP={u3_jp} | Unk->SpkB={u3_b}");
        println!("    NONSP  Room4 (Gtr/Pno/Knk/Clp, n=20): Rejected={ns_r}/20 | NonSp->JP={ns_jp} | NonSp->SpkB={ns_b}");
    }

    // =========================================================================
    // TEST B: CONTINUOUS 10-MIN (600 s = 7,500 FRAMES) UNSEGMENTED LIVING-ROOM STREAMS
    // =========================================================================
    // Build a continuous 600 s non-repeating background stream alternating unseen film voices
    // (disjoint breeze_te[30..60] with varied pitch + TV room reverb) + fresh room acoustics + brief pauses
    // Also record per-frame pitch rate (0.0 for non-speech/gaps) so we can audit whether SpkB triggers
    // occur on near-identical ±8-9% pitch copies (0.91x/1.08x) or genuinely distinct voices (<=0.86x)!
    let stream_len = 600 * SR; // 10.0 min exact!
    let mut bg_stream = vec![0.0f32; stream_len];
    let mut bg_is_ns_frame = vec![false; stream_len / SAMPLES_PER_TOK + 1];
    let mut bg_rate_frame = vec![0.0f32; stream_len / SAMPLES_PER_TOK + 1];
    let mut pos = 0usize;
    let mut idx = 0usize;
    let pitch_grid = [0.70f32, 0.74, 0.78, 0.82, 0.86, 0.91, 1.08, 1.15];
    while pos < stream_len {
        let is_ns = idx % 4 == 3;
        let rate_used = if is_ns { 0.0 } else { pitch_grid[(idx / 3 + idx) % pitch_grid.len()] };
        let clip: Vec<f32> = if is_ns {
            synth_room_nonspeech((idx / 4) % 4, SR * 2, &mut rng)
        } else {
            let raw = &breeze_te[30 + (idx % 30)];
            let shifted = resample_pitch(raw, rate_used);
            if idx % 2 == 0 {
                apply_tv_reverb(&shifted, &mut rng)
            } else {
                shifted
            }
        };
        idx += 1;
        let copy_n = clip.len().min(stream_len - pos);
        for i in 0..copy_n { bg_stream[pos + i] = clip[i]; }
        for f in (pos / SAMPLES_PER_TOK)..((pos + copy_n) / SAMPLES_PER_TOK).min(bg_is_ns_frame.len()) {
            bg_is_ns_frame[f] = is_ns;
            bg_rate_frame[f] = rate_used;
        }
        pos += copy_n;
        // Occasional 0.35 s quiet room gap
        let gap = ((0.35 * SR as f32) as usize).min(stream_len - pos);
        for i in 0..gap { bg_stream[pos + i] = 0.0005 * rng.gauss(); }
        pos += gap;
    }

    // Encode pure-negative 10-min stream ONCE
    let (neg_frames, neg_rms, neg_n) = encode_long_stream(&mel_ex, &encoder, &device, &bg_stream);

    // Build two continuous 10-min positive overlap streams (+3 dB and 0 dB SNR) with 30 blind JP remarks
    // (15 short 1-2w + 15 long >=3w) spaced every 19 s (so remarks never collide with 2 s cooldown!)
    let mut remarks: Vec<(usize, usize, bool, &Vec<f32>)> = Vec::new();
    for k in 0..15 {
        let is_short = true;
        let clip = &jp_te_short_p[k % jp_te_short_p.len()];
        let onset_s = 10 + k * 38;
        remarks.push((onset_s * SR, onset_s * SR + clip.len(), is_short, clip));
    }
    for k in 0..15 {
        let is_short = false;
        let clip = &jp_te_long_p[k % jp_te_long_p.len()];
        let onset_s = 29 + k * 38;
        remarks.push((onset_s * SR, onset_s * SR + clip.len(), is_short, clip));
    }
    remarks.sort_by_key(|r| r.0);

    let make_overlap_stream = |snr_db: f32| -> Vec<f32> {
        let mut s = bg_stream.clone();
        let gain_ratio = 10.0f32.powf(snr_db / 20.0);
        for &(s0, s1, _, clip) in &remarks {
            let end = s1.min(stream_len);
            let bg_r = rms_of(&s[s0..end]).max(0.005);
            let fg_r = rms_of(&clip[..(end - s0)]).max(1e-8);
            let g = (bg_r / fg_r) * gain_ratio;
            for i in 0..(end - s0) {
                s[s0 + i] = (s[s0 + i] + g * clip[i]).clamp(-0.98, 0.98);
            }
        }
        s
    };

    let (ov3_frames, ov3_rms, ov3_n) = encode_long_stream(&mel_ex, &encoder, &device, &make_overlap_stream(3.0));
    let (ov0_frames, ov0_rms, ov0_n) = encode_long_stream(&mel_ex, &encoder, &device, &make_overlap_stream(0.0));

    println!("\n============================================================================================");
    println!("TEST B: CONTINUOUS 10-MINUTE UNSEGMENTED LIVING-ROOM STREAM ({neg_n} frames = {:.1} min)", neg_n as f64 * 0.08 / 60.0);
    println!("============================================================================================");
    let dur_h = (neg_n as f64 * 0.08) / 3600.0;

    for (op_name, t_jp, t_b, sustain, use_two_spk) in [
        ("1-Spk JP  Mid  (s=2, 160ms)", thr_jp_mid,  thr_b_mid,  2usize, false),
        ("1-Spk JP  Mid  (s=3, 240ms)", thr_jp_mid,  thr_b_mid,  3usize, false),
        ("1-Spk JP  SWin (s=2, 160ms)", thr_jp_swin, thr_b_swin, 2usize, false),
        ("1-Spk JP  SWin (s=3, 240ms)", thr_jp_swin, thr_b_swin, 3usize, false),
        ("2-Spk J+B SWin (s=3, 240ms)", thr_jp_swin, thr_b_swin, 3usize, true),
    ] {
        let mut bank = SpeakerBank::new(DIM)?;
        bank.push("jp", vp_jp.clone(), t_jp)?;
        if use_two_spk {
            bank.push("speaker_b", vp_spkb.clone(), t_b)?;
        }
        let scfg_cd = StreamingConfig {
            window_frames: 12,
            min_active_frames: 4,
            rel_rms_threshold: DEFAULT_ACTIVE_REL_RMS,
            min_abs_rms: 0.004,
            sustain_frames: sustain,
            cooldown_frames: 25, // 2.0 s
            attribution: AttributionConfig { min_margin: 0.04 },
        };
        let mut scfg_nocd = scfg_cd;
        scfg_nocd.cooldown_frames = 0;

        // 1. Pure negative 10-min stream (BOTH with cooldown=25 and raw cooldown=0 audit per Sol 06fd86f6!)
        let mut g_neg = StreamingAttributionGate::new(bank.clone(), scfg_cd)?;
        let mut g_neg_raw = StreamingAttributionGate::new(bank.clone(), scfg_nocd)?;
        let mut fa_cd_jp_sp = 0usize;
        let mut fa_cd_jp_ns = 0usize;
        let mut fa_cd_other_near = 0usize; // 0.91x / 1.08x near-copy of SpkB (1.00x)
        let mut fa_cd_other_dist = 0usize; // genuinely distinct pitch (<=0.86x or 1.15x) or NS
        let mut fa_raw_jp = 0usize;
        let mut fa_raw_other = 0usize;
        for f in 0..neg_n {
            let row = &neg_frames[f * DIM..(f + 1) * DIM];
            if let Some(tr) = g_neg.push_frame(row, neg_rms[f])? {
                if tr.speaker == "jp" {
                    if bg_is_ns_frame.get(f).copied().unwrap_or(false) { fa_cd_jp_ns += 1; } else { fa_cd_jp_sp += 1; }
                } else {
                    let r = bg_rate_frame.get(f).copied().unwrap_or(0.0);
                    if (0.89..=1.10).contains(&r) { fa_cd_other_near += 1; } else { fa_cd_other_dist += 1; }
                }
            }
            if let Some(tr) = g_neg_raw.push_frame(row, neg_rms[f])? {
                if tr.speaker == "jp" { fa_raw_jp += 1; } else { fa_raw_other += 1; }
            }
        }
        let fa_cd_jp = fa_cd_jp_sp + fa_cd_jp_ns;
        let fa_cd_other = fa_cd_other_near + fa_cd_other_dist;
        let fa_cd_tot = fa_cd_jp + fa_cd_other;
        let u95 = poisson_95_upper_per_hr(fa_cd_tot, dur_h);
        println!(
            "  [{op_name}]\n    10-min PURE-NEG stream: JP={fa_cd_jp}/10m (Sp={fa_cd_jp_sp},NS={fa_cd_jp_ns}) Other={fa_cd_other}/10m (near1x={fa_cd_other_near},dist={fa_cd_other_dist}) (Total={fa_cd_tot}, 95% Poisson UB <= {u95:.1}/hr) | cooldown=0 raw windows: JP={fa_raw_jp} Other={fa_raw_other} / {neg_n}"
        );

        // 2. Overlap streams (+3 dB and 0 dB) with strict 1-to-1 alarm-to-remark matching!
        for (snr_lbl, frames, rms, nf) in [("+3 dB", &ov3_frames, &ov3_rms, ov3_n), (" 0 dB", &ov0_frames, &ov0_rms, ov0_n)] {
            let mut gate = StreamingAttributionGate::new(bank.clone(), scfg_cd)?;
            let mut alarms = Vec::new();
            for f in 0..nf {
                if let Some(tr) = gate.push_frame(&frames[f * DIM..(f + 1) * DIM], rms[f])? {
                    alarms.push((tr.frame_idx, tr.speaker));
                }
            }
            let mut matched_remark = vec![false; remarks.len()];
            let mut lats_ms = Vec::new();
            let mut repeat_in_rem = 0usize;
            let mut out_of_rem_jp = 0usize;
            let mut wrong_spk = 0usize;
            for (af, spk) in &alarms {
                if spk != "jp" {
                    wrong_spk += 1;
                    continue;
                }
                let mut hit_any = None;
                for (ri, &(s0, s1, _, _)) in remarks.iter().enumerate() {
                    let f0 = s0 / SAMPLES_PER_TOK;
                    let f1 = s1.div_ceil(SAMPLES_PER_TOK) + scfg_cd.window_frames;
                    if *af >= f0 && *af <= f1 {
                        hit_any = Some((ri, (*af - f0) as f32 * 80.0));
                        break;
                    }
                }
                match hit_any {
                    Some((ri, lat)) if !matched_remark[ri] => {
                        matched_remark[ri] = true;
                        lats_ms.push(lat);
                    }
                    Some(_) => repeat_in_rem += 1,
                    None => out_of_rem_jp += 1,
                }
            }
            let short_hit = remarks.iter().enumerate().filter(|&(i, r)| r.2 && matched_remark[i]).count();
            let long_hit = remarks.iter().enumerate().filter(|&(i, r)| !r.2 && matched_remark[i]).count();
            let total_miss = remarks.len() - (short_hit + long_hit);
            lats_ms.sort_by(|a, b| a.total_cmp(b));
            let med_lat = if lats_ms.is_empty() { 0.0 } else { lats_ms[lats_ms.len() / 2] };
            let p90_lat = if lats_ms.is_empty() { 0.0 } else { lats_ms[((lats_ms.len() as f32 * 0.90) as usize).min(lats_ms.len() - 1)] };
            println!(
                "    10-min {snr_lbl} OVERLAP (30 blind JP remarks): Short={short_hit}/15 ({:.0}%) Long={long_hit}/15 ({:.0}%) Miss={total_miss}/30 | RepeatInRem={repeat_in_rem} OutOfRemFA={out_of_rem_jp} WrongSpk={wrong_spk} | HitLat med={med_lat:.0}ms p90={p90_lat:.0}ms",
                100.0 * short_hit as f32 / 15.0,
                100.0 * long_hit as f32 / 15.0,
            );
        }
    }

    println!("\nSPEAKER_STREAM_GATE_BENCH_OK");
    Ok(())
}
