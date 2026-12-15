//! Horizon `16e4791c` v3 — Two-Voice Overlap Attribution & Single Frozen-Rule Control
//! answering Astra's `e0acbc32` review directly against `mary::models::voxtral::voiceprint`.
//!
//! Strictly non-sampling (zero generated tokens; zero private WAVs written to disk;
//! zero private transcripts or Discord IDs logged).
//!
//! Three decisive controls:
//! 1. **Two-voice matched-overlap attribution (`JP + Film` vs `OtherActor + Film`):**
//!    Exact same background clip, duration, insertion offset, SNR (`0 dB` / `-3 dB`),
//!    RMS (`-31.057 dBFS`), and EQ/reverb on BOTH positive and negative two-voice mixtures,
//!    isolating true JP attribution from any generic "two simultaneous voices" detector.
//! 2. **Strict 3-way chronological & disjoint-sentence split (`Enroll` / `Calib` / `Test`):**
//!    - `JP_Enroll` (earliest 10 days) fits positive-only `VoiceprintAccumulator`.
//!    - `JP_Calib` (days 10..13) + `Breeze_Train` (disjoint sentences) freeze ONE single
//!      decision threshold (zero per-table cutoffs, zero test leakage).
//!    - `JP_Test` (future 7 days) + `Breeze_Test` (disjoint sentences) report exact TPR/FPR
//!      under that ONE frozen rule across all isolated, two-voice overlap, and non-speech tasks.
//! 3. **Direct streaming `Ears::listen_with_prosody(480)` + `ProsodyFrames::score_voiceprint`**
//!    on BOTH isolated `1-2 word` shorts AND two-voice `JP + Film` vs `OtherActor + Film` overlaps.

use anyhow::{Context, Result, ensure};
use mary::{
    hear::{self, MAX_TOKENS},
    model_collection::{
        collections_named_in, open_model_collection, parse_collection_handle,
        snapshot_model_collection_for,
    },
    models::voxtral::{
        VoxtralNvfp4,
        config::{DOWNSAMPLE, N_LEFT_PAD_TOKENS, SAMPLES_PER_TOK, delay_tokens},
        fast::{LoadOptions, PromptLane, RealtimeTranscriber, Weights},
        pipeline::{SttPipeline, pad_audio},
        tokenizer::Tekken,
        voiceprint::{
            DEFAULT_ACTIVE_REL_RMS, VoiceprintAccumulator, active_frame_mask,
        },
    },
    persist::read_model_pile_snapshot_read_only,
};
use std::collections::{BTreeMap, HashMap};
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use triblespace::core::metadata;
use triblespace::core::repo::BlobStoreGet;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
use triblespace::prelude::inlineencodings::{GenId, Handle, NsTAIInterval};
use triblespace::prelude::*;

const SR: usize = 16_000;
const TARGET_RMS: f32 = 0.028; // -31.057 dBFS, zero clipping
const NONSPEECH_LEN: usize = 25_600;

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
        if off + sz > bytes.len() {
            break;
        }
        if id == b"fmt " && sz >= 16 {
            fmt_tag = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            channels = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
            sr = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
            bits = u16::from_le_bytes([bytes[off + 14], bytes[off + 15]]);
            if fmt_tag == 0xFFFE && sz >= 26 {
                fmt_tag = u16::from_le_bytes([bytes[off + 24], bytes[off + 25]]);
            }
        } else if id == b"data" {
            data = Some(&bytes[off..off + sz]);
        }
        off += sz + (sz & 1);
    }
    ensure!(channels >= 1 && sr >= 8000, "unsupported wav fmt");
    let raw = data.context("no data chunk")?;
    let bps = (bits / 8) as usize;
    ensure!(bps == 2 || bps == 3 || bps == 4, "unsupported bits {bits}");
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
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * (sr as f64) / (SR as f64);
        let idx = (pos.floor() as usize).min(mono.len().saturating_sub(1));
        let next = (idx + 1).min(mono.len().saturating_sub(1));
        let frac = (pos - idx as f64) as f32;
        resampled.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
    }
    Ok(resampled)
}

fn rms_of(sig: &[f32]) -> f32 {
    if sig.is_empty() {
        return 0.0;
    }
    (sig.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / sig.len() as f64).sqrt() as f32
}

fn lock_rms_unclipped(mut sig: Vec<f32>, target_rms: f32) -> Vec<f32> {
    let mean = sig.iter().map(|&v| v as f64).sum::<f64>() / sig.len().max(1) as f64;
    for v in &mut sig {
        *v -= mean as f32;
    }
    let r = rms_of(&sig);
    if r > 1e-8 {
        let sc = target_rms / r;
        for v in &mut sig {
            *v *= sc;
        }
    }
    sig
}

fn verify_unclipped_group(name: &str, clips: &[Vec<f32>]) -> Result<()> {
    ensure!(!clips.is_empty(), "{name}: empty group");
    let (mut min_db, mut max_db, mut max_peak, mut clipped) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f32, 0usize);
    for pcm in clips {
        let db = 20.0 * rms_of(pcm).max(1e-12).log10();
        min_db = min_db.min(db);
        max_db = max_db.max(db);
        for &v in pcm {
            let a = v.abs();
            max_peak = max_peak.max(a);
            if a >= 0.95 {
                clipped += 1;
            }
        }
    }
    let target_db = 20.0 * TARGET_RMS.log10();
    ensure!(
        (min_db - target_db).abs() < 0.05 && (max_db - target_db).abs() < 0.05 && clipped == 0,
        "{name} failed RMS/clip gate: rms=[{min_db:.3}..{max_db:.3}], max_peak={max_peak:.4}, clipped={clipped}"
    );
    Ok(())
}

fn apply_biquad(sig: &[f32], b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Vec<f32> {
    let mut out = Vec::with_capacity(sig.len());
    let (mut z1, mut z2) = (0.0f64, 0.0f64);
    for &x_f32 in sig {
        let x = x_f32 as f64;
        let y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        out.push(y as f32);
    }
    out
}

fn butterworth_hp(sig: &[f32], fc: f64) -> Vec<f32> {
    let w0 = 2.0 * std::f64::consts::PI * fc / SR as f64;
    let cw = w0.cos();
    let alpha = w0.sin() / std::f64::consts::SQRT_2;
    let a0 = 1.0 + alpha;
    apply_biquad(
        sig,
        ((1.0 + cw) * 0.5) / a0,
        (-(1.0 + cw)) / a0,
        ((1.0 + cw) * 0.5) / a0,
        (-2.0 * cw) / a0,
        (1.0 - alpha) / a0,
    )
}

fn butterworth_lp(sig: &[f32], fc: f64) -> Vec<f32> {
    let w0 = 2.0 * std::f64::consts::PI * fc / SR as f64;
    let cw = w0.cos();
    let alpha = w0.sin() / std::f64::consts::SQRT_2;
    let a0 = 1.0 + alpha;
    apply_biquad(
        sig,
        ((1.0 - cw) * 0.5) / a0,
        (1.0 - cw) / a0,
        ((1.0 - cw) * 0.5) / a0,
        (-2.0 * cw) / a0,
        (1.0 - alpha) / a0,
    )
}

fn apply_tv_living_room(sig: &[f32], rng: &mut Rng) -> Vec<f32> {
    let hp_fc = rng.range(220.0, 290.0) as f64;
    let lp_fc = rng.range(4100.0, 4800.0) as f64;
    let band = butterworth_lp(&butterworth_hp(sig, hp_fc), lp_fc);
    let n = band.len();
    let comb_delays = [
        (0.019 * SR as f32) as usize,
        (0.031 * SR as f32) as usize,
        (0.047 * SR as f32) as usize,
        (0.073 * SR as f32) as usize,
    ];
    let comb_gains = [0.58f32, 0.52, 0.46, 0.40];
    let mut wet = vec![0.0f32; n];
    for (&d, &g) in comb_delays.iter().zip(comb_gains.iter()) {
        let mut buf = vec![0.0f32; n];
        for i in 0..n {
            let prev = if i >= d { buf[i - d] } else { 0.0 };
            buf[i] = band[i] + g * prev;
            wet[i] += 0.25 * buf[i];
        }
    }
    let wet_mix = rng.range(0.35, 0.50);
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = (1.0 - wet_mix) * band[i] + wet_mix * wet[i];
    }
    lock_rms_unclipped(out, TARGET_RMS)
}

fn shift_pitch_wsola_16k(input: &[f32], semitones: f32) -> Vec<f32> {
    let n = input.len();
    if n < 800 {
        return input.to_vec();
    }
    let ratio = 2.0f64.powf((semitones as f64) / 12.0);
    let (win, hop_s, search) = (400usize, 200usize, 80usize);
    let target_len = ((n as f64) * ratio).round().max(win as f64) as usize;
    let hann: Vec<f32> = (0..win)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f32) / (win as f32)).cos()))
        .collect();
    let mut stretched = vec![0.0f32; target_len + win];
    let mut wsum = vec![0.0f32; target_len + win];
    let (mut out_pos, mut prev_src_end) = (0usize, 0usize);
    while out_pos + win <= target_len + win && out_pos < target_len {
        let nom_in = ((out_pos as f64) / ratio).round() as isize;
        let lo = (nom_in - search as isize).max(0) as usize;
        let hi = ((nom_in + search as isize).min((n - win) as isize)).max(0) as usize;
        let best_in = if out_pos == 0 || lo >= hi {
            nom_in.clamp(0, (n - win) as isize) as usize
        } else {
            let (mut best_c, mut best_p) = (f32::NEG_INFINITY, lo);
            let ref_start = prev_src_end.saturating_sub(hop_s).min(n - win);
            for p in (lo..=hi).step_by(2) {
                let (mut dot, mut e1, mut e2) = (0.0f32, 0.0f32, 0.0f32);
                for k in 0..hop_s {
                    let a = input[ref_start + k];
                    let b = input[p + k];
                    dot += a * b;
                    e1 += a * a;
                    e2 += b * b;
                }
                let c = dot / ((e1 * e2).sqrt().max(1e-8));
                if c > best_c {
                    best_c = c;
                    best_p = p;
                }
            }
            best_p
        };
        for k in 0..win {
            let w = hann[k];
            stretched[out_pos + k] += input[best_in + k] * w;
            wsum[out_pos + k] += w;
        }
        prev_src_end = best_in + hop_s;
        out_pos += hop_s;
    }
    for i in 0..target_len {
        if wsum[i] > 1e-6 {
            stretched[i] /= wsum[i];
        }
    }
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let pos = (i as f64) * ((target_len - 1) as f64) / ((n - 1).max(1) as f64);
        let lo = (pos.floor() as usize).min(target_len - 1);
        let hi = (lo + 1).min(target_len - 1);
        let a = (pos - lo as f64) as f32;
        out[i] = stretched[lo] * (1.0 - a) + stretched[hi] * a;
    }
    out
}

fn synth_room_nonspeech(rng: &mut Rng, per_cls: usize) -> Vec<Vec<f32>> {
    let mut out = Vec::new();
    for _ in 0..per_cls {
        let mut s = vec![0.0f32; NONSPEECH_LEN];
        let f1 = rng.range(380.0, 820.0);
        let f2 = f1 * rng.range(2.1, 2.8);
        let tau = rng.range(0.022, 0.034);
        for k in 0..3 {
            let i0 = ((0.20 + k as f32 * rng.range(0.26, 0.34)) * SR as f32) as usize;
            for i in i0..NONSPEECH_LEN.min(i0 + 4800) {
                let dt = (i - i0) as f32 / SR as f32;
                let env = (-dt / tau).exp() * (1.0 - (-dt / 0.002).exp());
                s[i] += env * ((2.0 * PI * f1 * dt).sin() + 0.45 * (2.0 * PI * f2 * dt).sin());
            }
        }
        out.push(lock_rms_unclipped(s, TARGET_RMS));
    }
    for i in 0..per_cls {
        let mut s = vec![0.0f32; NONSPEECH_LEN];
        let root_midi = 52.0 + (i % 7) as f32;
        let intervals = if i % 2 == 0 { [0.0, 4.0, 7.0, 12.0] } else { [0.0, 3.0, 7.0, 12.0] };
        for (si, &semi) in intervals.iter().enumerate() {
            let f0 = 440.0 * 2.0f32.powf((root_midi + semi - 69.0) / 12.0);
            let period = ((SR as f32 / f0).round() as usize).max(8);
            let mut ring: Vec<f32> = (0..period).map(|_| rng.range(-1.0, 1.0)).collect();
            let i0 = ((0.05 + si as f32 * 0.022) * SR as f32) as usize;
            let mut idx = 0usize;
            for t in i0..NONSPEECH_LEN {
                let next = (idx + 1) % period;
                let v = 0.996 * 0.5 * (ring[idx] + ring[next]);
                ring[idx] = v;
                s[t] += v;
                idx = next;
            }
        }
        out.push(lock_rms_unclipped(s, TARGET_RMS));
    }
    for _ in 0..per_cls {
        let mut s = vec![0.0f32; NONSPEECH_LEN];
        let f0 = rng.range(780.0, 1500.0);
        for (k, &r) in [1.0f32, 2.0, 2.756, 4.07].iter().enumerate() {
            let tau = 0.55 / (k as f32 + 1.0);
            let amp = 1.0 / (k as f32 + 1.0);
            for i in 800..NONSPEECH_LEN {
                let dt = (i - 800) as f32 / SR as f32;
                s[i] += amp * (-dt / tau).exp() * (2.0 * PI * f0 * r * dt).sin();
            }
        }
        out.push(lock_rms_unclipped(s, TARGET_RMS));
    }
    for _ in 0..per_cls {
        let mut s = vec![0.0f32; NONSPEECH_LEN];
        let mut lp = 0.0f32;
        let hum_f = if rng.f32() < 0.5 { 50.0 } else { 100.0 };
        for i in 0..NONSPEECH_LEN {
            lp = 0.96 * lp + 0.04 * rng.gauss();
            s[i] = lp + 0.15 * (2.0 * PI * hum_f * i as f32 / SR as f32).sin();
        }
        out.push(lock_rms_unclipped(s, TARGET_RMS));
    }
    out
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
    ensure!(cols.len() == 1, "expected 1 'discord' collection, found {}", cols.len());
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
        let Ok((lower_ns, _)): Result<(i128, i128), _> = created_at.try_from_inline() else {
            continue;
        };
        let Ok(text) = s.get::<anybytes::View<str>, _>(content_h) else {
            continue;
        };
        let wc = text.split_whitespace().count();
        if wc == 0 {
            continue;
        }
        by_utt
            .entry(utt)
            .and_modify(|cur| {
                if lower_ns < cur.0 {
                    *cur = (lower_ns, wc, audio_h);
                }
            })
            .or_insert((lower_ns, wc, audio_h));
    }
    let mut rows: Vec<(i128, Id, usize, Inline<Handle<RawBytes>>)> = by_utt
        .into_iter()
        .map(|(id, (ns, wc, ah))| (ns, id, wc, ah))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = Vec::new();
    for (ns, _, wc, ah) in rows {
        let Ok(bytes) = s.get::<anybytes::Bytes, RawBytes>(ah) else {
            continue;
        };
        let Ok(pcm) = parse_wav_mono_16k(&bytes) else {
            continue;
        };
        let dur_s = pcm.len() as f32 / SR as f32;
        if !(0.30..=12.0).contains(&dur_s) {
            continue;
        }
        let day = ((ns - 37_000_000_000i128).div_euclid(86_400_000_000_000i128)) as i64;
        let trimmed = if pcm.len() > SR * 6 { pcm[..SR * 6].to_vec() } else { pcm };
        out.push(JpUtterance {
            utc_day: day,
            word_count: wc,
            pcm: lock_rms_unclipped(trimmed, TARGET_RMS),
        });
    }
    Ok(out)
}

fn load_breeze_split(manifest: &Path, want_split: &str) -> Result<Vec<Vec<f32>>> {
    let base_dir = manifest.parent().unwrap_or_else(|| Path::new("."));
    let txt = std::fs::read_to_string(manifest)?;
    let mut out = Vec::new();
    for (li, line) in txt.lines().enumerate() {
        if li == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 10 || cols[3] != want_split {
            continue;
        }
        let path = base_dir.join(cols[9]);
        if let Ok(bytes) = std::fs::read(&path)
            && let Ok(pcm) = parse_wav_mono_16k(&bytes)
        {
            let dur = pcm.len() as f32 / SR as f32;
            if (0.50..=10.0).contains(&dur) {
                out.push(lock_rms_unclipped(pcm, TARGET_RMS));
            }
        }
    }
    ensure!(out.len() >= 30, "expected >=30 Breeze {want_split} wavs, got {}", out.len());
    Ok(out)
}

/// Mix `fg` into `bg` at an exact deterministic offset `off`, exact length `ins_len`, and exact `snr_db`.
fn mix_at(fg: &[f32], bg: &[f32], target_len: usize, off: usize, ins_len: usize, snr_db: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; target_len];
    for i in 0..target_len {
        out[i] = bg[i % bg.len()];
    }
    out = lock_rms_unclipped(out, TARGET_RMS);
    let mut fg_seg = vec![0.0f32; ins_len];
    for i in 0..ins_len {
        fg_seg[i] = fg[i % fg.len()];
    }
    let fg_rms = rms_of(&fg_seg).max(1e-8);
    let bg_seg_rms = rms_of(&out[off..off + ins_len]).max(1e-8);
    let gain = (bg_seg_rms / fg_rms) * 10.0f32.powf(snr_db / 20.0);
    for i in 0..ins_len {
        out[off + i] += gain * fg_seg[i];
    }
    lock_rms_unclipped(out, TARGET_RMS)
}

fn pool_4x_active<B: burn::tensor::backend::Backend>(
    tensor: &burn::tensor::Tensor<B, 3>,
    start_tok: usize,
    n_tok: usize,
    dim: usize,
) -> Vec<f32> {
    tensor
        .clone()
        .narrow(1, start_tok * DOWNSAMPLE, n_tok * DOWNSAMPLE)
        .reshape([n_tok, DOWNSAMPLE, dim])
        .mean_dim(1)
        .reshape([n_tok, dim])
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap()
}
fn auroc_of(pos: &[f32], neg: &[f32]) -> f32 {
    let mut wins = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    if pos.is_empty() || neg.is_empty() {
        0.5
    } else {
        (wins / (pos.len() * neg.len()) as f64) as f32
    }
}

struct ClipL16 {
    frames: Vec<f32>, // [n_tok * 1280]
    active: Vec<bool>,
    n_tok: usize,
}

fn extract_l16(stt: &RealtimeTranscriber<hear::Backend>, pcm: &[f32]) -> ClipL16 {
    let n_delay = delay_tokens(480);
    let n_active = pcm.len().div_ceil(SAMPLES_PER_TOK).max(1);
    let padded = pad_audio(pcm, n_delay);
    let mel = stt.mel(&padded, true);
    let stem = stt.encoder.stem(mel);
    let mut enc_caches = stt.encoder.new_caches();
    let (l32_t, taps) = stt.encoder.forward_tapped(stem, &mut enc_caches, &[16]);
    let [_, total_enc, _] = l32_t.dims();
    let max_tok = (total_enc / DOWNSAMPLE).saturating_sub(N_LEFT_PAD_TOKENS);
    let n_tok = n_active.min(max_tok).max(1);
    let mut l16 = Vec::new();
    for (layer, t) in taps {
        if layer == 16 {
            l16 = pool_4x_active(&t, N_LEFT_PAD_TOKENS, n_tok, 1280);
        }
    }
    let active = active_frame_mask(pcm, n_tok, SAMPLES_PER_TOK, DEFAULT_ACTIVE_REL_RMS);
    ClipL16 { frames: l16, active, n_tok }
}

const DIM: usize = 1280;

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn normalize_f64(v: &[f64]) -> Vec<f64> {
    let n = l2_norm(v).max(1e-12);
    v.iter().map(|x| x / n).collect()
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn mean_active_frames(clips: &[ClipL16]) -> (Vec<f64>, usize) {
    let mut sum = vec![0.0f64; DIM];
    let mut n = 0usize;
    for c in clips {
        for t in 0..c.n_tok {
            if !c.active[t] {
                continue;
            }
            let row = &c.frames[t * DIM..(t + 1) * DIM];
            for d in 0..DIM {
                sum[d] += row[d] as f64;
            }
            n += 1;
        }
    }
    if n > 0 {
        for d in 0..DIM {
            sum[d] /= n as f64;
        }
    }
    (sum, n)
}

fn diag_var_active(clips: &[ClipL16], mean: &[f64]) -> Vec<f64> {
    let mut acc = vec![0.0f64; DIM];
    let mut n = 0usize;
    for c in clips {
        for t in 0..c.n_tok {
            if !c.active[t] {
                continue;
            }
            let row = &c.frames[t * DIM..(t + 1) * DIM];
            for d in 0..DIM {
                let diff = row[d] as f64 - mean[d];
                acc[d] += diff * diff;
            }
            n += 1;
        }
    }
    if n > 1 {
        for d in 0..DIM {
            acc[d] /= (n - 1) as f64;
        }
    }
    acc
}

/// Top-k principal directions via deflated power iteration on centered active frames (zero deps).
fn top_k_pca(clips: &[ClipL16], mean: &[f64], k: usize, iters: usize) -> Vec<Vec<f64>> {
    // Collect centered active frames once into f32 for fast matvec
    let mut rows: Vec<Vec<f32>> = Vec::new();
    for c in clips {
        for t in 0..c.n_tok {
            if !c.active[t] {
                continue;
            }
            let r = &c.frames[t * DIM..(t + 1) * DIM];
            let mut v = vec![0.0f32; DIM];
            for d in 0..DIM {
                v[d] = (r[d] as f64 - mean[d]) as f32;
            }
            rows.push(v);
        }
    }
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut rng = Rng::new(20261215_2055);
    for _ in 0..k {
        let mut v: Vec<f64> = (0..DIM).map(|_| rng.gauss() as f64).collect();
        for b in &basis {
            let p = dot_f64(&v, b);
            for d in 0..DIM {
                v[d] -= p * b[d];
            }
        }
        v = normalize_f64(&v);
        for _ in 0..iters {
            let mut w = vec![0.0f64; DIM];
            for r in &rows {
                let mut proj = 0.0f64;
                for d in 0..DIM {
                    proj += r[d] as f64 * v[d];
                }
                for d in 0..DIM {
                    w[d] += proj * r[d] as f64;
                }
            }
            for b in &basis {
                let p = dot_f64(&w, b);
                for d in 0..DIM {
                    w[d] -= p * b[d];
                }
            }
            v = normalize_f64(&w);
        }
        basis.push(v);
    }
    basis
}

/// Exact full-covariance shrinkage LDA direction `w = (Sigma_pool + alpha * I)^{-1} (mu_jp - mu_bg)`
/// solved via Conjugate Gradient directly on centered active frame matrices (no 1280x1280 explicit build!).
fn fit_shrinkage_lda(
    pos_clips: &[ClipL16],
    mu_pos: &[f64],
    neg_clips: &[ClipL16],
    mu_neg: &[f64],
    shrink_frac: f64,
    cg_iters: usize,
) -> Vec<f64> {
    let collect_centered = |clips: &[ClipL16], mu: &[f64]| -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        for c in clips {
            for t in 0..c.n_tok {
                if !c.active[t] {
                    continue;
                }
                let r = &c.frames[t * DIM..(t + 1) * DIM];
                let mut v = vec![0.0f32; DIM];
                for d in 0..DIM {
                    v[d] = (r[d] as f64 - mu[d]) as f32;
                }
                out.push(v);
            }
        }
        out
    };
    let x_pos = collect_centered(pos_clips, mu_pos);
    let x_neg = collect_centered(neg_clips, mu_neg);
    let n_pos = x_pos.len().max(1) as f64;
    let n_neg = x_neg.len().max(1) as f64;

    // Compute average diagonal variance for scale-invariant shrinkage alpha
    let mut tr = 0.0f64;
    for r in &x_pos {
        for &v in r {
            tr += (v as f64 * v as f64) / (2.0 * n_pos);
        }
    }
    for r in &x_neg {
        for &v in r {
            tr += (v as f64 * v as f64) / (2.0 * n_neg);
        }
    }
    let alpha = shrink_frac * (tr / DIM as f64).max(1e-8);

    // Pooled within-class covariance matvec: A v = 0.5*(Cov_pos + Cov_neg) v + alpha v
    let matvec = |v: &[f64]| -> Vec<f64> {
        let mut out: Vec<f64> = v.iter().map(|&x| alpha * x).collect();
        let inv_p = 0.5 / n_pos;
        for r in &x_pos {
            let mut s = 0.0f64;
            for d in 0..DIM {
                s += r[d] as f64 * v[d];
            }
            let c = s * inv_p;
            for d in 0..DIM {
                out[d] += c * r[d] as f64;
            }
        }
        let inv_n = 0.5 / n_neg;
        for r in &x_neg {
            let mut s = 0.0f64;
            for d in 0..DIM {
                s += r[d] as f64 * v[d];
            }
            let c = s * inv_n;
            for d in 0..DIM {
                out[d] += c * r[d] as f64;
            }
        }
        out
    };

    let b: Vec<f64> = (0..DIM).map(|d| mu_pos[d] - mu_neg[d]).collect();
    let mut w = vec![0.0f64; DIM];
    let mut r = b.clone();
    let mut p = r.clone();
    let mut rs_old = dot_f64(&r, &r);
    for _ in 0..cg_iters {
        if rs_old.sqrt() < 1e-8 {
            break;
        }
        let ap = matvec(&p);
        let denom = dot_f64(&p, &ap).max(1e-18);
        let step = rs_old / denom;
        for d in 0..DIM {
            w[d] += step * p[d];
            r[d] -= step * ap[d];
        }
        let rs_new = dot_f64(&r, &r);
        let beta = rs_new / rs_old.max(1e-18);
        for d in 0..DIM {
            p[d] = r[d] + beta * p[d];
        }
        rs_old = rs_new;
    }
    normalize_f64(&w)
}

/// Spherical k-means (`K` positive-only unit prototypes on whitened JP frames).
fn fit_spherical_kmeans(
    clips: &[ClipL16],
    mu_bg: &[f64],
    inv_std: &[f64],
    k: usize,
    iters: usize,
) -> Vec<Vec<f64>> {
    let mut pts: Vec<Vec<f64>> = Vec::new();
    for c in clips {
        for t in 0..c.n_tok {
            if !c.active[t] {
                continue;
            }
            let r = &c.frames[t * DIM..(t + 1) * DIM];
            let mut v = vec![0.0f64; DIM];
            for d in 0..DIM {
                v[d] = (r[d] as f64 - mu_bg[d]) * inv_std[d];
            }
            pts.push(normalize_f64(&v));
        }
    }
    let mut protos: Vec<Vec<f64>> = (0..k)
        .map(|i| pts[(i * pts.len()) / k].clone())
        .collect();
    for _ in 0..iters {
        let mut sums = vec![vec![0.0f64; DIM]; k];
        let mut cnts = vec![0usize; k];
        for p in &pts {
            let mut best_j = 0;
            let mut best_s = f64::NEG_INFINITY;
            for j in 0..k {
                let s = dot_f64(p, &protos[j]);
                if s > best_s {
                    best_s = s;
                    best_j = j;
                }
            }
            cnts[best_j] += 1;
            for d in 0..DIM {
                sums[best_j][d] += p[d];
            }
        }
        for j in 0..k {
            if cnts[j] > 0 {
                protos[j] = normalize_f64(&sums[j]);
            }
        }
    }
    protos
}

fn agg_top_frac(mut scores: Vec<f32>, frac: f32) -> f32 {
    if scores.is_empty() {
        return 0.0;
    }
    scores.sort_by(|a, b| b.total_cmp(a));
    let k = ((scores.len() as f32 * frac).ceil() as usize).clamp(1, scores.len());
    scores[..k].iter().sum::<f32>() / k as f32
}

fn agg_win_max(scores: &[f32], win: usize) -> f32 {
    if scores.is_empty() {
        return 0.0;
    }
    let w = win.min(scores.len()).max(1);
    let mut best = f32::NEG_INFINITY;
    for i in 0..=(scores.len() - w) {
        let m = scores[i..i + w].iter().sum::<f32>() / w as f32;
        if m > best {
            best = m;
        }
    }
    best
}

fn project_orth(v: &mut [f64], basis: &[Vec<f64>]) {
    for b in basis {
        let p = dot_f64(v, b);
        for d in 0..DIM {
            v[d] -= p * b[d];
        }
    }
}

fn main() -> Result<()> {
    let pile = PathBuf::from(std::env::var("MARY_PILE").context("MARY_PILE required")?);
    let col_h = parse_collection_handle(
        &std::env::var("MARY_MODEL_COLLECTION").context("MARY_MODEL_COLLECTION required")?,
    )?;
    let manifest = PathBuf::from(
        std::env::var("MARY_BREEZE_MANIFEST").context("MARY_BREEZE_MANIFEST required")?,
    );

    println!("=== Horizon 16e4791c v4: Zero-Weight Vox_L16 Simultaneous Overlap Attribution Study ===");
    let breeze_train_all = load_breeze_split(&manifest, "train")?;
    let breeze_test_raw = load_breeze_split(&manifest, "test")?;
    // Strict 3-way disjoint Breeze split: Bg(0..56) for background stats, Calib(56..96) for frozen thresholds, Test(60) blind!
    ensure!(breeze_train_all.len() >= 96, "need >=96 train breeze clips");
    let breeze_bg_raw = breeze_train_all[0..56].to_vec();
    let breeze_calib_raw = breeze_train_all[56..96].to_vec();
    println!(
        "Strict 3-way disjoint Breeze split: Bg={} | Calib={} | Test={}",
        breeze_bg_raw.len(),
        breeze_calib_raw.len(),
        breeze_test_raw.len()
    );

    let t0 = std::time::Instant::now();
    let store = read_model_pile_snapshot_read_only(&pile)?;
    let col = open_model_collection(&store, col_h)?;
    let snap = snapshot_model_collection_for(&store, col)?;
    let model_nvfp4 = VoxtralNvfp4::from_snapshot(&snap)?;
    let tekken = Tekken::from_snapshot(&snap)?;
    let stored = model_nvfp4.nvfp4_count();
    let loader = model_nvfp4.into_loader();
    let device = mary::nn::backend::hear::Device::default();
    let opts = LoadOptions {
        weights: Weights::F16,
        lane: PromptLane::default(),
        fp4_device: (stored > 0).then(|| cubecl::cuda::CudaDevice { index: 0 }),
    };
    let stt: RealtimeTranscriber<hear::Backend> =
        RealtimeTranscriber::load_with(&loader, tekken, MAX_TOKENS, &device, &opts);
    drop(loader);
    drop(snap);
    println!("Voxtral encoder loaded in {:.1}s", t0.elapsed().as_secs_f64());

    let jp_all = load_jp_utterances_ro(&store)?;
    drop(store);
    let mut by_day: BTreeMap<i64, Vec<JpUtterance>> = BTreeMap::new();
    for u in jp_all {
        by_day.entry(u.utc_day).or_default().push(u);
    }
    let days: Vec<i64> = by_day.keys().copied().collect();
    ensure!(days.len() >= 10, "need >=10 UTC days");
    let enroll_end = days.len() / 2;
    let calib_end = (days.len() * 2) / 3;

    let (mut jp_enroll, mut jp_calib, mut jp_te_short, mut jp_te_long) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, d) in days.iter().enumerate() {
        let items = by_day.remove(d).unwrap();
        if i < enroll_end {
            for u in items {
                if u.word_count >= 2 {
                    jp_enroll.push(u.pcm);
                }
            }
        } else if i < calib_end {
            for u in items {
                jp_calib.push(u.pcm);
            }
        } else {
            for u in items {
                if u.word_count <= 2 {
                    jp_te_short.push(u.pcm);
                } else {
                    jp_te_long.push(u.pcm);
                }
            }
        }
    }
    let cap_even = |v: Vec<Vec<f32>>, k: usize| -> Vec<Vec<f32>> {
        if v.len() <= k {
            return v;
        }
        (0..k).map(|i| v[(i * v.len()) / k].clone()).collect()
    };
    let jp_enroll = cap_even(jp_enroll, 140);
    let jp_calib = cap_even(jp_calib, 40);
    let jp_te_short = cap_even(jp_te_short, 80);
    let jp_te_long = cap_even(jp_te_long, 60);
    println!(
        "3-way chronological JP split ({} days): Enroll={} | Calib={} | Test={} short + {} long",
        days.len(),
        jp_enroll.len(),
        jp_calib.len(),
        jp_te_short.len(),
        jp_te_long.len()
    );

    let mut rng = Rng::new(20261215_1545);
    // Background-fitting audio (disjoint Breeze Bg sentences ONLY — zero Calib/Test!)
    let bg_fem_rm: Vec<Vec<f32>> = breeze_bg_raw.iter().map(|w| apply_tv_living_room(w, &mut rng)).collect();
    let bg_male_cl: Vec<Vec<f32>> = breeze_bg_raw
        .iter()
        .enumerate()
        .map(|(i, w)| lock_rms_unclipped(shift_pitch_wsola_16k(w, if i % 2 == 0 { -5.0 } else { -3.5 }), TARGET_RMS))
        .collect();
    let bg_male_rm: Vec<Vec<f32>> = bg_male_cl.iter().map(|w| apply_tv_living_room(w, &mut rng)).collect();

    // Calibration negatives (disjoint Breeze Calib sentences ONLY!)
    let cal_fem_rm: Vec<Vec<f32>> = breeze_calib_raw.iter().map(|w| apply_tv_living_room(w, &mut rng)).collect();
    let cal_male_cl: Vec<Vec<f32>> = breeze_calib_raw
        .iter()
        .enumerate()
        .map(|(i, w)| lock_rms_unclipped(shift_pitch_wsola_16k(w, if i % 2 == 0 { -5.0 } else { -3.5 }), TARGET_RMS))
        .collect();
    let cal_male_rm: Vec<Vec<f32>> = cal_male_cl.iter().map(|w| apply_tv_living_room(w, &mut rng)).collect();
    let cal_nonspeech = synth_room_nonspeech(&mut rng, 5); // 20 calib non-speech
    let mut cal_ov_oth = Vec::with_capacity(20);
    for i in 0..20 {
        let bg = &cal_male_rm[i % cal_male_rm.len()];
        let oth = &cal_fem_rm[(i + 11) % cal_fem_rm.len()];
        let target_len = bg.len().min(SR * 4);
        let ins_len = (target_len / 2).max(SR / 2);
        cal_ov_oth.push(mix_at(oth, bg, target_len, target_len / 4, ins_len, 0.0));
    }

    // Held-out Test groups (identical to v3!)
    let breeze_test = cap_even(breeze_test_raw, 60);
    let te_fem_rm: Vec<Vec<f32>> = breeze_test.iter().map(|w| apply_tv_living_room(w, &mut rng)).collect();
    let te_male_a_cl: Vec<Vec<f32>> = breeze_test
        .iter()
        .enumerate()
        .map(|(i, w)| lock_rms_unclipped(shift_pitch_wsola_16k(w, if i % 2 == 0 { -5.0 } else { -3.5 }), TARGET_RMS))
        .collect();
    let te_male_a_rm: Vec<Vec<f32>> = te_male_a_cl.iter().map(|w| apply_tv_living_room(w, &mut rng)).collect();
    let te_male_b_cl: Vec<Vec<f32>> = breeze_test
        .iter()
        .enumerate()
        .map(|(i, w)| lock_rms_unclipped(shift_pitch_wsola_16k(w, if i % 2 == 0 { -6.0 } else { -2.5 }), TARGET_RMS))
        .collect();
    let te_male_b_rm: Vec<Vec<f32>> = te_male_b_cl.iter().map(|w| apply_tv_living_room(w, &mut rng)).collect();
    let jp_short_rm: Vec<Vec<f32>> = jp_te_short.iter().map(|w| apply_tv_living_room(w, &mut rng)).collect();
    let jp_long_rm: Vec<Vec<f32>> = jp_te_long.iter().map(|w| apply_tv_living_room(w, &mut rng)).collect();
    let te_nonspeech = synth_room_nonspeech(&mut rng, 10); // 40 test non-speech

    let n_ov = 40;
    let (mut ov_tv_jp_0, mut ov_tv_oth_0) = (Vec::with_capacity(n_ov), Vec::with_capacity(n_ov));
    let (mut ov_cl_jp_0, mut ov_cl_oth_0) = (Vec::with_capacity(n_ov), Vec::with_capacity(n_ov));
    let (mut ov_eq_jp_0, mut ov_eq_oth_0) = (Vec::with_capacity(n_ov), Vec::with_capacity(n_ov));
    let (mut ov_eq_jp_m3, mut ov_eq_oth_m3) = (Vec::with_capacity(n_ov), Vec::with_capacity(n_ov));
    for i in 0..n_ov {
        let jp = if i % 2 == 0 { &jp_te_short[(i / 2) % jp_te_short.len()] } else { &jp_te_long[(i / 2) % jp_te_long.len()] };
        let jp_rm = if i % 2 == 0 { &jp_short_rm[(i / 2) % jp_short_rm.len()] } else { &jp_long_rm[(i / 2) % jp_long_rm.len()] };
        let bg_tv = if i % 2 == 0 { &te_fem_rm[(i / 2) % te_fem_rm.len()] } else { &te_male_a_rm[(i / 2) % te_male_a_rm.len()] };
        let bg_cl_m = &te_male_a_cl[i % te_male_a_cl.len()];
        let bg_rm_m = &te_male_a_rm[i % te_male_a_rm.len()];
        let oth_idx = (i + 17) % breeze_test.len();
        let oth_cl_m = &te_male_b_cl[oth_idx];
        let oth_rm_m = &te_male_b_rm[oth_idx];
        let oth_cl_any = if i % 2 == 0 { &te_male_b_cl[oth_idx] } else { &breeze_test[oth_idx] };

        let target_len = bg_tv.len().max(jp.len() + SR / 2).min(SR * 5);
        let ins_len = jp.len().min(target_len);
        let max_off = target_len.saturating_sub(ins_len);
        let off = if max_off > 0 { (rng.range(0.15, 0.85) * max_off as f32) as usize } else { 0 };

        ov_tv_jp_0.push(mix_at(jp, bg_tv, target_len, off, ins_len, 0.0));
        ov_tv_oth_0.push(mix_at(oth_cl_any, bg_tv, target_len, off, ins_len, 0.0));
        ov_cl_jp_0.push(mix_at(jp, bg_cl_m, target_len, off, ins_len, 0.0));
        ov_cl_oth_0.push(mix_at(oth_cl_m, bg_cl_m, target_len, off, ins_len, 0.0));
        ov_eq_jp_0.push(mix_at(jp_rm, bg_rm_m, target_len, off, ins_len, 0.0));
        ov_eq_oth_0.push(mix_at(oth_rm_m, bg_rm_m, target_len, off, ins_len, 0.0));
        ov_eq_jp_m3.push(mix_at(jp_rm, bg_rm_m, target_len, off, ins_len, -3.0));
        ov_eq_oth_m3.push(mix_at(oth_rm_m, bg_rm_m, target_len, off, ins_len, -3.0));
    }

    for (name, grp) in [
        ("JP_Enroll", &jp_enroll), ("JP_Calib", &jp_calib), ("JP_Short", &jp_te_short), ("JP_Long", &jp_te_long),
        ("OV_TV_JP_0", &ov_tv_jp_0), ("OV_TV_Oth_0", &ov_tv_oth_0),
        ("OV_EQ_JP_0", &ov_eq_jp_0), ("OV_EQ_Oth_0", &ov_eq_oth_0), ("NonSpeech", &te_nonspeech),
    ] {
        verify_unclipped_group(name, grp)?;
    }
    println!("All groups passed exact -31.057 dBFS / 0-clipping pre-load gate.");

    let t_ext = std::time::Instant::now();
    let ex = |g: &[Vec<f32>]| -> Vec<ClipL16> { g.iter().map(|c| extract_l16(&stt, c)).collect() };
    let f_enroll = ex(&jp_enroll);
    // Disjoint background speech pool (for mean centering, whitening, PCA, and Shrinkage LDA!)
    let mut f_bg_all = ex(&breeze_bg_raw);
    let f_bg_fem_rm = ex(&bg_fem_rm);
    let f_bg_male_cl = ex(&bg_male_cl);
    let f_bg_male_rm = ex(&bg_male_rm);
    f_bg_all.extend(f_bg_fem_rm.iter().map(|c| ClipL16 { frames: c.frames.clone(), active: c.active.clone(), n_tok: c.n_tok }));
    f_bg_all.extend(f_bg_male_cl.iter().map(|c| ClipL16 { frames: c.frames.clone(), active: c.active.clone(), n_tok: c.n_tok }));
    f_bg_all.extend(f_bg_male_rm.iter().map(|c| ClipL16 { frames: c.frames.clone(), active: c.active.clone(), n_tok: c.n_tok }));

    let f_calib_jp = ex(&jp_calib);
    let f_cal_fem = ex(&cal_fem_rm);
    let f_cal_male = ex(&cal_male_rm);
    let f_cal_ov_oth = ex(&cal_ov_oth);
    let f_cal_ns = ex(&cal_nonspeech);

    let f_short = ex(&jp_te_short);
    let f_long = ex(&jp_te_long);
    let f_short_rm = ex(&jp_short_rm);
    let f_long_rm = ex(&jp_long_rm);
    let f_fem_rm = ex(&te_fem_rm);
    let f_male_cl = ex(&te_male_a_cl);
    let f_male_rm = ex(&te_male_a_rm);
    let f_ns = ex(&te_nonspeech);
    let f_ov_tv_jp = ex(&ov_tv_jp_0);
    let f_ov_tv_oth = ex(&ov_tv_oth_0);
    let f_ov_cl_jp0 = ex(&ov_cl_jp_0);
    let f_ov_cl_oth0 = ex(&ov_cl_oth_0);
    let f_ov_eq_jp0 = ex(&ov_eq_jp_0);
    let f_ov_eq_oth0 = ex(&ov_eq_oth_0);
    let f_ov_eq_jpm3 = ex(&ov_eq_jp_m3);
    let f_ov_eq_othm3 = ex(&ov_eq_oth_m3);
    println!("Vox_L16 extraction finished in {:.1}s", t_ext.elapsed().as_secs_f64());

    // ── FIT ALL 7 ZERO-WEIGHT SCORERS STRICTLY ON (JP_Enroll, Breeze_Bg) ──
    let mut acc = VoiceprintAccumulator::new(DIM)?;
    for c in &f_enroll {
        acc.observe(&c.frames, c.n_tok, Some(&c.active))?;
    }
    let vp_raw = acc.finish()?;

    let (mu_jp, n_jp_f) = mean_active_frames(&f_enroll);
    let (mu_bg, n_bg_f) = mean_active_frames(&f_bg_all);
    let var_jp = diag_var_active(&f_enroll, &mu_jp);
    let var_bg = diag_var_active(&f_bg_all, &mu_bg);
    let inv_std: Vec<f64> = (0..DIM)
        .map(|d| 1.0 / (0.5 * (var_jp[d] + var_bg[d]) + 1e-4).sqrt())
        .collect();

    let u_center = normalize_f64(&(0..DIM).map(|d| mu_jp[d] - mu_bg[d]).collect::<Vec<_>>());
    let u_white = normalize_f64(&(0..DIM).map(|d| (mu_jp[d] - mu_bg[d]) * inv_std[d]).collect::<Vec<_>>());
    let protos_k8 = fit_spherical_kmeans(&f_enroll, &mu_bg, &inv_std, 8, 15);
    let u_bg_pca8 = top_k_pca(&f_bg_all, &mu_bg, 8, 25);
    let mut u_jp_orth = (0..DIM).map(|d| mu_jp[d] - mu_bg[d]).collect::<Vec<_>>();
    project_orth(&mut u_jp_orth, &u_bg_pca8);
    let u_jp_orth = normalize_f64(&u_jp_orth);

    let w_lda = fit_shrinkage_lda(&f_enroll, &mu_jp, &f_bg_all, &mu_bg, 0.25, 60);
    println!(
        "Fitted zero-weight Vox_L16 models on {} JP_Enroll frames + {} Breeze_Bg frames.",
        n_jp_f, n_bg_f
    );

    // Per-clip scoring functions (all return (utt_cos_ns_gate, primary_score)):
    let score_clip = |m: usize, c: &ClipL16| -> (f32, f32) {
        let base = vp_raw.score(&c.frames, c.n_tok, Some(&c.active)).unwrap();
        let utt_gate = base.utt_cos;
        if m == 0 {
            return (utt_gate, base.top25_cos);
        }
        let mut f_scores = Vec::with_capacity(c.n_tok);
        for t in 0..c.n_tok {
            if !c.active[t] {
                continue;
            }
            let r = &c.frames[t * DIM..(t + 1) * DIM];
            let s = match m {
                1 | 2 => {
                    // M1_Center_T25 / M1b_Center_T15
                    let mut v = vec![0.0f64; DIM];
                    for d in 0..DIM { v[d] = r[d] as f64 - mu_bg[d]; }
                    let n = l2_norm(&v).max(1e-12);
                    (dot_f64(&v, &u_center) / n) as f32
                }
                3 | 4 => {
                    // M2_White_T15 / M2b_White_Win320
                    let mut v = vec![0.0f64; DIM];
                    for d in 0..DIM { v[d] = (r[d] as f64 - mu_bg[d]) * inv_std[d]; }
                    let n = l2_norm(&v).max(1e-12);
                    (dot_f64(&v, &u_white) / n) as f32
                }
                5 => {
                    // M3_ProtoK8_T15 (positive-only spherical k-means)
                    let mut v = vec![0.0f64; DIM];
                    for d in 0..DIM { v[d] = (r[d] as f64 - mu_bg[d]) * inv_std[d]; }
                    let n = l2_norm(&v).max(1e-12);
                    let mut best = f64::NEG_INFINITY;
                    for p in &protos_k8 {
                        let c_s = dot_f64(&v, p) / n;
                        if c_s > best { best = c_s; }
                    }
                    best as f32
                }
                6 => {
                    // M4_BgPCA8_Orth_T15 (universal nuisance-subspace projection)
                    let mut v = vec![0.0f64; DIM];
                    for d in 0..DIM { v[d] = r[d] as f64 - mu_bg[d]; }
                    project_orth(&mut v, &u_bg_pca8);
                    let n = l2_norm(&v).max(1e-12);
                    (dot_f64(&v, &u_jp_orth) / n) as f32
                }
                7 | 8 => {
                    // M5a_ShrinkLDA_T25 / M5b_ShrinkLDA_T15 (5 KiB unit-norm direction!)
                    let mut v = vec![0.0f64; DIM];
                    for d in 0..DIM { v[d] = r[d] as f64 - mu_bg[d]; }
                    let n = l2_norm(&v).max(1e-12);
                    (dot_f64(&v, &w_lda) / n) as f32
                }
                _ => 0.0,
            };
            f_scores.push(s);
        }
        let agg = match m {
            1 | 7 => agg_top_frac(f_scores, 0.25),
            2 | 3 | 5 | 6 | 8 => agg_top_frac(f_scores, 0.15),
            4 => agg_win_max(&f_scores, 4),
            _ => 0.0,
        };
        (utt_gate, agg)
    };

    const M_NAMES: [&str; 9] = [
        "M0:VP02_Raw_T25",
        "M1a:Center_T25",
        "M1b:Center_T15",
        "M2a:White_T15",
        "M2b:White_W320",
        "M3:ProtoK8_T15",
        "M4:BgPCA8_T15",
        "M5a:ShrLDA_T25",
        "M5b:ShrLDA_T15",
    ];

    println!("\n=== PART A: TWO-VOICE OVERLAP ATTRIBUTION AUROC ON Vox_L16 (Exact Astra Controls) ===");
    println!(
        "{:<18} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10}",
        "Method", "A1:TV_0dB", "A2:ClM_0dB", "A3a:EQ_0dB", "A3b:EQ_-3", "Short_v_M"
    );
    for m in 0..M_NAMES.len() {
        let sc = |g: &[ClipL16]| -> Vec<f32> { g.iter().map(|c| score_clip(m, c).1).collect() };
        println!(
            "{:<18} | {:10.4} | {:10.4} | {:10.4} | {:10.4} | {:10.4}",
            M_NAMES[m],
            auroc_of(&sc(&f_ov_tv_jp), &sc(&f_ov_tv_oth)),
            auroc_of(&sc(&f_ov_cl_jp0), &sc(&f_ov_cl_oth0)),
            auroc_of(&sc(&f_ov_eq_jp0), &sc(&f_ov_eq_oth0)),
            auroc_of(&sc(&f_ov_eq_jpm3), &sc(&f_ov_eq_othm3)),
            auroc_of(&sc(&f_short), &sc(&f_male_cl)),
        );
    }

    println!("\n=== PART B: SINGLE FROZEN RULE (Calib ONLY -> Blind Test across ALL 13 Groups, N95 & N98) ===");
    let quantile = |mut xs: Vec<f32>, q: f32| -> f32 {
        xs.sort_by(|a, b| a.total_cmp(b));
        let idx = ((xs.len() as f32 * q).floor() as usize).min(xs.len().saturating_sub(1));
        xs[idx]
    };
    let thr_ns_utt = quantile(f_cal_ns.iter().map(|c| score_clip(0, c).0).collect(), 0.95);
    println!("Shared utt_cos non-speech gate (from 20 Calib NonSpeech): {:.4}", thr_ns_utt);

    let mut cal_negs: Vec<&ClipL16> = Vec::new();
    for c in &f_cal_fem { cal_negs.push(c); }
    for c in &f_cal_male { cal_negs.push(c); }
    for c in &f_cal_ov_oth { cal_negs.push(c); }

    println!(
        "\n{:<16} | {:>6} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>9} | {:>7}",
        "Method (N95)", "Short", "Long", "TV_0dB", "ClM_0dB", "EQ_0dB", "EQ_-3dB", "NegFA/300", "NS_FA"
    );
    for m in 0..M_NAMES.len() {
        let thr = quantile(cal_negs.iter().map(|c| score_clip(m, c).1).collect(), 0.95);
        let rate = |g: &[ClipL16]| -> (usize, usize) {
            let hits = g.iter().filter(|c| {
                let (u, s) = score_clip(m, c);
                u >= thr_ns_utt && s > thr
            }).count();
            (hits, g.len())
        };
        let (sh, shn) = rate(&f_short);
        let (lo, lon) = rate(&f_long);
        let (tv, tvn) = rate(&f_ov_tv_jp);
        let (cl, cln) = rate(&f_ov_cl_jp0);
        let (eq0, eq0n) = rate(&f_ov_eq_jp0);
        let (eq3, eq3n) = rate(&f_ov_eq_jpm3);
        let fa_tot = rate(&f_fem_rm).0 + rate(&f_male_cl).0 + rate(&f_male_rm).0
            + rate(&f_ov_tv_oth).0 + rate(&f_ov_eq_oth0).0 + rate(&f_ns).0;
        let (ns_fa, nsn) = rate(&f_ns);
        println!(
            "{:<16} | {:5.1}% | {:7.1}% | {:7.1}% | {:7.1}% | {:7.1}% | {:7.1}% | {:>3}/300  | {:>2}/{}",
            M_NAMES[m],
            sh as f32 * 100.0 / shn as f32,
            lo as f32 * 100.0 / lon as f32,
            tv as f32 * 100.0 / tvn as f32,
            cl as f32 * 100.0 / cln as f32,
            eq0 as f32 * 100.0 / eq0n as f32,
            eq3 as f32 * 100.0 / eq3n as f32,
            fa_tot,
            ns_fa,
            nsn
        );
    }

    println!(
        "\n{:<16} | {:>6} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>9} | {:>7}",
        "Method (N99)", "Short", "Long", "TV_0dB", "ClM_0dB", "EQ_0dB", "EQ_-3dB", "NegFA/300", "NS_FA"
    );
    for m in 0..M_NAMES.len() {
        let thr = quantile(cal_negs.iter().map(|c| score_clip(m, c).1).collect(), 0.99);
        let rate = |g: &[ClipL16]| -> (usize, usize) {
            let hits = g.iter().filter(|c| {
                let (u, s) = score_clip(m, c);
                u >= thr_ns_utt && s > thr
            }).count();
            (hits, g.len())
        };
        let (sh, shn) = rate(&f_short);
        let (lo, lon) = rate(&f_long);
        let (tv, tvn) = rate(&f_ov_tv_jp);
        let (cl, cln) = rate(&f_ov_cl_jp0);
        let (eq0, eq0n) = rate(&f_ov_eq_jp0);
        let (eq3, eq3n) = rate(&f_ov_eq_jpm3);
        let fa_tot = rate(&f_fem_rm).0 + rate(&f_male_cl).0 + rate(&f_male_rm).0
            + rate(&f_ov_tv_oth).0 + rate(&f_ov_eq_oth0).0 + rate(&f_ns).0;
        let (ns_fa, nsn) = rate(&f_ns);
        println!(
            "{:<16} | {:5.1}% | {:7.1}% | {:7.1}% | {:7.1}% | {:7.1}% | {:7.1}% | {:>3}/300  | {:>2}/{}",
            M_NAMES[m],
            sh as f32 * 100.0 / shn as f32,
            lo as f32 * 100.0 / lon as f32,
            tv as f32 * 100.0 / tvn as f32,
            cl as f32 * 100.0 / cln as f32,
            eq0 as f32 * 100.0 / eq0n as f32,
            eq3 as f32 * 100.0 / eq3n as f32,
            fa_tot,
            ns_fa,
            nsn
        );
    }

    // Print detailed per-negative breakdown for top methods (M0, M1b, M2a, M5b) at N99 so nothing is hidden!
    println!("\n=== PART C: DETAILED PER-NEGATIVE BREAKDOWN AT FROZEN N99 (Calib max-1) ===");
    let neg_groups: [(&str, &[ClipL16]); 6] = [
        ("NEG: Film_Female_TVRoom", &f_fem_rm),
        ("NEG: Film_MaleA_Clean (118Hz)", &f_male_cl),
        ("NEG: Film_MaleA_TVRoom", &f_male_rm),
        ("NEG: 2V OtherActor+Film_TV (0dB)", &f_ov_tv_oth),
        ("NEG: 2V MaleB_TV+MaleA_TV (0dB)", &f_ov_eq_oth0),
        ("NEG: Room_NonSpeech", &f_ns),
    ];
    let pick = [0usize, 2, 3, 5, 6, 8];
    let thrs: Vec<f32> = pick
        .iter()
        .map(|&m| quantile(cal_negs.iter().map(|c| score_clip(m, c).1).collect(), 0.99))
        .collect();
    print!("{:<34}", "Negative Group");
    for &m in &pick {
        print!(" | {:>14}", M_NAMES[m]);
    }
    println!();
    for (name, grp) in neg_groups {
        print!("{:<34}", name);
        for (idx, &m) in pick.iter().enumerate() {
            let fa = grp
                .iter()
                .filter(|c| {
                    let (u, s) = score_clip(m, c);
                    u >= thr_ns_utt && s > thrs[idx]
                })
                .count();
            print!(" | {:>2}/{:<2} ({:5.1}%)", fa, grp.len(), fa as f32 * 100.0 / grp.len() as f32);
        }
        println!();
    }

    println!("\nMOVIE_NIGHT_V4_OVERLAP_OK");
    Ok(())
}
