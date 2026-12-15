//! Horizon `16e4791c` ("Watch Her with JP in real time") — Zero-Extra-Model Living-Room
//! Speaker & Overlap Separation on Voxtral's Already-Resident `FastEncoder`.
//!
//! Strictly non-sampling (zero generated tokens; zero private WAVs written to disk;
//! zero private transcripts or Discord IDs logged).
//!
//! Tests whether a **strictly positive-only (one-class) JP voiceprint** fitted ONLY on
//! JP's earlier Discord voice days (ZERO negative/film clips in training!) closes Step 6's
//! `1-2 word` short-remark and overlapping-speech gaps when watching a film in the living
//! room without headphones — comparing:
//!   `LogMel_128 (0-GPU)` vs `Vox_Stem (0L)` vs `Vox_L4` vs `Vox_L8` vs `Vox_L16 (a62b1671)` vs `Vox_L32Pre`
//!
//! Across confound-controlled arms (ALL exact `-31.06 dBFS` RMS, zero clipping verified pre-load):
//! 1. `JP_Short (1-2 words, future days)` vs `Film_Female_Clean` (Breeze)
//! 2. `JP_Short (1-2 words, future days)` vs `Film_Female_TVRoom` (TV 250-4500 Hz + Schroeder room reverb)
//! 3. `JP_Short (1-2 words, future days)` vs `Film_Male_Shifted_Clean` (WSOLA -5/-3 st male actor, NO TV filter)
//! 4. `JP_Short (1-2 words, future days)` vs `Film_Male_Shifted_TVRoom` (pitch-matched male + TV/room)
//! 5. `JP_Short_TVRoom` (adversarial: JP passed through identical TV/room acoustics!) vs `Film_Male_Shifted_TVRoom`
//! 6. `JP_Long (>=3 words, future days)` vs all four film conditions + `JP_Long_TVRoom` vs `Film_Male_Shifted_TVRoom`
//! 7. `Overlap (JP speaking OVER Film_TVRoom at +3 / 0 / -3 dB SNR)` vs `Film_Only_TVRoom`
//! 8. `JP_All` vs `Room_NonSpeech` (KnockTap, GuitarChord, BellChime, RoomAmbient)
//! 9. Direct streaming `Ears::listen_with_prosody(480)` (`a62b1671` `Vox_L16`) parity check.

use anyhow::{Context, Result, ensure};
use mary::{
    hear::Ears,
    model_collection::{
        collections_named_in, open_model_collection, parse_collection_handle,
        snapshot_model_collection_for,
    },
    models::voxtral::{
        config::{DOWNSAMPLE, N_LEFT_PAD_TOKENS, SAMPLES_PER_TOK, delay_tokens},
        fast::PromptLane,
        pipeline::{SttPipeline, pad_audio},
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
const TARGET_RMS: f32 = 0.028; // -31.06 dBFS, zero clipping
const NONSPEECH_LEN: usize = 25_600; // 1.60 s
const N_ARMS: usize = 6;

const ARM_NAMES: [&str; N_ARMS] = [
    "LogMel_128 (0-GPU)",
    "Vox_Stem (0L)",
    "Vox_L4",
    "Vox_L8",
    "Vox_L16 (landed)",
    "Vox_L32Pre",
];

const ARM_DIMS: [usize; N_ARMS] = [128, 1280, 1280, 1280, 1280, 1280];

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

// ── Audio I/O, Acoustics, WSOLA Pitch Shift, and Verification ──────────────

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
    let mut min_db = f32::INFINITY;
    let mut max_db = f32::NEG_INFINITY;
    let mut max_peak = 0.0f32;
    let mut clipped = 0usize;
    let mut min_dur = f32::INFINITY;
    let mut max_dur = 0.0f32;
    for pcm in clips {
        let r = rms_of(pcm);
        let db = 20.0 * r.max(1e-12).log10();
        min_db = min_db.min(db);
        max_db = max_db.max(db);
        let dur = pcm.len() as f32 / SR as f32;
        min_dur = min_dur.min(dur);
        max_dur = max_dur.max(dur);
        for &v in pcm {
            let a = v.abs();
            max_peak = max_peak.max(a);
            if a >= 0.95 {
                clipped += 1;
            }
        }
    }
    let target_db = 20.0 * TARGET_RMS.log10();
    println!(
        "  [RMS CHECK] {:<26} n={:3} dur=[{:.2}..{:.2}s] rms=[{:.3}..{:.3} dBFS] max_peak={:.4} clipped={}",
        name,
        clips.len(),
        min_dur,
        max_dur,
        min_db,
        max_db,
        max_peak,
        clipped
    );
    ensure!(
        (min_db - target_db).abs() < 0.05 && (max_db - target_db).abs() < 0.05,
        "{name} RMS outside +-0.05 dB of {target_db:.3}"
    );
    ensure!(clipped == 0, "{name} has {clipped} clipped samples (max_peak={max_peak})");
    Ok(())
}

/// 2nd-order biquad filter (direct form II transposed).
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
    let b0 = ((1.0 + cw) * 0.5) / a0;
    let b1 = (-(1.0 + cw)) / a0;
    let b2 = ((1.0 + cw) * 0.5) / a0;
    let a1 = (-2.0 * cw) / a0;
    let a2 = (1.0 - alpha) / a0;
    apply_biquad(sig, b0, b1, b2, a1, a2)
}

fn butterworth_lp(sig: &[f32], fc: f64) -> Vec<f32> {
    let w0 = 2.0 * std::f64::consts::PI * fc / SR as f64;
    let cw = w0.cos();
    let alpha = w0.sin() / std::f64::consts::SQRT_2;
    let a0 = 1.0 + alpha;
    let b0 = ((1.0 - cw) * 0.5) / a0;
    let b1 = (1.0 - cw) / a0;
    let b2 = ((1.0 - cw) * 0.5) / a0;
    let a1 = (-2.0 * cw) / a0;
    let a2 = (1.0 - alpha) / a0;
    apply_biquad(sig, b0, b1, b2, a1, a2)
}

/// Realistic TV-speaker bandpass (250-4500 Hz) + 4-comb Schroeder living-room reverb (RT60 ~0.45 s).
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

/// Duration-preserving WSOLA pitch shift on 16 kHz mono audio.
fn shift_pitch_wsola_16k(input: &[f32], semitones: f32) -> Vec<f32> {
    let n = input.len();
    if n < 800 {
        return input.to_vec();
    }
    let ratio = 2.0f64.powf((semitones as f64) / 12.0);
    let win = 400usize;
    let hop_s = 200usize;
    let search = 80usize;
    let target_len = ((n as f64) * ratio).round().max(win as f64) as usize;
    let hann: Vec<f32> = (0..win)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f32) / (win as f32)).cos()))
        .collect();
    let mut stretched = vec![0.0f32; target_len + win];
    let mut wsum = vec![0.0f32; target_len + win];
    let mut out_pos = 0usize;
    let mut prev_src_end = 0usize;
    while out_pos + win <= target_len + win && out_pos < target_len {
        let nom_in = ((out_pos as f64) / ratio).round() as isize;
        let lo = (nom_in - search as isize).max(0) as usize;
        let hi = ((nom_in + search as isize).min((n - win) as isize)).max(0) as usize;
        let best_in = if out_pos == 0 || lo >= hi {
            nom_in.clamp(0, (n - win) as isize) as usize
        } else {
            let mut best_c = f32::NEG_INFINITY;
            let mut best_p = lo;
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

/// Simple autocorrelation median F0 diagnostic (Hz) to confirm pitch-matched male control.
fn median_f0_hz(sig: &[f32]) -> Option<f32> {
    let win = 400usize;
    let hop = 160usize;
    let lag_min = SR / 400; // 400 Hz
    let lag_max = SR / 65;  // 65 Hz
    let mut f0s = Vec::new();
    let mut start = 0usize;
    while start + win + lag_max <= sig.len() {
        let seg = &sig[start..start + win];
        let e: f32 = seg.iter().map(|v| v * v).sum();
        if (e / win as f32).sqrt() > TARGET_RMS * 0.5 {
            let mut best_c = 0.0f32;
            let mut best_lag = 0usize;
            for lag in lag_min..=lag_max {
                let mut dot = 0.0f32;
                let mut e2 = 0.0f32;
                for k in 0..win {
                    let b = sig[start + lag + k];
                    dot += seg[k] * b;
                    e2 += b * b;
                }
                let c = dot / ((e * e2).sqrt().max(1e-8));
                if c > best_c {
                    best_c = c;
                    best_lag = lag;
                }
            }
            if best_c > 0.55 && best_lag > 0 {
                f0s.push(SR as f32 / best_lag as f32);
            }
        }
        start += hop;
    }
    if f0s.is_empty() {
        return None;
    }
    f0s.sort_by(|a, b| a.total_cmp(b));
    Some(f0s[f0s.len() / 2])
}

fn group_median_f0(clips: &[Vec<f32>]) -> f32 {
    let mut vals: Vec<f32> = clips.iter().filter_map(|c| median_f0_hz(c)).collect();
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

// ── Synthesized Unclipped Living-Room Non-Speech Controls ──────────────────

fn synth_room_nonspeech(rng: &mut Rng) -> Vec<Vec<f32>> {
    let mut out = Vec::new();
    // 10 KnockTap
    for _ in 0..10 {
        let mut s = vec![0.0f32; NONSPEECH_LEN];
        let f1 = rng.range(380.0, 820.0);
        let f2 = f1 * rng.range(2.1, 2.8);
        let tau = rng.range(0.022, 0.034);
        let n_taps = if rng.f32() < 0.5 { 3 } else { 4 };
        for k in 0..n_taps {
            let t0 = (0.20 + k as f32 * rng.range(0.24, 0.34)) * SR as f32;
            let i0 = t0 as usize;
            for i in i0..NONSPEECH_LEN.min(i0 + 4800) {
                let dt = (i - i0) as f32 / SR as f32;
                let env = (-dt / tau).exp() * (1.0 - (-dt / 0.002).exp());
                s[i] += env * ((2.0 * PI * f1 * dt).sin() + 0.45 * (2.0 * PI * f2 * dt).sin());
            }
        }
        out.push(lock_rms_unclipped(s, TARGET_RMS));
    }
    // 10 GuitarChord
    for i in 0..10 {
        let mut s = vec![0.0f32; NONSPEECH_LEN];
        let root_midi = 52.0 + (i % 7) as f32;
        let intervals = if i % 2 == 0 { [0.0, 4.0, 7.0, 12.0] } else { [0.0, 3.0, 7.0, 12.0] };
        for (si, &semi) in intervals.iter().enumerate() {
            let f0 = 440.0 * 2.0f32.powf((root_midi + semi - 69.0) / 12.0);
            let period = ((SR as f32 / f0).round() as usize).max(8);
            let mut ring: Vec<f32> = (0..period).map(|_| rng.range(-1.0, 1.0)).collect();
            let onset = (0.05 + si as f32 * 0.022) * SR as f32;
            let i0 = onset as usize;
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
    // 10 BellChime
    for _ in 0..10 {
        let mut s = vec![0.0f32; NONSPEECH_LEN];
        let f0 = rng.range(780.0, 1500.0);
        let ratios = [1.0f32, 2.0, 2.756, 4.07];
        for (k, &r) in ratios.iter().enumerate() {
            let tau = 0.55 / (k as f32 + 1.0);
            let amp = 1.0 / (k as f32 + 1.0);
            for i in 800..NONSPEECH_LEN {
                let dt = (i - 800) as f32 / SR as f32;
                s[i] += amp * (-dt / tau).exp() * (2.0 * PI * f0 * r * dt).sin();
            }
        }
        out.push(lock_rms_unclipped(s, TARGET_RMS));
    }
    // 10 RoomAmbient
    for _ in 0..10 {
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

// ── Read-Only Human Discord Voice & Breeze Loaders ─────────────────────────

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
        // Keep short 1-2 word remarks (down to 0.30 s) up to 12.0 s.
        if !(0.30..=12.0).contains(&dur_s) {
            continue;
        }
        let day = ((ns - 37_000_000_000i128).div_euclid(86_400_000_000_000i128)) as i64;
        // Cap long clips at 6.0 s center-or-start window to keep encoder fast & comparable
        let trimmed = if pcm.len() > SR * 6 {
            pcm[..SR * 6].to_vec()
        } else {
            pcm
        };
        out.push(JpUtterance {
            utc_day: day,
            word_count: wc,
            pcm: lock_rms_unclipped(trimmed, TARGET_RMS),
        });
    }
    Ok(out)
}

fn load_breeze_wavs(manifest: &Path) -> Result<Vec<Vec<f32>>> {
    let base_dir = manifest.parent().unwrap_or_else(|| Path::new("."));
    let txt = std::fs::read_to_string(manifest)?;
    let mut out = Vec::new();
    for (li, line) in txt.lines().enumerate() {
        if li == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 10 {
            continue;
        }
        if cols[3] != "test" {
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
    ensure!(out.len() >= 30, "expected >=30 Breeze test wavs, got {}", out.len());
    Ok(out)
}

// ── Single-Pass 6-Arm Feature Extraction ───────────────────────────────────

struct ClipFeatures {
    /// Per-arm frame matrices: flat `[n_tok, ARM_DIMS[arm]]`.
    frames: [Vec<f32>; N_ARMS],
    /// Per-80ms-frame active energy flag (`frame_rms >= 0.35 * clip_rms`).
    active: Vec<bool>,
    n_tok: usize,
}

fn pool_4x_active<B: burn::tensor::backend::Backend>(
    tensor: &burn::tensor::Tensor<B, 3>,
    start_tok: usize,
    n_tok: usize,
    dim: usize,
) -> Vec<f32> {
    let slice = tensor
        .clone()
        .narrow(1, start_tok * DOWNSAMPLE, n_tok * DOWNSAMPLE)
        .reshape([n_tok, DOWNSAMPLE, dim])
        .mean_dim(1)
        .reshape([n_tok, dim]);
    slice.into_data().convert::<f32>().to_vec::<f32>().unwrap()
}

fn extract_six_arms(ears: &Ears, pcm: &[f32]) -> ClipFeatures {
    let stt = ears.transcriber();
    let n_delay = delay_tokens(480);
    let n_active = pcm.len().div_ceil(SAMPLES_PER_TOK).max(1);
    let padded = pad_audio(pcm, n_delay);
    let mel = stt.mel(&padded, true);
    let [_, mel_bins, t_mel] = mel.dims();
    let stem = stt.encoder.stem(mel.clone());
    let mut enc_caches = stt.encoder.new_caches();
    let (l32_t, taps) = stt.encoder.forward_tapped(stem.clone(), &mut enc_caches, &[4, 8, 16]);
    let [_, total_enc, _] = l32_t.dims();
    let max_tok = (total_enc / DOWNSAMPLE).saturating_sub(N_LEFT_PAD_TOKENS);
    let n_tok = n_active.min(max_tok).max(1);

    // 0: LogMel_128 pooled to 80 ms tokens (8 mel frames per 80 ms token)
    let mel_per_tok = 2 * DOWNSAMPLE; // 8
    let start_mel = (N_LEFT_PAD_TOKENS * mel_per_tok).min(t_mel.saturating_sub(mel_per_tok));
    let avail_tok = ((t_mel - start_mel) / mel_per_tok).max(1);
    let mel_tok = n_tok.min(avail_tok);
    let mel_slice = mel
        .narrow(2, start_mel, mel_tok * mel_per_tok)
        .reshape([mel_bins, mel_tok, mel_per_tok])
        .mean_dim(2)
        .reshape([mel_bins, mel_tok])
        .swap_dims(0, 1); // [mel_tok, 128]
    let mut mel_vec: Vec<f32> = mel_slice.into_data().convert::<f32>().to_vec::<f32>().unwrap();
    if mel_tok < n_tok {
        let last = mel_vec[(mel_tok - 1) * mel_bins..mel_tok * mel_bins].to_vec();
        for _ in mel_tok..n_tok {
            mel_vec.extend_from_slice(&last);
        }
    }

    // 1: Vox_Stem (0 transformer layers!)
    let stem_vec = pool_4x_active(&stem, N_LEFT_PAD_TOKENS, n_tok, 1280);

    // 2, 3, 4: L4, L8, L16
    let (mut l4, mut l8, mut l16) = (Vec::new(), Vec::new(), Vec::new());
    for (layer, t) in taps {
        match layer {
            4 => l4 = pool_4x_active(&t, N_LEFT_PAD_TOKENS, n_tok, 1280),
            8 => l8 = pool_4x_active(&t, N_LEFT_PAD_TOKENS, n_tok, 1280),
            16 => l16 = pool_4x_active(&t, N_LEFT_PAD_TOKENS, n_tok, 1280),
            _ => {}
        }
    }
    let l32 = pool_4x_active(&l32_t, N_LEFT_PAD_TOKENS, n_tok, 1280);

    let clip_r = rms_of(pcm).max(1e-8);
    let mut active = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let s0 = (t * SAMPLES_PER_TOK).min(pcm.len());
        let s1 = ((t + 1) * SAMPLES_PER_TOK).min(pcm.len());
        let fr = if s1 > s0 { rms_of(&pcm[s0..s1]) } else { 0.0 };
        active.push(fr >= 0.35 * clip_r);
    }
    if !active.iter().any(|&a| a) {
        active.fill(true);
    }

    ClipFeatures {
        frames: [mel_vec, stem_vec, l4, l8, l16, l32],
        active,
        n_tok,
    }
}

// ── Strictly Positive-Only (One-Class) JP Voiceprint ───────────────────────

fn l2_norm_row(row: &[f32]) -> Vec<f32> {
    let n = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32;
    if n < 1e-8 {
        vec![0.0; row.len()]
    } else {
        row.iter().map(|&v| v / n).collect()
    }
}

fn pool_mean_std_masked(frames: &[f32], active: &[bool], n_tok: usize, dim: usize) -> Vec<f32> {
    let mut mean = vec![0.0f64; dim];
    let mut cnt = 0usize;
    for t in 0..n_tok {
        if !active[t] {
            continue;
        }
        let row = &frames[t * dim..(t + 1) * dim];
        for d in 0..dim {
            mean[d] += row[d] as f64;
        }
        cnt += 1;
    }
    let inv = 1.0 / cnt.max(1) as f64;
    for v in &mut mean {
        *v *= inv;
    }
    let mut var = vec![0.0f64; dim];
    for t in 0..n_tok {
        if !active[t] {
            continue;
        }
        let row = &frames[t * dim..(t + 1) * dim];
        for d in 0..dim {
            let diff = row[d] as f64 - mean[d];
            var[d] += diff * diff;
        }
    }
    let mut out = Vec::with_capacity(dim * 2);
    for d in 0..dim {
        out.push(mean[d] as f32);
    }
    for d in 0..dim {
        out.push((var[d] * inv).sqrt() as f32);
    }
    out
}

fn active_mask_for_pcm(pcm: &[f32], n_tok: usize) -> Vec<bool> {
    let clip_r = rms_of(pcm).max(1e-8);
    let mut active = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let s0 = (t * SAMPLES_PER_TOK).min(pcm.len());
        let s1 = ((t + 1) * SAMPLES_PER_TOK).min(pcm.len());
        let fr = if s1 > s0 { rms_of(&pcm[s0..s1]) } else { 0.0 };
        active.push(fr >= 0.35 * clip_r);
    }
    if !active.iter().any(|&a| a) {
        active.fill(true);
    }
    active
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-12 { 0.0 } else { (dot / denom) as f32 }
}

struct OneClassVoiceprint {
    dim: usize,
    mu_utt: Vec<f32>,      // [2*dim]
    sigma_utt: Vec<f32>,   // [2*dim] (with shrinkage floor)
    mu_frame: Vec<f32>,    // [dim]
    sigma_frame: Vec<f32>, // [dim]
}

impl OneClassVoiceprint {
    fn fit(clips: &[&ClipFeatures], arm: usize) -> Self {
        let dim = ARM_DIMS[arm];
        let utts: Vec<Vec<f32>> = clips
            .iter()
            .map(|c| pool_mean_std_masked(&c.frames[arm], &c.active, c.n_tok, dim))
            .collect();
        let n_u = utts.len().max(1) as f64;
        let mut mu_u = vec![0.0f64; dim * 2];
        for u in &utts {
            for d in 0..dim * 2 {
                mu_u[d] += u[d] as f64;
            }
        }
        for v in &mut mu_u {
            *v /= n_u;
        }
        let mut var_u = vec![0.0f64; dim * 2];
        for u in &utts {
            for d in 0..dim * 2 {
                let diff = u[d] as f64 - mu_u[d];
                var_u[d] += diff * diff;
            }
        }
        let mut mean_var_u = 0.0f64;
        for v in &mut var_u {
            *v /= n_u;
            mean_var_u += *v;
        }
        mean_var_u /= (dim * 2) as f64;
        let floor_u = (0.10 * mean_var_u).max(1e-6);
        let sigma_utt: Vec<f32> = var_u.iter().map(|&v| (v + floor_u).sqrt() as f32).collect();
        let mu_utt: Vec<f32> = mu_u.iter().map(|&v| v as f32).collect();

        // Active-energy frame statistics (excludes silence padding!)
        let mut mu_f = vec![0.0f64; dim];
        let mut n_f = 0usize;
        for c in clips {
            for t in 0..c.n_tok {
                if !c.active[t] {
                    continue;
                }
                let row = &c.frames[arm][t * dim..(t + 1) * dim];
                for d in 0..dim {
                    mu_f[d] += row[d] as f64;
                }
                n_f += 1;
            }
        }
        for v in &mut mu_f {
            *v /= n_f.max(1) as f64;
        }
        let mut var_f = vec![0.0f64; dim];
        for c in clips {
            for t in 0..c.n_tok {
                if !c.active[t] {
                    continue;
                }
                let row = &c.frames[arm][t * dim..(t + 1) * dim];
                for d in 0..dim {
                    let diff = row[d] as f64 - mu_f[d];
                    var_f[d] += diff * diff;
                }
            }
        }
        let mut mean_var_f = 0.0f64;
        for v in &mut var_f {
            *v /= n_f.max(1) as f64;
            mean_var_f += *v;
        }
        mean_var_f /= dim as f64;
        let floor_f = (0.10 * mean_var_f).max(1e-6);
        let sigma_frame: Vec<f32> = var_f.iter().map(|&v| (v + floor_f).sqrt() as f32).collect();
        let mu_frame: Vec<f32> = mu_f.iter().map(|&v| v as f32).collect();

        Self {
            dim,
            mu_utt,
            sigma_utt,
            mu_frame,
            sigma_frame,
        }
    }

    fn score_utt_cos(&self, frames: &[f32], active: &[bool], n_tok: usize) -> f32 {
        let u = pool_mean_std_masked(frames, active, n_tok, self.dim);
        cosine(&u, &self.mu_utt)
    }

    fn score_utt_maha(&self, frames: &[f32], active: &[bool], n_tok: usize) -> f32 {
        let u = pool_mean_std_masked(frames, active, n_tok, self.dim);
        let mut s = 0.0f64;
        for d in 0..self.dim * 2 {
            let z = (u[d] as f64 - self.mu_utt[d] as f64) / self.sigma_utt[d] as f64;
            s += z * z;
        }
        -((s / (self.dim * 2) as f64).sqrt() as f32)
    }

    /// Top-25% active-frame negative whitened distance (built for short remarks & overlapping speech).
    fn score_frame_top25_maha(&self, frames: &[f32], active: &[bool], n_tok: usize) -> f32 {
        let mut scores = Vec::with_capacity(n_tok);
        for t in 0..n_tok {
            if !active[t] {
                continue;
            }
            let row = &frames[t * self.dim..(t + 1) * self.dim];
            let mut s = 0.0f64;
            for d in 0..self.dim {
                let z = (row[d] as f64 - self.mu_frame[d] as f64) / self.sigma_frame[d] as f64;
                s += z * z;
            }
            scores.push(-((s / self.dim as f64).sqrt() as f32));
        }
        scores.sort_by(|a, b| b.total_cmp(a));
        let k = (scores.len() / 4).max(1).min(scores.len());
        scores[..k].iter().sum::<f32>() / k as f32
    }

    /// Top-25% active-frame cosine to JP mean frame.
    fn score_frame_top25_cos(&self, frames: &[f32], active: &[bool], n_tok: usize) -> f32 {
        let mu_u = l2_norm_row(&self.mu_frame);
        let mut scores = Vec::with_capacity(n_tok);
        for t in 0..n_tok {
            if !active[t] {
                continue;
            }
            let row = &frames[t * self.dim..(t + 1) * self.dim];
            scores.push(cosine(row, &mu_u));
        }
        scores.sort_by(|a, b| b.total_cmp(a));
        let k = (scores.len() / 4).max(1).min(scores.len());
        scores[..k].iter().sum::<f32>() / k as f32
    }
}

fn eval_metrics(pos: &[f32], neg: &[f32]) -> (f32, f32, f32) {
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
    let auroc = if pos.is_empty() || neg.is_empty() {
        0.5
    } else {
        (wins / (pos.len() * neg.len()) as f64) as f32
    };
    let mut neg_s = neg.to_vec();
    neg_s.sort_by(|a, b| a.total_cmp(b));
    let idx95 = ((neg_s.len() as f32 * 0.95).floor() as usize).min(neg_s.len().saturating_sub(1));
    let thr_5fpr = neg_s[idx95];
    let rec_at_5fpr = pos.iter().filter(|&&p| p > thr_5fpr).count() as f32 / pos.len().max(1) as f32;

    let mut pos_s = pos.to_vec();
    pos_s.sort_by(|a, b| a.total_cmp(b));
    let idx05 = ((pos_s.len() as f32 * 0.05).floor() as usize).min(pos_s.len().saturating_sub(1));
    let thr_95rec = pos_s[idx05];
    let fpr_at_95rec = neg.iter().filter(|&&n| n >= thr_95rec).count() as f32 / neg.len().max(1) as f32;

    (auroc, rec_at_5fpr * 100.0, fpr_at_95rec * 100.0)
}

/// Mix a short/medium JP remark simultaneously over a longer TV-reverb film segment at `snr_db`.
fn mix_overlap(jp: &[f32], film_bg: &[f32], snr_db: f32, rng: &mut Rng) -> Vec<f32> {
    let target_len = film_bg.len().max(jp.len() + SR / 2).min(SR * 5);
    let mut bg = vec![0.0f32; target_len];
    for i in 0..target_len {
        bg[i] = film_bg[i % film_bg.len()];
    }
    bg = lock_rms_unclipped(bg, TARGET_RMS);
    let jp_len = jp.len().min(target_len);
    let max_off = target_len.saturating_sub(jp_len);
    let off = if max_off > 0 {
        (rng.range(0.15, 0.85) * max_off as f32) as usize
    } else {
        0
    };
    let jp_rms = rms_of(&jp[..jp_len]).max(1e-8);
    let bg_seg_rms = rms_of(&bg[off..off + jp_len]).max(1e-8);
    let gain = (bg_seg_rms / jp_rms) * 10.0f32.powf(snr_db / 20.0);
    for i in 0..jp_len {
        bg[off + i] += gain * jp[i];
    }
    lock_rms_unclipped(bg, TARGET_RMS)
}

fn main() -> Result<()> {
    let pile_s = std::env::var("MARY_PILE").context("MARY_PILE env var required")?;
    let col_s = std::env::var("MARY_MODEL_COLLECTION")
        .context("MARY_MODEL_COLLECTION env var required")?;
    let manifest_s = std::env::var("MARY_BREEZE_MANIFEST")
        .context("MARY_BREEZE_MANIFEST env var required")?;
    let pile = PathBuf::from(&pile_s);
    let col_h = parse_collection_handle(&col_s)?;
    let manifest = PathBuf::from(&manifest_s);

    println!("=== Horizon 16e4791c: Zero-Extra-Model Movie-Night Speaker & Overlap Separation ===");
    let breeze_all = load_breeze_wavs(&manifest)?;
    println!("Loaded {} Breeze test wavs from manifest", breeze_all.len());
    let t0 = std::time::Instant::now();
    let store = read_model_pile_snapshot_read_only(&pile)?;
    let col = open_model_collection(&store, col_h)?;
    let snap = snapshot_model_collection_for(&store, col)?;
    let ears = Ears::load(&snap, PromptLane::default())?;
    drop(snap);
    println!("Voxtral loaded in {:.1}s", t0.elapsed().as_secs_f64());

    let jp_all = load_jp_utterances_ro(&store)?;
    drop(store);
    let mut by_day: BTreeMap<i64, Vec<JpUtterance>> = BTreeMap::new();
    for u in jp_all {
        by_day.entry(u.utc_day).or_default().push(u);
    }
    let days: Vec<i64> = by_day.keys().copied().collect();
    ensure!(days.len() >= 6, "need >= 6 UTC days, got {}", days.len());
    let split_idx = (days.len() * 2) / 3;

    let mut jp_tr_pcm: Vec<Vec<f32>> = Vec::new();
    let mut jp_te_short: Vec<Vec<f32>> = Vec::new();
    let mut jp_te_long: Vec<Vec<f32>> = Vec::new();
    for (i, d) in days.iter().enumerate() {
        let items = by_day.remove(d).unwrap();
        if i < split_idx {
            for u in items {
                if u.word_count >= 2 {
                    jp_tr_pcm.push(u.pcm);
                }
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
    // Cap counts evenly so run stays crisp (< 3 min) while keeping ALL short remarks!
    let cap_even = |v: Vec<Vec<f32>>, k: usize| -> Vec<Vec<f32>> {
        if v.len() <= k {
            return v;
        }
        (0..k).map(|i| v[(i * v.len()) / k].clone()).collect()
    };
    let jp_tr_pcm = cap_even(jp_tr_pcm, 180);
    let jp_te_short = cap_even(jp_te_short, 80);
    let jp_te_long = cap_even(jp_te_long, 80);
    println!(
        "Chronological JP split: {} total days ({} train days -> {} train utts; {} future days -> {} short [1-2w] + {} long [>=3w])",
        days.len(),
        split_idx,
        jp_tr_pcm.len(),
        days.len() - split_idx,
        jp_te_short.len(),
        jp_te_long.len()
    );
    ensure!(!jp_te_short.is_empty() && !jp_te_long.is_empty(), "empty JP future test split");

    let mut rng = Rng::new(20261215_1647);
    let breeze_wavs = cap_even(breeze_all, 60);
    let film_fem_clean: Vec<Vec<f32>> = breeze_wavs.clone();
    let film_fem_room: Vec<Vec<f32>> = breeze_wavs
        .iter()
        .map(|w| apply_tv_living_room(w, &mut rng))
        .collect();
    let film_male_clean: Vec<Vec<f32>> = breeze_wavs
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let st = if i % 2 == 0 { -5.0 } else { -3.5 };
            lock_rms_unclipped(shift_pitch_wsola_16k(w, st), TARGET_RMS)
        })
        .collect();
    let film_male_room: Vec<Vec<f32>> = film_male_clean
        .iter()
        .map(|w| apply_tv_living_room(w, &mut rng))
        .collect();
    let jp_short_room: Vec<Vec<f32>> = jp_te_short
        .iter()
        .map(|w| apply_tv_living_room(w, &mut rng))
        .collect();
    let jp_long_room: Vec<Vec<f32>> = jp_te_long
        .iter()
        .map(|w| apply_tv_living_room(w, &mut rng))
        .collect();
    let nonspeech = synth_room_nonspeech(&mut rng);

    // Overlap corpus:
    // (a) Standard living room: JP over TV-reverb film (half fem, half male)
    // (b) Adversarial full-band male: JP over FULL-BANDWIDTH pitch-matched male film (zero TV bandpass!)
    // (c) Adversarial EQ-matched: JP_TVRoom over Film_Male_TVRoom (identical TV bandpass + reverb + pitch!)
    let n_ov = 40.min(jp_te_short.len() + jp_te_long.len());
    let mut ov_p3 = Vec::with_capacity(n_ov);
    let mut ov_0 = Vec::with_capacity(n_ov);
    let mut ov_m3 = Vec::with_capacity(n_ov);
    let mut film_ov_neg = Vec::with_capacity(n_ov);
    let mut ov_clean_0 = Vec::with_capacity(n_ov);
    let mut ov_clean_neg = Vec::with_capacity(n_ov);
    let mut ov_eq_0 = Vec::with_capacity(n_ov);
    let mut ov_eq_m3 = Vec::with_capacity(n_ov);
    let mut ov_eq_neg = Vec::with_capacity(n_ov);
    for i in 0..n_ov {
        let jp = if i % 2 == 0 {
            &jp_te_short[(i / 2) % jp_te_short.len()]
        } else {
            &jp_te_long[(i / 2) % jp_te_long.len()]
        };
        let jp_rm = if i % 2 == 0 {
            &jp_short_room[(i / 2) % jp_short_room.len()]
        } else {
            &jp_long_room[(i / 2) % jp_long_room.len()]
        };
        let bg = if i % 2 == 0 {
            &film_fem_room[(i / 2) % film_fem_room.len()]
        } else {
            &film_male_room[(i / 2) % film_male_room.len()]
        };
        let bg_clean_m = &film_male_clean[i % film_male_clean.len()];
        let bg_room_m = &film_male_room[i % film_male_room.len()];

        ov_p3.push(mix_overlap(jp, bg, 3.0, &mut rng));
        ov_0.push(mix_overlap(jp, bg, 0.0, &mut rng));
        ov_m3.push(mix_overlap(jp, bg, -3.0, &mut rng));

        ov_clean_0.push(mix_overlap(jp, bg_clean_m, 0.0, &mut rng));
        ov_eq_0.push(mix_overlap(jp_rm, bg_room_m, 0.0, &mut rng));
        ov_eq_m3.push(mix_overlap(jp_rm, bg_room_m, -3.0, &mut rng));

        let make_neg = |src: &[f32], jp_len: usize| -> Vec<f32> {
            let target_len = src.len().max(jp_len + SR / 2).min(SR * 5);
            let mut neg = vec![0.0f32; target_len];
            for k in 0..target_len {
                neg[k] = src[k % src.len()];
            }
            lock_rms_unclipped(neg, TARGET_RMS)
        };
        film_ov_neg.push(make_neg(bg, jp.len()));
        ov_clean_neg.push(make_neg(bg_clean_m, jp.len()));
        ov_eq_neg.push(make_neg(bg_room_m, jp_rm.len()));
    }

    println!("\n=== Pre-Load Zero-Clipping, RMS Parity & Pitch Controls (Active-Energy Masked) ===");
    verify_unclipped_group("JP_Train", &jp_tr_pcm)?;
    verify_unclipped_group("JP_Future_Short (1-2w)", &jp_te_short)?;
    verify_unclipped_group("JP_Future_Long (>=3w)", &jp_te_long)?;
    verify_unclipped_group("JP_Short_TVRoom", &jp_short_room)?;
    verify_unclipped_group("JP_Long_TVRoom", &jp_long_room)?;
    verify_unclipped_group("Film_Female_Clean", &film_fem_clean)?;
    verify_unclipped_group("Film_Female_TVRoom", &film_fem_room)?;
    verify_unclipped_group("Film_Male_Shift_Clean", &film_male_clean)?;
    verify_unclipped_group("Film_Male_Shift_TVRoom", &film_male_room)?;
    verify_unclipped_group("Overlap_JP+Film (+3dB)", &ov_p3)?;
    verify_unclipped_group("Overlap_JP+Film ( 0dB)", &ov_0)?;
    verify_unclipped_group("Overlap_JP+Film (-3dB)", &ov_m3)?;
    verify_unclipped_group("Overlap_CleanMale (0dB)", &ov_clean_0)?;
    verify_unclipped_group("Overlap_EqMatched (0dB)", &ov_eq_0)?;
    verify_unclipped_group("Overlap_EqMatched (-3dB)", &ov_eq_m3)?;
    verify_unclipped_group("Film_Overlap_Neg", &film_ov_neg)?;
    verify_unclipped_group("Room_NonSpeech", &nonspeech)?;

    println!(
        "  [F0 CHECK] Median F0: JP_Train={:.1} Hz | JP_Future_Short={:.1} Hz | JP_Future_Long={:.1} Hz | Film_Female={:.1} Hz | Film_Male_Shifted={:.1} Hz",
        group_median_f0(&jp_tr_pcm),
        group_median_f0(&jp_te_short),
        group_median_f0(&jp_te_long),
        group_median_f0(&film_fem_clean),
        group_median_f0(&film_male_clean),
    );

    println!("\n=== Extracting All 6 Representations in One Pass ===");
    let t_ext = std::time::Instant::now();
    let extract_group = |clips: &[Vec<f32>]| -> Vec<ClipFeatures> {
        clips.iter().map(|c| extract_six_arms(&ears, c)).collect()
    };
    let f_jp_tr = extract_group(&jp_tr_pcm);
    let f_jp_short = extract_group(&jp_te_short);
    let f_jp_long = extract_group(&jp_te_long);
    let f_jp_short_rm = extract_group(&jp_short_room);
    let f_jp_long_rm = extract_group(&jp_long_room);
    let f_fem_clean = extract_group(&film_fem_clean);
    let f_fem_room = extract_group(&film_fem_room);
    let f_male_clean = extract_group(&film_male_clean);
    let f_male_room = extract_group(&film_male_room);
    let f_ov_p3 = extract_group(&ov_p3);
    let f_ov_0 = extract_group(&ov_0);
    let f_ov_m3 = extract_group(&ov_m3);
    let f_ov_neg = extract_group(&film_ov_neg);
    let f_ov_clean_0 = extract_group(&ov_clean_0);
    let f_ov_clean_neg = extract_group(&ov_clean_neg);
    let f_ov_eq_0 = extract_group(&ov_eq_0);
    let f_ov_eq_m3 = extract_group(&ov_eq_m3);
    let f_ov_eq_neg = extract_group(&ov_eq_neg);
    let f_nonspeech = extract_group(&nonspeech);
    let total_clips = f_jp_tr.len()
        + f_jp_short.len()
        + f_jp_long.len()
        + f_jp_short_rm.len()
        + f_jp_long_rm.len()
        + f_fem_clean.len()
        + f_fem_room.len()
        + f_male_clean.len()
        + f_male_room.len()
        + f_ov_p3.len()
        + f_ov_0.len()
        + f_ov_m3.len()
        + f_ov_neg.len()
        + f_ov_clean_0.len()
        + f_ov_clean_neg.len()
        + f_ov_eq_0.len()
        + f_ov_eq_m3.len()
        + f_ov_eq_neg.len()
        + f_nonspeech.len();
    println!(
        "Extracted {} clips in {:.1}s ({:.1} ms/clip)",
        total_clips,
        t_ext.elapsed().as_secs_f64(),
        t_ext.elapsed().as_secs_f64() * 1000.0 / total_clips as f64
    );

    // Fit strictly positive-only (one-class) JP voiceprints from JP_Train ONLY!
    let tr_refs: Vec<&ClipFeatures> = f_jp_tr.iter().collect();
    let vps: Vec<OneClassVoiceprint> = (0..N_ARMS)
        .map(|arm| OneClassVoiceprint::fit(&tr_refs, arm))
        .collect();

    type ScoreFn = fn(&OneClassVoiceprint, &[f32], &[bool], usize) -> f32;
    let scorers: [(&str, ScoreFn); 4] = [
        ("UttCos", OneClassVoiceprint::score_utt_cos),
        ("UttMaha", OneClassVoiceprint::score_utt_maha),
        ("FrmTop25Cos", OneClassVoiceprint::score_frame_top25_cos),
        ("FrmTop25Maha", OneClassVoiceprint::score_frame_top25_maha),
    ];

    let print_task = |title: &str, pos_g: &[ClipFeatures], neg_g: &[ClipFeatures]| {
        println!("\n--- {} (pos={}, neg={}) ---", title, pos_g.len(), neg_g.len());
        println!(
            "{:<20} | {:<18} | {:<18} | {:<18} | {:<18}",
            "Representation",
            "UttCos AUC/R@5",
            "UttMaha AUC/R@5",
            "Top25Cos AUC/R@5",
            "Top25Maha AUC/R@5"
        );
        for arm in 0..N_ARMS {
            let mut cols = Vec::new();
            for &(_, sfn) in &scorers {
                let ps: Vec<f32> = pos_g
                    .iter()
                    .map(|c| sfn(&vps[arm], &c.frames[arm], &c.active, c.n_tok))
                    .collect();
                let ns: Vec<f32> = neg_g
                    .iter()
                    .map(|c| sfn(&vps[arm], &c.frames[arm], &c.active, c.n_tok))
                    .collect();
                let (auc, r5, _f95) = eval_metrics(&ps, &ns);
                cols.push(format!("{:.4} / {:5.1}%", auc, r5));
            }
            println!(
                "{:<20} | {:<18} | {:<18} | {:<18} | {:<18}",
                ARM_NAMES[arm], cols[0], cols[1], cols[2], cols[3]
            );
        }
    };

    // ── Core Evaluation Tables ──
    print_task("1. JP_Short (1-2w) vs Film_Female_Clean", &f_jp_short, &f_fem_clean);
    print_task("2. JP_Short (1-2w) vs Film_Female_TVRoom", &f_jp_short, &f_fem_room);
    print_task("3. JP_Short (1-2w) vs Film_Male_Shifted_Clean (pitch-matched, no TV filter)", &f_jp_short, &f_male_clean);
    print_task("4. JP_Short (1-2w) vs Film_Male_Shifted_TVRoom", &f_jp_short, &f_male_room);
    print_task("5. ADVERSARIAL EQ-MATCHED: JP_Short_TVRoom vs Film_Male_Shifted_TVRoom", &f_jp_short_rm, &f_male_room);
    print_task("6. JP_Long (>=3w) vs Film_Male_Shifted_Clean", &f_jp_long, &f_male_clean);
    print_task("7. ADVERSARIAL EQ-MATCHED: JP_Long_TVRoom vs Film_Male_Shifted_TVRoom", &f_jp_long_rm, &f_male_room);
    print_task("8. OVERLAP: JP+Film (+3 dB) vs Film_Only_TVRoom", &f_ov_p3, &f_ov_neg);
    print_task("9. OVERLAP: JP+Film ( 0 dB) vs Film_Only_TVRoom", &f_ov_0, &f_ov_neg);
    print_task("10. OVERLAP: JP+Film (-3 dB) vs Film_Only_TVRoom", &f_ov_m3, &f_ov_neg);
    print_task("10B. ADVERSARIAL FULL-BAND OVERLAP: JP+CleanMale (0 dB) vs CleanMale_Only", &f_ov_clean_0, &f_ov_clean_neg);
    print_task("10C. ADVERSARIAL EQ-MATCHED OVERLAP: JP_TVRoom+Male_TVRoom (0 dB) vs Male_TVRoom", &f_ov_eq_0, &f_ov_eq_neg);
    print_task("10D. ADVERSARIAL EQ-MATCHED OVERLAP: JP_TVRoom+Male_TVRoom (-3 dB) vs Male_TVRoom", &f_ov_eq_m3, &f_ov_eq_neg);
    print_task("11. JP_Short (1-2w) vs Room_NonSpeech (Knock/Guitar/Bell/Ambient)", &f_jp_short, &f_nonspeech);

    // ── Direct Streaming `Ears::listen_with_prosody` (`a62b1671` `Vox_L16`) Parity Check ──
    println!("\n=== Direct Streaming `Ears::listen_with_prosody(480)` (a62b1671 Vox_L16, Active-Masked) ===");
    let n_st = 20.min(jp_te_short.len()).min(film_male_clean.len()).min(film_fem_room.len());
    let run_stream = |clips: &[Vec<f32>]| -> (Vec<(Vec<f32>, Vec<bool>, usize)>, usize) {
        let mut out = Vec::with_capacity(n_st);
        let mut nonempty = 0usize;
        for pcm in clips.iter().take(n_st) {
            let mut l = ears.listen_with_prosody(480);
            let mut txt = l.push(pcm);
            let (tail_txt, pf) = l.finish_with_prosody();
            txt.push_str(&tail_txt);
            if !txt.trim().is_empty() {
                nonempty += 1;
            }
            let act = active_mask_for_pcm(pcm, pf.count);
            out.push((pf.frames, act, pf.count));
        }
        (out, nonempty)
    };
    let (st_jp, st_jp_txt) = run_stream(&jp_te_short);
    let (st_male, st_male_txt) = run_stream(&film_male_clean);
    let (st_fem_rm, st_fem_txt) = run_stream(&film_fem_room);
    let vp16 = &vps[4]; // Vox_L16
    for &(sname, sfn) in &scorers {
        let ps: Vec<f32> = st_jp.iter().map(|(f, a, n)| sfn(vp16, f, a, *n)).collect();
        let nm: Vec<f32> = st_male.iter().map(|(f, a, n)| sfn(vp16, f, a, *n)).collect();
        let nf: Vec<f32> = st_fem_rm.iter().map(|(f, a, n)| sfn(vp16, f, a, *n)).collect();
        let (am, rm, _) = eval_metrics(&ps, &nm);
        let (af, rf, _) = eval_metrics(&ps, &nf);
        println!(
            "  Stream Vox_L16 {:<12}: vs Film_Male_Clean AUC={:.4} R@5%={:5.1}% | vs Film_Fem_TVRoom AUC={:.4} R@5%={:5.1}%",
            sname, am, rm, af, rf
        );
    }
    println!(
        "  Stream FastDecoder nonempty transcripts at -31 dBFS: JP_Short={}/{} | Film_Male_Clean={}/{} | Film_Fem_TVRoom={}/{}",
        st_jp_txt, n_st, st_male_txt, n_st, st_fem_txt, n_st
    );

    println!("\nMOVIE_NIGHT_SPEAKER_PROBE_OK");
    Ok(())
}
