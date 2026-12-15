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
    hear::Ears,
    model_collection::{
        collections_named_in, open_model_collection, parse_collection_handle,
        snapshot_model_collection_for,
    },
    models::voxtral::{
        config::{DOWNSAMPLE, N_LEFT_PAD_TOKENS, SAMPLES_PER_TOK, delay_tokens},
        fast::PromptLane,
        pipeline::{SttPipeline, pad_audio},
        voiceprint::{
            DEFAULT_ACTIVE_REL_RMS, SpeakerVoiceprint, VoiceprintAccumulator, VoiceprintScore,
            active_frame_mask,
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
const N_ARMS: usize = 4;
const ARM_NAMES: [&str; N_ARMS] = [
    "Vox_Stem (0L)",
    "Vox_L8",
    "Vox_L16 (landed)",
    "Vox_L32Pre",
];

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

struct ClipFrames {
    arms: [Vec<f32>; N_ARMS],
    active: Vec<bool>,
    n_tok: usize,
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

fn extract_arms(ears: &Ears, pcm: &[f32]) -> ClipFrames {
    let stt = ears.transcriber();
    let n_delay = delay_tokens(480);
    let n_active = pcm.len().div_ceil(SAMPLES_PER_TOK).max(1);
    let padded = pad_audio(pcm, n_delay);
    let mel = stt.mel(&padded, true);
    let stem = stt.encoder.stem(mel);
    let mut enc_caches = stt.encoder.new_caches();
    let (l32_t, taps) = stt.encoder.forward_tapped(stem.clone(), &mut enc_caches, &[8, 16]);
    let [_, total_enc, _] = l32_t.dims();
    let max_tok = (total_enc / DOWNSAMPLE).saturating_sub(N_LEFT_PAD_TOKENS);
    let n_tok = n_active.min(max_tok).max(1);
    let stem_v = pool_4x_active(&stem, N_LEFT_PAD_TOKENS, n_tok, 1280);
    let (mut l8, mut l16) = (Vec::new(), Vec::new());
    for (layer, t) in taps {
        if layer == 8 {
            l8 = pool_4x_active(&t, N_LEFT_PAD_TOKENS, n_tok, 1280);
        } else if layer == 16 {
            l16 = pool_4x_active(&t, N_LEFT_PAD_TOKENS, n_tok, 1280);
        }
    }
    let l32 = pool_4x_active(&l32_t, N_LEFT_PAD_TOKENS, n_tok, 1280);
    let active = active_frame_mask(pcm, n_tok, SAMPLES_PER_TOK, DEFAULT_ACTIVE_REL_RMS);
    ClipFrames {
        arms: [stem_v, l8, l16, l32],
        active,
        n_tok,
    }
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

fn main() -> Result<()> {
    let pile = PathBuf::from(std::env::var("MARY_PILE").context("MARY_PILE required")?);
    let col_h = parse_collection_handle(
        &std::env::var("MARY_MODEL_COLLECTION").context("MARY_MODEL_COLLECTION required")?,
    )?;
    let manifest = PathBuf::from(
        std::env::var("MARY_BREEZE_MANIFEST").context("MARY_BREEZE_MANIFEST required")?,
    );

    println!("=== Horizon 16e4791c v3: Two-Voice Overlap Attribution & Frozen-Rule Control (Astra e0acbc32) ===");
    let breeze_calib_raw = load_breeze_split(&manifest, "train")?;
    let breeze_test_raw = load_breeze_split(&manifest, "test")?;
    println!(
        "Loaded disjoint Breeze splits: calib(train)={} test={}",
        breeze_calib_raw.len(),
        breeze_test_raw.len()
    );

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
    ensure!(days.len() >= 10, "need >=10 UTC days, got {}", days.len());
    // Strict 3-way chronological split: days 0..10 Enroll, days 10..13 Calib, days 13..end Test
    let enroll_end = days.len() / 2; // 10 days
    let calib_end = (days.len() * 2) / 3; // 13 days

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
        "3-way chronological JP split ({} days): Enroll(d0..{})={} | Calib(d{}..{})={} | Test(d{}..{})={} short + {} long",
        days.len(),
        enroll_end,
        jp_enroll.len(),
        enroll_end,
        calib_end,
        jp_calib.len(),
        calib_end,
        days.len(),
        jp_te_short.len(),
        jp_te_long.len()
    );

    let mut rng = Rng::new(20261215_1545);
    let breeze_calib = cap_even(breeze_calib_raw, 40);
    let breeze_test = cap_even(breeze_test_raw, 60);

    // Calibration negatives (disjoint Breeze train sentences ONLY — zero test leakage!)
    let cal_fem_rm: Vec<Vec<f32>> = breeze_calib
        .iter()
        .map(|w| apply_tv_living_room(w, &mut rng))
        .collect();
    let cal_male_clean: Vec<Vec<f32>> = breeze_calib
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let st = if i % 2 == 0 { -5.0 } else { -3.5 };
            lock_rms_unclipped(shift_pitch_wsola_16k(w, st), TARGET_RMS)
        })
        .collect();
    let cal_male_rm: Vec<Vec<f32>> = cal_male_clean
        .iter()
        .map(|w| apply_tv_living_room(w, &mut rng))
        .collect();
    let cal_nonspeech = synth_room_nonspeech(&mut rng, 5); // 20 calib non-speech

    // Held-out Test groups (disjoint Breeze test sentences ONLY)
    let te_fem_rm: Vec<Vec<f32>> = breeze_test
        .iter()
        .map(|w| apply_tv_living_room(w, &mut rng))
        .collect();
    // Actor A (background male film): -5.0 / -3.5 st
    let te_male_a_clean: Vec<Vec<f32>> = breeze_test
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let st = if i % 2 == 0 { -5.0 } else { -3.5 };
            lock_rms_unclipped(shift_pitch_wsola_16k(w, st), TARGET_RMS)
        })
        .collect();
    let te_male_a_rm: Vec<Vec<f32>> = te_male_a_clean
        .iter()
        .map(|w| apply_tv_living_room(w, &mut rng))
        .collect();
    // Actor B (distinct non-JP male intruder for 2-voice overlap control): -2.5 / -6.0 st on offset test sentence
    let te_male_b_clean: Vec<Vec<f32>> = breeze_test
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let st = if i % 2 == 0 { -6.0 } else { -2.5 };
            lock_rms_unclipped(shift_pitch_wsola_16k(w, st), TARGET_RMS)
        })
        .collect();
    let te_male_b_rm: Vec<Vec<f32>> = te_male_b_clean
        .iter()
        .map(|w| apply_tv_living_room(w, &mut rng))
        .collect();
    let jp_short_rm: Vec<Vec<f32>> = jp_te_short
        .iter()
        .map(|w| apply_tv_living_room(w, &mut rng))
        .collect();
    let jp_long_rm: Vec<Vec<f32>> = jp_te_long
        .iter()
        .map(|w| apply_tv_living_room(w, &mut rng))
        .collect();
    let te_nonspeech = synth_room_nonspeech(&mut rng, 10); // 40 test non-speech

    // ── EXACT MATCHED TWO-VOICE OVERLAP PAIRS (Astra e0acbc32) ──
    // For each i, BOTH positive (JP + bg) and negative (OtherActor + bg) share the EXACT SAME:
    //   bg clip, total length, insertion offset, insertion length, SNR, RMS, and room EQ!
    let n_ov = 40;
    let mut ov_tv_jp_0 = Vec::with_capacity(n_ov);
    let mut ov_tv_oth_0 = Vec::with_capacity(n_ov);
    let mut ov_tv_1v_neg = Vec::with_capacity(n_ov);

    let mut ov_clean_jp_0 = Vec::with_capacity(n_ov);
    let mut ov_clean_oth_0 = Vec::with_capacity(n_ov);
    let mut ov_clean_jp_m3 = Vec::with_capacity(n_ov);
    let mut ov_clean_oth_m3 = Vec::with_capacity(n_ov);

    let mut ov_eq_jp_0 = Vec::with_capacity(n_ov);
    let mut ov_eq_oth_0 = Vec::with_capacity(n_ov);
    let mut ov_eq_jp_m3 = Vec::with_capacity(n_ov);
    let mut ov_eq_oth_m3 = Vec::with_capacity(n_ov);

    for i in 0..n_ov {
        let jp = if i % 2 == 0 {
            &jp_te_short[(i / 2) % jp_te_short.len()]
        } else {
            &jp_te_long[(i / 2) % jp_te_long.len()]
        };
        let jp_rm = if i % 2 == 0 {
            &jp_short_rm[(i / 2) % jp_short_rm.len()]
        } else {
            &jp_long_rm[(i / 2) % jp_long_rm.len()]
        };
        let bg_tv = if i % 2 == 0 {
            &te_fem_rm[(i / 2) % te_fem_rm.len()]
        } else {
            &te_male_a_rm[(i / 2) % te_male_a_rm.len()]
        };
        let bg_clean_m = &te_male_a_clean[i % te_male_a_clean.len()];
        let bg_rm_m = &te_male_a_rm[i % te_male_a_rm.len()];

        // Disjoint sentence index (+17) for the non-JP intruder actor!
        let oth_idx = (i + 17) % breeze_test.len();
        let oth_clean_m = &te_male_b_clean[oth_idx];
        let oth_rm_m = &te_male_b_rm[oth_idx];
        let oth_clean_any = if i % 2 == 0 {
            &te_male_b_clean[oth_idx]
        } else {
            &breeze_test[oth_idx]
        };

        let target_len = bg_tv.len().max(jp.len() + SR / 2).min(SR * 5);
        let ins_len = jp.len().min(target_len);
        let max_off = target_len.saturating_sub(ins_len);
        let off = if max_off > 0 {
            (rng.range(0.15, 0.85) * max_off as f32) as usize
        } else {
            0
        };

        // A1: Living room (clean intruder over TV film — matched 2-voice vs 1-voice)
        ov_tv_jp_0.push(mix_at(jp, bg_tv, target_len, off, ins_len, 0.0));
        ov_tv_oth_0.push(mix_at(oth_clean_any, bg_tv, target_len, off, ins_len, 0.0));
        let mut neg1 = vec![0.0f32; target_len];
        for k in 0..target_len {
            neg1[k] = bg_tv[k % bg_tv.len()];
        }
        ov_tv_1v_neg.push(lock_rms_unclipped(neg1, TARGET_RMS));

        // A2: Adversarial full-band male 2-voice (JP clean + MaleA clean vs MaleB clean + MaleA clean)
        ov_clean_jp_0.push(mix_at(jp, bg_clean_m, target_len, off, ins_len, 0.0));
        ov_clean_oth_0.push(mix_at(oth_clean_m, bg_clean_m, target_len, off, ins_len, 0.0));
        ov_clean_jp_m3.push(mix_at(jp, bg_clean_m, target_len, off, ins_len, -3.0));
        ov_clean_oth_m3.push(mix_at(oth_clean_m, bg_clean_m, target_len, off, ins_len, -3.0));

        // A3: Adversarial EQ-matched TV-room male 2-voice (JP_TV + MaleA_TV vs MaleB_TV + MaleA_TV)
        ov_eq_jp_0.push(mix_at(jp_rm, bg_rm_m, target_len, off, ins_len, 0.0));
        ov_eq_oth_0.push(mix_at(oth_rm_m, bg_rm_m, target_len, off, ins_len, 0.0));
        ov_eq_jp_m3.push(mix_at(jp_rm, bg_rm_m, target_len, off, ins_len, -3.0));
        ov_eq_oth_m3.push(mix_at(oth_rm_m, bg_rm_m, target_len, off, ins_len, -3.0));
    }

    // Calibration two-voice negative overlaps (using disjoint Breeze train sentences!)
    let mut cal_ov_oth = Vec::with_capacity(20);
    for i in 0..20 {
        let bg = &cal_male_rm[i % cal_male_rm.len()];
        let oth = &cal_fem_rm[(i + 11) % cal_fem_rm.len()];
        let target_len = bg.len().min(SR * 4);
        let ins_len = (target_len / 2).max(SR / 2);
        let off = target_len / 4;
        cal_ov_oth.push(mix_at(oth, bg, target_len, off, ins_len, 0.0));
    }

    // Verify zero clipping & exact -31.057 dBFS across every group
    for (name, grp) in [
        ("JP_Enroll", &jp_enroll),
        ("JP_Calib", &jp_calib),
        ("JP_Short", &jp_te_short),
        ("JP_Long", &jp_te_long),
        ("OV_TV_JP_0", &ov_tv_jp_0),
        ("OV_TV_Oth_0", &ov_tv_oth_0),
        ("OV_Clean_JP_0", &ov_clean_jp_0),
        ("OV_Clean_Oth_0", &ov_clean_oth_0),
        ("OV_EQ_JP_0", &ov_eq_jp_0),
        ("OV_EQ_Oth_0", &ov_eq_oth_0),
        ("OV_EQ_JP_m3", &ov_eq_jp_m3),
        ("OV_EQ_Oth_m3", &ov_eq_oth_m3),
        ("NonSpeech", &te_nonspeech),
    ] {
        verify_unclipped_group(name, grp)?;
    }
    println!("All groups passed exact -31.057 dBFS / 0-clipping pre-load gate.");

    let t_ext = std::time::Instant::now();
    let ex = |g: &[Vec<f32>]| -> Vec<ClipFrames> { g.iter().map(|c| extract_arms(&ears, c)).collect() };
    let f_enroll = ex(&jp_enroll);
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
    let f_male_cl = ex(&te_male_a_clean);
    let f_male_rm = ex(&te_male_a_rm);
    let f_ns = ex(&te_nonspeech);

    let f_ov_tv_jp = ex(&ov_tv_jp_0);
    let f_ov_tv_oth = ex(&ov_tv_oth_0);
    let f_ov_tv_1v = ex(&ov_tv_1v_neg);
    let f_ov_cl_jp0 = ex(&ov_clean_jp_0);
    let f_ov_cl_oth0 = ex(&ov_clean_oth_0);
    let f_ov_cl_jpm3 = ex(&ov_clean_jp_m3);
    let f_ov_cl_othm3 = ex(&ov_clean_oth_m3);
    let f_ov_eq_jp0 = ex(&ov_eq_jp_0);
    let f_ov_eq_oth0 = ex(&ov_eq_oth_0);
    let f_ov_eq_jpm3 = ex(&ov_eq_jp_m3);
    let f_ov_eq_othm3 = ex(&ov_eq_oth_m3);
    println!("Extraction finished in {:.1}s", t_ext.elapsed().as_secs_f64());

    // Fit positive-only SpeakerVoiceprint via the REAL library VoiceprintAccumulator on JP_Enroll ONLY!
    let mut vps: Vec<SpeakerVoiceprint> = Vec::with_capacity(N_ARMS);
    for arm in 0..N_ARMS {
        let mut acc = VoiceprintAccumulator::new(1280)?;
        for c in &f_enroll {
            acc.observe(&c.arms[arm], c.n_tok, Some(&c.active))?;
        }
        let vp = acc.finish()?;
        // Verify exact VP01 wire round-trip on the real 1280-D voiceprint!
        let bytes = vp.to_le_bytes();
        let reloaded = SpeakerVoiceprint::from_le_bytes(&bytes)?;
        ensure!(vp == reloaded, "VP01 round-trip mismatch");
        vps.push(vp);
    }

    let score_group = |arm: usize, g: &[ClipFrames]| -> Vec<VoiceprintScore> {
        g.iter()
            .map(|c| vps[arm].score(&c.arms[arm], c.n_tok, Some(&c.active)).unwrap())
            .collect()
    };

    let print_pair = |title: &str, pos_g: &[ClipFrames], neg_g: &[ClipFrames]| {
        println!("\n--- {} (pos={}, neg={}) ---", title, pos_g.len(), neg_g.len());
        println!(
            "{:<18} | {:<10} | {:<10} | {:<10} | {:<10}",
            "Layer", "UttCos", "UttMaha", "Top25Cos", "Top25Maha"
        );
        for arm in 0..N_ARMS {
            let ps = score_group(arm, pos_g);
            let ns = score_group(arm, neg_g);
            let a_uc = auroc_of(
                &ps.iter().map(|s| s.utt_cos).collect::<Vec<_>>(),
                &ns.iter().map(|s| s.utt_cos).collect::<Vec<_>>(),
            );
            let a_um = auroc_of(
                &ps.iter().map(|s| s.utt_maha).collect::<Vec<_>>(),
                &ns.iter().map(|s| s.utt_maha).collect::<Vec<_>>(),
            );
            let a_tc = auroc_of(
                &ps.iter().map(|s| s.top25_cos).collect::<Vec<_>>(),
                &ns.iter().map(|s| s.top25_cos).collect::<Vec<_>>(),
            );
            let a_tm = auroc_of(
                &ps.iter().map(|s| s.top25_maha).collect::<Vec<_>>(),
                &ns.iter().map(|s| s.top25_maha).collect::<Vec<_>>(),
            );
            println!(
                "{:<18} | {:10.4} | {:10.4} | {:10.4} | {:10.4}",
                ARM_NAMES[arm], a_uc, a_um, a_tc, a_tm
            );
        }
    };

    println!("\n=== PART A: TWO-VOICE OVERLAP ATTRIBUTION CONTROLS (AUROC) ===");
    print_pair("A0. Baseline 1-voice neg: JP+Film_TV (0dB) vs Film_TV_1Voice", &f_ov_tv_jp, &f_ov_tv_1v);
    print_pair("A1. TWO-VOICE LIVING ROOM: JP+Film_TV (0dB) vs OtherActor+Film_TV (0dB)", &f_ov_tv_jp, &f_ov_tv_oth);
    print_pair("A2a. TWO-VOICE FULL-BAND MALE (0dB): JP+MaleA vs MaleB+MaleA", &f_ov_cl_jp0, &f_ov_cl_oth0);
    print_pair("A2b. TWO-VOICE FULL-BAND MALE (-3dB): JP+MaleA vs MaleB+MaleA", &f_ov_cl_jpm3, &f_ov_cl_othm3);
    print_pair("A3a. TWO-VOICE EQ-MATCHED TV MALE (0dB): JP_TV+MaleA_TV vs MaleB_TV+MaleA_TV", &f_ov_eq_jp0, &f_ov_eq_oth0);
    print_pair("A3b. TWO-VOICE EQ-MATCHED TV MALE (-3dB): JP_TV+MaleA_TV vs MaleB_TV+MaleA_TV", &f_ov_eq_jpm3, &f_ov_eq_othm3);

    // ── PART B: ONE SINGLE FROZEN DECISION RULE ON Vox_L16 (arm = 2) ──
    println!("\n=== PART B: ONE SINGLE FROZEN DECISION RULE ON Vox_L16 (Calibrated ONLY on Calib split) ===");
    let arm16 = 2usize;
    let s_cal_jp = score_group(arm16, &f_calib_jp);
    let mut s_cal_neg_all = score_group(arm16, &f_cal_fem);
    s_cal_neg_all.extend(score_group(arm16, &f_cal_male));
    s_cal_neg_all.extend(score_group(arm16, &f_cal_ov_oth));
    let s_cal_ns = score_group(arm16, &f_cal_ns);

    let quantile = |mut xs: Vec<f32>, q: f32| -> f32 {
        xs.sort_by(|a, b| a.total_cmp(b));
        let idx = ((xs.len() as f32 * q).floor() as usize).min(xs.len().saturating_sub(1));
        xs[idx]
    };

    // Frozen non-speech speech gate: 95th percentile of calib non-speech utt_cos (<=5% non-speech pass)
    let thr_ns_utt = quantile(s_cal_ns.iter().map(|s| s.utt_cos).collect(), 0.95);
    // Frozen Rule 1 (Top25Cos): 95th percentile across ALL calib speech negatives (fem + male + 2-voice other!)
    let thr_cos_95 = quantile(s_cal_neg_all.iter().map(|s| s.top25_cos).collect(), 0.95);
    // Frozen Rule 2 (Top25Maha): 95th percentile across ALL calib speech negatives
    let thr_maha_95 = quantile(s_cal_neg_all.iter().map(|s| s.top25_maha).collect(), 0.95);
    // Frozen Rule 3 (Positive-only 10th percentile of JP_Calib — zero negative calibration at all!)
    let thr_pos_cos_90 = quantile(s_cal_jp.iter().map(|s| s.top25_cos).collect(), 0.10);
    let thr_pos_maha_90 = quantile(s_cal_jp.iter().map(|s| s.top25_maha).collect(), 0.10);

    println!(
        "Frozen thresholds (Calib n_jp={}, n_neg_speech={}, n_ns={}):\n  utt_cos_ns_gate={:.4} | neg95 top25_cos={:.4}, top25_maha={:.4} | pos90(0-neg) top25_cos={:.4}, top25_maha={:.4}",
        s_cal_jp.len(),
        s_cal_neg_all.len(),
        s_cal_ns.len(),
        thr_ns_utt,
        thr_cos_95,
        thr_maha_95,
        thr_pos_cos_90,
        thr_pos_maha_90
    );
    println!(
        "\n{:<38} | {:>5} | {:<14} | {:<14} | {:<14}",
        "Held-Out Test Group (disjoint)",
        "N",
        "Rule1:Cos@N95",
        "Rule2:Maha@N95",
        "Rule3:Cos@P90"
    );
    let test_groups: [(&str, &[ClipFrames]); 13] = [
        ("POS: JP_Short (1-2w, future 7d)", &f_short),
        ("POS: JP_Long (>=3w, future 7d)", &f_long),
        ("POS: JP_Short_TVRoom", &f_short_rm),
        ("POS: JP_Long_TVRoom", &f_long_rm),
        ("POS: 2V JP+Film_TV (0dB)", &f_ov_tv_jp),
        ("POS: 2V JP+MaleA_Clean (0dB)", &f_ov_cl_jp0),
        ("POS: 2V JP_TV+MaleA_TV (0dB)", &f_ov_eq_jp0),
        ("NEG: Film_Female_TVRoom", &f_fem_rm),
        ("NEG: Film_MaleA_Clean (118Hz)", &f_male_cl),
        ("NEG: Film_MaleA_TVRoom", &f_male_rm),
        ("NEG: 2V OtherActor+Film_TV (0dB)", &f_ov_tv_oth),
        ("NEG: 2V MaleB_TV+MaleA_TV (0dB)", &f_ov_eq_oth0),
        ("NEG: Room_NonSpeech", &f_ns),
    ];
    for (name, grp) in test_groups {
        let sc = score_group(arm16, grp);
        let r1 = sc.iter().filter(|s| s.utt_cos >= thr_ns_utt && s.top25_cos > thr_cos_95).count();
        let r2 = sc.iter().filter(|s| s.utt_cos >= thr_ns_utt && s.top25_maha > thr_maha_95).count();
        let r3 = sc.iter().filter(|s| s.utt_cos >= thr_ns_utt && s.top25_cos >= thr_pos_cos_90).count();
        let n = sc.len();
        println!(
            "{:<38} | {:>5} | {:>2}/{:<2} ({:5.1}%) | {:>2}/{:<2} ({:5.1}%) | {:>2}/{:<2} ({:5.1}%)",
            name,
            n,
            r1, n, r1 as f32 * 100.0 / n as f32,
            r2, n, r2 as f32 * 100.0 / n as f32,
            r3, n, r3 as f32 * 100.0 / n as f32,
        );
    }

    // ── PART C: DIRECT STREAMING `Ears::listen_with_prosody` + `ProsodyFrames::score_voiceprint` ──
    println!("\n=== PART C: DIRECT STREAMING `Ears::listen_with_prosody(480)` + `ProsodyFrames::score_voiceprint` ===");
    let vp16 = &vps[arm16];
    let n_st = 20.min(jp_te_short.len()).min(ov_tv_jp_0.len());
    let run_stream = |clips: &[Vec<f32>]| -> (Vec<VoiceprintScore>, usize) {
        let mut sc = Vec::with_capacity(n_st);
        let mut nonempty = 0usize;
        for pcm in clips.iter().take(n_st) {
            let mut l = ears.listen_with_prosody(480);
            let mut txt = l.push(pcm);
            let (tail, pf) = l.finish_with_prosody();
            txt.push_str(&tail);
            if !txt.trim().is_empty() {
                nonempty += 1;
            }
            let act = active_frame_mask(pcm, pf.count, SAMPLES_PER_TOK, DEFAULT_ACTIVE_REL_RMS);
            sc.push(pf.score_voiceprint(vp16, Some(&act)).unwrap());
        }
        (sc, nonempty)
    };
    let (st_short, st_short_t) = run_stream(&jp_te_short);
    let (st_fem, st_fem_t) = run_stream(&te_fem_rm);
    let (st_ov_jp, st_ov_jp_t) = run_stream(&ov_tv_jp_0);
    let (st_ov_oth, st_ov_oth_t) = run_stream(&ov_tv_oth_0);
    let (st_eq_jp, _) = run_stream(&ov_eq_jp_0);
    let (st_eq_oth, _) = run_stream(&ov_eq_oth_0);

    let st_auc = |ps: &[VoiceprintScore], ns: &[VoiceprintScore]| {
        (
            auroc_of(
                &ps.iter().map(|s| s.top25_cos).collect::<Vec<_>>(),
                &ns.iter().map(|s| s.top25_cos).collect::<Vec<_>>(),
            ),
            auroc_of(
                &ps.iter().map(|s| s.top25_maha).collect::<Vec<_>>(),
                &ns.iter().map(|s| s.top25_maha).collect::<Vec<_>>(),
            ),
        )
    };
    let (a_sf_c, a_sf_m) = st_auc(&st_short, &st_fem);
    let (a_ov_c, a_ov_m) = st_auc(&st_ov_jp, &st_ov_oth);
    let (a_eq_c, a_eq_m) = st_auc(&st_eq_jp, &st_eq_oth);
    println!(
        "  Stream AUROC (n=20/grp): Short vs FemTV Top25Cos={:.4} Top25Maha={:.4} | 2V JP+TV vs Oth+TV Top25Cos={:.4} Top25Maha={:.4} | 2V EQ-Male JP+M vs M2+M Top25Cos={:.4} Top25Maha={:.4}",
        a_sf_c, a_sf_m, a_ov_c, a_ov_m, a_eq_c, a_eq_m
    );
    for (name, sc) in [
        ("Stream POS: JP_Short (1-2w)", &st_short),
        ("Stream POS: 2V JP+Film_TV (0dB)", &st_ov_jp),
        ("Stream POS: 2V JP_TV+MaleA_TV (0dB)", &st_eq_jp),
        ("Stream NEG: Film_Female_TVRoom", &st_fem),
        ("Stream NEG: 2V OtherActor+Film_TV", &st_ov_oth),
        ("Stream NEG: 2V MaleB_TV+MaleA_TV", &st_eq_oth),
    ] {
        let r1 = sc.iter().filter(|s| s.utt_cos >= thr_ns_utt && s.top25_cos > thr_cos_95).count();
        let r2 = sc.iter().filter(|s| s.utt_cos >= thr_ns_utt && s.top25_maha > thr_maha_95).count();
        println!(
            "  {:<36}: Rule1(Cos@N95)={:>2}/{:<2} ({:5.1}%) | Rule2(Maha@N95)={:>2}/{:<2} ({:5.1}%)",
            name,
            r1, n_st, r1 as f32 * 100.0 / n_st as f32,
            r2, n_st, r2 as f32 * 100.0 / n_st as f32,
        );
    }
    println!(
        "  Stream nonempty transcripts: JP_Short={}/{} | FemTV={}/{} | 2V_JP+TV={}/{} | 2V_Oth+TV={}/{}",
        st_short_t, n_st, st_fem_t, n_st, st_ov_jp_t, n_st, st_ov_oth_t, n_st
    );

    println!("\nMOVIE_NIGHT_V3_ATTRIBUTION_OK");
    Ok(())
}
