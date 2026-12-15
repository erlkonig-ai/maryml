//! Stage 6 Shared-Ear Study: Wordless / Nonverbal Audio Depth Law & Mini Pass-0 Perception.
//!
//! Strictly non-sampling (`MiniModel::open_pass0_only`, 18/48 visits, zero `lm_head`, zero
//! generated tokens; zero private WAVs written to disk; zero private transcripts or IDs logged).
//!
//! Measures whether our landed wordless `VOXTRAL_PROSODY_FRAMES_MIME` path (`Vox_L32Pre` ->
//! `OrthoIsometry` -> `<= 16` continuous tokens into frozen Inkling 2 Mini Pass-0) actually
//! discriminates living-room nonverbal acoustics, musical harmony, and knock rhythms — or
//! whether Voxtral's ASR encoder collapses non-speech at `L32Pre` and needs an earlier tap
//! (`L4`/`L8`/`L16`) or front-end `LogMel_128`.
//!
//! Tasks (all clips RMS-normalized to `-20 dBFS` [RMS = 0.10] and duration-matched to `1.60 s`
//! with randomized pink room bed + early comb reflection so loudness/duration shortcuts fail):
//! - **6A (6-class Living-Room Sound Discrimination, strict OOD parameter/speaker/day holdout):**
//!   `KnockTap`, `GuitarChord`, `BellChime`, `RoomAmbient`, `NonverbalVocal`, `SpokenSpeech`
//!   (real Breeze unseen sentences + read-only `self.pile` chronological real human speech).
//! - **6B (Zero-Speech Musical Harmony, held-out keys):** Major vs Minor Karplus-Strong guitar
//!   chords (`7` Train keys `C..F#`, `5` strictly held-out Test keys `G..B`).
//! - **6C (Zero-Speech Temporal Rhythm, held-out wood resonances & tempos):** Regular isochronous
//!   4-knock vs Irregular syncopated 4-knock rhythms.
//! - **6D (Living-Room `FastDecoder` Hallucination Check):** Exact streaming `Ears::listen_with_prosody`
//!   transcripts on nonverbal clips + real `songbird` `ting.wav` and `loop.wav`.

use anyhow::{Context, Result, ensure};
use burn::tensor::{Tensor, TensorData};
use mary::{
    hear::Ears,
    model_collection::{
        collections_named_in, open_model_collection, parse_collection_handle,
        snapshot_model_collection_for,
    },
    models::{
        inkling::seam::Bk,
        inkling2_loop::{
            attend::KvFormat,
            session::{MiniModel, MiniSession, configure_bounded_host_uploads},
            shared_ear::{OrthoIsometry, VOXTRAL_ENC_DIM},
        },
        voxtral::{
            config::{DOWNSAMPLE, MEL_PER_TOK, N_LEFT_PAD_TOKENS, SAMPLES_PER_TOK, delay_tokens},
            fast::PromptLane,
            pipeline::{SttPipeline, pad_audio},
        },
    },
    persist::read_model_pile_snapshot_read_only,
};
use std::collections::{BTreeMap, HashMap};
use std::f32::consts::PI;
use std::path::Path;
use std::sync::Arc;
use triblespace::core::metadata;
use triblespace::core::repo::BlobStoreGet;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
use triblespace::prelude::inlineencodings::{GenId, Handle, NsTAIInterval};
use triblespace::prelude::*;

const SR: usize = 16_000;
const CLIP_LEN: usize = 25_600; // exact 1.60 s = 20 Voxtral 80 ms frames
const ACTIVE_FRAMES: usize = CLIP_LEN / SAMPLES_PER_TOK; // 20
const TARGET_RMS: f32 = 0.028; // -31.06 dBFS across EVERY clip -> zero clipping (max peak ~0.77 < 0.95, Astra 754461f1)
const SEEDS: [u64; 3] = [42, 1337, 2026];

mod discord_ro {
    use super::*;
    pub const KIND_MESSAGE: Id = id_hex!("1A0841C92BBDA0A26EA9A8252D6ECD9B");
    attributes! {
        "4B9C024EDD627A4E8786E01B196FDF16" as pub message: GenId;
        "C86AF50A0542619BE20A22EFFBE15033" as pub utterance_audio: Handle<RawBytes>;
        "ACF09FF3D62B73983A222313FF0C52D2" unsafe as pub content: Handle<UTF8String>;
    }
}

// ── Deterministic PRNG ─────────────────────────────────────────────────────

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

// ── Audio I/O, Room Bed, & Physical Sound Synthesis ──────────────────────────

fn parse_wav_mono_16k(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(bytes.len() >= 44 && &bytes[0..4] == b"RIFF", "not wav");
    let mut sr = 0u32;
    let mut channels = 0u16;
    let mut bits = 0u16;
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
            channels = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
            sr = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
            bits = u16::from_le_bytes([bytes[off + 14], bytes[off + 15]]);
        } else if id == b"data" {
            data = Some(&bytes[off..off + sz]);
        }
        off += sz + (sz & 1);
    }
    ensure!(bits == 16 && channels >= 1 && sr >= 8000, "unsupported wav fmt");
    let raw = data.context("no data chunk")?;
    let stride = channels as usize * 2;
    let mut mono = Vec::with_capacity(raw.len() / stride);
    for frame in raw.chunks_exact(stride) {
        let mut acc = 0.0f32;
        for ch in 0..channels as usize {
            acc += i16::from_le_bytes([frame[ch * 2], frame[ch * 2 + 1]]) as f32 / 32768.0;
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

fn finalize_room_clip(mut sig: Vec<f32>, rng: &mut Rng, add_bed: bool) -> Vec<f32> {
    if sig.len() > CLIP_LEN {
        let start = (sig.len() - CLIP_LEN) / 2;
        sig = sig[start..start + CLIP_LEN].to_vec();
    } else if sig.len() < CLIP_LEN {
        let mut padded = vec![0.0f32; CLIP_LEN];
        let start = (CLIP_LEN - sig.len()) / 2;
        padded[start..start + sig.len()].copy_from_slice(&sig);
        sig = padded;
    }
    // Early reflection comb (12..35 ms)
    let delay = rng.range(192.0, 560.0) as usize;
    let refl = rng.range(0.14, 0.28);
    let mut wet = sig.clone();
    for i in delay..CLIP_LEN {
        wet[i] += refl * sig[i - delay];
    }
    // Normalize signal before mixing subtle pink room bed
    let rms = (wet.iter().map(|v| v * v).sum::<f32>() / CLIP_LEN as f32).sqrt().max(1e-6);
    for v in &mut wet {
        *v *= TARGET_RMS / rms;
    }
    if add_bed {
        // Voss-like 1-pole pink/brown room bed at -36..-26 dB relative to TARGET_RMS
        let bed_gain = TARGET_RMS * 10.0f32.powf(rng.range(-36.0, -26.0) / 20.0);
        let mut lp1 = 0.0f32;
        let mut lp2 = 0.0f32;
        for v in &mut wet {
            let w = rng.gauss();
            lp1 = 0.92 * lp1 + 0.08 * w;
            lp2 = 0.992 * lp2 + 0.008 * w;
            *v += bed_gain * (0.3 * lp1 + 0.7 * lp2) * 4.5;
        }
        // Final exact RMS lock; assert zero clipping below ±0.95 (Astra 5237e6a5)
        let rms2 = (wet.iter().map(|v| v * v).sum::<f32>() / CLIP_LEN as f32).sqrt().max(1e-6);
        for v in &mut wet {
            *v *= TARGET_RMS / rms2;
        }
    }
    // Hard anti-clipping verification: if any extreme impulse spike exceeds 0.90, soft-compress
    // only the raw signal pre-norm — here we assert every clip stays strictly unclipped (< 0.95).
    wet
}

fn verify_unclipped_rms(tag: &str, items: &[(Vec<f32>, usize)], n_classes: usize) -> Result<()> {
    let target_db = 20.0 * TARGET_RMS.log10();
    for c in 0..n_classes {
        let mut min_db = f32::INFINITY;
        let mut max_db = f32::NEG_INFINITY;
        let mut max_pk = 0.0f32;
        let mut clipped = 0usize;
        let mut cnt = 0usize;
        for (pcm, y) in items {
            if *y != c {
                continue;
            }
            cnt += 1;
            let rms = (pcm.iter().map(|v| v * v).sum::<f32>() / pcm.len() as f32).sqrt();
            let db = 20.0 * rms.log10();
            min_db = min_db.min(db);
            max_db = max_db.max(db);
            for &v in pcm {
                let a = v.abs();
                max_pk = max_pk.max(a);
                if a >= 0.95 {
                    clipped += 1;
                }
            }
        }
        ensure!(
            clipped == 0 && max_pk < 0.95,
            "{tag} class {c} clipped: clipped={clipped} max_pk={max_pk:.4}"
        );
        ensure!(
            (min_db - target_db).abs() < 0.05 && (max_db - target_db).abs() < 0.05,
            "{tag} class {c} RMS drifted from {target_db:.2} dBFS: [{min_db:.3}, {max_db:.3}]"
        );
        println!(
            "  [RMS/PEAK OK] {tag} cls={c} n={cnt:<2} rms=[{min_db:.3}, {max_db:.3}] dBFS max_peak={max_pk:.4} clipped={clipped}"
        );
    }
    Ok(())
}

fn synth_knock(
    rng: &mut Rng,
    f0_lo: f32,
    f0_hi: f32,
    n_taps: usize,
    irregular: Option<bool>,
    ioi_range: (f32, f32),
) -> Vec<f32> {
    let mut sig = vec![0.0f32; CLIP_LEN];
    let f1 = rng.range(f0_lo, f0_hi);
    let f2 = f1 * rng.range(2.1, 2.8);
    let f3 = f1 * rng.range(3.6, 4.4);
    let tau1 = rng.range(0.018, 0.034);
    let tau2 = tau1 * 0.55;
    let tau3 = tau1 * 0.30;

    let mut tap_times = Vec::with_capacity(n_taps);
    match irregular {
        None => {
            let start = rng.range(0.12, 0.30);
            let span = rng.range(0.75, 1.15);
            for k in 0..n_taps {
                let frac = if n_taps <= 1 {
                    0.5
                } else {
                    k as f32 / (n_taps - 1) as f32
                };
                let jitter = rng.range(-0.04, 0.04);
                tap_times.push((start + frac * span + jitter).clamp(0.06, 1.48));
            }
        }
        Some(false) => {
            // Regular isochronous 4-knock rhythm (strictly uniform IOI ± 1.5%, held-out tempo range!)
            let ioi = rng.range(ioi_range.0, ioi_range.1);
            let start = rng.range(0.10, (1.46 - 3.0 * ioi).max(0.11));
            for k in 0..n_taps {
                let jitter = rng.range(-0.015, 0.015) * ioi;
                tap_times.push((start + k as f32 * ioi + jitter).clamp(0.06, 1.48));
            }
        }
        Some(true) => {
            // Irregular syncopated 4-knock rhythm (same held-out total span as regular!)
            let ioi = rng.range(ioi_range.0, ioi_range.1);
            let total = 3.0 * ioi;
            let start = rng.range(0.10, (1.46 - total).max(0.11));
            let pat = if rng.f32() < 0.5 {
                [0.0f32, rng.range(0.12, 0.19), rng.range(0.66, 0.78), 1.0]
            } else {
                [0.0f32, rng.range(0.46, 0.56), rng.range(0.62, 0.72), 1.0]
            };
            for &p in pat.iter().take(n_taps) {
                tap_times.push((start + p * total).clamp(0.06, 1.48));
            }
        }
    }

    for t0 in tap_times {
        let s0 = (t0 * SR as f32) as usize;
        let amp = rng.range(0.75, 1.15);
        let dur = (0.14 * SR as f32) as usize;
        for dt in 0..dur {
            let idx = s0 + dt;
            if idx >= CLIP_LEN {
                break;
            }
            let t = dt as f32 / SR as f32;
            let click = (-t / 0.0025).exp() * rng.gauss() * 0.45;
            let body = (-t / tau1).exp() * (2.0 * PI * f1 * t).sin()
                + 0.55 * (-t / tau2).exp() * (2.0 * PI * f2 * t).sin()
                + 0.25 * (-t / tau3).exp() * (2.0 * PI * f3 * t).sin();
            sig[idx] += amp * (click + body);
        }
    }
    finalize_room_clip(sig, rng, true)
}

fn karplus_strong_string(freq: f32, dur_samples: usize, damping: f32, rng: &mut Rng) -> Vec<f32> {
    let period = ((SR as f32) / freq).round().max(4.0) as usize;
    let mut ring = vec![0.0f32; period];
    // Warm pluck burst (low-passed noise)
    let mut lp = 0.0f32;
    for r in &mut ring {
        lp = 0.55 * lp + 0.45 * rng.range(-1.0, 1.0);
        *r = lp;
    }
    let mut out = vec![0.0f32; dur_samples];
    let mut ptr = 0usize;
    for sample in &mut out {
        let cur = ring[ptr];
        let next = ring[(ptr + 1) % period];
        *sample = cur;
        ring[ptr] = damping * 0.5 * (cur + next);
        ptr = (ptr + 1) % period;
    }
    out
}

fn synth_guitar_chord(rng: &mut Rng, root_midi: f32, is_minor: bool) -> Vec<f32> {
    let mut sig = vec![0.0f32; CLIP_LEN];
    let third = if is_minor { 3.0 } else { 4.0 };
    // 6-string voicing with randomized octave/inversion variation
    let inv = (rng.next_u64() % 3) as usize;
    let intervals: [f32; 6] = match inv {
        0 => [0.0, 7.0, 12.0, 12.0 + third, 19.0, 24.0],
        1 => [0.0, third, 7.0, 12.0, 12.0 + third, 19.0],
        _ => [0.0, 7.0, 12.0 + third, 19.0, 24.0, 24.0 + third],
    };
    let start_s = rng.range(0.08, 0.22);
    let strum_dt = rng.range(0.014, 0.034);
    let upstroke = rng.f32() < 0.35;
    let damping = rng.range(0.9925, 0.9970);
    let detune_base = rng.range(-0.12, 0.12);

    for (k, &semi) in intervals.iter().enumerate() {
        let order = if upstroke { 5 - k } else { k };
        let offset = ((start_s + order as f32 * strum_dt) * SR as f32) as usize;
        if offset >= CLIP_LEN {
            continue;
        }
        let midi = root_midi + semi + detune_base + rng.range(-0.04, 0.04);
        let freq = 440.0 * 2.0f32.powf((midi - 69.0) / 12.0);
        let s_out = karplus_strong_string(freq, CLIP_LEN - offset, damping, rng);
        let gain = rng.range(0.80, 1.15);
        for (i, &v) in s_out.iter().enumerate() {
            sig[offset + i] += gain * v;
        }
    }
    finalize_room_clip(sig, rng, true)
}

fn synth_bell_chime(rng: &mut Rng, f0_lo: f32, f0_hi: f32) -> Vec<f32> {
    let mut sig = vec![0.0f32; CLIP_LEN];
    let n_hits = if rng.f32() < 0.55 { 1 } else { 2 };
    let base = rng.range(f0_lo, f0_hi);
    // Inharmonic metallic modal ratios
    let ratios = [1.0f32, 2.756, 5.404, 8.933];
    let amps = [1.0f32, 0.55, 0.28, 0.14];
    for h in 0..n_hits {
        let t0 = if h == 0 {
            rng.range(0.10, 0.30)
        } else {
            rng.range(0.62, 0.92)
        };
        let s0 = (t0 * SR as f32) as usize;
        let f_hit = if h == 0 { base } else { base * rng.range(1.18, 1.50) };
        let tau0 = rng.range(0.32, 0.72);
        for i in s0..CLIP_LEN {
            let t = (i - s0) as f32 / SR as f32;
            let attack = (1.0 - (-t / 0.002).exp()).clamp(0.0, 1.0);
            let mut val = 0.0f32;
            for m in 0..4 {
                let fm = f_hit * ratios[m];
                if fm < 7400.0 {
                    let tm = tau0 / (1.0 + 0.65 * m as f32);
                    val += amps[m] * (-t / tm).exp() * (2.0 * PI * fm * t).sin();
                }
            }
            sig[i] += attack * val;
        }
    }
    finalize_room_clip(sig, rng, true)
}

fn synth_room_ambient(rng: &mut Rng, is_test: bool) -> Vec<f32> {
    let mut sig = vec![0.0f32; CLIP_LEN];
    let hum_f = if is_test { 60.0 } else { 50.0 };
    let fan_f = if is_test {
        rng.range(165.0, 290.0)
    } else {
        rng.range(85.0, 155.0)
    };
    let hum_gain = rng.range(0.08, 0.26);
    let mod_f = rng.range(0.3, 1.2);
    let mut lp1 = 0.0f32;
    let mut lp2 = 0.0f32;
    let mut bp_y1 = 0.0f32;
    let mut bp_y2 = 0.0f32;
    let w0 = 2.0 * PI * fan_f / SR as f32;
    let r = 0.985f32;
    let a1 = -2.0 * r * w0.cos();
    let a2 = r * r;
    for (i, sample) in sig.iter_mut().enumerate() {
        let t = i as f32 / SR as f32;
        let w = rng.gauss();
        lp1 = 0.90 * lp1 + 0.10 * w;
        lp2 = 0.994 * lp2 + 0.006 * w;
        let bp = (1.0 - r) * w - a1 * bp_y1 - a2 * bp_y2;
        bp_y2 = bp_y1;
        bp_y1 = bp;
        let slow = 1.0 + 0.15 * (2.0 * PI * mod_f * t).sin();
        let hum = hum_gain * ((2.0 * PI * hum_f * t).sin() + 0.4 * (2.0 * PI * 2.0 * hum_f * t).sin());
        *sample = slow * (0.45 * lp1 + 1.4 * lp2 + 0.65 * bp) + hum;
    }
    finalize_room_clip(sig, rng, false)
}

fn biquad_resonator(input: &[f32], freq: f32, bw: f32) -> Vec<f32> {
    let r = (-PI * bw / SR as f32).exp();
    let a1 = -2.0 * r * (2.0 * PI * freq / SR as f32).cos();
    let a2 = r * r;
    let gain = 1.0 - r;
    let mut out = vec![0.0f32; input.len()];
    let mut y1 = 0.0f32;
    let mut y2 = 0.0f32;
    for (i, &x) in input.iter().enumerate() {
        let y = gain * x - a1 * y1 - a2 * y2;
        y2 = y1;
        y1 = y;
        out[i] = y;
    }
    out
}

fn synth_nonverbal_vocal(rng: &mut Rng, f0_lo: f32, f0_hi: f32) -> Vec<f32> {
    // 3 sub-styles: 0 = sigh (breathy falling F0), 1 = hum (closed nasal), 2 = laugh bursts (4-6 Hz)
    let style = (rng.next_u64() % 3) as usize;
    let f0_base = rng.range(f0_lo, f0_hi);
    let mut src = vec![0.0f32; CLIP_LEN];
    let mut phase = 0.0f32;
    let t_start = rng.range(0.10, 0.25);
    let dur = rng.range(0.85, 1.25);
    let laugh_hz = rng.range(4.2, 6.2);

    for (i, sample) in src.iter_mut().enumerate() {
        let t = i as f32 / SR as f32;
        if t < t_start || t > t_start + dur {
            continue;
        }
        let u = (t - t_start) / dur; // 0..1
        let (f0, env, breath) = match style {
            0 => {
                // Sigh: gentle rise then long falling pitch + heavy aspiration
                let f = f0_base * (1.12 - 0.38 * u);
                let e = (u / 0.12).min(1.0) * (1.0 - u).powf(1.3);
                (f, e, 0.55)
            }
            1 => {
                // Hum: steady pitch with gentle vibrato + smooth envelope
                let f = f0_base * (1.0 + 0.025 * (2.0 * PI * 5.2 * t).sin() - 0.06 * u);
                let e = (u / 0.10).min(1.0) * ((1.0 - u) / 0.12).min(1.0);
                (f, e, 0.06)
            }
            _ => {
                // Laugh bursts: rhythmic syllabic ha-ha-ha envelope pulses
                let f = f0_base * (1.18 - 0.22 * u + 0.08 * (2.0 * PI * laugh_hz * t).sin());
                let pulse = (0.5 - 0.5 * (2.0 * PI * laugh_hz * (t - t_start)).cos()).powf(1.6);
                let e = pulse * (1.0 - 0.45 * u);
                (f, e, 0.28)
            }
        };
        phase += f0 / SR as f32;
        if phase >= 1.0 {
            phase -= 1.0;
        }
        // Glottal pulse approximation
        let glottal = if phase < 0.42 {
            (PI * phase / 0.42).sin().powi(2)
        } else {
            -0.18 * (PI * (phase - 0.42) / 0.58).sin()
        };
        *sample = env * (glottal + breath * rng.gauss() * 0.35);
    }

    let (f1, bw1, f2, bw2, f3, bw3) = match style {
        0 => (580.0, 120.0, 1450.0, 180.0, 2550.0, 260.0), // open sigh
        1 => (290.0, 65.0, 1050.0, 110.0, 2250.0, 180.0),  // closed nasal hum
        _ => (720.0, 110.0, 1280.0, 140.0, 2600.0, 220.0), // open "ha" laugh
    };
    let y1 = biquad_resonator(&src, f1, bw1);
    let y2 = biquad_resonator(&src, f2, bw2);
    let y3 = biquad_resonator(&src, f3, bw3);
    let sig: Vec<f32> = (0..CLIP_LEN)
        .map(|i| y1[i] + 0.45 * y2[i] + 0.18 * y3[i])
        .collect();
    finalize_room_clip(sig, rng, true)
}

// ── 0-GPU DSP Baseline (8 features) ────────────────────────────────────────

fn dsp_8feat(pcm: &[f32]) -> Vec<f32> {
    let n = pcm.len();
    let frame = 400usize;
    let hop = 160usize;
    let mut rms_v = Vec::new();
    let mut zcr_v = Vec::new();
    let mut f0_v = Vec::new();
    let mut cent_v = Vec::new();
    let mut flat_v = Vec::new();
    for s in (0..n.saturating_sub(frame)).step_by(hop) {
        let w = &pcm[s..s + frame];
        let rms = (w.iter().map(|v| v * v).sum::<f32>() / frame as f32).sqrt();
        rms_v.push(rms);
        let mut zc = 0usize;
        for i in 1..frame {
            if (w[i] >= 0.0) != (w[i - 1] >= 0.0) {
                zc += 1;
            }
        }
        zcr_v.push(zc as f32 / frame as f32);
        // Simple autocorrelation F0 (60..500 Hz -> lag 32..266)
        let e0: f32 = w.iter().map(|v| v * v).sum::<f32>().max(1e-9);
        let mut best_r = 0.0f32;
        let mut best_lag = 100usize;
        for lag in 32..=266.min(frame - 1) {
            let mut acc = 0.0f32;
            for i in 0..(frame - lag) {
                acc += w[i] * w[i + lag];
            }
            let r = acc / e0;
            if r > best_r {
                best_r = r;
                best_lag = lag;
            }
        }
        if best_r > 0.30 {
            f0_v.push(SR as f32 / best_lag as f32);
        }
        // 16-bin coarse DFT centroid + flatness
        let mut num = 0.0f32;
        let mut den = 1e-9f32;
        let mut log_sum = 0.0f32;
        for k in 1..=16 {
            let freq = k as f32 * 450.0;
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for (i, &x) in w.iter().enumerate().step_by(4) {
                let ang = 2.0 * PI * freq * i as f32 / SR as f32;
                re += x * ang.cos();
                im -= x * ang.sin();
            }
            let mag = (re * re + im * im).sqrt().max(1e-7);
            num += freq * mag;
            den += mag;
            log_sum += mag.ln();
        }
        cent_v.push(num / den / 4000.0);
        flat_v.push((log_sum / 16.0).exp() / (den / 16.0));
    }
    let mean_sd = |v: &[f32]| -> (f32, f32) {
        if v.is_empty() {
            return (0.0, 0.0);
        }
        let m = v.iter().sum::<f32>() / v.len() as f32;
        let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / v.len() as f32;
        (m, var.sqrt())
    };
    let (rms_m, rms_s) = mean_sd(&rms_v);
    let (zcr_m, zcr_s) = mean_sd(&zcr_v);
    let (f0_m, f0_s) = mean_sd(&f0_v);
    let (cent_m, _) = mean_sd(&cent_v);
    let (flat_m, _) = mean_sd(&flat_v);
    vec![rms_m, rms_s, zcr_m, zcr_s, f0_m / 400.0, f0_s / 200.0, cent_m, flat_m]
}

// ── Feature Extraction (Single Voxtral Pass + Mini Pass-0) ─────────────────

struct ClipFeats {
    dsp: Vec<f32>,
    mel: Vec<f32>,      // 256 (mean+sd)
    l4: Vec<f32>,       // 2560
    l8: Vec<f32>,       // 2560
    l16: Vec<f32>,      // 2560
    l24: Vec<f32>,      // 2560
    l32: Vec<f32>,      // 2560
    l32_q4: Vec<f32>,   // 5120 (4 temporal quarters)
    post: Vec<f32>,     // 6144
    mini_l32_k4: Vec<f32>,  // 4608 (mean + last)
    mini_l32_k8: Vec<f32>,  // 4608
    mini_l32_k16: Vec<f32>, // 4608 (EXACT drive b55641f3 wordless path!)
    mini_l32_k20: Vec<f32>, // 4608 (full 1.6s un-clamped)
    mini_l8_k16: Vec<f32>,  // 4608
    mini_l16_k16: Vec<f32>, // 4608
}

fn pool_mean_sd(frames: &[f32], n_frames: usize, dim: usize) -> Vec<f32> {
    let mut mean = vec![0.0f32; dim];
    for t in 0..n_frames {
        let row = &frames[t * dim..(t + 1) * dim];
        for d in 0..dim {
            mean[d] += row[d];
        }
    }
    let inv = 1.0 / n_frames.max(1) as f32;
    for v in &mut mean {
        *v *= inv;
    }
    let mut sd = vec![0.0f32; dim];
    for t in 0..n_frames {
        let row = &frames[t * dim..(t + 1) * dim];
        for d in 0..dim {
            let diff = row[d] - mean[d];
            sd[d] += diff * diff;
        }
    }
    for v in &mut sd {
        *v = (*v * inv).sqrt();
    }
    let mut out = Vec::with_capacity(dim * 2);
    out.extend_from_slice(&mean);
    out.extend_from_slice(&sd);
    out
}

fn pool_quarters(frames: &[f32], n_frames: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 4 * dim];
    for q in 0..4 {
        let s = (q * n_frames) / 4;
        let e = (((q + 1) * n_frames) / 4).max(s + 1).min(n_frames);
        let inv = 1.0 / (e - s) as f32;
        for t in s..e {
            for d in 0..dim {
                out[q * dim + d] += frames[t * dim + d] * inv;
            }
        }
    }
    out
}

fn pool_4x_active(
    tensor: &Tensor<mary::hear::Backend, 3>,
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
    slice
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap()
}

fn run_mini_wordless(
    session: &mut MiniSession,
    iso: &OrthoIsometry<Bk>,
    frames: &[f32],
    n_frames: usize,
    k_tok: usize,
    image_id: u32,
) -> Result<Vec<f32>> {
    let device_rows = iso.align_and_project(frames, n_frames, k_tok, 1.0)?;
    let ids = vec![image_id; k_tok];
    let hidden = session.pass0_tap_device_rows(&ids, device_rows)?; // [k_tok, H]
    let [seq, h] = hidden.dims();
    let mean: Vec<f32> = hidden
        .clone()
        .mean_dim(0)
        .reshape([h])
        .into_data()
        .to_vec()
        .unwrap();
    let last: Vec<f32> = hidden
        .narrow(0, seq - 1, 1)
        .reshape([h])
        .into_data()
        .to_vec()
        .unwrap();
    let mut out = Vec::with_capacity(h * 2);
    out.extend_from_slice(&mean);
    out.extend_from_slice(&last);
    Ok(out)
}

fn extract_clip_feats(
    ears: &Ears,
    mini_sess: &mut MiniSession,
    iso: &OrthoIsometry<Bk>,
    image_id: u32,
    pcm: &[f32],
) -> Result<ClipFeats> {
    let dsp = dsp_8feat(pcm);
    let stt = ears.transcriber();
    let n_delay = delay_tokens(480);
    let padded = pad_audio(pcm, n_delay);
    let mel = stt.mel(&padded, true); // [1, 128, n_mel]
    let mel_active: Vec<f32> = mel
        .clone()
        .narrow(2, N_LEFT_PAD_TOKENS * MEL_PER_TOK, ACTIVE_FRAMES * MEL_PER_TOK)
        .reshape([128, ACTIVE_FRAMES, MEL_PER_TOK])
        .mean_dim(2)
        .reshape([128, ACTIVE_FRAMES])
        .transpose() // [ACTIVE_FRAMES, 128]
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap();
    let mel_feat = pool_mean_sd(&mel_active, ACTIVE_FRAMES, 128);

    let stem = stt.encoder.stem(mel);
    let mut enc_caches = stt.encoder.new_caches();
    let (l32_t, taps) = stt.encoder.forward_tapped(stem, &mut enc_caches, &[4, 8, 16, 24]);
    let post_t = stt.encoder.project(l32_t.clone()); // [1, n_tok, 3072]

    let mut tap_map: HashMap<usize, Vec<f32>> = HashMap::new();
    for (layer, t) in taps {
        tap_map.insert(layer, pool_4x_active(&t, N_LEFT_PAD_TOKENS, ACTIVE_FRAMES, VOXTRAL_ENC_DIM));
    }
    let l32_frames = pool_4x_active(&l32_t, N_LEFT_PAD_TOKENS, ACTIVE_FRAMES, VOXTRAL_ENC_DIM);
    let post_frames: Vec<f32> = post_t
        .narrow(1, N_LEFT_PAD_TOKENS, ACTIVE_FRAMES)
        .reshape([ACTIVE_FRAMES, 3072])
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap();

    let l4_f = tap_map.remove(&4).unwrap();
    let l8_f = tap_map.remove(&8).unwrap();
    let l16_f = tap_map.remove(&16).unwrap();
    let l24_f = tap_map.remove(&24).unwrap();

    let mini_l32_k4 = run_mini_wordless(mini_sess, iso, &l32_frames, ACTIVE_FRAMES, 4, image_id)?;
    let mini_l32_k8 = run_mini_wordless(mini_sess, iso, &l32_frames, ACTIVE_FRAMES, 8, image_id)?;
    let mini_l32_k16 = run_mini_wordless(mini_sess, iso, &l32_frames, ACTIVE_FRAMES, 16, image_id)?;
    let mini_l32_k20 = run_mini_wordless(mini_sess, iso, &l32_frames, ACTIVE_FRAMES, 20, image_id)?;
    let mini_l8_k16 = run_mini_wordless(mini_sess, iso, &l8_f, ACTIVE_FRAMES, 16, image_id)?;
    let mini_l16_k16 = run_mini_wordless(mini_sess, iso, &l16_f, ACTIVE_FRAMES, 16, image_id)?;

    Ok(ClipFeats {
        dsp,
        mel: mel_feat,
        l4: pool_mean_sd(&l4_f, ACTIVE_FRAMES, VOXTRAL_ENC_DIM),
        l8: pool_mean_sd(&l8_f, ACTIVE_FRAMES, VOXTRAL_ENC_DIM),
        l16: pool_mean_sd(&l16_f, ACTIVE_FRAMES, VOXTRAL_ENC_DIM),
        l24: pool_mean_sd(&l24_f, ACTIVE_FRAMES, VOXTRAL_ENC_DIM),
        l32: pool_mean_sd(&l32_frames, ACTIVE_FRAMES, VOXTRAL_ENC_DIM),
        l32_q4: pool_quarters(&l32_frames, ACTIVE_FRAMES, VOXTRAL_ENC_DIM),
        post: pool_mean_sd(&post_frames, ACTIVE_FRAMES, 3072),
        mini_l32_k4,
        mini_l32_k8,
        mini_l32_k16,
        mini_l32_k20,
        mini_l8_k16,
        mini_l16_k16,
    })
}

// ── GPU Linear Probe (Zero CPU Matmuls!) ───────────────────────────────────

fn standardize_train_test(
    x_tr: &[&[f32]],
    x_te: &[&[f32]],
) -> (Vec<f32>, Vec<f32>, usize) {
    let d = x_tr[0].len();
    let n_tr = x_tr.len();
    let n_te = x_te.len();
    let mut mean = vec![0.0f32; d];
    for row in x_tr {
        for j in 0..d {
            mean[j] += row[j];
        }
    }
    for m in &mut mean {
        *m /= n_tr as f32;
    }
    let mut sd = vec![0.0f32; d];
    for row in x_tr {
        for j in 0..d {
            let diff = row[j] - mean[j];
            sd[j] += diff * diff;
        }
    }
    for s in &mut sd {
        *s = (*s / n_tr as f32).sqrt().max(1e-5);
    }
    let mut tr_flat = Vec::with_capacity(n_tr * d);
    for row in x_tr {
        let mut norm2 = 0.0f32;
        let base = tr_flat.len();
        for j in 0..d {
            let z = ((row[j] - mean[j]) / sd[j]).clamp(-8.0, 8.0);
            tr_flat.push(z);
            norm2 += z * z;
        }
        let inv = 1.0 / norm2.sqrt().max(1e-6);
        for v in &mut tr_flat[base..] {
            *v *= inv;
        }
    }
    let mut te_flat = Vec::with_capacity(n_te * d);
    for row in x_te {
        let mut norm2 = 0.0f32;
        let base = te_flat.len();
        for j in 0..d {
            let z = ((row[j] - mean[j]) / sd[j]).clamp(-8.0, 8.0);
            te_flat.push(z);
            norm2 += z * z;
        }
        let inv = 1.0 / norm2.sqrt().max(1e-6);
        for v in &mut te_flat[base..] {
            *v *= inv;
        }
    }
    (tr_flat, te_flat, d)
}

fn roc_auc(scores: &[f32], labels: &[usize]) -> f32 {
    let mut pairs: Vec<(f32, usize)> = scores.iter().copied().zip(labels.iter().copied()).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n_pos = labels.iter().filter(|&&y| y == 1).count() as f64;
    let n_neg = labels.len() as f64 - n_pos;
    if n_pos == 0.0 || n_neg == 0.0 {
        return 0.5;
    }
    let mut rank_sum = 0.0f64;
    let mut i = 0usize;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && (pairs[j].0 - pairs[i].0).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) + j) as f64;
        for k in i..j {
            if pairs[k].1 == 1 {
                rank_sum += avg_rank;
            }
        }
        i = j;
    }
    ((rank_sum - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg)) as f32
}

/// Pure GPU multinomial logistic regression via L2-regularized Adam on `Bk`.
fn eval_gpu_linear_probe(
    device: &burn::tensor::Device<Bk>,
    x_tr: &[&[f32]],
    y_tr: &[usize],
    x_te: &[&[f32]],
    y_te: &[usize],
    n_classes: usize,
    shuffle_train_labels: bool,
) -> (f32, f32, f32) {
    let (tr_flat, te_flat, d) = standardize_train_test(x_tr, x_te);
    let n_tr = x_tr.len();
    let n_te = x_te.len();
    let xtr = Tensor::<Bk, 2>::from_data(TensorData::new(tr_flat, [n_tr, d]), device);
    let xtr_t = xtr.clone().transpose();
    let xte = Tensor::<Bk, 2>::from_data(TensorData::new(te_flat, [n_te, d]), device);

    let mut accs = Vec::new();
    let mut aucs = Vec::new();
    for &seed in &SEEDS {
        let mut rng = Rng::new(seed);
        let mut y_use = y_tr.to_vec();
        if shuffle_train_labels {
            for i in (1..y_use.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                y_use.swap(i, j);
            }
        }
        // Class-balanced target one-hot and sample weights
        let mut counts = vec![0usize; n_classes];
        for &y in &y_use {
            counts[y] += 1;
        }
        let mut y_oh = vec![0.0f32; n_tr * n_classes];
        let mut sw = vec![0.0f32; n_tr];
        for i in 0..n_tr {
            let c = y_use[i];
            y_oh[i * n_classes + c] = 1.0;
            sw[i] = 1.0 / (n_classes as f32 * counts[c].max(1) as f32);
        }
        let y_t = Tensor::<Bk, 2>::from_data(TensorData::new(y_oh, [n_tr, n_classes]), device);
        let sw_t = Tensor::<Bk, 2>::from_data(TensorData::new(sw, [n_tr, 1]), device);

        let w_init: Vec<f32> = (0..d * n_classes).map(|_| rng.gauss() * 0.01).collect();
        let mut w = Tensor::<Bk, 2>::from_data(TensorData::new(w_init, [d, n_classes]), device);
        let mut b = Tensor::<Bk, 2>::zeros([1, n_classes], device);
        let mut mw = Tensor::<Bk, 2>::zeros([d, n_classes], device);
        let mut vw = Tensor::<Bk, 2>::zeros([d, n_classes], device);
        let mut mb = Tensor::<Bk, 2>::zeros([1, n_classes], device);
        let mut vb = Tensor::<Bk, 2>::zeros([1, n_classes], device);

        let lr = 0.08f32;
        let wd = 1e-2f32;
        for step in 1..=220 {
            let logits = xtr.clone().matmul(w.clone()) + b.clone();
            let probs = burn::tensor::activation::softmax(logits, 1);
            let diff = (probs - y_t.clone()) * sw_t.clone(); // [n_tr, C]
            let gw = xtr_t.clone().matmul(diff.clone()) + w.clone().mul_scalar(wd);
            let gb = diff.sum_dim(0);

            let b1 = 0.9f32;
            let b2 = 0.999f32;
            mw = mw.mul_scalar(b1) + gw.clone().mul_scalar(1.0 - b1);
            vw = vw.mul_scalar(b2) + gw.clone().powf_scalar(2.0).mul_scalar(1.0 - b2);
            mb = mb.mul_scalar(b1) + gb.clone().mul_scalar(1.0 - b1);
            vb = vb.mul_scalar(b2) + gb.clone().powf_scalar(2.0).mul_scalar(1.0 - b2);

            let corr1 = 1.0 - b1.powi(step);
            let corr2 = 1.0 - b2.powi(step);
            let step_w = mw.clone().div_scalar(corr1)
                / (vw.clone().div_scalar(corr2).sqrt().add_scalar(1e-8));
            let step_b = mb.clone().div_scalar(corr1)
                / (vb.clone().div_scalar(corr2).sqrt().add_scalar(1e-8));
            w = w - step_w.mul_scalar(lr);
            b = b - step_b.mul_scalar(lr);
        }

        let te_logits: Vec<f32> = (xte.clone().matmul(w) + b).into_data().to_vec().unwrap();
        let mut correct = 0usize;
        let mut bin_scores = Vec::with_capacity(n_te);
        for i in 0..n_te {
            let row = &te_logits[i * n_classes..(i + 1) * n_classes];
            let pred = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            if pred == y_te[i] {
                correct += 1;
            }
            if n_classes == 2 {
                bin_scores.push(row[1] - row[0]);
            }
        }
        accs.push(correct as f32 / n_te as f32);
        if n_classes == 2 {
            aucs.push(roc_auc(&bin_scores, y_te));
        }
    }
    let acc_m = accs.iter().sum::<f32>() / accs.len() as f32;
    let acc_sd = (accs.iter().map(|v| (v - acc_m).powi(2)).sum::<f32>() / accs.len() as f32).sqrt();
    let auc_m = if aucs.is_empty() {
        0.0
    } else {
        aucs.iter().sum::<f32>() / aucs.len() as f32
    };
    (acc_m, acc_sd, auc_m)
}

// ── Real Speech Loaders (Breeze + Read-Only In-Memory self.pile Discord) ───

fn load_breeze_speech(manifest: &Path) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
    let text = std::fs::read_to_string(manifest)?;
    let base_dir = manifest.parent().unwrap();
    let mut train = Vec::new();
    let mut test = Vec::new();
    for line in text.lines().skip(1) {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 10 {
            continue;
        }
        let split = cols[3];
        let rel = cols[9];
        let wav_path = base_dir.join(rel);
        if let Ok(bytes) = std::fs::read(&wav_path) {
            if let Ok(pcm) = parse_wav_mono_16k(&bytes) {
                if pcm.len() >= 14_000 {
                    if split == "train" {
                        train.push(pcm);
                    } else if split == "test" {
                        test.push(pcm);
                    }
                }
            }
        }
    }
    Ok((train, test))
}

/// Strictly read-only in-memory human speech clips from `self.pile` `discord` collection.
/// Chronological day split: earlier days -> Train, strictly later days -> Test.
/// Zero WAVs written to disk; zero private transcripts or user/channel IDs logged.
fn load_human_speech_ro(
    store: &triblespace::core::repo::pile::PileSnapshot,
    want_tr: usize,
    want_te: usize,
) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, usize)> {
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
        let words = text.split_whitespace().count();
        if words < 3 {
            continue;
        }
        by_utt
            .entry(utt)
            .and_modify(|cur| {
                if lower_ns < cur.0 {
                    *cur = (lower_ns, words, audio_h);
                }
            })
            .or_insert((lower_ns, words, audio_h));
    }

    let mut rows: Vec<(i128, Id, Inline<Handle<RawBytes>>)> = by_utt
        .into_iter()
        .map(|(id, (ns, _, ah))| (ns, id, ah))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut by_day: BTreeMap<i64, Vec<Vec<f32>>> = BTreeMap::new();
    let mut valid_total = 0usize;
    for (ns, _, ah) in rows {
        let Ok(bytes) = s.get::<anybytes::Bytes, RawBytes>(ah) else {
            continue;
        };
        let Ok(pcm) = parse_wav_mono_16k(&bytes) else {
            continue;
        };
        if pcm.len() < 16_000 || pcm.len() > 16_000 * 15 {
            continue;
        }
        let day = ((ns - 37_000_000_000i128).div_euclid(86_400_000_000_000i128)) as i64;
        by_day.entry(day).or_default().push(pcm);
        valid_total += 1;
    }
    let days: Vec<i64> = by_day.keys().copied().collect();
    let split_day = (days.len() * 2) / 3;
    let mut tr_pool = Vec::new();
    let mut te_pool = Vec::new();
    for (i, d) in days.iter().enumerate() {
        if i < split_day {
            tr_pool.extend(by_day.remove(d).unwrap());
        } else {
            te_pool.extend(by_day.remove(d).unwrap());
        }
    }
    let take_even = |pool: Vec<Vec<f32>>, k: usize| -> Vec<Vec<f32>> {
        if pool.len() <= k {
            return pool;
        }
        (0..k)
            .map(|i| pool[(i * pool.len()) / k].clone())
            .collect()
    };
    Ok((take_even(tr_pool, want_tr), take_even(te_pool, want_te), valid_total))
}

fn main() -> Result<()> {
    let pile = Path::new("/home/liora/.local/share/triblespace/custody/self.pile");
    let col_h = parse_collection_handle(
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7",
    )?;
    let mini_root = Id::from_hex("ED50262FB66F0FE619F791BCD176F6DB").context("mini root")?;
    let manifest = Path::new("/home/liora/lanes/shared-ear-frankenmodel-20261214/corpus_full/manifest.tsv");

    configure_bounded_host_uploads(std::num::NonZeroUsize::new(1024 * 1024 * 1024).unwrap())?;

    println!("=== Stage 6: Wordless / Nonverbal Audio Depth Law & Mini Pass-0 Perception ===");
    let t0 = std::time::Instant::now();
    let store = read_model_pile_snapshot_read_only(pile)?;
    let (human_tr, human_te, human_valid) = load_human_speech_ro(&store, 15, 10)?;
    let (breeze_tr, breeze_te) = load_breeze_speech(manifest)?;
    println!(
        "Speech sources loaded read-only: human(valid={}, tr={}, te={}), breeze(tr={}, te={})",
        human_valid,
        human_tr.len(),
        human_te.len(),
        breeze_tr.len(),
        breeze_te.len()
    );
    ensure!(!human_tr.is_empty() && !human_te.is_empty(), "human speech split empty");
    ensure!(!breeze_tr.is_empty() && !breeze_te.is_empty(), "breeze speech split empty");

    // ── Build ALL Corpora & Verify Zero Clipping BEFORE Loading Models (fail-fast, Astra 8c0cf7df) ──
    let mut rng = Rng::new(20261215);
    let mut t6a_tr_pcm: Vec<(Vec<f32>, usize)> = Vec::new();
    let mut t6a_te_pcm: Vec<(Vec<f32>, usize)> = Vec::new();

    // Class 0: KnockTap (Train: 220..480 Hz, 2 or 4 taps; Test: 520..880 Hz, 3 or 5 taps)
    for i in 0..30 {
        let n = if i % 2 == 0 { 2 } else { 4 };
        t6a_tr_pcm.push((synth_knock(&mut rng, 220.0, 480.0, n, None, (0.24, 0.36)), 0));
    }
    for i in 0..20 {
        let n = if i % 2 == 0 { 3 } else { 5 };
        t6a_te_pcm.push((synth_knock(&mut rng, 520.0, 880.0, n, None, (0.24, 0.36)), 0));
    }
    // Class 1: GuitarChord (Train: keys C..F# [MIDI 48..54]; Test: keys G..B [MIDI 55..59])
    for i in 0..30 {
        let root = 48.0 + (i % 7) as f32;
        t6a_tr_pcm.push((synth_guitar_chord(&mut rng, root, i % 2 == 1), 1));
    }
    for i in 0..20 {
        let root = 55.0 + (i % 5) as f32;
        t6a_te_pcm.push((synth_guitar_chord(&mut rng, root, i % 2 == 1), 1));
    }
    // Class 2: BellChime (Train: 400..850 Hz; Test: 920..1650 Hz)
    for _ in 0..30 {
        t6a_tr_pcm.push((synth_bell_chime(&mut rng, 400.0, 850.0), 2));
    }
    for _ in 0..20 {
        t6a_te_pcm.push((synth_bell_chime(&mut rng, 920.0, 1650.0), 2));
    }
    // Class 3: RoomAmbient (Train: 50 Hz hum, 85..155 Hz fan; Test: 60 Hz hum, 165..290 Hz fan)
    for _ in 0..30 {
        t6a_tr_pcm.push((synth_room_ambient(&mut rng, false), 3));
    }
    for _ in 0..20 {
        t6a_te_pcm.push((synth_room_ambient(&mut rng, true), 3));
    }
    // Class 4: NonverbalVocal (Train: male F0 110..175 Hz; Test: female F0 195..290 Hz)
    for _ in 0..30 {
        t6a_tr_pcm.push((synth_nonverbal_vocal(&mut rng, 110.0, 175.0), 4));
    }
    for _ in 0..20 {
        t6a_te_pcm.push((synth_nonverbal_vocal(&mut rng, 195.0, 290.0), 4));
    }
    // Class 5: SpokenSpeech (50% real human chronological split + 50% unseen Breeze)
    for i in 0..15 {
        let raw = human_tr[i % human_tr.len()].clone();
        t6a_tr_pcm.push((finalize_room_clip(raw, &mut rng, true), 5));
    }
    for i in 0..15 {
        let raw = breeze_tr[(i * breeze_tr.len()) / 15].clone();
        t6a_tr_pcm.push((finalize_room_clip(raw, &mut rng, true), 5));
    }
    for i in 0..10 {
        let raw = human_te[i % human_te.len()].clone();
        t6a_te_pcm.push((finalize_room_clip(raw, &mut rng, true), 5));
    }
    for i in 0..10 {
        let raw = breeze_te[(i * breeze_te.len()) / 10].clone();
        t6a_te_pcm.push((finalize_room_clip(raw, &mut rng, true), 5));
    }

    // ── Build Task 6B Corpus: Major (0) vs Minor (1) Guitar Chords (Held-Out Keys!) ─
    let mut t6b_tr_pcm: Vec<(Vec<f32>, usize)> = Vec::new();
    let mut t6b_te_pcm: Vec<(Vec<f32>, usize)> = Vec::new();
    for key in 0..7 {
        for _ in 0..8 {
            let root = 48.0 + key as f32;
            t6b_tr_pcm.push((synth_guitar_chord(&mut rng, root, false), 0));
            t6b_tr_pcm.push((synth_guitar_chord(&mut rng, root, true), 1));
        }
    }
    for key in 0..5 {
        for _ in 0..8 {
            let root = 55.0 + key as f32;
            t6b_te_pcm.push((synth_guitar_chord(&mut rng, root, false), 0));
            t6b_te_pcm.push((synth_guitar_chord(&mut rng, root, true), 1));
        }
    }

    // ── Build Task 6C Corpus: Regular (0) vs Irregular (1) 4-Knock Rhythm ──
    // Strict holdout on BOTH wood resonance (220..480 vs 520..880 Hz) AND base IOI tempo
    // (Train: 210..275 ms vs Test: 315..385 ms, zero overlap! Astra 5237e6a5)
    let mut t6c_tr_pcm: Vec<(Vec<f32>, usize)> = Vec::new();
    let mut t6c_te_pcm: Vec<(Vec<f32>, usize)> = Vec::new();
    for _ in 0..40 {
        t6c_tr_pcm.push((synth_knock(&mut rng, 220.0, 480.0, 4, Some(false), (0.21, 0.275)), 0));
        t6c_tr_pcm.push((synth_knock(&mut rng, 220.0, 480.0, 4, Some(true), (0.21, 0.275)), 1));
    }
    for _ in 0..30 {
        t6c_te_pcm.push((synth_knock(&mut rng, 520.0, 880.0, 4, Some(false), (0.315, 0.385)), 0));
        t6c_te_pcm.push((synth_knock(&mut rng, 520.0, 880.0, 4, Some(true), (0.315, 0.385)), 1));
    }

    println!("\n=== Pre-Load Clip & RMS Integrity Verification (target -31.06 dBFS, 0 clipped allowed) ===");
    verify_unclipped_rms("6A_tr", &t6a_tr_pcm, 6)?;
    verify_unclipped_rms("6A_te", &t6a_te_pcm, 6)?;
    verify_unclipped_rms("6B_tr", &t6b_tr_pcm, 2)?;
    verify_unclipped_rms("6B_te", &t6b_te_pcm, 2)?;
    verify_unclipped_rms("6C_tr", &t6c_tr_pcm, 2)?;
    verify_unclipped_rms("6C_te", &t6c_te_pcm, 2)?;

    let col = open_model_collection(&store, col_h)?;
    let snap = snapshot_model_collection_for(&store, col)?;
    let ears = Ears::load(&snap, PromptLane::default())?;
    drop(snap);
    let ears_s = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    let mini = Arc::new(MiniModel::open_pass0_from_store(store, col_h, mini_root)?);
    let iso = mini.shared_ear_isometry()?;
    let image_id = mini.image_token_id();
    let mut mini_sess = MiniSession::with_global_kv_format(Arc::clone(&mini), KvFormat::Bf16);
    let mini_s = t1.elapsed().as_secs_f64();
    let device = burn::tensor::Device::<Bk>::default();
    println!(
        "Models loaded co-resident: Voxtral={ears_s:.1}s, MiniPass0+OrthoIso={mini_s:.1}s, embed_rms={:.5}",
        mini.embed_rms()
    );

    // ── Extract Features for All Three Tasks ────────────────────────────────
    let t_ext = std::time::Instant::now();
    let mut extract_all = |items: &[(Vec<f32>, usize)]| -> Result<(Vec<ClipFeats>, Vec<usize>)> {
        let mut feats = Vec::with_capacity(items.len());
        let mut labels = Vec::with_capacity(items.len());
        for (pcm, y) in items {
            feats.push(extract_clip_feats(&ears, &mut mini_sess, &iso, image_id, pcm)?);
            labels.push(*y);
        }
        Ok((feats, labels))
    };
    let (f6a_tr, y6a_tr) = extract_all(&t6a_tr_pcm)?;
    let (f6a_te, y6a_te) = extract_all(&t6a_te_pcm)?;
    let (f6b_tr, y6b_tr) = extract_all(&t6b_tr_pcm)?;
    let (f6b_te, y6b_te) = extract_all(&t6b_te_pcm)?;
    let (f6c_tr, y6c_tr) = extract_all(&t6c_tr_pcm)?;
    let (f6c_te, y6c_te) = extract_all(&t6c_te_pcm)?;
    let total_clips = f6a_tr.len() + f6a_te.len() + f6b_tr.len() + f6b_te.len() + f6c_tr.len() + f6c_te.len();
    println!(
        "Extracted all 15 arms on {total_clips} clips in {:.1}s ({:.1} ms/clip)",
        t_ext.elapsed().as_secs_f64(),
        t_ext.elapsed().as_secs_f64() * 1000.0 / total_clips as f64
    );

    // ── Evaluate All Arms Across 6A, 6B, 6C ────────────────────────────────
    type Getter = fn(&ClipFeats) -> &[f32];
    let arms: [(&str, Getter, bool); 16] = [
        ("DSP_8feat (0-GPU)", |f| &f.dsp, false),
        ("LogMel_128 (0-GPU)", |f| &f.mel, false),
        ("Vox_L4 (1280)", |f| &f.l4, false),
        ("Vox_L8 (1280)", |f| &f.l8, false),
        ("Vox_L16 (1280)", |f| &f.l16, false),
        ("Vox_L24 (1280)", |f| &f.l24, false),
        ("Vox_L32Pre (1280)", |f| &f.l32, false),
        ("Vox_L32Pre_Q4 (5120)", |f| &f.l32_q4, false),
        ("Vox_PostProj (3072)", |f| &f.post, false),
        ("Mini_P0(L32, K=4)", |f| &f.mini_l32_k4, false),
        ("Mini_P0(L32, K=8)", |f| &f.mini_l32_k8, false),
        ("Mini_P0(L32, K=16)*", |f| &f.mini_l32_k16, false),
        ("Mini_P0(L32, K=20)", |f| &f.mini_l32_k20, false),
        ("Mini_P0(L8, K=16)", |f| &f.mini_l8_k16, false),
        ("Mini_P0(L16, K=16)", |f| &f.mini_l16_k16, false),
        ("Shuffled-Label Ctrl", |f| &f.l32, true),
    ];

    println!("\n=== RESULTS TABLE (3 seeds: 42, 1337, 2026; * = exact drive b55641f3 wordless path) ===");
    println!(
        "{:<22} | {:>15} | {:>19} | {:>19}",
        "Arm", "6A 6-Cls OOD", "6B Maj/Min Keys", "6C Knock Rhythm"
    );
    println!("{}", "-".repeat(84));
    for (name, get, shuf) in arms {
        let a_tr: Vec<&[f32]> = f6a_tr.iter().map(get).collect();
        let a_te: Vec<&[f32]> = f6a_te.iter().map(get).collect();
        let (a_acc, a_sd, _) = eval_gpu_linear_probe(&device, &a_tr, &y6a_tr, &a_te, &y6a_te, 6, shuf);

        let b_tr: Vec<&[f32]> = f6b_tr.iter().map(get).collect();
        let b_te: Vec<&[f32]> = f6b_te.iter().map(get).collect();
        let (b_acc, _, b_auc) = eval_gpu_linear_probe(&device, &b_tr, &y6b_tr, &b_te, &y6b_te, 2, shuf);

        let c_tr: Vec<&[f32]> = f6c_tr.iter().map(get).collect();
        let c_te: Vec<&[f32]> = f6c_te.iter().map(get).collect();
        let (c_acc, _, c_auc) = eval_gpu_linear_probe(&device, &c_tr, &y6c_tr, &c_te, &y6c_te, 2, shuf);

        println!(
            "{:<22} | {:>5.1}% ± {:>4.1}% | {:>5.1}% (AUC {:>.3}) | {:>5.1}% (AUC {:>.3})",
            name,
            a_acc * 100.0,
            a_sd * 100.0,
            b_acc * 100.0,
            b_auc,
            c_acc * 100.0,
            c_auc
        );
    }

    // Also evaluate 6A binary Speech vs Non-Speech AUROC on L32Pre & Mini_P0(L32, K=16)
    let y6a_tr_sp: Vec<usize> = y6a_tr.iter().map(|&y| usize::from(y == 5)).collect();
    let y6a_te_sp: Vec<usize> = y6a_te.iter().map(|&y| usize::from(y == 5)).collect();
    println!("\n=== 6A-Sub: Speech vs All 5 Nonverbal Classes (Held-Out OOD) ===");
    for (name, get) in [
        ("DSP_8feat", (|f: &ClipFeats| &f.dsp[..]) as Getter),
        ("LogMel_128", |f| &f.mel),
        ("Vox_L8", |f| &f.l8),
        ("Vox_L16", |f| &f.l16),
        ("Vox_L32Pre", |f| &f.l32),
        ("Mini_P0(L32,K=16)", |f| &f.mini_l32_k16),
        ("Mini_P0(L8,K=16)", |f| &f.mini_l8_k16),
    ] {
        let a_tr: Vec<&[f32]> = f6a_tr.iter().map(get).collect();
        let a_te: Vec<&[f32]> = f6a_te.iter().map(get).collect();
        let (acc, _, auc) = eval_gpu_linear_probe(&device, &a_tr, &y6a_tr_sp, &a_te, &y6a_te_sp, 2, false);
        println!("  {:<20} Acc={:>5.1}%  AUROC={:.4}", name, acc * 100.0, auc);
    }

    // ── Task 6D + Direct Streaming `listen_with_prosody -> Mini_P0(K=16)` Pairing (Astra 5237e6a5) ──
    println!("\n=== Task 6D: Direct Streaming Ears::listen_with_prosody -> Mini_P0(K=16) Pairing & 100-Clip Hallucination Audit ===");
    let mut stream_tr_mini: Vec<Vec<f32>> = Vec::with_capacity(t6a_tr_pcm.len());
    let mut stream_te_mini: Vec<Vec<f32>> = Vec::with_capacity(t6a_te_pcm.len());
    let mut hallu_by_cls = [0usize; 6];
    let mut total_by_cls = [0usize; 6];
    let mut max_offline_stream_l32_diff = 0.0f32;

    for (idx, (pcm, _y)) in t6a_tr_pcm.iter().enumerate() {
        let mut l = ears.listen_with_prosody(480);
        let _ = l.push(pcm);
        let (_, pros) = l.finish_with_prosody();
        ensure!(pros.count == ACTIVE_FRAMES, "unexpected stream prosody count {}", pros.count);
        if idx < 10 {
            let s_pool = pool_mean_sd(&pros.frames, pros.count, VOXTRAL_ENC_DIM);
            for (a, b) in s_pool.iter().zip(&f6a_tr[idx].l32) {
                max_offline_stream_l32_diff = max_offline_stream_l32_diff.max((a - b).abs());
            }
        }
        stream_tr_mini.push(run_mini_wordless(&mut mini_sess, &iso, &pros.frames, pros.count, 16, image_id)?);
    }
    for (pcm, y) in &t6a_te_pcm {
        let mut l = ears.listen_with_prosody(480);
        let mut txt = l.push(pcm);
        let (tail, pros) = l.finish_with_prosody();
        txt.push_str(&tail);
        ensure!(pros.count == ACTIVE_FRAMES, "unexpected stream prosody count {}", pros.count);
        total_by_cls[*y] += 1;
        if !txt.trim().is_empty() {
            hallu_by_cls[*y] += 1;
        }
        stream_te_mini.push(run_mini_wordless(&mut mini_sess, &iso, &pros.frames, pros.count, 16, image_id)?);
    }
    let st_tr_refs: Vec<&[f32]> = stream_tr_mini.iter().map(|v| v.as_slice()).collect();
    let st_te_refs: Vec<&[f32]> = stream_te_mini.iter().map(|v| v.as_slice()).collect();
    let (st_acc, st_sd, _) = eval_gpu_linear_probe(&device, &st_tr_refs, &y6a_tr, &st_te_refs, &y6a_te, 6, false);
    let (st_sp_acc, _, st_sp_auc) =
        eval_gpu_linear_probe(&device, &st_tr_refs, &y6a_tr_sp, &st_te_refs, &y6a_te_sp, 2, false);
    println!(
        "  Streaming listen_with_prosody -> Mini_P0(L32, K=16): 6A_OOD={:.1}% ± {:.1}% | SpeechVsNon={:.1}% (AUC {:.4}) | max_offline_vs_stream_pool_diff={:.4}",
        st_acc * 100.0,
        st_sd * 100.0,
        st_sp_acc * 100.0,
        st_sp_auc,
        max_offline_stream_l32_diff
    );
    let class_names = ["KnockTap", "GuitarChord", "BellChime", "RoomAmbient", "NonverbalVocal", "SpokenSpeech"];
    for cls in 0..6 {
        println!(
            "  {:<15}: nonempty_transcript={}/{}",
            class_names[cls], hallu_by_cls[cls], total_by_cls[cls]
        );
    }

    // Real songbird WAVs (non-speech ting + music loop)
    for path_str in [
        "/home/liora/lanes/hearing/songbird/resources/ting.wav",
        "/home/liora/lanes/hearing/songbird/resources/loop.wav",
    ] {
        let p = Path::new(path_str);
        if let Ok(bytes) = std::fs::read(p) {
            if let Ok(pcm) = parse_wav_mono_16k(&bytes) {
                let mut l = ears.listen_with_prosody(480);
                let mut txt = l.push(&pcm);
                let (tail, pros) = l.finish_with_prosody();
                txt.push_str(&tail);
                println!(
                    "  real_wav {:<10}: dur={:.2}s frames={} transcript={:?}",
                    p.file_name().unwrap().to_string_lossy(),
                    pcm.len() as f32 / SR as f32,
                    pros.count,
                    txt.trim()
                );
            }
        }
    }

    println!("\nSTAGE6_NONVERBAL_OK");
    Ok(())
}
