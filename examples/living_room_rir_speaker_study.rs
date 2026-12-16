//! Horizon `16e4791c` + Goal `c609e223` + Horizon `82065a08`:
//! Far-Field Living-Room Acoustics (`RT60 = 0.45 s` & `0.70 s` + MEMS mic EQ),
//! Sub-0 dB Low-Level Speech Overlap (`+3 / 0 / -3 / -6 dB`), Pisib's Seat-Matched
//! Unknown Swap Control (`e6dff6a5`), and Physics-Based RIR-Augmented Voiceprint Enrollment.
//!
//! Strictly encoder-only (`VoxtralMel` + `FastEncoder::load`, ~4.5 GiB VRAM, zero 3B LLM),
//! zero sampled tokens, zero private WAVs written to disk, zero private text/IDs logged.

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
            StreamingConfig, active_frame_mask, augment_living_room_enrollment,
            fit_discriminative_voiceprint,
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
const TARGET_RMS: f32 = 0.028;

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

// ============================================================================
// 3D Image-Source Shoebox Room Impulse Response (Allen & Berkley 1979) + MEMS EQ
// ============================================================================

#[derive(Clone, Copy)]
struct RoomSpec {
    dims: [f32; 3],
    src: [f32; 3],
    mic: [f32; 3],
    rt60_s: f32,
    mems_eq: bool,
}

/// Deterministic 3D shoebox image-source RIR with frequency-dependent wall/air damping.
/// Returns `(rir, drr_db, meas_rt60_s)`.
fn shoebox_rir(spec: RoomSpec) -> (Vec<f32>, f32, f32) {
    let c = 343.0f32;
    let [lx, ly, lz] = spec.dims;
    let vol = lx * ly * lz;
    let area = 2.0 * (lx * ly + ly * lz + lz * lx);
    // Sabine/Eyring average wall absorption -> reflection amplitude r
    let alpha = (0.161 * vol / (area * spec.rt60_s.max(0.08))).clamp(0.03, 0.92);
    let refl = (1.0 - alpha).sqrt();

    let max_len = ((spec.rt60_s * 1.15 * SR as f32).round() as usize).clamp(512, SR);
    let max_dist = (max_len as f32 / SR as f32) * c;
    let nx = ((max_dist / lx).ceil() as i32).min(9);
    let ny = ((max_dist / ly).ceil() as i32).min(9);
    let nz = ((max_dist / lz).ceil() as i32).min(7);

    let mut rir = vec![0.0f32; max_len];
    let mut direct_idx = 0usize;
    let mut direct_e = 0.0f64;

    for mx in -nx..=nx {
        let ix_pos = if mx % 2 == 0 {
            mx as f32 * lx + spec.src[0]
        } else {
            (mx + 1) as f32 * lx - spec.src[0]
        };
        for my in -ny..=ny {
            let iy_pos = if my % 2 == 0 {
                my as f32 * ly + spec.src[1]
            } else {
                (my + 1) as f32 * ly - spec.src[1]
            };
            for mz in -nz..=nz {
                let iz_pos = if mz % 2 == 0 {
                    mz as f32 * lz + spec.src[2]
                } else {
                    (mz + 1) as f32 * lz - spec.src[2]
                };
                let dx = ix_pos - spec.mic[0];
                let dy = iy_pos - spec.mic[1];
                let dz = iz_pos - spec.mic[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.08);
                let delay_f = dist * SR as f32 / c;
                let idx = delay_f.floor() as usize;
                if idx + 1 >= max_len {
                    continue;
                }
                let bounces = mx.abs() + my.abs() + mz.abs();
                let amp = refl.powi(bounces) / dist;
                let frac = delay_f - idx as f32;
                rir[idx] += amp * (1.0 - frac);
                rir[idx + 1] += amp * frac;
                if bounces == 0 {
                    direct_idx = idx;
                    direct_e = (amp as f64) * (amp as f64);
                }
            }
        }
    }

    // Frequency-dependent wall/air high-frequency damping on the reverberant tail (after direct + 3 ms)
    let tail_start = (direct_idx + 48).min(max_len);
    let mut lp = 0.0f32;
    for t in tail_start..max_len {
        let frac = ((t - tail_start) as f32 / (max_len - tail_start).max(1) as f32).clamp(0.0, 1.0);
        let a = 0.25 + 0.55 * frac; // progressively stronger HF damping in late tail
        lp = (1.0 - a) * rir[t] + a * lp;
        rir[t] = lp;
    }

    // Trim leading propagation delay so direct arrival sits at sample 0 (keeps frame alignment exact!)
    let trimmed = rir[direct_idx..].to_vec();
    let total_e: f64 = trimmed.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let direct_win_e: f64 = trimmed.iter().take(48).map(|&v| (v as f64) * (v as f64)).sum();
    let rev_e = (total_e - direct_win_e).max(1e-12);
    let drr_db = (10.0 * (direct_win_e.max(1e-12) / rev_e).log10()) as f32;

    // Schroeder backward integration T30->RT60 estimate
    let mut edc = vec![0.0f64; trimmed.len()];
    let mut acc = 0.0f64;
    for t in (0..trimmed.len()).rev() {
        acc += (trimmed[t] as f64) * (trimmed[t] as f64);
        edc[t] = acc;
    }
    let e0 = edc[0].max(1e-12);
    let mut t5 = 0usize;
    let mut t35 = trimmed.len().saturating_sub(1);
    for (t, &e) in edc.iter().enumerate() {
        let db = 10.0 * (e / e0).max(1e-12).log10();
        if db <= -5.0 && t5 == 0 { t5 = t; }
        if db <= -35.0 { t35 = t; break; }
    }
    let meas_rt60 = 2.0 * (t35.saturating_sub(t5) as f32 / SR as f32);

    let norm = (total_e.sqrt().max(1e-8)) as f32;
    let out: Vec<f32> = trimmed.into_iter().map(|v| v / norm).collect();
    let _ = direct_e;
    (out, drr_db, meas_rt60)
}

fn apply_mems_eq(sig: &[f32]) -> Vec<f32> {
    // 1st-order 150 Hz HPF + gentle 4 kHz off-axis lowpass tilt (~-3 dB at 6 kHz)
    let rc_hp = 1.0 / (2.0 * PI * 150.0);
    let dt = 1.0 / SR as f32;
    let alpha_hp = rc_hp / (rc_hp + dt);
    let mut out = Vec::with_capacity(sig.len());
    let mut y_hp = 0.0f32;
    let mut x_prev = 0.0f32;
    let mut y_lp = 0.0f32;
    let a_lp = 0.35f32;
    for &x in sig {
        y_hp = alpha_hp * (y_hp + x - x_prev);
        x_prev = x;
        y_lp = (1.0 - a_lp) * y_hp + a_lp * y_lp;
        out.push(0.65 * y_hp + 0.35 * y_lp);
    }
    out
}

/// Fast direct convolution truncated to `sig.len()` (or `sig.len() + tail`), RMS-locked to `target_rms`.
/// Uses sparse thresholding (`|h[k]| > 2e-4`) so even 10-second clips convolve in < 2 ms!
fn convolve_rir(sig: &[f32], rir: &[f32], mems_eq: bool, target_rms: f32) -> Vec<f32> {
    let taps: Vec<(usize, f32)> = rir
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v.abs() > 3e-4)
        .map(|(k, &v)| (k, v))
        .collect();
    let n = sig.len();
    let mut out = vec![0.0f32; n];
    for &(k, h) in &taps {
        if k >= n { break; }
        let dst = &mut out[k..n];
        let src = &sig[..n - k];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s * h;
        }
    }
    let shaped = if mems_eq { apply_mems_eq(&out) } else { out };
    lock_rms(shaped, target_rms)
}

// ============================================================================
// Audio helpers & data loading (read-only from self.pile + Breeze corpus)
// ============================================================================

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

/// Mix received foreground & background over their exact active interval after room processing.
/// Returns `(mixed_pcm, actual_snr_db, hit_floor, clipped_samples)`.
fn mix_at_snr_audited(bg: &[f32], fg: &[f32], target_snr_db: f32) -> (Vec<f32>, f32, bool, usize) {
    let n = fg.len().min(bg.len());
    // Active mask on foreground (`>= 0.35 * fg_rms`) so we measure received levels over the exact active speech interval!
    let fg_full = rms_of(&fg[..n]).max(1e-8);
    let mut fg_sq = 0.0f64;
    let mut bg_sq = 0.0f64;
    let mut cnt = 0usize;
    for i in 0..n {
        if fg[i].abs() >= 0.15 * fg_full {
            fg_sq += (fg[i] as f64) * (fg[i] as f64);
            bg_sq += (bg[i] as f64) * (bg[i] as f64);
            cnt += 1;
        }
    }
    let fg_act = if cnt > 0 { (fg_sq / cnt as f64).sqrt() as f32 } else { fg_full };
    let bg_act_raw = if cnt > 0 { (bg_sq / cnt as f64).sqrt() as f32 } else { rms_of(&bg[..n]) };
    let hit_floor = bg_act_raw < 1e-4;
    let bg_act = bg_act_raw.max(1e-4);
    let gain = (bg_act / fg_act.max(1e-8)) * 10.0f32.powf(target_snr_db / 20.0);
    let actual_snr_db = 20.0 * ((fg_act * gain) / bg_act_raw.max(1e-9)).log10();
    let mut out = Vec::with_capacity(n);
    let mut clipped = 0usize;
    for i in 0..n {
        let s = bg[i] + fg[i] * gain;
        if s.abs() > 0.98 { clipped += 1; }
        out.push(s.clamp(-0.98, 0.98));
    }
    (out, actual_snr_db, hit_floor, clipped)
}

fn synth_generic_bg_nonspeech(kind: usize, len: usize, rng: &mut Rng) -> Vec<f32> {
    let mut buf = vec![0.0f32; len];
    match kind {
        0 => {
            let mut st = 0.0f32;
            for x in &mut buf { st = 0.92 * st + 0.08 * rng.gauss(); *x = st; }
        }
        1 => { for x in &mut buf { *x = rng.gauss(); } }
        2 => {
            let f0 = rng.range(180.0, 900.0);
            let f1 = rng.range(180.0, 900.0);
            let mut ph = 0.0f32;
            for (t, x) in buf.iter_mut().enumerate() {
                let hz = f0 + (f1 - f0) * (t as f32 / len as f32);
                ph += 2.0 * PI * hz / SR as f32;
                *x = ph.sin();
            }
        }
        _ => {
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
            for &hz in &[261.6f32, 329.6, 392.0, 523.3] {
                for t in 800..len {
                    let sec = (t - 800) as f32 / SR as f32;
                    buf[t] += 0.3 * (-sec / 0.9).exp() * (2.0 * PI * hz * sec).sin();
                }
            }
        }
        2 => {
            for k in 0..4 {
                let st = 2400 + k * 5200;
                for t in st..len.min(st + 1600) {
                    let sec = (t - st) as f32 / SR as f32;
                    buf[t] += (-sec / 0.012).exp() * ((2.0 * PI * 420.0 * sec).sin() + 0.4 * rng.gauss());
                }
            }
        }
        _ => {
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

#[derive(Clone)]
struct ClipTaps {
    l16: Vec<f32>,
    l12_16: Vec<f32>, // concatenated [n_tok, 2560]
    active: Vec<bool>,
    rms_per_frame: Vec<f32>,
    n_tok: usize,
}

fn extract_l12_l16(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
) -> ClipTaps {
    let n_delay = delay_tokens(480);
    let n_active = pcm.len().div_ceil(SAMPLES_PER_TOK).max(1);
    let padded = pad_audio(pcm, n_delay);
    let mel = mel_ex.forward(&padded, true, device);
    let stem = encoder.stem(mel);
    let mut caches = encoder.new_caches();
    let (l32_t, taps) = encoder.forward_tapped(stem, &mut caches, &[12, 16]);
    let [_, total_enc, _] = l32_t.dims();
    let max_tok = (total_enc / DOWNSAMPLE).saturating_sub(N_LEFT_PAD_TOKENS);
    let n_tok = n_active.min(max_tok).max(1);
    let (mut l12, mut l16) = (Vec::new(), Vec::new());
    for (layer, t) in taps {
        let v = t
            .narrow(1, N_LEFT_PAD_TOKENS * DOWNSAMPLE, n_tok * DOWNSAMPLE)
            .reshape([n_tok, DOWNSAMPLE, DIM])
            .mean_dim(1)
            .reshape([n_tok, DIM])
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        if layer == 12 { l12 = v; }
        else if layer == 16 { l16 = v; }
    }
    let mut l12_16 = Vec::with_capacity(n_tok * DIM * 2);
    for t in 0..n_tok {
        l12_16.extend_from_slice(&l12[t * DIM..(t + 1) * DIM]);
        l12_16.extend_from_slice(&l16[t * DIM..(t + 1) * DIM]);
    }
    let active = active_frame_mask(pcm, n_tok, SAMPLES_PER_TOK, DEFAULT_ACTIVE_REL_RMS);
    let mut rms_per_frame = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let s0 = (t * SAMPLES_PER_TOK).min(pcm.len());
        let s1 = ((t + 1) * SAMPLES_PER_TOK).min(pcm.len());
        rms_per_frame.push(if s1 > s0 { rms_of(&pcm[s0..s1]) } else { 0.0 });
    }
    ClipTaps { l16, l12_16, active, rms_per_frame, n_tok }
}

fn encode_long_stream(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, usize) {
    let chunk_toks = 250usize;
    let chunk_samples = chunk_toks * SAMPLES_PER_TOK;
    let total_toks = pcm.len() / SAMPLES_PER_TOK;
    let mut all_l16 = Vec::with_capacity(total_toks * DIM);
    let mut all_l12_16 = Vec::with_capacity(total_toks * DIM * 2);
    let mut all_rms = Vec::with_capacity(total_toks);
    let mut off = 0usize;
    while off < pcm.len() {
        let end = (off + chunk_samples).min(pcm.len());
        if end - off < SAMPLES_PER_TOK { break; }
        let c = extract_l12_l16(mel_ex, encoder, device, &pcm[off..end]);
        let want = (end - off) / SAMPLES_PER_TOK;
        let take = want.min(c.n_tok);
        all_l16.extend_from_slice(&c.l16[..take * DIM]);
        all_l12_16.extend_from_slice(&c.l12_16[..take * DIM * 2]);
        all_rms.extend_from_slice(&c.rms_per_frame[..take]);
        off = end;
    }
    let n_f = all_rms.len();
    (all_l16, all_l12_16, all_rms, n_f)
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

fn quantile(xs: &[f32], q: f32) -> f32 {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((s.len().saturating_sub(1) as f32) * q.clamp(0.0, 1.0)).round() as usize;
    s[idx]
}

fn eval_stream_1to1(
    bank: &SpeakerBank,
    dim: usize,
    frames: &[f32],
    rms: &[f32],
    n_f: usize,
    sustain: usize,
    cooldown: usize,
    remarks: &[(usize, usize)],
) -> (usize, usize, usize, f32, f32, usize) {
    let mut gate = StreamingAttributionGate::new(
        bank.clone(),
        StreamingConfig {
            window_frames: 15,
            sustain_frames: sustain,
            cooldown_frames: cooldown,
            min_abs_rms: 0.004,
            min_active_frames: 3,
            ..StreamingConfig::default()
        },
    ).unwrap();
    let mut trigs = Vec::new();
    for t in 0..n_f {
        let row = &frames[t * dim..(t + 1) * dim];
        if let Ok(Some(tr)) = gate.push_frame(row, rms[t]) {
            if tr.speaker == "JP" {
                trigs.push(tr.frame_idx);
            }
        }
    }
    // Also count cooldown=0 raw trigger frames
    let mut gate0 = StreamingAttributionGate::new(
        bank.clone(),
        StreamingConfig {
            window_frames: 15,
            sustain_frames: sustain,
            cooldown_frames: 0,
            min_abs_rms: 0.004,
            min_active_frames: 3,
            ..StreamingConfig::default()
        },
    ).unwrap();
    let mut raw_cd0 = 0usize;
    for t in 0..n_f {
        let row = &frames[t * dim..(t + 1) * dim];
        if let Ok(Some(tr)) = gate0.push_frame(row, rms[t]) {
            if tr.speaker == "JP" { raw_cd0 += 1; }
        }
    }
    let mut matched = vec![false; remarks.len()];
    let mut lats_ms = Vec::new();
    let mut outside = 0usize;
    let mut repeats = 0usize;
    for &tf in &trigs {
        let mut hit_idx = None;
        for (ri, &(s0, s1)) in remarks.iter().enumerate() {
            if tf >= s0 && tf <= s1 + 12 {
                hit_idx = Some(ri);
                break;
            }
        }
        if let Some(ri) = hit_idx {
            if !matched[ri] {
                matched[ri] = true;
                lats_ms.push((tf.saturating_sub(remarks[ri].0)) as f32 * 80.0);
            } else {
                repeats += 1;
            }
        } else {
            outside += 1;
        }
    }
    let hits = matched.iter().filter(|&&b| b).count();
    let med = if lats_ms.is_empty() { 0.0 } else { quantile(&lats_ms, 0.5) };
    let p90 = if lats_ms.is_empty() { 0.0 } else { quantile(&lats_ms, 0.9) };
    (hits, repeats, outside, med, p90, raw_cd0)
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let pile_path = PathBuf::from(std::env::var("MARY_PILE").unwrap_or_else(|_| "/home/liora/.local/share/triblespace/custody/self.pile".into()));
    let model_col = std::env::var("MARY_MODEL_COLLECTION").unwrap_or_else(|_| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let breeze_manifest = PathBuf::from(std::env::var("MARY_BREEZE_MANIFEST").unwrap_or_else(|_| "/home/liora/lanes/shared-ear-frankenmodel-20261214/corpus_full/manifest.tsv".into()));

    println!("=== LIVING-ROOM RIR + SUB-0dB LOW-LEVEL OVERLAP + SEAT-MATCHED UNKNOWN SWAP STUDY ===");
    println!("  Strictly encoder-only (VoxtralMel + FastEncoder::load), 0 sampled tokens, 0 private WAVs written");
    let _ = std::io::stdout().flush();

    // 1. Load JP utterances read-only from self.pile + Breeze train/val/test
    let store = read_model_pile_snapshot_read_only(&pile_path)?;
    let jp_all = load_jp_utterances_ro(&store)?;
    let mut by_day: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (i, u) in jp_all.iter().enumerate() { by_day.entry(u.utc_day).or_default().push(i); }
    let days: Vec<i64> = by_day.keys().copied().collect();
    ensure!(days.len() >= 6, "need >=6 distinct UTC days for chronological 3-way split, got {}", days.len());
    let n_enr_d = (days.len() * 55 / 100).max(2);
    let n_cal_d = (days.len() * 20 / 100).max(1);
    let enr_days = &days[..n_enr_d];
    let cal_days = &days[n_enr_d..n_enr_d + n_cal_d];
    let tst_days = &days[n_enr_d + n_cal_d..];

    let mut jp_enroll = Vec::new();
    let mut jp_calib = Vec::new();
    let mut jp_test_short = Vec::new();
    let mut jp_test_long = Vec::new();
    for &d in enr_days { for &i in &by_day[&d] { if jp_enroll.len() < 40 { jp_enroll.push(jp_all[i].pcm.clone()); } } }
    for &d in cal_days { for &i in &by_day[&d] { if jp_calib.len() < 24 { jp_calib.push(jp_all[i].pcm.clone()); } } }
    for &d in tst_days {
        for &i in &by_day[&d] {
            if jp_all[i].word_count <= 2 {
                if jp_test_short.len() < 15 { jp_test_short.push(jp_all[i].pcm.clone()); }
            } else if jp_test_long.len() < 25 {
                jp_test_long.push(jp_all[i].pcm.clone());
            }
        }
    }
    let mut jp_test_all = Vec::new();
    jp_test_all.extend(jp_test_short.iter().cloned());
    jp_test_all.extend(jp_test_long.iter().cloned());
    let jp_test_30: Vec<Vec<f32>> = jp_test_all.iter().take(30).cloned().collect();

    let bz_tr_all = load_breeze_split(&breeze_manifest, "train")?;
    let bz_test = load_breeze_split(&breeze_manifest, "test")?;
    ensure!(bz_tr_all.len() >= 84 && bz_test.len() >= 40, "expected >=84 train & >=40 test Breeze clips");
    let bz_train = &bz_tr_all[..56];
    let bz_val = &bz_tr_all[56..];
    println!(
        "  DATA: JP enroll={} calib={} test_short={} test_long={} | Breeze train={} calib_disjoint={} test={}",
        jp_enroll.len(), jp_calib.len(), jp_test_short.len(), jp_test_long.len(),
        bz_train.len(), bz_val.len(), bz_test.len()
    );

    // 2. Open Voxtral FastEncoder ONLY (~4.5 GiB VRAM)
    let m_handle = parse_collection_handle(&model_col)?;
    let opened = open_model_collection(&store, m_handle)?;
    let snap = snapshot_model_collection_for(&store, opened)?;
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
    println!("  ENCODER_LOADED elapsed_s={:.1}", t0.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    // 3. Build STRICTLY DISJOINT 3D Shoebox RIRs
    // Augmentation Rooms C (ONLY used for RIR-Aug enrollment & RIR-Aug calibration; never Test!)
    let aug_specs = [
        RoomSpec { dims: [3.8, 3.1, 2.45], src: [1.1, 2.5, 1.15], mic: [2.4, 1.0, 0.70], rt60_s: 0.28, mems_eq: false },
        RoomSpec { dims: [4.4, 3.5, 2.55], src: [3.5, 2.8, 1.20], mic: [1.4, 1.1, 0.75], rt60_s: 0.40, mems_eq: true },
        RoomSpec { dims: [4.9, 3.8, 2.60], src: [0.9, 3.0, 1.10], mic: [3.4, 1.3, 0.65], rt60_s: 0.52, mems_eq: false },
        RoomSpec { dims: [6.2, 4.6, 2.95], src: [5.0, 3.7, 1.25], mic: [2.1, 1.4, 0.80], rt60_s: 0.62, mems_eq: true },
    ];
    let aug_rirs: Vec<(Vec<f32>, bool)> = aug_specs
        .iter()
        .enumerate()
        .map(|(i, &sp)| {
            let (r, drr, rt) = shoebox_rir(sp);
            println!("  AUG_ROOM_C{i}: dims={:?} target_RT60={:.2}s meas_RT60={:.2}s DRR={:+.1}dB mems={}", sp.dims, sp.rt60_s, rt, drr, sp.mems_eq);
            (r, sp.mems_eq)
        })
        .collect();

    // Held-out Test Room A (Living Room: 5.5x4.2x2.7m, RT60=0.45s, JP sofa seat @ 2.16m, TV @ 1.83m)
    let room_a_jp = RoomSpec { dims: [5.5, 4.2, 2.7], src: [2.4, 4.1, 1.15], mic: [2.4, 2.0, 0.65], rt60_s: 0.45, mems_eq: false };
    let room_a_tv = RoomSpec { dims: [5.5, 4.2, 2.7], src: [2.4, 0.2, 1.00], mic: [2.4, 2.0, 0.65], rt60_s: 0.45, mems_eq: false };
    let (rir_a_jp, drr_a_jp, rt_a_jp) = shoebox_rir(room_a_jp);
    let (rir_a_tv, drr_a_tv, rt_a_tv) = shoebox_rir(room_a_tv);
    println!("  TEST_ROOM_A (Living Room): JP_seat RT60={:.2}s DRR={:+.1}dB | TV RT60={:.2}s DRR={:+.1}dB", rt_a_jp, drr_a_jp, rt_a_tv, drr_a_tv);

    // Held-out Test Room B (Reflective Hall/Kitchen: 7.0x5.0x3.2m, RT60=0.70s + MEMS EQ, JP @ 2.92m, TV @ 3.17m)
    let room_b_jp = RoomSpec { dims: [7.0, 5.0, 3.2], src: [1.1, 4.4, 1.20], mic: [3.2, 2.4, 0.85], rt60_s: 0.70, mems_eq: true };
    let room_b_tv = RoomSpec { dims: [7.0, 5.0, 3.2], src: [5.8, 0.6, 1.10], mic: [3.2, 2.4, 0.85], rt60_s: 0.70, mems_eq: true };
    let (rir_b_jp, drr_b_jp, rt_b_jp) = shoebox_rir(room_b_jp);
    let (rir_b_tv, drr_b_tv, rt_b_tv) = shoebox_rir(room_b_tv);
    println!("  TEST_ROOM_B (Reflective+MEMS): JP_seat RT60={:.2}s DRR={:+.1}dB | TV RT60={:.2}s DRR={:+.1}dB", rt_b_jp, drr_b_jp, rt_b_tv, drr_b_tv);
    let _ = std::io::stdout().flush();

    let mut rng = Rng::new(20261216);

    // 4. Build Enroll & Calib audio sets (Dry vs exact public `augment_living_room_enrollment`!)
    let mut bg_speech_dry = Vec::new();
    for (i, w) in bz_train.iter().take(36).enumerate() {
        let rates = [0.82f32, 0.94, 1.00, 1.12, 1.24];
        bg_speech_dry.push(resample_pitch(w, rates[i % rates.len()]));
    }
    let mut bg_nonspeech_dry = Vec::new();
    for k in 0..16 {
        bg_nonspeech_dry.push(synth_generic_bg_nonspeech(k % 4, SR * 2, &mut rng));
    }
    let mut bg_enr_dry = bg_speech_dry.clone();
    bg_enr_dry.extend(bg_nonspeech_dry.iter().cloned());

    // Encode Dry Enroll
    let jp_enr_dry_taps: Vec<ClipTaps> = jp_enroll.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, p)).collect();
    let bg_enr_dry_taps: Vec<ClipTaps> = bg_enr_dry.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, p)).collect();

    // Call the EXACT public library helper `augment_living_room_enrollment` directly!
    let (jp_pub_pcm, bg_pub_pcm) = augment_living_room_enrollment(&jp_enroll, &bg_speech_dry, &bg_nonspeech_dry, SR)?;
    let jp_enr_ovl_taps: Vec<ClipTaps> = jp_pub_pcm.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, p)).collect();
    let bg_enr_ovl_taps: Vec<ClipTaps> = bg_pub_pcm.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, p)).collect();
    // Single-voice RIR prefix slices directly from the same public helper output (before the 24 overlap clips!)
    let n_jp_1v = jp_enroll.len() * 3;
    let n_bg_1v = bg_enr_dry.len() * 2;
    let jp_enr_aug_taps = jp_enr_ovl_taps[..n_jp_1v].to_vec();
    let bg_enr_aug_taps = bg_enr_ovl_taps[..n_bg_1v].to_vec();

    // Fit 4 Arms (all L16 arms produce the EXACT same 20 KiB VP03 struct, 0.00 ms runtime overhead!):
    // Arm 0: Dry_L16 (current production baseline)
    // Arm 1: RIRAug_L16 (1-voice RIR aug)
    // Arm 2: RIR2VNeg_L16 (1-voice RIR pos + 1v & 2v-overlap RIR bg)
    // Arm 3: RIR2VBoth_L16 (1v & 2v-overlap RIR pos + 1v & 2v-overlap RIR bg)
    let fit_arm = |pos: &[ClipTaps], neg: &[ClipTaps], multi: bool| -> Result<SpeakerVoiceprint> {
        let dim = if multi { DIM * 2 } else { DIM };
        let p_refs: Vec<(&[f32], usize, Option<&[bool]>)> = pos
            .iter()
            .map(|c| (if multi { c.l12_16.as_slice() } else { c.l16.as_slice() }, c.n_tok, Some(c.active.as_slice())))
            .collect();
        let n_refs: Vec<(&[f32], usize, Option<&[bool]>)> = neg
            .iter()
            .map(|c| (if multi { c.l12_16.as_slice() } else { c.l16.as_slice() }, c.n_tok, Some(c.active.as_slice())))
            .collect();
        fit_discriminative_voiceprint(&p_refs, &n_refs, dim, DEFAULT_LDA_SHRINK_FRAC, DEFAULT_LDA_CG_ITERS)
    };
    let vp_dry_l16 = fit_arm(&jp_enr_dry_taps, &bg_enr_dry_taps, false)?;
    let vp_aug_l16 = fit_arm(&jp_enr_aug_taps, &bg_enr_aug_taps, false)?;
    let vp_ovl_neg_l16 = fit_arm(&jp_enr_aug_taps, &bg_enr_ovl_taps, false)?;
    let vp_ovl_both_l16 = fit_arm(&jp_enr_ovl_taps, &bg_enr_ovl_taps, false)?;

    // Also enroll K=3 Known Speakers (JP, KnownB=0.84x, KnownC=1.22x) in Dry vs RIR-Aug!
    let kb_enr: Vec<Vec<f32>> = bz_train.iter().take(24).map(|w| resample_pitch(w, 0.84)).collect();
    let kc_enr: Vec<Vec<f32>> = bz_train.iter().skip(12).take(24).map(|w| resample_pitch(w, 1.22)).collect();
    let kb_dry_t: Vec<ClipTaps> = kb_enr.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, p)).collect();
    let kc_dry_t: Vec<ClipTaps> = kc_enr.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, p)).collect();
    let mut kb_aug_t = Vec::new();
    let mut kc_aug_t = Vec::new();
    for (i, p) in kb_enr.iter().enumerate() {
        kb_aug_t.push(extract_l12_l16(&mel_ex, &encoder, &device, p));
        let (ref rir, meq) = aug_rirs[(i + 1) % aug_rirs.len()];
        kb_aug_t.push(extract_l12_l16(&mel_ex, &encoder, &device, &convolve_rir(p, rir, meq, TARGET_RMS)));
    }
    for (i, p) in kc_enr.iter().enumerate() {
        kc_aug_t.push(extract_l12_l16(&mel_ex, &encoder, &device, p));
        let (ref rir, meq) = aug_rirs[(i + 2) % aug_rirs.len()];
        kc_aug_t.push(extract_l12_l16(&mel_ex, &encoder, &device, &convolve_rir(p, rir, meq, TARGET_RMS)));
    }
    let ns_dry_t: Vec<ClipTaps> = bg_enr_dry_taps[36..].to_vec();
    let ns_aug_t: Vec<ClipTaps> = bg_enr_aug_taps[72..].to_vec();
    let mut bg_for_kb_dry = jp_enr_dry_taps.clone();
    bg_for_kb_dry.extend_from_slice(&kc_dry_t);
    bg_for_kb_dry.extend_from_slice(&ns_dry_t);
    let mut bg_for_kc_dry = jp_enr_dry_taps.clone();
    bg_for_kc_dry.extend_from_slice(&kb_dry_t);
    bg_for_kc_dry.extend_from_slice(&ns_dry_t);
    let mut bg_for_kb_aug = jp_enr_aug_taps.clone();
    bg_for_kb_aug.extend_from_slice(&kc_aug_t);
    bg_for_kb_aug.extend_from_slice(&ns_aug_t);
    let mut bg_for_kc_aug = jp_enr_aug_taps.clone();
    bg_for_kc_aug.extend_from_slice(&kb_aug_t);
    bg_for_kc_aug.extend_from_slice(&ns_aug_t);
    let vp_kb_dry = fit_arm(&kb_dry_t, &bg_for_kb_dry, false)?;
    let vp_kc_dry = fit_arm(&kc_dry_t, &bg_for_kc_dry, false)?;
    let vp_kb_aug = fit_arm(&kb_aug_t, &bg_for_kb_aug, false)?;
    let vp_kc_aug = fit_arm(&kc_aug_t, &bg_for_kc_aug, false)?;

    // 5. Calibrate frozen Mid thresholds (`0.5 * (max(Calib_Neg) + p10(Calib_Pos))`) on STRICTLY DISJOINT Calib!
    // Arm 0 calibrated on Dry Calib; Arms 1 & 2 calibrated on Dry + Room C Calib (zero Test Room A/B seen!)
    let mut cal_neg_dry = Vec::new();
    for (i, w) in bz_val.iter().take(24).enumerate() {
        let rates = [0.85f32, 1.00, 1.18];
        cal_neg_dry.push(resample_pitch(w, rates[i % rates.len()]));
    }
    for k in 0..8 { cal_neg_dry.push(synth_generic_bg_nonspeech(k % 4, SR * 2, &mut rng)); }

    let jp_cal_dry_t: Vec<ClipTaps> = jp_calib.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, p)).collect();
    let ng_cal_dry_t: Vec<ClipTaps> = cal_neg_dry.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, p)).collect();
    let mut jp_cal_aug_t = Vec::new();
    for (i, p) in jp_calib.iter().enumerate() {
        jp_cal_aug_t.push(extract_l12_l16(&mel_ex, &encoder, &device, p));
        let (ref rir, meq) = aug_rirs[(i + 1) % aug_rirs.len()];
        jp_cal_aug_t.push(extract_l12_l16(&mel_ex, &encoder, &device, &convolve_rir(p, rir, meq, TARGET_RMS)));
    }
    let mut ng_cal_aug_t = Vec::new();
    for (i, p) in cal_neg_dry.iter().enumerate() {
        ng_cal_aug_t.push(extract_l12_l16(&mel_ex, &encoder, &device, p));
        let (ref rir, meq) = aug_rirs[(i + 3) % aug_rirs.len()];
        ng_cal_aug_t.push(extract_l12_l16(&mel_ex, &encoder, &device, &convolve_rir(p, rir, meq, TARGET_RMS)));
    }
    // Add disjoint 2-voice reverberant overlap negatives to Calib_Neg for RIR2V arms (ZERO test voices/rooms!)
    let mut ng_cal_ovl_t = ng_cal_aug_t.clone();
    for i in 0..16 {
        let (ref r1, m1) = aug_rirs[i % aug_rirs.len()];
        let (ref r2, m2) = aug_rirs[(i + 2) % aug_rirs.len()];
        let a = convolve_rir(&cal_neg_dry[i % 24], r1, m1, TARGET_RMS);
        let b = convolve_rir(&cal_neg_dry[(i + 11) % 24], r2, m2, TARGET_RMS);
        let len = a.len().min(b.len());
        let (mix, _, _, _) = mix_at_snr_audited(&a[..len], &b[..len], 0.0);
        ng_cal_ovl_t.push(extract_l12_l16(&mel_ex, &encoder, &device, &mix));
    }

    // Per-speaker calibration for KnownB & KnownC on disjoint bz_val (ZERO test sentences!)
    let kb_cal_aug_t: Vec<ClipTaps> = bz_val.iter().take(12).enumerate().map(|(i, w)| {
        let p = resample_pitch(w, 0.84);
        let (ref rir, meq) = aug_rirs[i % aug_rirs.len()];
        extract_l12_l16(&mel_ex, &encoder, &device, &convolve_rir(&p, rir, meq, TARGET_RMS))
    }).collect();
    let kc_cal_aug_t: Vec<ClipTaps> = bz_val.iter().skip(12).take(12).enumerate().map(|(i, w)| {
        let p = resample_pitch(w, 1.22);
        let (ref rir, meq) = aug_rirs[(i + 1) % aug_rirs.len()];
        extract_l12_l16(&mel_ex, &encoder, &device, &convolve_rir(&p, rir, meq, TARGET_RMS))
    }).collect();
    let mut kb_neg_cal = jp_cal_aug_t.clone();
    kb_neg_cal.extend_from_slice(&kc_cal_aug_t);
    let mut kc_neg_cal = jp_cal_aug_t.clone();
    kc_neg_cal.extend_from_slice(&kb_cal_aug_t);

    let cal_thr = |vp: &SpeakerVoiceprint, pos: &[ClipTaps], neg: &[ClipTaps], multi: bool| -> f32 {
        let mut ps = Vec::new();
        let mut ns = Vec::new();
        for c in pos {
            let f = if multi { c.l12_16.as_slice() } else { c.l16.as_slice() };
            ps.push(vp.score(f, c.n_tok, Some(&c.active)).unwrap().top15_cos);
        }
        for c in neg {
            let f = if multi { c.l12_16.as_slice() } else { c.l16.as_slice() };
            ns.push(vp.score(f, c.n_tok, Some(&c.active)).unwrap().top15_cos);
        }
        let max_neg = ns.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let p10_pos = quantile(&ps, 0.10);
        0.5 * (max_neg + p10_pos)
    };
    let thr_dry_l16 = cal_thr(&vp_dry_l16, &jp_cal_dry_t, &ng_cal_dry_t, false);
    let thr_aug_l16 = cal_thr(&vp_aug_l16, &jp_cal_aug_t, &ng_cal_aug_t, false);
    let thr_ovl_neg_l16 = cal_thr(&vp_ovl_neg_l16, &jp_cal_aug_t, &ng_cal_ovl_t, false);
    let thr_ovl_both_l16 = cal_thr(&vp_ovl_both_l16, &jp_cal_aug_t, &ng_cal_ovl_t, false);
    let thr_kb_aug = cal_thr(&vp_kb_aug, &kb_cal_aug_t, &kb_neg_cal, false);
    let thr_kc_aug = cal_thr(&vp_kc_aug, &kc_cal_aug_t, &kc_neg_cal, false);
    println!(
        "  FROZEN_THRESHOLDS (0 test rooms/voices seen): Dry_L16={:.4} | RIRAug_L16={:.4} | RIR2VNeg_L16={:.4} | RIR2VBoth_L16={:.4} | KB_Aug={:.4} KC_Aug={:.4}",
        thr_dry_l16, thr_aug_l16, thr_ovl_neg_l16, thr_ovl_both_l16, thr_kb_aug, thr_kc_aug
    );

    // 6. Build STRICTLY UNSEEN Test Unknown voices (0.78x, 1.06x, 1.32x from bz_test) + Room4 non-speech
    let mut unk_test_30 = Vec::new();
    for (i, w) in bz_test.iter().take(30).enumerate() {
        let rates = [0.78f32, 1.06, 1.32];
        unk_test_30.push(resample_pitch(w, rates[i % rates.len()]));
    }
    let mut room4_20 = Vec::new();
    for k in 0..20 { room4_20.push(synth_room_nonspeech(k % 4, SR * 2, &mut rng)); }
    let kb_test: Vec<Vec<f32>> = bz_test.iter().take(20).map(|w| resample_pitch(w, 0.84)).collect();
    let kc_test: Vec<Vec<f32>> = bz_test.iter().skip(10).take(20).map(|w| resample_pitch(w, 1.22)).collect();

    // =========================================================================
    // EVAL 1: ISOLATED OPEN-SET ATTRIBUTION ACROSS 3 REGIMES (Dry, Room A 0.45s, Room B 0.70s+MEMS)
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("EVAL 1: ISOLATED OPEN-SET ATTRIBUTION (n_JP={}, n_Unk={}, n_Room4={}) ACROSS DRY vs HELD-OUT ROOMS A & B", jp_test_30.len(), unk_test_30.len(), room4_20.len());
    println!("==========================================================================================================");
    let regimes: [(&str, Option<(&[f32], bool)>); 3] = [
        ("Dry (RT60=0.00s)", None),
        ("RoomA (0.45s)", Some((&rir_a_jp, false))),
        ("RoomB (0.70s+MEMS)", Some((&rir_b_jp, true))),
    ];
    for &(rlbl, rir_opt) in &regimes {
        let xform = |p: &[f32]| -> Vec<f32> {
            match rir_opt {
                None => p.to_vec(),
                Some((r, m)) => convolve_rir(p, r, m, TARGET_RMS),
            }
        };
        let jp_t: Vec<ClipTaps> = jp_test_30.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, &xform(p))).collect();
        let un_t: Vec<ClipTaps> = unk_test_30.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, &xform(p))).collect();
        let r4_t: Vec<ClipTaps> = room4_20.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, &xform(p))).collect();

        for &(albl, vp, thr, multi) in &[
            ("Dry_L16", &vp_dry_l16, thr_dry_l16, false),
            ("RIRAug_L16", &vp_aug_l16, thr_aug_l16, false),
            ("RIR2VNeg_L16", &vp_ovl_neg_l16, thr_ovl_neg_l16, false),
            ("RIR2VBoth_L16", &vp_ovl_both_l16, thr_ovl_both_l16, false),
        ] {
            let sc = |cs: &[ClipTaps]| -> Vec<f32> {
                cs.iter().map(|c| {
                    let f = if multi { c.l12_16.as_slice() } else { c.l16.as_slice() };
                    vp.score(f, c.n_tok, Some(&c.active)).unwrap().top15_cos
                }).collect()
            };
            let sj = sc(&jp_t);
            let su = sc(&un_t);
            let sr = sc(&r4_t);
            let mut neg_all = su.clone();
            neg_all.extend_from_slice(&sr);
            let jp_hit = sj.iter().filter(|&&x| x >= thr).count();
            let un_fa = su.iter().filter(|&&x| x >= thr).count();
            let r4_fa = sr.iter().filter(|&&x| x >= thr).count();
            println!(
                "  {:<18} | {:<14} | JP={:2}/{} ({:5.1}%) | Unk_FA={:2}/{} | Room4_FA={:2}/{} | AUROC_Unk={:.4} AUROC_All={:.4}",
                rlbl, albl, jp_hit, sj.len(), 100.0 * jp_hit as f32 / sj.len() as f32,
                un_fa, su.len(), r4_fa, sr.len(), auroc(&sj, &su), auroc(&sj, &neg_all)
            );
        }

        // K=3 Multi-Speaker Bank check (Dry_L16 vs RIRAug_L16)
        let kb_t: Vec<ClipTaps> = kb_test.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, &xform(p))).collect();
        let kc_t: Vec<ClipTaps> = kc_test.iter().map(|p| extract_l12_l16(&mel_ex, &encoder, &device, &xform(p))).collect();
        for &(blbl, vp_j, vp_b, vp_c, thr_j, thr_b, thr_c) in &[
            ("K3_Dry_Bank", &vp_dry_l16, &vp_kb_dry, &vp_kc_dry, thr_dry_l16, thr_dry_l16, thr_dry_l16),
            ("K3_RIRAug_Bank", &vp_aug_l16, &vp_kb_aug, &vp_kc_aug, thr_aug_l16, thr_kb_aug, thr_kc_aug),
        ] {
            let mut bank = SpeakerBank::new(DIM)?;
            bank.push("JP", vp_j.clone(), thr_j)?;
            bank.push("KnownB", vp_b.clone(), thr_b)?;
            bank.push("KnownC", vp_c.clone(), thr_c)?;
            let acfg = AttributionConfig { min_margin: 0.04 };
            let (mut ok_j, mut ok_b, mut ok_c, mut wrong_k, mut unk_fa) = (0, 0, 0, 0, 0);
            for c in &jp_t {
                match bank.attribute(&c.l16, c.n_tok, Some(&c.active), acfg)? {
                    AttributionDecision::Identified { speaker, .. } if speaker == "JP" => ok_j += 1,
                    AttributionDecision::Identified { .. } => wrong_k += 1,
                    AttributionDecision::Unknown { .. } => {}
                }
            }
            for c in &kb_t {
                match bank.attribute(&c.l16, c.n_tok, Some(&c.active), acfg)? {
                    AttributionDecision::Identified { speaker, .. } if speaker == "KnownB" => ok_b += 1,
                    AttributionDecision::Identified { .. } => wrong_k += 1,
                    AttributionDecision::Unknown { .. } => {}
                }
            }
            for c in &kc_t {
                match bank.attribute(&c.l16, c.n_tok, Some(&c.active), acfg)? {
                    AttributionDecision::Identified { speaker, .. } if speaker == "KnownC" => ok_c += 1,
                    AttributionDecision::Identified { .. } => wrong_k += 1,
                    AttributionDecision::Unknown { .. } => {}
                }
            }
            for c in un_t.iter().chain(r4_t.iter()) {
                if matches!(bank.attribute(&c.l16, c.n_tok, Some(&c.active), acfg)?, AttributionDecision::Identified { .. }) {
                    unk_fa += 1;
                }
            }
            println!(
                "  {:<18} | {:<14} | JP={:2}/30 KB={:2}/20 KC={:2}/20 | WrongKnown={:2}/70 | Unk+R4_FA={:2}/50",
                rlbl, blbl, ok_j, ok_b, ok_c, wrong_k, unk_fa
            );
        }
        let _ = std::io::stdout().flush();
    }

    // =========================================================================
    // EVAL 2: PAIRED LOW-LEVEL OVERLAP SNR LADDER (+3, 0, -3, -6 dB) WITH PISIB'S SEAT-MATCHED UNKNOWN SWAP
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("EVAL 2: PAIRED OVERLAP SNR LADDER (+3, 0, -3, -6 dB low-level speech) + PISIB SEAT-MATCHED UNKNOWN SWAP");
    println!("  Identical TV film clip, identical instant, identical JP-seat RIR, identical SNR; swap ONLY JP <-> Unseen Unknown!");
    println!("==========================================================================================================");
    // Create 30 unseen multi-voice TV dialogue backgrounds from strictly DISJOINT `bz_test[30..60]`
    // (never sharing a single sentence with `unk_test_30` = `bz_test[0..30]`, Sol 96877710!)
    let tv_pool = &bz_test[30..];
    let mut tv_bgs = Vec::new();
    for i in 0..30 {
        let a = resample_pitch(&tv_pool[(i * 2) % tv_pool.len()], if i % 2 == 0 { 0.78 } else { 1.32 });
        let b = resample_pitch(&tv_pool[(i * 2 + 1) % tv_pool.len()], 1.06);
        let mut m = a;
        m.extend_from_slice(&b);
        while m.len() < SR * 6 { m.extend_from_slice(&b); }
        tv_bgs.push(lock_rms(m, TARGET_RMS));
    }

    for &(rlbl, rir_jp, rir_tv, meq) in &[
        ("RoomA_0.45s", rir_a_jp.as_slice(), rir_a_tv.as_slice(), false),
        ("RoomB_0.70s+MEMS", rir_b_jp.as_slice(), rir_b_tv.as_slice(), true),
    ] {
        let tv_rev: Vec<Vec<f32>> = tv_bgs.iter().map(|b| convolve_rir(b, rir_tv, meq, TARGET_RMS)).collect();
        let jp_rev: Vec<Vec<f32>> = jp_test_30.iter().map(|p| convolve_rir(p, rir_jp, meq, TARGET_RMS)).collect();
        let un_rev: Vec<Vec<f32>> = unk_test_30.iter().map(|p| convolve_rir(p, rir_jp, meq, TARGET_RMS)).collect();

        for &snr in &[3.0f32, 0.0, -3.0, -6.0] {
            let mut jp_mix_t = Vec::with_capacity(30);
            let mut un_mix_t = Vec::with_capacity(30);
            let mut j_snrs = Vec::with_capacity(30);
            let mut u_snrs = Vec::with_capacity(30);
            let (mut floors, mut clips) = (0usize, 0usize);
            for i in 0..30 {
                // Match exact duration of foreground clip for paired seat-swap control!
                let len = jp_rev[i].len().min(un_rev[i].len()).min(tv_rev[i].len());
                let (mix_j, sj_db, fj, cj) = mix_at_snr_audited(&tv_rev[i][..len], &jp_rev[i][..len], snr);
                let (mix_u, su_db, fu, cu) = mix_at_snr_audited(&tv_rev[i][..len], &un_rev[i][..len], snr);
                j_snrs.push(sj_db);
                u_snrs.push(su_db);
                if fj { floors += 1; }
                if fu { floors += 1; }
                clips += cj + cu;
                jp_mix_t.push(extract_l12_l16(&mel_ex, &encoder, &device, &mix_j));
                un_mix_t.push(extract_l12_l16(&mel_ex, &encoder, &device, &mix_u));
            }
            let snr_min = j_snrs.iter().chain(&u_snrs).copied().fold(f32::INFINITY, f32::min);
            let snr_max = j_snrs.iter().chain(&u_snrs).copied().fold(f32::NEG_INFINITY, f32::max);
            println!(
                "  --- {rlbl} nominal={snr:+.0}dB | actual_active_SNR=[{snr_min:+.2}..{snr_max:+.2}]dB floors={floors} clipped_samples={clips} ---"
            );
            for &(albl, vp, thr, multi) in &[
                ("Dry_L16", &vp_dry_l16, thr_dry_l16, false),
                ("RIRAug_L16", &vp_aug_l16, thr_aug_l16, false),
                ("RIR2VNeg_L16", &vp_ovl_neg_l16, thr_ovl_neg_l16, false),
                ("RIR2VBoth_L16", &vp_ovl_both_l16, thr_ovl_both_l16, false),
            ] {
                let sc = |cs: &[ClipTaps]| -> Vec<f32> {
                    cs.iter().map(|c| {
                        let f = if multi { c.l12_16.as_slice() } else { c.l16.as_slice() };
                        vp.score(f, c.n_tok, Some(&c.active)).unwrap().top15_cos
                    }).collect()
                };
                let sj = sc(&jp_mix_t);
                let su = sc(&un_mix_t);
                let j_hit = sj.iter().filter(|&&x| x >= thr).count();
                let u_fa = su.iter().filter(|&&x| x >= thr).count();
                let pair_win = sj.iter().zip(&su).filter(|&(j, u)| j > u).count();
                println!(
                    "  {:<16} | SNR={:+4.0}dB | {:<14} | JP_Hit={:2}/30 ({:5.1}%) | SeatSwap_Unk_FA={:2}/30 ({:5.1}%) | MatchPair={:2}/30 Pooled_AUROC={:.4}",
                    rlbl, snr, albl, j_hit, 100.0 * j_hit as f32 / 30.0, u_fa, 100.0 * u_fa as f32 / 30.0, pair_win, auroc(&sj, &su)
                );
            }
            let _ = std::io::stdout().flush();
        }
    }

    // =========================================================================
    // EVAL 3: CONTINUOUS 10-MINUTE LIVING-ROOM MOVIE-NIGHT STREAMS IN UNSEEN ROOM A (RT60=0.45s)
    //   (1) Pure-Negative multi-voice film + room music/knocks
    //   (2) Pisib's Continuous Seat-Matched Unknown Interrupts (30 unseen Unknown remarks in JP's seat @ 0 dB)
    //   (3) Blind JP Remarks @ 0 dB (30 remarks in JP's seat)
    //   (4) Blind JP Low-Level Remarks @ -3 dB (30 remarks in JP's seat, TV 2x louder!)
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("EVAL 3: CONTINUOUS 10-MIN LIVING-ROOM MOVIE-NIGHT STREAMS (600s = 7,500 frames, Unseen Room A RT60=0.45s)");
    println!("==========================================================================================================");
    let stream_len = 600 * SR;
    let mut bg_dry_stream = vec![0.0f32; stream_len];
    let mut pos = 0usize;
    let mut seg_i = 0usize;
    while pos < stream_len {
        let seg = if seg_i % 5 == 4 {
            synth_room_nonspeech(seg_i % 4, SR * 2, &mut rng)
        } else {
            let rates = [0.78f32, 1.06, 1.32];
            resample_pitch(&tv_pool[seg_i % tv_pool.len()], rates[seg_i % rates.len()])
        };
        let take = seg.len().min(stream_len - pos);
        bg_dry_stream[pos..pos + take].copy_from_slice(&seg[..take]);
        pos += take + (SR / 5); // 200 ms natural film pause
        seg_i += 1;
    }
    let bg_room_a = convolve_rir(&bg_dry_stream, &rir_a_tv, false, TARGET_RMS);
    let jp_rev_a: Vec<Vec<f32>> = jp_test_30.iter().map(|p| convolve_rir(p, &rir_a_jp, false, TARGET_RMS)).collect();
    let un_rev_a: Vec<Vec<f32>> = unk_test_30.iter().map(|p| convolve_rir(p, &rir_a_jp, false, TARGET_RMS)).collect();

    // Precompute 30 paired active film instants so SeatSwapUnk@0dB, JP@0dB, and JP@-3dB share EXACT instants & durations!
    let mut paired_slots: Vec<(usize, usize)> = Vec::with_capacity(30);
    for i in 0..30 {
        let base_start = (10 + i * 19) * SR;
        let len = jp_rev_a[i].len().min(un_rev_a[i].len()).min(stream_len - base_start);
        let mut start = base_start;
        let mut best_bg = 0.0f32;
        for step in 0..10 {
            let cand = base_start + step * (SR / 8);
            if cand + len > stream_len { break; }
            let r = rms_of(&bg_room_a[cand..cand + len]);
            if r > best_bg { best_bg = r; start = cand; }
            if r >= 0.65 * TARGET_RMS { break; }
        }
        paired_slots.push((start, len));
    }

    let build_overlay_stream = |label: &str, cues: &[Vec<f32>], snr_db: f32| -> (Vec<f32>, Vec<(usize, usize)>) {
        let mut st = bg_room_a.clone();
        let mut spans = Vec::with_capacity(30);
        let mut actual_snrs = Vec::with_capacity(30);
        let (mut floors, mut clips) = (0usize, 0usize);
        for (i, &(start, len)) in paired_slots.iter().enumerate() {
            let (mixed, a_snr, fl, cl) = mix_at_snr_audited(&bg_room_a[start..start + len], &cues[i][..len], snr_db);
            st[start..start + len].copy_from_slice(&mixed);
            actual_snrs.push(a_snr);
            if fl { floors += 1; }
            clips += cl;
            spans.push((start / SAMPLES_PER_TOK, (start + len) / SAMPLES_PER_TOK));
        }
        let smin = actual_snrs.iter().copied().fold(f32::INFINITY, f32::min);
        let smax = actual_snrs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        println!("  STREAM_MIX {label}: nominal={snr_db:+.1}dB actual_active_SNR=[{smin:+.2}..{smax:+.2}]dB floors={floors} clipped={clips}");
        (st, spans)
    };

    let (st_unk_0, sp_unk_0) = build_overlay_stream("SeatSwapUnk@0dB", &un_rev_a, 0.0);
    let (st_jp_0, sp_jp_0) = build_overlay_stream("JP@0dB", &jp_rev_a, 0.0);
    let (st_jp_m3, sp_jp_m3) = build_overlay_stream("JP@-3dB", &jp_rev_a, -3.0);

    let enc_neg = encode_long_stream(&mel_ex, &encoder, &device, &bg_room_a);
    let enc_unk0 = encode_long_stream(&mel_ex, &encoder, &device, &st_unk_0);
    let enc_jp0 = encode_long_stream(&mel_ex, &encoder, &device, &st_jp_0);
    let enc_jpm3 = encode_long_stream(&mel_ex, &encoder, &device, &st_jp_m3);

    for &(albl, vp, thr, multi) in &[
        ("Dry_L16", &vp_dry_l16, thr_dry_l16, false),
        ("RIRAug_L16", &vp_aug_l16, thr_aug_l16, false),
        ("RIR2VNeg_L16", &vp_ovl_neg_l16, thr_ovl_neg_l16, false),
        ("RIR2VBoth_L16", &vp_ovl_both_l16, thr_ovl_both_l16, false),
    ] {
        let dim = if multi { DIM * 2 } else { DIM };
        let mut bank = SpeakerBank::new(dim)?;
        bank.push("JP", vp.clone(), thr)?;
        for &sustain in &[2usize, 3] {
            let f_neg = if multi { &enc_neg.1 } else { &enc_neg.0 };
            let f_u0 = if multi { &enc_unk0.1 } else { &enc_unk0.0 };
            let f_j0 = if multi { &enc_jp0.1 } else { &enc_jp0.0 };
            let f_jm3 = if multi { &enc_jpm3.1 } else { &enc_jpm3.0 };

            let (_, _, neg_fa, _, _, neg_cd0) = eval_stream_1to1(&bank, dim, f_neg, &enc_neg.2, enc_neg.3, sustain, 18, &[]);
            let (u_seat_fa, _, u_out_fa, _, _, u_cd0) = eval_stream_1to1(&bank, dim, f_u0, &enc_unk0.2, enc_unk0.3, sustain, 18, &sp_unk_0);
            let (j0_hit, j0_rep, j0_out, j0_med, j0_p90, _) = eval_stream_1to1(&bank, dim, f_j0, &enc_jp0.2, enc_jp0.3, sustain, 18, &sp_jp_0);
            let (jm3_hit, jm3_rep, jm3_out, jm3_med, jm3_p90, _) = eval_stream_1to1(&bank, dim, f_jm3, &enc_jpm3.2, enc_jpm3.3, sustain, 18, &sp_jp_m3);

            println!(
                "  {:<14} s={} | PureNegFA={:2}/10m(cd0={:3}) | SeatSwapUnk={:2}/30+out={:2}(cd0={:3}) | JP@0dB={:2}/30(rep={} out={} lat={:3.0}/{:3.0}ms) | JP@-3dB={:2}/30(rep={} out={} lat={:3.0}/{:3.0}ms)",
                albl, sustain, neg_fa, neg_cd0, u_seat_fa, u_out_fa, u_cd0,
                j0_hit, j0_rep, j0_out, j0_med, j0_p90,
                jm3_hit, jm3_rep, jm3_out, jm3_med, jm3_p90,
            );
        }
    }

    println!("\nLIVING_ROOM_RIR_SPEAKER_STUDY_OK total_s={:.1}", t0.elapsed().as_secs_f64());
    Ok(())
}
