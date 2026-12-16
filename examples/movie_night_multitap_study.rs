//! Horizon `16e4791c` + Goal `c609e223` + Horizon `82065a08`:
//! 1. Exact 30-slot forensic reconstruction of `3342eb66`'s Room A continuous movie-night stream
//!    (keeping `3342eb66`'s exact soundtrack & RNG state per Pisib `f67c18ee` and Sol `c42cb33d`),
//!    reporting exact 2x2 paired contingency tables (`both / JP-only / stranger-only / neither`),
//!    trigger times relative to both used and raw clip ends (`+12` frames grace per `4b828e67`),
//!    full `rep` + `out` attribution, and strict `push_frame()?` error propagation (`3c146e51`).
//! 2. Fresh comparison on the corrected wider-coverage Room A soundtrack (fixing `gcd(5,30)` skipped
//!    TV clips and varying pitch across passes per Astra `4b828e67` & Sol `c42cb33d`), comparing
//!    zero-extra-FLOP multi-tap depth fusion (`L08`, `L16`, `L24`, `L32Pre`, concatenated LDA, and
//!    score-averaged fusion) from the exact same `FastEncoder::forward_tapped` pass, plus paired
//!    Room A & Room B+MEMS SNR ladders.
//!
//! Strictly encoder-only (`VoxtralMel` + `FastEncoder::load`), zero sampled tokens,
//! zero private WAVs written to disk, zero private text/IDs logged.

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
            DEFAULT_ACTIVE_REL_RMS, DEFAULT_LDA_CG_ITERS, DEFAULT_LDA_SHRINK_FRAC, SpeakerBank,
            SpeakerVoiceprint, StreamingAttributionGate, StreamingConfig, active_frame_mask,
            augment_living_room_enrollment, fit_discriminative_voiceprint,
        },
    },
    persist::read_model_pile_snapshot_read_only,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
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

#[derive(Clone, Copy)]
struct RoomSpec {
    dims: [f32; 3],
    src: [f32; 3],
    mic: [f32; 3],
    rt60_s: f32,
    mems_eq: bool,
}

fn shoebox_rir(spec: RoomSpec) -> (Vec<f32>, f32, f32) {
    let c = 343.0f32;
    let [lx, ly, lz] = spec.dims;
    let vol = lx * ly * lz;
    let area = 2.0 * (lx * ly + ly * lz + lz * lx);
    let alpha = (0.161 * vol / (area * spec.rt60_s.max(0.08))).clamp(0.03, 0.92);
    let refl = (1.0 - alpha).sqrt();

    let max_len = ((spec.rt60_s * 1.15 * SR as f32).round() as usize).clamp(512, SR);
    let max_dist = (max_len as f32 / SR as f32) * c;
    let nx = ((max_dist / lx).ceil() as i32).min(9);
    let ny = ((max_dist / ly).ceil() as i32).min(9);
    let nz = ((max_dist / lz).ceil() as i32).min(7);

    let mut rir = vec![0.0f32; max_len];
    let mut direct_idx = 0usize;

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
                }
            }
        }
    }

    let tail_start = (direct_idx + 48).min(max_len);
    let mut lp = 0.0f32;
    for t in tail_start..max_len {
        let frac = ((t - tail_start) as f32 / (max_len - tail_start).max(1) as f32).clamp(0.0, 1.0);
        let a = 0.25 + 0.55 * frac;
        lp = (1.0 - a) * rir[t] + a * lp;
        rir[t] = lp;
    }

    let trimmed = rir[direct_idx..].to_vec();
    let total_e: f64 = trimmed.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let direct_win_e: f64 = trimmed.iter().take(48).map(|&v| (v as f64) * (v as f64)).sum();
    let rev_e = (total_e - direct_win_e).max(1e-12);
    let drr_db = (10.0 * (direct_win_e.max(1e-12) / rev_e).log10()) as f32;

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
    (out, drr_db, meas_rt60)
}

fn apply_mems_eq(sig: &[f32]) -> Vec<f32> {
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

fn mix_at_snr_audited(bg: &[f32], fg: &[f32], target_snr_db: f32) -> (Vec<f32>, f32, bool, usize) {
    let n = fg.len().min(bg.len());
    // Active sample mask on foreground (`>= 0.15 * fg_rms`).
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

fn ns_kind_name(k: usize) -> &'static str {
    match k % 4 {
        0 => "Guitar",
        1 => "Piano",
        2 => "Knock",
        _ => "Clap",
    }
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

// ============================================================================
// Multi-tap extraction: L08, L16, L24, L32Pre from ONE FastEncoder::forward_tapped pass
// ============================================================================

#[derive(Clone)]
struct MultiTaps {
    l08: Vec<f32>,
    l16: Vec<f32>,
    l24: Vec<f32>,
    l32: Vec<f32>,
    active: Vec<bool>,
    rms_per_frame: Vec<f32>,
    n_tok: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TapChoice {
    L08,
    L16,
    L24,
    L32,
    Cat08_16,
    Cat16_24,
    Cat08_16_24,
}

impl TapChoice {
    fn dim(self) -> usize {
        match self {
            TapChoice::L08 | TapChoice::L16 | TapChoice::L24 | TapChoice::L32 => DIM,
            TapChoice::Cat08_16 | TapChoice::Cat16_24 => DIM * 2,
            TapChoice::Cat08_16_24 => DIM * 3,
        }
    }
}

fn concat_2(a: &[f32], b: &[f32], n_tok: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n_tok * DIM * 2);
    for t in 0..n_tok {
        out.extend_from_slice(&a[t * DIM..(t + 1) * DIM]);
        out.extend_from_slice(&b[t * DIM..(t + 1) * DIM]);
    }
    out
}

fn concat_3(a: &[f32], b: &[f32], c: &[f32], n_tok: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n_tok * DIM * 3);
    for t in 0..n_tok {
        out.extend_from_slice(&a[t * DIM..(t + 1) * DIM]);
        out.extend_from_slice(&b[t * DIM..(t + 1) * DIM]);
        out.extend_from_slice(&c[t * DIM..(t + 1) * DIM]);
    }
    out
}

impl MultiTaps {
    fn view(&self, ch: TapChoice) -> Vec<f32> {
        match ch {
            TapChoice::L08 => self.l08.clone(),
            TapChoice::L16 => self.l16.clone(),
            TapChoice::L24 => self.l24.clone(),
            TapChoice::L32 => self.l32.clone(),
            TapChoice::Cat08_16 => concat_2(&self.l08, &self.l16, self.n_tok),
            TapChoice::Cat16_24 => concat_2(&self.l16, &self.l24, self.n_tok),
            TapChoice::Cat08_16_24 => concat_3(&self.l08, &self.l16, &self.l24, self.n_tok),
        }
    }
}

fn extract_multi_taps(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
) -> MultiTaps {
    let n_delay = delay_tokens(480);
    let n_active = pcm.len().div_ceil(SAMPLES_PER_TOK).max(1);
    let padded = pad_audio(pcm, n_delay);
    let mel = mel_ex.forward(&padded, true, device);
    let stem = encoder.stem(mel);
    let mut caches = encoder.new_caches();
    let (l32_t, taps) = encoder.forward_tapped(stem, &mut caches, &[8, 16, 24]);
    let [_, total_enc, _] = l32_t.dims();
    let max_tok = (total_enc / DOWNSAMPLE).saturating_sub(N_LEFT_PAD_TOKENS);
    let n_tok = n_active.min(max_tok).max(1);

    let pool_down = |t: burn::tensor::Tensor<hear::Backend, 3>| -> Vec<f32> {
        t.narrow(1, N_LEFT_PAD_TOKENS * DOWNSAMPLE, n_tok * DOWNSAMPLE)
            .reshape([n_tok, DOWNSAMPLE, DIM])
            .mean_dim(1)
            .reshape([n_tok, DIM])
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap()
    };

    let l32 = pool_down(l32_t);
    let (mut l08, mut l16, mut l24) = (Vec::new(), Vec::new(), Vec::new());
    for (layer, t) in taps {
        let v = pool_down(t);
        match layer {
            8 => l08 = v,
            16 => l16 = v,
            24 => l24 = v,
            _ => {}
        }
    }
    let active = active_frame_mask(pcm, n_tok, SAMPLES_PER_TOK, DEFAULT_ACTIVE_REL_RMS);
    let mut rms_per_frame = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let s0 = (t * SAMPLES_PER_TOK).min(pcm.len());
        let s1 = ((t + 1) * SAMPLES_PER_TOK).min(pcm.len());
        rms_per_frame.push(if s1 > s0 { rms_of(&pcm[s0..s1]) } else { 0.0 });
    }
    MultiTaps { l08, l16, l24, l32, active, rms_per_frame, n_tok }
}

struct StreamTaps {
    l08: Vec<f32>,
    l16: Vec<f32>,
    l24: Vec<f32>,
    l32: Vec<f32>,
    rms: Vec<f32>,
    n_f: usize,
}

impl StreamTaps {
    fn frames_for(&self, ch: TapChoice) -> Vec<f32> {
        match ch {
            TapChoice::L08 => self.l08.clone(),
            TapChoice::L16 => self.l16.clone(),
            TapChoice::L24 => self.l24.clone(),
            TapChoice::L32 => self.l32.clone(),
            TapChoice::Cat08_16 => concat_2(&self.l08, &self.l16, self.n_f),
            TapChoice::Cat16_24 => concat_2(&self.l16, &self.l24, self.n_f),
            TapChoice::Cat08_16_24 => concat_3(&self.l08, &self.l16, &self.l24, self.n_f),
        }
    }
}

fn encode_long_stream_multi(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
) -> StreamTaps {
    let chunk_toks = 250usize;
    let chunk_samples = chunk_toks * SAMPLES_PER_TOK;
    let total_toks = pcm.len() / SAMPLES_PER_TOK;
    let mut all_l08 = Vec::with_capacity(total_toks * DIM);
    let mut all_l16 = Vec::with_capacity(total_toks * DIM);
    let mut all_l24 = Vec::with_capacity(total_toks * DIM);
    let mut all_l32 = Vec::with_capacity(total_toks * DIM);
    let mut all_rms = Vec::with_capacity(total_toks);
    let mut off = 0usize;
    while off < pcm.len() {
        let end = (off + chunk_samples).min(pcm.len());
        if end - off < SAMPLES_PER_TOK { break; }
        let c = extract_multi_taps(mel_ex, encoder, device, &pcm[off..end]);
        let want = (end - off) / SAMPLES_PER_TOK;
        let take = want.min(c.n_tok);
        all_l08.extend_from_slice(&c.l08[..take * DIM]);
        all_l16.extend_from_slice(&c.l16[..take * DIM]);
        all_l24.extend_from_slice(&c.l24[..take * DIM]);
        all_l32.extend_from_slice(&c.l32[..take * DIM]);
        all_rms.extend_from_slice(&c.rms_per_frame[..take]);
        off = end;
    }
    let n_f = all_rms.len();
    StreamTaps { l08: all_l08, l16: all_l16, l24: all_l24, l32: all_l32, rms: all_rms, n_f }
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

// ============================================================================
// Streaming evaluation with strict error propagation, full repeat/outside tracking,
// and exact scalar-score mirror for multi-tap score-level fusion.
// ============================================================================

struct StreamEval {
    hits: usize,
    repeats: usize,
    outside: usize,
    med_ms: f32,
    p90_ms: f32,
    raw_cd0: usize,
    slot_trigs: Vec<Vec<usize>>,
    outside_trigs: Vec<usize>,
    all_trigs: Vec<usize>,
}

fn classify_triggers(trigs: &[usize], remarks: &[(usize, usize)]) -> (usize, usize, usize, f32, f32, Vec<Vec<usize>>, Vec<usize>) {
    let mut slot_trigs: Vec<Vec<usize>> = vec![Vec::new(); remarks.len()];
    let mut outside_trigs = Vec::new();
    let mut lats_ms = Vec::new();
    let mut repeats = 0usize;
    for &tf in trigs {
        let mut hit_idx = None;
        for (ri, &(s0, s1)) in remarks.iter().enumerate() {
            if tf >= s0 && tf <= s1 + 12 {
                hit_idx = Some(ri);
                break;
            }
        }
        if let Some(ri) = hit_idx {
            if slot_trigs[ri].is_empty() {
                lats_ms.push((tf.saturating_sub(remarks[ri].0)) as f32 * 80.0);
            } else {
                repeats += 1;
            }
            slot_trigs[ri].push(tf);
        } else {
            outside_trigs.push(tf);
        }
    }
    let hits = slot_trigs.iter().filter(|v| !v.is_empty()).count();
    let med = if lats_ms.is_empty() { 0.0 } else { quantile(&lats_ms, 0.5) };
    let p90 = if lats_ms.is_empty() { 0.0 } else { quantile(&lats_ms, 0.9) };
    (hits, repeats, outside_trigs.len(), med, p90, slot_trigs, outside_trigs)
}

fn eval_stream_bank(
    bank: &SpeakerBank,
    dim: usize,
    frames: &[f32],
    rms: &[f32],
    n_f: usize,
    sustain: usize,
    cooldown: usize,
    remarks: &[(usize, usize)],
) -> Result<StreamEval> {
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
    )?;
    let mut trigs = Vec::new();
    for t in 0..n_f {
        let row = &frames[t * dim..(t + 1) * dim];
        if let Some(tr) = gate.push_frame(row, rms[t])? {
            if tr.speaker == "JP" {
                trigs.push(tr.frame_idx);
            }
        }
    }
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
    )?;
    let mut raw_cd0 = 0usize;
    for t in 0..n_f {
        let row = &frames[t * dim..(t + 1) * dim];
        if let Some(tr) = gate0.push_frame(row, rms[t])? {
            if tr.speaker == "JP" {
                raw_cd0 += 1;
            }
        }
    }
    let (hits, repeats, outside, med_ms, p90_ms, slot_trigs, outside_trigs) = classify_triggers(&trigs, remarks);
    Ok(StreamEval { hits, repeats, outside, med_ms, p90_ms, raw_cd0, slot_trigs, outside_trigs, all_trigs: trigs })
}

/// Exact scalar mirror of `StreamingAttributionGate::push_frame` for 1-speaker score-averaged
/// multi-tap fusion. Verified for exact trigger parity against `StreamingAttributionGate` on L16.
fn run_scalar_gate(
    frame_scores: &[f32],
    rms: &[f32],
    thr: f32,
    sustain: usize,
    cooldown: usize,
) -> Result<(Vec<usize>, Vec<f32>)> {
    ensure!(frame_scores.len() == rms.len(), "score/rms length mismatch");
    let cfg = StreamingConfig {
        window_frames: 15,
        sustain_frames: sustain,
        cooldown_frames: cooldown,
        min_abs_rms: 0.004,
        min_active_frames: 3,
        ..StreamingConfig::default()
    };
    let mut ring: VecDeque<(f32, f32)> = VecDeque::with_capacity(cfg.window_frames);
    let mut cooldown_left = 0usize;
    let mut sustain_count = 0usize;
    let mut trigs = Vec::new();
    let mut win_scores = vec![f32::NEG_INFINITY; frame_scores.len()];
    let mut buf = Vec::with_capacity(cfg.window_frames);

    for (t, (&sc, &r)) in frame_scores.iter().zip(rms.iter()).enumerate() {
        ensure!(r.is_finite() && r >= 0.0, "invalid frame_rms");
        ensure!(sc.is_finite(), "non-finite frame score");
        if cooldown_left > 0 {
            cooldown_left -= 1;
            ring.clear();
            sustain_count = 0;
            continue;
        }
        if ring.len() == cfg.window_frames {
            ring.pop_front();
        }
        ring.push_back((r, sc));
        if ring.len() < cfg.min_active_frames {
            continue;
        }
        let win_rms = (ring.iter().map(|(x, _)| (*x as f64) * (*x as f64)).sum::<f64>()
            / ring.len() as f64)
            .sqrt() as f32;
        let cutoff = (cfg.rel_rms_threshold * win_rms).max(cfg.min_abs_rms);
        buf.clear();
        for &(x, s) in &ring {
            if x >= cutoff {
                buf.push(s);
            }
        }
        if buf.len() < cfg.min_active_frames {
            sustain_count = 0;
            continue;
        }
        let top_k = ((buf.len() as f32 * 0.15).ceil() as usize)
            .max(cfg.sustain_frames)
            .min(buf.len());
        buf.sort_by(|a, b| b.total_cmp(a));
        let ws: f32 = buf.iter().take(top_k).sum::<f32>() / top_k as f32;
        win_scores[t] = ws;
        if ws >= thr {
            sustain_count += 1;
            if sustain_count >= cfg.sustain_frames {
                sustain_count = 0;
                cooldown_left = cfg.cooldown_frames;
                if cfg.cooldown_frames > 0 {
                    ring.clear();
                }
                trigs.push(t);
            }
        } else {
            sustain_count = 0;
        }
    }
    Ok((trigs, win_scores))
}

fn eval_stream_scalar(
    frame_scores: &[f32],
    rms: &[f32],
    thr: f32,
    sustain: usize,
    cooldown: usize,
    remarks: &[(usize, usize)],
) -> Result<StreamEval> {
    let (trigs, _) = run_scalar_gate(frame_scores, rms, thr, sustain, cooldown)?;
    let (trigs0, _) = run_scalar_gate(frame_scores, rms, thr, sustain, 0)?;
    let (hits, repeats, outside, med_ms, p90_ms, slot_trigs, outside_trigs) = classify_triggers(&trigs, remarks);
    Ok(StreamEval {
        hits,
        repeats,
        outside,
        med_ms,
        p90_ms,
        raw_cd0: trigs0.len(),
        slot_trigs,
        outside_trigs,
        all_trigs: trigs,
    })
}

fn frame_scores_of(vp: &SpeakerVoiceprint, frames: &[f32], n_f: usize) -> Result<Vec<f32>> {
    let dim = vp.dim();
    let mut out = Vec::with_capacity(n_f);
    for t in 0..n_f {
        out.push(vp.score_frame(&frames[t * dim..(t + 1) * dim])?);
    }
    Ok(out)
}

fn clip_score_avg(vps: &[&SpeakerVoiceprint], views: &[&[f32]], n_tok: usize, active: &[bool]) -> Result<f32> {
    let mut frame_avg = vec![0.0f32; n_tok];
    let inv = 1.0 / vps.len() as f32;
    for (vp, v) in vps.iter().zip(views.iter()) {
        let dim = vp.dim();
        for t in 0..n_tok {
            frame_avg[t] += vp.score_frame(&v[t * dim..(t + 1) * dim])? * inv;
        }
    }
    let mut act_sc: Vec<f32> = frame_avg
        .iter()
        .zip(active.iter())
        .filter_map(|(&s, &a)| a.then_some(s))
        .collect();
    if act_sc.is_empty() {
        act_sc = frame_avg;
    }
    act_sc.sort_by(|a, b| b.total_cmp(a));
    let k = ((act_sc.len() as f32 * 0.15).ceil() as usize).max(1).min(act_sc.len());
    Ok(act_sc.iter().take(k).sum::<f32>() / k as f32)
}

#[derive(Clone)]
struct BgSegMeta {
    start_f: usize,
    end_f: usize,
    label: String,
}

fn describe_bg_at(segs: &[BgSegMeta], f0: usize, f1: usize) -> String {
    let mut parts = Vec::new();
    for s in segs {
        if s.end_f >= f0 && s.start_f <= f1 {
            parts.push(s.label.as_str());
        }
    }
    if parts.is_empty() {
        "pause".to_string()
    } else {
        parts.join("+")
    }
}

fn paired_2x2(jp: &StreamEval, unk: &StreamEval) -> (usize, usize, usize, usize) {
    let (mut both, mut jp_only, mut unk_only, mut neither) = (0, 0, 0, 0);
    for (j, u) in jp.slot_trigs.iter().zip(unk.slot_trigs.iter()) {
        match (!j.is_empty(), !u.is_empty()) {
            (true, true) => both += 1,
            (true, false) => jp_only += 1,
            (false, true) => unk_only += 1,
            (false, false) => neither += 1,
        }
    }
    (both, jp_only, unk_only, neither)
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let pile_path = PathBuf::from(std::env::var("MARY_PILE").unwrap_or_else(|_| "/home/liora/.local/share/triblespace/custody/self.pile".into()));
    let model_col = std::env::var("MARY_MODEL_COLLECTION").unwrap_or_else(|_| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let breeze_manifest = PathBuf::from(std::env::var("MARY_BREEZE_MANIFEST").unwrap_or_else(|_| "/home/liora/lanes/shared-ear-frankenmodel-20261214/corpus_full/manifest.tsv".into()));

    println!("=== MOVIE-NIGHT 30-SLOT FORENSIC DISSECTION + MULTI-TAP DEPTH FUSION STUDY ===");
    println!("  Strictly encoder-only (VoxtralMel + FastEncoder::load), 0 sampled tokens, 0 private WAVs/text/IDs");
    let _ = std::io::stdout().flush();

    // 1. Load JP utterances read-only from self.pile + Breeze train/val/test (EXACT 3342eb66 split)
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
    let mut jp_test_is_short = Vec::new();
    for p in &jp_test_short { jp_test_all.push(p.clone()); jp_test_is_short.push(true); }
    for p in &jp_test_long { jp_test_all.push(p.clone()); jp_test_is_short.push(false); }
    let jp_test_30: Vec<Vec<f32>> = jp_test_all.iter().take(30).cloned().collect();
    let jp_is_short_30: Vec<bool> = jp_test_is_short.iter().take(30).copied().collect();

    let bz_tr_all = load_breeze_split(&breeze_manifest, "train")?;
    let bz_test = load_breeze_split(&breeze_manifest, "test")?;
    ensure!(bz_tr_all.len() >= 84 && bz_test.len() >= 60, "expected >=84 train & >=60 test Breeze clips");
    let bz_train = &bz_tr_all[..56];
    let bz_val = &bz_tr_all[56..];
    println!(
        "  DATA: jp_all={} days={} (enr={} cal={} tst={}) | JP enroll={} calib={} test_short={} test_long={} | Breeze train={} calib={} test={}",
        jp_all.len(), days.len(), enr_days.len(), cal_days.len(), tst_days.len(),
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

    // 3. Disjoint 3D Shoebox RIRs (EXACT 3342eb66 specs)
    let aug_specs = [
        RoomSpec { dims: [3.8, 3.1, 2.45], src: [1.1, 2.5, 1.15], mic: [2.4, 1.0, 0.70], rt60_s: 0.28, mems_eq: false },
        RoomSpec { dims: [4.4, 3.5, 2.55], src: [3.5, 2.8, 1.20], mic: [1.4, 1.1, 0.75], rt60_s: 0.40, mems_eq: true },
        RoomSpec { dims: [4.9, 3.8, 2.60], src: [0.9, 3.0, 1.10], mic: [3.4, 1.3, 0.65], rt60_s: 0.52, mems_eq: false },
        RoomSpec { dims: [6.2, 4.6, 2.95], src: [5.0, 3.7, 1.25], mic: [2.1, 1.4, 0.80], rt60_s: 0.62, mems_eq: true },
    ];
    let aug_rirs: Vec<(Vec<f32>, bool)> = aug_specs
        .iter()
        .map(|&sp| { let (r, _, _) = shoebox_rir(sp); (r, sp.mems_eq) })
        .collect();

    let room_a_jp = RoomSpec { dims: [5.5, 4.2, 2.7], src: [2.4, 4.1, 1.15], mic: [2.4, 2.0, 0.65], rt60_s: 0.45, mems_eq: false };
    let room_a_tv = RoomSpec { dims: [5.5, 4.2, 2.7], src: [2.4, 0.2, 1.00], mic: [2.4, 2.0, 0.65], rt60_s: 0.45, mems_eq: false };
    let (rir_a_jp, _, _) = shoebox_rir(room_a_jp);
    let (rir_a_tv, _, _) = shoebox_rir(room_a_tv);

    let room_b_jp = RoomSpec { dims: [7.0, 5.0, 3.2], src: [1.1, 4.4, 1.20], mic: [3.2, 2.4, 0.85], rt60_s: 0.70, mems_eq: true };
    let room_b_tv = RoomSpec { dims: [7.0, 5.0, 3.2], src: [5.8, 0.6, 1.10], mic: [3.2, 2.4, 0.85], rt60_s: 0.70, mems_eq: true };
    let (rir_b_jp, _, _) = shoebox_rir(room_b_jp);
    let (rir_b_tv, _, _) = shoebox_rir(room_b_tv);

    // 4. Preserve EXACT 3342eb66 RNG call sequence before Part 1 soundtrack!
    let mut rng = Rng::new(20261216);

    let mut bg_speech_dry = Vec::new();
    for (i, w) in bz_train.iter().take(36).enumerate() {
        let rates = [0.82f32, 0.94, 1.00, 1.12, 1.24];
        bg_speech_dry.push(resample_pitch(w, rates[i % rates.len()]));
    }
    let mut bg_nonspeech_dry = Vec::new();
    for k in 0..16 {
        bg_nonspeech_dry.push(synth_generic_bg_nonspeech(k % 4, SR * 2, &mut rng));
    }

    // Call EXACT public library helper `augment_living_room_enrollment` directly!
    let (jp_pub_pcm, bg_pub_pcm) = augment_living_room_enrollment(&jp_enroll, &bg_speech_dry, &bg_nonspeech_dry, SR)?;
    let jp_enr_taps: Vec<MultiTaps> = jp_pub_pcm.iter().map(|p| extract_multi_taps(&mel_ex, &encoder, &device, p)).collect();
    let bg_enr_taps: Vec<MultiTaps> = bg_pub_pcm.iter().map(|p| extract_multi_taps(&mel_ex, &encoder, &device, p)).collect();

    // Disjoint Calib (EXACT 3342eb66 sequence, preserving RNG state!)
    let mut cal_neg_dry = Vec::new();
    for (i, w) in bz_val.iter().take(24).enumerate() {
        let rates = [0.85f32, 1.00, 1.18];
        cal_neg_dry.push(resample_pitch(w, rates[i % rates.len()]));
    }
    for k in 0..8 { cal_neg_dry.push(synth_generic_bg_nonspeech(k % 4, SR * 2, &mut rng)); }

    let mut jp_cal_aug_t = Vec::new();
    for (i, p) in jp_calib.iter().enumerate() {
        jp_cal_aug_t.push(extract_multi_taps(&mel_ex, &encoder, &device, p));
        let (ref rir, meq) = aug_rirs[(i + 1) % aug_rirs.len()];
        jp_cal_aug_t.push(extract_multi_taps(&mel_ex, &encoder, &device, &convolve_rir(p, rir, meq, TARGET_RMS)));
    }
    let mut ng_cal_ovl_t = Vec::new();
    for (i, p) in cal_neg_dry.iter().enumerate() {
        ng_cal_ovl_t.push(extract_multi_taps(&mel_ex, &encoder, &device, p));
        let (ref rir, meq) = aug_rirs[(i + 3) % aug_rirs.len()];
        ng_cal_ovl_t.push(extract_multi_taps(&mel_ex, &encoder, &device, &convolve_rir(p, rir, meq, TARGET_RMS)));
    }
    for i in 0..16 {
        let (ref r1, m1) = aug_rirs[i % aug_rirs.len()];
        let (ref r2, m2) = aug_rirs[(i + 2) % aug_rirs.len()];
        let a = convolve_rir(&cal_neg_dry[i % 24], r1, m1, TARGET_RMS);
        let b = convolve_rir(&cal_neg_dry[(i + 11) % 24], r2, m2, TARGET_RMS);
        let len = a.len().min(b.len());
        let (mix, _, _, _) = mix_at_snr_audited(&a[..len], &b[..len], 0.0);
        ng_cal_ovl_t.push(extract_multi_taps(&mel_ex, &encoder, &device, &mix));
    }

    // Consume exact same 20 room4 calls on `rng` as 3342eb66 line 981 so Part 1 soundtrack RNG is identical!
    let mut unk_test_30 = Vec::new();
    let mut unk_rates_30 = Vec::new();
    for (i, w) in bz_test.iter().take(30).enumerate() {
        let rates = [0.78f32, 1.06, 1.32];
        let r = rates[i % rates.len()];
        unk_rates_30.push(r);
        unk_test_30.push(resample_pitch(w, r));
    }
    let mut _room4_20 = Vec::new();
    for k in 0..20 { _room4_20.push(synth_room_nonspeech(k % 4, SR * 2, &mut rng)); }

    // Fit RIR2VBoth voiceprints for all 7 single/concatenated tap choices
    let fit_tap = |ch: TapChoice| -> Result<(SpeakerVoiceprint, f32)> {
        let p_vecs: Vec<Vec<f32>> = jp_enr_taps.iter().map(|c| c.view(ch)).collect();
        let n_vecs: Vec<Vec<f32>> = bg_enr_taps.iter().map(|c| c.view(ch)).collect();
        let p_refs: Vec<(&[f32], usize, Option<&[bool]>)> = p_vecs
            .iter()
            .zip(jp_enr_taps.iter())
            .map(|(v, c)| (v.as_slice(), c.n_tok, Some(c.active.as_slice())))
            .collect();
        let n_refs: Vec<(&[f32], usize, Option<&[bool]>)> = n_vecs
            .iter()
            .zip(bg_enr_taps.iter())
            .map(|(v, c)| (v.as_slice(), c.n_tok, Some(c.active.as_slice())))
            .collect();
        let vp = fit_discriminative_voiceprint(&p_refs, &n_refs, ch.dim(), DEFAULT_LDA_SHRINK_FRAC, DEFAULT_LDA_CG_ITERS)?;
        let mut ps = Vec::new();
        let mut ns = Vec::new();
        for c in &jp_cal_aug_t {
            let v = c.view(ch);
            ps.push(vp.score(&v, c.n_tok, Some(&c.active))?.top15_cos);
        }
        for c in &ng_cal_ovl_t {
            let v = c.view(ch);
            ns.push(vp.score(&v, c.n_tok, Some(&c.active))?.top15_cos);
        }
        let max_neg = ns.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let p10_pos = quantile(&ps, 0.10);
        let thr = 0.5 * (max_neg + p10_pos);
        Ok((vp, thr))
    };

    let (vp_l08, thr_l08) = fit_tap(TapChoice::L08)?;
    let (vp_l16, thr_l16) = fit_tap(TapChoice::L16)?;
    let (vp_l24, thr_l24) = fit_tap(TapChoice::L24)?;
    let (vp_l32, thr_l32) = fit_tap(TapChoice::L32)?;
    let (vp_c0816, thr_c0816) = fit_tap(TapChoice::Cat08_16)?;
    let (vp_c1624, thr_c1624) = fit_tap(TapChoice::Cat16_24)?;
    let (vp_c081624, thr_c081624) = fit_tap(TapChoice::Cat08_16_24)?;

    // Calibrate score-averaged multi-tap thresholds strictly on the exact same Calib set
    let cal_avg_thr = |vps: &[&SpeakerVoiceprint], which: &[TapChoice]| -> Result<f32> {
        let mut ps = Vec::new();
        let mut ns = Vec::new();
        for c in &jp_cal_aug_t {
            let vs: Vec<Vec<f32>> = which.iter().map(|&ch| c.view(ch)).collect();
            let refs: Vec<&[f32]> = vs.iter().map(|v| v.as_slice()).collect();
            ps.push(clip_score_avg(vps, &refs, c.n_tok, &c.active)?);
        }
        for c in &ng_cal_ovl_t {
            let vs: Vec<Vec<f32>> = which.iter().map(|&ch| c.view(ch)).collect();
            let refs: Vec<&[f32]> = vs.iter().map(|v| v.as_slice()).collect();
            ns.push(clip_score_avg(vps, &refs, c.n_tok, &c.active)?);
        }
        let max_neg = ns.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let p10_pos = quantile(&ps, 0.10);
        Ok(0.5 * (max_neg + p10_pos))
    };
    let thr_avg_0816 = cal_avg_thr(&[&vp_l08, &vp_l16], &[TapChoice::L08, TapChoice::L16])?;
    let thr_avg_1624 = cal_avg_thr(&[&vp_l16, &vp_l24], &[TapChoice::L16, TapChoice::L24])?;
    let thr_avg_081624 = cal_avg_thr(&[&vp_l08, &vp_l16, &vp_l24], &[TapChoice::L08, TapChoice::L16, TapChoice::L24])?;

    println!(
        "  FROZEN_THRESHOLDS (RIR2VBoth, 0 test seen): L08={:.4} L16={:.4} L24={:.4} L32={:.4} | Cat08+16={:.4} Cat16+24={:.4} Cat08+16+24={:.4} | Avg08+16={:.4} Avg16+24={:.4} Avg08+16+24={:.4}",
        thr_l08, thr_l16, thr_l24, thr_l32, thr_c0816, thr_c1624, thr_c081624, thr_avg_0816, thr_avg_1624, thr_avg_081624
    );
    println!("  ENROLL_AND_CALIB_DONE elapsed_s={:.1}", t0.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let tv_pool = &bz_test[30..];
    let jp_rev_a: Vec<Vec<f32>> = jp_test_30.iter().map(|p| convolve_rir(p, &rir_a_jp, false, TARGET_RMS)).collect();
    let un_rev_a: Vec<Vec<f32>> = unk_test_30.iter().map(|p| convolve_rir(p, &rir_a_jp, false, TARGET_RMS)).collect();

    // Helper to build paired slots and evaluate all 10 arms on a given background stream
    let build_slots_and_streams = |tag: &str, bg_room_a: &[f32]| -> (Vec<(usize, usize)>, Vec<(usize, usize)>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let stream_len = bg_room_a.len();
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
        let mut spans = Vec::with_capacity(30);
        for &(start, len) in &paired_slots {
            spans.push((start / SAMPLES_PER_TOK, (start + len) / SAMPLES_PER_TOK));
        }
        let overlay = |label: &str, cues: &[Vec<f32>], snr_db: f32| -> Vec<f32> {
            let mut st = bg_room_a.to_vec();
            let mut actual_snrs = Vec::with_capacity(30);
            let (mut floors, mut clips) = (0usize, 0usize);
            for (i, &(start, len)) in paired_slots.iter().enumerate() {
                let (mixed, a_snr, fl, cl) = mix_at_snr_audited(&bg_room_a[start..start + len], &cues[i][..len], snr_db);
                st[start..start + len].copy_from_slice(&mixed);
                actual_snrs.push(a_snr);
                if fl { floors += 1; }
                clips += cl;
            }
            let smin = actual_snrs.iter().copied().fold(f32::INFINITY, f32::min);
            let smax = actual_snrs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            println!("  STREAM_MIX [{tag}] {label}: nominal={snr_db:+.1}dB actual_active_SNR=[{smin:+.2}..{smax:+.2}]dB floors={floors} clipped={clips}");
            st
        };
        let st_unk_0 = overlay("SeatSwapUnk@0dB", &un_rev_a, 0.0);
        let st_jp_0 = overlay("JP@0dB", &jp_rev_a, 0.0);
        let st_jp_m3 = overlay("JP@-3dB", &jp_rev_a, -3.0);
        (paired_slots, spans, st_unk_0, st_jp_0, st_jp_m3)
    };

    let run_all_arms_on_streams = |tag: &str,
                                   enc_neg: &StreamTaps,
                                   enc_unk0: &StreamTaps,
                                   enc_jp0: &StreamTaps,
                                   enc_jpm3: &StreamTaps,
                                   spans: &[(usize, usize)]| -> Result<()> {
        println!("\n  --- MULTI-TAP COMPARISON ON [{tag}] (all arms via public augment_living_room_enrollment) ---");
        let bank_arms: [(&str, TapChoice, &SpeakerVoiceprint, f32); 7] = [
            ("L08", TapChoice::L08, &vp_l08, thr_l08),
            ("L16 (landed)", TapChoice::L16, &vp_l16, thr_l16),
            ("L24", TapChoice::L24, &vp_l24, thr_l24),
            ("L32Pre", TapChoice::L32, &vp_l32, thr_l32),
            ("L08+16_Cat", TapChoice::Cat08_16, &vp_c0816, thr_c0816),
            ("L16+24_Cat", TapChoice::Cat16_24, &vp_c1624, thr_c1624),
            ("L08+16+24_Cat", TapChoice::Cat08_16_24, &vp_c081624, thr_c081624),
        ];
        for &(albl, ch, vp, thr) in &bank_arms {
            let dim = ch.dim();
            let mut bank = SpeakerBank::new(dim)?;
            bank.push("JP", vp.clone(), thr)?;
            let f_neg = enc_neg.frames_for(ch);
            let f_u0 = enc_unk0.frames_for(ch);
            let f_j0 = enc_jp0.frames_for(ch);
            let f_jm3 = enc_jpm3.frames_for(ch);
            for &sustain in &[2usize, 3] {
                let e_neg = eval_stream_bank(&bank, dim, &f_neg, &enc_neg.rms, enc_neg.n_f, sustain, 18, &[])?;
                let e_u0 = eval_stream_bank(&bank, dim, &f_u0, &enc_unk0.rms, enc_unk0.n_f, sustain, 18, spans)?;
                let e_j0 = eval_stream_bank(&bank, dim, &f_j0, &enc_jp0.rms, enc_jp0.n_f, sustain, 18, spans)?;
                let e_jm3 = eval_stream_bank(&bank, dim, &f_jm3, &enc_jpm3.rms, enc_jpm3.n_f, sustain, 18, spans)?;
                let (b0, jo0, uo0, n0) = paired_2x2(&e_j0, &e_u0);
                println!(
                    "  {:<14} s={} | PureNeg={:2}(cd0={:3}) | Unk@0={:2}/30(rep={} out={} cd0={:3}) | JP@0={:2}/30(rep={} out={} lat={:3.0}/{:3.0}ms) | JP@-3={:2}/30(rep={} out={} lat={:3.0}/{:3.0}ms) | 0dB[B={} J={} U={} N={}]",
                    albl, sustain, e_neg.outside, e_neg.raw_cd0,
                    e_u0.hits, e_u0.repeats, e_u0.outside, e_u0.raw_cd0,
                    e_j0.hits, e_j0.repeats, e_j0.outside, e_j0.med_ms, e_j0.p90_ms,
                    e_jm3.hits, e_jm3.repeats, e_jm3.outside, e_jm3.med_ms, e_jm3.p90_ms,
                    b0, jo0, uo0, n0
                );
            }
        }

        // Precompute per-frame scalar scores for L08, L16, L24 for score-averaged fusion
        let sc_neg_08 = frame_scores_of(&vp_l08, &enc_neg.l08, enc_neg.n_f)?;
        let sc_neg_16 = frame_scores_of(&vp_l16, &enc_neg.l16, enc_neg.n_f)?;
        let sc_neg_24 = frame_scores_of(&vp_l24, &enc_neg.l24, enc_neg.n_f)?;
        let sc_u0_08 = frame_scores_of(&vp_l08, &enc_unk0.l08, enc_unk0.n_f)?;
        let sc_u0_16 = frame_scores_of(&vp_l16, &enc_unk0.l16, enc_unk0.n_f)?;
        let sc_u0_24 = frame_scores_of(&vp_l24, &enc_unk0.l24, enc_unk0.n_f)?;
        let sc_j0_08 = frame_scores_of(&vp_l08, &enc_jp0.l08, enc_jp0.n_f)?;
        let sc_j0_16 = frame_scores_of(&vp_l16, &enc_jp0.l16, enc_jp0.n_f)?;
        let sc_j0_24 = frame_scores_of(&vp_l24, &enc_jp0.l24, enc_jp0.n_f)?;
        let sc_jm3_08 = frame_scores_of(&vp_l08, &enc_jpm3.l08, enc_jpm3.n_f)?;
        let sc_jm3_16 = frame_scores_of(&vp_l16, &enc_jpm3.l16, enc_jpm3.n_f)?;
        let sc_jm3_24 = frame_scores_of(&vp_l24, &enc_jpm3.l24, enc_jpm3.n_f)?;

        // Parity assertion: ScalarStreamGate MUST match StreamingAttributionGate bit-for-bit on L16!
        {
            let mut bank16 = SpeakerBank::new(DIM)?;
            bank16.push("JP", vp_l16.clone(), thr_l16)?;
            for &sustain in &[2usize, 3] {
                let b_j0 = eval_stream_bank(&bank16, DIM, &enc_jp0.l16, &enc_jp0.rms, enc_jp0.n_f, sustain, 18, spans)?;
                let s_j0 = eval_stream_scalar(&sc_j0_16, &enc_jp0.rms, thr_l16, sustain, 18, spans)?;
                ensure!(b_j0.all_trigs == s_j0.all_trigs && b_j0.raw_cd0 == s_j0.raw_cd0,
                    "scalar gate parity mismatch on {tag} s={sustain}");
            }
            println!("  SCALAR_GATE_PARITY_VERIFIED [{tag}] (exact trigger & cd0 match with StreamingAttributionGate on L16)");
        }

        let avg2 = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(&x, &y)| 0.5 * (x + y)).collect() };
        let avg3 = |a: &[f32], b: &[f32], c: &[f32]| -> Vec<f32> {
            a.iter().zip(b).zip(c).map(|((&x, &y), &z)| (x + y + z) / 3.0).collect()
        };
        let avg_arms: [(&str, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f32); 3] = [
            ("L08+16_Avg", avg2(&sc_neg_08, &sc_neg_16), avg2(&sc_u0_08, &sc_u0_16), avg2(&sc_j0_08, &sc_j0_16), avg2(&sc_jm3_08, &sc_jm3_16), thr_avg_0816),
            ("L16+24_Avg", avg2(&sc_neg_16, &sc_neg_24), avg2(&sc_u0_16, &sc_u0_24), avg2(&sc_j0_16, &sc_j0_24), avg2(&sc_jm3_16, &sc_jm3_24), thr_avg_1624),
            ("L08+16+24_Avg", avg3(&sc_neg_08, &sc_neg_16, &sc_neg_24), avg3(&sc_u0_08, &sc_u0_16, &sc_u0_24), avg3(&sc_j0_08, &sc_j0_16, &sc_j0_24), avg3(&sc_jm3_08, &sc_jm3_16, &sc_jm3_24), thr_avg_081624),
        ];
        for (albl, s_neg, s_u0, s_j0, s_jm3, thr) in &avg_arms {
            for &sustain in &[2usize, 3] {
                let e_neg = eval_stream_scalar(s_neg, &enc_neg.rms, *thr, sustain, 18, &[])?;
                let e_u0 = eval_stream_scalar(s_u0, &enc_unk0.rms, *thr, sustain, 18, spans)?;
                let e_j0 = eval_stream_scalar(s_j0, &enc_jp0.rms, *thr, sustain, 18, spans)?;
                let e_jm3 = eval_stream_scalar(s_jm3, &enc_jpm3.rms, *thr, sustain, 18, spans)?;
                let (b0, jo0, uo0, n0) = paired_2x2(&e_j0, &e_u0);
                println!(
                    "  {:<14} s={} | PureNeg={:2}(cd0={:3}) | Unk@0={:2}/30(rep={} out={} cd0={:3}) | JP@0={:2}/30(rep={} out={} lat={:3.0}/{:3.0}ms) | JP@-3={:2}/30(rep={} out={} lat={:3.0}/{:3.0}ms) | 0dB[B={} J={} U={} N={}]",
                    albl, sustain, e_neg.outside, e_neg.raw_cd0,
                    e_u0.hits, e_u0.repeats, e_u0.outside, e_u0.raw_cd0,
                    e_j0.hits, e_j0.repeats, e_j0.outside, e_j0.med_ms, e_j0.p90_ms,
                    e_jm3.hits, e_jm3.repeats, e_jm3.outside, e_jm3.med_ms, e_jm3.p90_ms,
                    b0, jo0, uo0, n0
                );
            }
        }
        let _ = std::io::stdout().flush();
        Ok(())
    };

    // =========================================================================
    // PART 1: EXACT 3342eb66 ORIGINAL SOUNDTRACK RECONSTRUCTION + 30-SLOT FORENSICS
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("PART 1: EXACT 3342eb66 ORIGINAL ROOM-A SOUNDTRACK RECONSTRUCTION & 30-SLOT FORENSIC TABLE");
    println!("==========================================================================================================");
    let stream_len = 600 * SR;
    let mut bg_dry_orig = vec![0.0f32; stream_len];
    let mut bg_meta_orig: Vec<BgSegMeta> = Vec::new();
    let mut pos = 0usize;
    let mut seg_i = 0usize;
    let mut orig_tv_seen: BTreeSet<usize> = BTreeSet::new();
    while pos < stream_len {
        let (seg, lbl) = if seg_i % 5 == 4 {
            (synth_room_nonspeech(seg_i % 4, SR * 2, &mut rng), format!("NS:{}", ns_kind_name(seg_i % 4)))
        } else {
            let rates = [0.78f32, 1.06, 1.32];
            let tv_i = seg_i % tv_pool.len();
            let rate = rates[seg_i % rates.len()];
            orig_tv_seen.insert(tv_i);
            (resample_pitch(&tv_pool[tv_i], rate), format!("TV{:02}@{:.2}x", tv_i, rate))
        };
        let take = seg.len().min(stream_len - pos);
        bg_dry_orig[pos..pos + take].copy_from_slice(&seg[..take]);
        bg_meta_orig.push(BgSegMeta {
            start_f: pos / SAMPLES_PER_TOK,
            end_f: (pos + take) / SAMPLES_PER_TOK,
            label: lbl,
        });
        pos += take + (SR / 5);
        seg_i += 1;
    }
    println!("  ORIG_SOUNDTRACK_COVERAGE: total_segs={} unique_tv_clips={}/30 (expected 24/30 due to gcd(5,30))", seg_i, orig_tv_seen.len());
    let bg_room_a_orig = convolve_rir(&bg_dry_orig, &rir_a_tv, false, TARGET_RMS);
    let (slots_orig, spans_orig, st_unk0_orig, st_jp0_orig, st_jpm3_orig) = build_slots_and_streams("ORIG_3342eb66", &bg_room_a_orig);

    if std::env::args().any(|a| a == "--only-4684") {
        println!("\n==========================================================================================================");
        println!("FRAME-4684 DECISIVE DISCRIMINATOR (Sol 9ec4b191, Astra 95fb6e5d, Pisib 8983bb7c) — CHUNK 18 (4500..4750)");
        println!("==========================================================================================================");
        let c0_tok = 4500usize;
        let c1_tok = 4750usize;
        let c0_smp = c0_tok * SAMPLES_PER_TOK;
        let c1_smp = c1_tok * SAMPLES_PER_TOK;
        let enc_neg_c = encode_long_stream_multi(&mel_ex, &encoder, &device, &bg_room_a_orig[c0_smp..c1_smp]);
        let enc_u0_c = encode_long_stream_multi(&mel_ex, &encoder, &device, &st_unk0_orig[c0_smp..c1_smp]);
        let enc_j0_c = encode_long_stream_multi(&mel_ex, &encoder, &device, &st_jp0_orig[c0_smp..c1_smp]);
        let enc_jm3_c = encode_long_stream_multi(&mel_ex, &encoder, &device, &st_jpm3_orig[c0_smp..c1_smp]);
        let sc_neg = frame_scores_of(&vp_l16, &enc_neg_c.l16, enc_neg_c.n_f)?;
        let sc_u0 = frame_scores_of(&vp_l16, &enc_u0_c.l16, enc_u0_c.n_f)?;
        let sc_j0 = frame_scores_of(&vp_l16, &enc_j0_c.l16, enc_j0_c.n_f)?;
        let sc_jm3 = frame_scores_of(&vp_l16, &enc_jm3_c.l16, enc_jm3_c.n_f)?;

        let (start_smp_19, used_len_19) = slots_orig[19];
        let jp_raw_end_19 = (start_smp_19 + jp_rev_a[19].len()) / SAMPLES_PER_TOK;
        let unk_raw_end_19 = (start_smp_19 + un_rev_a[19].len()) / SAMPLES_PER_TOK;
        println!(
            "  Slot 19: span={:?} start_smp={} used_end={} jp_raw_end={} unk_raw_end={} thr_l16={:.6}",
            spans_orig[19], start_smp_19, (start_smp_19 + used_len_19) / SAMPLES_PER_TOK, jp_raw_end_19, unk_raw_end_19, thr_l16
        );

        let mut max_d_u0 = 0.0f32;
        let mut max_d_j0 = 0.0f32;
        let mut max_d_jm3 = 0.0f32;
        let mut max_rms_diff = 0.0f32;
        println!("  frame | rms(Neg/U0/J0)       | sc_Neg   sc_U0    sc_J0    sc_Jm3   | d_U0      d_J0      d_Jm3");
        for tf in 4650..=4688 {
            let k = tf - c0_tok;
            let du = (sc_u0[k] - sc_neg[k]).abs();
            let dj = (sc_j0[k] - sc_neg[k]).abs();
            let dm = (sc_jm3[k] - sc_neg[k]).abs();
            if tf >= 4674 {
                max_d_u0 = max_d_u0.max(du);
                max_d_j0 = max_d_j0.max(dj);
                max_d_jm3 = max_d_jm3.max(dm);
                max_rms_diff = max_rms_diff
                    .max((enc_u0_c.rms[k] - enc_neg_c.rms[k]).abs())
                    .max((enc_j0_c.rms[k] - enc_neg_c.rms[k]).abs())
                    .max((enc_jm3_c.rms[k] - enc_neg_c.rms[k]).abs());
            }
            println!(
                "  {:5} | {:.4}/{:.4}/{:.4} | {:+.5} {:+.5} {:+.5} {:+.5} | {:+.6} {:+.6} {:+.6}",
                tf,
                enc_neg_c.rms[k], enc_u0_c.rms[k], enc_j0_c.rms[k],
                sc_neg[k], sc_u0[k], sc_j0[k], sc_jm3[k],
                sc_u0[k] - sc_neg[k], sc_j0[k] - sc_neg[k], sc_jm3[k] - sc_neg[k]
            );
        }
        println!(
            "  POST_COOLDOWN_DIFF (t=4674..4688): max|d_U0|={max_d_u0:.6e} max|d_J0|={max_d_j0:.6e} max|d_Jm3|={max_d_jm3:.6e} max|d_rms|={max_rms_diff:.6e}"
        );

        let run_custom_gate = |scores: &[f32], rms: &[f32], clear_through: Option<usize>, keep_rms_ring: bool, cd: usize| -> (Vec<usize>, Vec<f32>) {
            let win_n = 15usize;
            let min_act = 3usize;
            let sustain = 3usize;
            let rel_rms = 0.35f32;
            let min_abs = 0.004f32;
            let mut ring: VecDeque<(f32, f32)> = VecDeque::with_capacity(win_n);
            let mut rms_ring: VecDeque<f32> = VecDeque::with_capacity(win_n);
            let mut cd_left = 0usize;
            let mut sus = 0usize;
            let mut trigs = Vec::new();
            let mut ws_out = vec![f32::NEG_INFINITY; scores.len()];
            let mut buf = Vec::with_capacity(win_n);
            for (k, (&sc, &r)) in scores.iter().zip(rms.iter()).enumerate() {
                let tf = c0_tok + k;
                if rms_ring.len() == win_n { rms_ring.pop_front(); }
                rms_ring.push_back(r);
                if clear_through.is_some_and(|ct| tf <= ct) {
                    ring.clear();
                    sus = 0;
                    continue;
                }
                if cd_left > 0 {
                    cd_left -= 1;
                    ring.clear();
                    sus = 0;
                    continue;
                }
                if ring.len() == win_n { ring.pop_front(); }
                ring.push_back((r, sc));
                if ring.len() < min_act { continue; }
                let win_rms = if keep_rms_ring {
                    (rms_ring.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / rms_ring.len() as f64).sqrt() as f32
                } else {
                    (ring.iter().map(|(x, _)| (*x as f64) * (*x as f64)).sum::<f64>() / ring.len() as f64).sqrt() as f32
                };
                let cutoff = (rel_rms * win_rms).max(min_abs);
                buf.clear();
                for &(x, s) in &ring {
                    if x >= cutoff { buf.push(s); }
                }
                if buf.len() < min_act { sus = 0; continue; }
                let top_k = ((buf.len() as f32 * 0.15).ceil() as usize).max(sustain).min(buf.len());
                buf.sort_by(|a, b| b.total_cmp(a));
                let ws: f32 = buf.iter().take(top_k).sum::<f32>() / top_k as f32;
                ws_out[k] = ws;
                if ws >= thr_l16 {
                    sus += 1;
                    if sus >= sustain {
                        sus = 0;
                        cd_left = cd;
                        if cd > 0 { ring.clear(); }
                        trigs.push(tf);
                    }
                } else {
                    sus = 0;
                }
            }
            (trigs, ws_out)
        };

        let show_arm = |lbl: &str, trigs: &[usize], ws: &[f32]| {
            let slice: Vec<String> = (4680..=4686)
                .map(|tf| format!("{}:{:+.4}", tf, ws[tf - c0_tok]))
                .collect();
            println!("  {:<42} trigs={:?} | ws[4680..4686]=[{}]", lbl, trigs, slice.join(" "));
        };

        let (t, w) = run_custom_gate(&sc_neg, &enc_neg_c.rms, None, false, 18);
        show_arm("1a. PureNeg (normal, no clear)", &t, &w);
        let (t, w) = run_custom_gate(&sc_u0, &enc_u0_c.rms, None, false, 18);
        show_arm("1b. Unk@0dB (normal, cd=18)", &t, &w);
        let (t, w) = run_custom_gate(&sc_j0, &enc_j0_c.rms, None, false, 18);
        show_arm("1c. JP@0dB  (normal, cd=18)", &t, &w);
        let (t, w) = run_custom_gate(&sc_jm3, &enc_jm3_c.rms, None, false, 18);
        show_arm("1d. JP@-3dB (normal, cd=18)", &t, &w);

        // Sol's exact discriminator: PureNeg untouched scores & RMS, forced ring clear through 4673 / 4674
        let (t, w) = run_custom_gate(&sc_neg, &enc_neg_c.rms, Some(4673), false, 18);
        show_arm("2a. PureNeg + forced clear <=4673 (Sol)", &t, &w);
        let (t, w) = run_custom_gate(&sc_neg, &enc_neg_c.rms, Some(4674), false, 18);
        show_arm("2b. PureNeg + forced clear <=4674 (Sol)", &t, &w);

        // Opposite control: Overlay streams starting at 4659 (no Slot-19 trigger / no ring clear at 4673..4674)
        let (t, w) = run_custom_gate(&sc_u0, &enc_u0_c.rms, Some(4658), false, 18);
        show_arm("3a. Unk@0dB starting 4659 (no cd clear)", &t, &w);
        let (t, w) = run_custom_gate(&sc_j0, &enc_j0_c.rms, Some(4658), false, 18);
        show_arm("3b. JP@0dB  starting 4659 (no cd clear)", &t, &w);
        let (t, w) = run_custom_gate(&sc_jm3, &enc_jm3_c.rms, Some(4658), false, 18);
        show_arm("3c. JP@-3dB starting 4659 (no cd clear)", &t, &w);

        // Fix candidate: keep full 15-frame RMS history across cooldown while still clearing score ring!
        let (t, w) = run_custom_gate(&sc_u0, &enc_u0_c.rms, None, true, 18);
        show_arm("4a. Unk@0dB + keep_rms_ring (cd=18)", &t, &w);
        let (t, w) = run_custom_gate(&sc_j0, &enc_j0_c.rms, None, true, 18);
        show_arm("4b. JP@0dB  + keep_rms_ring (cd=18)", &t, &w);
        let (t, w) = run_custom_gate(&sc_jm3, &enc_jm3_c.rms, None, true, 18);
        show_arm("4c. JP@-3dB + keep_rms_ring (cd=18)", &t, &w);
        let (t, w) = run_custom_gate(&sc_neg, &enc_neg_c.rms, Some(4674), true, 18);
        show_arm("4d. PureNeg + clear<=4674 + keep_rms_ring", &t, &w);

        println!("FRAME_4684_DISCRIMINATOR_OK");
        return Ok(());
    }

    let enc_neg_orig = encode_long_stream_multi(&mel_ex, &encoder, &device, &bg_room_a_orig);
    let enc_unk0_orig = encode_long_stream_multi(&mel_ex, &encoder, &device, &st_unk0_orig);
    let enc_jp0_orig = encode_long_stream_multi(&mel_ex, &encoder, &device, &st_jp0_orig);
    let enc_jpm3_orig = encode_long_stream_multi(&mel_ex, &encoder, &device, &st_jpm3_orig);

    // Forensic dissection of RIR2VBoth_L16 on ORIG_3342eb66
    {
        let mut bank16 = SpeakerBank::new(DIM)?;
        bank16.push("JP", vp_l16.clone(), thr_l16)?;
        let sc_neg = frame_scores_of(&vp_l16, &enc_neg_orig.l16, enc_neg_orig.n_f)?;
        let sc_u0 = frame_scores_of(&vp_l16, &enc_unk0_orig.l16, enc_unk0_orig.n_f)?;
        let sc_j0 = frame_scores_of(&vp_l16, &enc_jp0_orig.l16, enc_jp0_orig.n_f)?;
        let sc_jm3 = frame_scores_of(&vp_l16, &enc_jpm3_orig.l16, enc_jpm3_orig.n_f)?;
        let (_, ws_neg) = run_scalar_gate(&sc_neg, &enc_neg_orig.rms, thr_l16, 3, 0)?;
        let (_, ws_u0) = run_scalar_gate(&sc_u0, &enc_unk0_orig.rms, thr_l16, 3, 0)?;
        let (_, ws_j0) = run_scalar_gate(&sc_j0, &enc_jp0_orig.rms, thr_l16, 3, 0)?;
        let (_, ws_jm3) = run_scalar_gate(&sc_jm3, &enc_jpm3_orig.rms, thr_l16, 3, 0)?;

        for &sustain in &[2usize, 3] {
            let e_neg = eval_stream_bank(&bank16, DIM, &enc_neg_orig.l16, &enc_neg_orig.rms, enc_neg_orig.n_f, sustain, 18, &[])?;
            let e_u0 = eval_stream_bank(&bank16, DIM, &enc_unk0_orig.l16, &enc_unk0_orig.rms, enc_unk0_orig.n_f, sustain, 18, &spans_orig)?;
            let e_j0 = eval_stream_bank(&bank16, DIM, &enc_jp0_orig.l16, &enc_jp0_orig.rms, enc_jp0_orig.n_f, sustain, 18, &spans_orig)?;
            let e_jm3 = eval_stream_bank(&bank16, DIM, &enc_jpm3_orig.l16, &enc_jpm3_orig.rms, enc_jpm3_orig.n_f, sustain, 18, &spans_orig)?;
            let (b0, jo0, uo0, n0) = paired_2x2(&e_j0, &e_u0);
            let (bm, jom, uom, nm) = paired_2x2(&e_jm3, &e_u0);
            println!(
                "\n  ORIG_RECON RIR2VBoth_L16 s={}: PureNeg={}(cd0={}) | Unk@0={}/30(rep={} out={} cd0={}) | JP@0={}/30(rep={} out={}) | JP@-3={}/30(rep={} out={})",
                sustain, e_neg.outside, e_neg.raw_cd0,
                e_u0.hits, e_u0.repeats, e_u0.outside, e_u0.raw_cd0,
                e_j0.hits, e_j0.repeats, e_j0.outside,
                e_jm3.hits, e_jm3.repeats, e_jm3.outside
            );
            println!(
                "    2x2 PAIRED [JP@0dB vs SeatSwapUnk@0dB, equal level]: both={} JP_only={} stranger_only={} neither={} (check: b+u={}=={}, b+j={}=={})",
                b0, jo0, uo0, n0, b0 + uo0, e_u0.hits, b0 + jo0, e_j0.hits
            );
            println!(
                "    2x2 PAIRED [JP@-3dB vs SeatSwapUnk@0dB, diff levels]: both={} JP_only={} stranger_only={} neither={} (check: b+u={}=={}, b+j={}=={})",
                bm, jom, uom, nm, bm + uom, e_u0.hits, bm + jom, e_jm3.hits
            );
            if sustain == 3 {
                println!("\n  --- FULL 30-SLOT FORENSIC TABLE (ORIG_3342eb66, RIR2VBoth_L16, s=3, thr={:.4}, grace=+12f) ---", thr_l16);
                println!("  NOTE: In 3342eb66, paired_slots sets len = min(jp_raw, unk_raw), so used_end is identical for JP & Unk; raw_end columns show unclipped clip ends per Pisib f67c18ee.");
                println!("  slot | kind  | uRate | s0..s1 (used/jpRaw/unkRaw) | peakW(Neg/Unk0/JP0/JP-3) | trig_Unk0(dtEnd/dtJRaw/dtURaw) | trig_JP0(dtEnd) | trig_JP-3(dtEnd) | 0dB_pair | bg_under");
                for i in 0..30 {
                    let (s0, s1) = spans_orig[i];
                    let (start_smp, used_len) = slots_orig[i];
                    let used_toks = used_len / SAMPLES_PER_TOK;
                    let jp_raw_toks = jp_rev_a[i].len() / SAMPLES_PER_TOK;
                    let unk_raw_toks = un_rev_a[i].len() / SAMPLES_PER_TOK;
                    let jp_raw_end = (start_smp + jp_rev_a[i].len()) / SAMPLES_PER_TOK;
                    let unk_raw_end = (start_smp + un_rev_a[i].len()) / SAMPLES_PER_TOK;
                    let w_end = (s1 + 12).min(enc_neg_orig.n_f.saturating_sub(1));
                    let pk = |ws: &[f32]| -> f32 {
                        ws[s0..=w_end].iter().copied().fold(f32::NEG_INFINITY, f32::max)
                    };
                    let fmt_tr_full = |tr: &[usize]| -> String {
                        if tr.is_empty() {
                            "-".to_string()
                        } else {
                            tr.iter()
                                .map(|&tf| {
                                    format!(
                                        "{}({:+}/{:+}/{:+})",
                                        tf,
                                        tf as isize - s1 as isize,
                                        tf as isize - jp_raw_end as isize,
                                        tf as isize - unk_raw_end as isize
                                    )
                                })
                                .collect::<Vec<_>>()
                                .join(",")
                        }
                    };
                    let fmt_tr_short = |tr: &[usize]| -> String {
                        if tr.is_empty() {
                            "-".to_string()
                        } else {
                            tr.iter()
                                .map(|&tf| format!("{}({:+})", tf, tf as isize - s1 as isize))
                                .collect::<Vec<_>>()
                                .join(",")
                        }
                    };
                    let pair_lbl = match (!e_j0.slot_trigs[i].is_empty(), !e_u0.slot_trigs[i].is_empty()) {
                        (true, true) => "BOTH",
                        (true, false) => "JP_ONLY",
                        (false, true) => "UNK_ONLY!",
                        (false, false) => "NEITHER",
                    };
                    let bg_desc = describe_bg_at(&bg_meta_orig, s0, s1);
                    println!(
                        "  {:>4} | {:<5} | {:.2}x | {:4}..{:4} ({:2}/{:2}/{:2}) | {:+.3}/{:+.3}/{:+.3}/{:+.3} | {:<30} | {:<15} | {:<16} | {:<9} | {}",
                        i,
                        if jp_is_short_30[i] { "Short" } else { "Long" },
                        unk_rates_30[i],
                        s0, s1, used_toks, jp_raw_toks, unk_raw_toks,
                        pk(&ws_neg), pk(&ws_u0), pk(&ws_j0), pk(&ws_jm3),
                        fmt_tr_full(&e_u0.slot_trigs[i]),
                        fmt_tr_short(&e_j0.slot_trigs[i]),
                        fmt_tr_short(&e_jm3.slot_trigs[i]),
                        pair_lbl,
                        bg_desc
                    );
                }
                let dump_outside = |name: &str, out_trigs: &[usize]| {
                    for &tf in out_trigs {
                        let mut best_i = 0usize;
                        let mut best_d = isize::MAX;
                        for (i, &(s0, s1)) in spans_orig.iter().enumerate() {
                            let d = if tf < s0 { tf as isize - s0 as isize } else { tf as isize - s1 as isize };
                            if d.abs() < best_d.abs() { best_d = d; best_i = i; }
                        }
                        let (s0, s1) = spans_orig[best_i];
                        let (start_smp, _) = slots_orig[best_i];
                        let jp_raw_end = (start_smp + jp_rev_a[best_i].len()) / SAMPLES_PER_TOK;
                        let unk_raw_end = (start_smp + un_rev_a[best_i].len()) / SAMPLES_PER_TOK;
                        println!(
                            "  OUTSIDE_TRIG [{name}]: frame={tf} nearest_slot={best_i} ({s0}..{s1}) dt_end={:+} dt_jpRaw={:+} dt_unkRaw={:+} bg={}",
                            tf as isize - s1 as isize,
                            tf as isize - jp_raw_end as isize,
                            tf as isize - unk_raw_end as isize,
                            describe_bg_at(&bg_meta_orig, tf.saturating_sub(14), tf)
                        );
                    }
                };
                dump_outside("Unk@0dB s=3", &e_u0.outside_trigs);
                dump_outside("JP@0dB s=3", &e_j0.outside_trigs);
                dump_outside("JP@-3dB s=3", &e_jm3.outside_trigs);
            } else {
                let mut uo_slots = Vec::new();
                let mut both_slots = Vec::new();
                for i in 0..30 {
                    match (!e_j0.slot_trigs[i].is_empty(), !e_u0.slot_trigs[i].is_empty()) {
                        (true, true) => both_slots.push(i),
                        (false, true) => uo_slots.push(i),
                        _ => {}
                    }
                }
                println!("    s=2 0dB slot sets: both={:?} stranger_only={:?}", both_slots, uo_slots);
                for &(name, trs) in &[
                    ("Unk@0dB s=2", e_u0.outside_trigs.as_slice()),
                    ("JP@0dB s=2", e_j0.outside_trigs.as_slice()),
                    ("JP@-3dB s=2", e_jm3.outside_trigs.as_slice()),
                ] {
                    for &tf in trs {
                        println!("    OUTSIDE_TRIG [{name}]: frame={tf} bg={}", describe_bg_at(&bg_meta_orig, tf.saturating_sub(14), tf));
                    }
                }
            }
        }
    }

    run_all_arms_on_streams("ORIG_3342eb66", &enc_neg_orig, &enc_unk0_orig, &enc_jp0_orig, &enc_jpm3_orig, &spans_orig)?;

    // =========================================================================
    // PART 2: CORRECTED WIDER-COVERAGE ROOM-A SOUNDTRACK (ASTRA 4b828e67 + SOL c42cb33d)
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("PART 2: CORRECTED WIDER-COVERAGE ROOM-A SOUNDTRACK (0 SKIPPED TV CLIPS, VARIED PITCH PER PASS)");
    println!("==========================================================================================================");
    let mut rng_v2 = Rng::new(20261217);
    let mut bg_dry_corr = vec![0.0f32; stream_len];
    let mut bg_meta_corr: Vec<BgSegMeta> = Vec::new();
    let mut pos = 0usize;
    let mut seg_i = 0usize;
    let mut tv_speech_idx = 0usize;
    let mut corr_tv_counts = vec![0usize; tv_pool.len()];
    let mut corr_tv_rate_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    while pos < stream_len {
        let (seg, lbl) = if seg_i % 5 == 4 {
            (synth_room_nonspeech(seg_i % 4, SR * 2, &mut rng_v2), format!("NS:{}", ns_kind_name(seg_i % 4)))
        } else {
            let rates = [0.78f32, 1.06, 1.32];
            let tv_i = tv_speech_idx % tv_pool.len();
            let pass = tv_speech_idx / tv_pool.len();
            let r_idx = (tv_i + pass) % rates.len();
            let rate = rates[r_idx];
            corr_tv_counts[tv_i] += 1;
            corr_tv_rate_pairs.insert((tv_i, r_idx));
            tv_speech_idx += 1;
            (resample_pitch(&tv_pool[tv_i], rate), format!("TV{:02}@{:.2}x", tv_i, rate))
        };
        let take = seg.len().min(stream_len - pos);
        bg_dry_corr[pos..pos + take].copy_from_slice(&seg[..take]);
        bg_meta_corr.push(BgSegMeta {
            start_f: pos / SAMPLES_PER_TOK,
            end_f: (pos + take) / SAMPLES_PER_TOK,
            label: lbl,
        });
        pos += take + (SR / 5);
        seg_i += 1;
    }
    let unique_tv_corr = corr_tv_counts.iter().filter(|&&c| c > 0).count();
    let min_c = corr_tv_counts.iter().copied().min().unwrap_or(0);
    let max_c = corr_tv_counts.iter().copied().max().unwrap_or(0);
    println!(
        "  CORR_SOUNDTRACK_COVERAGE: total_segs={} speech_segs={} unique_tv_clips={}/30 min_plays={} max_plays={} unique_(clip,rate)_pairs={}/90",
        seg_i, tv_speech_idx, unique_tv_corr, min_c, max_c, corr_tv_rate_pairs.len()
    );
    let bg_room_a_corr = convolve_rir(&bg_dry_corr, &rir_a_tv, false, TARGET_RMS);
    let (_slots_corr, spans_corr, st_unk0_corr, st_jp0_corr, st_jpm3_corr) = build_slots_and_streams("CORR_WIDER", &bg_room_a_corr);

    let enc_neg_corr = encode_long_stream_multi(&mel_ex, &encoder, &device, &bg_room_a_corr);
    let enc_unk0_corr = encode_long_stream_multi(&mel_ex, &encoder, &device, &st_unk0_corr);
    let enc_jp0_corr = encode_long_stream_multi(&mel_ex, &encoder, &device, &st_jp0_corr);
    let enc_jpm3_corr = encode_long_stream_multi(&mel_ex, &encoder, &device, &st_jpm3_corr);

    run_all_arms_on_streams("CORR_WIDER", &enc_neg_corr, &enc_unk0_corr, &enc_jp0_corr, &enc_jpm3_corr, &spans_corr)?;

    // =========================================================================
    // PART 3: HELD-OUT PAIRED SNR LADDER (ROOM A & ROOM B+MEMS, +3 / 0 / -3 / -6 dB)
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("PART 3: PAIRED OVERLAP SNR LADDER (+3, 0, -3, -6 dB) ACROSS ROOM A & ROOM B+MEMS (ALL 10 ARMS)");
    println!("==========================================================================================================");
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
        for &snr in &[0.0f32, -3.0, -6.0] {
            let mut jp_mix_t = Vec::with_capacity(30);
            let mut un_mix_t = Vec::with_capacity(30);
            let (mut floors, mut clips) = (0usize, 0usize);
            for i in 0..30 {
                let len = jp_rev[i].len().min(un_rev[i].len()).min(tv_rev[i].len());
                let (mix_j, _, fj, cj) = mix_at_snr_audited(&tv_rev[i][..len], &jp_rev[i][..len], snr);
                let (mix_u, _, fu, cu) = mix_at_snr_audited(&tv_rev[i][..len], &un_rev[i][..len], snr);
                if fj { floors += 1; }
                if fu { floors += 1; }
                clips += cj + cu;
                jp_mix_t.push(extract_multi_taps(&mel_ex, &encoder, &device, &mix_j));
                un_mix_t.push(extract_multi_taps(&mel_ex, &encoder, &device, &mix_u));
            }
            println!("  --- {rlbl} SNR={snr:+.0}dB (floors={floors} clips={clips}) ---");
            let single_and_cat: [(&str, TapChoice, &SpeakerVoiceprint, f32); 7] = [
                ("L08", TapChoice::L08, &vp_l08, thr_l08),
                ("L16 (landed)", TapChoice::L16, &vp_l16, thr_l16),
                ("L24", TapChoice::L24, &vp_l24, thr_l24),
                ("L32Pre", TapChoice::L32, &vp_l32, thr_l32),
                ("L08+16_Cat", TapChoice::Cat08_16, &vp_c0816, thr_c0816),
                ("L16+24_Cat", TapChoice::Cat16_24, &vp_c1624, thr_c1624),
                ("L08+16+24_Cat", TapChoice::Cat08_16_24, &vp_c081624, thr_c081624),
            ];
            for &(albl, ch, vp, thr) in &single_and_cat {
                let sj: Vec<f32> = jp_mix_t.iter().map(|c| vp.score(&c.view(ch), c.n_tok, Some(&c.active)).unwrap().top15_cos).collect();
                let su: Vec<f32> = un_mix_t.iter().map(|c| vp.score(&c.view(ch), c.n_tok, Some(&c.active)).unwrap().top15_cos).collect();
                let jh = sj.iter().filter(|&&x| x >= thr).count();
                let uf = su.iter().filter(|&&x| x >= thr).count();
                let pw = sj.iter().zip(&su).filter(|&(j, u)| j > u).count();
                println!("  {:<14} | JP={:2}/30 | UnkFA={:2}/30 | MatchPair={:2}/30 | AUROC={:.4}", albl, jh, uf, pw, auroc(&sj, &su));
            }
            let avg_specs: [(&str, Vec<&SpeakerVoiceprint>, Vec<TapChoice>, f32); 3] = [
                ("L08+16_Avg", vec![&vp_l08, &vp_l16], vec![TapChoice::L08, TapChoice::L16], thr_avg_0816),
                ("L16+24_Avg", vec![&vp_l16, &vp_l24], vec![TapChoice::L16, TapChoice::L24], thr_avg_1624),
                ("L08+16+24_Avg", vec![&vp_l08, &vp_l16, &vp_l24], vec![TapChoice::L08, TapChoice::L16, TapChoice::L24], thr_avg_081624),
            ];
            for (albl, vps, chs, thr) in &avg_specs {
                let eval_vec = |cs: &[MultiTaps]| -> Result<Vec<f32>> {
                    cs.iter().map(|c| {
                        let vs: Vec<Vec<f32>> = chs.iter().map(|&ch| c.view(ch)).collect();
                        let refs: Vec<&[f32]> = vs.iter().map(|v| v.as_slice()).collect();
                        clip_score_avg(vps, &refs, c.n_tok, &c.active)
                    }).collect()
                };
                let sj = eval_vec(&jp_mix_t)?;
                let su = eval_vec(&un_mix_t)?;
                let jh = sj.iter().filter(|&&x| x >= *thr).count();
                let uf = su.iter().filter(|&&x| x >= *thr).count();
                let pw = sj.iter().zip(&su).filter(|&(j, u)| j > u).count();
                println!("  {:<14} | JP={:2}/30 | UnkFA={:2}/30 | MatchPair={:2}/30 | AUROC={:.4}", albl, jh, uf, pw, auroc(&sj, &su));
            }
            let _ = std::io::stdout().flush();
        }
    }

    println!("\nMOVIE_NIGHT_MULTITAP_STUDY_OK total_s={:.1}", t0.elapsed().as_secs_f64());
    Ok(())
}
