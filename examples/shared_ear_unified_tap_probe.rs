//! Stage 6C Shared-Ear Unified-Tap Decision Probe (`e97f1ce7`).
//!
//! Strictly non-sampling (`MiniModel::open_pass0_from_store`, 18/48 visits, zero `lm_head`,
//! zero generated tokens; zero private WAVs written to disk; zero private transcripts or IDs logged).
//!
//! Decides empirically which single streaming-compatible `1280`-D Voxtral `FastEncoder` frame tap
//! `Ears::listen_with_prosody` should emit before any live resident writes
//! `VOXTRAL_PROSODY_FRAMES_MIME` to the pile:
//! - `L32Pre` (current `hear.rs` baseline)
//! - `L16` (pure mid-depth layer 16)
//! - `Fused(L16+L32)`: per-frame unit-RMS sum `(rms_norm(L16) + rms_norm(L32)) / sqrt(2)`
//! - `Fused(L08+L16+L32)`: per-frame unit-RMS sum `(rms_norm(L08) + rms_norm(L16) + rms_norm(L32)) / sqrt(3)`
//!
//! Evaluates all 4 candidates side-by-side through the exact same frozen `OrthoIsometry` +
//! `MiniModel::open_pass0_from_store` across ALL 4 auditory axes in one co-resident run:
//! 1. **Axis 1 (Spoken `TokAdd_Ortho` on Real Human Discord Speech, chronological future-day split):**
//!    Exact production `OrthoIsometry::align_and_project` -> `TokenDelta` -> `pass0_tap_with_token_deltas`
//!    on punctuation-stripped transcripts (`a = 0.00 / 0.50 / 1.00`, Matched vs Mismatched audio control).
//! 2. **Axis 2 (Wordless 6A 6-class Living-Room OOD Timbre & Speech-vs-NonSpeech, `-31.06 dBFS` unclipped, `K=16`).**
//! 3. **Axis 3 (Wordless 6C Strict Held-Out-Tempo Knock Rhythm, `210-275 ms` -> `315-385 ms`, `K=16`).**
//! 4. **Axis 4 (Breeze 32-take Vocal Proprioception: same-hop `hushed` vs `Professional.` + 9-take drift ordering).**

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
            session::{MiniModel, MiniSession, TokenDelta, configure_bounded_host_uploads},
            shared_ear::{OrthoIsometry, VOXTRAL_ENC_DIM},
        },
        voxtral::{
            config::{DOWNSAMPLE, N_LEFT_PAD_TOKENS, SAMPLES_PER_TOK, delay_tokens},
            fast::PromptLane,
            pipeline::{SttPipeline, pad_audio},
        },
    },
    persist::read_model_pile_snapshot_read_only,
};
use std::collections::{BTreeMap, HashMap};
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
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
const TARGET_RMS: f32 = 0.028; // -31.06 dBFS, zero clipping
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

#[derive(Clone, Copy, Debug)]
enum TapArm {
    L32Pre = 0,
    L16 = 1,
    Fused16_32 = 2,
    Fused08_16_32 = 3,
}

const ALL_TAPS: [(TapArm, &str); 4] = [
    (TapArm::L32Pre, "L32Pre (current)"),
    (TapArm::L16, "L16 (mid-depth)"),
    (TapArm::Fused16_32, "Fused(L16+L32)"),
    (TapArm::Fused08_16_32, "Fused(L08+L16+L32)"),
];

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

// ── Audio I/O & Room Synthesis (Exact Unclipped Stage 6B Protocol) ─────────

fn parse_wav_mono_16k(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(bytes.len() >= 44 && &bytes[0..4] == b"RIFF", "not wav");
    let mut sr = 0u32;
    let mut channels = 0u16;
    let mut bits = 0u16;
    let mut fmt_tag = 1u16;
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
    let delay = rng.range(24.0, 96.0) as usize;
    let refl = rng.range(0.08, 0.22);
    let mut out = sig.clone();
    for i in delay..CLIP_LEN {
        out[i] += refl * sig[i - delay];
    }
    let rms_sig = (out.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / CLIP_LEN as f64).sqrt() as f32;
    if rms_sig > 1e-7 {
        let sc = TARGET_RMS / rms_sig;
        for v in &mut out {
            *v *= sc;
        }
    }
    if add_bed {
        let bed_level = TARGET_RMS * rng.range(0.02, 0.06);
        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        for v in &mut out {
            let w = rng.gauss();
            b0 = 0.997 * b0 + w * 0.029;
            b1 = 0.985 * b1 + w * 0.032;
            b2 = 0.950 * b2 + w * 0.048;
            *v += (b0 + b1 + b2) * bed_level * 3.0;
        }
    }
    let rms_final = (out.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / CLIP_LEN as f64).sqrt() as f32;
    if rms_final > 1e-7 {
        let sc = TARGET_RMS / rms_final;
        for v in &mut out {
            *v = (*v * sc).clamp(-0.98, 0.98);
        }
    }
    out
}

fn verify_unclipped_rms(tag: &str, clips: &[(Vec<f32>, usize)], n_cls: usize) -> Result<()> {
    for c in 0..n_cls {
        let mut max_peak = 0.0f32;
        let mut clipped = 0usize;
        let mut count = 0usize;
        for (pcm, y) in clips {
            if *y != c {
                continue;
            }
            count += 1;
            let rms = (pcm.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / pcm.len() as f64).sqrt() as f32;
            let rms_db = 20.0 * rms.max(1e-9).log10();
            let tgt_db = 20.0 * TARGET_RMS.log10();
            ensure!((rms_db - tgt_db).abs() <= 0.05, "{tag} cls {c}: RMS drift {rms_db:.3}");
            for &v in pcm {
                let av = v.abs();
                max_peak = max_peak.max(av);
                if av >= 0.95 {
                    clipped += 1;
                }
            }
        }
        ensure!(clipped == 0 && max_peak < 0.95, "{tag} cls {c}: clipped={clipped} peak={max_peak}");
        if count > 0 {
            let _ = count;
        }
    }
    Ok(())
}

fn synth_knock(
    rng: &mut Rng,
    f_lo: f32,
    f_hi: f32,
    n_taps: usize,
    irregular: Option<bool>,
    ioi_range_s: (f32, f32),
) -> Vec<f32> {
    let mut sig = vec![0.0f32; CLIP_LEN];
    let f1 = rng.range(f_lo, f_hi);
    let f2 = f1 * rng.range(2.15, 2.85);
    let f3 = f1 * rng.range(3.9, 5.1);
    let d1 = rng.range(38.0, 72.0);
    let d2 = rng.range(75.0, 140.0);
    let base_ioi = rng.range(ioi_range_s.0, ioi_range_s.1);
    let t0 = rng.range(0.10, 0.20);
    let mut times = Vec::with_capacity(n_taps);
    let mut cur = t0;
    for k in 0..n_taps {
        times.push(cur);
        let step = match irregular {
            None => base_ioi * rng.range(0.85, 1.15),
            Some(false) => base_ioi * rng.range(0.97, 1.03),
            Some(true) => {
                if k % 2 == 0 {
                    base_ioi * rng.range(0.45, 0.58)
                } else {
                    base_ioi * rng.range(1.42, 1.62)
                }
            }
        };
        cur += step;
    }
    for &tk in &times {
        let i0 = (tk * SR as f32) as usize;
        let amp = rng.range(0.7, 1.0);
        for dt in 0..1600 {
            if i0 + dt >= CLIP_LEN {
                break;
            }
            let t = dt as f32 / SR as f32;
            let click = (-t * 260.0).exp() * rng.gauss() * 0.35;
            let body = (-t * d1).exp() * (2.0 * PI * f1 * t).sin()
                + 0.45 * (-t * d2).exp() * (2.0 * PI * f2 * t).sin()
                + 0.22 * (-t * d2 * 1.3).exp() * (2.0 * PI * f3 * t).sin();
            sig[i0 + dt] += amp * (click + body);
        }
    }
    finalize_room_clip(sig, rng, true)
}

fn synth_guitar_chord(rng: &mut Rng, root_midi: f32, minor: bool) -> Vec<f32> {
    let mut sig = vec![0.0f32; CLIP_LEN];
    let intervals: [f32; 4] = if minor { [0.0, 3.0, 7.0, 12.0] } else { [0.0, 4.0, 7.0, 12.0] };
    let damp = rng.range(0.992, 0.997);
    let strum = rng.range(0.012, 0.032);
    let onset0 = rng.range(0.06, 0.16);
    for (si, &semi) in intervals.iter().enumerate() {
        let freq = 440.0 * 2.0f32.powf((root_midi + semi - 69.0) / 12.0);
        let period = ((SR as f32) / freq).round().max(8.0) as usize;
        let mut buf: Vec<f32> = (0..period).map(|_| rng.range(-1.0, 1.0)).collect();
        let i0 = ((onset0 + si as f32 * strum) * SR as f32) as usize;
        let mut p = 0usize;
        for i in i0..CLIP_LEN {
            let next = (p + 1) % period;
            let y = 0.5 * damp * (buf[p] + buf[next]);
            buf[p] = y;
            sig[i] += y * 0.35;
            p = next;
        }
    }
    finalize_room_clip(sig, rng, true)
}

fn synth_bell_chime(rng: &mut Rng, f_lo: f32, f_hi: f32) -> Vec<f32> {
    let mut sig = vec![0.0f32; CLIP_LEN];
    let f0 = rng.range(f_lo, f_hi);
    let ratios = [1.0f32, 2.0, 2.756, 4.07, 5.404];
    let amps = [1.0f32, 0.60, 0.42, 0.25, 0.14];
    let decays = [2.2f32, 3.1, 4.5, 6.2, 8.5];
    let i0 = (rng.range(0.08, 0.22) * SR as f32) as usize;
    for i in i0..CLIP_LEN {
        let t = (i - i0) as f32 / SR as f32;
        let mut s = 0.0f32;
        for k in 0..ratios.len() {
            s += amps[k] * (-t * decays[k]).exp() * (2.0 * PI * f0 * ratios[k] * t).sin();
        }
        sig[i] = s;
    }
    finalize_room_clip(sig, rng, true)
}

fn synth_room_ambient(rng: &mut Rng, test_domain: bool) -> Vec<f32> {
    let mut sig = vec![0.0f32; CLIP_LEN];
    let mains = if test_domain { 60.0 } else { 50.0 };
    let fan = if test_domain { rng.range(165.0, 290.0) } else { rng.range(85.0, 155.0) };
    let ph1 = rng.range(0.0, 2.0 * PI);
    let ph2 = rng.range(0.0, 2.0 * PI);
    let mut lp = 0.0f32;
    let alpha = if test_domain { 0.06 } else { 0.11 };
    for i in 0..CLIP_LEN {
        let t = i as f32 / SR as f32;
        lp += alpha * (rng.gauss() - lp);
        sig[i] = lp * 0.8
            + 0.22 * (2.0 * PI * mains * t + ph1).sin()
            + 0.10 * (2.0 * PI * 2.0 * mains * t).sin()
            + 0.18 * (2.0 * PI * fan * t + ph2).sin();
    }
    finalize_room_clip(sig, rng, false)
}

fn synth_nonverbal_vocal(rng: &mut Rng, test_domain: bool) -> Vec<f32> {
    let mut sig = vec![0.0f32; CLIP_LEN];
    let is_laugh = rng.f32() > 0.5;
    if is_laugh {
        let n_ha = if test_domain { 5 } else { 4 };
        let f0_base = if test_domain { rng.range(210.0, 310.0) } else { rng.range(120.0, 195.0) };
        let rate = rng.range(0.18, 0.24);
        let t0 = rng.range(0.08, 0.16);
        let mut phase = 0.0f32;
        let mut f1 = 0.0f32;
        let mut f1_v = 0.0f32;
        let w_f = 2.0 * PI * rng.range(580.0, 820.0) / SR as f32;
        for i in 0..CLIP_LEN {
            let t = i as f32 / SR as f32;
            let mut env = 0.0f32;
            for k in 0..n_ha {
                let dt = t - (t0 + k as f32 * rate);
                if dt > 0.0 && dt < 0.14 {
                    env += (PI * dt / 0.14).sin().powi(2);
                }
            }
            let f0 = f0_base * (1.0 - 0.15 * t);
            phase += 2.0 * PI * f0 / SR as f32;
            let src = env * (phase.sin() + 0.45 * (2.0 * phase).sin() + 0.35 * rng.gauss());
            let acc = w_f * w_f * (src - f1) - 0.08 * w_f * f1_v;
            f1_v += acc;
            f1 += f1_v;
            sig[i] = f1;
        }
    } else {
        let mut bp = 0.0f32;
        let mut bp_v = 0.0f32;
        let w_c = 2.0 * PI * (if test_domain { rng.range(950.0, 1500.0) } else { rng.range(450.0, 850.0) }) / SR as f32;
        let t0 = rng.range(0.10, 0.25);
        let dur = rng.range(0.85, 1.15);
        for i in 0..CLIP_LEN {
            let t = i as f32 / SR as f32;
            let env = if t > t0 && t < t0 + dur {
                let u = (t - t0) / dur;
                (PI * u).sin() * (1.2 - 0.6 * u)
            } else {
                0.0
            };
            let src = env * rng.gauss();
            let acc = w_c * w_c * (src - bp) - 0.35 * w_c * bp_v;
            bp_v += acc;
            bp += bp_v;
            sig[i] = bp;
        }
    }
    finalize_room_clip(sig, rng, true)
}

// ── Per-Frame RMS Fusion & Voxtral Tap Extraction ──────────────────────────

fn rms_norm_frames(frames: &[f32], n_frames: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_frames * dim];
    for t in 0..n_frames {
        let src = &frames[t * dim..(t + 1) * dim];
        let dst = &mut out[t * dim..(t + 1) * dim];
        let sq: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0 / (sq / dim as f64).sqrt().max(1e-7) as f32;
        for d in 0..dim {
            dst[d] = src[d] * inv;
        }
    }
    out
}

fn fuse_unit_rms_frames(seqs: &[&[f32]], n_frames: usize, dim: usize) -> Vec<f32> {
    let normed: Vec<Vec<f32>> = seqs.iter().map(|s| rms_norm_frames(s, n_frames, dim)).collect();
    let scale = 1.0 / (seqs.len() as f32).sqrt();
    let mut out = vec![0.0f32; n_frames * dim];
    for v in &normed {
        for i in 0..out.len() {
            out[i] += v[i] * scale;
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
    slice.into_data().convert::<f32>().to_vec::<f32>().unwrap()
}

/// Extract all 4 `1280`-D candidate tap frame sequences (`[n_tok, 1280]` each) from ONE single
/// Voxtral `FastEncoder::forward_tapped` pass over `pcm`.
fn extract_four_taps(ears: &Ears, pcm: &[f32]) -> ([Vec<f32>; 4], usize) {
    let stt = ears.transcriber();
    let n_delay = delay_tokens(480);
    let n_active = pcm.len().div_ceil(SAMPLES_PER_TOK).max(1);
    let padded = pad_audio(pcm, n_delay);
    let mel = stt.mel(&padded, true);
    let stem = stt.encoder.stem(mel);
    let mut enc_caches = stt.encoder.new_caches();
    let (l32_t, taps) = stt.encoder.forward_tapped(stem, &mut enc_caches, &[8, 16]);
    let [_, total_enc, _] = l32_t.dims();
    let max_tok = (total_enc / DOWNSAMPLE).saturating_sub(N_LEFT_PAD_TOKENS);
    let n_tok = n_active.min(max_tok).max(1);

    let mut l8 = Vec::new();
    let mut l16 = Vec::new();
    for (layer, t) in taps {
        if layer == 8 {
            l8 = pool_4x_active(&t, N_LEFT_PAD_TOKENS, n_tok, VOXTRAL_ENC_DIM);
        } else if layer == 16 {
            l16 = pool_4x_active(&t, N_LEFT_PAD_TOKENS, n_tok, VOXTRAL_ENC_DIM);
        }
    }
    let l32 = pool_4x_active(&l32_t, N_LEFT_PAD_TOKENS, n_tok, VOXTRAL_ENC_DIM);
    let f16_32 = fuse_unit_rms_frames(&[&l16, &l32], n_tok, VOXTRAL_ENC_DIM);
    let f08_16_32 = fuse_unit_rms_frames(&[&l8, &l16, &l32], n_tok, VOXTRAL_ENC_DIM);
    ([l32, l16, f16_32, f08_16_32], n_tok)
}

fn body_tail_pool(hidden: &[f32], n_utter: usize, dim: usize) -> Vec<f32> {
    let total_rows = hidden.len() / dim;
    let body_end = n_utter.min(total_rows).max(1);
    let mut mean = vec![0.0f32; dim];
    for t in 0..body_end {
        let row = &hidden[t * dim..(t + 1) * dim];
        for d in 0..dim {
            mean[d] += row[d];
        }
    }
    let inv = 1.0 / body_end as f32;
    for v in &mut mean {
        *v *= inv;
    }
    let last = &hidden[(total_rows - 1) * dim..total_rows * dim];
    let mut out = Vec::with_capacity(dim * 2);
    out.extend_from_slice(&mean);
    out.extend_from_slice(last);
    out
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
    let hidden = session.pass0_tap_device_rows(&ids, device_rows)?;
    let [seq, h] = hidden.dims();
    let hv: Vec<f32> = hidden.into_data().convert::<f32>().to_vec().unwrap();
    Ok(body_tail_pool(&hv, seq, h))
}

// ── GPU Linear Probes (Balanced Binary + Multi-Class, 3 Seeds) ─────────────

fn compute_auroc(y: &[usize], scores: &[f32]) -> f32 {
    let mut pos = 0usize;
    let mut neg = 0usize;
    let mut wins = 0.0f64;
    for i in 0..y.len() {
        if y[i] != 1 {
            continue;
        }
        pos += 1;
        for j in 0..y.len() {
            if y[j] != 0 {
                continue;
            }
            if pos == 1 {
                neg += 1;
            }
            if scores[i] > scores[j] {
                wins += 1.0;
            } else if (scores[i] - scores[j]).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    if pos == 0 || neg == 0 { 0.5 } else { (wins / (pos * neg) as f64) as f32 }
}

fn compute_bal_acc(y: &[usize], scores: &[f32]) -> f32 {
    let (mut tp, mut p, mut tn, mut n) = (0usize, 0usize, 0usize, 0usize);
    for (&yi, &si) in y.iter().zip(scores) {
        if yi == 1 {
            p += 1;
            if si >= 0.0 { tp += 1; }
        } else {
            n += 1;
            if si < 0.0 { tn += 1; }
        }
    }
    let tpr = if p == 0 { 0.0 } else { tp as f32 / p as f32 };
    let tnr = if n == 0 { 0.0 } else { tn as f32 / n as f32 };
    0.5 * (tpr + tnr)
}

fn eval_gpu_multiclass_probe(
    device: &burn::tensor::Device<Bk>,
    x_tr: &[&[f32]],
    y_tr: &[usize],
    x_te: &[&[f32]],
    y_te: &[usize],
    n_cls: usize,
) -> (f32, f32, f32) {
    let n_tr = x_tr.len();
    let n_te = x_te.len();
    let dim = x_tr[0].len();
    let mut mean = vec![0.0f64; dim];
    for row in x_tr {
        for d in 0..dim {
            mean[d] += row[d] as f64;
        }
    }
    for v in &mut mean {
        *v /= n_tr as f64;
    }
    let mut std = vec![0.0f64; dim];
    for row in x_tr {
        for d in 0..dim {
            let diff = row[d] as f64 - mean[d];
            std[d] += diff * diff;
        }
    }
    for v in &mut std {
        *v = (*v / n_tr as f64).sqrt().max(1e-4);
    }
    let norm_mat = |xs: &[&[f32]]| -> Vec<f32> {
        let mut flat = Vec::with_capacity(xs.len() * dim);
        for row in xs {
            for d in 0..dim {
                flat.push(((row[d] as f64 - mean[d]) / std[d]).clamp(-6.0, 6.0) as f32);
            }
        }
        flat
    };
    let xtr_t = Tensor::<Bk, 2>::from_data(TensorData::new(norm_mat(x_tr), [n_tr, dim]), device);
    let xte_t = Tensor::<Bk, 2>::from_data(TensorData::new(norm_mat(x_te), [n_te, dim]), device);
    let mut y_onehot = vec![0.0f32; n_tr * n_cls];
    for (i, &yi) in y_tr.iter().enumerate() {
        y_onehot[i * n_cls + yi] = 1.0;
    }
    let y_t = Tensor::<Bk, 2>::from_data(TensorData::new(y_onehot, [n_tr, n_cls]), device);
    let xtr_tt = xtr_t.clone().transpose();

    let mut accs = Vec::new();
    let mut aucs = Vec::new();
    for &seed in &SEEDS {
        let mut rng = Rng::new(seed);
        let init_w: Vec<f32> = (0..dim * n_cls).map(|_| rng.gauss() * 0.01).collect();
        let mut w = Tensor::<Bk, 2>::from_data(TensorData::new(init_w, [dim, n_cls]), device);
        let mut b = Tensor::<Bk, 2>::zeros([1, n_cls], device);
        let mut mw = Tensor::<Bk, 2>::zeros([dim, n_cls], device);
        let mut vw = Tensor::<Bk, 2>::zeros([dim, n_cls], device);
        let mut mb = Tensor::<Bk, 2>::zeros([1, n_cls], device);
        let mut vb = Tensor::<Bk, 2>::zeros([1, n_cls], device);
        let lr = 3e-3f32;
        let wd = 5e-2f32;
        for step in 1..=200 {
            let logits = xtr_t.clone().matmul(w.clone()) + b.clone();
            let probs = burn::tensor::activation::softmax(logits, 1);
            let diff = (probs - y_t.clone()) / (n_tr as f32);
            let gw = xtr_tt.clone().matmul(diff.clone()) + w.clone() * wd;
            let gb = diff.sum_dim(0);
            let b1 = 0.9f32;
            let b2 = 0.999f32;
            let bc1 = 1.0 - b1.powi(step);
            let bc2 = 1.0 - b2.powi(step);
            mw = mw * b1 + gw.clone() * (1.0 - b1);
            vw = vw * b2 + gw.clone() * gw * (1.0 - b2);
            w = w - (mw.clone() / bc1) / ((vw.clone() / bc2).sqrt() + 1e-8) * lr;
            mb = mb * b1 + gb.clone() * (1.0 - b1);
            vb = vb * b2 + gb.clone() * gb * (1.0 - b2);
            b = b - (mb.clone() / bc1) / ((vb.clone() / bc2).sqrt() + 1e-8) * lr;
        }
        let te_logits: Vec<f32> = (xte_t.clone().matmul(w) + b)
            .into_data()
            .convert::<f32>()
            .to_vec()
            .unwrap();
        let mut correct = 0usize;
        let mut bin_scores = Vec::with_capacity(n_te);
        for i in 0..n_te {
            let row = &te_logits[i * n_cls..(i + 1) * n_cls];
            let pred = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            if pred == y_te[i] {
                correct += 1;
            }
            if n_cls == 2 {
                bin_scores.push(row[1] - row[0]);
            }
        }
        accs.push(correct as f32 / n_te as f32);
        if n_cls == 2 {
            aucs.push(compute_auroc(y_te, &bin_scores));
        }
    }
    let acc_m = accs.iter().sum::<f32>() / accs.len() as f32;
    let acc_sd = (accs.iter().map(|a| (a - acc_m).powi(2)).sum::<f32>() / accs.len() as f32).sqrt();
    let auc_m = if aucs.is_empty() { 0.0 } else { aucs.iter().sum::<f32>() / aucs.len() as f32 };
    (acc_m, acc_sd, auc_m)
}

/// Class-balanced binary logistic probe (exact Stage 5A/5B human Q/S protocol).
fn eval_gpu_balanced_binary(
    device: &burn::tensor::Device<Bk>,
    x_tr: &[&[f32]],
    y_tr: &[usize],
    x_te: &[&[f32]],
    y_te: &[usize],
    nwh_mask: &[bool],
) -> (f32, f32, f32, f32) {
    let n_tr = x_tr.len();
    let n_te = x_te.len();
    let dim = x_tr[0].len();
    let mut mean = vec![0.0f64; dim];
    for row in x_tr {
        for d in 0..dim {
            mean[d] += row[d] as f64;
        }
    }
    for v in &mut mean {
        *v /= n_tr as f64;
    }
    let mut std = vec![0.0f64; dim];
    for row in x_tr {
        for d in 0..dim {
            let diff = row[d] as f64 - mean[d];
            std[d] += diff * diff;
        }
    }
    for v in &mut std {
        *v = (*v / n_tr as f64).sqrt().max(1e-4);
    }
    let norm_mat = |xs: &[&[f32]]| -> Vec<f32> {
        let mut flat = Vec::with_capacity(xs.len() * dim);
        for row in xs {
            for d in 0..dim {
                flat.push(((row[d] as f64 - mean[d]) / std[d]).clamp(-6.0, 6.0) as f32);
            }
        }
        flat
    };
    let xtr_t = Tensor::<Bk, 2>::from_data(TensorData::new(norm_mat(x_tr), [n_tr, dim]), device);
    let xte_t = Tensor::<Bk, 2>::from_data(TensorData::new(norm_mat(x_te), [n_te, dim]), device);
    let xtr_tt = xtr_t.clone().transpose();

    let n_pos = y_tr.iter().filter(|&&y| y == 1).count().max(1) as f32;
    let n_neg = y_tr.iter().filter(|&&y| y == 0).count().max(1) as f32;
    let y_vec: Vec<f32> = y_tr.iter().map(|&y| y as f32).collect();
    let w_vec: Vec<f32> = y_tr
        .iter()
        .map(|&y| if y == 1 { 0.5 / n_pos } else { 0.5 / n_neg })
        .collect();
    let y_t = Tensor::<Bk, 2>::from_data(TensorData::new(y_vec, [n_tr, 1]), device);
    let wt_t = Tensor::<Bk, 2>::from_data(TensorData::new(w_vec, [n_tr, 1]), device);

    let y_nwh: Vec<usize> = y_te
        .iter()
        .zip(nwh_mask)
        .filter(|&(_, &m)| m)
        .map(|(&y, _)| y)
        .collect();

    let (mut aucs, mut bals, mut naucs, mut nbals) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &seed in &SEEDS {
        let mut rng = Rng::new(seed);
        let init_w: Vec<f32> = (0..dim).map(|_| rng.gauss() * 0.01).collect();
        let mut w = Tensor::<Bk, 2>::from_data(TensorData::new(init_w, [dim, 1]), device);
        let mut b = Tensor::<Bk, 2>::zeros([1, 1], device);
        let mut mw = Tensor::<Bk, 2>::zeros([dim, 1], device);
        let mut vw = Tensor::<Bk, 2>::zeros([dim, 1], device);
        let mut mb = Tensor::<Bk, 2>::zeros([1, 1], device);
        let mut vb = Tensor::<Bk, 2>::zeros([1, 1], device);
        let lr = 3e-3f32;
        let wd = 5e-2f32;
        for step in 1..=200 {
            let logits = xtr_t.clone().matmul(w.clone()) + b.clone();
            let probs = burn::tensor::activation::sigmoid(logits);
            let diff = (probs - y_t.clone()) * wt_t.clone();
            let gw = xtr_tt.clone().matmul(diff.clone()) + w.clone() * wd;
            let gb = diff.sum_dim(0);
            let b1 = 0.9f32;
            let b2 = 0.999f32;
            let bc1 = 1.0 - b1.powi(step);
            let bc2 = 1.0 - b2.powi(step);
            mw = mw * b1 + gw.clone() * (1.0 - b1);
            vw = vw * b2 + gw.clone() * gw * (1.0 - b2);
            w = w - (mw.clone() / bc1) / ((vw.clone() / bc2).sqrt() + 1e-8) * lr;
            mb = mb * b1 + gb.clone() * (1.0 - b1);
            vb = vb * b2 + gb.clone() * gb * (1.0 - b2);
            b = b - (mb.clone() / bc1) / ((vb.clone() / bc2).sqrt() + 1e-8) * lr;
        }
        let scores: Vec<f32> = (xte_t.clone().matmul(w) + b)
            .into_data()
            .convert::<f32>()
            .to_vec()
            .unwrap();
        aucs.push(compute_auroc(y_te, &scores));
        bals.push(compute_bal_acc(y_te, &scores));
        let nwh_scores: Vec<f32> = scores
            .iter()
            .zip(nwh_mask)
            .filter(|&(_, &m)| m)
            .map(|(&s, _)| s)
            .collect();
        naucs.push(compute_auroc(&y_nwh, &nwh_scores));
        nbals.push(compute_bal_acc(&y_nwh, &nwh_scores));
    }
    let avg = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    (avg(&aucs), avg(&bals), avg(&naucs), avg(&nbals))
}

// ── Real Speech & Vocal Proprioception Loaders ─────────────────────────────

struct HumanQsClip {
    utc_day: i64,
    transcript_nopunct: String,
    qs_label: usize,
    is_non_wh: bool,
    pcm: Vec<f32>,
}

fn is_non_wh_utterance(nopunct: &str) -> bool {
    const WH_STARTERS: &[&str] = &[
        "what", "whats", "what's", "why", "how", "where", "when", "who", "whose", "whom", "which",
        "do", "does", "did", "don't", "doesn't", "didn't", "can", "can't", "could", "couldn't",
        "would", "wouldn't", "should", "shouldn't", "is", "isn't", "are", "aren't", "am", "was",
        "wasn't", "were", "weren't", "have", "haven't", "has", "hasn't", "will", "won't", "shall",
        "may", "might", "wer", "was", "wie", "wo", "wann", "warum", "welche", "welcher", "welches",
        "kann", "kannst", "können", "ist", "sind", "hast", "haben", "bist", "würdest", "soll", "darf",
    ];
    let first = nopunct.split_whitespace().next().unwrap_or("");
    !WH_STARTERS.contains(&first)
}

fn strip_punct_lower(raw: &str) -> String {
    raw.trim()
        .chars()
        .filter(|c| !matches!(c, '?' | '.' | '!' | ',' | ';' | ':' | '"' | '“' | '”' | '(' | ')'))
        .collect::<String>()
        .to_lowercase()
}

fn load_human_clips_ro(
    store: &triblespace::core::repo::pile::PileSnapshot,
) -> Result<(Vec<HumanQsClip>, Vec<Vec<f32>>, Vec<Vec<f32>>)> {
    let cols = collections_named_in(store, "discord")?;
    ensure!(cols.len() == 1, "expected 1 'discord' collection, found {}", cols.len());
    let snap = snapshot_model_collection_for(store, cols[0])?;
    let (facts, _support, s) = snap.into_parts();

    let mut by_utt: HashMap<Id, (i128, String, Inline<Handle<RawBytes>>)> = HashMap::new();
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
        let raw = text.trim().to_string();
        if raw.split_whitespace().count() < 3 {
            continue;
        }
        by_utt
            .entry(utt)
            .and_modify(|cur| {
                if lower_ns < cur.0 {
                    *cur = (lower_ns, raw.clone(), audio_h);
                }
            })
            .or_insert((lower_ns, raw, audio_h));
    }

    let mut rows: Vec<(i128, Id, String, Inline<Handle<RawBytes>>)> = by_utt
        .into_iter()
        .map(|(id, (ns, txt, ah))| (ns, id, txt, ah))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut qs_clips = Vec::new();
    let mut by_day_pcm: BTreeMap<i64, Vec<Vec<f32>>> = BTreeMap::new();
    for (ns, _, raw, ah) in rows {
        let Ok(bytes) = s.get::<anybytes::Bytes, RawBytes>(ah) else {
            continue;
        };
        let Ok(pcm) = parse_wav_mono_16k(&bytes) else {
            continue;
        };
        let dur_s = pcm.len() as f32 / SR as f32;
        if !(0.5..=20.0).contains(&dur_s) {
            continue;
        }
        let day = ((ns - 37_000_000_000i128).div_euclid(86_400_000_000_000i128)) as i64;
        if pcm.len() >= 16_000 && pcm.len() <= 16_000 * 15 {
            by_day_pcm.entry(day).or_default().push(pcm.clone());
        }
        let qs_label = if raw.ends_with('?') {
            Some(1)
        } else if raw.ends_with('.') {
            Some(0)
        } else {
            None
        };
        if let Some(lbl) = qs_label {
            let nopunct = strip_punct_lower(&raw);
            if nopunct.split_whitespace().count() >= 3 {
                let is_non_wh = is_non_wh_utterance(&nopunct);
                qs_clips.push(HumanQsClip {
                    utc_day: day,
                    transcript_nopunct: nopunct,
                    qs_label: lbl,
                    is_non_wh,
                    pcm,
                });
            }
        }
    }

    let days: Vec<i64> = by_day_pcm.keys().copied().collect();
    let split_i = (days.len() * 2) / 3;
    let mut tr_pool = Vec::new();
    let mut te_pool = Vec::new();
    for (i, d) in days.iter().enumerate() {
        if i < split_i {
            tr_pool.extend(by_day_pcm.remove(d).unwrap());
        } else {
            te_pool.extend(by_day_pcm.remove(d).unwrap());
        }
    }
    let take_even = |pool: Vec<Vec<f32>>, k: usize| -> Vec<Vec<f32>> {
        if pool.len() <= k {
            return pool;
        }
        (0..k).map(|i| pool[(i * pool.len()) / k].clone()).collect()
    };
    Ok((qs_clips, take_even(tr_pool, 15), take_even(te_pool, 10)))
}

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
        let wav_path = base_dir.join(cols[9]);
        if let Ok(bytes) = std::fs::read(&wav_path) {
            if let Ok(pcm) = parse_wav_mono_16k(&bytes) {
                if pcm.len() >= 14_000 {
                    if cols[3] == "train" {
                        train.push(pcm);
                    } else if cols[3] == "test" {
                        test.push(pcm);
                    }
                }
            }
        }
    }
    Ok((train, test))
}

// ── Axis 4: Breeze 32-Take Vocal Proprioception Metrics ────────────────────

struct VocalTake {
    name: &'static str,
    group: &'static str,
    path: PathBuf,
}

fn mean_pool_vec(frames: &[f32], n_frames: usize, dim: usize) -> Vec<f32> {
    let mut m = vec![0.0f32; dim];
    for t in 0..n_frames {
        let row = &frames[t * dim..(t + 1) * dim];
        for d in 0..dim {
            m[d] += row[d];
        }
    }
    let inv = 1.0 / n_frames.max(1) as f32;
    for v in &mut m {
        *v *= inv;
    }
    m
}

fn cos_dist(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    1.0 - dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn spearman(x: &[f64], y: &[f64]) -> f64 {
    let rank = |v: &[f64]| -> Vec<f64> {
        let n = v.len();
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        let mut r = vec![0.0f64; n];
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && (v[idx[j]] - v[idx[i]]).abs() < 1e-12 {
                j += 1;
            }
            let avg = 0.5 * (i + j - 1) as f64;
            for k in i..j {
                r[idx[k]] = avg;
            }
            i = j;
        }
        r
    };
    let rx = rank(x);
    let ry = rank(y);
    let mx = rx.iter().sum::<f64>() / rx.len() as f64;
    let my = ry.iter().sum::<f64>() / ry.len() as f64;
    let (mut num, mut dx, mut dy) = (0.0, 0.0, 0.0);
    for (&a, &b) in rx.iter().zip(&ry) {
        num += (a - mx) * (b - my);
        dx += (a - mx).powi(2);
        dy += (b - my).powi(2);
    }
    num / (dx.sqrt() * dy.sqrt()).max(1e-12)
}

fn main() -> Result<()> {
    let pile_s = std::env::var("MARY_PILE").context("set MARY_PILE to pile path")?;
    let pile = Path::new(&pile_s);
    let col_h = parse_collection_handle(
        &std::env::var("MARY_MODEL_COLLECTION")
            .context("set MARY_MODEL_COLLECTION to blake3:... handle")?,
    )?;
    let mini_root = Id::from_hex(
        &std::env::var("MARY_MINI_ROOT").context("set MARY_MINI_ROOT to 32-hex root id")?,
    )
    .context("mini root")?;
    let manifest_s = std::env::var("MARY_BREEZE_MANIFEST")
        .context("set MARY_BREEZE_MANIFEST to manifest.tsv")?;
    let manifest = Path::new(&manifest_s);
    let breeze_dir_s =
        std::env::var("MARY_BREEZE_DIR").context("set MARY_BREEZE_DIR to voice reference dir")?;
    let breeze_dir = Path::new(&breeze_dir_s);
    let timbre_dir_s =
        std::env::var("MARY_TIMBRE_DIR").context("set MARY_TIMBRE_DIR to timbre receipts dir")?;
    let timbre_dir = Path::new(&timbre_dir_s);

    configure_bounded_host_uploads(std::num::NonZeroUsize::new(1024 * 1024 * 1024).unwrap())?;

    let centering_ablation = std::env::args().any(|a| a == "--centering-ablation");
    println!(
        "=== Stage {}: Unified 1280-D Shared-Ear Tap Decision ({}) ===",
        if centering_ablation { "6D" } else { "6C" },
        if centering_ablation { "Raw vs Breeze-Z vs HumanTr-Z Centering Ablation" } else { "L32Pre vs L16 vs Fused" }
    );
    let t0 = std::time::Instant::now();
    let store = read_model_pile_snapshot_read_only(pile)?;

    // ── Phase 1: Load Voxtral FIRST (before scattered Discord WAV page-cache pressure) ──
    let col = open_model_collection(&store, col_h)?;
    let snap = snapshot_model_collection_for(&store, col)?;
    let ears = Ears::load(&snap, PromptLane::default())?;
    drop(snap);
    let t_vox = t0.elapsed().as_secs_f64();
    println!("Phase 1: Voxtral loaded in {:.1}s", t_vox);

    let (human_qs, human_tr, human_te) = load_human_clips_ro(&store)?;
    let (breeze_tr, breeze_te) = load_breeze_speech(manifest)?;

    // Build chronological train/test split for Axis 1 Human Q/S (~2/3 earliest days -> train)
    let mut unique_days: Vec<i64> = human_qs.iter().map(|c| c.utc_day).collect();
    unique_days.sort();
    unique_days.dedup();
    let split_day = unique_days[(unique_days.len() * 2) / 3];
    let h_tr_idx: Vec<usize> = human_qs
        .iter()
        .enumerate()
        .filter(|(_, c)| c.utc_day <= split_day)
        .map(|(i, _)| i)
        .collect();
    let h_te_idx: Vec<usize> = human_qs
        .iter()
        .enumerate()
        .filter(|(_, c)| c.utc_day > split_day)
        .map(|(i, _)| i)
        .collect();
    let h_tr_q = h_tr_idx.iter().filter(|&&i| human_qs[i].qs_label == 1).count();
    let h_te_q = h_te_idx.iter().filter(|&&i| human_qs[i].qs_label == 1).count();
    let h_te_nwh = h_te_idx.iter().filter(|&&i| human_qs[i].is_non_wh).count();
    println!(
        "Axis 1 Human Q/S chronological split: total={} days={} | Train={} ({} Q) | FutureTest={} ({} Q, {} Non-WH)",
        human_qs.len(),
        unique_days.len(),
        h_tr_idx.len(),
        h_tr_q,
        h_te_idx.len(),
        h_te_q,
        h_te_nwh
    );

    // Build unclipped Axis 2 (6A) & Axis 3 (6C) corpora & verify zero clipping
    let mut rng = Rng::new(20261215);
    let mut t6a_tr_pcm: Vec<(Vec<f32>, usize)> = Vec::new();
    let mut t6a_te_pcm: Vec<(Vec<f32>, usize)> = Vec::new();
    for i in 0..30 {
        t6a_tr_pcm.push((synth_knock(&mut rng, 220.0, 480.0, if i % 2 == 0 { 2 } else { 4 }, None, (0.24, 0.36)), 0));
    }
    for i in 0..20 {
        t6a_te_pcm.push((synth_knock(&mut rng, 520.0, 880.0, if i % 2 == 0 { 3 } else { 5 }, None, (0.24, 0.36)), 0));
    }
    for i in 0..30 {
        t6a_tr_pcm.push((synth_guitar_chord(&mut rng, 48.0 + (i % 7) as f32, i % 2 == 1), 1));
    }
    for i in 0..20 {
        t6a_te_pcm.push((synth_guitar_chord(&mut rng, 55.0 + (i % 5) as f32, i % 2 == 1), 1));
    }
    for _ in 0..30 {
        t6a_tr_pcm.push((synth_bell_chime(&mut rng, 400.0, 850.0), 2));
    }
    for _ in 0..20 {
        t6a_te_pcm.push((synth_bell_chime(&mut rng, 920.0, 1650.0), 2));
    }
    for _ in 0..30 {
        t6a_tr_pcm.push((synth_room_ambient(&mut rng, false), 3));
    }
    for _ in 0..20 {
        t6a_te_pcm.push((synth_room_ambient(&mut rng, true), 3));
    }
    for _ in 0..30 {
        t6a_tr_pcm.push((synth_nonverbal_vocal(&mut rng, false), 4));
    }
    for _ in 0..20 {
        t6a_te_pcm.push((synth_nonverbal_vocal(&mut rng, true), 4));
    }
    for i in 0..15 {
        t6a_tr_pcm.push((finalize_room_clip(human_tr[i % human_tr.len()].clone(), &mut rng, false), 5));
        t6a_tr_pcm.push((finalize_room_clip(breeze_tr[(i * breeze_tr.len()) / 15].clone(), &mut rng, false), 5));
    }
    for i in 0..10 {
        t6a_te_pcm.push((finalize_room_clip(human_te[i % human_te.len()].clone(), &mut rng, false), 5));
        t6a_te_pcm.push((finalize_room_clip(breeze_te[(i * breeze_te.len()) / 10].clone(), &mut rng, false), 5));
    }

    let mut t6c_tr_pcm: Vec<(Vec<f32>, usize)> = Vec::new();
    let mut t6c_te_pcm: Vec<(Vec<f32>, usize)> = Vec::new();
    for i in 0..80 {
        let irr = i % 2 == 1;
        t6c_tr_pcm.push((synth_knock(&mut rng, 220.0, 480.0, 4, Some(irr), (0.21, 0.275)), usize::from(irr)));
    }
    for i in 0..60 {
        let irr = i % 2 == 1;
        t6c_te_pcm.push((synth_knock(&mut rng, 540.0, 900.0, 4, Some(irr), (0.315, 0.385)), usize::from(irr)));
    }
    verify_unclipped_rms("6A_tr", &t6a_tr_pcm, 6)?;
    verify_unclipped_rms("6A_te", &t6a_te_pcm, 6)?;
    verify_unclipped_rms("6C_tr", &t6c_tr_pcm, 2)?;
    verify_unclipped_rms("6C_te", &t6c_te_pcm, 2)?;
    println!("Zero-clipping & exact -31.06 dBFS RMS checks PASSED on 6A (300) + 6C (140).");

    let vocal_specs = vec![
        VocalTake { name: "ref neutral-float", group: "ref", path: breeze_dir.join("live-reference-20261006/neutral-float.wav") },
        VocalTake { name: "gen1 none-cfg1", group: "hushed1", path: breeze_dir.join("live-reference-20261030/candidates/none-cfg1.wav") },
        VocalTake { name: "gen1 A-cfg1 (2-A)", group: "pick", path: breeze_dir.join("live-reference-20261030/candidates/A-cfg1.wav") },
        VocalTake { name: "gen2 none", group: "not_you", path: breeze_dir.join("live-reference-20261116-gen2/g2-none.wav") },
        VocalTake { name: "gen2 A-cfg1", group: "not_you", path: breeze_dir.join("live-reference-20261116-gen2/g2-A-cfg1.wav") },
        VocalTake { name: "gen2 P-cfg1", group: "not_you", path: breeze_dir.join("live-reference-20261116-gen2/g2-P-cfg1.wav") },
        VocalTake { name: "g3 orig cc", group: "pick", path: breeze_dir.join("live-reference-20261116-gen2/g3-orig-cc.wav") },
        VocalTake { name: "iter-2", group: "sweet", path: breeze_dir.join("live-reference-20261116-gen2/iter-2.wav") },
        VocalTake { name: "iter-3", group: "copy", path: breeze_dir.join("live-reference-20261116-gen2/iter-3.wav") },
        VocalTake { name: "iter-4", group: "copy", path: breeze_dir.join("live-reference-20261116-gen2/iter-4.wav") },
        VocalTake { name: "iter-5", group: "copy", path: breeze_dir.join("live-reference-20261116-gen2/iter-5.wav") },
        VocalTake { name: "g4 orig p", group: "pick", path: breeze_dir.join("live-reference-20261116-gen2/g4-orig-p.wav") },
        VocalTake { name: "none-seed1", group: "seed_none", path: timbre_dir.join("seeds/none-seed1.wav") },
        VocalTake { name: "none-seed2", group: "seed_none", path: timbre_dir.join("seeds/none-seed2.wav") },
        VocalTake { name: "none-seed42", group: "seed_none", path: timbre_dir.join("seeds/none-seed42.wav") },
        VocalTake { name: "p-seed1", group: "seed_p", path: timbre_dir.join("seeds/p-seed1.wav") },
        VocalTake { name: "p-seed2", group: "seed_p", path: timbre_dir.join("seeds/p-seed2.wav") },
        VocalTake { name: "p-seed3", group: "seed_p", path: timbre_dir.join("seeds/p-seed3.wav") },
        VocalTake { name: "p-seed4", group: "seed_p", path: timbre_dir.join("seeds/p-seed4.wav") },
        VocalTake { name: "p-seed42", group: "seed_p", path: timbre_dir.join("seeds/p-seed42.wav") },
        VocalTake { name: "ctrl other-csm", group: "ctrl_other", path: timbre_dir.join("controls/other-csm-sample.wav") },
        VocalTake { name: "ctrl other-song", group: "ctrl_other", path: timbre_dir.join("controls/other-song-vocal.wav") },
    ];
    let mut vocal_pcms: Vec<Vec<f32>> = Vec::with_capacity(vocal_specs.len());
    for vt in &vocal_specs {
        let bytes = std::fs::read(&vt.path).with_context(|| format!("read {}", vt.path.display()))?;
        vocal_pcms.push(parse_wav_mono_16k(&bytes)?);
    }
    println!("Loaded {} Breeze vocal takes cleanly.", vocal_pcms.len());

    // ── AXIS 4: Breeze Vocal Proprioception (Single Voxtral Pass) ──────────
    println!("\n=== AXIS 4: BREEZE VOCAL PROPRIOCEPTION (Same-Hop Delivery + 9-Take Drift Ordering) ===");
    let mut vocal_means: [Vec<Vec<f32>>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut halves_dist: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for pcm in &vocal_pcms {
        let (taps, n_tok) = extract_four_taps(&ears, pcm);
        for arm_i in 0..4 {
            vocal_means[arm_i].push(mean_pool_vec(&taps[arm_i], n_tok, VOXTRAL_ENC_DIM));
            if n_tok >= 4 {
                let half = n_tok / 2;
                let h1 = mean_pool_vec(&taps[arm_i][..half * VOXTRAL_ENC_DIM], half, VOXTRAL_ENC_DIM);
                let h2 = mean_pool_vec(&taps[arm_i][half * VOXTRAL_ENC_DIM..], n_tok - half, VOXTRAL_ENC_DIM);
                halves_dist[arm_i].push(cos_dist(&h1, &h2));
            }
        }
    }
    drop(vocal_pcms);
    let idx_of = |name: &str| vocal_specs.iter().position(|v| v.name == name).unwrap();
    let ref_idx = idx_of("ref neutral-float");
    let g4p_idx = idx_of("g4 orig p");
    let seed_none_idx: Vec<usize> = vocal_specs.iter().enumerate().filter(|(_, v)| v.group == "seed_none").map(|(i, _)| i).collect();
    let seed_p_idx: Vec<usize> = vocal_specs.iter().enumerate().filter(|(_, v)| v.group == "seed_p").map(|(i, _)| i).collect();
    let pick_idx: Vec<usize> = vocal_specs.iter().enumerate().filter(|(_, v)| v.group == "pick").map(|(i, _)| i).collect();
    let noty_idx: Vec<usize> = vocal_specs.iter().enumerate().filter(|(_, v)| v.group == "not_you").map(|(i, _)| i).collect();
    let copy_idx: Vec<usize> = vocal_specs.iter().enumerate().filter(|(_, v)| v.group == "copy").map(|(i, _)| i).collect();
    let othr_idx: Vec<usize> = vocal_specs.iter().enumerate().filter(|(_, v)| v.group == "ctrl_other").map(|(i, _)| i).collect();

    println!(
        "{:<20} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7}",
        "1280-D Tap Arm", "1ShotH", "PairHAU", "Spear9", "NotY/Fl", "Copy/Fl", "Othr/Hv"
    );
    println!("{}", "-".repeat(78));
    for &(arm, label) in &ALL_TAPS {
        let m = &vocal_means[arm as usize];
        let floor = seed_none_idx.iter().chain(&seed_p_idx).map(|&i| cos_dist(&m[i], &m[ref_idx])).sum::<f64>()
            / (seed_none_idx.len() + seed_p_idx.len()) as f64;
        let hlv = halves_dist[arm as usize].iter().sum::<f64>() / halves_dist[arm as usize].len().max(1) as f64;
        let mut h_y = Vec::new();
        let mut h_s = Vec::new();
        for &i in &seed_p_idx {
            h_y.push(1usize);
            h_s.push((-cos_dist(&m[i], &m[g4p_idx])) as f32);
        }
        for &i in &seed_none_idx {
            h_y.push(0usize);
            h_s.push((-cos_dist(&m[i], &m[g4p_idx])) as f32);
        }
        let one_shot_h = compute_auroc(&h_y, &h_s);

        let mut loo_y = Vec::new();
        let mut loo_s = Vec::new();
        for &i in &seed_p_idx {
            let d_in = seed_p_idx.iter().filter(|&&j| j != i).map(|&j| cos_dist(&m[i], &m[j])).sum::<f64>()
                / (seed_p_idx.len() - 1) as f64;
            let d_out = seed_none_idx.iter().map(|&j| cos_dist(&m[i], &m[j])).sum::<f64>() / seed_none_idx.len() as f64;
            loo_y.push(1usize);
            loo_s.push((d_out - d_in) as f32);
        }
        for &i in &seed_none_idx {
            let d_in = seed_none_idx.iter().filter(|&&j| j != i).map(|&j| cos_dist(&m[i], &m[j])).sum::<f64>()
                / (seed_none_idx.len() - 1) as f64;
            let d_out = seed_p_idx.iter().map(|&j| cos_dist(&m[i], &m[j])).sum::<f64>() / seed_p_idx.len() as f64;
            loo_y.push(0usize);
            loo_s.push((d_in - d_out) as f32);
        }
        let pair_hau = compute_auroc(&loo_y, &loo_s);

        let mut d9 = Vec::new();
        let mut r9 = Vec::new();
        for &i in &pick_idx { d9.push(cos_dist(&m[i], &m[ref_idx])); r9.push(0.0); }
        for &i in &noty_idx { d9.push(cos_dist(&m[i], &m[ref_idx])); r9.push(1.0); }
        for &i in &copy_idx { d9.push(cos_dist(&m[i], &m[ref_idx])); r9.push(2.0); }
        let sp9 = spearman(&d9, &r9);

        let noty_m = noty_idx.iter().map(|&i| cos_dist(&m[i], &m[ref_idx])).sum::<f64>() / noty_idx.len() as f64;
        let copy_m = copy_idx.iter().map(|&i| cos_dist(&m[i], &m[ref_idx])).sum::<f64>() / copy_idx.len() as f64;
        let othr_m = othr_idx.iter().map(|&i| cos_dist(&m[i], &m[ref_idx])).sum::<f64>() / othr_idx.len() as f64;
        println!(
            "{:<20} | {:>7.4} | {:>7.4} | {:>+7.3} | {:>6.2}x | {:>6.2}x | {:>6.2}x",
            label,
            one_shot_h,
            pair_hau,
            sp9,
            noty_m / floor.max(1e-9),
            copy_m / floor.max(1e-9),
            othr_m / hlv.max(1e-9)
        );
    }

    // Extract Voxtral taps for 6A, 6C, and Human Q/S, then release Voxtral BEFORE loading Mini!
    let extract_vox_set = |clips: &[(Vec<f32>, usize)]| -> (Vec<([Vec<f32>; 4], usize)>, Vec<usize>) {
        let mut out = Vec::with_capacity(clips.len());
        let mut ys = Vec::with_capacity(clips.len());
        for (pcm, y) in clips {
            out.push(extract_four_taps(&ears, pcm));
            ys.push(*y);
        }
        (out, ys)
    };
    // If running Stage 6D centering ablation, extract public synthetic Breeze-Train taps
    // BEFORE dropping `breeze_tr` and `ears` (zero private human stats!).
    let breeze_vox: Vec<([Vec<f32>; 4], usize)> = if centering_ablation {
        breeze_tr
            .iter()
            .map(|pcm| extract_four_taps(&ears, pcm))
            .collect()
    } else {
        Vec::new()
    };

    let (v6a_tr, y6a_tr) = extract_vox_set(&t6a_tr_pcm);
    let (v6a_te, y6a_te) = extract_vox_set(&t6a_te_pcm);
    let (v6c_tr, y6c_tr) = extract_vox_set(&t6c_tr_pcm);
    let (v6c_te, y6c_te) = extract_vox_set(&t6c_te_pcm);
    drop(t6a_tr_pcm);
    drop(t6a_te_pcm);
    drop(t6c_tr_pcm);
    drop(t6c_te_pcm);
    drop(human_tr);
    drop(human_te);
    drop(breeze_tr);
    drop(breeze_te);

    let mut human_vox: Vec<([Vec<f32>; 4], usize, String)> = Vec::with_capacity(human_qs.len());
    for c in &human_qs {
        let (taps, n_tok) = extract_four_taps(&ears, &c.pcm);
        human_vox.push((taps, n_tok, c.transcript_nopunct.clone()));
    }
    drop(ears); // Free Voxtral F16 weights + GPU memory BEFORE loading Mini!
    println!("Phase 1 complete at {:.1}s (Voxtral dropped); loading Mini Pass-0 from shared PileSnapshot...", t0.elapsed().as_secs_f64());

    // ── Phase 2: Load Mini Pass-0 from shared PileSnapshot ─────────────────
    let t1 = std::time::Instant::now();
    let mini = Arc::new(MiniModel::open_pass0_from_store(store, col_h, mini_root)?);
    let iso = mini.shared_ear_isometry()?;
    let device = burn::tensor::Device::<Bk>::default();
    let image_id = mini.image_token_id();
    let mut mini_sess = MiniSession::with_global_kv_format(Arc::clone(&mini), KvFormat::Bf16);
    println!(
        "Phase 2: MiniPass0+OrthoIso loaded in {:.1}s, embed_rms={:.5}",
        t1.elapsed().as_secs_f64(),
        mini.embed_rms()
    );

    if centering_ablation {
        let compute_stats = |seqs: &[(&[f32], usize)]| -> (Vec<f32>, Vec<f32>, f64) {
            let mut mean = vec![0.0f64; VOXTRAL_ENC_DIM];
            let mut total = 0usize;
            let mut rms_sq = 0.0f64;
            for &(frames, n_tok) in seqs {
                for t in 0..n_tok {
                    let row = &frames[t * VOXTRAL_ENC_DIM..(t + 1) * VOXTRAL_ENC_DIM];
                    for d in 0..VOXTRAL_ENC_DIM {
                        let v = row[d] as f64;
                        mean[d] += v;
                        rms_sq += v * v;
                    }
                    total += 1;
                }
            }
            for v in &mut mean {
                *v /= total.max(1) as f64;
            }
            let mean_sq: f64 = mean.iter().map(|v| v * v).sum();
            let dc_frac = mean_sq / (rms_sq / total.max(1) as f64).max(1e-12);
            let mut var = vec![0.0f64; VOXTRAL_ENC_DIM];
            for &(frames, n_tok) in seqs {
                for t in 0..n_tok {
                    let row = &frames[t * VOXTRAL_ENC_DIM..(t + 1) * VOXTRAL_ENC_DIM];
                    for d in 0..VOXTRAL_ENC_DIM {
                        let diff = row[d] as f64 - mean[d];
                        var[d] += diff * diff;
                    }
                }
            }
            let mf: Vec<f32> = mean.into_iter().map(|v| v as f32).collect();
            let sf: Vec<f32> = var
                .into_iter()
                .map(|v| (v / total.max(1) as f64).sqrt().max(1e-4) as f32)
                .collect();
            (mf, sf, dc_frac)
        };
        let apply_z = |frames: &[f32], n_tok: usize, mean: &[f32], std: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; n_tok * VOXTRAL_ENC_DIM];
            for t in 0..n_tok {
                for d in 0..VOXTRAL_ENC_DIM {
                    let i = t * VOXTRAL_ENC_DIM + d;
                    out[i] = (frames[i] - mean[d]) / std[d];
                }
            }
            out
        };

        let key_arms = [
            (TapArm::L32Pre, "L32Pre"),
            (TapArm::L16, "L16"),
            (TapArm::Fused08_16_32, "Fused(08+16+32)"),
        ];

        println!("\n=== STAGE 6D: MODEL-INTRINSIC DC CARRIER DIAGNOSTIC (Breeze-Train vs Human-Train) ===");
        let mut brz_stats: HashMap<usize, (Vec<f32>, Vec<f32>)> = HashMap::new();
        let mut hum_stats: HashMap<usize, (Vec<f32>, Vec<f32>)> = HashMap::new();
        for &(arm, label) in &key_arms {
            let i = arm as usize;
            let bseqs: Vec<(&[f32], usize)> =
                breeze_vox.iter().map(|(t, n)| (t[i].as_slice(), *n)).collect();
            let hseqs: Vec<(&[f32], usize)> = h_tr_idx
                .iter()
                .map(|&ci| (human_vox[ci].0[i].as_slice(), human_vox[ci].1))
                .collect();
            let (bm, bs, b_dc) = compute_stats(&bseqs);
            let (hm, hs, h_dc) = compute_stats(&hseqs);
            let cos_mu = 1.0 - cos_dist(&bm, &hm);
            println!(
                "  {:<18} | DC_energy(Breeze)={:>5.1}% | DC_energy(HumanTr)={:>5.1}% | cos(mu_breeze, mu_human)={:.5}",
                label,
                b_dc * 100.0,
                h_dc * 100.0,
                cos_mu
            );
            brz_stats.insert(i, (bm, bs));
            hum_stats.insert(i, (hm, hs));
        }

        // Wordless 6A & 6C under Breeze-Z (0 human stats) vs Raw
        let y6a_tr_sp: Vec<usize> = y6a_tr.iter().map(|&y| usize::from(y == 5)).collect();
        let y6a_te_sp: Vec<usize> = y6a_te.iter().map(|&y| usize::from(y == 5)).collect();
        println!("\n=== STAGE 6D WORDLESS (Mini_P0 K=16, Breeze-Z 0-human-stats) ===");
        println!(
            "{:<26} | {:>15} | {:>18} | {:>19}",
            "Arm + Norm", "6A 6-Cls OOD", "6A SpeechVsNon", "6C Rhythm (OOD Tempo)"
        );
        println!("{}", "-".repeat(88));
        for &(arm, label) in &key_arms {
            let i = arm as usize;
            let (bm, bs) = &brz_stats[&i];
            let run_w = |vox: &[([Vec<f32>; 4], usize)], ms: &mut MiniSession| -> Result<Vec<Vec<f32>>> {
                let mut out = Vec::with_capacity(vox.len());
                for (taps, n_tok) in vox {
                    let z = apply_z(&taps[i], *n_tok, bm, bs);
                    out.push(run_mini_wordless(ms, &iso, &z, *n_tok, 16, image_id)?);
                }
                Ok(out)
            };
            let atr = run_w(&v6a_tr, &mut mini_sess)?;
            let ate = run_w(&v6a_te, &mut mini_sess)?;
            let ctr = run_w(&v6c_tr, &mut mini_sess)?;
            let cte = run_w(&v6c_te, &mut mini_sess)?;
            let atr_r: Vec<&[f32]> = atr.iter().map(|v| v.as_slice()).collect();
            let ate_r: Vec<&[f32]> = ate.iter().map(|v| v.as_slice()).collect();
            let ctr_r: Vec<&[f32]> = ctr.iter().map(|v| v.as_slice()).collect();
            let cte_r: Vec<&[f32]> = cte.iter().map(|v| v.as_slice()).collect();
            let (a_acc, a_sd, _) = eval_gpu_multiclass_probe(&device, &atr_r, &y6a_tr, &ate_r, &y6a_te, 6);
            let (sp_acc, _, sp_auc) = eval_gpu_multiclass_probe(&device, &atr_r, &y6a_tr_sp, &ate_r, &y6a_te_sp, 2);
            let (c_acc, _, c_auc) = eval_gpu_multiclass_probe(&device, &ctr_r, &y6c_tr, &cte_r, &y6c_te, 2);
            println!(
                "{:<26} | {:>5.1}% ± {:>4.1}% | {:>5.1}% (AUC {:.4}) | {:>5.1}% (AUC {:.3})",
                format!("{label} + Breeze-Z"),
                a_acc * 100.0,
                a_sd * 100.0,
                sp_acc * 100.0,
                sp_auc,
                c_acc * 100.0,
                c_auc
            );
        }

        // Spoken TokAdd_Ortho on 478 Real Human clips: Breeze-Z vs HumanTr-Z
        let enc_str = |s: &str| -> Result<Vec<u32>> {
            Ok(mini
                .tokenizer()
                .encode(s, false)
                .map_err(|e| anyhow::anyhow!("tok: {e}"))?
                .get_ids()
                .to_vec())
        };
        let prompt_tail_ids = enc_str("\nListen carefully to what was said and how it was spoken.")?;
        let mut human_taps: Vec<([Vec<f32>; 4], usize, Vec<u32>)> = Vec::with_capacity(human_vox.len());
        for (taps, n_tok, nopunct) in human_vox {
            let mut tids = enc_str(&nopunct)?;
            if tids.is_empty() {
                tids.push(0);
            }
            if tids.len() > 64 {
                tids.truncate(64);
            }
            human_taps.push((taps, n_tok, tids));
        }
        let y_tr_h: Vec<usize> = h_tr_idx.iter().map(|&i| human_qs[i].qs_label).collect();
        let y_te_h: Vec<usize> = h_te_idx.iter().map(|&i| human_qs[i].qs_label).collect();
        let nwh_te_mask: Vec<bool> = h_te_idx.iter().map(|&i| human_qs[i].is_non_wh).collect();

        let run_tok_z = |indices: &[usize],
                         arm_i: usize,
                         alpha: f32,
                         mismatch: bool,
                         stats: Option<&(Vec<f32>, Vec<f32>)>,
                         ms: &mut MiniSession|
         -> Result<Vec<Vec<f32>>> {
            let mut out = Vec::with_capacity(indices.len());
            let n = indices.len();
            for (pos, &ci) in indices.iter().enumerate() {
                let tids = &human_taps[ci].2;
                let mut ids = tids.clone();
                ids.extend_from_slice(&prompt_tail_ids);
                let h = if alpha == 0.0 {
                    ms.pass0_tap_with_token_deltas(&ids, &[])?
                } else {
                    let src_ci = if mismatch { indices[(pos + n / 2) % n] } else { ci };
                    let raw = &human_taps[src_ci].0[arm_i];
                    let n_tok = human_taps[src_ci].1;
                    let rows = if let Some((m, s)) = stats {
                        let z = apply_z(raw, n_tok, m, s);
                        iso.align_and_project(&z, n_tok, tids.len(), alpha)?
                    } else {
                        iso.align_and_project(raw, n_tok, tids.len(), alpha)?
                    };
                    ms.pass0_tap_with_token_deltas(&ids, &[TokenDelta { start: 0, rows }])?
                };
                let [_, dim] = h.dims();
                let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
                out.push(body_tail_pool(&hv, tids.len(), dim));
            }
            Ok(out)
        };

        let x0_tr = run_tok_z(&h_tr_idx, 0, 0.0, false, None, &mut mini_sess)?;
        let x0_te = run_tok_z(&h_te_idx, 0, 0.0, false, None, &mut mini_sess)?;
        let x0_tr_r: Vec<&[f32]> = x0_tr.iter().map(|v| v.as_slice()).collect();
        let x0_te_r: Vec<&[f32]> = x0_te.iter().map(|v| v.as_slice()).collect();
        let (a0, b0, na0, nb0) =
            eval_gpu_balanced_binary(&device, &x0_tr_r, &y_tr_h, &x0_te_r, &y_te_h, &nwh_te_mask);
        println!(
            "\n=== STAGE 6D SPOKEN TokAdd_Ortho (478 Human Clips, Breeze-Z vs HumanTr-Z) ===\nBaseline Text-Only (a=0.00): FutureAll AUC={:.3} Bal={:5.1}% | NonWH AUC={:.3} Bal={:5.1}%",
            a0, b0 * 100.0, na0, nb0 * 100.0
        );
        println!(
            "{:<26} | {:>5} | {:>21} | {:>21} | {:>16}",
            "Tap + Norm", "alpha", "Matched (All / NonWH)", "Mismatch (All / NonWH)", "ΔAUC (All / NWH)"
        );
        println!("{}", "-".repeat(102));
        for &(arm, label) in &key_arms {
            let i = arm as usize;
            for (norm_name, st) in [("Breeze-Z", &brz_stats[&i]), ("HumanTr-Z", &hum_stats[&i])] {
                for &alpha in &[0.50f32, 1.00f32] {
                    let xm_tr = run_tok_z(&h_tr_idx, i, alpha, false, Some(st), &mut mini_sess)?;
                    let xm_te = run_tok_z(&h_te_idx, i, alpha, false, Some(st), &mut mini_sess)?;
                    let xms_tr = run_tok_z(&h_tr_idx, i, alpha, true, Some(st), &mut mini_sess)?;
                    let xms_te = run_tok_z(&h_te_idx, i, alpha, true, Some(st), &mut mini_sess)?;
                    let m_tr_r: Vec<&[f32]> = xm_tr.iter().map(|v| v.as_slice()).collect();
                    let m_te_r: Vec<&[f32]> = xm_te.iter().map(|v| v.as_slice()).collect();
                    let ms_tr_r: Vec<&[f32]> = xms_tr.iter().map(|v| v.as_slice()).collect();
                    let ms_te_r: Vec<&[f32]> = xms_te.iter().map(|v| v.as_slice()).collect();
                    let (ma, mb, mna, _) = eval_gpu_balanced_binary(&device, &m_tr_r, &y_tr_h, &m_te_r, &y_te_h, &nwh_te_mask);
                    let (sa, _, sna, _) = eval_gpu_balanced_binary(&device, &ms_tr_r, &y_tr_h, &ms_te_r, &y_te_h, &nwh_te_mask);
                    println!(
                        "{:<26} | {:>5.2} | {:.3} ({:4.1}%) / {:.3}   | {:.3} / {:.3}          | {:>+.3} / {:>+.3}",
                        format!("{label} + {norm_name}"),
                        alpha,
                        ma,
                        mb * 100.0,
                        mna,
                        sa,
                        sna,
                        ma - sa,
                        mna - sna
                    );
                }
            }
        }
        println!("\nSTAGE6D_CENTERING_OK elapsed={:.1}s", t0.elapsed().as_secs_f64());
        return Ok(());
    }

    // ── AXIS 2 & AXIS 3: Wordless 6A OOD + 6C Strict Tempo Holdout in Mini Pass-0 (K=16) ──
    println!("\n=== AXES 2 & 3: WORDLESS MINI PASS-0 (K=16, 0 EXTRA TOKENS) ===");
    let run_wordless_4 = |vox: &[([Vec<f32>; 4], usize)],
                          mini_sess: &mut MiniSession|
     -> Result<[Vec<Vec<f32>>; 4]> {
        let mut out: [Vec<Vec<f32>>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for (taps, n_tok) in vox {
            for arm_i in 0..4 {
                out[arm_i].push(run_mini_wordless(mini_sess, &iso, &taps[arm_i], *n_tok, 16, image_id)?);
            }
        }
        Ok(out)
    };
    let a_tr = run_wordless_4(&v6a_tr, &mut mini_sess)?;
    let a_te = run_wordless_4(&v6a_te, &mut mini_sess)?;
    let c_tr = run_wordless_4(&v6c_tr, &mut mini_sess)?;
    let c_te = run_wordless_4(&v6c_te, &mut mini_sess)?;
    drop(v6a_tr);
    drop(v6a_te);
    drop(v6c_tr);
    drop(v6c_te);
    let y6a_tr_sp: Vec<usize> = y6a_tr.iter().map(|&y| usize::from(y == 5)).collect();
    let y6a_te_sp: Vec<usize> = y6a_te.iter().map(|&y| usize::from(y == 5)).collect();

    println!(
        "{:<20} | {:>15} | {:>18} | {:>19}",
        "Mini_P0(Tap, K=16)", "6A 6-Cls OOD", "6A SpeechVsNon", "6C Rhythm (OOD Tempo)"
    );
    println!("{}", "-".repeat(82));
    for &(arm, label) in &ALL_TAPS {
        let i = arm as usize;
        let atr: Vec<&[f32]> = a_tr[i].iter().map(|v| v.as_slice()).collect();
        let ate: Vec<&[f32]> = a_te[i].iter().map(|v| v.as_slice()).collect();
        let ctr: Vec<&[f32]> = c_tr[i].iter().map(|v| v.as_slice()).collect();
        let cte: Vec<&[f32]> = c_te[i].iter().map(|v| v.as_slice()).collect();
        let (a_acc, a_sd, _) = eval_gpu_multiclass_probe(&device, &atr, &y6a_tr, &ate, &y6a_te, 6);
        let (sp_acc, _, sp_auc) = eval_gpu_multiclass_probe(&device, &atr, &y6a_tr_sp, &ate, &y6a_te_sp, 2);
        let (c_acc, _, c_auc) = eval_gpu_multiclass_probe(&device, &ctr, &y6c_tr, &cte, &y6c_te, 2);
        println!(
            "{:<20} | {:>5.1}% ± {:>4.1}% | {:>5.1}% (AUC {:.4}) | {:>5.1}% (AUC {:.3})",
            label,
            a_acc * 100.0,
            a_sd * 100.0,
            sp_acc * 100.0,
            sp_auc,
            c_acc * 100.0,
            c_auc
        );
    }

    // ── AXIS 1: Spoken TokAdd_Ortho on Real Human Discord Speech (Matched vs Mismatched) ──
    println!("\n=== AXIS 1: SPOKEN TokAdd_Ortho ON REAL HUMAN SPEECH (Chronological Split, Production OrthoIsometry) ===");
    let enc_str = |s: &str| -> Result<Vec<u32>> {
        Ok(mini
            .tokenizer()
            .encode(s, false)
            .map_err(|e| anyhow::anyhow!("tok: {e}"))?
            .get_ids()
            .to_vec())
    };
    let prompt_tail_ids = enc_str("\nListen carefully to what was said and how it was spoken.")?;

    let mut human_taps: Vec<([Vec<f32>; 4], usize, Vec<u32>)> = Vec::with_capacity(human_vox.len());
    for (taps, n_tok, nopunct) in human_vox {
        let mut tids = enc_str(&nopunct)?;
        if tids.is_empty() {
            tids.push(0);
        }
        if tids.len() > 64 {
            tids.truncate(64);
        }
        human_taps.push((taps, n_tok, tids));
    }

    let y_tr_h: Vec<usize> = h_tr_idx.iter().map(|&i| human_qs[i].qs_label).collect();
    let y_te_h: Vec<usize> = h_te_idx.iter().map(|&i| human_qs[i].qs_label).collect();
    let nwh_te_mask: Vec<bool> = h_te_idx.iter().map(|&i| human_qs[i].is_non_wh).collect();

    // Baseline a = 0.00 (pure text-only, zero audio delta)
    let run_tokadd_subset = |indices: &[usize],
                             arm_i: usize,
                             alpha: f32,
                             mismatch: bool,
                             mini_sess: &mut MiniSession|
     -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(indices.len());
        let n = indices.len();
        for (pos, &ci) in indices.iter().enumerate() {
            let tids = &human_taps[ci].2;
            let mut ids = tids.clone();
            ids.extend_from_slice(&prompt_tail_ids);
            let h = if alpha == 0.0 {
                mini_sess.pass0_tap_with_token_deltas(&ids, &[])?
            } else {
                let src_ci = if mismatch { indices[(pos + n / 2) % n] } else { ci };
                let frames = &human_taps[src_ci].0[arm_i];
                let n_tok = human_taps[src_ci].1;
                let rows = iso.align_and_project(frames, n_tok, tids.len(), alpha)?;
                let delta = TokenDelta { start: 0, rows };
                mini_sess.pass0_tap_with_token_deltas(&ids, &[delta])?
            };
            let [_, dim] = h.dims();
            let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
            out.push(body_tail_pool(&hv, tids.len(), dim));
        }
        Ok(out)
    };

    let x0_tr = run_tokadd_subset(&h_tr_idx, 0, 0.0, false, &mut mini_sess)?;
    let x0_te = run_tokadd_subset(&h_te_idx, 0, 0.0, false, &mut mini_sess)?;
    let x0_tr_r: Vec<&[f32]> = x0_tr.iter().map(|v| v.as_slice()).collect();
    let x0_te_r: Vec<&[f32]> = x0_te.iter().map(|v| v.as_slice()).collect();
    let (a0, b0, na0, nb0) = eval_gpu_balanced_binary(&device, &x0_tr_r, &y_tr_h, &x0_te_r, &y_te_h, &nwh_te_mask);
    println!(
        "Baseline Text-Only (a=0.00): FutureAll AUC={:.3} Bal={:5.1}% | NonWH AUC={:.3} Bal={:5.1}%",
        a0, b0 * 100.0, na0, nb0 * 100.0
    );

    println!(
        "\n{:<20} | {:>5} | {:>21} | {:>21} | {:>16}",
        "Tap Arm", "alpha", "Matched (All / NonWH)", "Mismatch (All / NonWH)", "ΔAUC (All / NWH)"
    );
    println!("{}", "-".repeat(96));
    for &(arm, label) in &ALL_TAPS {
        let arm_i = arm as usize;
        for &alpha in &[0.50f32, 1.00f32] {
            let xm_tr = run_tokadd_subset(&h_tr_idx, arm_i, alpha, false, &mut mini_sess)?;
            let xm_te = run_tokadd_subset(&h_te_idx, arm_i, alpha, false, &mut mini_sess)?;
            let xms_tr = run_tokadd_subset(&h_tr_idx, arm_i, alpha, true, &mut mini_sess)?;
            let xms_te = run_tokadd_subset(&h_te_idx, arm_i, alpha, true, &mut mini_sess)?;

            let m_tr_r: Vec<&[f32]> = xm_tr.iter().map(|v| v.as_slice()).collect();
            let m_te_r: Vec<&[f32]> = xm_te.iter().map(|v| v.as_slice()).collect();
            let ms_tr_r: Vec<&[f32]> = xms_tr.iter().map(|v| v.as_slice()).collect();
            let ms_te_r: Vec<&[f32]> = xms_te.iter().map(|v| v.as_slice()).collect();

            let (ma, mb, mna, _mnb) = eval_gpu_balanced_binary(&device, &m_tr_r, &y_tr_h, &m_te_r, &y_te_h, &nwh_te_mask);
            let (sa, _sb, sna, _snb) = eval_gpu_balanced_binary(&device, &ms_tr_r, &y_tr_h, &ms_te_r, &y_te_h, &nwh_te_mask);
            println!(
                "{:<20} | {:>5.2} | {:.3} ({:4.1}%) / {:.3}   | {:.3} / {:.3}          | {:>+.3} / {:>+.3}",
                label,
                alpha,
                ma,
                mb * 100.0,
                mna,
                sa,
                sna,
                ma - sa,
                mna - sna
            );
        }
    }

    println!("\nSTAGE6C_UNIFIED_TAP_OK elapsed={:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}
