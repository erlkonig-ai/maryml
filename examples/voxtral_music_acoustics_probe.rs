//! Horizon `82065a08`: High-Fidelity Non-Speech & Musical Acoustics Depth Study on Frozen Voxtral
//! (`mary 9ba1725b` `FastEncoder::forward_tapped`).
//!
//! Directly answers JP (`1582126269770895503`: high-fidelity audio path bypassing text) and Astra
//! (`7cfd99e0`, `3a4c2e3a`, `c2d90333`: "Whether its features preserve the sounds we want, including
//! pitch and timing, is still open. Keep the original audio as the reference when comparing
//! representations."):
//!
//! Strictly encoder-only, zero sampled tokens, zero extra weights, zero private audio.
//! Compares `RawLogMel (128)` (original audio reference at exact matched 80 ms frame rate) against
//! frozen Voxtral `Stem`, `L04`, `L08`, `L16`, `L24`, `L32Pre`, and `PostProj` under BOTH
//! `Mean` pooling and `Mean+Std+Delta` (`[mean, std, mean(|dx|)]`) pooling across 4 strictly
//! held-out, RMS-locked (`-26 dBFS`), fixed-duration (`2.40 s`) acoustic tasks using exact dual
//! ridge regression/classification with train-only closed-form LOO regularization selection:
//! 1. Pitch (`F0` semitones, MIDI `48..71`): 3-fold Leave-One-Timbre-Out (`Guitar`/`Piano`/`Reed`).
//! 2. Harmony (`Major` vs `Minor` triad): held-out keys (`8 -> 4`) AND held-out keys + timbre.
//! 3. Guitar Articulation (`Picked` arpeggio vs `Strummed` chord, Astra `c2d90333`): held-out keys,
//!    including 2-strum energy-matched controls.
//! 4. Tempo (`65..160 BPM`, held-out tempos + held-out timbre) + 5-way Non-Speech Room Acoustics.

use anyhow::{Context, Result};
use mary::{
    hear,
    model_collection::{open_model_collection, parse_collection_handle, snapshot_model_collection_for},
    models::voxtral::{
        VoxtralNvfp4,
        config::{DOWNSAMPLE, N_LEFT_PAD_TOKENS, SAMPLES_PER_TOK, delay_tokens},
        fast::{FastEncoder, LoadOptions, PromptLane, Weights},
        mel::VoxtralMel,
        pipeline::pad_audio,
    },
    persist::read_model_pile_snapshot_read_only,
};
use std::f32::consts::PI;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

const SR: usize = 16_000;
const CLIP_LEN: usize = 38_400; // exact 2.40 s = 30 x 80 ms tokens
const TARGET_RMS: f32 = 0.050;  // -26 dBFS, zero clipping

const REP_NAMES: [&str; 9] = [
    "RawLogMel", "Stem", "L04", "L08", "L16", "L24", "L32Pre", "PostProj", "FuseEq[S+24+32]",
];
const REP_DIMS: [usize; 9] = [128, 1280, 1280, 1280, 1280, 1280, 1280, 3072, 3840];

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

fn midi_to_hz(midi: f32) -> f32 {
    440.0 * 2.0f32.powf((midi - 69.0) / 12.0)
}

fn lock_rms_and_room(mut x: Vec<f32>, rng: &mut Rng) -> Vec<f32> {
    // Light living-room early reflections (randomized delay/decay per clip) + soft noise floor
    let d1 = (rng.range(180.0, 340.0) as usize).min(x.len() / 4);
    let d2 = (rng.range(420.0, 760.0) as usize).min(x.len() / 3);
    let g1 = rng.range(0.10, 0.22);
    let g2 = rng.range(0.05, 0.14);
    let mut y = x.clone();
    for i in d1..x.len() {
        y[i] += g1 * x[i - d1];
    }
    for i in d2..x.len() {
        y[i] += g2 * x[i - d2];
    }
    let rms = (y.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / y.len() as f64)
        .sqrt()
        .max(1e-8) as f32;
    let scale = TARGET_RMS / rms;
    for v in &mut y {
        *v = (*v * scale + 0.0008 * rng.gauss()).clamp(-0.98, 0.98);
    }
    // Re-lock RMS exactly after light room floor
    let rms2 = (y.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / y.len() as f64)
        .sqrt()
        .max(1e-8) as f32;
    let sc2 = TARGET_RMS / rms2;
    for v in &mut y {
        *v = (*v * sc2).clamp(-0.98, 0.98);
    }
    let _ = &mut x;
    y
}

/// Timbre 0: Karplus-Strong plucked acoustic guitar string (waveguide + fractional delay + pluck comb).
fn add_guitar_note(buf: &mut [f32], start: usize, freq_hz: f32, amp: f32, decay: f32, rng: &mut Rng) {
    let period = (SR as f32 / freq_hz).max(8.0);
    let n = period.floor() as usize;
    let frac = period - n as f32;
    let mut dl = vec![0.0f32; n + 2];
    // Pluck excitation: filtered white noise with randomized pluck position comb
    let comb = ((rng.range(0.15, 0.35) * n as f32) as usize).max(1);
    let mut raw = vec![0.0f32; n + 2];
    for v in &mut raw {
        *v = rng.range(-1.0, 1.0);
    }
    let mean: f32 = raw.iter().sum::<f32>() / raw.len() as f32;
    for i in 0..dl.len() {
        let a = raw[i] - mean;
        let b = raw[(i + comb) % raw.len()] - mean;
        dl[i] = 0.5 * (a - 0.65 * b);
    }
    let mut idx = 0usize;
    let mut prev = 0.0f32;
    let len = buf.len();
    for t in start..len {
        let cur = dl[idx];
        let next_i = (idx + 1) % dl.len();
        let interp = (1.0 - frac) * cur + frac * dl[next_i];
        let lp = decay * 0.5 * (interp + prev);
        prev = interp;
        dl[idx] = lp;
        idx = next_i;
        // Soft 3 ms finger-attack fade-in
        let dt = t - start;
        let env = if dt < 48 { dt as f32 / 48.0 } else { 1.0 };
        buf[t] += amp * env * interp;
    }
}

/// Timbre 1: Warm upright piano (inharmonic overtones `f_k = k f_0 sqrt(1 + B k^2)` + percussive decay).
fn add_piano_note(buf: &mut [f32], start: usize, freq_hz: f32, amp: f32, dur_s: f32, rng: &mut Rng) {
    let inharm = 0.00035f32;
    let mut phases = [0.0f32; 8];
    for p in &mut phases {
        *p = rng.range(0.0, 2.0 * PI);
    }
    let weights = [1.00f32, 0.68, 0.42, 0.28, 0.16, 0.10, 0.06, 0.03];
    for t in start..buf.len() {
        let sec = (t - start) as f32 / SR as f32;
        if sec > dur_s {
            break;
        }
        let atk = (sec / 0.008).min(1.0);
        let rel = if sec > dur_s - 0.06 { ((dur_s - sec) / 0.06).max(0.0) } else { 1.0 };
        let mut s = 0.0f32;
        for (h_idx, &w) in weights.iter().enumerate() {
            let k = (h_idx + 1) as f32;
            let fk = k * freq_hz * (1.0 + inharm * k * k).sqrt();
            if fk >= 0.46 * SR as f32 {
                break;
            }
            let tau = (1.15 / (1.0 + 0.55 * (k - 1.0))).max(0.12);
            s += w * (-sec / tau).exp() * (2.0 * PI * fk * sec + phases[h_idx]).sin();
        }
        buf[t] += amp * atk * rel * s;
    }
}

/// Timbre 2: Warm bowed/reed instrument (slow attack, odd-rich harmonics, gentle vibrato).
fn add_reed_note(buf: &mut [f32], start: usize, freq_hz: f32, amp: f32, dur_s: f32, rng: &mut Rng) {
    let vib_hz = rng.range(4.6, 5.8);
    let vib_depth = rng.range(0.004, 0.009);
    let ph0 = rng.range(0.0, 2.0 * PI);
    let weights = [1.00f32, 0.18, 0.62, 0.14, 0.36, 0.09, 0.20, 0.05];
    let mut phase = ph0;
    for t in start..buf.len() {
        let sec = (t - start) as f32 / SR as f32;
        if sec > dur_s {
            break;
        }
        let atk = (sec / 0.09).min(1.0);
        let rel = if sec > dur_s - 0.12 { ((dur_s - sec) / 0.12).max(0.0) } else { 1.0 };
        let f_inst = freq_hz * (1.0 + vib_depth * (2.0 * PI * vib_hz * sec).sin());
        phase += 2.0 * PI * f_inst / SR as f32;
        let mut s = 0.0f32;
        for (h_idx, &w) in weights.iter().enumerate() {
            let k = (h_idx + 1) as f32;
            if k * freq_hz >= 0.46 * SR as f32 {
                break;
            }
            s += w * (k * phase).sin();
        }
        buf[t] += amp * atk * rel * s;
    }
}

fn add_wood_knock(buf: &mut [f32], start: usize, f_res: f32, amp: f32, rng: &mut Rng) {
    let f2 = f_res * rng.range(1.65, 2.15);
    let f3 = f_res * rng.range(2.8, 3.4);
    for t in start..buf.len() {
        let sec = (t - start) as f32 / SR as f32;
        if sec > 0.14 {
            break;
        }
        let thump = (-sec / 0.014).exp() * (2.0 * PI * f_res * sec).sin()
            + 0.55 * (-sec / 0.008).exp() * (2.0 * PI * f2 * sec).sin()
            + 0.30 * (-sec / 0.004).exp() * (2.0 * PI * f3 * sec).sin()
            + 0.25 * (-sec / 0.003).exp() * rng.gauss();
        buf[t] += amp * thump;
    }
}

fn add_hand_clap(buf: &mut [f32], start: usize, amp: f32, rng: &mut Rng) {
    // 3 micro-flams (0, 10, 22 ms) of band-passed noise burst
    let mut y1 = 0.0f32;
    let mut y2 = 0.0f32;
    for flam_ms in [0.0f32, 10.0, 21.0] {
        let s0 = start + (flam_ms * 16.0) as usize;
        for t in s0..buf.len() {
            let sec = (t - s0) as f32 / SR as f32;
            if sec > 0.09 {
                break;
            }
            let n = rng.gauss();
            // Simple resonant 1.2 kHz bandpass
            let x = 0.15 * n + 1.62 * y1 - 0.84 * y2;
            y2 = y1;
            y1 = x;
            let env = (-sec / 0.022).exp();
            buf[t] += amp * env * x;
        }
    }
}

fn synth_cat_purr_hum(rng: &mut Rng) -> Vec<f32> {
    let mut buf = vec![0.0f32; CLIP_LEN];
    let f_purr = rng.range(24.0, 32.0); // 24-32 Hz purr modulation
    let f_fund = rng.range(78.0, 118.0); // warm low throat carrier
    let breath_hz = rng.range(0.45, 0.75);
    let ph_b = rng.range(0.0, 2.0 * PI);
    for t in 0..CLIP_LEN {
        let sec = t as f32 / SR as f32;
        let breath = 0.45 + 0.55 * (0.5 + 0.5 * (2.0 * PI * breath_hz * sec + ph_b).sin());
        let pulse = (0.5 + 0.5 * (2.0 * PI * f_purr * sec).sin()).powf(2.2);
        let carrier = (2.0 * PI * f_fund * sec).sin()
            + 0.45 * (2.0 * PI * 2.0 * f_fund * sec).sin()
            + 0.20 * (2.0 * PI * 3.0 * f_fund * sec).sin()
            + 0.12 * rng.gauss();
        buf[t] = breath * (0.30 + 0.70 * pulse) * carrier;
    }
    lock_rms_and_room(buf, rng)
}

fn synth_single_note(timbre: usize, midi: f32, rng: &mut Rng) -> Vec<f32> {
    let mut buf = vec![0.0f32; CLIP_LEN];
    let hz = midi_to_hz(midi);
    let onset = (rng.range(0.06, 0.22) * SR as f32) as usize;
    match timbre {
        0 => add_guitar_note(&mut buf, onset, hz, 1.0, 0.9965, rng),
        1 => add_piano_note(&mut buf, onset, hz, 1.0, 2.05, rng),
        _ => add_reed_note(&mut buf, onset, hz, 1.0, 1.95, rng),
    }
    lock_rms_and_room(buf, rng)
}

fn synth_chord(timbre: usize, root_midi: f32, minor: bool, picked: bool, double_strum: bool, rng: &mut Rng) -> Vec<f32> {
    let mut buf = vec![0.0f32; CLIP_LEN];
    let intervals = if minor { [0.0f32, 3.0, 7.0, 12.0] } else { [0.0f32, 4.0, 7.0, 12.0] };
    let mut notes: Vec<f32> = intervals.iter().map(|&iv| root_midi + iv).collect();
    let base_onset = (rng.range(0.08, 0.20) * SR as f32) as usize;
    if picked {
        // Ascending or descending arpeggio randomly so pitch-slope cannot shortcut articulation!
        if rng.f32() < 0.5 {
            notes.reverse();
        }
        let step_s = rng.range(0.24, 0.34);
        for (i, &m) in notes.iter().enumerate() {
            let st = (base_onset + (i as f32 * step_s * SR as f32) as usize).min(CLIP_LEN - 2000);
            let hz = midi_to_hz(m);
            match timbre {
                0 => add_guitar_note(&mut buf, st, hz, 0.85, 0.9965, rng),
                1 => add_piano_note(&mut buf, st, hz, 0.85, 1.4, rng),
                _ => add_reed_note(&mut buf, st, hz, 0.85, 1.3, rng),
            }
        }
    } else {
        let sweep_s = rng.range(0.006, 0.011); // 18..33 ms total strum across 4 strings
        let strums: &[f32] = if double_strum { &[0.0, 0.95] } else { &[0.0] };
        for (si, &off_s) in strums.iter().enumerate() {
            let gain = if si == 0 { 0.85 } else { rng.range(0.55, 0.78) };
            for (i, &m) in notes.iter().enumerate() {
                let st = (base_onset + ((off_s + i as f32 * sweep_s) * SR as f32) as usize)
                    .min(CLIP_LEN - 2000);
                let hz = midi_to_hz(m);
                match timbre {
                    0 => add_guitar_note(&mut buf, st, hz, gain, 0.9965, rng),
                    1 => add_piano_note(&mut buf, st, hz, gain, 1.85, rng),
                    _ => add_reed_note(&mut buf, st, hz, gain, 1.75, rng),
                }
            }
        }
    }
    lock_rms_and_room(buf, rng)
}

fn synth_tempo_clip(timbre: usize, bpm: f32, rng: &mut Rng) -> Vec<f32> {
    let mut buf = vec![0.0f32; CLIP_LEN];
    let period_s = 60.0 / bpm;
    let phase_s = rng.range(0.04, period_s.min(0.35));
    let root = rng.range(50.0, 62.0).round();
    let pat = [0.0f32, 4.0, 7.0, 4.0];
    let mut k = 0usize;
    loop {
        let t_s = phase_s + k as f32 * period_s;
        if t_s > 2.25 {
            break;
        }
        let st = (t_s * SR as f32) as usize;
        let amp = if k % 2 == 0 { 1.0 } else { 0.78 };
        let hz = midi_to_hz(root + pat[k % pat.len()]);
        match timbre {
            0 => add_guitar_note(&mut buf, st, hz, amp, 0.992, rng),
            1 => add_piano_note(&mut buf, st, hz, amp, (period_s * 0.85).min(0.45), rng),
            _ => add_wood_knock(&mut buf, st, rng.range(360.0, 520.0), amp, rng),
        }
        k += 1;
    }
    lock_rms_and_room(buf, rng)
}

/// Pisib 056d6a55 musician's meter control: IDENTICAL 6 notes at 4 notes/s (250 ms spacing,
/// identical onset times & pitches & duration & RMS), accenting every 2nd note (`120 BPM` duple
/// pulse: `[0, 2, 4]`) vs every 3rd note (`80 BPM` triple pulse: `[0, 3]`).
fn synth_meter_clip(timbre: usize, triple: bool, rng: &mut Rng) -> Vec<f32> {
    let mut buf = vec![0.0f32; CLIP_LEN];
    let phase_s = rng.range(0.15, 0.45);
    let root = rng.range(50.0, 62.0).round();
    let hz = midi_to_hz(root);
    let f_wood = rng.range(360.0, 520.0);
    for k in 0..6 {
        let st = ((phase_s + k as f32 * 0.25) * SR as f32) as usize;
        let accented = if triple { k % 3 == 0 } else { k % 2 == 0 };
        let amp = if accented { 1.0 } else { 0.42 };
        match timbre {
            0 => add_guitar_note(&mut buf, st, hz, amp, 0.990, rng),
            1 => add_piano_note(&mut buf, st, hz, amp, 0.22, rng),
            _ => add_wood_knock(&mut buf, st, f_wood, amp, rng),
        }
    }
    lock_rms_and_room(buf, rng)
}

/// Pisib b31ccab1 crossed-rate tempo-invariant meter grouping dataset:
/// 2 meters (Duple 2/4 vs Triple 3/4) x 3 note spacings (200, 250, 300 ms).
/// Crucially, `Duple @ 300 ms` and `Triple @ 200 ms` share the EXACT same `600 ms` accent period
/// and exact same `4` accent count (breaking single-rate accent-period shortcuts!), while
/// `Duple/Triple @ 200 ms` and `Duple/Triple @ 300 ms` share exact note rates.
fn synth_meter_crossed_clip(timbre: usize, step_s: f32, triple: bool, rng: &mut Rng) -> Vec<f32> {
    let mut buf = vec![0.0f32; CLIP_LEN];
    let phase_s = rng.range(0.06, 0.22);
    let root = rng.range(50.0, 62.0).round();
    let hz = midi_to_hz(root);
    let f_wood = rng.range(360.0, 520.0);
    let mut k = 0usize;
    loop {
        let t_s = phase_s + k as f32 * step_s;
        if t_s > 2.22 {
            break;
        }
        let st = (t_s * SR as f32) as usize;
        let accented = if triple { k % 3 == 0 } else { k % 2 == 0 };
        let amp = if accented { 1.0 } else { 0.42 };
        let decay = (step_s * 0.85).min(0.26);
        match timbre {
            0 => add_guitar_note(&mut buf, st, hz, amp, 0.990, rng),
            1 => add_piano_note(&mut buf, st, hz, amp, decay, rng),
            _ => add_wood_knock(&mut buf, st, f_wood, amp, rng),
        }
        k += 1;
    }
    lock_rms_and_room(buf, rng)
}

fn get_rep<'a>(cf: &'a ClipFeats, pool_idx: usize, r: usize) -> &'a [f32] {
    match pool_idx {
        0 => &cf.mean[r],
        1 => &cf.msd[r],
        2 => &cf.shuf_msd[r],
        3 => &cf.lag[r],
        _ => &cf.shuf_lag[r],
    }
}

struct ClipFeats {
    mean: [Vec<f32>; 9],
    msd: [Vec<f32>; 9],      // [mean, std, mean(|dx|)] in true temporal order
    shuf_msd: [Vec<f32>; 9], // Sol 83e6e2bb timing control: identical frames with interior 1..n-1 shuffled before |dx|
    lag: [Vec<f32>; 9],      // 24-dim multi-lag (80..960 ms) energy + cosine autocorrelation (72-dim for FuseEq)
    shuf_lag: [Vec<f32>; 9], // Shuffled-frame control on the exact same multi-lag autocorrelation
}

fn lag_autocorr(frames: &[f32], perm: &[usize], dim: usize) -> Vec<f32> {
    let n = perm.len();
    let mut energies = vec![0.0f64; n];
    let mut norms = vec![0.0f64; n];
    for (k, &t) in perm.iter().enumerate() {
        let r = &frames[t * dim..(t + 1) * dim];
        let s2: f64 = r.iter().map(|&v| (v as f64) * (v as f64)).sum();
        energies[k] = s2.sqrt();
        norms[k] = s2.sqrt().max(1e-8);
    }
    let mu_e = energies.iter().sum::<f64>() / n.max(1) as f64;
    let var_e = (energies.iter().map(|&e| (e - mu_e).powi(2)).sum::<f64>() / n.max(1) as f64).max(1e-12);

    let mut out = Vec::with_capacity(24);
    for lag in 1..=12usize {
        if lag >= n {
            out.push(0.0);
            out.push(0.0);
            continue;
        }
        let m = (n - lag) as f64;
        let mut r_e = 0.0;
        let mut r_c = 0.0;
        for k in 0..(n - lag) {
            r_e += (energies[k] - mu_e) * (energies[k + lag] - mu_e);
            let ta = perm[k];
            let tb = perm[k + lag];
            let ra = &frames[ta * dim..(ta + 1) * dim];
            let rb = &frames[tb * dim..(tb + 1) * dim];
            let dot: f64 = ra.iter().zip(rb).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            r_c += dot / (norms[k] * norms[k + lag]);
        }
        out.push((r_e / (m * var_e)) as f32);
        out.push((r_c / m) as f32);
    }
    out
}

fn pool_frames(frames: &[f32], n_tok: usize, dim: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut mean = vec![0.0f32; dim];
    for t in 0..n_tok {
        let r = &frames[t * dim..(t + 1) * dim];
        for d in 0..dim {
            mean[d] += r[d];
        }
    }
    let inv_n = 1.0 / n_tok.max(1) as f32;
    for d in 0..dim {
        mean[d] *= inv_n;
    }
    let mut var = vec![0.0f32; dim];
    for t in 0..n_tok {
        let r = &frames[t * dim..(t + 1) * dim];
        for d in 0..dim {
            let df = r[d] - mean[d];
            var[d] += df * df;
        }
    }
    let mut std = vec![0.0f32; dim];
    for d in 0..dim {
        std[d] = (var[d] * inv_n).sqrt();
    }
    let mut diff = vec![0.0f32; dim];
    let mut shuf_diff = vec![0.0f32; dim];
    let id_perm: Vec<usize> = (0..n_tok).collect();
    let mut perm: Vec<usize> = (0..n_tok).collect();
    if n_tok > 3 {
        let mut r = Rng::new(seed);
        for i in (2..(n_tok - 1)).rev() {
            let j = 1 + (r.next_u64() as usize % i);
            perm.swap(i, j);
        }
    }
    if n_tok >= 2 {
        let inv_m = 1.0 / (n_tok - 1) as f32;
        for t in 0..(n_tok - 1) {
            let a = &frames[t * dim..(t + 1) * dim];
            let b = &frames[(t + 1) * dim..(t + 2) * dim];
            for d in 0..dim {
                diff[d] += (b[d] - a[d]).abs();
            }
        }
        for t in 0..(n_tok - 1) {
            let a = &frames[perm[t] * dim..(perm[t] + 1) * dim];
            let b = &frames[perm[t + 1] * dim..(perm[t + 1] + 1) * dim];
            for d in 0..dim {
                shuf_diff[d] += (b[d] - a[d]).abs();
            }
        }
        for d in 0..dim {
            diff[d] *= inv_m;
            shuf_diff[d] *= inv_m;
        }
    }
    let mut msd = Vec::with_capacity(3 * dim);
    msd.extend_from_slice(&mean);
    msd.extend_from_slice(&std);
    msd.extend_from_slice(&diff);
    let mut shuf_msd = Vec::with_capacity(3 * dim);
    shuf_msd.extend_from_slice(&mean);
    shuf_msd.extend_from_slice(&std);
    shuf_msd.extend_from_slice(&shuf_diff);
    let lag = lag_autocorr(frames, &id_perm, dim);
    let shuf_lag = lag_autocorr(frames, &perm, dim);
    (mean, msd, shuf_msd, lag, shuf_lag)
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

fn extract_all_reps(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
) -> ClipFeats {
    let n_delay = delay_tokens(480);
    let n_active = pcm.len().div_ceil(SAMPLES_PER_TOK).max(1);
    let padded = pad_audio(pcm, n_delay);
    let mel = mel_ex.forward(&padded, true, device); // [1, 128, T_mel]
    let [_, mel_bins, t_mel] = mel.dims();
    let stem = encoder.stem(mel.clone()); // [1, L, 1280]
    let mut caches = encoder.new_caches();
    let (l32_t, taps) = encoder.forward_tapped(stem.clone(), &mut caches, &[4, 8, 16, 24]);
    let [_, total_enc, _] = l32_t.dims();
    let max_tok = (total_enc / DOWNSAMPLE).saturating_sub(N_LEFT_PAD_TOKENS);
    let n_tok = n_active.min(max_tok).max(1);

    // 0: RawLogMel pooled over 8 mel frames (= 80 ms = 1 audio token, exact 1:1 alignment with encoder tokens)
    let mel_stride = 2 * DOWNSAMPLE; // 8 mel frames per 80 ms token
    let mel_need = (N_LEFT_PAD_TOKENS + n_tok) * mel_stride;
    let mel_t = mel.swap_dims(1, 2); // [1, T_mel, 128]
    let mel_tok_n = n_tok.min(t_mel.saturating_sub(N_LEFT_PAD_TOKENS * mel_stride) / mel_stride).max(1);
    let _ = mel_need;
    let mel_frames = mel_t
        .narrow(1, N_LEFT_PAD_TOKENS * mel_stride, mel_tok_n * mel_stride)
        .reshape([mel_tok_n, mel_stride, mel_bins])
        .mean_dim(1)
        .reshape([mel_tok_n, mel_bins])
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap();

    // 1..6: Stem, L04, L08, L16, L24, L32Pre
    let stem_f = pool_4x_active(&stem, N_LEFT_PAD_TOKENS, n_tok, 1280);
    let mut l04_f = Vec::new();
    let mut l08_f = Vec::new();
    let mut l16_f = Vec::new();
    let mut l24_f = Vec::new();
    for (layer, t) in taps {
        let v = pool_4x_active(&t, N_LEFT_PAD_TOKENS, n_tok, 1280);
        match layer {
            4 => l04_f = v,
            8 => l08_f = v,
            16 => l16_f = v,
            24 => l24_f = v,
            _ => {}
        }
    }
    let l32_f = pool_4x_active(&l32_t, N_LEFT_PAD_TOKENS, n_tok, 1280);

    // 7: PostProj [1, total_enc / 4, 3072]
    let l_trim = (total_enc / DOWNSAMPLE) * DOWNSAMPLE;
    let proj_t = encoder.project(l32_t.narrow(1, 0, l_trim));
    let proj_f = proj_t
        .narrow(1, N_LEFT_PAD_TOKENS, n_tok)
        .reshape([n_tok, 3072])
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap();

    let raw_list: [(Vec<f32>, usize, usize); 8] = [
        (mel_frames, mel_tok_n, 128),
        (stem_f, n_tok, 1280),
        (l04_f, n_tok, 1280),
        (l08_f, n_tok, 1280),
        (l16_f, n_tok, 1280),
        (l24_f, n_tok, 1280),
        (l32_f, n_tok, 1280),
        (proj_f, n_tok, 3072),
    ];
    let mut means: Vec<Vec<f32>> = Vec::with_capacity(9);
    let mut msds: Vec<Vec<f32>> = Vec::with_capacity(9);
    let mut smsds: Vec<Vec<f32>> = Vec::with_capacity(9);
    let mut lags: Vec<Vec<f32>> = Vec::with_capacity(9);
    let mut slags: Vec<Vec<f32>> = Vec::with_capacity(9);
    let seed = (pcm[0].to_bits() as u64) ^ ((pcm[1000].to_bits() as u64) << 17) ^ 0x51A7;
    for (f, nt, dim) in raw_list {
        let (m, ms, sms, lg, slg) = pool_frames(&f, nt, dim, seed);
        means.push(m);
        msds.push(ms);
        smsds.push(sms);
        lags.push(lg);
        slags.push(slg);
    }
    // Rep 8: FuseEq[Stem(1) + L24(5) + L32Pre(6)] — directly tests Sol's d1fdcffb combined-tap question!
    let concat3 = |arr: &[Vec<f32>]| -> Vec<f32> {
        let mut v = Vec::with_capacity(arr[1].len() + arr[5].len() + arr[6].len());
        v.extend_from_slice(&arr[1]);
        v.extend_from_slice(&arr[5]);
        v.extend_from_slice(&arr[6]);
        v
    };
    means.push(concat3(&means));
    msds.push(concat3(&msds));
    smsds.push(concat3(&smsds));
    lags.push(concat3(&lags));
    slags.push(concat3(&slags));
    ClipFeats {
        mean: means.try_into().unwrap(),
        msd: msds.try_into().unwrap(),
        shuf_msd: smsds.try_into().unwrap(),
        lag: lags.try_into().unwrap(),
        shuf_lag: slags.try_into().unwrap(),
    }
}

/// Exact Cholesky inverse of symmetric positive-definite `n x n` matrix `a` (row-major).
fn cholesky_inv(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = s.max(1e-12).sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    // Solve L L^T X = I column by column
    let mut inv = vec![0.0f64; n * n];
    let mut y = vec![0.0f64; n];
    for col in 0..n {
        for i in 0..n {
            let mut s = if i == col { 1.0 } else { 0.0 };
            for k in 0..i {
                s -= l[i * n + k] * y[k];
            }
            y[i] = s / l[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in (i + 1)..n {
                s -= l[k * n + i] * inv[k * n + col];
            }
            inv[i * n + col] = s / l[i * n + i];
        }
    }
    inv
}

/// Exact dual kernel ridge regression / multi-output probe with train-only standardization
/// and train-only closed-form LOO selection over `lambda in {1e-3, 1e-2, 1e-1, 1.0, 10.0}`!
/// Scale `K = (Z Z^T) / D` makes `lambda` strictly dimension-invariant across `D = 128..9216`.
fn fit_predict_dual_ridge(
    x_tr: &[&[f32]],
    y_tr: &[Vec<f64>], // [n_tr][n_out]
    x_te: &[&[f32]],
) -> Vec<Vec<f64>> {
    let n_tr = x_tr.len();
    let n_te = x_te.len();
    let d = x_tr[0].len();
    let n_out = y_tr[0].len();

    // Train-only standardization
    let mut mu = vec![0.0f64; d];
    for r in x_tr {
        for j in 0..d {
            mu[j] += r[j] as f64;
        }
    }
    for j in 0..d {
        mu[j] /= n_tr as f64;
    }
    let mut inv_std = vec![0.0f64; d];
    for r in x_tr {
        for j in 0..d {
            let df = r[j] as f64 - mu[j];
            inv_std[j] += df * df;
        }
    }
    for j in 0..d {
        let s = (inv_std[j] / n_tr as f64).sqrt();
        inv_std[j] = if s > 1e-6 { 1.0 / s } else { 0.0 };
    }

    let z_tr: Vec<Vec<f64>> = x_tr
        .iter()
        .map(|r| (0..d).map(|j| (r[j] as f64 - mu[j]) * inv_std[j]).collect())
        .collect();
    let z_te: Vec<Vec<f64>> = x_te
        .iter()
        .map(|r| (0..d).map(|j| (r[j] as f64 - mu[j]) * inv_std[j]).collect())
        .collect();

    // Gram matrix K_tr = (Z_tr Z_tr^T) / d + 1.0 (implicit bias term!)
    let inv_d = 1.0 / d as f64;
    let mut k_tr = vec![0.0f64; n_tr * n_tr];
    for i in 0..n_tr {
        for j in 0..=i {
            let mut dot = 0.0;
            for f in 0..d {
                dot += z_tr[i][f] * z_tr[j][f];
            }
            let v = dot * inv_d + 1.0;
            k_tr[i * n_tr + j] = v;
            k_tr[j * n_tr + i] = v;
        }
    }
    let mut k_te = vec![0.0f64; n_te * n_tr];
    for i in 0..n_te {
        for j in 0..n_tr {
            let mut dot = 0.0;
            for f in 0..d {
                dot += z_te[i][f] * z_tr[j][f];
            }
            k_te[i * n_tr + j] = dot * inv_d + 1.0;
        }
    }

    // Closed-form LOO MSE over lambda grid: for kernel ridge alpha = (K + lam I)^{-1} y,
    // exact LOO residual is r_loo[i] = alpha[i] / [(K + lam I)^{-1}]_{ii}!
    let lambdas = [1e-3, 1e-2, 1e-1, 1.0, 10.0];
    let mut best_loo = f64::INFINITY;
    let mut best_alpha = vec![vec![0.0f64; n_out]; n_tr];
    for &lam in &lambdas {
        let mut a = k_tr.clone();
        for i in 0..n_tr {
            a[i * n_tr + i] += lam;
        }
        let a_inv = cholesky_inv(&a, n_tr);
        let mut alpha = vec![vec![0.0f64; n_out]; n_tr];
        let mut loo_mse = 0.0;
        for i in 0..n_tr {
            let diag = a_inv[i * n_tr + i].max(1e-12);
            for o in 0..n_out {
                let mut s = 0.0;
                for j in 0..n_tr {
                    s += a_inv[i * n_tr + j] * y_tr[j][o];
                }
                alpha[i][o] = s;
                let e_loo = s / diag;
                loo_mse += e_loo * e_loo;
            }
        }
        if loo_mse < best_loo {
            best_loo = loo_mse;
            best_alpha = alpha;
        }
    }

    let mut preds = vec![vec![0.0f64; n_out]; n_te];
    for i in 0..n_te {
        for o in 0..n_out {
            let mut s = 0.0;
            for j in 0..n_tr {
                s += k_te[i * n_tr + j] * best_alpha[j][o];
            }
            preds[i][o] = s;
        }
    }
    preds
}

/// Inner train-only LOO multi-tap kernel ridge over `[Stem(1), L24(5), L32Pre(6)]`:
/// selects both simplex tap weights `(w_stem, w_l24, w_l32)` and `lambda` strictly on the
/// training fold's closed-form LOO MSE (zero test leakage; tests Sol's d1fdcffb tap-combination hypothesis).
fn fit_predict_multi_tap_loo(
    x_tr_3: [&[&[f32]]; 3],
    y_tr: &[Vec<f64>],
    x_te_3: [&[&[f32]]; 3],
) -> Vec<Vec<f64>> {
    let n_tr = x_tr_3[0].len();
    let n_te = x_te_3[0].len();
    let n_out = y_tr[0].len();

    let build_gram = |x_tr: &[&[f32]], x_te: &[&[f32]]| -> (Vec<f64>, Vec<f64>) {
        let d = x_tr[0].len();
        let mut mu = vec![0.0f64; d];
        for r in x_tr { for j in 0..d { mu[j] += r[j] as f64; } }
        for j in 0..d { mu[j] /= n_tr as f64; }
        let mut inv_std = vec![0.0f64; d];
        for r in x_tr { for j in 0..d { let df = r[j] as f64 - mu[j]; inv_std[j] += df * df; } }
        for j in 0..d {
            let s = (inv_std[j] / n_tr as f64).sqrt();
            inv_std[j] = if s > 1e-6 { 1.0 / s } else { 0.0 };
        }
        let z_tr: Vec<Vec<f64>> = x_tr.iter().map(|r| (0..d).map(|j| (r[j] as f64 - mu[j]) * inv_std[j]).collect()).collect();
        let z_te: Vec<Vec<f64>> = x_te.iter().map(|r| (0..d).map(|j| (r[j] as f64 - mu[j]) * inv_std[j]).collect()).collect();
        let inv_d = 1.0 / d as f64;
        let mut k_tr = vec![0.0f64; n_tr * n_tr];
        for i in 0..n_tr {
            for j in 0..=i {
                let mut dot = 0.0;
                for f in 0..d { dot += z_tr[i][f] * z_tr[j][f]; }
                let v = dot * inv_d;
                k_tr[i * n_tr + j] = v;
                k_tr[j * n_tr + i] = v;
            }
        }
        let mut k_te = vec![0.0f64; n_te * n_tr];
        for i in 0..n_te {
            for j in 0..n_tr {
                let mut dot = 0.0;
                for f in 0..d { dot += z_te[i][f] * z_tr[j][f]; }
                k_te[i * n_tr + j] = dot * inv_d;
            }
        }
        (k_tr, k_te)
    };

    let (kt0, ke0) = build_gram(x_tr_3[0], x_te_3[0]);
    let (kt1, ke1) = build_gram(x_tr_3[1], x_te_3[1]);
    let (kt2, ke2) = build_gram(x_tr_3[2], x_te_3[2]);

    let weights: [[f64; 3]; 10] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.5, 0.25, 0.25],
        [0.25, 0.5, 0.25],
        [0.25, 0.25, 0.5],
    ];
    let lambdas = [1e-3, 1e-2, 1e-1, 1.0, 10.0];
    let mut best_loo = f64::INFINITY;
    let mut best_alpha = vec![vec![0.0f64; n_out]; n_tr];
    let mut best_w = weights[6];

    for &w in &weights {
        let mut k_tr = vec![0.0f64; n_tr * n_tr];
        for idx in 0..(n_tr * n_tr) {
            k_tr[idx] = w[0] * kt0[idx] + w[1] * kt1[idx] + w[2] * kt2[idx] + 1.0;
        }
        for &lam in &lambdas {
            let mut a = k_tr.clone();
            for i in 0..n_tr { a[i * n_tr + i] += lam; }
            let a_inv = cholesky_inv(&a, n_tr);
            let mut alpha = vec![vec![0.0f64; n_out]; n_tr];
            let mut loo_mse = 0.0;
            for i in 0..n_tr {
                let diag = a_inv[i * n_tr + i].max(1e-12);
                for o in 0..n_out {
                    let mut s = 0.0;
                    for j in 0..n_tr { s += a_inv[i * n_tr + j] * y_tr[j][o]; }
                    alpha[i][o] = s;
                    let e_loo = s / diag;
                    loo_mse += e_loo * e_loo;
                }
            }
            if loo_mse < best_loo {
                best_loo = loo_mse;
                best_alpha = alpha;
                best_w = w;
            }
        }
    }

    let mut preds = vec![vec![0.0f64; n_out]; n_te];
    for i in 0..n_te {
        for o in 0..n_out {
            let mut s = 0.0;
            for j in 0..n_tr {
                let idx = i * n_tr + j;
                let k = best_w[0] * ke0[idx] + best_w[1] * ke1[idx] + best_w[2] * ke2[idx] + 1.0;
                s += k * best_alpha[j][o];
            }
            preds[i][o] = s;
        }
    }
    preds
}

/// RBF-kernel ridge over 24-dim multi-lag autocorrelation (train-only LOO over gamma & lambda)
/// to test whether tempo-invariant duple-vs-triple ratio (`2:1` vs `3:1`) is encoded nonlinearly
/// in `Lag24` while still collapsing to chance on Sol's shuffled control!
fn fit_predict_rbf_ridge(
    x_tr: &[&[f32]],
    y_tr: &[Vec<f64>],
    x_te: &[&[f32]],
) -> Vec<Vec<f64>> {
    let n_tr = x_tr.len();
    let n_te = x_te.len();
    let d = x_tr[0].len();
    let n_out = y_tr[0].len();
    let mut mu = vec![0.0f64; d];
    for r in x_tr { for j in 0..d { mu[j] += r[j] as f64; } }
    for j in 0..d { mu[j] /= n_tr as f64; }
    let mut inv_std = vec![0.0f64; d];
    for r in x_tr { for j in 0..d { let df = r[j] as f64 - mu[j]; inv_std[j] += df * df; } }
    for j in 0..d {
        let s = (inv_std[j] / n_tr as f64).sqrt();
        inv_std[j] = if s > 1e-6 { 1.0 / s } else { 0.0 };
    }
    let z_tr: Vec<Vec<f64>> = x_tr.iter().map(|r| (0..d).map(|j| (r[j] as f64 - mu[j]) * inv_std[j]).collect()).collect();
    let z_te: Vec<Vec<f64>> = x_te.iter().map(|r| (0..d).map(|j| (r[j] as f64 - mu[j]) * inv_std[j]).collect()).collect();
    let inv_d = 1.0 / d as f64;
    let mut d2_tr = vec![0.0f64; n_tr * n_tr];
    for i in 0..n_tr {
        for j in 0..=i {
            let mut s = 0.0;
            for f in 0..d { let df = z_tr[i][f] - z_tr[j][f]; s += df * df; }
            d2_tr[i * n_tr + j] = s * inv_d;
            d2_tr[j * n_tr + i] = s * inv_d;
        }
    }
    let mut d2_te = vec![0.0f64; n_te * n_tr];
    for i in 0..n_te {
        for j in 0..n_tr {
            let mut s = 0.0;
            for f in 0..d { let df = z_te[i][f] - z_tr[j][f]; s += df * df; }
            d2_te[i * n_tr + j] = s * inv_d;
        }
    }
    let gammas = [0.25, 0.5, 1.0, 2.0];
    let lambdas = [1e-3, 1e-2, 1e-1, 1.0];
    let mut best_loo = f64::INFINITY;
    let mut best_alpha = vec![vec![0.0f64; n_out]; n_tr];
    let mut best_gamma = 0.5;
    for &g in &gammas {
        let k_tr: Vec<f64> = d2_tr.iter().map(|&d2| (-g * d2).exp()).collect();
        for &lam in &lambdas {
            let mut a = k_tr.clone();
            for i in 0..n_tr { a[i * n_tr + i] += lam; }
            let a_inv = cholesky_inv(&a, n_tr);
            let mut alpha = vec![vec![0.0f64; n_out]; n_tr];
            let mut loo_mse = 0.0;
            for i in 0..n_tr {
                let diag = a_inv[i * n_tr + i].max(1e-12);
                for o in 0..n_out {
                    let mut s = 0.0;
                    for j in 0..n_tr { s += a_inv[i * n_tr + j] * y_tr[j][o]; }
                    alpha[i][o] = s;
                    let e_loo = s / diag;
                    loo_mse += e_loo * e_loo;
                }
            }
            if loo_mse < best_loo {
                best_loo = loo_mse;
                best_alpha = alpha;
                best_gamma = g;
            }
        }
    }
    let mut preds = vec![vec![0.0f64; n_out]; n_te];
    for i in 0..n_te {
        for o in 0..n_out {
            let mut s = 0.0;
            for j in 0..n_tr {
                s += (-best_gamma * d2_te[i * n_tr + j]).exp() * best_alpha[j][o];
            }
            preds[i][o] = s;
        }
    }
    preds
}

fn r2_and_mae(y_true: &[f64], y_pred: &[f64]) -> (f64, f64) {
    let n = y_true.len() as f64;
    let mean = y_true.iter().sum::<f64>() / n;
    let ss_tot: f64 = y_true.iter().map(|&y| (y - mean).powi(2)).sum();
    let ss_res: f64 = y_true.iter().zip(y_pred).map(|(&y, &p)| (y - p).powi(2)).sum();
    let mae: f64 = y_true.iter().zip(y_pred).map(|(&y, &p)| (y - p).abs()).sum::<f64>() / n;
    (1.0 - ss_res / ss_tot.max(1e-12), mae)
}

fn auroc_binary(y_true: &[bool], scores: &[f64]) -> (f64, f64) {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    let mut ok = 0usize;
    for (&y, &s) in y_true.iter().zip(scores) {
        if (s >= 0.0) == y {
            ok += 1;
        }
        if y { pos.push(s); } else { neg.push(s); }
    }
    let mut wins = 0.0;
    for &p in &pos {
        for &n in &neg {
            if p > n { wins += 1.0; } else if (p - n).abs() < 1e-12 { wins += 0.5; }
        }
    }
    let auc = wins / (pos.len() * neg.len()).max(1) as f64;
    (100.0 * ok as f64 / y_true.len() as f64, auc)
}

fn main() -> Result<()> {
    let pile = PathBuf::from(std::env::var("MARY_PILE").context("MARY_PILE required")?);
    let col_h = parse_collection_handle(
        &std::env::var("MARY_MODEL_COLLECTION").context("MARY_MODEL_COLLECTION required")?,
    )?;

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
    let encoder = FastEncoder::<hear::Backend>::load(&loader, 1024, &opts, &device);
    drop(loader);
    drop(snap);
    drop(store);
    println!("VOXTRAL_ENCODER_ONLY_LOADED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    let mut rng = Rng::new(20261216_0325);
    let run_ext = |pcm: &[f32]| extract_all_reps(&mel_ex, &encoder, &device, pcm);

    // =========================================================================
    // 1. PITCH DATASET: 3 timbres x 24 semitones (MIDI 48..71) x 2 seeds = 144
    // =========================================================================
    struct PitchEx { timbre: usize, midi: f64, chroma: usize, feats: ClipFeats }
    let mut pitch_ds = Vec::new();
    let t_ext = Instant::now();
    for timbre in 0..3 {
        for midi_i in 48..72 {
            for _seed in 0..2 {
                let pcm = synth_single_note(timbre, midi_i as f32, &mut rng);
                let feats = run_ext(&pcm);
                pitch_ds.push(PitchEx { timbre, midi: midi_i as f64, chroma: midi_i % 12, feats });
            }
        }
    }

    // =========================================================================
    // 2. HARMONY DATASET: 3 timbres x 12 keys x {Major, Minor} x 2 seeds = 144
    // =========================================================================
    struct HarmEx { timbre: usize, key: usize, minor: bool, feats: ClipFeats }
    let mut harm_ds = Vec::new();
    for timbre in 0..3 {
        for key in 0..12 {
            for minor in [false, true] {
                for _seed in 0..2 {
                    let pcm = synth_chord(timbre, (48 + key) as f32, minor, false, false, &mut rng);
                    let feats = run_ext(&pcm);
                    harm_ds.push(HarmEx { timbre, key, minor, feats });
                }
            }
        }
    }

    // =========================================================================
    // 3. GUITAR PICKED VS STRUMMED (Astra c2d90333): 12 keys x Maj/Min x 2 x 2 = 96
    // =========================================================================
    struct ArtEx { key: usize, picked: bool, feats: ClipFeats }
    let mut art_ds = Vec::new();
    for key in 0..12 {
        for minor in [false, true] {
            for picked in [false, true] {
                for seed in 0..2 {
                    // For strummed chords, seed==1 uses a 2-strum energy-matched control!
                    let double_strum = !picked && seed == 1;
                    let pcm = synth_chord(0, (48 + key) as f32, minor, picked, double_strum, &mut rng);
                    let feats = run_ext(&pcm);
                    art_ds.push(ArtEx { key, picked, feats });
                }
            }
        }
    }

    // =========================================================================
    // 4A. TEMPO DATASET: 3 timbres x 10 tempos x 2 phases = 60
    // =========================================================================
    struct TempoEx { timbre: usize, bpm_idx: usize, bpm: f64, feats: ClipFeats }
    let bpms = [65.0f32, 75.0, 85.0, 95.0, 105.0, 115.0, 125.0, 135.0, 145.0, 160.0];
    let mut tempo_ds = Vec::new();
    for timbre in 0..3 {
        for (bi, &bpm) in bpms.iter().enumerate() {
            for _seed in 0..2 {
                let pcm = synth_tempo_clip(timbre, bpm, &mut rng);
                let feats = run_ext(&pcm);
                tempo_ds.push(TempoEx { timbre, bpm_idx: bi, bpm: bpm as f64, feats });
            }
        }
    }

    // =========================================================================
    // 4B. METRIC ACCENT PULSE (Pisib 056d6a55): 3 timbres x 2 meters x 12 = 72
    // =========================================================================
    struct MeterEx { timbre: usize, triple: bool, feats: ClipFeats }
    let mut meter_ds = Vec::new();
    for timbre in 0..3 {
        for triple in [false, true] {
            for _seed in 0..12 {
                let pcm = synth_meter_clip(timbre, triple, &mut rng);
                let feats = run_ext(&pcm);
                meter_ds.push(MeterEx { timbre, triple, feats });
            }
        }
    }

    // =========================================================================
    // 4B2. CROSSED-RATE TEMPO-INVARIANT METER GROUPING (Pisib b31ccab1):
    // 3 timbres x 3 note rates (200, 250, 300 ms) x 2 meters x 8 seeds = 144
    // Matched 600 ms accent-period pair: Duple @ 300 ms (2x300) vs Triple @ 200 ms (3x200)!
    // =========================================================================
    struct MeterCrossEx { timbre: usize, rate_idx: usize, triple: bool, feats: ClipFeats }
    let cross_steps = [0.200f32, 0.250, 0.300];
    let mut meter_cross_ds = Vec::new();
    for timbre in 0..3 {
        for (ri, &step_s) in cross_steps.iter().enumerate() {
            for triple in [false, true] {
                for _seed in 0..8 {
                    let pcm = synth_meter_crossed_clip(timbre, step_s, triple, &mut rng);
                    let feats = run_ext(&pcm);
                    meter_cross_ds.push(MeterCrossEx { timbre, rate_idx: ri, triple, feats });
                }
            }
        }
    }

    // =========================================================================
    // 4C. 5-WAY NON-SPEECH ROOM ACOUSTICS: 5 classes x 20 clips = 100
    // =========================================================================
    struct RoomEx { cls: usize, is_test: bool, feats: ClipFeats }
    let mut room_ds = Vec::new();
    for cls in 0..5 {
        for i in 0..20 {
            let is_test = i >= 12;
            let pcm = match cls {
                0 => {
                    let root = rng.range(48.0, 62.0).round();
                    synth_chord(0, root, rng.f32() < 0.5, rng.f32() < 0.5, false, &mut rng)
                }
                1 => {
                    let root = rng.range(48.0, 62.0).round();
                    synth_chord(1, root, rng.f32() < 0.5, false, false, &mut rng)
                }
                2 => {
                    // 3-5 rhythmic wood door knocks
                    let mut buf = vec![0.0f32; CLIP_LEN];
                    let n_k = 3 + (rng.next_u64() % 3) as usize;
                    let gap = rng.range(0.24, 0.42);
                    let t_start = rng.range(0.10, 0.35);
                    let f_res = rng.range(320.0, 560.0);
                    for k in 0..n_k {
                        let st = ((t_start + k as f32 * gap) * SR as f32) as usize;
                        if st < CLIP_LEN - 2000 {
                            add_wood_knock(&mut buf, st, f_res * rng.range(0.96, 1.04), rng.range(0.75, 1.0), &mut rng);
                        }
                    }
                    lock_rms_and_room(buf, &mut rng)
                }
                3 => {
                    // 4-6 rhythmic hand claps
                    let mut buf = vec![0.0f32; CLIP_LEN];
                    let n_c = 4 + (rng.next_u64() % 3) as usize;
                    let gap = rng.range(0.26, 0.42);
                    let t_start = rng.range(0.08, 0.30);
                    for k in 0..n_c {
                        let st = ((t_start + k as f32 * gap) * SR as f32) as usize;
                        if st < CLIP_LEN - 2000 {
                            add_hand_clap(&mut buf, st, rng.range(0.75, 1.0), &mut rng);
                        }
                    }
                    lock_rms_and_room(buf, &mut rng)
                }
                _ => synth_cat_purr_hum(&mut rng),
            };
            let feats = run_ext(&pcm);
            room_ds.push(RoomEx { cls, is_test, feats });
        }
    }

    let n_clips = pitch_ds.len() + harm_ds.len() + art_ds.len() + tempo_ds.len() + meter_ds.len() + meter_cross_ds.len() + room_ds.len();
    println!(
        "EXTRACTED {n_clips} clips x 9 reps in {:.1}s ({:.1} ms/clip)\n",
        t_ext.elapsed().as_secs_f64(),
        t_ext.elapsed().as_secs_f64() * 1e3 / n_clips as f64
    );

    // Evaluate every representation under Mean, Temporal MSD, Shuffled MSD, Multi-Lag Autocorr (80..960 ms), and Shuffled Lag!
    for (pool_idx, pool_name) in [
        (0usize, "MEAN POOLING (D dims)"),
        (1usize, "TEMPORAL MEAN+STD+DELTA POOLING (3D dims, true frame order)"),
        (2usize, "SHUFFLED-FRAME CONTROL (3D dims, interior 1..n-1 shuffled, endpoints fixed)"),
        (3usize, "MULTI-LAG TEMPORAL AUTOCORR (24 dims: lags 80..960 ms energy+cos, true order)"),
        (4usize, "SHUFFLED MULTI-LAG CONTROL (24 dims: lags 80..960 ms on shuffled interior)"),
    ] {
        println!("==============================================================================================================================");
        println!("ACOUSTIC DEPTH PROFILE — {pool_name} (strictly held-out keys/timbres/tempos, train-only LOO lambda)");
        println!("==============================================================================================================================");
        println!(
            "  {:<15} | {:>13} | {:>8} | {:>13} | {:>13} | {:>13} | {:>13} | {:>13} | {:>6}",
            "Rep (dim)", "Pitch LOTO", "Chroma12", "Maj/Min Keys", "Maj/Min K+T", "Pick/Strum K", "NoteRate BPM", "Meter 2v3", "Room5"
        );
        println!("  {}", "-".repeat(124));

        for r in 0..10 {
            let is_loo_fuse = r == 9;
            let eval_ridge = |x_tr_f: &[&ClipFeats], y_tr: &[Vec<f64>], x_te_f: &[&ClipFeats]| -> Vec<Vec<f64>> {
                if is_loo_fuse {
                    let tr0: Vec<&[f32]> = x_tr_f.iter().map(|c| get_rep(c, pool_idx, 1)).collect();
                    let tr1: Vec<&[f32]> = x_tr_f.iter().map(|c| get_rep(c, pool_idx, 5)).collect();
                    let tr2: Vec<&[f32]> = x_tr_f.iter().map(|c| get_rep(c, pool_idx, 6)).collect();
                    let te0: Vec<&[f32]> = x_te_f.iter().map(|c| get_rep(c, pool_idx, 1)).collect();
                    let te1: Vec<&[f32]> = x_te_f.iter().map(|c| get_rep(c, pool_idx, 5)).collect();
                    let te2: Vec<&[f32]> = x_te_f.iter().map(|c| get_rep(c, pool_idx, 6)).collect();
                    fit_predict_multi_tap_loo([&tr0, &tr1, &tr2], y_tr, [&te0, &te1, &te2])
                } else {
                    let tr: Vec<&[f32]> = x_tr_f.iter().map(|c| get_rep(c, pool_idx, r)).collect();
                    let te: Vec<&[f32]> = x_te_f.iter().map(|c| get_rep(c, pool_idx, r)).collect();
                    fit_predict_dual_ridge(&tr, y_tr, &te)
                }
            };
            // 1. Pitch 3-fold Leave-One-Timbre-Out + 12-way Chroma
            let mut p_true = Vec::new();
            let mut p_pred = Vec::new();
            let mut chr_ok = 0usize;
            for held_t in 0..3 {
                let x_tr: Vec<&ClipFeats> = pitch_ds.iter().filter(|e| e.timbre != held_t).map(|e| &e.feats).collect();
                let y_tr: Vec<Vec<f64>> = pitch_ds.iter().filter(|e| e.timbre != held_t).map(|e| vec![e.midi]).collect();
                let x_te: Vec<&ClipFeats> = pitch_ds.iter().filter(|e| e.timbre == held_t).map(|e| &e.feats).collect();
                let y_te: Vec<f64> = pitch_ds.iter().filter(|e| e.timbre == held_t).map(|e| e.midi).collect();
                let pr = eval_ridge(&x_tr, &y_tr, &x_te);
                p_true.extend(y_te);
                p_pred.extend(pr.into_iter().map(|v| v[0]));

                let y_chr_tr: Vec<Vec<f64>> = pitch_ds.iter().filter(|e| e.timbre != held_t).map(|e| {
                    let mut oh = vec![0.0; 12];
                    oh[e.chroma] = 1.0;
                    oh
                }).collect();
                let chr_te: Vec<usize> = pitch_ds.iter().filter(|e| e.timbre == held_t).map(|e| e.chroma).collect();
                let pr_c = eval_ridge(&x_tr, &y_chr_tr, &x_te);
                for (t_c, sc) in chr_te.iter().zip(&pr_c) {
                    let best = sc.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                    if best == *t_c { chr_ok += 1; }
                }
            }
            let (p_r2, p_mae) = r2_and_mae(&p_true, &p_pred);
            let chr_acc = 100.0 * chr_ok as f64 / pitch_ds.len() as f64;

            // 2A. Harmony Major/Minor (held-out keys 8..12 across all 3 timbres)
            let x_h_tr: Vec<&ClipFeats> = harm_ds.iter().filter(|e| e.key < 8).map(|e| &e.feats).collect();
            let y_h_tr: Vec<Vec<f64>> = harm_ds.iter().filter(|e| e.key < 8).map(|e| vec![if e.minor { 1.0 } else { -1.0 }]).collect();
            let x_h_te: Vec<&ClipFeats> = harm_ds.iter().filter(|e| e.key >= 8).map(|e| &e.feats).collect();
            let y_h_te: Vec<bool> = harm_ds.iter().filter(|e| e.key >= 8).map(|e| e.minor).collect();
            let pr_h: Vec<f64> = eval_ridge(&x_h_tr, &y_h_tr, &x_h_te).into_iter().map(|v| v[0]).collect();
            let (h_acc, h_auc) = auroc_binary(&y_h_te, &pr_h);

            // 2B. Harmony Major/Minor (held-out keys 8..12 AND held-out timbre 2 = Reed)
            let x_h2_tr: Vec<&ClipFeats> = harm_ds.iter().filter(|e| e.key < 8 && e.timbre < 2).map(|e| &e.feats).collect();
            let y_h2_tr: Vec<Vec<f64>> = harm_ds.iter().filter(|e| e.key < 8 && e.timbre < 2).map(|e| vec![if e.minor { 1.0 } else { -1.0 }]).collect();
            let x_h2_te: Vec<&ClipFeats> = harm_ds.iter().filter(|e| e.key >= 8 && e.timbre == 2).map(|e| &e.feats).collect();
            let y_h2_te: Vec<bool> = harm_ds.iter().filter(|e| e.key >= 8 && e.timbre == 2).map(|e| e.minor).collect();
            let pr_h2: Vec<f64> = eval_ridge(&x_h2_tr, &y_h2_tr, &x_h2_te).into_iter().map(|v| v[0]).collect();
            let (h2_acc, h2_auc) = auroc_binary(&y_h2_te, &pr_h2);

            // 3. Guitar Picked vs Strummed (held-out keys 8..12, incl. 2-strum energy control)
            let x_a_tr: Vec<&ClipFeats> = art_ds.iter().filter(|e| e.key < 8).map(|e| &e.feats).collect();
            let y_a_tr: Vec<Vec<f64>> = art_ds.iter().filter(|e| e.key < 8).map(|e| vec![if e.picked { 1.0 } else { -1.0 }]).collect();
            let x_a_te: Vec<&ClipFeats> = art_ds.iter().filter(|e| e.key >= 8).map(|e| &e.feats).collect();
            let y_a_te: Vec<bool> = art_ds.iter().filter(|e| e.key >= 8).map(|e| e.picked).collect();
            let pr_a: Vec<f64> = eval_ridge(&x_a_tr, &y_a_tr, &x_a_te).into_iter().map(|v| v[0]).collect();
            let (a_acc, a_auc) = auroc_binary(&y_a_te, &pr_a);

            // 4A. Note-Rate BPM (held-out even tempos + held-out timbre, 3-fold LOTO!)
            let mut t_true = Vec::new();
            let mut t_pred = Vec::new();
            for held_t in 0..3 {
                let x_t_tr: Vec<&ClipFeats> = tempo_ds.iter().filter(|e| e.timbre != held_t && e.bpm_idx % 2 == 1).map(|e| &e.feats).collect();
                let y_t_tr: Vec<Vec<f64>> = tempo_ds.iter().filter(|e| e.timbre != held_t && e.bpm_idx % 2 == 1).map(|e| vec![e.bpm]).collect();
                let x_t_te: Vec<&ClipFeats> = tempo_ds.iter().filter(|e| e.timbre == held_t && e.bpm_idx % 2 == 0).map(|e| &e.feats).collect();
                let y_t_te: Vec<f64> = tempo_ds.iter().filter(|e| e.timbre == held_t && e.bpm_idx % 2 == 0).map(|e| e.bpm).collect();
                let pr_t = eval_ridge(&x_t_tr, &y_t_tr, &x_t_te);
                t_true.extend(y_t_te);
                t_pred.extend(pr_t.into_iter().map(|v| v[0]));
            }
            let (t_r2, t_mae) = r2_and_mae(&t_true, &t_pred);

            // 4B. Metric Accent Pulse (Pisib 056d6a55: 6 identical notes @ 4/s, duple 120 vs triple 80 BPM pulse, 3-fold LOTO!)
            let mut m_true = Vec::new();
            let mut m_pred = Vec::new();
            for held_t in 0..3 {
                let x_m_tr: Vec<&ClipFeats> = meter_ds.iter().filter(|e| e.timbre != held_t).map(|e| &e.feats).collect();
                let y_m_tr: Vec<Vec<f64>> = meter_ds.iter().filter(|e| e.timbre != held_t).map(|e| vec![if e.triple { 1.0 } else { -1.0 }]).collect();
                let x_m_te: Vec<&ClipFeats> = meter_ds.iter().filter(|e| e.timbre == held_t).map(|e| &e.feats).collect();
                let y_m_te: Vec<bool> = meter_ds.iter().filter(|e| e.timbre == held_t).map(|e| e.triple).collect();
                let pr_m = eval_ridge(&x_m_tr, &y_m_tr, &x_m_te);
                m_true.extend(y_m_te);
                m_pred.extend(pr_m.into_iter().map(|v| v[0]));
            }
            let (m_acc, m_auc) = auroc_binary(&m_true, &m_pred);

            // 4C. 5-way Non-Speech Room Acoustics
            let x_r_tr: Vec<&ClipFeats> = room_ds.iter().filter(|e| !e.is_test).map(|e| &e.feats).collect();
            let y_r_tr: Vec<Vec<f64>> = room_ds.iter().filter(|e| !e.is_test).map(|e| {
                let mut oh = vec![0.0; 5];
                oh[e.cls] = 1.0;
                oh
            }).collect();
            let x_r_te: Vec<&ClipFeats> = room_ds.iter().filter(|e| e.is_test).map(|e| &e.feats).collect();
            let y_r_te: Vec<usize> = room_ds.iter().filter(|e| e.is_test).map(|e| e.cls).collect();
            let pr_r = eval_ridge(&x_r_tr, &y_r_tr, &x_r_te);
            let r_ok = y_r_te.iter().zip(&pr_r).filter(|&(&c, sc)| {
                sc.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 == c
            }).count();
            let r_acc = 100.0 * r_ok as f64 / y_r_te.len() as f64;

            let label = if is_loo_fuse {
                let d_base = match pool_idx { 0 => 3840, 1 | 2 => 11520, _ => 72 };
                format!("FuseLOO({d_base})")
            } else {
                let dim_disp = match pool_idx {
                    0 => REP_DIMS[r],
                    1 | 2 => 3 * REP_DIMS[r],
                    _ => if r == 8 { 72 } else { 24 },
                };
                format!("{}({})", REP_NAMES[r], dim_disp)
            };
            println!(
                "  {:<22} | R2={:+.2} {:4.2}st | {:5.1}%   | {:5.1}% ({:.3}) | {:5.1}% ({:.3}) | {:5.1}% ({:.3}) | R2={:+.2} {:4.1}b | {:5.1}% ({:.3}) | {:5.1}%",
                label,
                p_r2, p_mae, chr_acc, h_acc, h_auc, h2_acc, h2_auc, a_acc, a_auc, t_r2, t_mae, m_acc, m_auc, r_acc
            );
        }
        println!();
    }

    // =========================================================================
    // PART 2: PISIB b31ccab1 CROSSED-RATE TEMPO-INVARIANT METER GROUPING
    //   M1: 3-fold LOTO across all 3 rates {200, 250, 300 ms} + matched-600ms subset (2x300 vs 3x200)
    //   M2: Zero-shot held-out intermediate rate (train {200, 300 ms} -> test blind 250 ms + unseen timbre!)
    //   Evaluated with BOTH Linear Lag24 AND RBF Lag24, paired with Sol's interior-shuffled control!
    // =========================================================================
    println!("==============================================================================================================================");
    println!("PISIB b31ccab1 CROSSED-RATE TEMPO-INVARIANT METER GROUPING (Duple 2/4 vs Triple 3/4 across 200/250/300 ms; 2x300 vs 3x200 = 600ms matched!)");
    println!("==============================================================================================================================");
    for (p_idx, p_lbl) in [(3usize, "TRUE ORDER Lag24"), (4usize, "SHUFFLED CONTROL Lag24")] {
        println!("  --- {p_lbl} ---");
        println!(
            "  {:<22} | {:>15} | {:>17} | {:>15} | {:>17} | {:>17}",
            "Rep", "M1 Lin All(144)", "M1 Lin 600ms(48)", "M2 Lin 250ms(48)", "M1 RBF 600ms(48)", "M2 RBF 250ms(48)"
        );
        println!("  {}", "-".repeat(118));
        for r in 0..9 {
            // M1: 3-fold LOTO across all 3 rates
            let (mut y_all, mut p_lin_all, mut p_rbf_all) = (Vec::new(), Vec::new(), Vec::new());
            let (mut y_600, mut p_lin_600, mut p_rbf_600) = (Vec::new(), Vec::new(), Vec::new());
            for held_t in 0..3 {
                let x_tr: Vec<&[f32]> = meter_cross_ds.iter().filter(|e| e.timbre != held_t).map(|e| get_rep(&e.feats, p_idx, r)).collect();
                let y_tr: Vec<Vec<f64>> = meter_cross_ds.iter().filter(|e| e.timbre != held_t).map(|e| vec![if e.triple { 1.0 } else { -1.0 }]).collect();
                let te_items: Vec<&MeterCrossEx> = meter_cross_ds.iter().filter(|e| e.timbre == held_t).collect();
                let x_te: Vec<&[f32]> = te_items.iter().map(|e| get_rep(&e.feats, p_idx, r)).collect();
                let pr_l: Vec<f64> = fit_predict_dual_ridge(&x_tr, &y_tr, &x_te).into_iter().map(|v| v[0]).collect();
                let pr_r: Vec<f64> = fit_predict_rbf_ridge(&x_tr, &y_tr, &x_te).into_iter().map(|v| v[0]).collect();
                for ((ex, &sl), &sr) in te_items.iter().zip(&pr_l).zip(&pr_r) {
                    y_all.push(ex.triple);
                    p_lin_all.push(sl);
                    p_rbf_all.push(sr);
                    // Matched 600 ms accent-period subset: Duple@300ms (rate_idx==2, !triple) vs Triple@200ms (rate_idx==0, triple)!
                    if (ex.rate_idx == 2 && !ex.triple) || (ex.rate_idx == 0 && ex.triple) {
                        y_600.push(ex.triple);
                        p_lin_600.push(sl);
                        p_rbf_600.push(sr);
                    }
                }
            }
            let (a_all, auc_all) = auroc_binary(&y_all, &p_lin_all);
            let (a_600l, auc_600l) = auroc_binary(&y_600, &p_lin_600);
            let (a_600r, auc_600r) = auroc_binary(&y_600, &p_rbf_600);
            let _ = &p_rbf_all;

            // M2: Zero-shot held-out intermediate rate 250 ms (rate_idx == 1) + unseen timbre!
            let (mut y_250, mut p_lin_250, mut p_rbf_250) = (Vec::new(), Vec::new(), Vec::new());
            for held_t in 0..3 {
                let x_tr: Vec<&[f32]> = meter_cross_ds.iter().filter(|e| e.timbre != held_t && e.rate_idx != 1).map(|e| get_rep(&e.feats, p_idx, r)).collect();
                let y_tr: Vec<Vec<f64>> = meter_cross_ds.iter().filter(|e| e.timbre != held_t && e.rate_idx != 1).map(|e| vec![if e.triple { 1.0 } else { -1.0 }]).collect();
                let te_items: Vec<&MeterCrossEx> = meter_cross_ds.iter().filter(|e| e.timbre == held_t && e.rate_idx == 1).collect();
                let x_te: Vec<&[f32]> = te_items.iter().map(|e| get_rep(&e.feats, p_idx, r)).collect();
                let pr_l: Vec<f64> = fit_predict_dual_ridge(&x_tr, &y_tr, &x_te).into_iter().map(|v| v[0]).collect();
                let pr_r: Vec<f64> = fit_predict_rbf_ridge(&x_tr, &y_tr, &x_te).into_iter().map(|v| v[0]).collect();
                for ((ex, &sl), &sr) in te_items.iter().zip(&pr_l).zip(&pr_r) {
                    y_250.push(ex.triple);
                    p_lin_250.push(sl);
                    p_rbf_250.push(sr);
                }
            }
            let (a_250l, auc_250l) = auroc_binary(&y_250, &p_lin_250);
            let (a_250r, auc_250r) = auroc_binary(&y_250, &p_rbf_250);
            println!(
                "  {:<22} | {:5.1}% ({:.3})  | {:5.1}% ({:.3})    | {:5.1}% ({:.3})  | {:5.1}% ({:.3})    | {:5.1}% ({:.3})",
                REP_NAMES[r], a_all, auc_all, a_600l, auc_600l, a_250l, auc_250l, a_600r, auc_600r, a_250r, auc_250r
            );
        }
        println!();
    }

    println!("VOXTRAL_MUSIC_ACOUSTICS_OK");
    Ok(())
}
