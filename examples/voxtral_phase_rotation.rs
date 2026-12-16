//! Horizon `82065a08`: Matched-Spectrum Phase-Rotation & Motif-vs-Phase Quartet Probe
//! on Frozen Voxtral (`VoxtralMel + FastEncoder::load`, native 20 ms / 50 Hz encoder stride,
//! strictly encoder-only, zero sampled tokens).
//!
//! Directly implements Pisib (`aa3c8222`, `f6c16411`), Astra (`0449cb1f`, `2ad44e2e`, `bcb3f70f`,
//! `420a0708`, `df5d21f0`), and Sol (`b22de9ba`, `59dd2bde`)'s matched-spectrum phase-carryover suite:
//!
//! - Identical-pluck matched-spectrum motif pair (`0449cb1f`):
//!   Single 100 ms (`1600`-sample) windowed pluck copied at
//!   `A = [0, 150, 300, 600, 900, 1050] ms` vs `B = [0, 150, 450, 750, 900, 1050] ms`
//!   (reflections around 525 ms -> identical pairwise onset spacing multiset -> identical global
//!   pickup power spectrum and raw autocorrelation at all lags; identical first 300 ms and last 350 ms).
//! - Exp 1 (Single-copy 72-deg phase sweep, `bcb3f70f`):
//!   `100 ms` leading silence + single copy at `100 + d` ms (`d = 0, 60, 120, 180, 240, 300 ms`),
//!   joining byte-identical `2.40 s` continuous-phase tail at `1600 ms` (`80 x 20 ms`).
//!   Measures native 20 ms (`300 ms = 15 frames` exact, `100 ms = 5 frames` exact):
//!   (a) exact preprocessing boundary (`+0..+200 ms`) on `RawLogMel_20ms` & `Stem_20ms`,
//!   (b) full-D oscillatory 300 ms vs 100 ms vs DC power of `Delta_d(t) = h(A_d, t) - h(B_d, t)`
//!       strictly inside `+200..+2300 ms` (`7` exact 300 ms cycles = `105` native 20 ms frames),
//!   (c) fixed pickup-trained beat readout `r_d(t) = w . Delta_d(t)`: complex `(C_300(d), S_300(d))`
//!       phase rotation (`+72 deg/step` for a 300 ms clock vs 1D line for a monotone fade vs
//!       `-144 deg/step` for a 100 ms harmonic) + half-beat (`150 ms`) alternation check (`2ad44e2e`).
//! - Exp 2 (Three-copy fixed-final-1150ms Matched-Spectrum Quartets, `f6c16411`, `420a0708`, `df5d21f0`):
//!   Three copies at `[0, 1200 + d, 2850] ms`, joining byte-identical `2.40 s` tail at `4000 ms`
//!   (`200 x 20 ms`; last pluck always `3900..4000 ms`, final `1150 ms` bit-identical across all `d`).
//!   Tests:
//!   (a) Astra's two matched-spectrum quartets (`df5d21f0`, exact 171-spacing equality asserted!):
//!       Q1 = [A(37.5), A(412.5), B(37.5), B(412.5)] -> phases [45, 135, 225, 315 deg]
//!       Q2 = [B(187.5), B(262.5), A(187.5), A(262.5)] -> SAME phases [45, 135, 225, 315 deg], SWAPPED motif!
//!       Cross-quartet LOTO transfer (`Q1 -> Q2` & `Q2 -> Q1`): `~100%` = phase, `~0%` = last-motif carry!
//!   (b) Within-motif matched-spectrum controls (`420a0708`): `d = 0 vs 450 ms` (opposite phase) &
//!       `d = 75 vs 375 ms` (same phase despite 300 ms middle shift).
//!   (c) Per-200ms time-resolved decay curve (`+0..+2400 ms` in 12 slices) showing exactly when
//!       tail evidence decays.

use anyhow::{Context, Result, ensure};
use mary::{
    hear,
    model_collection::{open_model_collection, parse_collection_handle, snapshot_model_collection_for},
    models::voxtral::{
        VoxtralNvfp4,
        config::{DOWNSAMPLE, N_LEFT_PAD_TOKENS, delay_tokens},
        fast::{FastEncoder, LoadOptions, PromptLane, Weights},
        mel::VoxtralMel,
        pipeline::pad_audio,
    },
    persist::read_model_pile_snapshot_read_only,
};
use std::f64::consts::PI;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

const SR: usize = 16_000;
const FRAME_MS: usize = 20;
const FRAME_SMP: usize = 320; // 20 ms @ 16 kHz
const TAIL_LEN: usize = 38_400; // 2.40 s = 120 native 20 ms frames
const TARGET_RMS: f32 = 0.050;

const MOTIF_A_MS: [usize; 6] = [0, 150, 300, 600, 900, 1050];
const MOTIF_B_MS: [usize; 6] = [0, 150, 450, 750, 900, 1050];

const N_REPS: usize = 8;
const REP_NAMES: [&str; N_REPS] = [
    "PCM_20ms", "Mel_20ms", "Stem_20ms", "L04_20ms", "L08_20ms", "L16_20ms", "L24_20ms", "L32_20ms",
];
const REP_DIMS: [usize; N_REPS] = [1, 128, 1280, 1280, 1280, 1280, 1280, 1280];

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
}

fn midi_to_hz(midi: f32) -> f32 {
    440.0 * 2.0f32.powf((midi - 69.0) / 12.0)
}

fn normalize_rms(buf: &mut [f32], target: f32) {
    let rms = (buf.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / buf.len().max(1) as f64)
        .sqrt() as f32;
    if rms > 1e-8 {
        let sc = target / rms;
        for v in buf {
            *v = (*v * sc).clamp(-0.98, 0.98);
        }
    }
}

/// Synthesize one identical 100 ms (`1600`-sample) Hann-tapered pluck with fixed phases.
/// Convolving this single pluck with onset trains having identical pairwise spacing multisets
/// guarantees mathematically identical global pickup power spectra and autocorrelations (`0449cb1f`).
fn synth_single_pluck(timbre: usize, freq_hz: f32, rng: &mut Rng) -> Vec<f32> {
    let len = 1600usize; // 100 ms @ 16 kHz
    let mut phases = [0.0f32; 12];
    for p in &mut phases {
        *p = rng.range(0.0, 2.0 * std::f32::consts::PI);
    }
    let mut out = vec![0.0f32; len];
    for dt in 0..len {
        let sec = dt as f32 / SR as f32;
        let atk = (sec / 0.005).min(1.0);
        let dec = (-sec / 0.040).exp();
        let rel = if dt + 160 > len { (len - dt) as f32 / 160.0 } else { 1.0 };
        let mut s = 0.0f32;
        for h in 0..12 {
            let k = (h + 1) as f32;
            let fk = k * freq_hz;
            if fk >= 0.45 * SR as f32 {
                break;
            }
            let w = match timbre {
                0 => 1.0 / k.powf(0.85),
                1 => (if h >= 2 { 1.3 } else { 0.85 }) / k.powf(0.95),
                _ => (if h == 0 { 0.7 } else { 1.1 / k.powf(0.65) }) * (-0.5 * ((fk - 1600.0) / 900.0).powi(2)).exp().max(0.25),
            };
            s += w * (2.0 * std::f32::consts::PI * fk * sec + phases[h]).sin();
        }
        out[dt] = atk * dec * rel * s;
    }
    normalize_rms(&mut out, 0.14);
    out
}

fn render_onsets(pluck: &[f32], onsets_smp: &[usize], total_len: usize) -> Vec<f32> {
    let mut buf = vec![0.0f32; total_len];
    for &st in onsets_smp {
        let end = (st + pluck.len()).min(total_len);
        for i in st..end {
            buf[i] += pluck[i - st];
        }
    }
    buf
}

fn single_copy_onsets(is_b: bool, d_ms: usize) -> Vec<usize> {
    let base = if is_b { &MOTIF_B_MS } else { &MOTIF_A_MS };
    base.iter().map(|&m| (100 + d_ms + m) * 16).collect()
}

fn three_copy_onsets(is_b: bool, d_smp: usize) -> Vec<usize> {
    let base = if is_b { &MOTIF_B_MS } else { &MOTIF_A_MS };
    let starts = [0usize, 19_200 + d_smp, 45_600]; // 0 ms, 1200 + d ms, 2850 ms
    let mut out = Vec::with_capacity(18);
    for st in starts {
        for &m in base {
            out.push(st + m * 16);
        }
    }
    out.sort_unstable();
    out
}

fn sorted_pairwise_spacings(onsets: &[usize]) -> Vec<usize> {
    let mut diffs = Vec::new();
    for i in 0..onsets.len() {
        for j in i..onsets.len() {
            diffs.push(onsets[j] - onsets[i]);
        }
    }
    diffs.sort_unstable();
    diffs
}

fn verify_onset_geometry() -> Result<()> {
    // Verify Exp 1 single-copy A vs B pairwise spacings match at every offset
    for &d in &[0usize, 60, 120, 180, 240, 300] {
        let oa = single_copy_onsets(false, d);
        let ob = single_copy_onsets(true, d);
        ensure!(
            sorted_pairwise_spacings(&oa) == sorted_pairwise_spacings(&ob),
            "Exp 1 spacing mismatch at d={d}"
        );
        ensure!(*oa.last().unwrap() + 1600 <= 25_600, "Exp 1 clip overflow at d={d}");
    }
    // Verify Exp 2 Quartet 1 and Quartet 2 internal 171-spacing equality & 45/135/225/315 deg phases
    let q1 = [
        three_copy_onsets(false, 600),
        three_copy_onsets(false, 6600),
        three_copy_onsets(true, 600),
        three_copy_onsets(true, 6600),
    ];
    let q2 = [
        three_copy_onsets(true, 3000),
        three_copy_onsets(true, 4200),
        three_copy_onsets(false, 3000),
        three_copy_onsets(false, 4200),
    ];
    let s1 = sorted_pairwise_spacings(&q1[0]);
    ensure!(s1.len() == 171, "expected 171 pairs, got {}", s1.len());
    for (i, o) in q1.iter().enumerate() {
        ensure!(sorted_pairwise_spacings(o) == s1, "Q1 spacing mismatch at {i}");
        ensure!(*o.last().unwrap() + 1600 == 64_000, "Q1 final pluck must end at 4000 ms");
    }
    let s2 = sorted_pairwise_spacings(&q2[0]);
    for (i, o) in q2.iter().enumerate() {
        ensure!(sorted_pairwise_spacings(o) == s2, "Q2 spacing mismatch at {i}");
        ensure!(*o.last().unwrap() + 1600 == 64_000, "Q2 final pluck must end at 4000 ms");
    }
    // Verify exact 300 ms Fourier phases of Q1 & Q2 match [45, 135, 225, 315] deg
    let expect_deg = [45.0f64, 135.0, 225.0, 315.0];
    for (qname, q) in [("Q1", &q1), ("Q2", &q2)] {
        for (i, o) in q.iter().enumerate() {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for &smp in o {
                let t_ms = smp as f64 / 16.0;
                let ang = 2.0 * PI * t_ms / 300.0;
                re += ang.cos();
                im += ang.sin();
            }
            let mag = re.hypot(im);
            let mut deg = im.atan2(re).to_degrees();
            if deg < 0.0 { deg += 360.0; }
            let diff = ((deg - expect_deg[i] + 540.0) % 360.0) - 180.0;
            ensure!((mag - 2.0).abs() < 1e-9 && diff.abs() < 1e-6, "{qname}[{i}] mag={mag} deg={deg}");
        }
    }
    // Verify d=0 vs 450 and d=75 vs 375 matched-spectrum pairs
    for (d1, d2) in [(0usize, 7200usize), (1200, 6000)] {
        let s = sorted_pairwise_spacings(&three_copy_onsets(false, d1));
        for &is_b in &[false, true] {
            for &d in &[d1, d2] {
                ensure!(sorted_pairwise_spacings(&three_copy_onsets(is_b, d)) == s);
            }
        }
    }
    Ok(())
}

/// Synthesize continuous-phase 2.40 s ambiguous tail (4 x 600 ms bars: 200 ms bright + 400 ms warm,
/// zero amplitude envelope cue, smooth 10 ms fade-in at t=0).
fn synth_ambiguous_tail(timbre: usize, freq_hz: f32, rng: &mut Rng) -> Vec<f32> {
    let mut phases = [0.0f32; 14];
    for p in &mut phases {
        *p = rng.range(0.0, 2.0 * std::f32::consts::PI);
    }
    let mut wb = [0.0f32; 14];
    let mut ww = [0.0f32; 14];
    for h in 0..14 {
        let k = (h + 1) as f32;
        let fk = k * freq_hz;
        if fk >= 0.45 * SR as f32 {
            continue;
        }
        match timbre {
            0 => { wb[h] = 1.0 / k.powf(0.65); ww[h] = 1.0 / k.powf(2.15); }
            1 => {
                wb[h] = (if h >= 2 { 1.4 } else { 0.85 }) / k.powf(0.75);
                ww[h] = (if h >= 4 { 0.2 } else { 1.0 }) / k.powf(2.10);
            }
            _ => {
                let bb = (-0.5 * ((fk - 2300.0) / 700.0).powi(2)).exp();
                let bw = (-0.5 * ((fk - 550.0) / 260.0).powi(2)).exp();
                wb[h] = if h == 0 { 0.40 + 0.4 * bb } else { 0.10 / k + 1.1 * bb / k.powf(0.35) };
                ww[h] = if h == 0 { 0.90 + 0.4 * bw } else { 0.10 / k + 1.1 * bw / k.powf(0.35) };
            }
        }
    }
    let norm_w = |w: &mut [f32; 14]| {
        let s = w.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
        for v in w.iter_mut() { *v /= s; }
    };
    norm_w(&mut wb);
    norm_w(&mut ww);

    let bar_n = 9600usize; // 600 ms
    let bright_n = 3200usize; // 200 ms
    let xf = 192usize; // 12 ms
    let mut raw = vec![0.0f32; TAIL_LEN];
    for t in 0..TAIL_LEN {
        let sec = t as f32 / SR as f32;
        let in_bar = t % bar_n;
        let alpha = if in_bar < xf {
            0.5 - 0.5 * (std::f32::consts::PI * in_bar as f32 / xf as f32).cos()
        } else if in_bar < bright_n - xf {
            1.0
        } else if in_bar < bright_n {
            0.5 + 0.5 * (std::f32::consts::PI * (in_bar - (bright_n - xf)) as f32 / xf as f32).cos()
        } else {
            0.0
        };
        let mut s_b = 0.0f32;
        let mut s_w = 0.0f32;
        for h in 0..14 {
            if wb[h] == 0.0 && ww[h] == 0.0 { continue; }
            let fk = (h + 1) as f32 * freq_hz;
            let osc = (2.0 * std::f32::consts::PI * fk * sec + phases[h]).sin();
            s_b += wb[h] * osc;
            s_w += ww[h] * osc;
        }
        raw[t] = alpha.sqrt() * s_b + (1.0 - alpha).sqrt() * s_w;
    }
    for t in 0..160 {
        raw[t] *= t as f32 / 160.0;
    }
    normalize_rms(&mut raw, TARGET_RMS);
    raw
}

fn extract_20ms_tensor<B: burn::tensor::backend::Backend>(
    tensor: &burn::tensor::Tensor<B, 3>,
    start_20ms: usize,
    n_20ms: usize,
    dim: usize,
) -> Vec<f32> {
    tensor
        .clone()
        .narrow(1, start_20ms, n_20ms)
        .reshape([n_20ms, dim])
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap()
}

/// Extract all `N_REPS` native `20 ms` (50 Hz) frame matrices `[n_frames, dim]` for one clip.
fn extract_native_20ms(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
) -> [Vec<f32>; N_REPS] {
    let n_delay = delay_tokens(480);
    let n_frames = pcm.len() / FRAME_SMP;
    let padded = pad_audio(pcm, n_delay);
    let mel = mel_ex.forward(&padded, true, device);
    let [_, mel_bins, t_mel] = mel.dims();
    let stem = encoder.stem(mel.clone());
    let mut caches = encoder.new_caches();
    let (l32_t, taps) = encoder.forward_tapped(stem.clone(), &mut caches, &[4, 8, 16, 24]);

    let left_20ms = N_LEFT_PAD_TOKENS * DOWNSAMPLE; // 32 * 4 = 128 native 20 ms frames

    let mut pcm_rms = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let sl = &pcm[f * FRAME_SMP..(f + 1) * FRAME_SMP];
        let r = (sl.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / FRAME_SMP as f64).sqrt() as f32;
        pcm_rms.push(r);
    }

    // Mel is 10 ms stride -> 2x mean to 20 ms native stride
    let left_10ms = left_20ms * 2;
    let mel_n = n_frames.min(t_mel.saturating_sub(left_10ms) / 2);
    let mel_f = mel
        .swap_dims(1, 2)
        .narrow(1, left_10ms, mel_n * 2)
        .reshape([mel_n, 2, mel_bins])
        .mean_dim(1)
        .reshape([mel_n, mel_bins])
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap();

    let stem_f = extract_20ms_tensor(&stem, left_20ms, n_frames, 1280);
    let mut l04_f = Vec::new();
    let mut l08_f = Vec::new();
    let mut l16_f = Vec::new();
    let mut l24_f = Vec::new();
    for (layer, t) in taps {
        let v = extract_20ms_tensor(&t, left_20ms, n_frames, 1280);
        match layer {
            4 => l04_f = v,
            8 => l08_f = v,
            16 => l16_f = v,
            24 => l24_f = v,
            _ => {}
        }
    }
    let l32_f = extract_20ms_tensor(&l32_t, left_20ms, n_frames, 1280);
    [pcm_rms, mel_f, stem_f, l04_f, l08_f, l16_f, l24_f, l32_f]
}

fn mean_slice(frames: &[f32], dim: usize, f0: usize, f1: usize) -> Vec<f32> {
    let cnt = (f1 - f0).max(1) as f32;
    let mut out = vec![0.0f32; dim];
    for f in f0..f1 {
        let row = &frames[f * dim..(f + 1) * dim];
        for j in 0..dim { out[j] += row[j]; }
    }
    for j in 0..dim { out[j] /= cnt; }
    out
}

fn max_abs_diff_frame(a: &[f32], b: &[f32], dim: usize, f: usize) -> f64 {
    let ra = &a[f * dim..(f + 1) * dim];
    let rb = &b[f * dim..(f + 1) * dim];
    ra.iter().zip(rb.iter()).map(|(&x, &y)| (x as f64 - y as f64).abs()).fold(0.0, f64::max)
}

fn cos_dist_vec(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    if na > 1e-18 && nb > 1e-18 {
        (1.0 - (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)).max(0.0)
    } else {
        0.0
    }
}

/// Unsupervised full-D Fourier energy of `Delta(t) = a(t) - b(t)` over `f0..f1` (exact multiple of 15 frames = 300 ms):
/// returns `(dc_rms, f300_rms, f100_rms, ratio_300_over_dc)`.
fn full_d_fourier_powers(a: &[f32], b: &[f32], dim: usize, f0: usize, f1: usize) -> (f64, f64, f64, f64) {
    let n = f1 - f0;
    let mut dc = vec![0.0f64; dim];
    let mut re300 = vec![0.0f64; dim];
    let mut im300 = vec![0.0f64; dim];
    let mut re100 = vec![0.0f64; dim];
    let mut im100 = vec![0.0f64; dim];
    for i in 0..n {
        let f = f0 + i;
        let t_ms = (i * FRAME_MS) as f64;
        let ang300 = 2.0 * PI * t_ms / 300.0;
        let ang100 = 2.0 * PI * t_ms / 100.0;
        let (c3, s3) = (ang300.cos(), ang300.sin());
        let (c1, s1) = (ang100.cos(), ang100.sin());
        let ra = &a[f * dim..(f + 1) * dim];
        let rb = &b[f * dim..(f + 1) * dim];
        for j in 0..dim {
            let dv = ra[j] as f64 - rb[j] as f64;
            dc[j] += dv;
            re300[j] += dv * c3;
            im300[j] += dv * s3;
            re100[j] += dv * c1;
            im100[j] += dv * s1;
        }
    }
    let nf = n as f64;
    let mut e_dc = 0.0;
    let mut e_300 = 0.0;
    let mut e_100 = 0.0;
    for j in 0..dim {
        let m = dc[j] / nf;
        e_dc += m * m;
        // 2/N normalization for single-sided harmonic amplitude
        let r3 = 2.0 * re300[j] / nf;
        let i3 = 2.0 * im300[j] / nf;
        e_300 += 0.5 * (r3 * r3 + i3 * i3);
        let r1 = 2.0 * re100[j] / nf;
        let i1 = 2.0 * im100[j] / nf;
        e_100 += 0.5 * (r1 * r1 + i1 * i1);
    }
    let dc_rms = e_dc.sqrt();
    let f300_rms = e_300.sqrt();
    let f100_rms = e_100.sqrt();
    let ratio = if dc_rms > 1e-12 { f300_rms / dc_rms } else { 0.0 };
    (dc_rms, f300_rms, f100_rms, ratio)
}

/// Compute complex Fourier vector `(C_300, S_300)` and `(C_100, S_100)` of a fixed-direction
/// scalar readout `r(t) = w . (a(t) - b(t))` over `f0..f1` (using exact `t_ms` relative to tail join!),
/// plus Astra's (`2ad44e2e`) consecutive half-beat (150 ms) alternation fraction!
fn scalar_fourier_and_alt(
    a: &[f32],
    b: &[f32],
    w: &[f64],
    dim: usize,
    tail_join_f: usize,
    f0: usize,
    f1: usize,
) -> (f64, f64, f64, f64, f64) {
    let n = f1 - f0;
    let mut r = Vec::with_capacity(n);
    let mut c300 = 0.0;
    let mut s300 = 0.0;
    let mut c100 = 0.0;
    let mut s100 = 0.0;
    for f in f0..f1 {
        let t_ms = ((f - tail_join_f) * FRAME_MS) as f64;
        let ra = &a[f * dim..(f + 1) * dim];
        let rb = &b[f * dim..(f + 1) * dim];
        let mut dot = 0.0;
        for j in 0..dim {
            dot += w[j] * (ra[j] as f64 - rb[j] as f64);
        }
        r.push(dot);
        let a3 = 2.0 * PI * t_ms / 300.0;
        let a1 = 2.0 * PI * t_ms / 100.0;
        c300 += dot * a3.cos();
        s300 += dot * a3.sin();
        c100 += dot * a1.cos();
        s100 += dot * a1.sin();
    }
    let nf = n as f64;
    c300 = 2.0 * c300 / nf;
    s300 = 2.0 * s300 / nf;
    c100 = 2.0 * c100 / nf;
    s100 = 2.0 * s100 / nf;
    // Consecutive 150 ms half-beat block means (each 150 ms = 7.5 frames -> use exact 7/8 alternating or
    // 14 consecutive 150 ms windows across 2100 ms: [0..7.5], [7.5..15], ...)
    let mut half_means = Vec::with_capacity(14);
    for k in 0..14 {
        let s_idx = (k * 15) / 2;
        let e_idx = (((k + 1) * 15) / 2).min(n);
        let m = r[s_idx..e_idx].iter().sum::<f64>() / (e_idx - s_idx).max(1) as f64;
        half_means.push(m);
    }
    let mut alt_hits = 0usize;
    let mut alt_tot = 0usize;
    for k in 1..half_means.len() - 1 {
        let d_prev = half_means[k] - half_means[k - 1];
        let d_next = half_means[k + 1] - half_means[k];
        if d_prev.abs() > 1e-12 && d_next.abs() > 1e-12 {
            alt_tot += 1;
            if d_prev * d_next < 0.0 {
                alt_hits += 1;
            }
        }
    }
    let alt_frac = if alt_tot > 0 { alt_hits as f64 / alt_tot as f64 } else { 0.0 };
    (c300, s300, c100, s100, alt_frac)
}

fn fit_predict_dual_ridge(x_tr: &[&[f32]], y_tr: &[bool], x_te: &[&[f32]]) -> Vec<f64> {
    let n = x_tr.len();
    let d = x_tr[0].len();
    let mut mu = vec![0.0f64; d];
    for x in x_tr {
        for j in 0..d { mu[j] += x[j] as f64; }
    }
    for j in 0..d { mu[j] /= n as f64; }
    let mut xc_tr = vec![0.0f64; n * d];
    for (i, x) in x_tr.iter().enumerate() {
        let mut norm = 0.0;
        for j in 0..d {
            let v = x[j] as f64 - mu[j];
            xc_tr[i * d + j] = v;
            norm += v * v;
        }
        let sc = norm.sqrt().max(1e-8);
        for j in 0..d { xc_tr[i * d + j] /= sc; }
    }
    let mut kmat = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            for f in 0..d { s += xc_tr[i * d + f] * xc_tr[j * d + f]; }
            kmat[i * n + j] = s;
            kmat[j * n + i] = s;
        }
        kmat[i * n + i] += 1.0;
    }
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = kmat[i * n + j];
            for k in 0..j { s -= l[i * n + k] * l[j * n + k]; }
            l[i * n + j] = if i == j { s.max(1e-12).sqrt() } else { s / l[j * n + j] };
        }
    }
    let yv: Vec<f64> = y_tr.iter().map(|&b| if b { 1.0 } else { -1.0 }).collect();
    let mut z = vec![0.0f64; n];
    for i in 0..n {
        let mut s = yv[i];
        for k in 0..i { s -= l[i * n + k] * z[k]; }
        z[i] = s / l[i * n + i];
    }
    let mut alpha = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = z[i];
        for k in (i + 1)..n { s -= l[k * n + i] * alpha[k]; }
        alpha[i] = s / l[i * n + i];
    }
    let mut w = vec![0.0f64; d];
    for i in 0..n {
        for f in 0..d { w[f] += alpha[i] * xc_tr[i * d + f]; }
    }
    x_te.iter().map(|x| {
        let mut norm = 0.0;
        let mut dot = 0.0;
        for j in 0..d {
            let v = x[j] as f64 - mu[j];
            norm += v * v;
            dot += v * w[j];
        }
        if norm > 1e-16 { dot / norm.sqrt() } else { 0.0 }
    }).collect()
}

/// Tie-safe accuracy and AUC (ties checked BEFORE `>` so exact-zero controls always yield 0.500!).
fn acc_auc(y: &[bool], scores: &[f64]) -> (f64, f64) {
    let mut acc_sum = 0.0;
    for (&yt, &s) in y.iter().zip(scores.iter()) {
        if s.abs() < 1e-12 {
            acc_sum += 0.5;
        } else if (s > 0.0) == yt {
            acc_sum += 1.0;
        }
    }
    let acc = acc_sum / y.len().max(1) as f64;
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for (&yt, &s) in y.iter().zip(scores.iter()) {
        if yt { pos.push(s); } else { neg.push(s); }
    }
    let mut wins = 0.0;
    for &p in &pos {
        for &n in &neg {
            if (p - n).abs() < 1e-12 {
                wins += 0.5;
            } else if p > n {
                wins += 1.0;
            }
        }
    }
    let auc = if !pos.is_empty() && !neg.is_empty() {
        wins / (pos.len() as f64 * neg.len() as f64)
    } else {
        0.5
    };
    (acc, auc)
}

/// Compute a clip's 300 ms complex Fourier feature vector `[Re_300, Im_300]` across `f0..f1` (len `2 * dim`).
fn clip_fourier_feat(frames: &[f32], dim: usize, tail_join_f: usize, f0: usize, f1: usize) -> Vec<f32> {
    let n = (f1 - f0) as f64;
    let mut re = vec![0.0f64; dim];
    let mut im = vec![0.0f64; dim];
    for f in f0..f1 {
        let t_ms = ((f - tail_join_f) * FRAME_MS) as f64;
        let ang = 2.0 * PI * t_ms / 300.0;
        let (c, s) = (ang.cos(), ang.sin());
        let row = &frames[f * dim..(f + 1) * dim];
        for j in 0..dim {
            let v = row[j] as f64;
            re[j] += v * c;
            im[j] += v * s;
        }
    }
    let mut out = Vec::with_capacity(2 * dim);
    for j in 0..dim { out.push((2.0 * re[j] / n) as f32); }
    for j in 0..dim { out.push((2.0 * im[j] / n) as f32); }
    out
}

fn eval_loto_pairs(
    tr_items: &[(usize, Vec<f32>, bool)],
    te_items: &[(usize, Vec<f32>, bool)],
) -> (f64, f64) {
    let mut y_all = Vec::new();
    let mut s_all = Vec::new();
    for hold_t in 0..3 {
        let tr: Vec<&(usize, Vec<f32>, bool)> = tr_items.iter().filter(|x| x.0 != hold_t).collect();
        let te: Vec<&(usize, Vec<f32>, bool)> = te_items.iter().filter(|x| x.0 == hold_t).collect();
        let x_tr: Vec<&[f32]> = tr.iter().map(|x| x.1.as_slice()).collect();
        let y_tr: Vec<bool> = tr.iter().map(|x| x.2).collect();
        let x_te: Vec<&[f32]> = te.iter().map(|x| x.1.as_slice()).collect();
        let preds = fit_predict_dual_ridge(&x_tr, &y_tr, &x_te);
        for (item, s) in te.iter().zip(preds.into_iter()) {
            y_all.push(item.2);
            s_all.push(s);
        }
    }
    acc_auc(&y_all, &s_all)
}

fn main() -> Result<()> {
    verify_onset_geometry()?;
    println!("ONSET_GEOMETRY_VERIFIED (171-pair spectrum equality + 45/135/225/315 deg exact)");

    let pile = PathBuf::from(std::env::var("MARY_PILE").context("MARY_PILE required")?);
    let col_h = parse_collection_handle(
        &std::env::var("MARY_MODEL_COLLECTION").context("MARY_MODEL_COLLECTION required")?,
    )?;

    let device = mary::nn::backend::hear::Device::default();
    let _cuda_warmup = burn::tensor::Tensor::<hear::Backend, 1>::zeros([1], &device);
    let t0 = Instant::now();
    let store = read_model_pile_snapshot_read_only(&pile)?;
    let col = open_model_collection(&store, col_h)?;
    let snap = snapshot_model_collection_for(&store, col)?;
    let model_nvfp4 = VoxtralNvfp4::from_snapshot(&snap)?;
    let stored = model_nvfp4.nvfp4_count();
    let loader = model_nvfp4.into_loader();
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
    println!("VOXTRAL_ENCODER_LOADED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    // 3 timbres x 4 distinct pitches = 12 matched ensembles (240 total encoder clips, ~90 s on GB10!)
    let midi_pool = [50.0f32, 53.0, 57.0, 60.0];
    let n_ens = 3 * midi_pool.len();

    // =========================================================================
    // EXPERIMENT 1: Single-copy 72-deg Phase Sweep (join @ 1600 ms = frame 80)
    // =========================================================================
    let exp1_ds = [0usize, 60, 120, 180, 240, 300];
    let exp1_join_f = 80usize; // 1600 ms
    let exp1_f0 = 90usize;     // +200 ms past join
    let exp1_f1 = 195usize;    // +2300 ms past join = 105 frames = 7 exact 300 ms cycles

    // Pickup beat-difference unit direction `w` per layer: mean(h_pickup(A_0) - h_pickup(B_0)) over
    // frames 15..50 (300..1000 ms, where A has 300/600 ms on-beats and B has 450/750 ms off-beats!),
    // computed strictly inside the pickup before any tail frame!
    let mut pickup_w_acc: Vec<Vec<f64>> = REP_DIMS.iter().map(|&d| vec![0.0f64; d]).collect();

    // Boundary check at tail +0, +20, +40, +60, +80, +100, +160, +200 ms (Exp 1 d=0)
    let bound_offsets_f = [0usize, 1, 2, 3, 4, 5, 8, 10];
    let mut bound_max = [[0.0f64; 8]; N_REPS];

    // Store raw paired Exp 1 reps for all (ens, d_idx): A and B
    let mut exp1_a: Vec<Vec<[Vec<f32>; N_REPS]>> = Vec::with_capacity(n_ens);
    let mut exp1_b: Vec<Vec<[Vec<f32>; N_REPS]>> = Vec::with_capacity(n_ens);

    // Exp 2: Three-copy fixed-final-1150ms Quartets & Matched Controls (join @ 4000 ms = frame 200)
    let exp2_join_f = 200usize; // 4000 ms
    let exp2_f0 = 210usize;     // +200 ms past join
    let exp2_f1 = 315usize;     // +2300 ms past join = 105 frames = 7 exact 300 ms cycles
    // Q1 items: 4 per ens -> [A37.5 (ph0), A412.5 (ph0), B37.5 (ph1), B412.5 (ph1)]
    // Q2 items: 4 per ens -> [B187.5 (ph0), B262.5 (ph0), A187.5 (ph1), A262.5 (ph1)]
    // Note: ph0 = {45°, 135°} (positive sin), ph1 = {225°, 315°} (negative sin)!
    // Motif is REVERSED between Q1 (A=ph0, B=ph1) and Q2 (B=ph0, A=ph1)!
    let mut q1_early: Vec<Vec<(usize, Vec<f32>, bool)>> = (0..N_REPS).map(|_| Vec::new()).collect();
    let mut q1_late: Vec<Vec<(usize, Vec<f32>, bool)>> = (0..N_REPS).map(|_| Vec::new()).collect();
    let mut q1_f300: Vec<Vec<(usize, Vec<f32>, bool)>> = (0..N_REPS).map(|_| Vec::new()).collect();
    let mut q2_early: Vec<Vec<(usize, Vec<f32>, bool)>> = (0..N_REPS).map(|_| Vec::new()).collect();
    let mut q2_late: Vec<Vec<(usize, Vec<f32>, bool)>> = (0..N_REPS).map(|_| Vec::new()).collect();
    let mut q2_f300: Vec<Vec<(usize, Vec<f32>, bool)>> = (0..N_REPS).map(|_| Vec::new()).collect();

    // Exp 2b: within-motif matched pairs (d=0 vs 450 opposite phase; d=75 vs 375 same phase)
    let mut pair_0_450: Vec<Vec<(usize, Vec<f32>, bool)>> = (0..N_REPS).map(|_| Vec::new()).collect();
    let mut pair_75_375: Vec<Vec<(usize, Vec<f32>, bool)>> = (0..N_REPS).map(|_| Vec::new()).collect();
    // Exp 2c: per-200ms (10-frame) decay slices across +0..+2400 ms (12 slices) on Q1 A(37.5) vs B(37.5)
    let mut slice_ab: Vec<Vec<Vec<(usize, Vec<f32>, bool)>>> =
        (0..N_REPS).map(|_| (0..12).map(|_| Vec::new()).collect()).collect();
    let mut slice_cos = [[0.0f64; 12]; N_REPS];
    // Exp 2d: Quartet 1 & 2 raw A-B traces for fixed-readout (C_300, S_300) at d=37.5, 412.5, 187.5, 262.5
    let mut q_ab_traces: Vec<Vec<([Vec<f32>; N_REPS], [Vec<f32>; N_REPS])>> = (0..4).map(|_| Vec::new()).collect();

    for timbre in 0..3 {
        for (p_idx, &midi) in midi_pool.iter().enumerate() {
            let hz = midi_to_hz(midi);
            let seed = 20261216_1540u64 ^ ((timbre as u64) << 16) ^ ((p_idx as u64) << 4);
            let mut rng = Rng::new(seed);
            let pluck = synth_single_pluck(timbre, hz, &mut rng);
            let tail = synth_ambiguous_tail(timbre, hz, &mut rng);

            let concat = |pick: &[f32]| -> Vec<f32> {
                let mut v = Vec::with_capacity(pick.len() + TAIL_LEN);
                v.extend_from_slice(pick);
                v.extend_from_slice(&tail);
                v
            };

            // Exp 1: 6 offsets x 2 motifs = 12 clips
            let mut row_a = Vec::with_capacity(6);
            let mut row_b = Vec::with_capacity(6);
            for (di, &d_ms) in exp1_ds.iter().enumerate() {
                let pa = render_onsets(&pluck, &single_copy_onsets(false, d_ms), 25_600);
                let pb = render_onsets(&pluck, &single_copy_onsets(true, d_ms), 25_600);
                let ca = concat(&pa);
                let cb = concat(&pb);
                ensure!(ca[25_600..] == cb[25_600..], "Exp 1 tail not byte-identical");
                let ra = extract_native_20ms(&mel_ex, &encoder, &device, &ca);
                let rb = extract_native_20ms(&mel_ex, &encoder, &device, &cb);
                if di == 0 {
                    for r in 0..N_REPS {
                        for (bi, &off) in bound_offsets_f.iter().enumerate() {
                            let md = max_abs_diff_frame(&ra[r], &rb[r], REP_DIMS[r], exp1_join_f + off);
                            bound_max[r][bi] = bound_max[r][bi].max(md);
                        }
                        // Pickup beat-contrast readout direction w: cos(2*pi*t/300)-weighted (A-B) during 300..1000 ms
                        let dim = REP_DIMS[r];
                        for f in 15..50 {
                            let t_ms = (f * FRAME_MS) as f64;
                            let wt = (2.0 * PI * (t_ms - 100.0) / 300.0).cos();
                            let sa = &ra[r][f * dim..(f + 1) * dim];
                            let sb = &rb[r][f * dim..(f + 1) * dim];
                            for j in 0..dim {
                                pickup_w_acc[r][j] += wt * (sa[j] as f64 - sb[j] as f64);
                            }
                        }
                    }
                }
                row_a.push(ra);
                row_b.push(rb);
            }
            exp1_a.push(row_a);
            exp1_b.push(row_b);

            // Exp 2: Q1 (4 clips) + Q2 (4 clips) + matched pairs (A0, A450, A75, A375 = 4 clips) = 12 clips
            let mut run3 = |is_b: bool, d_smp: usize| -> Result<[Vec<f32>; N_REPS]> {
                let p = render_onsets(&pluck, &three_copy_onsets(is_b, d_smp), 64_000);
                let c = concat(&p);
                Ok(extract_native_20ms(&mel_ex, &encoder, &device, &c))
            };
            let a37 = run3(false, 600)?;
            let a412 = run3(false, 6600)?;
            let b37 = run3(true, 600)?;
            let b412 = run3(true, 6600)?;

            let b187 = run3(true, 3000)?;
            let b262 = run3(true, 4200)?;
            let a187 = run3(false, 3000)?;
            let a262 = run3(false, 4200)?;

            let a0 = run3(false, 0)?;
            let a450 = run3(false, 7200)?;
            let a75 = run3(false, 1200)?;
            let a375 = run3(false, 6000)?;

            for r in 0..N_REPS {
                let dim = REP_DIMS[r];
                // Q1: phase_neg = false for 45/135 (A37, A412), true for 225/315 (B37, B412)
                for (rep, ph_neg) in [(&a37[r], false), (&a412[r], false), (&b37[r], true), (&b412[r], true)] {
                    q1_early[r].push((timbre, mean_slice(rep, dim, exp2_join_f + 10, exp2_join_f + 40), ph_neg));
                    q1_late[r].push((timbre, mean_slice(rep, dim, exp2_join_f + 40, exp2_join_f + 115), ph_neg));
                    q1_f300[r].push((timbre, clip_fourier_feat(rep, dim, exp2_join_f, exp2_f0, exp2_f1), ph_neg));
                }
                // Q2: phase_neg = false for 45/135 (B187, B262), true for 225/315 (A187, A262) — MOTIF SWAPPED!
                for (rep, ph_neg) in [(&b187[r], false), (&b262[r], false), (&a187[r], true), (&a262[r], true)] {
                    q2_early[r].push((timbre, mean_slice(rep, dim, exp2_join_f + 10, exp2_join_f + 40), ph_neg));
                    q2_late[r].push((timbre, mean_slice(rep, dim, exp2_join_f + 40, exp2_join_f + 115), ph_neg));
                    q2_f300[r].push((timbre, clip_fourier_feat(rep, dim, exp2_join_f, exp2_f0, exp2_f1), ph_neg));
                }
                // Within-motif controls (strictly motif A, final 1150 ms bit-identical!)
                pair_0_450[r].push((timbre, mean_slice(&a0[r], dim, exp2_join_f + 10, exp2_join_f + 40), false));
                pair_0_450[r].push((timbre, mean_slice(&a450[r], dim, exp2_join_f + 10, exp2_join_f + 40), true));
                pair_75_375[r].push((timbre, mean_slice(&a75[r], dim, exp2_join_f + 10, exp2_join_f + 40), false));
                pair_75_375[r].push((timbre, mean_slice(&a375[r], dim, exp2_join_f + 10, exp2_join_f + 40), true));

                // 12 per-200ms slices on A(37.5) vs B(37.5)
                for s_i in 0..12 {
                    let sf0 = exp2_join_f + s_i * 10;
                    let sf1 = sf0 + 10;
                    let ma = mean_slice(&a37[r], dim, sf0, sf1);
                    let mb = mean_slice(&b37[r], dim, sf0, sf1);
                    slice_cos[r][s_i] += cos_dist_vec(&ma, &mb) / n_ens as f64;
                    slice_ab[r][s_i].push((timbre, ma, false));
                    slice_ab[r][s_i].push((timbre, mb, true));
                }
            }
            q_ab_traces[0].push((a37, b37));
            q_ab_traces[1].push((a412, b412));
            q_ab_traces[2].push((a187, b187));
            q_ab_traces[3].push((a262, b262));
        }
    }

    // Normalize pickup_w_acc unit vectors
    for r in 0..N_REPS {
        let norm = pickup_w_acc[r].iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
        for v in &mut pickup_w_acc[r] { *v /= norm; }
    }

    println!("\n==========================================================================================================");
    println!("PART 0: NATIVE 20ms PREPROCESSING BOUNDARY HYGIENE (Max |A - B| after seam @ t=0 ms, Exp 1 d=0)");
    println!("==========================================================================================================");
    println!("  {:<10} | {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}", "Rep", "+0ms", "+20ms", "+40ms", "+60ms", "+80ms", "+100ms", "+160ms", "+200ms");
    for r in 0..N_REPS {
        println!(
            "  {:<10} | {:8.1e} {:8.1e} {:8.1e} {:8.1e} {:8.1e} {:8.1e} {:8.1e} {:8.1e}",
            REP_NAMES[r],
            bound_max[r][0], bound_max[r][1], bound_max[r][2], bound_max[r][3],
            bound_max[r][4], bound_max[r][5], bound_max[r][6], bound_max[r][7]
        );
    }

    println!("\n==========================================================================================================");
    println!("PART 1: EXP 1 SINGLE-COPY 72-DEG PHASE SWEEP (Native 20ms, +200..+2300ms = 7 x 300ms cycles)");
    println!("==========================================================================================================");
    println!("  (a) Unsupervised Full-D Fourier Spectrum of Delta(t) = h(A_0,t)-h(B_0,t): DC vs 300ms vs 100ms");
    println!("  {:<10} | {:>10} {:>10} {:>10} {:>10} | {:>10}", "Rep", "DC_rms", "F300_rms", "F100_rms", "F300/DC", "HalfBtAlt");
    for r in 0..N_REPS {
        let mut s_dc = 0.0;
        let mut s_300 = 0.0;
        let mut s_100 = 0.0;
        let mut s_rat = 0.0;
        let mut s_alt = 0.0;
        for e in 0..n_ens {
            let (dc, f3, f1, rat) = full_d_fourier_powers(&exp1_a[e][0][r], &exp1_b[e][0][r], REP_DIMS[r], exp1_f0, exp1_f1);
            let (_, _, _, _, alt) = scalar_fourier_and_alt(&exp1_a[e][0][r], &exp1_b[e][0][r], &pickup_w_acc[r], REP_DIMS[r], exp1_join_f, exp1_f0, exp1_f1);
            s_dc += dc; s_300 += f3; s_100 += f1; s_rat += rat; s_alt += alt;
        }
        let nf = n_ens as f64;
        println!(
            "  {:<10} | {:10.3e} {:10.3e} {:10.3e} {:10.4} | {:9.1}%",
            REP_NAMES[r], s_dc / nf, s_300 / nf, s_100 / nf, s_rat / nf, 100.0 * s_alt / nf
        );
    }

    println!("\n  (b) Fixed Pickup-Trained Beat Readout Complex Vector (C_300, S_300) Rotation Across d=0..300ms");
    println!("      (Expected for a true 300ms clock: angle advances +72 deg/step, returns to 0 deg @ 300ms)");
    for &r in &[2usize, 3, 4, 5, 6, 7] {
        println!("\n  --- {} ---", REP_NAMES[r]);
        let mut prev_deg: Option<f64> = None;
        for (di, &d_ms) in exp1_ds.iter().enumerate() {
            let mut c3 = 0.0;
            let mut s3 = 0.0;
            let mut c1 = 0.0;
            let mut s1 = 0.0;
            for e in 0..n_ens {
                let (a, b, c, d, _) = scalar_fourier_and_alt(
                    &exp1_a[e][di][r], &exp1_b[e][di][r], &pickup_w_acc[r], REP_DIMS[r], exp1_join_f, exp1_f0, exp1_f1,
                );
                c3 += a; s3 += b; c1 += c; s1 += d;
            }
            c3 /= n_ens as f64; s3 /= n_ens as f64;
            c1 /= n_ens as f64; s1 /= n_ens as f64;
            let mag3 = c3.hypot(s3);
            let mag1 = c1.hypot(s1);
            let mut deg3 = s3.atan2(c3).to_degrees();
            if deg3 < 0.0 { deg3 += 360.0; }
            let step_str = if let Some(p) = prev_deg {
                let mut diff = deg3 - p;
                while diff <= -180.0 { diff += 360.0; }
                while diff > 180.0 { diff -= 360.0; }
                format!("{:+6.1} deg", diff)
            } else {
                "    --    ".to_string()
            };
            prev_deg = Some(deg3);
            println!(
                "    d={:3}ms | C300={:+.3e} S300={:+.3e} |mag300|={:.3e} ang={:5.1} deg (step={}) | |mag100|={:.3e}",
                d_ms, c3, s3, mag3, deg3, step_str, mag1
            );
        }
    }

    println!("\n==========================================================================================================");
    println!("PART 2: EXP 2 THREE-COPY MATCHED-SPECTRUM QUARTETS (Motif vs Phase Separation, fixed last 1150ms)");
    println!("==========================================================================================================");
    println!("  (Cross-quartet Q1->Q2 & Q2->Q1 phase accuracy: ~100% = phase, ~0% = last-motif carry, ~50% = neither)");
    println!(
        "  {:<10} | {:<13} {:<13} {:<13} {:<13} | {:<13} {:<13} | {:<13} {:<13}",
        "Rep", "Q1->Q1(E)", "Q1->Q2(E)", "Q2->Q1(E)", "Q1->Q2(F300)", "Q1->Q1(L)", "Q1->Q2(L)", "A0v450(E)", "A75v375(E)"
    );
    for r in 0..N_REPS {
        let (q11e, u11e) = eval_loto_pairs(&q1_early[r], &q1_early[r]);
        let (q12e, u12e) = eval_loto_pairs(&q1_early[r], &q2_early[r]);
        let (q21e, u21e) = eval_loto_pairs(&q2_early[r], &q1_early[r]);
        let (q12f, u12f) = eval_loto_pairs(&q1_f300[r], &q2_f300[r]);
        let (q11l, u11l) = eval_loto_pairs(&q1_late[r], &q1_late[r]);
        let (q12l, u12l) = eval_loto_pairs(&q1_late[r], &q2_late[r]);
        let (p0, up0) = eval_loto_pairs(&pair_0_450[r], &pair_0_450[r]);
        let (p75, up75) = eval_loto_pairs(&pair_75_375[r], &pair_75_375[r]);
        println!(
            "  {:<10} | {:4.1}%({:.2})   {:4.1}%({:.2})   {:4.1}%({:.2})   {:4.1}%({:.2})   | {:4.1}%({:.2})   {:4.1}%({:.2})   | {:4.1}%({:.2})   {:4.1}%({:.2})",
            REP_NAMES[r],
            q11e * 100.0, u11e, q12e * 100.0, u12e, q21e * 100.0, u21e, q12f * 100.0, u12f,
            q11l * 100.0, u11l, q12l * 100.0, u12l,
            p0 * 100.0, up0, p75 * 100.0, up75,
        );
    }

    println!("\n  --- Exp 2d: Quartet 1 & 2 Fixed-Readout Complex (C_300, S_300) of (A_d - B_d) on Tail (+200..+2300ms) ---");
    println!("      (Expected for phase carry: d=37.5 & 412.5 are +90 deg apart; d=187.5 & 262.5 reverse them by 180 deg)");
    for &r in &[4usize, 5, 6, 7] {
        let mut parts = Vec::new();
        for (qi, dlabel) in [(0, "37.5"), (1, "412.5"), (2, "187.5"), (3, "262.5")] {
            let mut c3 = 0.0;
            let mut s3 = 0.0;
            for (ra, rb) in &q_ab_traces[qi] {
                let (c, s, _, _, _) = scalar_fourier_and_alt(&ra[r], &rb[r], &pickup_w_acc[r], REP_DIMS[r], exp2_join_f, exp2_f0, exp2_f1);
                c3 += c; s3 += s;
            }
            c3 /= n_ens as f64; s3 /= n_ens as f64;
            let mut deg = s3.atan2(c3).to_degrees();
            if deg < 0.0 { deg += 360.0; }
            parts.push(format!("d={dlabel}:|{:.2e}|@{:5.1}deg", c3.hypot(s3), deg));
        }
        println!("  {:<10} | {}", REP_NAMES[r], parts.join(" | "));
    }

    println!("\n==========================================================================================================");
    println!("PART 3: TIME-RESOLVED DECAY CURVE PER 200ms SLICE (+0..+2400ms, Q1 A(37.5) vs B(37.5), LOTO Acc / CosDist)");
    println!("==========================================================================================================");
    println!(
        "  {:<10} | {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "Rep", "+0.0s", "+0.2s", "+0.4s", "+0.6s", "+0.8s", "+1.0s", "+1.2s", "+1.4s", "+1.6s", "+1.8s", "+2.0s", "+2.2s"
    );
    for r in 0..N_REPS {
        let mut accs = Vec::with_capacity(12);
        let mut coss = Vec::with_capacity(12);
        for s_i in 0..12 {
            let (acc, _) = eval_loto_pairs(&slice_ab[r][s_i], &slice_ab[r][s_i]);
            accs.push(format!("{:6.1}%", acc * 100.0));
            coss.push(format!("{:7.1e}", slice_cos[r][s_i]));
        }
        println!("  {:<10} | {}", REP_NAMES[r], accs.join(" "));
        println!("  {:<10} | {}", "  cos_dist", coss.join(" "));
    }

    println!("\nVOXTRAL_PHASE_ROTATION_OK");
    let _ = std::io::stdout().flush();
    Ok(())
}
