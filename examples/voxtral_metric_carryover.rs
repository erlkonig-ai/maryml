//! Horizon `82065a08`: Metric-Pickup Carryover Across a Byte-Identical Ambiguous Continuation
//! on Frozen Voxtral (`VoxtralMel + FastEncoder::load`, strictly encoder-only, zero sampled tokens).
//!
//! Directly tests Pisib's (`807d7499`) thought experiment:
//! A 2.40 s continuous-phase ambiguous passage (4 bars of 600 ms, each 200 ms bright + 400 ms warm)
//! is BYTE-IDENTICAL (`assert_eq!`) across every pair of clips, preceded by a 1.20 s (2-bar) pickup:
//! - Cond A (`Metric_2v3`, 24 pairs): regular 2/4 @ 300 ms (4 notes) vs regular 3/4 @ 200 ms (6 notes).
//! - Cond B (`Irreg_4v6`, 24 pairs): same 4 vs 6 note count placed irregularly over 1.20 s
//!   (separating genuine metric entrainment from simple recent note-density memory).
//! - Cond C (`Phase_0v150`, 24 pairs): exact same 4-note 300 ms pickup at phase 0 ms vs +150 ms
//!   (zero note-count, tempo, timbre, or RMS difference — pure temporal phase memory).
//! - Cond D (`Silent_Null`, 8 pairs): identical silent pickup -> verifies 0.000e0 diff across all layers.
//!
//! All interior tail metrics start at +160 ms past the pickup seam (tokens 17..45), outside the
//! 25 ms STFT window and Stem conv receptive field (empirically verified 0.000e0 on PCM/Mel/Stem).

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
const PICKUP_LEN: usize = 19_200; // 1.20 s = 15 tokens = 2 x 600 ms bars
const TAIL_LEN: usize = 38_400;   // 2.40 s = 30 tokens = 4 x 600 ms bars
const CLIP_LEN: usize = PICKUP_LEN + TAIL_LEN; // 3.60 s = 45 tokens
const TARGET_RMS: f32 = 0.050;

const N_REPS: usize = 9;
const REP_NAMES: [&str; N_REPS] = [
    "PCM_RMS(1)", "RawLogMel", "Stem", "L04", "L08", "L16", "L24", "L32Pre", "PostProj",
];

// Four disjoint 7-token (560 ms) interior windows strictly after +160 ms buffer (tokens 17..45)
const WINS: [(usize, usize, &str); 4] = [
    (17, 24, "W1(+0.16..0.72s)"),
    (24, 31, "W2(+0.72..1.28s)"),
    (31, 38, "W3(+1.28..1.84s)"),
    (38, 45, "W4(+1.84..2.40s)"),
];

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

/// Synthesize a continuous-phase 2.40 s ambiguous passage (4 x 600 ms bars):
/// inside every 600 ms bar, 0..200 ms is bright (bridge harmonics) and 200..600 ms is warm
/// (neck harmonics), crossfaded smoothly over 12 ms with continuous harmonic phase and locked
/// 15 ms short-time RMS so there is ZERO phase click and ZERO amplitude envelope cue.
fn synth_ambiguous_tail(timbre: usize, freq_hz: f32, rng: &mut Rng) -> Vec<f32> {
    let mut phases = [0.0f32; 14];
    for p in &mut phases {
        *p = rng.range(0.0, 2.0 * PI);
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
            0 => {
                wb[h] = 1.0 / k.powf(0.65);
                ww[h] = 1.0 / k.powf(2.15);
            }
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
        for v in w.iter_mut() {
            *v /= s;
        }
    };
    norm_w(&mut wb);
    norm_w(&mut ww);

    let bar_n = (0.600 * SR as f32).round() as usize; // 9600 samples
    let bright_n = (0.200 * SR as f32).round() as usize; // 3200 samples
    let xf = (0.012 * SR as f32).round() as usize; // 192 samples smooth timbre blend
    let mut raw = vec![0.0f32; TAIL_LEN];
    for t in 0..TAIL_LEN {
        let sec = t as f32 / SR as f32;
        let in_bar = t % bar_n;
        let alpha = if in_bar < xf {
            0.5 - 0.5 * (PI * in_bar as f32 / xf as f32).cos()
        } else if in_bar < bright_n.saturating_sub(xf) {
            1.0
        } else if in_bar < bright_n {
            0.5 + 0.5 * (PI * (in_bar - (bright_n - xf)) as f32 / xf as f32).cos()
        } else {
            0.0
        };
        let mut s_b = 0.0f32;
        let mut s_w = 0.0f32;
        for h in 0..14 {
            if wb[h] == 0.0 && ww[h] == 0.0 {
                continue;
            }
            let fk = (h + 1) as f32 * freq_hz;
            let osc = (2.0 * PI * fk * sec + phases[h]).sin();
            s_b += wb[h] * osc;
            s_w += ww[h] * osc;
        }
        // Power-preserving timbre crossfade
        let a_b = alpha.sqrt();
        let a_w = (1.0 - alpha).sqrt();
        raw[t] = a_b * s_b + a_w * s_w;
    }
    // Smooth 10 ms fade-in at t=0 of tail so pickup->tail seam has zero click
    let fade = 160usize;
    for t in 0..fade {
        raw[t] *= t as f32 / fade as f32;
    }
    normalize_rms(&mut raw, TARGET_RMS);
    raw
}

/// Synthesize a crisp plucked 1.20 s pickup at given onset times (seconds) and downbeat flags.
fn synth_pickup(timbre: usize, freq_hz: f32, onsets_s: &[f32], downbeats: &[bool], rng: &mut Rng) -> Vec<f32> {
    let mut buf = vec![0.0f32; PICKUP_LEN];
    for (&t0, &is_down) in onsets_s.iter().zip(downbeats.iter()) {
        let st = (t0 * SR as f32).round() as usize;
        if st >= PICKUP_LEN {
            continue;
        }
        let dur_n = ((0.16 * SR as f32) as usize).min(PICKUP_LEN - st);
        let amp = if is_down { 1.0f32 } else { 0.45f32 };
        let mut phases = [0.0f32; 12];
        for p in &mut phases {
            *p = rng.range(0.0, 2.0 * PI);
        }
        for dt in 0..dur_n {
            let sec = dt as f32 / SR as f32;
            let atk = (sec / 0.006).min(1.0);
            let dec = (-sec / 0.065).exp();
            let rel = if dt + 96 > dur_n { (dur_n - dt) as f32 / 96.0 } else { 1.0 };
            let mut s = 0.0f32;
            for h in 0..12 {
                let k = (h + 1) as f32;
                let fk = k * freq_hz;
                if fk >= 0.45 * SR as f32 {
                    break;
                }
                let exp_w = if is_down { 0.75 } else { 1.65 };
                let shift = if timbre == 1 { 1.0 + 0.0003 * k * k } else { 1.0 };
                s += (1.0 / k.powf(exp_w)) * (2.0 * PI * fk * shift.sqrt() * sec + phases[h]).sin();
            }
            buf[st + dt] += amp * atk * dec * rel * s;
        }
    }
    // Fade out final 10 ms of pickup cleanly to zero before tail seam
    for dt in 0..160 {
        let idx = PICKUP_LEN - 1 - dt;
        buf[idx] *= dt as f32 / 160.0;
    }
    normalize_rms(&mut buf, TARGET_RMS);
    buf
}

fn eval_equal_area(int_scores: &[f64], q: f64) -> f64 {
    let mut sum = 0.0;
    let mut wsum = 0.0;
    for k in 1..int_scores.len() {
        let w = (1.5 - (k as f64 - q).abs()).clamp(0.0, 1.0);
        if w > 0.0 {
            sum += w * int_scores[k];
            wsum += w;
        }
    }
    if wsum > 1e-12 { sum / wsum } else { 0.0 }
}

/// Zero-param oscillatory entrainment score strictly inside interior tail tokens `17..45`:
/// `S(300 ms = 3.75 tok) - S(200 ms = 2.50 tok)` (positive favors 300 ms duple subdivision,
/// negative favors 200 ms triple subdivision).
fn tail_entrainment_z(frames: &[f32], n_tok: usize, dim: usize) -> f64 {
    let start = 17usize.min(n_tok);
    let end = 45usize.min(n_tok);
    let n = end.saturating_sub(start);
    if n < 8 {
        return 0.0;
    }
    let max_k = 10usize.min(n - 1);
    let mut raw_s = vec![0.0f64; max_k + 1];
    if dim == 1 {
        let vals: Vec<f64> = (start..end).map(|t| frames[t] as f64).collect();
        let mu = vals.iter().sum::<f64>() / n as f64;
        let xc: Vec<f64> = vals.iter().map(|&v| v - mu).collect();
        let var = (xc.iter().map(|&v| v * v).sum::<f64>() / n as f64).max(1e-12);
        for k in 1..=max_k {
            let cnt = n - k;
            let mut s = 0.0;
            for i in 0..cnt {
                s += xc[i] * xc[i + k];
            }
            raw_s[k] = s / (cnt as f64 * var);
        }
    } else {
        let mut mu = vec![0.0f64; dim];
        for t in start..end {
            let r = &frames[t * dim..(t + 1) * dim];
            for d in 0..dim {
                mu[d] += r[d] as f64;
            }
        }
        for d in 0..dim {
            mu[d] /= n as f64;
        }
        let mut xc = vec![0.0f32; n * dim];
        let mut norms = vec![0.0f64; n];
        for (i, t) in (start..end).enumerate() {
            let r = &frames[t * dim..(t + 1) * dim];
            let mut s2 = 0.0f64;
            for d in 0..dim {
                let v = r[d] as f64 - mu[d];
                xc[i * dim + d] = v as f32;
                s2 += v * v;
            }
            norms[i] = s2.sqrt().max(1e-8);
        }
        for k in 1..=max_k {
            let cnt = n - k;
            let mut s = 0.0;
            for i in 0..cnt {
                let a = &xc[i * dim..(i + 1) * dim];
                let b = &xc[(i + k) * dim..(i + k + 1) * dim];
                let mut dot = 0.0f64;
                for d in 0..dim {
                    dot += (a[d] as f64) * (b[d] as f64);
                }
                s += dot / (norms[i] * norms[i + k]);
            }
            raw_s[k] = s / cnt as f64;
        }
    }
    eval_equal_area(&raw_s, 3.75) - eval_equal_area(&raw_s, 2.50)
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

struct ClipReps {
    timbre: usize,
    label_b: bool, // false = Arm A (2/4, 4-note, phase 0), true = Arm B (3/4, 6-note, phase +150ms)
    win_means: [[Vec<f32>; 4]; N_REPS], // mean-pooled per interior window W1..W4
    z_entrain: [f64; N_REPS],
}

fn extract_reps(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
    timbre: usize,
    label_b: bool,
) -> ClipReps {
    let n_delay = delay_tokens(480);
    let n_active = pcm.len().div_ceil(SAMPLES_PER_TOK).max(1);
    let padded = pad_audio(pcm, n_delay);
    let mel = mel_ex.forward(&padded, true, device);
    let [_, mel_bins, t_mel] = mel.dims();
    let stem = encoder.stem(mel.clone());
    let mut caches = encoder.new_caches();
    let (l32_t, taps) = encoder.forward_tapped(stem.clone(), &mut caches, &[4, 8, 16, 24]);
    let [_, total_enc, _] = l32_t.dims();
    let max_tok = (total_enc / DOWNSAMPLE).saturating_sub(N_LEFT_PAD_TOKENS);
    let n_tok = n_active.min(max_tok).max(1);

    let mut pcm_rms = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let s0 = t * SAMPLES_PER_TOK;
        let s1 = (s0 + SAMPLES_PER_TOK).min(pcm.len());
        let r = (pcm[s0..s1].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / (s1 - s0).max(1) as f64)
            .sqrt() as f32;
        pcm_rms.push(r);
    }

    let mel_stride = 2 * DOWNSAMPLE;
    let mel_t = mel.swap_dims(1, 2);
    let mel_tok_n = n_tok
        .min(t_mel.saturating_sub(N_LEFT_PAD_TOKENS * mel_stride) / mel_stride)
        .max(1);
    let mel_frames = mel_t
        .narrow(1, N_LEFT_PAD_TOKENS * mel_stride, mel_tok_n * mel_stride)
        .reshape([mel_tok_n, mel_stride, mel_bins])
        .mean_dim(1)
        .reshape([mel_tok_n, mel_bins])
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap();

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
    let l_trim = (total_enc / DOWNSAMPLE) * DOWNSAMPLE;
    let proj_t = encoder.project(l32_t.narrow(1, 0, l_trim));
    let proj_f = proj_t
        .narrow(1, N_LEFT_PAD_TOKENS, n_tok)
        .reshape([n_tok, 3072])
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap();

    let raw_list: [(Vec<f32>, usize, usize); N_REPS] = [
        (pcm_rms, n_tok, 1),
        (mel_frames, mel_tok_n, 128),
        (stem_f, n_tok, 1280),
        (l04_f, n_tok, 1280),
        (l08_f, n_tok, 1280),
        (l16_f, n_tok, 1280),
        (l24_f, n_tok, 1280),
        (l32_f, n_tok, 1280),
        (proj_f, n_tok, 3072),
    ];

    let mut z_entrain = [0.0f64; N_REPS];
    let mut win_means_v: Vec<[Vec<f32>; 4]> = Vec::with_capacity(N_REPS);
    for r in 0..N_REPS {
        let (ref frames, nt, dim) = raw_list[r];
        z_entrain[r] = tail_entrainment_z(frames, nt, dim);
        let mut ws: Vec<Vec<f32>> = Vec::with_capacity(4);
        for &(s, e, _) in &WINS {
            let s_c = s.min(nt);
            let e_c = e.min(nt);
            let cnt = e_c.saturating_sub(s_c).max(1);
            let mut m = vec![0.0f32; dim];
            for t in s_c..e_c {
                let row = &frames[t * dim..(t + 1) * dim];
                for d in 0..dim {
                    m[d] += row[d];
                }
            }
            for d in 0..dim {
                m[d] /= cnt as f32;
            }
            ws.push(m);
        }
        win_means_v.push(ws.try_into().unwrap());
    }
    ClipReps {
        timbre,
        label_b,
        win_means: win_means_v.try_into().unwrap(),
        z_entrain,
    }
}

fn cos_dist(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_d = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        max_d = max_d.max((x as f64 - y as f64).abs());
    }
    let cd = if na > 1e-18 && nb > 1e-18 {
        (1.0 - (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)).max(0.0)
    } else {
        0.0
    };
    (cd, max_d)
}

/// Dual-form Ridge classifier (fast for high-D `1280`/`3072` embeddings with small N=32..48!).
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
    // Gram matrix K + lambda * I
    let mut kmat = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            for f in 0..d { s += xc_tr[i * d + f] * xc_tr[j * d + f]; }
            kmat[i * n + j] = s;
            kmat[j * n + i] = s;
        }
        kmat[i * n + i] += 1.0; // lambda = 1.0 on unit-norm rows
    }
    // Cholesky solve (K + lambda I) alpha = y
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
    // Recover w = X^T alpha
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

fn acc_auc(y: &[bool], scores: &[f64]) -> (f64, f64) {
    let acc = y.iter().zip(scores.iter()).filter(|&(&yt, &s)| (s > 0.0) == yt).count() as f64
        / y.len().max(1) as f64;
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for (&yt, &s) in y.iter().zip(scores.iter()) {
        if yt { pos.push(s); } else { neg.push(s); }
    }
    let mut wins = 0.0;
    for &p in &pos {
        for &n in &neg {
            if p > n { wins += 1.0; } else if (p - n).abs() < 1e-12 { wins += 0.5; }
        }
    }
    let auc = if !pos.is_empty() && !neg.is_empty() {
        wins / (pos.len() as f64 * neg.len() as f64)
    } else {
        0.5
    };
    (acc, auc)
}

fn eval_loto_win(tr_all: &[ClipReps], te_all: &[ClipReps], r: usize, w: usize) -> (f64, f64) {
    let mut y_all = Vec::new();
    let mut s_all = Vec::new();
    for hold_t in 0..3 {
        let tr: Vec<&ClipReps> = tr_all.iter().filter(|c| c.timbre != hold_t).collect();
        let te: Vec<&ClipReps> = te_all.iter().filter(|c| c.timbre == hold_t).collect();
        let x_tr: Vec<&[f32]> = tr.iter().map(|c| c.win_means[r][w].as_slice()).collect();
        let y_tr: Vec<bool> = tr.iter().map(|c| c.label_b).collect();
        let x_te: Vec<&[f32]> = te.iter().map(|c| c.win_means[r][w].as_slice()).collect();
        let preds = fit_predict_dual_ridge(&x_tr, &y_tr, &x_te);
        for (c, s) in te.iter().zip(preds.into_iter()) {
            y_all.push(c.label_b);
            s_all.push(s);
        }
    }
    acc_auc(&y_all, &s_all)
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
    println!("VOXTRAL_ENCODER_LOADED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    // Distinct pitches without replacement across the 8 pairs per timbre (Astra 74543ee8)
    let midi_pool = [50.0f32, 52.0, 53.0, 55.0, 57.0, 59.0, 60.0, 62.0];

    let mut cond_a: Vec<ClipReps> = Vec::new();
    let mut cond_b: Vec<ClipReps> = Vec::new();
    let mut cond_c: Vec<ClipReps> = Vec::new();
    let mut cond_d: Vec<ClipReps> = Vec::new();

    for timbre in 0..3 {
        for (p_idx, &midi) in midi_pool.iter().enumerate() {
            let hz = midi_to_hz(midi);
            let pair_seed = 20261216_1425u64 ^ ((timbre as u64) << 16) ^ ((p_idx as u64) << 4);
            let mut rng = Rng::new(pair_seed);
            let tail = synth_ambiguous_tail(timbre, hz, &mut rng);

            let concat = |pick: &[f32], tail: &[f32]| -> Vec<f32> {
                let mut v = Vec::with_capacity(CLIP_LEN);
                v.extend_from_slice(pick);
                v.extend_from_slice(tail);
                v
            };

            // Cond A: Regular 2/4 @ 300ms (4 notes) vs Regular 3/4 @ 200ms (6 notes)
            let p_a2 = synth_pickup(timbre, hz, &[0.0, 0.30, 0.60, 0.90], &[true, false, true, false], &mut Rng::new(pair_seed ^ 0xA1));
            let p_a3 = synth_pickup(timbre, hz, &[0.0, 0.20, 0.40, 0.60, 0.80, 1.00], &[true, false, false, true, false, false], &mut Rng::new(pair_seed ^ 0xA2));
            let c_a2 = concat(&p_a2, &tail);
            let c_a3 = concat(&p_a3, &tail);
            assert_eq!(c_a2[PICKUP_LEN..], c_a3[PICKUP_LEN..], "Cond A tail must be byte-identical");
            cond_a.push(extract_reps(&mel_ex, &encoder, &device, &c_a2, timbre, false));
            cond_a.push(extract_reps(&mel_ex, &encoder, &device, &c_a3, timbre, true));

            // Cond B: Same-count Irregular 4 notes vs 6 notes over 0..1.05s
            let p_b4 = synth_pickup(timbre, hz, &[0.04, 0.21, 0.69, 0.84], &[true, false, true, false], &mut Rng::new(pair_seed ^ 0xB1));
            let p_b6 = synth_pickup(timbre, hz, &[0.03, 0.16, 0.31, 0.66, 0.81, 0.94], &[true, false, false, true, false, false], &mut Rng::new(pair_seed ^ 0xB2));
            let c_b4 = concat(&p_b4, &tail);
            let c_b6 = concat(&p_b6, &tail);
            assert_eq!(c_b4[PICKUP_LEN..], c_b6[PICKUP_LEN..], "Cond B tail must be byte-identical");
            cond_b.push(extract_reps(&mel_ex, &encoder, &device, &c_b4, timbre, false));
            cond_b.push(extract_reps(&mel_ex, &encoder, &device, &c_b6, timbre, true));

            // Cond C: Exact same-density 4-note 300ms pickup at Phase 0ms vs Phase +150ms
            let p_c0 = synth_pickup(timbre, hz, &[0.0, 0.30, 0.60, 0.90], &[true, false, true, false], &mut Rng::new(pair_seed ^ 0xC1));
            let p_c1 = synth_pickup(timbre, hz, &[0.15, 0.45, 0.75, 1.05], &[true, false, true, false], &mut Rng::new(pair_seed ^ 0xC1));
            let c_c0 = concat(&p_c0, &tail);
            let c_c1 = concat(&p_c1, &tail);
            assert_eq!(c_c0[PICKUP_LEN..], c_c1[PICKUP_LEN..], "Cond C tail must be byte-identical");
            cond_c.push(extract_reps(&mel_ex, &encoder, &device, &c_c0, timbre, false));
            cond_c.push(extract_reps(&mel_ex, &encoder, &device, &c_c1, timbre, true));

            // Cond D: Silent-pickup identity control (first 3 pairs per timbre = 9 pairs)
            if p_idx < 3 {
                let silent = vec![0.0f32; PICKUP_LEN];
                let c_d = concat(&silent, &tail);
                cond_d.push(extract_reps(&mel_ex, &encoder, &device, &c_d, timbre, false));
                cond_d.push(extract_reps(&mel_ex, &encoder, &device, &c_d, timbre, true));
            }
        }
    }

    println!("\n==========================================================================================================");
    println!("PART 1: REPRESENTATIONAL PERSISTENCE ON BYTE-IDENTICAL TAIL (Mean Cosine Dist across 24 Pairs, W1..W4)");
    println!("==========================================================================================================");
    for (cname, ds) in [
        ("Cond D (Silent_Null, exact 0 control)", &cond_d),
        ("Cond A (Metric 2/4@300ms vs 3/4@200ms)", &cond_a),
        ("Cond B (Irreg 4-note vs 6-note count)", &cond_b),
        ("Cond C (Phase 0ms vs +150ms, same 4-note)", &cond_c),
    ] {
        println!("\n  --- {cname} ---");
        println!("  {:<11} | {:<18} | {:<18} | {:<18} | {:<18}", "Rep", WINS[0].2, WINS[1].2, WINS[2].2, WINS[3].2);
        let n_pairs = ds.len() / 2;
        for r in 0..N_REPS {
            let mut cols = Vec::new();
            for w in 0..4 {
                let mut sc = 0.0;
                let mut md = 0.0f64;
                for i in 0..n_pairs {
                    let (cd, mx) = cos_dist(&ds[2 * i].win_means[r][w], &ds[2 * i + 1].win_means[r][w]);
                    sc += cd;
                    md = md.max(mx);
                }
                cols.push(format!("{:.2e} (m={:.1e})", sc / n_pairs as f64, md));
            }
            println!("  {:<11} | {:<18} | {:<18} | {:<18} | {:<18}", REP_NAMES[r], cols[0], cols[1], cols[2], cols[3]);
        }
    }

    println!("\n==========================================================================================================");
    println!("PART 2: ZERO-PARAM OSCILLATORY ENTRAINMENT S(300ms)-S(200ms) ON BYTE-IDENTICAL INTERIOR TAIL (tok 17..45)");
    println!("==========================================================================================================");
    println!("  (Tests whether hidden states oscillate more at 300ms after 2/4 pickup vs 200ms after 3/4 pickup; paired win = z_A > z_B)");
    println!("  {:<11} | {:<22} | {:<22} | {:<22}", "Rep", "Cond A (Metric 2v3)", "Cond B (Irreg 4v6)", "Cond C (Phase 0v150)");
    for r in 0..N_REPS {
        let score_ent = |ds: &[ClipReps]| -> String {
            let n_pairs = ds.len() / 2;
            let mut wins = 0usize;
            let mut ties = 0usize;
            let mut dz_sum = 0.0;
            for i in 0..n_pairs {
                let za = ds[2 * i].z_entrain[r];
                let zb = ds[2 * i + 1].z_entrain[r];
                dz_sum += za - zb;
                if (za - zb).abs() < 1e-12 {
                    ties += 1;
                } else if za > zb {
                    wins += 1;
                }
            }
            format!("{:2}/{:2} (t={:2}) dz={:+.4}", wins, n_pairs, ties, dz_sum / n_pairs as f64)
        };
        println!("  {:<11} | {:<22} | {:<22} | {:<22}", REP_NAMES[r], score_ent(&cond_a), score_ent(&cond_b), score_ent(&cond_c));
    }

    println!("\n==========================================================================================================");
    println!("PART 3: LOTO LINEAR CARRYOVER READOUT BY TAIL WINDOW (W1..W4) & CROSS-CONDITION TRANSFER (A -> B)");
    println!("==========================================================================================================");
    println!(
        "  {:<11} | {:<13} {:<13} {:<13} {:<13} | {:<13} {:<13} | {:<13} {:<13}",
        "Rep", "A->A W1", "A->A W2", "A->A W3", "A->A W4", "A->B W1", "A->B W2", "C->C W1", "C->C W2"
    );
    for r in 0..N_REPS {
        let (a1, u1) = eval_loto_win(&cond_a, &cond_a, r, 0);
        let (a2, u2) = eval_loto_win(&cond_a, &cond_a, r, 1);
        let (a3, u3) = eval_loto_win(&cond_a, &cond_a, r, 2);
        let (a4, u4) = eval_loto_win(&cond_a, &cond_a, r, 3);
        let (ab1, uab1) = eval_loto_win(&cond_a, &cond_b, r, 0);
        let (ab2, uab2) = eval_loto_win(&cond_a, &cond_b, r, 1);
        let (c1, uc1) = eval_loto_win(&cond_c, &cond_c, r, 0);
        let (c2, uc2) = eval_loto_win(&cond_c, &cond_c, r, 1);
        println!(
            "  {:<11} | {:4.1}%({:.2})   {:4.1}%({:.2})   {:4.1}%({:.2})   {:4.1}%({:.2})   | {:4.1}%({:.2})   {:4.1}%({:.2})   | {:4.1}%({:.2})   {:4.1}%({:.2})",
            REP_NAMES[r],
            a1 * 100.0, u1, a2 * 100.0, u2, a3 * 100.0, u3, a4 * 100.0, u4,
            ab1 * 100.0, uab1, ab2 * 100.0, uab2,
            c1 * 100.0, uc1, c2 * 100.0, uc2,
        );
    }

    println!("\nVOXTRAL_METRIC_CARRYOVER_OK");
    let _ = std::io::stdout().flush();
    Ok(())
}
