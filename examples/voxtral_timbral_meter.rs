//! Horizon `82065a08`: Equal-RMS Timbral/Pick-Brightness Musical Meter (`2/4` vs `3/4`)
//! + Unclamped `10 ms` Blind Pulse (`PCM_10ms_Flux` vs genuine `VoxtralMel_10ms_SpecFlux`)
//! + Octave Disambiguation (`175` vs `350 ms`) on Frozen Voxtral (`VoxtralMel + FastEncoder::load`,
//! strictly encoder-only, zero sampled tokens, zero extra weights, zero private audio).
//!
//! Directly answers:
//! - Pisib (`cb30a43e`): equal-RMS, equal-envelope bridge-pick (bright) vs neck-pick (warm)
//!   accents where `PCM_RMS(1)` has zero loudness cue (`~50%`), across monotone (`T1`),
//!   unseen `175/350 ms` (`T2`), paired varying-pitch melody + `±12 ms` rubato (`T3`),
//!   same-count irregular bright-pick control (`T4`), and constant-envelope legato (`T5`).
//! - Astra (`39f56656`): removes the `> 420 ms` clamp in `011f2dc5`, logs `raw_peak` vs
//!   `post_subharmonic` (unclamped over `140–900 ms`), and compares PCM amplitude flux
//!   against genuine `VoxtralMel` 128-bin `10 ms` spectral flux.
//! - Sol (`95c8b667`): explicitly tests `175 ms` vs genuine `350 ms` octave disambiguation
//!   (counting `2x` locks, `3x` locks, and `0.5x` false halvings) on both timbral (`T2`)
//!   and amplitude-accented (`A1_600ms`, `A2_175_350`) controls.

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
const CLIP_LEN: usize = 38_400; // exact 2.40 s = 30 x 80 ms tokens = 240 x 10 ms mel frames
const TOK_S: f32 = 0.080;
const TARGET_RMS: f32 = 0.050;

const N_REPS: usize = 9;
const REP_NAMES: [&str; N_REPS] = [
    "PCM_RMS(1)", "RawLogMel", "Stem", "L04", "L08", "L16", "L24", "L32Pre", "PostProj",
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
    fn gauss(&mut self) -> f32 {
        let u1 = self.f32().max(1e-7);
        let u2 = self.f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

fn midi_to_hz(midi: f32) -> f32 {
    440.0 * 2.0f32.powf((midi - 69.0) / 12.0)
}

#[derive(Clone, Copy)]
struct RoomSpec {
    d1: usize,
    d2: usize,
    g1: f32,
    g2: f32,
    noise_seed: u64,
}

fn sample_room(rng: &mut Rng) -> RoomSpec {
    RoomSpec {
        d1: (rng.range(180.0, 340.0) as usize).min(CLIP_LEN / 4),
        d2: (rng.range(420.0, 760.0) as usize).min(CLIP_LEN / 3),
        g1: rng.range(0.10, 0.22),
        g2: rng.range(0.05, 0.14),
        noise_seed: rng.next_u64(),
    }
}

fn apply_room_and_lock(x: &[f32], rm: RoomSpec) -> Vec<f32> {
    let mut y = x.to_vec();
    for i in rm.d1..x.len() {
        y[i] += rm.g1 * x[i - rm.d1];
    }
    for i in rm.d2..x.len() {
        y[i] += rm.g2 * x[i - rm.d2];
    }
    let rms = (y.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / y.len() as f64)
        .sqrt()
        .max(1e-8) as f32;
    let scale = TARGET_RMS / rms;
    let mut nrng = Rng::new(rm.noise_seed);
    for v in &mut y {
        *v = (*v * scale + 0.0008 * nrng.gauss()).clamp(-0.98, 0.98);
    }
    let rms2 = (y.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / y.len() as f64)
        .sqrt()
        .max(1e-8) as f32;
    let sc2 = TARGET_RMS / rms2;
    for v in &mut y {
        *v = (*v * sc2).clamp(-0.98, 0.98);
    }
    y
}

/// Synthesize one strictly envelope-locked, RMS-normalized note whose spectral brightness
/// differs between `bright = true` (bridge pick / bright attack harmonics) and `bright = false`
/// (neck/thumb warm pluck), while local 15 ms RMS envelope and total note RMS are identical.
fn synth_equal_rms_note(
    timbre: usize,
    freq_hz: f32,
    dur_s: f32,
    bright: bool,
    legato: bool,
    rng: &mut Rng,
) -> Vec<f32> {
    let len = ((dur_s * SR as f32).round() as usize).max(320);
    let mut raw = vec![0.0f32; len];
    let n_harm = 16usize;
    let mut phases = [0.0f32; 16];
    for p in &mut phases {
        *p = rng.range(0.0, 2.0 * PI);
    }
    let mut weights = [0.0f32; 16];
    let mut taus = [0.0f32; 16];
    for h in 0..n_harm {
        let k = (h + 1) as f32;
        let fk = k * freq_hz;
        if fk >= 0.45 * SR as f32 {
            weights[h] = 0.0;
            taus[h] = 1.0;
            continue;
        }
        match timbre {
            0 => {
                // GuitarPick: bridge pick (bright upper partials) vs neck/thumb pluck (warm rolloff)
                if bright {
                    weights[h] = 1.0 / k.powf(0.60);
                    taus[h] = dur_s / (1.0 + 0.12 * (k - 1.0));
                } else {
                    weights[h] = 1.0 / k.powf(2.15);
                    taus[h] = dur_s / (1.0 + 0.65 * (k - 1.0));
                }
            }
            1 => {
                // HarpsiFelt: bright harpsichord/metallic pick vs soft felt-hammer strike
                if bright {
                    let boost = if h >= 2 { 1.45 } else { 0.85 };
                    weights[h] = boost / k.powf(0.70);
                    taus[h] = dur_s / (1.0 + 0.15 * (k - 1.0));
                } else {
                    let att = if h >= 4 { 0.18 } else { 1.0 };
                    weights[h] = att / k.powf(2.10);
                    taus[h] = dur_s / (1.0 + 0.60 * (k - 1.0));
                }
            }
            _ => {
                // FormantPick: bright nasal woody resonance (~2400 Hz) vs hollow warm body (~550 Hz)
                let (fc, sig, f0_w) = if bright { (2400.0, 750.0, 0.35) } else { (550.0, 260.0, 0.90) };
                let bell = (-0.5 * ((fk - fc) / sig).powi(2)).exp();
                weights[h] = if h == 0 { f0_w + 0.4 * bell } else { 0.10 / k + 1.15 * bell / k.powf(0.35) };
                taus[h] = dur_s * 1.4;
            }
        }
    }
    let inharm = if timbre == 1 { 0.00035f32 } else { 0.00008f32 };
    for t in 0..len {
        let sec = t as f32 / SR as f32;
        let mut s = 0.0f32;
        for h in 0..n_harm {
            if weights[h] == 0.0 {
                continue;
            }
            let k = (h + 1) as f32;
            let fk = k * freq_hz * (1.0 + inharm * k * k).sqrt();
            let decay_h = if legato { 1.0 } else { (-sec / taus[h].max(0.04)).exp() };
            s += weights[h] * decay_h * (2.0 * PI * fk * sec + phases[h]).sin();
        }
        raw[t] = s;
    }

    // Lock local 15 ms short-time RMS to 1.0 before applying the exact shared amplitude envelope E(t),
    // eliminating ANY envelope-shape / decay-rate loudness leak between bright and warm notes!
    let half_w = 120usize; // 240 samples = 15 ms
    let mut pref = vec![0.0f64; len + 1];
    for t in 0..len {
        pref[t + 1] = pref[t] + (raw[t] as f64) * (raw[t] as f64);
    }
    let mut out = vec![0.0f32; len];
    let xfade_n = ((0.020 * SR as f32).round() as usize).min(len / 3);
    for t in 0..len {
        let lo = t.saturating_sub(half_w);
        let hi = (t + half_w + 1).min(len);
        let loc_rms = ((pref[hi] - pref[lo]) / (hi - lo) as f64).sqrt().max(1e-5) as f32;
        let sec = t as f32 / SR as f32;
        let env = if legato {
            // Power-preserving constant-RMS crossfade (sin / cos so sin^2 + cos^2 = 1!)
            if t < xfade_n {
                (0.5 * PI * t as f32 / xfade_n as f32).sin()
            } else if t >= len - xfade_n {
                (0.5 * PI * (len - 1 - t) as f32 / xfade_n as f32).sin()
            } else {
                1.0
            }
        } else {
            let atk = (sec / 0.008).min(1.0);
            let dec = (-sec / (dur_s * 0.48).max(0.05)).exp();
            let rel = if sec > dur_s - 0.016 {
                ((dur_s - sec) / 0.016).clamp(0.0, 1.0)
            } else {
                1.0
            };
            atk * dec * rel
        };
        out[t] = env * (raw[t] / loc_rms);
    }
    // Exact final scalar RMS lock so every note injects identical energy
    let rms = (out.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / len as f64)
        .sqrt()
        .max(1e-8) as f32;
    for v in &mut out {
        *v /= rms;
    }
    out
}

/// Astra (`e03db0c9`) + Sol (`27c65981`) exact squared-sample dry synthetic pair:
/// repeats `[0, 17634, 28532, 28532, 17634] / 32768` sixteen times per 80-sample (200 Hz)
/// period with warm `"-----++--++++++-"` vs bright `"-----+-+-+++++-+"` lobe signs.
/// Every squared sample `x[t]^2` is bit-for-bit identical under any shared envelope/window/offset
/// (`max |RMS diff| == 0.0` at both 10 ms and 80 ms hops), while shifting >=1200 Hz power
/// from 31.10% to 61.29% and keeping 200 Hz fundamental identical (30.92%).
fn synth_exact_lobe_pair(step_s: f32, rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
    const LOBE: [f32; 5] = [
        0.0,
        17634.0 / 32768.0,
        28532.0 / 32768.0,
        28532.0 / 32768.0,
        17634.0 / 32768.0,
    ];
    const WARM: [f32; 16] = [-1., -1., -1., -1., -1., 1., 1., -1., -1., 1., 1., 1., 1., 1., 1., -1.];
    const BRIGHT: [f32; 16] = [-1., -1., -1., -1., -1., 1., -1., 1., -1., 1., 1., 1., 1., 1., -1., 1.];

    // Phase aligned to 80-sample (5 ms) period boundaries so patterns swap strictly at zero crossings
    let phase_periods = (rng.range(12.0, 44.0).round() as usize).max(1);
    let step_periods = ((step_s * SR as f32 / 80.0).round() as usize).max(1);
    let mut dup = vec![0.0f32; CLIP_LEN];
    let mut trp = vec![0.0f32; CLIP_LEN];
    let n_notes = (CLIP_LEN / 80).saturating_sub(phase_periods) / step_periods;
    for k in 0..n_notes {
        let p0 = phase_periods + k * step_periods;
        let bright_d = k % 2 == 0;
        let bright_t = k % 3 == 0;
        for b in 0..step_periods {
            let s_start = (p0 + b) * 80;
            if s_start + 80 > CLIP_LEN {
                break;
            }
            let gain = 0.20 * (-(b as f32) / (step_periods as f32 * 0.50).max(4.0)).exp();
            let wd = if bright_d { &BRIGHT } else { &WARM };
            let wt = if bright_t { &BRIGHT } else { &WARM };
            for l in 0..16 {
                for j in 0..5 {
                    let idx = s_start + l * 5 + j;
                    dup[idx] = gain * wd[l] * LOBE[j];
                    trp[idx] = gain * wt[l] * LOBE[j];
                }
            }
        }
    }
    (dup, trp)
}

/// Measure Pisib (`193fc193`) + Sol (`b547c666`) exact post-room paired RMS trace max-abs-diff
/// between paired Duple and Triple clips at identical `10 ms` (160) and `80 ms` (1280) windows.
fn paired_rms_max_diff(a: &[f32], b: &[f32], hop: usize) -> f64 {
    let n = a.len().min(b.len()) / hop;
    let mut mx = 0.0f64;
    for t in 0..n {
        let s0 = t * hop;
        let s1 = s0 + hop;
        let ra = (a[s0..s1].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / hop as f64).sqrt();
        let rb = (b[s0..s1].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / hop as f64).sqrt();
        mx = mx.max((ra - rb).abs());
    }
    mx
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AccentMode {
    TimbralEqualRms,
    AmplitudeClassic,
    TimbralLegatoConstEnv,
}

fn render_sequence(
    mode: AccentMode,
    timbre: usize,
    step_s: f32,
    times_s: &[f32],
    midis: &[f32],
    accents: &[bool],
    rm: RoomSpec,
    note_seed: u64,
) -> (Vec<f32>, f64, f64) {
    let mut buf = vec![0.0f32; CLIP_LEN];
    let mut nrng = Rng::new(note_seed);
    let mut sum_bright_rms = 0.0f64;
    let mut cnt_bright = 0usize;
    let mut sum_warm_rms = 0.0f64;
    let mut cnt_warm = 0usize;
    let legato = mode == AccentMode::TimbralLegatoConstEnv;
    let xfade_s = 0.020f32;
    for k in 0..times_s.len() {
        let st = (times_s[k].max(0.0) * SR as f32).round() as usize;
        if st >= CLIP_LEN {
            break;
        }
        let dur_s = if legato {
            let next_t = if k + 1 < times_s.len() { times_s[k + 1] } else { times_s[k] + step_s };
            ((next_t - times_s[k]).max(0.06) + xfade_s).min(0.45)
        } else {
            (step_s * 0.90).min(0.32)
        };
        let hz = midi_to_hz(midis[k]);
        let (bright, amp) = match mode {
            AccentMode::TimbralEqualRms | AccentMode::TimbralLegatoConstEnv => (accents[k], 1.0f32),
            AccentMode::AmplitudeClassic => (false, if accents[k] { 1.0 } else { 0.42 }),
        };
        let note = synth_equal_rms_note(timbre, hz, dur_s, bright, legato, &mut nrng);
        let n_rms = (note.iter().map(|&v| (v as f64 * amp as f64).powi(2)).sum::<f64>()
            / note.len() as f64)
            .sqrt();
        if accents[k] {
            sum_bright_rms += n_rms;
            cnt_bright += 1;
        } else {
            sum_warm_rms += n_rms;
            cnt_warm += 1;
        }
        for (dt, &v) in note.iter().enumerate() {
            let idx = st + dt;
            if idx < CLIP_LEN {
                buf[idx] += amp * v;
            }
        }
    }
    let ratio = if cnt_bright > 0 && cnt_warm > 0 {
        (sum_bright_rms / cnt_bright as f64) / (sum_warm_rms / cnt_warm as f64).max(1e-12)
    } else {
        1.0
    };
    let max_diff = if cnt_bright > 0 && cnt_warm > 0 {
        ((sum_bright_rms / cnt_bright as f64) - (sum_warm_rms / cnt_warm as f64)).abs()
    } else {
        0.0
    };
    (apply_room_and_lock(&buf, rm), ratio, max_diff)
}

fn synth_paired(
    mode: AccentMode,
    timbre: usize,
    step_s: f32,
    melodic_rubato: bool,
    irregular: bool,
    rng: &mut Rng,
) -> ((Vec<f32>, f64, f64), (Vec<f32>, f64, f64)) {
    let phase_s = if mode == AccentMode::TimbralLegatoConstEnv {
        rng.range(0.02, 0.12)
    } else {
        rng.range(0.06, 0.22)
    };
    let root = rng.range(50.0, 62.0).round();
    let scale = [0.0f32, 2.0, 4.0, 5.0, 7.0, 9.0, 11.0, 12.0];
    let mut times_s = Vec::new();
    let mut midis = Vec::new();
    let mut k = 0usize;
    let mut deg = (rng.next_u64() as usize) % scale.len();
    loop {
        let base_t = phase_s + k as f32 * step_s;
        if base_t > 2.24 {
            break;
        }
        let jitter = if melodic_rubato { rng.range(-0.012, 0.012) } else { 0.0 };
        times_s.push((base_t + jitter).max(0.01));
        if melodic_rubato {
            let delta = ((rng.next_u64() % 4) as isize) - 2;
            let step_d = if delta >= 0 { delta + 1 } else { delta };
            deg = ((deg as isize + step_d).rem_euclid(scale.len() as isize)) as usize;
            midis.push(root + scale[deg]);
        } else {
            midis.push(root);
        }
        k += 1;
    }
    let n = times_s.len();
    let mut acc_dup: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    let mut acc_trp: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    if irregular {
        let make_irreg = |mask: &[bool], rng: &mut Rng| -> Vec<bool> {
            let count = mask.iter().filter(|&&b| b).count();
            let mut best = vec![false; mask.len()];
            let mut best_reg = f32::INFINITY;
            let mut idxs: Vec<usize> = (0..mask.len()).collect();
            for _ in 0..64 {
                for i in (1..idxs.len()).rev() {
                    let j = (rng.next_u64() as usize) % (i + 1);
                    idxs.swap(i, j);
                }
                let mut cand = vec![false; mask.len()];
                for &idx in idxs.iter().take(count) {
                    cand[idx] = true;
                }
                let vals: Vec<f32> = cand.iter().map(|&b| if b { 1.0 } else { -1.0 }).collect();
                let mut r2 = 0.0f32;
                let mut c2 = 0;
                for i in 0..vals.len().saturating_sub(2) { r2 += vals[i] * vals[i + 2]; c2 += 1; }
                let mut r3 = 0.0f32;
                let mut c3 = 0;
                for i in 0..vals.len().saturating_sub(3) { r3 += vals[i] * vals[i + 3]; c3 += 1; }
                let reg = (r2 / c2.max(1) as f32).abs().max((r3 / c3.max(1) as f32).abs());
                if reg < best_reg {
                    best_reg = reg;
                    best = cand;
                }
            }
            best
        };
        acc_dup = make_irreg(&acc_dup, rng);
        acc_trp = make_irreg(&acc_trp, rng);
    }
    let rm = sample_room(rng);
    let note_seed = rng.next_u64();
    let d = render_sequence(mode, timbre, step_s, &times_s, &midis, &acc_dup, rm, note_seed);
    let t = render_sequence(mode, timbre, step_s, &times_s, &midis, &acc_trp, rm, note_seed);
    (d, t)
}

// ---------------------------------------------------------------------------
// Unclamped 10 ms blind pulse estimator (NO 420 ms range clamp!)
// ---------------------------------------------------------------------------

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

#[derive(Clone, Copy)]
struct PulseDiag {
    raw_ms: f64,      // global peak over [140..900 ms] BEFORE sub-harmonic descent
    post_sub_ms: f64, // AFTER unclamped sub-harmonic descent (NO 420 ms clamp!)
    ioi_80ms: f64,    // post_sub_ms / 80.0
}

fn estimate_pulse_from_flux_unclamped(flux: &[f64]) -> PulseDiag {
    let n = flux.len();
    if n < 40 {
        return PulseDiag { raw_ms: 240.0, post_sub_ms: 240.0, ioi_80ms: 3.0 };
    }
    let mu_f = flux.iter().sum::<f64>() / n as f64;
    let fc: Vec<f64> = flux.iter().map(|&v| v - mu_f).collect();
    let var_f = (fc.iter().map(|&v| v * v).sum::<f64>() / n as f64).max(1e-12);

    let max_k = 95usize.min(n.saturating_sub(20));
    let mut ac = vec![0.0f64; max_k + 1];
    for lag in 10..=max_k {
        let cnt = n - lag;
        let mut s = 0.0;
        for t in 0..cnt {
            s += fc[t] * fc[t + lag];
        }
        ac[lag] = s / (cnt as f64 * var_f);
    }

    // Stage 0: Raw global peak in [14..=90] (140..900 ms)
    let mut best_l = 25usize;
    let mut best_v = f64::NEG_INFINITY;
    for l in 14..=max_k.min(90) {
        let v = eval_equal_area(&ac, l as f64);
        if v > best_v {
            best_v = v;
            best_l = l;
        }
    }
    let peak_v = best_v.max(0.0);
    let raw_ms = best_l as f64 * 10.0;

    // Stage 1: Unclamped sub-harmonic fundamental descent (NO >420 ms range replacement!)
    let local_peak_near = |target: f64| -> (f64, f64) {
        let lo = (target.round() as isize - 2).max(14) as usize;
        let hi = (target.round() as isize + 2).min(max_k as isize) as usize;
        let mut bl = lo;
        let mut bv = f64::NEG_INFINITY;
        for l in lo..=hi {
            let v = eval_equal_area(&ac, l as f64);
            if v > bv {
                bv = v;
                bl = l;
            }
        }
        (bl as f64, bv)
    };
    let mut est_10ms = best_l as f64;
    for _ in 0..2 {
        let mut moved = false;
        if est_10ms / 3.0 >= 14.0 {
            let (t3, v3) = local_peak_near(est_10ms / 3.0);
            if v3 > 0.08 && v3 >= 0.30 * peak_v {
                est_10ms = t3;
                moved = true;
            }
        }
        if est_10ms / 2.0 >= 14.0 {
            let (t2, v2) = local_peak_near(est_10ms / 2.0);
            if v2 > 0.08 && v2 >= 0.30 * peak_v {
                est_10ms = t2;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    // Parabolic sub-bin refinement around integer lag `bl`
    let bl = est_10ms.round() as usize;
    if bl > 14 && bl + 1 < max_k {
        let y0 = ac[bl - 1];
        let y1 = ac[bl];
        let y2 = ac[bl + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-9 && y1 >= y0 && y1 >= y2 {
            let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
            est_10ms = bl as f64 + delta;
        }
    }
    let post_sub_ms = est_10ms * 10.0;
    PulseDiag { raw_ms, post_sub_ms, ioi_80ms: post_sub_ms / 80.0 }
}

fn pulse_from_10ms_pcm(pcm: &[f32], shuffle_seed: Option<u64>) -> PulseDiag {
    let hop = 160usize;
    let n = pcm.len() / hop;
    let mut env = vec![0.0f64; n];
    for t in 0..n {
        let s0 = t * hop;
        let s1 = s0 + hop;
        let r = (pcm[s0..s1].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / hop as f64).sqrt();
        env[t] = (1.0 + 40.0 * r).ln();
    }
    if let Some(seed) = shuffle_seed {
        let mut prng = Rng::new(seed);
        for i in (2..n - 1).rev() {
            let j = 1 + (prng.next_u64() as usize % i);
            env.swap(i, j);
        }
    }
    let mut flux = vec![0.0f64; n];
    for t in 1..n {
        flux[t] = (env[t] - env[t - 1]).max(0.0);
    }
    estimate_pulse_from_flux_unclamped(&flux)
}

/// Genuine `VoxtralMel` `10 ms` 128-bin spectral flux (half-wave rectified L1 flux over all 128 mel bins,
/// computed directly on the exact `mel` tensor fed into `FastEncoder::stem` with zero extra GPU!).
fn pulse_from_10ms_mel(mel_10ms: &[f32], n_frames: usize, mel_bins: usize, shuffle_seed: Option<u64>) -> PulseDiag {
    let mut order: Vec<usize> = (0..n_frames).collect();
    if let Some(seed) = shuffle_seed {
        let mut prng = Rng::new(seed);
        for i in (2..n_frames - 1).rev() {
            let j = 1 + (prng.next_u64() as usize % i);
            order.swap(i, j);
        }
    }
    let mut flux = vec![0.0f64; n_frames];
    for t in 1..n_frames {
        let cur = &mel_10ms[order[t] * mel_bins..(order[t] + 1) * mel_bins];
        let prev = &mel_10ms[order[t - 1] * mel_bins..(order[t - 1] + 1) * mel_bins];
        let mut s = 0.0f64;
        for b in 0..mel_bins {
            let d = (cur[b] - prev[b]) as f64;
            if d > 0.0 {
                s += d;
            }
        }
        flux[t] = s / mel_bins as f64;
    }
    estimate_pulse_from_flux_unclamped(&flux)
}

// ---------------------------------------------------------------------------
// Beat-relative recurrence readout (Sol equal-area kernel)
// ---------------------------------------------------------------------------

fn beat_relative_recurrence(frames: &[f32], perm: &[usize], dim: usize, ioi: f64) -> (f64, Vec<f32>, bool, bool) {
    let n = perm.len();
    if n < 8 {
        return (0.0, vec![0.0; 12], true, true);
    }
    let max_k = (n - 1).min(28);
    let mut raw_s = vec![0.0f64; max_k + 1];
    if dim == 1 {
        let vals: Vec<f64> = perm.iter().map(|&t| frames[t] as f64).collect();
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
        for &t in perm {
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
        for (i, &t) in perm.iter().enumerate() {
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
    let eval_eq = |mult: f64| -> f64 { eval_equal_area(&raw_s, mult * ioi) };
    // Sol (b547c666): flag unsupported lags explicitly when 3*IOI or 4*IOI exceeds supported lag window
    let unsup_3t = 3.0 * ioi > max_k as f64 + 0.5;
    let unsup_4t = 4.0 * ioi > max_k as f64 + 0.5;
    let mults = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0];
    let vals: Vec<f64> = mults.iter().map(|&m| eval_eq(m)).collect();
    let s1 = vals[1];
    let s2 = vals[3];
    let s3 = vals[5];
    let s4 = vals[7];
    let s6 = vals[9];
    let z = s3 - s2;
    let mut feat = Vec::with_capacity(12);
    for &v in &vals {
        feat.push(v as f32);
    }
    feat.push((s3 - s2) as f32);
    feat.push(((s3 + s6) - (s2 + s4) - 0.25 * s1) as f32);
    (z, feat, unsup_3t, unsup_4t)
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

struct ClipAll {
    timbre: usize,
    step_s: f32,
    triple: bool,
    rms_ratio: f64,
    rms_diff: f64,
    p_pcm: PulseDiag,
    p_mel: PulseDiag,
    unsup_3t: bool,
    unsup_4t: bool,
    z_mel10: [f64; N_REPS],
    z_mel10_swap: [f64; N_REPS], // Pisib dc13046b + Sol 024817dc: partner's Mel10 pulse estimate!
    z_oracle: [f64; N_REPS],
    z_shuf: [f64; N_REPS],
    feat_mel10: [Vec<f32>; N_REPS],
    feat_oracle: [Vec<f32>; N_REPS],
    feat_shuf: [Vec<f32>; N_REPS],
}

fn extract_clip(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
    swap_ioi_80ms: Option<f64>,
    rms_ratio: f64,
    rms_diff: f64,
    timbre: usize,
    step_s: f32,
    triple: bool,
) -> ClipAll {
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

    let mel_stride = 2 * DOWNSAMPLE; // 8 frames of 10 ms per 80 ms audio token
    let mel_t = mel.swap_dims(1, 2);
    let mel_tok_n = n_tok
        .min(t_mel.saturating_sub(N_LEFT_PAD_TOKENS * mel_stride) / mel_stride)
        .max(1);
    let n_mel_10ms = mel_tok_n * mel_stride;
    let mel_10ms = mel_t
        .clone()
        .narrow(1, N_LEFT_PAD_TOKENS * mel_stride, n_mel_10ms)
        .reshape([n_mel_10ms, mel_bins])
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap();
    let mel_frames = mel_t
        .narrow(1, N_LEFT_PAD_TOKENS * mel_stride, n_mel_10ms)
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

    let ioi_true = step_s as f64 / TOK_S as f64;
    let shuf_seed = (pcm[0].to_bits() as u64) ^ ((pcm[1000].to_bits() as u64) << 17) ^ 0x51A7;
    let p_pcm = pulse_from_10ms_pcm(pcm, None);
    let p_mel = pulse_from_10ms_mel(&mel_10ms, n_mel_10ms, mel_bins, None);
    let p_mel_shuf = pulse_from_10ms_mel(&mel_10ms, n_mel_10ms, mel_bins, Some(shuf_seed ^ 0x10B5));

    let mut z_mel10 = [0.0f64; N_REPS];
    let mut z_mel10_swap = [0.0f64; N_REPS];
    let mut z_oracle = [0.0f64; N_REPS];
    let mut z_shuf = [0.0f64; N_REPS];
    let mut fm: Vec<Vec<f32>> = Vec::with_capacity(N_REPS);
    let mut fo: Vec<Vec<f32>> = Vec::with_capacity(N_REPS);
    let mut fs: Vec<Vec<f32>> = Vec::with_capacity(N_REPS);
    let mut unsup_3t_any = false;
    let mut unsup_4t_any = false;

    for r in 0..N_REPS {
        let (ref frames, nt, dim) = raw_list[r];
        let id_perm: Vec<usize> = (0..nt).collect();
        let mut shuf_perm = id_perm.clone();
        let mut prng = Rng::new(shuf_seed ^ ((r as u64) << 8));
        if nt > 3 {
            for i in (2..nt - 1).rev() {
                let j = 1 + (prng.next_u64() as usize % i);
                shuf_perm.swap(i, j);
            }
        }
        let (zm, feat_m, u3, u4) = beat_relative_recurrence(frames, &id_perm, dim, p_mel.ioi_80ms);
        if r == 2 {
            unsup_3t_any = u3;
            unsup_4t_any = u4;
        }
        let swap_ioi = swap_ioi_80ms.unwrap_or(p_mel.ioi_80ms);
        let (zsw, _, _, _) = beat_relative_recurrence(frames, &id_perm, dim, swap_ioi);
        let (zo, feat_o, _, _) = beat_relative_recurrence(frames, &id_perm, dim, ioi_true);
        let (zs, feat_s, _, _) = beat_relative_recurrence(frames, &shuf_perm, dim, p_mel_shuf.ioi_80ms);
        z_mel10[r] = zm;
        z_mel10_swap[r] = zsw;
        z_oracle[r] = zo;
        z_shuf[r] = zs;
        fm.push(feat_m);
        fo.push(feat_o);
        fs.push(feat_s);
    }

    ClipAll {
        timbre,
        step_s,
        triple,
        rms_ratio,
        rms_diff,
        p_pcm,
        p_mel,
        unsup_3t: unsup_3t_any,
        unsup_4t: unsup_4t_any,
        z_mel10,
        z_mel10_swap,
        z_oracle,
        z_shuf,
        feat_mel10: fm.try_into().unwrap(),
        feat_oracle: fo.try_into().unwrap(),
        feat_shuf: fs.try_into().unwrap(),
    }
}

fn cholesky_inv(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = sum.max(1e-12).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut inv = vec![0.0f64; n * n];
    for col in 0..n {
        let mut y = vec![0.0f64; n];
        for i in 0..n {
            let mut s = if i == col { 1.0 } else { 0.0 };
            for k in 0..i {
                s -= l[i * n + k] * y[k];
            }
            y[i] = s / l[i * n + i];
        }
        let mut x = vec![0.0f64; n];
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in (i + 1)..n {
                s -= l[k * n + i] * x[k];
            }
            x[i] = s / l[i * n + i];
        }
        for i in 0..n {
            inv[i * n + col] = x[i];
        }
    }
    inv
}

fn fit_predict_ridge(x_tr: &[&[f32]], y_tr: &[bool], x_te: &[&[f32]]) -> Vec<f64> {
    let n_tr = x_tr.len();
    let d = x_tr[0].len();
    let mut mu = vec![0.0f64; d];
    for x in x_tr {
        for j in 0..d { mu[j] += x[j] as f64; }
    }
    for j in 0..d { mu[j] /= n_tr as f64; }
    let mut sd = vec![0.0f64; d];
    for x in x_tr {
        for j in 0..d {
            let df = x[j] as f64 - mu[j];
            sd[j] += df * df;
        }
    }
    for j in 0..d { sd[j] = (sd[j] / n_tr as f64).sqrt().max(1e-6); }
    let p = d + 1;
    let mut xtx = vec![0.0f64; p * p];
    let mut xty = vec![0.0f64; p];
    for (x, &y) in x_tr.iter().zip(y_tr.iter()) {
        let yv = if y { 1.0 } else { -1.0 };
        let mut row = vec![0.0f64; p];
        for j in 0..d { row[j] = (x[j] as f64 - mu[j]) / sd[j]; }
        row[d] = 1.0;
        for a in 0..p {
            xty[a] += row[a] * yv;
            for b in 0..p { xtx[a * p + b] += row[a] * row[b]; }
        }
    }
    let lambda = 10.0f64;
    for j in 0..d { xtx[j * p + j] += lambda; }
    xtx[d * p + d] += 1e-6;
    let inv = cholesky_inv(&xtx, p);
    let mut w = vec![0.0f64; p];
    for a in 0..p {
        let mut s = 0.0;
        for b in 0..p { s += inv[a * p + b] * xty[b]; }
        w[a] = s;
    }
    x_te.iter().map(|x| {
        let mut s = w[d];
        for j in 0..d { s += w[j] * ((x[j] as f64 - mu[j]) / sd[j]); }
        s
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

fn pulse_stage_line(lbl: &str, clips: &[&ClipAll], use_mel: bool, raw_stage: bool) {
    let mut mae = 0.0;
    let mut hit20 = 0usize;
    let mut l2 = 0usize;
    let mut l3 = 0usize;
    let mut lhalf = 0usize;
    let mut other = 0usize;
    for c in clips {
        let pd = if use_mel { c.p_mel } else { c.p_pcm };
        let est = if raw_stage { pd.raw_ms } else { pd.post_sub_ms };
        let tr = c.step_s as f64 * 1000.0;
        mae += (est - tr).abs();
        if (est - tr).abs() <= 20.0 {
            hit20 += 1;
        } else if (est - 2.0 * tr).abs() <= 30.0 {
            l2 += 1;
        } else if (est - 3.0 * tr).abs() <= 35.0 {
            l3 += 1;
        } else if (est - 0.5 * tr).abs() <= 25.0 {
            lhalf += 1;
        } else {
            other += 1;
        }
    }
    let n = clips.len().max(1);
    println!(
        "  {:<30} n={:3} MAE={:5.1}ms | ±20ms={:3}/{:3} ({:5.1}%) | 2x={:2} 3x={:2} 0.5x={:2} oth={:2}",
        lbl, n, mae / n as f64, hit20, n, 100.0 * hit20 as f64 / n as f64, l2, l3, lhalf, other
    );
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

    let mut rng = Rng::new(20261216_1330);
    let build = |rng: &mut Rng, mode: AccentMode, steps: &[f32], melodic: bool, irreg: bool, n_seeds: usize| -> (Vec<ClipAll>, f64, f64) {
        let mut ds = Vec::new();
        let mut max_d10 = 0.0f64;
        let mut max_d80 = 0.0f64;
        for timbre in 0..3 {
            for &step_s in steps {
                for _ in 0..n_seeds {
                    let ((p_d, r_d, df_d), (p_t, r_t, df_t)) =
                        synth_paired(mode, timbre, step_s, melodic, irreg, rng);
                    max_d10 = max_d10.max(paired_rms_max_diff(&p_d, &p_t, 160));
                    max_d80 = max_d80.max(paired_rms_max_diff(&p_d, &p_t, 1280));
                    let c_d = extract_clip(&mel_ex, &encoder, &device, &p_d, None, r_d, df_d, timbre, step_s, false);
                    let c_t = extract_clip(&mel_ex, &encoder, &device, &p_t, Some(c_d.p_mel.ioi_80ms), r_t, df_t, timbre, step_s, true);
                    // Now also compute c_d with c_t's Mel10 pulse for Sol (024817dc) symmetric swap!
                    let c_d2 = extract_clip(&mel_ex, &encoder, &device, &p_d, Some(c_t.p_mel.ioi_80ms), r_d, df_d, timbre, step_s, false);
                    ds.push(c_d2);
                    ds.push(c_t);
                }
            }
        }
        (ds, max_d10, max_d80)
    };

    // Equal-RMS Pick-Brightness suites (Pisib cb30a43e)
    let (t1, t1_d10, t1_d80) = build(&mut rng, AccentMode::TimbralEqualRms, &[0.200, 0.250, 0.300], false, false, 8); // 144
    let (t2, t2_d10, t2_d80) = build(&mut rng, AccentMode::TimbralEqualRms, &[0.175, 0.350], false, false, 8);        // 96
    let (t3, t3_d10, t3_d80) = build(&mut rng, AccentMode::TimbralEqualRms, &[0.200, 0.250, 0.300], true, false, 8);  // 144
    let (t4, t4_d10, t4_d80) = build(&mut rng, AccentMode::TimbralEqualRms, &[0.200, 0.300], false, true, 8);         // 96
    let (t5, t5_d10, t5_d80) = build(&mut rng, AccentMode::TimbralLegatoConstEnv, &[0.200, 0.300], false, false, 4);  // 48
    // Suite T6: Astra (e03db0c9) + Sol (27c65981) exact squared-sample dry lobe-sign pair (48 clips)
    let mut t6 = Vec::new();
    let mut t6_d10 = 0.0f64;
    let mut t6_d80 = 0.0f64;
    for &step_s in &[0.200f32, 0.250, 0.300] {
        for _ in 0..8 {
            let (p_d, p_t) = synth_exact_lobe_pair(step_s, &mut rng);
            t6_d10 = t6_d10.max(paired_rms_max_diff(&p_d, &p_t, 160));
            t6_d80 = t6_d80.max(paired_rms_max_diff(&p_d, &p_t, 1280));
            let c_d = extract_clip(&mel_ex, &encoder, &device, &p_d, None, 1.0, 0.0, 0, step_s, false);
            let c_t = extract_clip(&mel_ex, &encoder, &device, &p_t, Some(c_d.p_mel.ioi_80ms), 1.0, 0.0, 0, step_s, true);
            let c_d2 = extract_clip(&mel_ex, &encoder, &device, &p_d, Some(c_t.p_mel.ioi_80ms), 1.0, 0.0, 0, step_s, false);
            t6.push(c_d2);
            t6.push(c_t);
        }
    }
    // Amplitude-accented controls for Astra (39f56656) & Sol (95c8b667) unclamped pulse audit
    let a1_600: Vec<ClipAll> = {
        let mut v = Vec::new();
        for timbre in 0..3 {
            for _ in 0..8 {
                let ((p_d, r_d, df_d), _) = synth_paired(AccentMode::AmplitudeClassic, timbre, 0.300, false, false, &mut rng);
                let (_, (p_t, r_t, df_t)) = synth_paired(AccentMode::AmplitudeClassic, timbre, 0.200, false, false, &mut rng);
                v.push(extract_clip(&mel_ex, &encoder, &device, &p_d, None, r_d, df_d, timbre, 0.300, false));
                v.push(extract_clip(&mel_ex, &encoder, &device, &p_t, None, r_t, df_t, timbre, 0.200, true));
            }
        }
        v
    };
    let (a2, _, _) = build(&mut rng, AccentMode::AmplitudeClassic, &[0.175, 0.350], false, false, 4); // 48

    let max_t_rms_diff = t1.iter().chain(&t2).chain(&t3).chain(&t4).chain(&t5)
        .map(|c| c.rms_diff).fold(0.0f64, f64::max);
    let mean_t_rms_ratio = t1.iter().map(|c| c.rms_ratio).sum::<f64>() / t1.len() as f64;
    let mean_a_rms_ratio = a1_600.iter().map(|c| c.rms_ratio).sum::<f64>() / a1_600.len() as f64;
    println!(
        "\nPHYSICS AUDIT: Equal-RMS Timbral (n=528) mean bright/warm note RMS ratio = {:.6}, max |diff| = {:.2e} | AmpClassic ratio = {:.3}",
        mean_t_rms_ratio, max_t_rms_diff, mean_a_rms_ratio
    );
    println!("POST-ROOM PAIRED 2-vs-3 RMS MAX-ABS-DIFF (Pisib 193fc193, Sol b547c666; target clip RMS=0.050):");
    println!("  T1_Mono     : 10ms={:.3e}  80ms={:.3e}", t1_d10, t1_d80);
    println!("  T2_175_350  : 10ms={:.3e}  80ms={:.3e}", t2_d10, t2_d80);
    println!("  T3_MelRub   : 10ms={:.3e}  80ms={:.3e}", t3_d10, t3_d80);
    println!("  T4_Irreg    : 10ms={:.3e}  80ms={:.3e}", t4_d10, t4_d80);
    println!("  T5_Legato   : 10ms={:.3e}  80ms={:.3e}", t5_d10, t5_d80);
    println!("  T6_ExactLobe: 10ms={:.3e}  80ms={:.3e} (Astra e03db0c9 dry exact squared-sample control)", t6_d10, t6_d80);
    let all_clips_unsup = |lbl: &str, ds: &[ClipAll]| {
        let u3 = ds.iter().filter(|c| c.unsup_3t).count();
        let u4 = ds.iter().filter(|c| c.unsup_4t).count();
        println!("  UNSUP_LAG {:<14} n={:3} unsup_3t={:2} unsup_4t={:2}", lbl, ds.len(), u3, u4);
    };
    println!("UNSUPPORTED LAG AUDIT (Sol b547c666, max_k=28 = 2240 ms):");
    all_clips_unsup("T1_Mono", &t1);
    all_clips_unsup("T2_175_350", &t2);
    all_clips_unsup("T3_MelRub", &t3);
    all_clips_unsup("T5_Legato", &t5);
    all_clips_unsup("T6_ExactLobe", &t6);
    all_clips_unsup("A1_Amp600ms", &a1_600);
    all_clips_unsup("A2_Amp175_350", &a2);

    println!("\n==========================================================================================================");
    println!("PART 1: UNCLAMPED 10 ms BLIND PULSE AUDIT (140..900 ms, ZERO >420 ms CLAMP! Astra 39f56656 & Sol 95c8b667)");
    println!("==========================================================================================================");
    let t1_600: Vec<&ClipAll> = t1.iter().filter(|c| (!c.triple && (c.step_s - 0.300).abs() < 1e-3) || (c.triple && (c.step_s - 0.200).abs() < 1e-3)).collect();
    let t2_175: Vec<&ClipAll> = t2.iter().filter(|c| (c.step_s - 0.175).abs() < 1e-3).collect();
    let t2_350: Vec<&ClipAll> = t2.iter().filter(|c| (c.step_s - 0.350).abs() < 1e-3).collect();
    let a2_175: Vec<&ClipAll> = a2.iter().filter(|c| (c.step_s - 0.175).abs() < 1e-3).collect();
    let a2_350: Vec<&ClipAll> = a2.iter().filter(|c| (c.step_s - 0.350).abs() < 1e-3).collect();
    let t3_ref: Vec<&ClipAll> = t3.iter().collect();
    let t5_ref: Vec<&ClipAll> = t5.iter().collect();
    let a1_ref: Vec<&ClipAll> = a1_600.iter().collect();

    for (name, use_mel) in [("PCM_10ms_Flux (waveform)", false), ("VoxtralMel_10ms_SpecFlux (128-bin)", true)] {
        println!("\n  --- {name} ---");
        pulse_stage_line("A1_Amp600ms RAW_PEAK", &a1_ref, use_mel, true);
        pulse_stage_line("A1_Amp600ms POST_SUB (unclmp)", &a1_ref, use_mel, false);
        pulse_stage_line("A2_Amp175ms RAW_PEAK", &a2_175, use_mel, true);
        pulse_stage_line("A2_Amp175ms POST_SUB (unclmp)", &a2_175, use_mel, false);
        pulse_stage_line("A2_Amp350ms RAW_PEAK", &a2_350, use_mel, true);
        pulse_stage_line("A2_Amp350ms POST_SUB (unclmp)", &a2_350, use_mel, false);
        pulse_stage_line("T1_EqRMS_600ms RAW_PEAK", &t1_600, use_mel, true);
        pulse_stage_line("T1_EqRMS_600ms POST_SUB", &t1_600, use_mel, false);
        pulse_stage_line("T2_EqRMS_175ms RAW_PEAK", &t2_175, use_mel, true);
        pulse_stage_line("T2_EqRMS_175ms POST_SUB", &t2_175, use_mel, false);
        pulse_stage_line("T2_EqRMS_350ms RAW_PEAK", &t2_350, use_mel, true);
        pulse_stage_line("T2_EqRMS_350ms POST_SUB", &t2_350, use_mel, false);
        pulse_stage_line("T3_EqRMS_MelRub POST_SUB", &t3_ref, use_mel, false);
        pulse_stage_line("T5_LegatoConstEnv RAW_PEAK", &t5_ref, use_mel, true);
        pulse_stage_line("T5_LegatoConstEnv POST_SUB", &t5_ref, use_mel, false);
    }

    println!("\n==========================================================================================================");
    println!("PART 2: ZERO-PARAMETER S(3*IOI) - S(2*IOI) ON EQUAL-RMS PICK-BRIGHTNESS (Blind Mel10 / Oracle / Shuf10)");
    println!("==========================================================================================================");
    println!(
        "{:<11} | {:<19} | {:<13} | {:<13} | {:<13} | {:<19} | {:<13} | {:<13}",
        "Rep", "T1_All (M10/Or/Sh)", "T1_600ms", "T1_250ms", "T2_175/350", "T3_MelRub(M10/O/S)", "T4_Irreg", "T5_Legato"
    );
    let eval_zp = |ds: &[ClipAll], r: usize, which: usize| -> (f64, f64) {
        let y: Vec<bool> = ds.iter().map(|c| c.triple).collect();
        let sc: Vec<f64> = ds.iter().map(|c| match which { 0 => c.z_mel10[r], 1 => c.z_oracle[r], _ => c.z_shuf[r] }).collect();
        acc_auc(&y, &sc)
    };
    let eval_zp_ref = |ds: &[&ClipAll], r: usize, which: usize| -> (f64, f64) {
        let y: Vec<bool> = ds.iter().map(|c| c.triple).collect();
        let sc: Vec<f64> = ds.iter().map(|c| match which { 0 => c.z_mel10[r], 1 => c.z_oracle[r], _ => c.z_shuf[r] }).collect();
        acc_auc(&y, &sc)
    };
    let t1_250: Vec<&ClipAll> = t1.iter().filter(|c| (c.step_s - 0.250).abs() < 1e-3).collect();
    for r in 0..N_REPS {
        let (a1m, _) = eval_zp(&t1, r, 0);
        let (a1o, _) = eval_zp(&t1, r, 1);
        let (a1s, _) = eval_zp(&t1, r, 2);
        let (a6m, _) = eval_zp_ref(&t1_600, r, 0);
        let (a6o, _) = eval_zp_ref(&t1_600, r, 1);
        let (a25m, _) = eval_zp_ref(&t1_250, r, 0);
        let (a25o, _) = eval_zp_ref(&t1_250, r, 1);
        let (a2m, _) = eval_zp(&t2, r, 0);
        let (a2o, _) = eval_zp(&t2, r, 1);
        let (a3m, _) = eval_zp(&t3, r, 0);
        let (a3o, _) = eval_zp(&t3, r, 1);
        let (a3s, _) = eval_zp(&t3, r, 2);
        let (a4m, _) = eval_zp(&t4, r, 0);
        let (a4o, _) = eval_zp(&t4, r, 1);
        let (a5m, _) = eval_zp(&t5, r, 0);
        let (a5o, _) = eval_zp(&t5, r, 1);
        println!(
            "{:<11} | {:4.1} / {:4.1} / {:4.1}% | {:4.1} / {:4.1}% | {:4.1} / {:4.1}% | {:4.1} / {:4.1}% | {:4.1} / {:4.1} / {:4.1}% | {:4.1} / {:4.1}% | {:4.1} / {:4.1}%",
            REP_NAMES[r],
            a1m * 100.0, a1o * 100.0, a1s * 100.0,
            a6m * 100.0, a6o * 100.0,
            a25m * 100.0, a25o * 100.0,
            a2m * 100.0, a2o * 100.0,
            a3m * 100.0, a3o * 100.0, a3s * 100.0,
            a4m * 100.0, a4o * 100.0,
            a5m * 100.0, a5o * 100.0,
        );
    }

    println!("\n==========================================================================================================");
    println!("PART 3: ZERO-SHOT LOTO RIDGE ON EQUAL-RMS PICK-BRIGHTNESS (Trained ONLY on T1 200+300 ms; Mel10 Blind)");
    println!("==========================================================================================================");
    println!(
        "{:<11} | {:<14} | {:<14} | {:<14} | {:<14} | {:<14} | {:<14} | {:<14}",
        "Rep", "M10->T1_250", "Orac->T1_250", "M10->T2_Extrap", "M10->T3_Mel250", "M10->T3_MelAll", "M10->T4_Irreg", "M10->T5_Legato"
    );
    let t3_250: Vec<&ClipAll> = t3.iter().filter(|c| (c.step_s - 0.250).abs() < 1e-3).collect();
    let t1_tr: Vec<&ClipAll> = t1.iter().filter(|c| (c.step_s - 0.250).abs() > 1e-3).collect();
    let t2_ref: Vec<&ClipAll> = t2.iter().collect();
    let t4_ref: Vec<&ClipAll> = t4.iter().collect();

    let eval_loto = |tr_all: &[&ClipAll], te_all: &[&ClipAll], r: usize, use_oracle: bool| -> (f64, f64) {
        let mut y_all = Vec::new();
        let mut s_all = Vec::new();
        for hold_t in 0..3 {
            let tr: Vec<&ClipAll> = tr_all.iter().copied().filter(|c| c.timbre != hold_t).collect();
            let te: Vec<&ClipAll> = te_all.iter().copied().filter(|c| c.timbre == hold_t).collect();
            if te.is_empty() { continue; }
            let x_tr: Vec<&[f32]> = tr.iter().map(|c| if use_oracle { c.feat_oracle[r].as_slice() } else { c.feat_mel10[r].as_slice() }).collect();
            let y_tr: Vec<bool> = tr.iter().map(|c| c.triple).collect();
            let x_te: Vec<&[f32]> = te.iter().map(|c| if use_oracle { c.feat_oracle[r].as_slice() } else { c.feat_mel10[r].as_slice() }).collect();
            let preds = fit_predict_ridge(&x_tr, &y_tr, &x_te);
            for (c, s) in te.iter().zip(preds.into_iter()) {
                y_all.push(c.triple);
                s_all.push(s);
            }
        }
        acc_auc(&y_all, &s_all)
    };

    for r in 0..N_REPS {
        let (a1, u1) = eval_loto(&t1_tr, &t1_250, r, false);
        let (a1o, u1o) = eval_loto(&t1_tr, &t1_250, r, true);
        let (a2, u2) = eval_loto(&t1_tr, &t2_ref, r, false);
        let (a3_25, u3_25) = eval_loto(&t1_tr, &t3_250, r, false);
        let (a3_all, u3_all) = eval_loto(&t1_tr, &t3_ref, r, false);
        let (a4, u4) = eval_loto(&t1_tr, &t4_ref, r, false);
        let (a5, u5) = eval_loto(&t1_tr, &t5_ref, r, false);
        println!(
            "{:<11} | {:4.1}% ({:.3})  | {:4.1}% ({:.3})  | {:4.1}% ({:.3})  | {:4.1}% ({:.3})  | {:4.1}% ({:.3})  | {:4.1}% ({:.3})  | {:4.1}% ({:.3})",
            REP_NAMES[r],
            a1 * 100.0, u1,
            a1o * 100.0, u1o,
            a2 * 100.0, u2,
            a3_25 * 100.0, u3_25,
            a3_all * 100.0, u3_all,
            a4 * 100.0, u4,
            a5 * 100.0, u5,
        );
    }

    println!("\n==========================================================================================================");
    println!("PART 4: T6 EXACT LOBE-SIGN ZERO-LEAK CONTROL (Astra e03db0c9) & PISIB/SOL PAIRED-PULSE SWAP ISOLATION");
    println!("==========================================================================================================");
    let t6_ref: Vec<&ClipAll> = t6.iter().collect();
    pulse_stage_line("T6_ExactLobe PCM_10ms POST_SUB", &t6_ref, false, false);
    pulse_stage_line("T6_ExactLobe Mel_10ms POST_SUB", &t6_ref, true, false);
    println!("  Zero-param S(3*IOI)-S(2*IOI) on T6_ExactLobe (Mel10 / Swapped / Oracle / Shuf10) & T3_MelRub (Mel10 / Swapped / Oracle):");
    for r in 0..N_REPS {
        let eval_swap = |ds: &[ClipAll]| -> (f64, f64, f64, f64) {
            let y: Vec<bool> = ds.iter().map(|c| c.triple).collect();
            let s_orig: Vec<f64> = ds.iter().map(|c| c.z_mel10[r]).collect();
            let s_swap: Vec<f64> = ds.iter().map(|c| c.z_mel10_swap[r]).collect();
            let s_orac: Vec<f64> = ds.iter().map(|c| c.z_oracle[r]).collect();
            let s_shuf: Vec<f64> = ds.iter().map(|c| c.z_shuf[r]).collect();
            (acc_auc(&y, &s_orig).0, acc_auc(&y, &s_swap).0, acc_auc(&y, &s_orac).0, acc_auc(&y, &s_shuf).0)
        };
        let (o6, sw6, or6, sh6) = eval_swap(&t6);
        let (o3, sw3, or3, _) = eval_swap(&t3);
        let (o1, sw1, or1, _) = eval_swap(&t1);
        println!(
            "  {:<11} | T6_Exact: {:5.1}/{:5.1}/{:5.1}/{:5.1}% | T1_Mono(O/Sw/Or): {:5.1}/{:5.1}/{:5.1}% | T3_MelRub(O/Sw/Or): {:5.1}/{:5.1}/{:5.1}%",
            REP_NAMES[r],
            o6 * 100.0, sw6 * 100.0, or6 * 100.0, sh6 * 100.0,
            o1 * 100.0, sw1 * 100.0, or1 * 100.0,
            o3 * 100.0, sw3 * 100.0, or3 * 100.0,
        );
    }

    println!("\nVOXTRAL_TIMBRAL_METER_OK");
    let _ = std::io::stdout().flush();
    Ok(())
}
