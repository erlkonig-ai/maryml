//! Horizon `82065a08`: Zero-Shot Tempo-Invariant Musical Meter Grouping (`2/4` vs `3/4`)
//! on Frozen Voxtral `80 ms` Frame Streams (`VoxtralMel + FastEncoder::load`, strictly
//! encoder-only, zero sampled tokens, zero extra weights, zero private audio).
//!
//! Directly attacks the `f0e8602a` failure mode where every fixed-lag `Lag24` probe collapsed to
//! `37–52%` chance on unseen `250 ms` note spacing when trained on `200 & 300 ms`.
//!
//! Incorporates Pisib (`96d00001`) and Sol (`12cc4d13`):
//! - Compares **Blind `IOI_hat`** (estimated strictly from each clip's own `80 ms` stream) side
//!   by side with **Known `IOI_true`** through the exact same recurrence readout, plus explicit
//!   pulse-finder diagnostics (`MAE`, `% within ±20 ms`, `% 2x lock`, `% 3x lock` by class,
//!   especially on the `600 ms`-matched `Duple@300ms` vs `Triple@200ms` pair).
//! - **D1 (`Exact_Pisib_144`):** `200/250/300 ms` x `3` timbres x `2` meters x `8` seeds.
//! - **D2 (`Extrap_Tempo_96`):** Strictly unseen extrapolated tempos `175 ms` (fast) & `350 ms` (slow).
//! - **D3 (`Melodic_Rubato_144`):** Paired identical pitch contour (diatonic melody), `±12 ms`
//!   human timing jitter, phase, and room reflections under BOTH `2/4` and `3/4` accents.
//! - **D4 (`Irreg_SameCount_144`, Sol `12cc4d13`):** Same note grid, timbre, room, and EXACT
//!   same loud-note count as `D1` Duple vs Triple, with accent marks irregularly permuted before
//!   synthesis (must collapse toward `50%` chance if the readout truly hears regular periodicity
//!   rather than loud-note count!).
//! - **Full-pipeline shuffled control:** Recomputes `IOI_hat` on interior-shuffled `80 ms` frames.
//! - Includes both `PCM_RMS(1)` and `RawLogMel(128)` audio references beside `Stem..PostProj`.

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
const TOK_S: f32 = 0.080;       // 80 ms per audio token
const TARGET_RMS: f32 = 0.050;  // -26 dBFS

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

fn add_guitar_note(buf: &mut [f32], start: usize, freq_hz: f32, amp: f32, decay: f32, rng: &mut Rng) {
    let period = (SR as f32 / freq_hz).max(8.0);
    let n = period.floor() as usize;
    let frac = period - n as f32;
    let mut dl = vec![0.0f32; n + 2];
    let comb = ((rng.range(0.15, 0.35) * n as f32) as usize).max(1);
    let mut raw = vec![0.0f32; n + 2];
    for v in &mut raw { *v = rng.range(-1.0, 1.0); }
    let mean: f32 = raw.iter().sum::<f32>() / raw.len() as f32;
    for i in 0..dl.len() {
        let a = raw[i] - mean;
        let b = raw[(i + comb) % raw.len()] - mean;
        dl[i] = 0.5 * (a - 0.65 * b);
    }
    let mut idx = 0usize;
    let mut prev = 0.0f32;
    for t in start..buf.len() {
        let cur = dl[idx];
        let next_i = (idx + 1) % dl.len();
        let interp = (1.0 - frac) * cur + frac * dl[next_i];
        let lp = decay * 0.5 * (interp + prev);
        prev = interp;
        dl[idx] = lp;
        idx = next_i;
        let dt = t - start;
        let env = if dt < 48 { dt as f32 / 48.0 } else { 1.0 };
        buf[t] += amp * env * interp;
    }
}

fn add_piano_note(buf: &mut [f32], start: usize, freq_hz: f32, amp: f32, dur_s: f32, rng: &mut Rng) {
    let inharm = 0.00035f32;
    let mut phases = [0.0f32; 8];
    for p in &mut phases { *p = rng.range(0.0, 2.0 * PI); }
    let weights = [1.00f32, 0.68, 0.42, 0.28, 0.16, 0.10, 0.06, 0.03];
    for t in start..buf.len() {
        let sec = (t - start) as f32 / SR as f32;
        if sec > dur_s { break; }
        let atk = (sec / 0.008).min(1.0);
        let rel = if sec > dur_s - 0.06 { ((dur_s - sec) / 0.06).max(0.0) } else { 1.0 };
        let mut s = 0.0f32;
        for (h_idx, &w) in weights.iter().enumerate() {
            let k = (h_idx + 1) as f32;
            let fk = k * freq_hz * (1.0 + inharm * k * k).sqrt();
            if fk >= 0.46 * SR as f32 { break; }
            let tau = (1.15 / (1.0 + 0.55 * (k - 1.0))).max(0.12);
            s += w * (-sec / tau).exp() * (2.0 * PI * fk * sec + phases[h_idx]).sin();
        }
        buf[t] += amp * atk * rel * s;
    }
}

fn add_wood_knock(buf: &mut [f32], start: usize, f_res: f32, amp: f32, rng: &mut Rng) {
    let f2 = f_res * rng.range(1.65, 2.15);
    let f3 = f_res * rng.range(2.8, 3.4);
    for t in start..buf.len() {
        let sec = (t - start) as f32 / SR as f32;
        if sec > 0.14 { break; }
        let thump = (-sec / 0.014).exp() * (2.0 * PI * f_res * sec).sin()
            + 0.55 * (-sec / 0.008).exp() * (2.0 * PI * f2 * sec).sin()
            + 0.30 * (-sec / 0.004).exp() * (2.0 * PI * f3 * sec).sin()
            + 0.25 * (-sec / 0.003).exp() * rng.gauss();
        buf[t] += amp * thump;
    }
}

/// Render a note sequence given exact note times, pitches/freqs, accent mask, and shared room.
fn render_note_sequence(
    timbre: usize,
    step_s: f32,
    times_s: &[f32],
    midis: &[f32],
    f_wood: f32,
    accents: &[bool],
    rm: RoomSpec,
    note_seed: u64,
) -> Vec<f32> {
    let mut buf = vec![0.0f32; CLIP_LEN];
    let mut nrng = Rng::new(note_seed);
    let decay = (step_s * 0.85).min(0.26);
    for k in 0..times_s.len() {
        let st = (times_s[k].max(0.0) * SR as f32) as usize;
        if st >= CLIP_LEN { break; }
        let amp = if accents[k] { 1.0 } else { 0.42 };
        let hz = midi_to_hz(midis[k]);
        match timbre {
            0 => add_guitar_note(&mut buf, st, hz, amp, 0.990, &mut nrng),
            1 => add_piano_note(&mut buf, st, hz, amp, decay, &mut nrng),
            _ => add_wood_knock(&mut buf, st, f_wood * (hz / midi_to_hz(midis[0])).powf(0.25), amp, &mut nrng),
        }
    }
    apply_room_and_lock(&buf, rm)
}

/// Generate a paired Duple + Triple clip with IDENTICAL note grid, pitches, jitter, timbre, and room.
/// If `irregular` is true (Sol `12cc4d13`), keeps the EXACT same loud-note count as Duple / Triple
/// while shuffling accent marks irregularly (clumped/aperiodic) before synthesis.
fn synth_paired_clips(
    timbre: usize,
    step_s: f32,
    melodic_rubato: bool,
    irregular: bool,
    rng: &mut Rng,
) -> (Vec<f32>, Vec<f32>) {
    let phase_s = rng.range(0.06, 0.22);
    let root = rng.range(50.0, 62.0).round();
    let f_wood = rng.range(360.0, 520.0);
    let scale = [0.0f32, 2.0, 4.0, 5.0, 7.0, 9.0, 11.0, 12.0];
    let mut times_s = Vec::new();
    let mut midis = Vec::new();
    let mut k = 0usize;
    let mut deg = (rng.next_u64() as usize) % scale.len();
    loop {
        let base_t = phase_s + k as f32 * step_s;
        if base_t > 2.24 { break; }
        let jitter = if melodic_rubato { rng.range(-0.012, 0.012) } else { 0.0 };
        times_s.push((base_t + jitter).max(0.01));
        if melodic_rubato {
            // Walk diatonic melody with random steps (-2..=+2) so pitch changes every note!
            let delta = ((rng.next_u64() % 4) as isize) - 2;
            let step_d = if delta >= 0 { delta + 1 } else { delta }; // never 0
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
        // Same-count irregular accent placement (Sol 12cc4d13):
        // permute accent marks until neither 2-periodic nor 3-periodic (clumped/aperiodic).
        let make_irreg = |mask: &[bool], rng: &mut Rng| -> Vec<bool> {
            let count = mask.iter().filter(|&&b| b).count();
            let mut best = vec![false; mask.len()];
            // Score regularity = max(|r2|, |r3|); sample 64 permutations with exact same count & pick least periodic
            let mut best_reg = f32::INFINITY;
            let mut idxs: Vec<usize> = (0..mask.len()).collect();
            for _ in 0..64 {
                for i in (1..idxs.len()).rev() {
                    let j = (rng.next_u64() as usize) % (i + 1);
                    idxs.swap(i, j);
                }
                let mut cand = vec![false; mask.len()];
                for &idx in idxs.iter().take(count) { cand[idx] = true; }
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
    let pcm_dup = render_note_sequence(timbre, step_s, &times_s, &midis, f_wood, &acc_dup, rm, note_seed);
    let pcm_trp = render_note_sequence(timbre, step_s, &times_s, &midis, f_wood, &acc_trp, rm, note_seed);
    (pcm_dup, pcm_trp)
}

// ---------------------------------------------------------------------------
// Beat-relative onset-normalized recurrence & blind IOI estimator
// ---------------------------------------------------------------------------

/// Sol's equal-area integer-lag kernel (`84bc3e98`): constant total weight `2.0` across all
/// fractional lags `q` (`0.5 S(4) + S(5) + 0.5 S(6)` at integer `q=5`; `S(7) + S(8)` at half-
/// integer `q=7.5`), eliminating Astra's (`ab0a0edc`) half-frame interpolation bias at `200/250 ms`.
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

/// Blindly estimate fundamental inter-onset interval `IOI_hat` (in 80 ms frames) from `10 ms`
/// (`100 Hz`, 160 samples/frame — matching `VoxtralMel`'s native pre-downsample frame rate!)
/// PCM onset flux using Sol's equal-area kernel (`84bc3e98`) + sub-harmonic fundamental descent.
/// If `shuffle_seed` is `Some(seed)`, shuffles interior `10 ms` frames first (full-pipeline null).
fn estimate_ioi_from_10ms_pcm(pcm: &[f32], shuffle_seed: Option<u64>) -> f64 {
    let hop = 160usize; // 10 ms @ 16 kHz (native VoxtralMel frame stride!)
    let n = pcm.len() / hop;
    if n < 40 {
        return 3.0;
    }
    let mut env = vec![0.0f64; n];
    for t in 0..n {
        let s0 = t * hop;
        let s1 = s0 + hop;
        let r = (pcm[s0..s1].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / hop as f64).sqrt();
        env[t] = (1.0 + 40.0 * r).ln(); // log-compressed envelope (standard onset strength)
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
    let mu_f = flux.iter().sum::<f64>() / n as f64;
    let fc: Vec<f64> = flux.iter().map(|&v| v - mu_f).collect();
    let var_f = (fc.iter().map(|&v| v * v).sum::<f64>() / n as f64).max(1e-12);

    // Exact integer lags 10..=95 (100..950 ms at 10 ms resolution)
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

    // Find global peak in [14..=90] (140..900 ms) using Sol's equal-area smoothing across 10 ms bins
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
    let mut est_10ms = best_l as f64;

    // Sub-harmonic fundamental descent: check 1/3 and 1/2 lag (within ±20 ms = ±2 bins)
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
    if est_10ms / 3.0 >= 14.0 {
        let (t3, v3) = local_peak_near(est_10ms / 3.0);
        if v3 > 0.08 && v3 >= 0.30 * peak_v {
            est_10ms = t3;
        }
    }
    if est_10ms / 2.0 >= 14.0 {
        let (t2, v2) = local_peak_near(est_10ms / 2.0);
        if v2 > 0.08 && v2 >= 0.30 * peak_v {
            est_10ms = t2;
        }
    }
    if est_10ms > 42.0 {
        let mut bl = 25usize;
        let mut bv = f64::NEG_INFINITY;
        for l in 14..=42usize.min(max_k) {
            let v = eval_equal_area(&ac, l as f64);
            if v > bv {
                bv = v;
                bl = l;
            }
        }
        est_10ms = bl as f64;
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
    est_10ms / 8.0 // convert 10 ms frames -> 80 ms Voxtral token units!
}

/// Blindly estimate fundamental inter-onset interval `IOI_hat` (in 80 ms frames) from `frames`
/// ordered by `perm`, using integer-lag onset-flux autocorrelation queried with Sol's equal-area
/// kernel (`84bc3e98`) + sub-harmonic fundamental selection.
fn estimate_ioi_frames(frames: &[f32], perm: &[usize], dim: usize) -> f64 {
    let n = perm.len();
    if n < 8 {
        return 3.0;
    }
    let mut energies = vec![0.0f64; n];
    let mut norms = vec![0.0f64; n];
    for (k, &t) in perm.iter().enumerate() {
        let r = &frames[t * dim..(t + 1) * dim];
        let s2: f64 = r.iter().map(|&v| (v as f64) * (v as f64)).sum();
        energies[k] = s2.sqrt();
        norms[k] = s2.sqrt().max(1e-8);
    }
    let mu_e = (energies.iter().sum::<f64>() / n as f64).max(1e-8);
    let mut flux = vec![0.0f64; n];
    for k in 1..n {
        let de = ((energies[k] - energies[k - 1]) / mu_e).max(0.0);
        let r_prev = &frames[perm[k - 1] * dim..(perm[k - 1] + 1) * dim];
        let r_cur = &frames[perm[k] * dim..(perm[k] + 1) * dim];
        let dot: f64 = r_prev.iter().zip(r_cur).map(|(&a, &b)| a as f64 * b as f64).sum();
        let cdist = (1.0 - dot / (norms[k - 1] * norms[k])).max(0.0);
        flux[k] = de + if dim > 1 { cdist } else { 0.0 };
    }
    let mu_f = flux.iter().sum::<f64>() / n as f64;
    let fc: Vec<f64> = flux.iter().map(|&v| v - mu_f).collect();
    let var_f = (fc.iter().map(|&v| v * v).sum::<f64>() / n as f64).max(1e-12);

    // Precompute exact integer-lag flux autocorrelation for lags 1..=12
    let max_k = 12usize.min(n.saturating_sub(3));
    let mut ac_int = vec![0.0f64; max_k + 1];
    for lag in 1..=max_k {
        let cnt = n - lag;
        let mut s = 0.0;
        for t in 0..cnt {
            s += fc[t] * fc[t + lag];
        }
        ac_int[lag] = s / (cnt as f64 * var_f);
    }

    // Evaluate Sol's equal-area kernel across tau in [1.60 .. 8.50] frames (128..680 ms, step 0.05)
    let tau_min = 1.60f64;
    let tau_max = 8.50f64;
    let step = 0.05f64;
    let m = ((tau_max - tau_min) / step).round() as usize + 1;
    let mut taus = Vec::with_capacity(m);
    let mut ac = Vec::with_capacity(m);
    for idx in 0..m {
        let tau = tau_min + idx as f64 * step;
        taus.push(tau);
        ac.push(eval_equal_area(&ac_int, tau));
    }

    // Also inspect note-period range [1.80 .. 5.00] frames (144..400 ms) first.
    // Find global peak in [1.80 .. 8.00], then check if half-lag or third-lag has a strong local peak!
    let eval_at = |target_tau: f64| -> (f64, f64) {
        let mut best_v = f64::NEG_INFINITY;
        let mut best_t = target_tau;
        for i in 1..(m - 1) {
            if (taus[i] - target_tau).abs() <= 0.35 && ac[i] >= ac[i - 1] && ac[i] >= ac[i + 1] {
                if ac[i] > best_v {
                    best_v = ac[i];
                    best_t = taus[i];
                }
            }
        }
        if best_v.is_finite() {
            (best_t, best_v)
        } else {
            let idx = (((target_tau - tau_min) / step).round() as isize).clamp(0, m as isize - 1) as usize;
            (taus[idx], ac[idx])
        }
    };

    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for i in 1..(m - 1) {
        if taus[i] >= 1.80 && taus[i] <= 8.00 && ac[i] >= ac[i - 1] && ac[i] >= ac[i + 1] && ac[i] > best_v {
            best_v = ac[i];
            best_i = i;
        }
    }
    let mut tau_est = if best_v.is_finite() { taus[best_i] } else { 3.0 };
    let peak_v = if best_v.is_finite() { best_v } else { 0.0 };

    // Octave / sub-harmonic disambiguation: if tau_est / 3 or tau_est / 2 is in [1.80 .. 4.80]
    // and holds a positive local peak >= 0.35 * peak_v, descend to the true note-rate fundamental!
    if tau_est / 3.0 >= 1.80 {
        let (t3, v3) = eval_at(tau_est / 3.0);
        if v3 > 0.05 && v3 >= 0.35 * peak_v {
            tau_est = t3;
        }
    }
    if tau_est / 2.0 >= 1.80 {
        let (t2, v2) = eval_at(tau_est / 2.0);
        if v2 > 0.05 && v2 >= 0.35 * peak_v {
            tau_est = t2;
        }
    }
    // Clamp strictly into plausible note spacing [1.80 .. 5.00] (144..400 ms)
    if tau_est > 5.00 {
        let mut bi = 0;
        let mut bv = f64::NEG_INFINITY;
        for i in 1..(m - 1) {
            if taus[i] >= 1.80 && taus[i] <= 5.00 && ac[i] > bv {
                bv = ac[i];
                bi = i;
            }
        }
        tau_est = taus[bi];
    }
    tau_est
}

/// Beat-relative recurrence features at multiples `[1.0, 1.5, 2.0, 2.5, 3.0, 4.0] * ioi_frames`
/// using Sol's equal-area integer-lag kernel (`84bc3e98`) to eliminate Astra's (`ab0a0edc`)
/// half-frame interpolation bias.
/// Returns `(zero_param_score_comb, naive_interp_score_comb, feat12)`.
/// Sign convention: `> 0` predicts Triple (`3/4`), `< 0` predicts Duple (`2/4`) -> i.e. `S(3) - S(2)`.
fn beat_relative_recurrence(frames: &[f32], perm: &[usize], dim: usize, ioi: f64) -> (f64, f64, Vec<f32>) {
    let n = perm.len();
    let mut energies = vec![0.0f64; n];
    for (k, &t) in perm.iter().enumerate() {
        let r = &frames[t * dim..(t + 1) * dim];
        let s2: f64 = r.iter().map(|&v| (v as f64) * (v as f64)).sum();
        energies[k] = s2.sqrt();
    }
    let mu_e = energies.iter().sum::<f64>() / n as f64;
    let ec: Vec<f64> = energies.iter().map(|&e| e - mu_e).collect();
    let var_e = (ec.iter().map(|&v| v * v).sum::<f64>() / n as f64).max(1e-12);

    // Frame-centered vectors for mean-removed cosine self-similarity (removes DC background!)
    let mut mean_v = vec![0.0f64; dim];
    for &t in perm {
        let r = &frames[t * dim..(t + 1) * dim];
        for d in 0..dim { mean_v[d] += r[d] as f64; }
    }
    for d in 0..dim { mean_v[d] /= n as f64; }
    let mut centered = vec![0.0f32; n * dim];
    let mut c_norms = vec![0.0f64; n];
    for (k, &t) in perm.iter().enumerate() {
        let r = &frames[t * dim..(t + 1) * dim];
        let mut s2 = 0.0f64;
        for d in 0..dim {
            let v = r[d] as f64 - mean_v[d];
            centered[k * dim + d] = v as f32;
            s2 += v * v;
        }
        c_norms[k] = s2.sqrt().max(1e-8);
    }

    // Precompute exact integer-lag cosine & energy autocorrelations for k = 1..=20
    let max_k = 20usize.min(n.saturating_sub(2));
    let mut int_cos = vec![0.0f64; max_k + 1];
    let mut int_eng = vec![0.0f64; max_k + 1];
    for lag in 1..=max_k {
        let cnt = n - lag;
        let mut se = 0.0;
        let mut sc = 0.0;
        for t in 0..cnt {
            se += ec[t] * ec[t + lag];
            let a = &centered[t * dim..(t + 1) * dim];
            let b = &centered[(t + lag) * dim..(t + lag + 1) * dim];
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            sc += dot / (c_norms[t] * c_norms[t + lag]);
        }
        int_eng[lag] = se / (cnt as f64 * var_e);
        int_cos[lag] = sc / cnt as f64;
    }

    let mults = [1.0f64, 1.5, 2.0, 2.5, 3.0, 4.0];
    let mut s_cos = [0.0f64; 6];
    let mut s_eng = [0.0f64; 6];
    for (mi, &mult) in mults.iter().enumerate() {
        let q = mult * ioi;
        s_cos[mi] = eval_equal_area(&int_cos, q);
        s_eng[mi] = eval_equal_area(&int_eng, q);
    }

    // Positive score => Triple (3/4): S(3.0) - S(2.0) under Sol's equal-area kernel
    let z_cos = s_cos[4] - s_cos[2];
    let z_eng = s_eng[4] - s_eng[2];
    let z_comb = if dim > 1 { 0.5 * (z_cos + z_eng) } else { z_eng };

    // Naive linear-interpolated comparison (Astra ab0a0edc diagnostic)
    let interp_k = |arr: &[f64], q: f64| -> f64 {
        let lo = (q.floor() as usize).clamp(1, max_k);
        let hi = (lo + 1).min(max_k);
        let f = (q - lo as f64).clamp(0.0, 1.0);
        (1.0 - f) * arr[lo] + f * arr[hi]
    };
    let nz_cos = interp_k(&int_cos, 3.0 * ioi) - interp_k(&int_cos, 2.0 * ioi);
    let nz_eng = interp_k(&int_eng, 3.0 * ioi) - interp_k(&int_eng, 2.0 * ioi);
    let z_naive = if dim > 1 { 0.5 * (nz_cos + nz_eng) } else { nz_eng };

    let mut feat12 = Vec::with_capacity(12);
    for mi in 0..6 {
        feat12.push(s_cos[mi] as f32);
        feat12.push(s_eng[mi] as f32);
    }
    (z_comb, z_naive, feat12)
}

fn lag24_abs(frames: &[f32], perm: &[usize], dim: usize) -> Vec<f32> {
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
    let mut out = vec![0.0f32; 24];
    for lag in 1..=12usize {
        if n <= lag { continue; }
        let cnt = (n - lag) as f64;
        let mut e_ac = 0.0f64;
        let mut c_ac = 0.0f64;
        for k in 0..(n - lag) {
            e_ac += (energies[k] - mu_e) * (energies[k + lag] - mu_e);
            let a = &frames[perm[k] * dim..(perm[k] + 1) * dim];
            let b = &frames[perm[k + lag] * dim..(perm[k + lag] + 1) * dim];
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            c_ac += dot / (norms[k] * norms[k + lag]);
        }
        out[lag - 1] = (e_ac / (cnt * var_e)) as f32;
        out[12 + lag - 1] = (c_ac / cnt) as f32;
    }
    out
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
    // Per rep (0..9):
    ioi_hat: [f64; N_REPS],
    ioi_hat_10ms: f64,
    z_blind: [f64; N_REPS],
    z_blind10: [f64; N_REPS],
    z_oracle: [f64; N_REPS],
    z_oracle_naive: [f64; N_REPS],
    z_shuf: [f64; N_REPS],
    z_shuf10: [f64; N_REPS],
    feat12_blind: [Vec<f32>; N_REPS],
    feat12_blind10: [Vec<f32>; N_REPS],
    feat12_oracle: [Vec<f32>; N_REPS],
    feat12_shuf: [Vec<f32>; N_REPS],
    feat12_shuf10: [Vec<f32>; N_REPS],
    lag24_true: [Vec<f32>; N_REPS],
}

fn extract_clip(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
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

    // 0: Pure 80 ms PCM RMS (1-dim waveform envelope reference)
    let mut pcm_rms = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let s0 = t * SAMPLES_PER_TOK;
        let s1 = (s0 + SAMPLES_PER_TOK).min(pcm.len());
        let r = (pcm[s0..s1].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / (s1 - s0).max(1) as f64)
            .sqrt() as f32;
        pcm_rms.push(r);
    }

    // 1: RawLogMel (128-dim, 80 ms)
    let mel_stride = 2 * DOWNSAMPLE;
    let mel_t = mel.swap_dims(1, 2);
    let mel_tok_n = n_tok.min(t_mel.saturating_sub(N_LEFT_PAD_TOKENS * mel_stride) / mel_stride).max(1);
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

    let ioi_true = step_s as f64 / TOK_S as f64;
    let shuf_seed = (pcm[0].to_bits() as u64) ^ ((pcm[1000].to_bits() as u64) << 17) ^ 0x51A7;
    let ioi_hat_10ms = estimate_ioi_from_10ms_pcm(pcm, None);
    let ioi_shuf_10ms = estimate_ioi_from_10ms_pcm(pcm, Some(shuf_seed ^ 0x10B5));
    let mut ioi_hat = [0.0f64; N_REPS];
    let mut z_blind = [0.0f64; N_REPS];
    let mut z_blind10 = [0.0f64; N_REPS];
    let mut z_oracle = [0.0f64; N_REPS];
    let mut z_oracle_naive = [0.0f64; N_REPS];
    let mut z_shuf = [0.0f64; N_REPS];
    let mut z_shuf10 = [0.0f64; N_REPS];
    let mut f12_b: Vec<Vec<f32>> = Vec::with_capacity(N_REPS);
    let mut f12_b10: Vec<Vec<f32>> = Vec::with_capacity(N_REPS);
    let mut f12_o: Vec<Vec<f32>> = Vec::with_capacity(N_REPS);
    let mut f12_s: Vec<Vec<f32>> = Vec::with_capacity(N_REPS);
    let mut f12_s10: Vec<Vec<f32>> = Vec::with_capacity(N_REPS);
    let mut l24_t: Vec<Vec<f32>> = Vec::with_capacity(N_REPS);

    for (ri, (fr, nt, dim)) in raw_list.into_iter().enumerate() {
        let id_perm: Vec<usize> = (0..nt).collect();
        let mut perm = id_perm.clone();
        if nt > 3 {
            let mut prng = Rng::new(shuf_seed ^ (ri as u64).wrapping_mul(0x9E37));
            for i in (2..nt - 1).rev() {
                let j = 1 + (prng.next_u64() as usize % i);
                perm.swap(i, j);
            }
        }
        let est = estimate_ioi_frames(&fr, &id_perm, dim);
        let est_shuf = estimate_ioi_frames(&fr, &perm, dim);
        ioi_hat[ri] = est;
        let (zb, _, fb) = beat_relative_recurrence(&fr, &id_perm, dim, est);
        let (zb10, _, fb10) = beat_relative_recurrence(&fr, &id_perm, dim, ioi_hat_10ms);
        let (zo, zon, fo) = beat_relative_recurrence(&fr, &id_perm, dim, ioi_true);
        let (zs, _, fs) = beat_relative_recurrence(&fr, &perm, dim, est_shuf);
        let (zs10, _, fs10) = beat_relative_recurrence(&fr, &perm, dim, ioi_shuf_10ms);
        z_blind[ri] = zb;
        z_blind10[ri] = zb10;
        z_oracle[ri] = zo;
        z_oracle_naive[ri] = zon;
        z_shuf[ri] = zs;
        z_shuf10[ri] = zs10;
        f12_b.push(fb);
        f12_b10.push(fb10);
        f12_o.push(fo);
        f12_s.push(fs);
        f12_s10.push(fs10);
        l24_t.push(lag24_abs(&fr, &id_perm, dim));
    }

    ClipAll {
        timbre,
        step_s,
        triple,
        ioi_hat,
        ioi_hat_10ms,
        z_blind,
        z_blind10,
        z_oracle,
        z_oracle_naive,
        z_shuf,
        z_shuf10,
        feat12_blind: f12_b.try_into().unwrap(),
        feat12_blind10: f12_b10.try_into().unwrap(),
        feat12_oracle: f12_o.try_into().unwrap(),
        feat12_shuf: f12_s.try_into().unwrap(),
        feat12_shuf10: f12_s10.try_into().unwrap(),
        lag24_true: l24_t.try_into().unwrap(),
    }
}

// ---------------------------------------------------------------------------
// Exact LOO Ridge Classifier & Evaluation Helpers
// ---------------------------------------------------------------------------
fn cholesky_inv(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j { s -= l[i * n + k] * l[j * n + k]; }
            l[i * n + j] = if i == j { s.max(1e-12).sqrt() } else { s / l[j * n + j] };
        }
    }
    let mut inv = vec![0.0f64; n * n];
    for col in 0..n {
        let mut y = vec![0.0f64; n];
        for i in 0..n {
            let mut s = if i == col { 1.0 } else { 0.0 };
            for k in 0..i { s -= l[i * n + k] * y[k]; }
            y[i] = s / l[i * n + i];
        }
        let mut x = vec![0.0f64; n];
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in (i + 1)..n { s -= l[k * n + i] * x[k]; }
            x[i] = s / l[i * n + i];
            inv[i * n + col] = x[i];
        }
    }
    inv
}

fn fit_predict_ridge(x_tr: &[&[f32]], y_tr: &[bool], x_te: &[&[f32]]) -> Vec<f64> {
    let n_tr = x_tr.len();
    let n_te = x_te.len();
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
            let mut s = 0.0;
            for f in 0..d { s += z_tr[i][f] * z_tr[j][f]; }
            k_tr[i * n_tr + j] = s * inv_d;
            k_tr[j * n_tr + i] = s * inv_d;
        }
    }
    let mut k_te = vec![0.0f64; n_te * n_tr];
    for i in 0..n_te {
        for j in 0..n_tr {
            let mut s = 0.0;
            for f in 0..d { s += z_te[i][f] * z_tr[j][f]; }
            k_te[i * n_tr + j] = s * inv_d;
        }
    }
    let yv: Vec<f64> = y_tr.iter().map(|&b| if b { 1.0 } else { -1.0 }).collect();
    let lambdas = [1e-3, 1e-2, 1e-1, 1.0, 10.0];
    let mut best_loo = f64::INFINITY;
    let mut best_alpha = vec![0.0f64; n_tr];
    for &lam in &lambdas {
        let mut a = k_tr.clone();
        for i in 0..n_tr { a[i * n_tr + i] += lam; }
        let a_inv = cholesky_inv(&a, n_tr);
        let mut alpha = vec![0.0f64; n_tr];
        let mut loo = 0.0;
        for i in 0..n_tr {
            let diag = a_inv[i * n_tr + i].max(1e-12);
            let mut s = 0.0;
            for j in 0..n_tr { s += a_inv[i * n_tr + j] * yv[j]; }
            alpha[i] = s;
            let e = s / diag;
            loo += e * e;
        }
        if loo < best_loo {
            best_loo = loo;
            best_alpha = alpha;
        }
    }
    let mut out = vec![0.0f64; n_te];
    for i in 0..n_te {
        let mut s = 0.0;
        for j in 0..n_tr { s += k_te[i * n_tr + j] * best_alpha[j]; }
        out[i] = s;
    }
    out
}

fn acc_auc(y: &[bool], scores: &[f64]) -> (f64, f64) {
    let mut ok = 0usize;
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for (&yt, &s) in y.iter().zip(scores) {
        if (s >= 0.0) == yt { ok += 1; }
        if yt { pos.push(s); } else { neg.push(s); }
    }
    let mut w = 0.0;
    for &p in &pos {
        for &n in &neg {
            if p > n { w += 1.0; } else if (p - n).abs() < 1e-12 { w += 0.5; }
        }
    }
    (100.0 * ok as f64 / y.len().max(1) as f64, w / (pos.len() * neg.len()).max(1) as f64)
}

fn pulse_audit(lbl: &str, clips: &[ClipAll], rep_idx: usize) {
    let mut mae_ms = 0.0;
    let mut ok20 = 0usize;
    let mut lock2_dup = 0usize;
    let mut lock2_trp = 0usize;
    let mut lock3_dup = 0usize;
    let mut lock3_trp = 0usize;
    let mut n_dup = 0usize;
    let mut n_trp = 0usize;
    for c in clips {
        let est_ms = c.ioi_hat[rep_idx] * 80.0;
        let true_ms = c.step_s as f64 * 1000.0;
        mae_ms += (est_ms - true_ms).abs();
        if (est_ms - true_ms).abs() <= 20.0 { ok20 += 1; }
        let ratio = est_ms / true_ms;
        if c.triple {
            n_trp += 1;
            if (ratio - 2.0).abs() <= 0.18 { lock2_trp += 1; }
            if (ratio - 3.0).abs() <= 0.22 { lock3_trp += 1; }
        } else {
            n_dup += 1;
            if (ratio - 2.0).abs() <= 0.18 { lock2_dup += 1; }
            if (ratio - 3.0).abs() <= 0.22 { lock3_dup += 1; }
        }
    }
    println!(
        "  {:<18} {:<12} | MAE={:5.1}ms | ±20ms={:3}/{:3} ({:5.1}%) | 2xLock(D/T)={:2}/{:2} | 3xLock(D/T)={:2}/{:2}",
        lbl,
        REP_NAMES[rep_idx],
        mae_ms / clips.len().max(1) as f64,
        ok20,
        clips.len(),
        100.0 * ok20 as f64 / clips.len().max(1) as f64,
        lock2_dup, lock2_trp,
        lock3_dup, lock3_trp,
    );
    let _ = (n_dup, n_trp);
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

    let mut rng = Rng::new(20261216_1225);
    let mut build_ds = |steps: &[f32], melodic: bool, irreg: bool| -> Vec<ClipAll> {
        let mut ds = Vec::new();
        for timbre in 0..3 {
            for &step_s in steps {
                for _seed in 0..8 {
                    let (p_dup, p_trp) = synth_paired_clips(timbre, step_s, melodic, irreg, &mut rng);
                    ds.push(extract_clip(&mel_ex, &encoder, &device, &p_dup, timbre, step_s, false));
                    ds.push(extract_clip(&mel_ex, &encoder, &device, &p_trp, timbre, step_s, true));
                }
            }
        }
        ds
    };

    let t_ext = Instant::now();
    let d1_pisib = build_ds(&[0.200, 0.250, 0.300], false, false);
    let d2_extrap = build_ds(&[0.175, 0.350], false, false);
    let d3_melodic = build_ds(&[0.200, 0.250, 0.300], true, false);
    let d4_irreg = build_ds(&[0.200, 0.250, 0.300], false, true);
    println!(
        "EXTRACTED_ALL_DATASETS total_clips={} elapsed_s={:.1}",
        d1_pisib.len() + d2_extrap.len() + d3_melodic.len() + d4_irreg.len(),
        t_ext.elapsed().as_secs_f64()
    );

    // -----------------------------------------------------------------------
    // 1. PULSE-FINDER AUDIT (Pisib 96d00001 + Sol 12cc4d13)
    // -----------------------------------------------------------------------
    println!("\n==========================================================================================================");
    println!("PART 1: BLIND PULSE-FINDER AUDIT (IOI_hat vs true step_s; 2x/3x lock counts by class Duple/Triple)");
    println!("==========================================================================================================");
    let d1_600ms: Vec<ClipAll> = d1_pisib
        .iter()
        .filter(|c| (!c.triple && (c.step_s - 0.300).abs() < 1e-4) || (c.triple && (c.step_s - 0.200).abs() < 1e-4))
        .map(|c| ClipAll {
            timbre: c.timbre, step_s: c.step_s, triple: c.triple, ioi_hat: c.ioi_hat,
            ioi_hat_10ms: c.ioi_hat_10ms,
            z_blind: c.z_blind, z_blind10: c.z_blind10, z_oracle: c.z_oracle,
            z_oracle_naive: c.z_oracle_naive, z_shuf: c.z_shuf, z_shuf10: c.z_shuf10,
            feat12_blind: c.feat12_blind.clone(), feat12_blind10: c.feat12_blind10.clone(),
            feat12_oracle: c.feat12_oracle.clone(), feat12_shuf: c.feat12_shuf.clone(),
            feat12_shuf10: c.feat12_shuf10.clone(), lag24_true: c.lag24_true.clone(),
        })
        .collect();
    let pulse_audit_10ms = |lbl: &str, clips: &[ClipAll]| {
        let mut mae_ms = 0.0;
        let mut ok20 = 0usize;
        let mut l2d = 0usize;
        let mut l2t = 0usize;
        let mut l3d = 0usize;
        let mut l3t = 0usize;
        for c in clips {
            let est_ms = c.ioi_hat_10ms * 80.0;
            let true_ms = c.step_s as f64 * 1000.0;
            mae_ms += (est_ms - true_ms).abs();
            if (est_ms - true_ms).abs() <= 20.0 { ok20 += 1; }
            let r = est_ms / true_ms;
            if c.triple {
                if (r - 2.0).abs() <= 0.18 { l2t += 1; }
                if (r - 3.0).abs() <= 0.22 { l3t += 1; }
            } else {
                if (r - 2.0).abs() <= 0.18 { l2d += 1; }
                if (r - 3.0).abs() <= 0.22 { l3d += 1; }
            }
        }
        println!(
            "  {:<18} {:<12} | MAE={:5.1}ms | ±20ms={:3}/{:3} ({:5.1}%) | 2xLock(D/T)={:2}/{:2} | 3xLock(D/T)={:2}/{:2}",
            lbl, "PCM_10ms", mae_ms / clips.len() as f64, ok20, clips.len(),
            100.0 * ok20 as f64 / clips.len() as f64, l2d, l2t, l3d, l3t
        );
    };
    pulse_audit_10ms("D1_Pisib(144)", &d1_pisib);
    pulse_audit_10ms("D1_600ms(48)", &d1_600ms);
    pulse_audit_10ms("D2_Extrap(96)", &d2_extrap);
    pulse_audit_10ms("D3_Melodic(144)", &d3_melodic);
    for ri in [0, 1, 2, 4, 5, 6] {
        pulse_audit("D1_Pisib(144)", &d1_pisib, ri);
        pulse_audit("D1_600ms(48)", &d1_600ms, ri);
        pulse_audit("D2_Extrap(96)", &d2_extrap, ri);
        pulse_audit("D3_Melodic(144)", &d3_melodic, ri);
    }

    // -----------------------------------------------------------------------
    // 2. ZERO-PARAMETER S(3*IOI) - S(2*IOI) TABLE (ZERO TRAINING DATA!)
    // -----------------------------------------------------------------------
    println!("\n==========================================================================================================");
    println!("PART 2: ZERO-PARAMETER BEAT-RELATIVE RECURRENCE S(3*IOI) - S(2*IOI) (Blind vs Oracle IOI vs Shuffled vs Irreg)");
    println!("==========================================================================================================");
    println!("  Rep         | D1_All(144) B/O/Sh | D1_600ms(48) B/O | D1_250ms(48) B/O | D2_Extrap(96) B/O | D3_Melod(144) B/O/Sh | D4_Irreg(144) B/O");
    for ri in 0..N_REPS {
        let eval_z = |ds: &[ClipAll], mode: usize| -> (f64, f64) {
            let y: Vec<bool> = ds.iter().map(|c| c.triple).collect();
            let s: Vec<f64> = ds
                .iter()
                .map(|c| match mode { 0 => c.z_blind[ri], 1 => c.z_oracle[ri], _ => c.z_shuf[ri] })
                .collect();
            acc_auc(&y, &s)
        };
        let d1_250: Vec<&ClipAll> = d1_pisib.iter().filter(|c| (c.step_s - 0.250).abs() < 1e-4).collect();
        let eval_z_ref = |ds: &[&ClipAll], mode: usize| -> f64 {
            let y: Vec<bool> = ds.iter().map(|c| c.triple).collect();
            let s: Vec<f64> = ds.iter().map(|c| if mode == 0 { c.z_blind[ri] } else { c.z_oracle[ri] }).collect();
            acc_auc(&y, &s).0
        };
        let (a1b, _) = eval_z(&d1_pisib, 0);
        let (a1o, _) = eval_z(&d1_pisib, 1);
        let (a1s, _) = eval_z(&d1_pisib, 2);
        let (a6b, _) = eval_z(&d1_600ms, 0);
        let (a6o, _) = eval_z(&d1_600ms, 1);
        let a25b = eval_z_ref(&d1_250, 0);
        let a25o = eval_z_ref(&d1_250, 1);
        let (a2b, _) = eval_z(&d2_extrap, 0);
        let (a2o, _) = eval_z(&d2_extrap, 1);
        let (a3b, _) = eval_z(&d3_melodic, 0);
        let (a3o, _) = eval_z(&d3_melodic, 1);
        let (a3s, _) = eval_z(&d3_melodic, 2);
        let (a4b, _) = eval_z(&d4_irreg, 0);
        let (a4o, _) = eval_z(&d4_irreg, 1);
        println!(
            "  {:<11} | {:4.1}/{:4.1}/{:4.1}% | {:4.1}/{:4.1}%      | {:4.1}/{:4.1}%      | {:4.1}/{:4.1}%       | {:4.1}/{:4.1}/{:4.1}%    | {:4.1}/{:4.1}%",
            REP_NAMES[ri], a1b, a1o, a1s, a6b, a6o, a25b, a25o, a2b, a2o, a3b, a3o, a3s, a4b, a4o
        );
    }

    // Astra ab0a0edc / Sol 84bc3e98 kernel comparison on D1 200ms (48 clips: exact 5.0 vs half-int 7.5)
    println!("\n--- Astra ab0a0edc / Sol 84bc3e98 Half-Frame Bias Check on D1 @ 200ms (Oracle IOI: NaiveInterp vs EqualArea) ---");
    let d1_200: Vec<&ClipAll> = d1_pisib.iter().filter(|c| (c.step_s - 0.200).abs() < 1e-4).collect();
    for ri in [0, 1, 2, 4, 5, 6] {
        let y: Vec<bool> = d1_200.iter().map(|c| c.triple).collect();
        let sn: Vec<f64> = d1_200.iter().map(|c| c.z_oracle_naive[ri]).collect();
        let se: Vec<f64> = d1_200.iter().map(|c| c.z_oracle[ri]).collect();
        let (an, un) = acc_auc(&y, &sn);
        let (ae, ue) = acc_auc(&y, &se);
        let trp_ok_n = d1_200.iter().filter(|c| c.triple && c.z_oracle_naive[ri] >= 0.0).count();
        let trp_ok_e = d1_200.iter().filter(|c| c.triple && c.z_oracle[ri] >= 0.0).count();
        println!(
            "  {:<11} | NaiveInterp: {:5.1}% (AUC {:.3}, Triple={:2}/24) | Sol EqualArea: {:5.1}% (AUC {:.3}, Triple={:2}/24)",
            REP_NAMES[ri], an, un, trp_ok_n, ae, ue, trp_ok_e
        );
    }

    println!("\n==========================================================================================================");
    println!("PART 2B: ZERO-PARAM S(3*IOI) - S(2*IOI) USING BLIND 10ms PULSE (B10 vs Oracle vs Shuf10 vs Irreg)");
    println!("==========================================================================================================");
    println!("  Rep         | D1_All B10/O/Sh10 | D1_600ms B10/O | D1_250ms B10/O | D2_Extrap B10/O | D3_Melod B10/O/Sh10 | D4_Irreg B10/O");
    for ri in 0..N_REPS {
        let eval_z = |ds: &[ClipAll], mode: usize| -> f64 {
            let y: Vec<bool> = ds.iter().map(|c| c.triple).collect();
            let s: Vec<f64> = ds
                .iter()
                .map(|c| match mode { 0 => c.z_blind10[ri], 1 => c.z_oracle[ri], _ => c.z_shuf10[ri] })
                .collect();
            acc_auc(&y, &s).0
        };
        let d1_250: Vec<&ClipAll> = d1_pisib.iter().filter(|c| (c.step_s - 0.250).abs() < 1e-4).collect();
        let eval_z_ref = |ds: &[&ClipAll], mode: usize| -> f64 {
            let y: Vec<bool> = ds.iter().map(|c| c.triple).collect();
            let s: Vec<f64> = ds.iter().map(|c| if mode == 0 { c.z_blind10[ri] } else { c.z_oracle[ri] }).collect();
            acc_auc(&y, &s).0
        };
        println!(
            "  {:<11} | {:4.1}/{:4.1}/{:4.1}% | {:4.1}/{:4.1}%    | {:4.1}/{:4.1}%    | {:4.1}/{:4.1}%     | {:4.1}/{:4.1}/{:4.1}%    | {:4.1}/{:4.1}%",
            REP_NAMES[ri],
            eval_z(&d1_pisib, 0), eval_z(&d1_pisib, 1), eval_z(&d1_pisib, 2),
            eval_z(&d1_600ms, 0), eval_z(&d1_600ms, 1),
            eval_z_ref(&d1_250, 0), eval_z_ref(&d1_250, 1),
            eval_z(&d2_extrap, 0), eval_z(&d2_extrap, 1),
            eval_z(&d3_melodic, 0), eval_z(&d3_melodic, 1), eval_z(&d3_melodic, 2),
            eval_z(&d4_irreg, 0), eval_z(&d4_irreg, 1),
        );
    }

    // -----------------------------------------------------------------------
    // 3. ZERO-SHOT HELD-OUT TEMPO + HELD-OUT TIMBRE RIDGE: BeatRel12 (Blind10ms vs Blind80ms vs Oracle) vs AbsLag24
    // -----------------------------------------------------------------------
    println!("\n==========================================================================================================");
    println!("PART 3: ZERO-SHOT HELD-OUT TEMPO & TIMBRE RIDGE (Train ONLY on D1 200+300ms, LOTO across 3 timbres)");
    println!("==========================================================================================================");
    println!("  Rep         | AbsLag24->250ms | BeatRel12_B10->250ms | BeatRel12_Orac->250ms | B10->Extrap(175/350) | B10->Melod250 | B10->Shuf10 | B10->Irreg");
    for ri in 0..N_REPS {
        let mut sc_abs = Vec::new();
        let mut sc_br_b10 = Vec::new();
        let mut sc_br_o = Vec::new();
        let mut sc_br_s10 = Vec::new();
        let mut y_250 = Vec::new();

        let mut sc_ext = Vec::new();
        let mut y_ext = Vec::new();
        let mut sc_mel = Vec::new();
        let mut y_mel = Vec::new();
        let mut sc_irr = Vec::new();
        let mut y_irr = Vec::new();

        for held_t in 0..3 {
            let tr: Vec<&ClipAll> = d1_pisib
                .iter()
                .filter(|c| c.timbre != held_t && (c.step_s - 0.250).abs() > 1e-4)
                .collect();
            let te_250: Vec<&ClipAll> = d1_pisib
                .iter()
                .filter(|c| c.timbre == held_t && (c.step_s - 0.250).abs() < 1e-4)
                .collect();
            let te_ext: Vec<&ClipAll> = d2_extrap.iter().filter(|c| c.timbre == held_t).collect();
            let te_mel: Vec<&ClipAll> = d3_melodic
                .iter()
                .filter(|c| c.timbre == held_t && (c.step_s - 0.250).abs() < 1e-4)
                .collect();
            let te_irr: Vec<&ClipAll> = d4_irreg.iter().filter(|c| c.timbre == held_t).collect();

            let y_tr: Vec<bool> = tr.iter().map(|c| c.triple).collect();
            let x_tr_abs: Vec<&[f32]> = tr.iter().map(|c| c.lag24_true[ri].as_slice()).collect();
            let x_te_abs: Vec<&[f32]> = te_250.iter().map(|c| c.lag24_true[ri].as_slice()).collect();
            sc_abs.extend(fit_predict_ridge(&x_tr_abs, &y_tr, &x_te_abs));

            let x_tr_b: Vec<&[f32]> = tr.iter().map(|c| c.feat12_blind10[ri].as_slice()).collect();
            let x_te_b: Vec<&[f32]> = te_250.iter().map(|c| c.feat12_blind10[ri].as_slice()).collect();
            let x_te_s: Vec<&[f32]> = te_250.iter().map(|c| c.feat12_shuf10[ri].as_slice()).collect();
            let x_te_ext: Vec<&[f32]> = te_ext.iter().map(|c| c.feat12_blind10[ri].as_slice()).collect();
            let x_te_mel: Vec<&[f32]> = te_mel.iter().map(|c| c.feat12_blind10[ri].as_slice()).collect();
            let x_te_irr: Vec<&[f32]> = te_irr.iter().map(|c| c.feat12_blind10[ri].as_slice()).collect();

            sc_br_b10.extend(fit_predict_ridge(&x_tr_b, &y_tr, &x_te_b));
            sc_br_s10.extend(fit_predict_ridge(&x_tr_b, &y_tr, &x_te_s));
            sc_ext.extend(fit_predict_ridge(&x_tr_b, &y_tr, &x_te_ext));
            sc_mel.extend(fit_predict_ridge(&x_tr_b, &y_tr, &x_te_mel));
            sc_irr.extend(fit_predict_ridge(&x_tr_b, &y_tr, &x_te_irr));

            let x_tr_o: Vec<&[f32]> = tr.iter().map(|c| c.feat12_oracle[ri].as_slice()).collect();
            let x_te_o: Vec<&[f32]> = te_250.iter().map(|c| c.feat12_oracle[ri].as_slice()).collect();
            sc_br_o.extend(fit_predict_ridge(&x_tr_o, &y_tr, &x_te_o));

            y_250.extend(te_250.iter().map(|c| c.triple));
            y_ext.extend(te_ext.iter().map(|c| c.triple));
            y_mel.extend(te_mel.iter().map(|c| c.triple));
            y_irr.extend(te_irr.iter().map(|c| c.triple));
        }

        let (a_abs, u_abs) = acc_auc(&y_250, &sc_abs);
        let (a_b, u_b) = acc_auc(&y_250, &sc_br_b10);
        let (a_o, u_o) = acc_auc(&y_250, &sc_br_o);
        let (a_e, u_e) = acc_auc(&y_ext, &sc_ext);
        let (a_m, u_m) = acc_auc(&y_mel, &sc_mel);
        let (a_s, u_s) = acc_auc(&y_250, &sc_br_s10);
        let (a_i, u_i) = acc_auc(&y_irr, &sc_irr);
        println!(
            "  {:<11} | {:4.1}% ({:.3})   | {:4.1}% ({:.3})        | {:4.1}% ({:.3})         | {:4.1}% ({:.3})        | {:4.1}% ({:.3}) | {:4.1}% ({:.3}) | {:4.1}% ({:.3})",
            REP_NAMES[ri], a_abs, u_abs, a_b, u_b, a_o, u_o, a_e, u_e, a_m, u_m, a_s, u_s, a_i, u_i
        );
    }

    println!("\nVOXTRAL_TEMPO_INVARIANT_METER_OK");
    Ok(())
}
