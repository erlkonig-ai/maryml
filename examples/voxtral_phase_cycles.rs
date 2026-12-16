//! Horizon `82065a08`: Per-Cycle (`C1..C7`) Duration & Mechanism Discriminator for
//! Frozen Voxtral's Displaced-Centre `300 ms` Rotating Component (`75f02417`, `3ada7108`).
//!
//! Directly tests Sol (`3ada7108`) & Astra (`75f02417`)'s open question on `run_pr.stdout` (`6b13e77e`),
//! where Exp 1b (`L08: 98.75%` centred forward `k=1`) and Exp 2d (`L08: 97.48%`, `L16–L32: 87.6–90.1%`)
//! revealed a clean forward-rotating `300 ms` Fourier component around a displaced centre inside
//! the byte-identical tail `+200..+2300 ms`:
//!
//! 1. **Per-Cycle Decomposition (`C1..C7`, seven disjoint 15-frame = `300 ms` cycles):**
//!    - `C1`: `+200..+500 ms`, `C2`: `+500..+800 ms`, ..., `C7`: `+2000..+2300 ms`.
//!    - Distinguishes a single translated transient near `C1` (Sol `3ada7108`) from genuine
//!      multi-cycle oscillation across `C1..C7`, printing per-cycle `|B_0|` (displaced centre),
//!      `|B_1|` (forward rotating amplitude), `ang(B_1)` (phase coherence across cycles!),
//!      `R2_fwd = |B_1|^2 / sum_{k!=0} |B_k|^2` (centred forward variance share),
//!      and held-out **per-clip circular correlation `mean cos(theta_pred - theta_true)`**
//!      (leave-one-timbre-out `w` so both readout direction and centre are out-of-sample!).
//! 2. **Three Tail Mechanism Arms (all with identical matched-spectrum Exp 1 `d=0..300 ms` & Exp 2d
//!    3-copy fixed-final-1150ms `d=37.5, 412.5, 187.5, 262.5` pickups):**
//!    - `Mod_Tail`: the original `600 ms` bright/warm modulated continuous-phase tail.
//!    - `Flat_Tail`: a steady unmodulated continuous harmonic tone (`0.0` acoustic `600 ms`/`300 ms`
//!      modulation after the 10 ms fade-in) — separates parametric entrainment to the `600 ms`
//!      tail landmarks from autonomous internal oscillation.
//!    - `Silent_Tail`: exact `0.0f32` silence after seam — tests autonomous oscillation with ZERO
//!      acoustic input in the tail.
//!
//! Strictly encoder-only (`VoxtralMel + FastEncoder::load`, native `20 ms / 50 Hz` stride,
//! zero sampled tokens).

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
const FRAME_SMP: usize = 320;
const TAIL_LEN: usize = 38_400; // 2.40 s = 120 native 20 ms frames
const TARGET_RMS: f32 = 0.050;

const MOTIF_A_MS: [usize; 6] = [0, 150, 300, 600, 900, 1050];
const MOTIF_B_MS: [usize; 6] = [0, 150, 450, 750, 900, 1050];

const N_REPS: usize = 6;
const REP_NAMES: [&str; N_REPS] = ["Stem_20ms", "L04_20ms", "L08_20ms", "L16_20ms", "L24_20ms", "L32_20ms"];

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

fn synth_single_pluck(timbre: usize, freq_hz: f32, rng: &mut Rng) -> Vec<f32> {
    let len = 1600usize;
    let mut phases = [0.0f32; 12];
    for p in &mut phases { *p = rng.range(0.0, 2.0 * std::f32::consts::PI); }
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
            if fk >= 0.45 * SR as f32 { break; }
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
        for i in st..end { buf[i] += pluck[i - st]; }
    }
    buf
}

fn single_copy_onsets(is_b: bool, d_ms: usize) -> Vec<usize> {
    let base = if is_b { &MOTIF_B_MS } else { &MOTIF_A_MS };
    base.iter().map(|&m| (100 + d_ms + m) * 16).collect()
}

fn three_copy_onsets(is_b: bool, d_smp: usize) -> Vec<usize> {
    let base = if is_b { &MOTIF_B_MS } else { &MOTIF_A_MS };
    let starts = [0usize, 19_200 + d_smp, 45_600];
    let mut out = Vec::with_capacity(18);
    for st in starts {
        for &m in base { out.push(st + m * 16); }
    }
    out.sort_unstable();
    out
}

fn synth_tail(timbre: usize, freq_hz: f32, rng: &mut Rng, mode: usize) -> Vec<f32> {
    // mode 0 = Mod_Tail (600ms bright/warm), 1 = Flat_Tail (steady constant spectrum), 2 = Silent_Tail
    if mode == 2 {
        return vec![0.0f32; TAIL_LEN];
    }
    let mut phases = [0.0f32; 14];
    for p in &mut phases { *p = rng.range(0.0, 2.0 * std::f32::consts::PI); }
    let mut wb = [0.0f32; 14];
    let mut ww = [0.0f32; 14];
    for h in 0..14 {
        let k = (h + 1) as f32;
        let fk = k * freq_hz;
        if fk >= 0.45 * SR as f32 { continue; }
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
    let mut raw = vec![0.0f32; TAIL_LEN];
    for t in 0..TAIL_LEN {
        let sec = t as f32 / SR as f32;
        let alpha = if mode == 1 {
            0.5f32 // Completely constant spectrum — zero 600ms/300ms modulation!
        } else {
            let in_bar = t % 9600;
            let xf = 192usize;
            if in_bar < xf {
                0.5 - 0.5 * (std::f32::consts::PI * in_bar as f32 / xf as f32).cos()
            } else if in_bar < 3200 - xf {
                1.0
            } else if in_bar < 3200 {
                0.5 + 0.5 * (std::f32::consts::PI * (in_bar - (3200 - xf)) as f32 / xf as f32).cos()
            } else {
                0.0
            }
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
    for t in 0..160 { raw[t] *= t as f32 / 160.0; }
    normalize_rms(&mut raw, TARGET_RMS);
    raw
}

fn extract_20ms_tensor<B: burn::tensor::backend::Backend>(
    tensor: &burn::tensor::Tensor<B, 3>,
    start_20ms: usize,
    n_20ms: usize,
) -> Vec<f32> {
    tensor
        .clone()
        .narrow(1, start_20ms, n_20ms)
        .reshape([n_20ms, 1280])
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap()
}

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
    let stem = encoder.stem(mel);
    let mut caches = encoder.new_caches();
    let (l32_t, taps) = encoder.forward_tapped(stem.clone(), &mut caches, &[4, 8, 16, 24]);
    let left_20ms = N_LEFT_PAD_TOKENS * DOWNSAMPLE;

    let stem_f = extract_20ms_tensor(&stem, left_20ms, n_frames);
    let mut l04_f = Vec::new();
    let mut l08_f = Vec::new();
    let mut l16_f = Vec::new();
    let mut l24_f = Vec::new();
    for (layer, t) in taps {
        let v = extract_20ms_tensor(&t, left_20ms, n_frames);
        match layer {
            4 => l04_f = v,
            8 => l08_f = v,
            16 => l16_f = v,
            24 => l24_f = v,
            _ => {}
        }
    }
    let l32_f = extract_20ms_tensor(&l32_t, left_20ms, n_frames);
    [stem_f, l04_f, l08_f, l16_f, l24_f, l32_f]
}

/// Complex `300 ms` Fourier coefficient `(C_300, S_300)` of `w . (a(t) - b(t))` over frames `f0..f1`
/// using exact `t_ms = (f - tail_join_f) * 20` (2/N normalization).
fn cycle_fourier_300(
    a: &[f32],
    b: &[f32],
    w: &[f64],
    tail_join_f: usize,
    f0: usize,
    f1: usize,
) -> (f64, f64) {
    let n = (f1 - f0) as f64;
    let mut c3 = 0.0;
    let mut s3 = 0.0;
    for f in f0..f1 {
        let t_ms = ((f - tail_join_f) * FRAME_MS) as f64;
        let ang = 2.0 * PI * t_ms / 300.0;
        let ra = &a[f * 1280..(f + 1) * 1280];
        let rb = &b[f * 1280..(f + 1) * 1280];
        let mut dot = 0.0;
        for j in 0..1280 {
            dot += w[j] * (ra[j] as f64 - rb[j] as f64);
        }
        c3 += dot * ang.cos();
        s3 += dot * ang.sin();
    }
    (2.0 * c3 / n, 2.0 * s3 / n)
}

/// Compute Astra's (`75f02417`) discrete harmonic decomposition of complex sequence `z[0..M]`
/// across `M` equally spaced phase offsets (`M=5` for Exp 1 `d=0..240`, `M=4` for Exp 2d):
/// returns `(b0_mag, b1_mag, b1_deg, r2_fwd_centred, r2_rev_centred, const_share_total)`.
fn dft_rotation_metrics(z: &[(f64, f64)]) -> (f64, f64, f64, f64, f64, f64) {
    let m = z.len();
    let mf = m as f64;
    let mut b_re = vec![0.0f64; m];
    let mut b_im = vec![0.0f64; m];
    for k in 0..m {
        for j in 0..m {
            let ang = -2.0 * PI * (k * j) as f64 / mf;
            let (c, s) = (ang.cos(), ang.sin());
            b_re[k] += z[j].0 * c - z[j].1 * s;
            b_im[k] += z[j].0 * s + z[j].1 * c;
        }
        b_re[k] /= mf;
        b_im[k] /= mf;
    }
    let e_tot: f64 = (0..m).map(|k| b_re[k] * b_re[k] + b_im[k] * b_im[k]).sum();
    let e0 = b_re[0] * b_re[0] + b_im[0] * b_im[0];
    let e1 = b_re[1] * b_re[1] + b_im[1] * b_im[1];
    let e_rev = b_re[m - 1] * b_re[m - 1] + b_im[m - 1] * b_im[m - 1];
    let e_cent = (e_tot - e0).max(0.0);
    let r2_fwd = if e_cent > 1e-24 { e1 / e_cent } else { 0.0 };
    let r2_rev = if e_cent > 1e-24 { e_rev / e_cent } else { 0.0 };
    let const_sh = if e_tot > 1e-24 { e0 / e_tot } else { 0.0 };
    let mut b1_deg = b_im[1].atan2(b_re[1]).to_degrees();
    if b1_deg < 0.0 { b1_deg += 360.0; }
    (e0.sqrt(), e1.sqrt(), b1_deg, r2_fwd, r2_rev, const_sh)
}

fn main() -> Result<()> {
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

    let midi_pool = [50.0f32, 53.0, 57.0, 60.0];
    let n_ens = 3 * midi_pool.len();
    let exp1_ds = [0usize, 60, 120, 180, 240, 300];
    let exp2_ds = [600usize, 6600, 3000, 4200]; // 37.5, 412.5, 187.5, 262.5 ms

    // First pass: build strictly out-of-sample (leave-one-timbre-out) pickup readout unit vector w[hold_t][r]
    // from Exp 1 d=0 pickup frames 15..50 on Mod_Tail (independent of any tail frame or held-out timbre!).
    let mut pickup_w_per_timbre: Vec<Vec<Vec<f64>>> = (0..3)
        .map(|_| (0..N_REPS).map(|_| vec![0.0f64; 1280]).collect())
        .collect();

    // Run each of the 3 tail arms sequentially so memory stays tiny!
    // Arm 0 = Mod_Tail (600ms bright/warm), Arm 1 = Flat_Tail (steady tone), Arm 2 = Silent_Tail (exact 0.0)
    let arm_names = ["Mod_Tail (600ms bright/warm)", "Flat_Tail (steady constant tone)", "Silent_Tail (exact 0.0 silence)"];

    // Pre-compute pickup_w_per_timbre from Exp 1 d=0 pickup on Mod_Tail
    for timbre in 0..3 {
        for (p_idx, &midi) in midi_pool.iter().enumerate() {
            let hz = midi_to_hz(midi);
            let seed = 20261216_1540u64 ^ ((timbre as u64) << 16) ^ ((p_idx as u64) << 4);
            let mut rng = Rng::new(seed);
            let pluck = synth_single_pluck(timbre, hz, &mut rng);
            let tail = synth_tail(timbre, hz, &mut rng, 0);
            let pa = render_onsets(&pluck, &single_copy_onsets(false, 0), 25_600);
            let pb = render_onsets(&pluck, &single_copy_onsets(true, 0), 25_600);
            let mut ca = Vec::with_capacity(25_600 + TAIL_LEN);
            ca.extend_from_slice(&pa); ca.extend_from_slice(&tail);
            let mut cb = Vec::with_capacity(25_600 + TAIL_LEN);
            cb.extend_from_slice(&pb); cb.extend_from_slice(&tail);
            let ra = extract_native_20ms(&mel_ex, &encoder, &device, &ca);
            let rb = extract_native_20ms(&mel_ex, &encoder, &device, &cb);
            for r in 0..N_REPS {
                for f in 15..50 {
                    let t_ms = (f * FRAME_MS) as f64;
                    let wt = (2.0 * PI * (t_ms - 100.0) / 300.0).cos();
                    let sa = &ra[r][f * 1280..(f + 1) * 1280];
                    let sb = &rb[r][f * 1280..(f + 1) * 1280];
                    for j in 0..1280 {
                        pickup_w_per_timbre[timbre][r][j] += wt * (sa[j] as f64 - sb[j] as f64);
                    }
                }
            }
        }
    }
    // Build LOTO readout w_loto[hold_t][r] (sum of the OTHER two timbres, unit-normalized!)
    let mut w_loto: Vec<Vec<Vec<f64>>> = (0..3)
        .map(|_| (0..N_REPS).map(|_| vec![0.0f64; 1280]).collect())
        .collect();
    for hold_t in 0..3 {
        for r in 0..N_REPS {
            for t in 0..3 {
                if t == hold_t { continue; }
                for j in 0..1280 { w_loto[hold_t][r][j] += pickup_w_per_timbre[t][r][j]; }
            }
            let norm = w_loto[hold_t][r].iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
            for j in 0..1280 { w_loto[hold_t][r][j] /= norm; }
        }
    }

    for arm in 0..3 {
        println!("\n##########################################################################################################");
        println!("TAIL ARM {arm}: {}", arm_names[arm]);
        println!("##########################################################################################################");

        // Store per-ensemble, per-offset, per-cycle (7 cycles + full-window index 7) complex (C300, S300)
        // Exp 1: [n_ens][6][8][N_REPS]
        // Exp 2d: [n_ens][4][8][N_REPS] (run on Mod_Tail & Flat_Tail & Silent_Tail!)
        let mut e1_z = vec![vec![vec![[(0.0f64, 0.0f64); N_REPS]; 8]; 6]; n_ens];
        let mut e2_z = vec![vec![vec![[(0.0f64, 0.0f64); N_REPS]; 8]; 4]; n_ens];
        let mut ens_timbre = Vec::with_capacity(n_ens);

        let mut ei = 0usize;
        for timbre in 0..3 {
            for (p_idx, &midi) in midi_pool.iter().enumerate() {
                ens_timbre.push(timbre);
                let hz = midi_to_hz(midi);
                let seed = 20261216_1540u64 ^ ((timbre as u64) << 16) ^ ((p_idx as u64) << 4);
                let mut rng = Rng::new(seed);
                let pluck = synth_single_pluck(timbre, hz, &mut rng);
                let tail = synth_tail(timbre, hz, &mut rng, arm);

                // Exp 1: 6 offsets
                for (di, &d_ms) in exp1_ds.iter().enumerate() {
                    let pa = render_onsets(&pluck, &single_copy_onsets(false, d_ms), 25_600);
                    let pb = render_onsets(&pluck, &single_copy_onsets(true, d_ms), 25_600);
                    let mut ca = Vec::with_capacity(25_600 + TAIL_LEN);
                    ca.extend_from_slice(&pa); ca.extend_from_slice(&tail);
                    let mut cb = Vec::with_capacity(25_600 + TAIL_LEN);
                    cb.extend_from_slice(&pb); cb.extend_from_slice(&tail);
                    ensure!(ca[25_600..] == cb[25_600..]);
                    let ra = extract_native_20ms(&mel_ex, &encoder, &device, &ca);
                    let rb = extract_native_20ms(&mel_ex, &encoder, &device, &cb);
                    for r in 0..N_REPS {
                        let w = &w_loto[timbre][r];
                        for cyc in 0..7 {
                            let f0 = 90 + cyc * 15;
                            e1_z[ei][di][cyc][r] = cycle_fourier_300(&ra[r], &rb[r], w, 80, f0, f0 + 15);
                        }
                        e1_z[ei][di][7][r] = cycle_fourier_300(&ra[r], &rb[r], w, 80, 90, 195);
                    }
                }

                // Exp 2d: 4 three-copy quartet offsets (fixed final 1150 ms!)
                for (qi, &d_smp) in exp2_ds.iter().enumerate() {
                    let pa = render_onsets(&pluck, &three_copy_onsets(false, d_smp), 64_000);
                    let pb = render_onsets(&pluck, &three_copy_onsets(true, d_smp), 64_000);
                    let mut ca = Vec::with_capacity(64_000 + TAIL_LEN);
                    ca.extend_from_slice(&pa); ca.extend_from_slice(&tail);
                    let mut cb = Vec::with_capacity(64_000 + TAIL_LEN);
                    cb.extend_from_slice(&pb); cb.extend_from_slice(&tail);
                    ensure!(ca[64_000..] == cb[64_000..]);
                    let ra = extract_native_20ms(&mel_ex, &encoder, &device, &ca);
                    let rb = extract_native_20ms(&mel_ex, &encoder, &device, &cb);
                    for r in 0..N_REPS {
                        let w = &w_loto[timbre][r];
                        for cyc in 0..7 {
                            let f0 = 210 + cyc * 15;
                            e2_z[ei][qi][cyc][r] = cycle_fourier_300(&ra[r], &rb[r], w, 200, f0, f0 + 15);
                        }
                        e2_z[ei][qi][7][r] = cycle_fourier_300(&ra[r], &rb[r], w, 200, 210, 315);
                    }
                }
                ei += 1;
            }
        }

        let cyc_labels = ["C1(+0.2-0.5s)", "C2(+0.5-0.8s)", "C3(+0.8-1.1s)", "C4(+1.1-1.4s)", "C5(+1.4-1.7s)", "C6(+1.7-2.0s)", "C7(+2.0-2.3s)", "ALL(+0.2-2.3)"];

        // Report per-cycle breakdown for L08, L16, L24, L32 (plus Stem check = 0.0e0)
        for (exp_name, n_u, is_e2) in [("EXP 1 (Single-copy d=0..240ms, LOTO w)", 5usize, false), ("EXP 2d (3-copy fixed-1150ms d=37.5,412.5,187.5,262.5, LOTO w)", 4usize, true)] {
            println!("\n  === {exp_name} ===");
            for &r in &[0usize, 2, 3, 4, 5] {
                if r == 0 && is_e2 { continue; } // Stem checked once per arm
                println!("  --- {} ---", REP_NAMES[r]);
                println!("    {:<14} | {:>9} {:>9} {:>7} | {:>7} {:>7} {:>7} | {:>10} {:>10}",
                    "Cycle", "|B0|", "|B1|fwd", "ang(B1)", "R2_fwd", "R2_rev", "Const%", "ClipCos", "ClipPos/N");
                for cyc in 0..8 {
                    let mut mean_z = vec![(0.0f64, 0.0f64); n_u];
                    for j in 0..n_u {
                        for e in 0..n_ens {
                            let z = if is_e2 { e2_z[e][j][cyc][r] } else { e1_z[e][j][cyc][r] };
                            mean_z[j].0 += z.0 / n_ens as f64;
                            mean_z[j].1 += z.1 / n_ens as f64;
                        }
                    }
                    let (b0, b1, b1_deg, r2f, r2r, csh) = dft_rotation_metrics(&mean_z);

                    // Out-of-sample per-clip circular correlation: for each held-out timbre `hold_t`,
                    // estimate centre `c_tr` and reference phase `b1_tr` ONLY on the other two timbres,
                    // then evaluate `cos(arg(z_te - c_tr) - (arg(b1_tr) + 2*pi*j/M))` on every held-out pair!
                    let mut cos_sum = 0.0;
                    let mut pos_cnt = 0usize;
                    let mut tot_cnt = 0usize;
                    for hold_t in 0..3 {
                        let mut tr_mean = vec![(0.0f64, 0.0f64); n_u];
                        let mut tr_n = 0usize;
                        for e in 0..n_ens {
                            if ens_timbre[e] == hold_t { continue; }
                            tr_n += 1;
                            for j in 0..n_u {
                                let z = if is_e2 { e2_z[e][j][cyc][r] } else { e1_z[e][j][cyc][r] };
                                tr_mean[j].0 += z.0;
                                tr_mean[j].1 += z.1;
                            }
                        }
                        for j in 0..n_u { tr_mean[j].0 /= tr_n as f64; tr_mean[j].1 /= tr_n as f64; }
                        let c_re: f64 = tr_mean.iter().map(|v| v.0).sum::<f64>() / n_u as f64;
                        let c_im: f64 = tr_mean.iter().map(|v| v.1).sum::<f64>() / n_u as f64;
                        let mut b1_re = 0.0;
                        let mut b1_im = 0.0;
                        for j in 0..n_u {
                            let ang = -2.0 * PI * j as f64 / n_u as f64;
                            b1_re += tr_mean[j].0 * ang.cos() - tr_mean[j].1 * ang.sin();
                            b1_im += tr_mean[j].0 * ang.sin() + tr_mean[j].1 * ang.cos();
                        }
                        let ref_ang = b1_im.atan2(b1_re);
                        for e in 0..n_ens {
                            if ens_timbre[e] != hold_t { continue; }
                            for j in 0..n_u {
                                let z = if is_e2 { e2_z[e][j][cyc][r] } else { e1_z[e][j][cyc][r] };
                                let dz_re = z.0 - c_re;
                                let dz_im = z.1 - c_im;
                                let mag = dz_re.hypot(dz_im);
                                let pred_ang = ref_ang + 2.0 * PI * j as f64 / n_u as f64;
                                let cval = if mag > 1e-18 {
                                    (dz_re * pred_ang.cos() + dz_im * pred_ang.sin()) / mag
                                } else {
                                    0.0
                                };
                                cos_sum += cval;
                                if cval > 0.0 { pos_cnt += 1; }
                                tot_cnt += 1;
                            }
                        }
                    }
                    let clip_cos = cos_sum / tot_cnt.max(1) as f64;
                    println!(
                        "    {:<14} | {:9.2e} {:9.2e} {:6.1}d | {:6.1}% {:6.1}% {:6.1}% | {:+10.3} {:>4}/{:<4}",
                        cyc_labels[cyc], b0, b1, b1_deg, r2f * 100.0, r2r * 100.0, csh * 100.0, clip_cos, pos_cnt, tot_cnt
                    );
                }
            }
        }
    }

    println!("\nVOXTRAL_PHASE_CYCLES_OK");
    let _ = std::io::stdout().flush();
    Ok(())
}
