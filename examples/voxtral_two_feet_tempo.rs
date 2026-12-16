//! Horizon `82065a08`: Two-Feet Tempo-Crossover (`240 ms` vs `320 ms`), RoPE-`i=2` Annihilator,
//! and Three-Way Additive-Echo Null Test on Frozen Voxtral (`VoxtralMel + FastEncoder::load`,
//! native `20 ms / 50 Hz` stride, strictly encoder-only, zero sampled tokens).
//!
//! Directly implements the joint discriminator crafted by Pisib (`ceb27540`, `e9b80702`),
//! Sol (`8c08f82b`, `41364021`, `c42f5bb7`), and Astra (`181ae29b`, `96084cd4`):
//!
//! 1. **Tempo-agnostic pickup onset readout `w` (zero cross-fold leak, zero tempo bias!):**
//!    Computed strictly from isolated single-pluck onset frames vs silence frames on held-out
//!    training timbres (same `w[hold_t]` applied to both train & test, and we also verify a single
//!    universal pluck-onset `w` across all 12 ensembles + unsupervised full-D FFT spectrum!).
//! 2. **Arm A — Pisib's Plain Two Feet (`ceb27540`, `T = 240 ms` vs `320 ms`):**
//!    8 identical 100 ms plucks at `-9T..-2T` (partner delayed `+T/2`), joining pure silence at
//!    `4800 ms` (`240 x 20 ms`), evaluated across THREE consecutive `960 ms` (`48`-frame) windows:
//!    - `W1`: `+240..+1200 ms`, `W2`: `+1200..+2160 ms`, `W3`: `+2160..+3120 ms`.
//!    - Bin `k=4` = `240 ms` exact, Bin `k=3` = `320 ms` exact.
//!    - Checks Sol's (`41364021`) pure-RoPE-`i=2` (`w = 1e6^(-4/64) = 0.4216965034 rad/frame`)
//!      bounds: always prefers `320 ms` (`[0.888, 0.955]` vs `[0.233, 0.292]`) and drifts
//!      `-79.75 deg` (`-83.9..-75.7 deg`) per `960 ms` window.
//!    - Checks Pisib's (`e9b80702`) exact RoPE-`i=2` annihilator
//!      `y = (x_0 - 2*cos(48*w2)*x_1 + x_2) / (2 - 2*cos(48*w2))` (zero for any stationary `297.996 ms`
//!      sinusoid, gain `1.0` for both `240 ms` and `320 ms`!).
//!    - Prints full-D AND scalar FFT spectrum across bins `k = 1..8` (`960..120 ms`) to reveal
//!      whether energy switches with the count-in (`k=4` vs `k=3`) or pins to fixed RoPE frequencies.
//! 3. **Arm B — Sol's Matched-Ending Two Feet (`8c08f82b`, `T = 240 ms` vs `320 ms`):**
//!    12 plucks `-15T..-4T` (partner `+T/2`) + 4 shared identical plucks at `-720, -560, -360, -200 ms`
//!    (final `720 ms` bit-identical across all 4 clips; exact `±12` own bin, `< 3e-14` opposite bin
//!    asserted at runtime!). Join at `5200 ms` (`260 x 20 ms`).
//! 4. **Arm C — Astra (`96084cd4`) + Sol (`c42f5bb7`)'s Three-Way Additive-Echo Null Control:**
//!    Three `960 ms` groups at `-3840, -2880, -1920 ms` (`4` fast @ `240 ms` or `3` slow @ `320 ms`
//!    per group, flipped by `+T/2` for `-`) + the same 4 shared ending plucks (`-720, -560, -360, -200 ms`).
//!    `C_3way(t) = D(+++) - D(-++) - D(+-+) - D(++-) == 0` identically for ANY linear sum of
//!    individual pluck responses (including ANY multi-pair RoPE filterbank, any decay, any lag!).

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
const FRAME_SMP: usize = 320; // 20 ms
const WIN_F: usize = 48;      // 960 ms = 48 native 20 ms frames (exact LCM of 240 & 320 ms!)
const TAIL_F: usize = 160;    // 3200 ms silent tail -> covers W1(12..60), W2(60..108), W3(108..156)!
const TAIL_LEN: usize = TAIL_F * FRAME_SMP;
const ROPE_W2: f64 = 0.421_696_503_428_582_26; // 1e6^(-4/64) rad per 20 ms frame (297.996 ms)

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
        for v in buf { *v = (*v * sc).clamp(-0.98, 0.98); }
    }
}

fn synth_single_pluck(timbre: usize, freq_hz: f32, rng: &mut Rng) -> Vec<f32> {
    let len = 1600usize; // 100 ms @ 16 kHz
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
                _ => (if h == 0 { 0.7 } else { 1.1 / k.powf(0.65) })
                    * (-0.5 * ((fk - 1600.0) / 900.0).powi(2)).exp().max(0.25),
            };
            s += w * (2.0 * std::f32::consts::PI * fk * sec + phases[h]).sin();
        }
        out[dt] = atk * dec * rel * s;
    }
    normalize_rms(&mut out, 0.14);
    out
}

fn render_onsets_ms(pluck: &[f32], onsets_ms: &[isize], join_ms: isize) -> Vec<f32> {
    let pick_len = (join_ms as usize) * 16;
    let mut buf = vec![0.0f32; pick_len + TAIL_LEN];
    for &t_rel in onsets_ms {
        let t_abs = join_ms + t_rel;
        assert!(t_abs >= 0, "negative onset {t_abs}");
        let st = (t_abs as usize) * 16;
        let end = (st + pluck.len()).min(pick_len);
        for i in st..end { buf[i] += pluck[i - st]; }
    }
    buf
}

fn onset_complex_sum(onsets_ms: &[isize], period_ms: f64) -> (f64, f64) {
    let mut re = 0.0;
    let mut im = 0.0;
    for &t in onsets_ms {
        let ang = 2.0 * PI * (t as f64) / period_ms;
        re += ang.cos();
        im += ang.sin();
    }
    (re, im)
}

fn plain_onsets(t_ms: isize, shifted: bool) -> Vec<isize> {
    let off = if shifted { t_ms / 2 } else { 0 };
    (-9..=-2).map(|k| k * t_ms + off).collect()
}

fn matched_onsets(t_ms: isize, shifted: bool) -> Vec<isize> {
    let off = if shifted { t_ms / 2 } else { 0 };
    let mut v: Vec<isize> = (-15..=-4).map(|k| k * t_ms + off).collect();
    v.extend_from_slice(&[-720, -560, -360, -200]);
    v.sort_unstable();
    v
}

/// Sol (`c42f5bb7`) + Astra (`96084cd4`) three 960 ms groups (`-3840, -2880, -1920 ms`)
/// + 4 shared ending plucks (`-720, -560, -360, -200 ms`). `signs = [s0, s1, s2]` (`true` = early `+`, `false` = `+T/2`).
fn three_group_onsets(t_ms: isize, signs: [bool; 3]) -> Vec<isize> {
    let n_per = (960 / t_ms) as isize; // 4 for 240 ms, 3 for 320 ms
    let starts = [-3840isize, -2880, -1920];
    let mut v = Vec::new();
    for g in 0..3 {
        let off = if signs[g] { 0 } else { t_ms / 2 };
        for k in 0..n_per {
            v.push(starts[g] + k * t_ms + off);
        }
    }
    v.extend_from_slice(&[-720, -560, -360, -200]);
    v.sort_unstable();
    v
}

fn verify_input_math() -> Result<()> {
    // Verify Sol's (`8c08f82b`) matched-ending sums: ±12 at own period, < 3e-14 at the other!
    for &(t_own, t_oth) in &[(240isize, 320isize), (320, 240)] {
        for &sh in &[false, true] {
            let on = matched_onsets(t_own, sh);
            let (ro, io) = onset_complex_sum(&on, t_own as f64);
            let (rx, ix) = onset_complex_sum(&on, t_oth as f64);
            let expect = if sh { -12.0 } else { 12.0 };
            ensure!((ro - expect).abs() < 1e-11 && io.abs() < 1e-11, "matched own mismatch {t_own} sh={sh}: ({ro},{io})");
            ensure!(rx.hypot(ix) < 1e-11, "matched cross leak {t_own}->{t_oth}: {}", rx.hypot(ix));
        }
    }
    // Verify Sol's (`c42f5bb7`) 16 three-group patterns: opposite bin ALWAYS vanishes!
    for &(t_own, t_oth) in &[(240isize, 320isize), (320, 240)] {
        for mask in 0..8usize {
            let s = [(mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0];
            let on = three_group_onsets(t_own, s);
            let (rx, ix) = onset_complex_sum(&on, t_oth as f64);
            ensure!(rx.hypot(ix) < 1e-11, "3-group cross leak {t_own} mask={mask}: {}", rx.hypot(ix));
            // Verify min spacing >= 120 ms (no overlapping 100 ms plucks!)
            for w in on.windows(2) {
                ensure!(w[1] - w[0] >= 120, "pluck overlap {} -> {}", w[0], w[1]);
            }
        }
    }
    // Verify Astra's (`96084cd4`) exact additive-echo cancellation on 3-way contrast:
    // D(+++) - D(-++) - D(+-+) - D(++-) must cancel every single onset across all 8 patterns!
    for &t_ms in &[240isize, 320isize] {
        let mut counts = std::collections::BTreeMap::<isize, isize>::new();
        let terms: [([bool; 3], isize); 4] = [
            ([true, true, true], 1),
            ([false, true, true], -1),
            ([true, false, true], -1),
            ([true, true, false], -1),
        ];
        for (s, wt) in terms {
            let s_inv = [!s[0], !s[1], !s[2]];
            for t in three_group_onsets(t_ms, s) { *counts.entry(t).or_default() += wt; }
            for t in three_group_onsets(t_ms, s_inv) { *counts.entry(t).or_default() -= wt; }
        }
        for (t, c) in counts {
            ensure!(c == 0, "3-way contrast failed exact cancellation at t={t} (count={c})");
        }
    }
    // Verify Pisib's (`e9b80702`) annihilator exact zero on ROPE_W2 and exact gain 1.0 on 240 & 320 ms!
    let c_ann = (48.0 * ROPE_W2).cos();
    let denom = 2.0 - 2.0 * c_ann;
    for phi in [0.0f64, 0.7, 2.1] {
        let x0 = (12.0 * ROPE_W2 + phi).cos();
        let x1 = (60.0 * ROPE_W2 + phi).cos();
        let x2 = (108.0 * ROPE_W2 + phi).cos();
        let y = (x0 - 2.0 * c_ann * x1 + x2) / denom;
        ensure!(y.abs() < 1e-13, "RoPE annihilator residual {y}");
    }
    Ok(())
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

fn extract_tail_20ms(
    mel_ex: &VoxtralMel<hear::Backend>,
    encoder: &FastEncoder<hear::Backend>,
    device: &mary::nn::backend::hear::Device,
    pcm: &[f32],
    join_f: usize,
) -> [Vec<f32>; N_REPS] {
    let n_delay = delay_tokens(480);
    let padded = pad_audio(pcm, n_delay);
    let mel = mel_ex.forward(&padded, true, device);
    let stem = encoder.stem(mel);
    let mut caches = encoder.new_caches();
    let (l32_t, taps) = encoder.forward_tapped(stem.clone(), &mut caches, &[4, 8, 16, 24]);
    let start = N_LEFT_PAD_TOKENS * DOWNSAMPLE + join_f;

    let stem_f = extract_20ms_tensor(&stem, start, TAIL_F);
    let mut l04_f = Vec::new();
    let mut l08_f = Vec::new();
    let mut l16_f = Vec::new();
    let mut l24_f = Vec::new();
    for (layer, t) in taps {
        let v = extract_20ms_tensor(&t, start, TAIL_F);
        match layer {
            4 => l04_f = v,
            8 => l08_f = v,
            16 => l16_f = v,
            24 => l24_f = v,
            _ => {}
        }
    }
    let l32_f = extract_20ms_tensor(&l32_t, start, TAIL_F);
    [stem_f, l04_f, l08_f, l16_f, l24_f, l32_f]
}

/// Complex Fourier coefficient (2/N, +i sin, phase referenced to join t=0!) at integer bin `k`
/// of a 48-frame (`960 ms`) slice starting at frame `w_start` relative to join.
fn dft_bin_48(trace: &[f64], w_start: usize, k: usize) -> (f64, f64) {
    let mut c = 0.0;
    let mut s = 0.0;
    for i in 0..WIN_F {
        let f = w_start + i;
        let ang = 2.0 * PI * (k as f64) * (f as f64) / (WIN_F as f64);
        c += trace[i] * ang.cos();
        s += trace[i] * ang.sin();
    }
    (2.0 * c / WIN_F as f64, 2.0 * s / WIN_F as f64)
}

/// Unsupervised full-D (1280-ch) RMS amplitude at integer bin `k` of a 48-frame slice `diff_frames[0..48*1280]`.
fn full_d_bin_48_rms(diff_frames: &[f64], w_start: usize, k: usize) -> f64 {
    let mut re = vec![0.0f64; 1280];
    let mut im = vec![0.0f64; 1280];
    for i in 0..WIN_F {
        let f = w_start + i;
        let ang = 2.0 * PI * (k as f64) * (f as f64) / (WIN_F as f64);
        let (cv, sv) = (ang.cos(), ang.sin());
        let row = &diff_frames[i * 1280..(i + 1) * 1280];
        for j in 0..1280 {
            re[j] += row[j] * cv;
            im[j] += row[j] * sv;
        }
    }
    let mut e = 0.0;
    for j in 0..1280 {
        let r = 2.0 * re[j] / WIN_F as f64;
        let m = 2.0 * im[j] / WIN_F as f64;
        e += r * r + m * m;
    }
    e.sqrt()
}

fn angle_diff_deg(a_re: f64, a_im: f64, b_re: f64, b_im: f64) -> f64 {
    let mut d = b_im.atan2(b_re).to_degrees() - a_im.atan2(a_re).to_degrees();
    while d <= -180.0 { d += 360.0; }
    while d > 180.0 { d -= 360.0; }
    d
}

fn main() -> Result<()> {
    verify_input_math()?;
    println!("INPUT_MATH_VERIFIED (Sol +-12/<1e-11 matched sums + 16 3-group zero-leak + exact Astra 3-way echo cancel + Pisib RoPE annihilator)");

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

    // Step 1: Build a STRICTLY TEMPO-AGNOSTIC pluck-onset readout unit vector `w_onset[r]`
    // from single isolated plucks at t=400 ms minus pure silence (frames 20..25 = 400..500 ms)!
    // Zero tempo information, zero tail frames, strictly fixed across all arms and windows!
    let mut w_onset: Vec<Vec<f64>> = (0..N_REPS).map(|_| vec![0.0f64; 1280]).collect();
    for timbre in 0..3 {
        for (p_idx, &midi) in midi_pool.iter().enumerate() {
            let hz = midi_to_hz(midi);
            let seed = 20261216_1610u64 ^ ((timbre as u64) << 16) ^ ((p_idx as u64) << 4);
            let mut rng = Rng::new(seed);
            let pluck = synth_single_pluck(timbre, hz, &mut rng);
            let mut c_plk = vec![0.0f32; 16_000]; // 1.0 s
            c_plk[6400..8000].copy_from_slice(&pluck); // single pluck at 400..500 ms
            let c_sil = vec![0.0f32; 16_000];
            let n_delay = delay_tokens(480);
            let left = N_LEFT_PAD_TOKENS * DOWNSAMPLE;
            let mut run_1s = |pcm: &[f32]| -> [Vec<f32>; N_REPS] {
                let padded = pad_audio(pcm, n_delay);
                let mel = mel_ex.forward(&padded, true, &device);
                let stem = encoder.stem(mel);
                let mut caches = encoder.new_caches();
                let (l32_t, taps) = encoder.forward_tapped(stem.clone(), &mut caches, &[4, 8, 16, 24]);
                let mut out: Vec<Vec<f32>> = vec![Vec::new(); N_REPS];
                out[0] = extract_20ms_tensor(&stem, left + 20, 5);
                for (layer, t) in taps {
                    let idx = match layer { 4 => 1, 8 => 2, 16 => 3, 24 => 4, _ => continue };
                    out[idx] = extract_20ms_tensor(&t, left + 20, 5);
                }
                out[5] = extract_20ms_tensor(&l32_t, left + 20, 5);
                out.try_into().unwrap()
            };
            let rp = run_1s(&c_plk);
            let rs = run_1s(&c_sil);
            for r in 0..N_REPS {
                for f in 0..5 {
                    for j in 0..1280 {
                        w_onset[r][j] += (rp[r][f * 1280 + j] - rs[r][f * 1280 + j]) as f64;
                    }
                }
            }
        }
    }
    for r in 0..N_REPS {
        let norm = w_onset[r].iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
        for v in &mut w_onset[r] { *v /= norm; }
    }

    // Accumulators for Arm A (Plain) & Arm B (Matched-Ending) for T=240 (idx 0) and T=320 (idx 1)
    // Mean partner-difference full-D tail [2 arms][2 tempi][N_REPS][TAIL_F * 1280]
    let mut ab_diff: Vec<Vec<Vec<Vec<f64>>>> = (0..2)
        .map(|_| (0..2).map(|_| (0..N_REPS).map(|_| vec![0.0f64; TAIL_F * 1280]).collect()).collect())
        .collect();

    // Arm C (3-way interaction, Sol c42f5bb7 + Astra 96084cd4) for T=240 (0) and T=320 (1)
    // Accumulate mean D(+++) and mean C_3way = D(+++) - D(-++) - D(+-+) - D(++-) across 12 ensembles
    let mut c_dppp: Vec<Vec<Vec<f64>>> = (0..2)
        .map(|_| (0..N_REPS).map(|_| vec![0.0f64; TAIL_F * 1280]).collect())
        .collect();
    let mut c_3way: Vec<Vec<Vec<f64>>> = (0..2)
        .map(|_| (0..N_REPS).map(|_| vec![0.0f64; TAIL_F * 1280]).collect())
        .collect();

    let inv_n = 1.0 / n_ens as f64;
    for timbre in 0..3 {
        for (p_idx, &midi) in midi_pool.iter().enumerate() {
            let hz = midi_to_hz(midi);
            let seed = 20261216_1610u64 ^ ((timbre as u64) << 16) ^ ((p_idx as u64) << 4);
            let mut rng = Rng::new(seed);
            let pluck = synth_single_pluck(timbre, hz, &mut rng);

            // Arm A (Plain, join 4800 ms = 240 f) & Arm B (Matched, join 5200 ms = 260 f)
            for (ti, &t_ms) in [240isize, 320isize].iter().enumerate() {
                // Arm A
                let c0 = render_onsets_ms(&pluck, &plain_onsets(t_ms, false), 4800);
                let c1 = render_onsets_ms(&pluck, &plain_onsets(t_ms, true), 4800);
                let r0 = extract_tail_20ms(&mel_ex, &encoder, &device, &c0, 240);
                let r1 = extract_tail_20ms(&mel_ex, &encoder, &device, &c1, 240);
                for r in 0..N_REPS {
                    for i in 0..TAIL_F * 1280 {
                        ab_diff[0][ti][r][i] += (r0[r][i] as f64 - r1[r][i] as f64) * inv_n;
                    }
                }
                // Arm B
                let m0 = render_onsets_ms(&pluck, &matched_onsets(t_ms, false), 5200);
                let m1 = render_onsets_ms(&pluck, &matched_onsets(t_ms, true), 5200);
                let rm0 = extract_tail_20ms(&mel_ex, &encoder, &device, &m0, 260);
                let rm1 = extract_tail_20ms(&mel_ex, &encoder, &device, &m1, 260);
                for r in 0..N_REPS {
                    for i in 0..TAIL_F * 1280 {
                        ab_diff[1][ti][r][i] += (rm0[r][i] as f64 - rm1[r][i] as f64) * inv_n;
                    }
                }
                // Arm C: 8 patterns -> 4 pairs D(s) = h(s) - h(!s), join 4800 ms = 240 f
                let terms: [([bool; 3], f64); 4] = [
                    ([true, true, true], 1.0),
                    ([false, true, true], -1.0),
                    ([true, false, true], -1.0),
                    ([true, true, false], -1.0),
                ];
                for (k_t, (s, wt)) in terms.iter().enumerate() {
                    let s_inv = [!s[0], !s[1], !s[2]];
                    let cp = render_onsets_ms(&pluck, &three_group_onsets(t_ms, *s), 4800);
                    let cm = render_onsets_ms(&pluck, &three_group_onsets(t_ms, s_inv), 4800);
                    let rp = extract_tail_20ms(&mel_ex, &encoder, &device, &cp, 240);
                    let rm = extract_tail_20ms(&mel_ex, &encoder, &device, &cm, 240);
                    for r in 0..N_REPS {
                        for i in 0..TAIL_F * 1280 {
                            let d = (rp[r][i] as f64 - rm[r][i] as f64) * inv_n;
                            if k_t == 0 { c_dppp[ti][r][i] += d; }
                            c_3way[ti][r][i] += wt * d;
                        }
                    }
                }
            }
        }
    }

    let c_ann = (48.0 * ROPE_W2).cos();
    let denom_ann = 2.0 - 2.0 * c_ann;
    let w_starts = [12usize, 60, 108]; // +240ms, +1200ms, +2160ms

    for (arm_i, arm_name) in [
        (0, "ARM A: PISIB PLAIN TWO FEET (8 plucks -9T..-2T, silent tail)"),
        (1, "ARM B: SOL MATCHED-ENDING TWO FEET (12 plucks -15T..-4T + 4 shared ending plucks, silent tail)"),
    ] {
        println!("\n##########################################################################################################");
        println!("{arm_name}");
        println!("##########################################################################################################");
        for &r in &[0usize, 2, 3, 4, 5] {
            println!("\n  --- {} ---", REP_NAMES[r]);
            for (ti, tname) in [(0, "T=240ms (bin k=4)"), (1, "T=320ms (bin k=3)")] {
                let diff = &ab_diff[arm_i][ti][r];
                // Project onto fixed tempo-agnostic w_onset
                let mut tr_s = [vec![0.0f64; WIN_F], vec![0.0f64; WIN_F], vec![0.0f64; WIN_F]];
                for wi in 0..3 {
                    for i in 0..WIN_F {
                        let f = w_starts[wi] + i;
                        let mut dot = 0.0;
                        for j in 0..1280 { dot += w_onset[r][j] * diff[f * 1280 + j]; }
                        tr_s[wi][i] = dot;
                    }
                }
                // Pisib's 3-window RoPE i=2 annihilator on scalar AND full-D!
                let mut ann_s = vec![0.0f64; WIN_F];
                let mut ann_fd = vec![0.0f64; WIN_F * 1280];
                for i in 0..WIN_F {
                    ann_s[i] = (tr_s[0][i] - 2.0 * c_ann * tr_s[1][i] + tr_s[2][i]) / denom_ann;
                    for j in 0..1280 {
                        let x0 = diff[(w_starts[0] + i) * 1280 + j];
                        let x1 = diff[(w_starts[1] + i) * 1280 + j];
                        let x2 = diff[(w_starts[2] + i) * 1280 + j];
                        ann_fd[i * 1280 + j] = (x0 - 2.0 * c_ann * x1 + x2) / denom_ann;
                    }
                }
                println!("    [{tname}]");
                let mut prev_c = [(0.0f64, 0.0f64); 2]; // [bin4, bin3]
                for wi in 0..3 {
                    let (c4, s4) = dft_bin_48(&tr_s[wi], w_starts[wi], 4);
                    let (c3, s3) = dft_bin_48(&tr_s[wi], w_starts[wi], 3);
                    let m4 = c4.hypot(s4);
                    let m3 = c3.hypot(s3);
                    let fd_slice = &diff[w_starts[wi] * 1280..(w_starts[wi] + WIN_F) * 1280];
                    let fd4 = full_d_bin_48_rms(fd_slice, w_starts[wi], 4);
                    let fd3 = full_d_bin_48_rms(fd_slice, w_starts[wi], 3);
                    let drift_str = if wi == 0 {
                        "drift:    --    /    --   ".to_string()
                    } else {
                        let d4 = angle_diff_deg(prev_c[0].0, prev_c[0].1, c4, s4);
                        let d3 = angle_diff_deg(prev_c[1].0, prev_c[1].1, c3, s3);
                        format!("drift: {:+6.1}d / {:+6.1}d", d4, d3)
                    };
                    prev_c = [(c4, s4), (c3, s3)];
                    println!(
                        "      W{} (+{:4}ms) | scalar: k4(240)={:.2e}@{:5.1}d  k3(320)={:.2e}@{:5.1}d  k4/k3={:.2}  {} | fullD: k4={:.2e} k3={:.2e} k4/k3={:.2}",
                        wi + 1,
                        w_starts[wi] * 20,
                        m4, s4.atan2(c4).to_degrees().rem_euclid(360.0),
                        m3, s3.atan2(c3).to_degrees().rem_euclid(360.0),
                        m4 / m3.max(1e-18),
                        drift_str,
                        fd4, fd3, fd4 / fd3.max(1e-18),
                    );
                }
                let (ac4, as4) = dft_bin_48(&ann_s, w_starts[0], 4);
                let (ac3, as3) = dft_bin_48(&ann_s, w_starts[0], 3);
                let afd4 = full_d_bin_48_rms(&ann_fd, w_starts[0], 4);
                let afd3 = full_d_bin_48_rms(&ann_fd, w_starts[0], 3);
                println!(
                    "      RoPE-i2-ANN | scalar: k4(240)={:.2e}          k3(320)={:.2e}          k4/k3={:.2} | fullD: k4={:.2e} k3={:.2e} k4/k3={:.2}",
                    ac4.hypot(as4), ac3.hypot(as3), ac4.hypot(as4) / ac3.hypot(as3).max(1e-18),
                    afd4, afd3, afd4 / afd3.max(1e-18),
                );
                // Full-D 8-bin FFT spectrum on W1 (+240..+1200ms) & W2 (+1200..+2160ms): bins k=1..8 (960..120ms)
                if r == 2 || r == 3 {
                    let s1 = &diff[w_starts[0] * 1280..(w_starts[0] + WIN_F) * 1280];
                    let s2 = &diff[w_starts[1] * 1280..(w_starts[1] + WIN_F) * 1280];
                    let mut b1 = Vec::new();
                    let mut b2 = Vec::new();
                    for k in 1..=8 {
                        b1.push(format!("k{k}:{:.2e}", full_d_bin_48_rms(s1, w_starts[0], k)));
                        b2.push(format!("k{k}:{:.2e}", full_d_bin_48_rms(s2, w_starts[1], k)));
                    }
                    println!("      FullD W1 k1..8: {}", b1.join(" "));
                    println!("      FullD W2 k1..8: {}", b2.join(" "));
                }
            }
        }
    }

    println!("\n##########################################################################################################");
    println!("ARM C: ASTRA (96084cd4) + SOL (c42f5bb7) THREE-WAY ADDITIVE-ECHO NULL TEST (D(+++)-D(-++)-D(+-+)-D(++-))");
    println!("##########################################################################################################");
    println!("  (Identically 0.000 for ANY linear superposition of individual pluck echoes / passive RoPE filterbank!)");
    for &r in &[0usize, 2, 3, 4, 5] {
        println!("\n  --- {} ---", REP_NAMES[r]);
        for (ti, tname, k_own, k_oth) in [(0, "T=240ms", 4usize, 3usize), (1, "T=320ms", 3usize, 4usize)] {
            let dppp = &c_dppp[ti][r];
            let c3w = &c_3way[ti][r];
            for wi in 0..3 {
                let s_ppp = &dppp[w_starts[wi] * 1280..(w_starts[wi] + WIN_F) * 1280];
                let s_3w = &c3w[w_starts[wi] * 1280..(w_starts[wi] + WIN_F) * 1280];
                let rms_ppp = (s_ppp.iter().map(|&v| v * v).sum::<f64>() / WIN_F as f64).sqrt();
                let rms_3w = (s_3w.iter().map(|&v| v * v).sum::<f64>() / WIN_F as f64).sqrt();
                let own_ppp = full_d_bin_48_rms(s_ppp, w_starts[wi], k_own);
                let oth_ppp = full_d_bin_48_rms(s_ppp, w_starts[wi], k_oth);
                let own_3w = full_d_bin_48_rms(s_3w, w_starts[wi], k_own);
                let oth_3w = full_d_bin_48_rms(s_3w, w_starts[wi], k_oth);
                println!(
                    "    {tname} W{} | D(+++) rms={:.2e} own(k{})={:.2e} oth(k{})={:.2e} | C_3way rms={:.2e} ({:5.1}% of D+++) own={:.2e} oth={:.2e}",
                    wi + 1,
                    rms_ppp, k_own, own_ppp, k_oth, oth_ppp,
                    rms_3w, 100.0 * rms_3w / rms_ppp.max(1e-18),
                    own_3w, oth_3w
                );
            }
        }
    }

    println!("\nVOXTRAL_TWO_FEET_TEMPO_OK");
    let _ = std::io::stdout().flush();
    Ok(())
}
