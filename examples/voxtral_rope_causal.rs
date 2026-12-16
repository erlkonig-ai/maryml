//! Horizon `82065a08`: Causal RoPE Pair Sign-Flip & Attention Output Decomposition on Frozen Voxtral
//! (`VoxtralMel + FastEncoder::forward_rope_intervened`, native `20 ms / 50 Hz` stride, strictly
//! encoder-only, zero sampled tokens).
//!
//! Directly implements the joint causal test designed by Astra (`25663b5e`, `7caf8d5b`) and Sol
//! (`e7c95313`) on Arm B (`matched_onsets`, `join_ms = 5200`, `join_f = 260`, `join_padded = 388`,
//! 12 timbre x pitch ensembles matching `voxtral_two_feet_tempo.rs` `120dff76`):
//!
//! 1. **Hygiene & Controls:**
//!    - Exact per-frame stem-equality audit (`|stem_A[p] - stem_B[p]|`) for `p < 388` and `p >= 388`.
//!    - Exact null controls (`FlipTailPos { flip_from: 0 }` at `L01` & `L08`, pair `i=2`): must give ~0.
//!    - Mode-A vs Mode-B equivalence check (`FlipTailPos(388)` vs `FlipPrefixKeysForTail(all_prefix)`).
//! 2. **Sol (`e7c95313`) + Astra (`7caf8d5b`) Layer-1 Key-Split (`L01`, pairs `i=2 [298ms]` & `i=1 [193.5ms]`):**
//!    - Compares `AllPrefix` vs `DiffStem` (`|stem_A - stem_B| > 1e-5`) vs `CommonStem` (`<= 1e-5`).
//!    - Computes Astra's exact per-clip pre-output-projection decomposition
//!      `Δoutput = (p'-p)((u'+u)/2 - v_unch) + ((p'+p)/2)(u'-u)` = `Term1(mass) + Term2(select)`
//!      alongside partner-difference `k3/k4/k5` FFT amplitudes of `Term1` vs `Term2`.
//! 3. **Astra (`25663b5e`) Single-Layer Cross-Join Sweep (`L01, L04, L08, L16` x pairs `i=2, i=1, i=8`):**
//!    - Reports both intervened-layer `Term1(mass)` vs `Term2(select)` and downstream signed vector
//!      changes (`||v_base||`, `||v_flip||`, `||Δv||/||v_base||`, `cos(Δv, v_base)`) at `L01, L08, L16, L24, L32`
//!      for `k3 (320ms)`, `k4 (240ms)`, and `k5 (192ms)`.

use anyhow::{Context, Result, ensure};
use mary::{
    hear,
    model_collection::{open_model_collection, parse_collection_handle, snapshot_model_collection_for},
    models::voxtral::{
        VoxtralNvfp4,
        config::{DOWNSAMPLE, ENC_HEAD_DIM, ENC_HEADS, N_LEFT_PAD_TOKENS, delay_tokens},
        fast::{AttnDecompCapture, FastEncoder, LoadOptions, PromptLane, RopeFlipSpec, Weights},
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
const WIN_F: usize = 48; // 960 ms
const JOIN_MS: isize = 5200;
const JOIN_F: usize = 260;
const JOIN_PADDED: usize = N_LEFT_PAD_TOKENS * DOWNSAMPLE + JOIN_F; // 128 + 260 = 388
const TAIL_F: usize = 160; // 3200 ms silent tail
const TAIL_LEN: usize = TAIL_F * FRAME_SMP;
const DECOMP_OFF: usize = 12; // W1 starts at join + 12 frames (+240 ms)
const DECOMP_LEN: usize = 3 * WIN_F; // 144 frames = W1 (0..48), W2 (48..96), W3 (96..144)
const ATTN_DIM: usize = ENC_HEADS * ENC_HEAD_DIM; // 32 * 64 = 2048

const N_TAPS: usize = 5;
const TAP_LAYERS: [usize; N_TAPS] = [1, 8, 16, 24, 32];
const TAP_NAMES: [&str; N_TAPS] = ["L01", "L08", "L16", "L24", "L32"];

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

fn matched_onsets(t_ms: isize, shifted: bool) -> Vec<isize> {
    let off = if shifted { t_ms / 2 } else { 0 };
    let mut v: Vec<isize> = (-15..=-4).map(|k| k * t_ms + off).collect();
    v.extend_from_slice(&[-720, -560, -360, -200]);
    v.sort_unstable();
    v
}

fn render_onsets_ms(pluck: &[f32], onsets_ms: &[isize], join_ms: isize) -> Vec<f32> {
    let pick_len = (join_ms as usize) * 16;
    let mut buf = vec![0.0f32; pick_len + TAIL_LEN];
    for &t_rel in onsets_ms {
        let t_abs = join_ms + t_rel;
        assert!(t_abs >= 0);
        let st = (t_abs as usize) * 16;
        let end = (st + pluck.len()).min(pick_len);
        for i in st..end {
            buf[i] += pluck[i - st];
        }
    }
    buf
}

fn extract_tail_tensor<B: burn::tensor::backend::Backend>(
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

fn run_encoder_spec(
    encoder: &FastEncoder<hear::Backend>,
    stem: &burn::tensor::Tensor<hear::Backend, 3>,
    spec: &RopeFlipSpec,
    capture_decomp: bool,
) -> ([Vec<f32>; N_TAPS], Option<AttnDecompCapture>) {
    let mut caches = encoder.new_caches();
    let decomp_tail = capture_decomp.then_some((JOIN_PADDED + DECOMP_OFF, DECOMP_LEN));
    let (l32_t, taps, cap) =
        encoder.forward_rope_intervened(stem.clone(), &mut caches, &[1, 8, 16, 24], spec, decomp_tail);
    let mut out: [Vec<f32>; N_TAPS] = Default::default();
    for (layer, t) in taps {
        let idx = match layer {
            1 => 0,
            8 => 1,
            16 => 2,
            24 => 3,
            _ => continue,
        };
        out[idx] = extract_tail_tensor(&t, JOIN_PADDED, TAIL_F);
    }
    out[4] = extract_tail_tensor(&l32_t, JOIN_PADDED, TAIL_F);
    (out, cap)
}

/// Complex Fourier vector (re[dim], im[dim]) with 2/N scaling and +i sin convention referenced to join t=0.
fn dft_vec_48(frames: &[f64], dim: usize, w_start_rel_join: usize, slice_off: usize, k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut re = vec![0.0f64; dim];
    let mut im = vec![0.0f64; dim];
    for i in 0..WIN_F {
        let f = w_start_rel_join + i;
        let ang = 2.0 * PI * (k as f64) * (f as f64) / (WIN_F as f64);
        let (cv, sv) = (ang.cos(), ang.sin());
        let row = &frames[(slice_off + i) * dim..(slice_off + i + 1) * dim];
        for j in 0..dim {
            re[j] += row[j] * cv;
            im[j] += row[j] * sv;
        }
    }
    let sc = 2.0 / WIN_F as f64;
    for j in 0..dim {
        re[j] *= sc;
        im[j] *= sc;
    }
    (re, im)
}

fn cvec_norm(re: &[f64], im: &[f64]) -> f64 {
    re.iter()
        .zip(im.iter())
        .map(|(&r, &m)| r * r + m * m)
        .sum::<f64>()
        .sqrt()
}

/// Signed comparison between flipped complex vector `vf` and baseline `vb`:
/// returns (`||vb||`, `||vf||`, `||vf - vb||`, `cos(vf - vb, vb)`).
fn cvec_delta_stats(vb: &(Vec<f64>, Vec<f64>), vf: &(Vec<f64>, Vec<f64>)) -> (f64, f64, f64, f64) {
    let nb = cvec_norm(&vb.0, &vb.1);
    let nf = cvec_norm(&vf.0, &vf.1);
    let mut d2 = 0.0;
    let mut dot = 0.0;
    for j in 0..vb.0.len() {
        let dr = vf.0[j] - vb.0[j];
        let di = vf.1[j] - vb.1[j];
        d2 += dr * dr + di * di;
        dot += dr * vb.0[j] + di * vb.1[j];
    }
    let nd = d2.sqrt();
    let cos = if nd > 1e-15 && nb > 1e-15 {
        dot / (nd * nb)
    } else {
        0.0
    };
    (nb, nf, nd, cos)
}

struct ClipDecompResult {
    valid_slots: usize,
    total_slots: usize,
    max_id_err: f64,
    max_gpu_err: f64,
    max_vunch_err: f64,
    rms_delta: f64,
    rms_t1_mass: f64,
    rms_t2_select: f64,
    mean_p0: f64,
    mean_dp_abs: f64,
    /// `[DECOMP_LEN * ATTN_DIM]` laid out as `[t][h * D + d]` (valid slots only; 0 on invalid slots).
    delta_frames: Vec<f64>,
    t1_frames: Vec<f64>,
    t2_frames: Vec<f64>,
}

/// Astra `7caf8d5b` exact per-clip pre-output-projection identity:
/// `Δoutput = (p'-p) * ((u'+u)/2 - v_unch) + ((p'+p)/2) * (u'-u)`.
fn compute_clip_decomp(cap: &AttnDecompCapture) -> ClipDecompResult {
    let (h_n, t_n, d_n) = (cap.n_heads, cap.tail_len, cap.head_dim);
    let total_slots = h_n * t_n;
    let mut valid_slots = 0usize;
    let mut max_id_err = 0.0f64;
    let mut max_gpu_err = 0.0f64;
    let mut max_vunch_err = 0.0f64;
    let mut sum_d2 = 0.0f64;
    let mut sum_t1_2 = 0.0f64;
    let mut sum_t2_2 = 0.0f64;
    let mut sum_p0 = 0.0f64;
    let mut sum_dp = 0.0f64;

    let mut delta_frames = vec![0.0f64; t_n * h_n * d_n];
    let mut t1_frames = vec![0.0f64; t_n * h_n * d_n];
    let mut t2_frames = vec![0.0f64; t_n * h_n * d_n];

    for h in 0..h_n {
        for t in 0..t_n {
            let slot = h * t_n + t;
            let p0 = cap.p0[slot] as f64;
            let p1 = cap.p1[slot] as f64;
            let q0 = cap.q0[slot] as f64;
            let q1 = cap.q1[slot] as f64;
            if p0 <= 1e-12 || p1 <= 1e-12 || q0 <= 1e-12 || q1 <= 1e-12 {
                continue;
            }
            valid_slots += 1;
            sum_p0 += p0;
            sum_dp += (p1 - p0).abs();

            let base = slot * d_n;
            let dst_base = t * (h_n * d_n) + h * d_n;
            for d in 0..d_n {
                let u0 = cap.u0_num[base + d] as f64 / p0;
                let u1 = cap.u1_num[base + d] as f64 / p1;
                let v0 = cap.v0_num[base + d] as f64 / q0;
                let v1 = cap.v1_num[base + d] as f64 / q1;
                let v_err = (v1 - v0).abs();
                if v_err > max_vunch_err {
                    max_vunch_err = v_err;
                }
                let out0_exact = p0 * u0 + q0 * v0;
                let out1_exact = p1 * u1 + q1 * v1;
                let delta = out1_exact - out0_exact;
                let delta_gpu = cap.out1_gpu[base + d] as f64 - cap.out0_gpu[base + d] as f64;
                let gpu_err = (delta - delta_gpu).abs();
                if gpu_err > max_gpu_err {
                    max_gpu_err = gpu_err;
                }
                // Using exact identity with v_mid = 0.5*(v0+v1) and q = 1-p; note exactness holds
                // when v0 == v1 and p0+q0 == p1+q1 == 1:
                // p1*u1 + (1-p1)*v - (p0*u0 + (1-p0)*v) = (p1-p0)*(0.5*(u1+u0)-v) + 0.5*(p1+p0)*(u1-u0)
                let t1 = (p1 - p0) * (0.5 * (u1 + u0) - v0);
                let t2 = 0.5 * (p1 + p0) * (u1 - u0);
                let id_err = (delta - (t1 + t2)).abs();
                if id_err > max_id_err {
                    max_id_err = id_err;
                }
                sum_d2 += delta * delta;
                sum_t1_2 += t1 * t1;
                sum_t2_2 += t2 * t2;
                delta_frames[dst_base + d] = delta;
                t1_frames[dst_base + d] = t1;
                t2_frames[dst_base + d] = t2;
            }
        }
    }

    let denom = (valid_slots * d_n).max(1) as f64;
    ClipDecompResult {
        valid_slots,
        total_slots,
        max_id_err,
        max_gpu_err,
        max_vunch_err,
        rms_delta: (sum_d2 / denom).sqrt(),
        rms_t1_mass: (sum_t1_2 / denom).sqrt(),
        rms_t2_select: (sum_t2_2 / denom).sqrt(),
        mean_p0: sum_p0 / valid_slots.max(1) as f64,
        mean_dp_abs: sum_dp / valid_slots.max(1) as f64,
        delta_frames,
        t1_frames,
        t2_frames,
    }
}

#[derive(Clone, Debug)]
struct JobSpec {
    name: &'static str,
    layer: usize,
    pair: usize,
    kind: JobKind,
}

#[derive(Clone, Copy, Debug)]
enum JobKind {
    TailPos,
    DiffStem,
    CommonStem,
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
    let n_ens = 3 * midi_pool.len(); // 12 ensembles
    let n_delay = delay_tokens(480);

    // Precompute all 48 Arm-B stems ONCE and audit exact per-frame stem equality!
    let mut stems: Vec<Vec<[burn::tensor::Tensor<hear::Backend, 3>; 2]>> = Vec::with_capacity(2);
    let mut diff_masks: Vec<Vec<Vec<bool>>> = Vec::with_capacity(2);
    let mut common_masks: Vec<Vec<Vec<bool>>> = Vec::with_capacity(2);

    println!(
        "\n=== STEP 0A: EXACT ARM-B TIMING & STEM-EQUALITY AUDIT ===\n  \
         Periods (40*pi*10^(6i/32)): i=1 -> 193.513 ms, i=2 -> 297.996 ms, i=8 -> 3973.835 ms\n  \
         Padded frames (left_pad=128): last_pluck=[-200..-100ms]=378..383 | join/sign_flip_start=388 (join_f={JOIN_F}) | W1=400..448 (+240..+1200ms) | W2=448..496 (+1200..+2160ms) | W3=496..544 (+2160..+3120ms)"
    );
    for (ti, &t_ms) in [240isize, 320isize].iter().enumerate() {
        let mut t_stems = Vec::with_capacity(n_ens);
        let mut t_diff = Vec::with_capacity(n_ens);
        let mut t_comm = Vec::with_capacity(n_ens);
        let mut seq_len = 0usize;
        let mut max_tail_stem_diff = 0.0f32;
        let mut min_first_diff = usize::MAX;
        let mut max_last_diff = 0usize;
        let mut min_diff_cnt = usize::MAX;
        let mut max_diff_cnt = 0usize;
        let mut min_comm_cnt = usize::MAX;
        let mut max_comm_cnt = 0usize;

        for timbre in 0..3 {
            for (p_idx, &midi) in midi_pool.iter().enumerate() {
                let hz = midi_to_hz(midi);
                let seed = 20261216_1610u64 ^ ((timbre as u64) << 16) ^ ((p_idx as u64) << 4);
                let mut rng = Rng::new(seed);
                let pluck = synth_single_pluck(timbre, hz, &mut rng);

                let m0 = render_onsets_ms(&pluck, &matched_onsets(t_ms, false), JOIN_MS);
                let m1 = render_onsets_ms(&pluck, &matched_onsets(t_ms, true), JOIN_MS);
                let s0 = encoder.stem(mel_ex.forward(&pad_audio(&m0, n_delay), true, &device));
                let s1 = encoder.stem(mel_ex.forward(&pad_audio(&m1, n_delay), true, &device));
                let l = s0.dims()[1];
                seq_len = l;
                ensure!(l > JOIN_PADDED + TAIL_F, "seq_len {l} too short");
                let v0 = s0.clone().reshape([l, 1280]).into_data().convert::<f32>().to_vec::<f32>().unwrap();
                let v1 = s1.clone().reshape([l, 1280]).into_data().convert::<f32>().to_vec::<f32>().unwrap();

                let mut dm = vec![false; l];
                let mut cm = vec![false; l];
                let mut first_d = usize::MAX;
                let mut last_d = 0usize;
                let mut dc = 0usize;
                let mut cc = 0usize;
                for p in 0..l {
                    let mut md = 0.0f32;
                    for c in 0..1280 {
                        let d = (v0[p * 1280 + c] - v1[p * 1280 + c]).abs();
                        if d > md { md = d; }
                    }
                    if p < JOIN_PADDED {
                        if md > 1e-5 {
                            dm[p] = true;
                            dc += 1;
                            if p < first_d { first_d = p; }
                            if p > last_d { last_d = p; }
                        } else {
                            cm[p] = true;
                            cc += 1;
                        }
                    } else if p < JOIN_PADDED + TAIL_F && md > max_tail_stem_diff {
                        max_tail_stem_diff = md;
                    }
                }
                min_first_diff = min_first_diff.min(first_d);
                max_last_diff = max_last_diff.max(last_d);
                min_diff_cnt = min_diff_cnt.min(dc);
                max_diff_cnt = max_diff_cnt.max(dc);
                min_comm_cnt = min_comm_cnt.min(cc);
                max_comm_cnt = max_comm_cnt.max(cc);

                t_stems.push([s0, s1]);
                t_diff.push(dm);
                t_comm.push(cm);
            }
        }
        println!(
            "  ArmB T={t_ms}ms | seq_len={seq_len} prefix={JOIN_PADDED} | diff_rows=[{min_first_diff}..={max_last_diff}] count={min_diff_cnt}..{max_diff_cnt} | common_rows={min_comm_cnt}..{max_comm_cnt} | max_tail_stem_diff={max_tail_stem_diff:.2e}"
        );
        ensure!(max_tail_stem_diff <= 1e-6, "non-zero tail stem diff {max_tail_stem_diff}");
        stems.push(t_stems);
        diff_masks.push(t_diff);
        common_masks.push(t_comm);
        let _ = ti;
    }

    // Step 0B: Exact Null Controls vs ORDINARY forward_tapped (Astra 145c8fb2), Mode-A vs Mode-B
    // equivalence, and Pisib/Sol disjoint prefix partition identity (516458cf, 47c85545)
    println!("\n=== STEP 0B: NULL CONTROLS (vs ordinary forward_tapped), MODE-A/B EQUIVALENCE, & DISJOINT PARTITION IDENTITY (Arm B T=320ms, ens 0) ===");
    let s_ref = &stems[1][0][0];
    let l_ref = s_ref.dims()[1];
    let mut c_ord = encoder.new_caches();
    let (ord_l32, ord_taps) = encoder.forward_tapped(s_ref.clone(), &mut c_ord, &[1, 8, 16, 24]);
    let mut base_ord: [Vec<f32>; N_TAPS] = Default::default();
    for (layer, t) in ord_taps {
        let idx = match layer { 1 => 0, 8 => 1, 16 => 2, 24 => 3, _ => continue };
        base_ord[idx] = extract_tail_tensor(&t, JOIN_PADDED, TAIL_F);
    }
    base_ord[4] = extract_tail_tensor(&ord_l32, JOIN_PADDED, TAIL_F);

    for (name, layer, pair) in [("Null_L01_p2_from0", 1, 2), ("Null_L08_p2_from0", 8, 2)] {
        let (out_n, _) = run_encoder_spec(
            &encoder,
            s_ref,
            &RopeFlipSpec::FlipTailPos { layer_1based: layer, pair, flip_from: 0 },
            false,
        );
        let mut max_d = 0.0f32;
        for ti in 0..N_TAPS {
            for (a, b) in base_ord[ti].iter().zip(out_n[ti].iter()) {
                let d = (a - b).abs();
                if d > max_d { max_d = d; }
            }
        }
        println!("  {name:22} vs ordinary forward_tapped | max_abs_diff = {max_d:.3e}");
        ensure!(max_d < 5e-4, "null control {name} vs forward_tapped failed: {max_d}");
    }
    let all_prefix_mask: Vec<bool> = (0..l_ref).map(|p| p < JOIN_PADDED).collect();
    let (mode_a, cap_a) = run_encoder_spec(
        &encoder,
        s_ref,
        &RopeFlipSpec::FlipTailPos { layer_1based: 1, pair: 2, flip_from: JOIN_PADDED },
        true,
    );
    let (mode_b, cap_b) = run_encoder_spec(
        &encoder,
        s_ref,
        &RopeFlipSpec::FlipPrefixKeysForTail {
            layer_1based: 1,
            pair: 2,
            join_padded: JOIN_PADDED,
            key_mask: all_prefix_mask,
        },
        true,
    );
    let mut max_eq_tap = 0.0f32;
    for ti in 0..N_TAPS {
        for (a, b) in mode_a[ti].iter().zip(mode_b[ti].iter()) {
            let d = (a - b).abs();
            if d > max_eq_tap { max_eq_tap = d; }
        }
    }
    let da = compute_clip_decomp(cap_a.as_ref().unwrap());
    let db = compute_clip_decomp(cap_b.as_ref().unwrap());
    let max_eq_dec = da.delta_frames.iter().zip(db.delta_frames.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    println!(
        "  ModeA_vs_ModeB_L01_p2  | max_tap_diff={max_eq_tap:.3e} max_decomp_diff={max_eq_dec:.3e} | Astra_id_err={:.3e} gpu_err={:.3e} v_unch_err={:.3e}",
        da.max_id_err, da.max_gpu_err, da.max_vunch_err
    );
    ensure!(max_eq_tap < 5e-4, "Mode A vs Mode B tap mismatch {max_eq_tap}");

    // Step 0C: Pisib (516458cf) + Sol (47c85545) disjoint prefix partition identity:
    // r_A = r_D + r_C - 1 and r_A * Δ_A = r_D * Δ_D + r_C * Δ_C with r_X = q0/q1.
    let (_, cap_d) = run_encoder_spec(
        &encoder,
        s_ref,
        &RopeFlipSpec::FlipPrefixKeysForTail {
            layer_1based: 1,
            pair: 2,
            join_padded: JOIN_PADDED,
            key_mask: diff_masks[1][0].clone(),
        },
        true,
    );
    let (_, cap_c) = run_encoder_spec(
        &encoder,
        s_ref,
        &RopeFlipSpec::FlipPrefixKeysForTail {
            layer_1based: 1,
            pair: 2,
            join_padded: JOIN_PADDED,
            key_mask: common_masks[1][0].clone(),
        },
        true,
    );
    {
        let ca = cap_a.as_ref().unwrap();
        let cd = cap_d.as_ref().unwrap();
        let cc = cap_c.as_ref().unwrap();
        let mut max_r_err = 0.0f64;
        let mut max_v_err = 0.0f64;
        let mut checked = 0usize;
        for slot in 0..(ca.n_heads * ca.tail_len) {
            let (qa0, qa1) = (ca.q0[slot] as f64, ca.q1[slot] as f64);
            let (qd0, qd1) = (cd.q0[slot] as f64, cd.q1[slot] as f64);
            let (qc0, qc1) = (cc.q0[slot] as f64, cc.q1[slot] as f64);
            if qa1 <= 1e-6 || qd1 <= 1e-6 || qc1 <= 1e-6 { continue; }
            checked += 1;
            let ra = qa0 / qa1;
            let rd = qd0 / qd1;
            let rc = qc0 / qc1;
            max_r_err = max_r_err.max((ra - (rd + rc - 1.0)).abs());
            let base = slot * ca.head_dim;
            for d in 0..ca.head_dim {
                let d_a = ca.out1_gpu[base + d] as f64 - ca.out0_gpu[base + d] as f64;
                let d_d = cd.out1_gpu[base + d] as f64 - cd.out0_gpu[base + d] as f64;
                let d_c = cc.out1_gpu[base + d] as f64 - cc.out0_gpu[base + d] as f64;
                max_v_err = max_v_err.max((ra * d_a - (rd * d_d + rc * d_c)).abs());
            }
        }
        println!("  Pisib_Sol_Partition_L01_p2 | checked_slots={checked} | max|r_A-(r_D+r_C-1)|={max_r_err:.3e} | max|r_A*dA-(r_D*dD+r_C*dC)|={max_v_err:.3e}");
    }
    let _ = std::io::stdout().flush();

    // Baseline across all 12 ensembles x 2 tempi
    let inv_n = 1.0 / n_ens as f64;
    let mut base_diff: Vec<Vec<Vec<f64>>> = (0..2)
        .map(|_| (0..N_TAPS).map(|_| vec![0.0f64; TAIL_F * 1280]).collect())
        .collect();
    for ti in 0..2 {
        for e in 0..n_ens {
            let (r0, _) = run_encoder_spec(&encoder, &stems[ti][e][0], &RopeFlipSpec::None, false);
            let (r1, _) = run_encoder_spec(&encoder, &stems[ti][e][1], &RopeFlipSpec::None, false);
            for tap in 0..N_TAPS {
                for i in 0..TAIL_F * 1280 {
                    base_diff[ti][tap][i] += (r0[tap][i] as f64 - r1[tap][i] as f64) * inv_n;
                }
            }
        }
    }
    println!("\nBASELINE_DONE (48 passes, elapsed={:.1}s)", t0.elapsed().as_secs_f64());

    let w_starts = [12usize, 60]; // W1 (+240..+1200 ms), W2 (+1200..+2160 ms)
    // Print baseline k3/k4/k5 magnitudes to confirm exact parity with 1bcf413e!
    println!("\n=== BASELINE ARM-B FULL-D MAGNITUDES (W1 / W2) ===");
    for (ti, tname) in [(0, "T=240ms"), (1, "T=320ms")] {
        for tap in 0..N_TAPS {
            let w1_k3 = cvec_norm(&dft_vec_48(&base_diff[ti][tap], 1280, w_starts[0], w_starts[0], 3).0, &dft_vec_48(&base_diff[ti][tap], 1280, w_starts[0], w_starts[0], 3).1);
            let w1_k4 = cvec_norm(&dft_vec_48(&base_diff[ti][tap], 1280, w_starts[0], w_starts[0], 4).0, &dft_vec_48(&base_diff[ti][tap], 1280, w_starts[0], w_starts[0], 4).1);
            let w1_k5 = cvec_norm(&dft_vec_48(&base_diff[ti][tap], 1280, w_starts[0], w_starts[0], 5).0, &dft_vec_48(&base_diff[ti][tap], 1280, w_starts[0], w_starts[0], 5).1);
            let w2_k3 = cvec_norm(&dft_vec_48(&base_diff[ti][tap], 1280, w_starts[1], w_starts[1], 3).0, &dft_vec_48(&base_diff[ti][tap], 1280, w_starts[1], w_starts[1], 3).1);
            let w2_k4 = cvec_norm(&dft_vec_48(&base_diff[ti][tap], 1280, w_starts[1], w_starts[1], 4).0, &dft_vec_48(&base_diff[ti][tap], 1280, w_starts[1], w_starts[1], 4).1);
            let w2_k5 = cvec_norm(&dft_vec_48(&base_diff[ti][tap], 1280, w_starts[1], w_starts[1], 5).0, &dft_vec_48(&base_diff[ti][tap], 1280, w_starts[1], w_starts[1], 5).1);
            println!(
                "  {tname} {:3} | W1: k3={w1_k3:.4} k4={w1_k4:.4} k5={w1_k5:.4} | W2: k3={w2_k3:.4} k4={w2_k4:.4} k5={w2_k5:.4}",
                TAP_NAMES[tap]
            );
        }
    }
    let _ = std::io::stdout().flush();

    // Full Causal Intervention Matrix:
    // Part 1: Sol L01 Stem-Split (DiffStem vs CommonStem vs AllPrefix) for pair i=2 (298ms) & i=1 (193.5ms)
    // Part 2: Astra Cross-Join Layer x Pair Sweep (L01, L04, L08, L16 x pairs i=2, i=1, control i=8)
    let jobs = vec![
        // L01: AllPrefix + DiffStem + CommonStem for p2 and p1, plus p8 control
        JobSpec { name: "L01_p2_AllPrefix ", layer: 1, pair: 2, kind: JobKind::TailPos },
        JobSpec { name: "L01_p2_DiffStem  ", layer: 1, pair: 2, kind: JobKind::DiffStem },
        JobSpec { name: "L01_p2_CommonStem", layer: 1, pair: 2, kind: JobKind::CommonStem },
        JobSpec { name: "L01_p1_AllPrefix ", layer: 1, pair: 1, kind: JobKind::TailPos },
        JobSpec { name: "L01_p1_DiffStem  ", layer: 1, pair: 1, kind: JobKind::DiffStem },
        JobSpec { name: "L01_p1_CommonStem", layer: 1, pair: 1, kind: JobKind::CommonStem },
        JobSpec { name: "L01_p8_AllPrefix ", layer: 1, pair: 8, kind: JobKind::TailPos },
        // L04, L08, L16 x p2, p1, p8
        JobSpec { name: "L04_p2_AllPrefix ", layer: 4, pair: 2, kind: JobKind::TailPos },
        JobSpec { name: "L04_p1_AllPrefix ", layer: 4, pair: 1, kind: JobKind::TailPos },
        JobSpec { name: "L04_p8_AllPrefix ", layer: 4, pair: 8, kind: JobKind::TailPos },
        JobSpec { name: "L08_p2_AllPrefix ", layer: 8, pair: 2, kind: JobKind::TailPos },
        JobSpec { name: "L08_p1_AllPrefix ", layer: 8, pair: 1, kind: JobKind::TailPos },
        JobSpec { name: "L08_p8_AllPrefix ", layer: 8, pair: 8, kind: JobKind::TailPos },
        JobSpec { name: "L16_p2_AllPrefix ", layer: 16, pair: 2, kind: JobKind::TailPos },
        JobSpec { name: "L16_p1_AllPrefix ", layer: 16, pair: 1, kind: JobKind::TailPos },
        JobSpec { name: "L16_p8_AllPrefix ", layer: 16, pair: 8, kind: JobKind::TailPos },
    ];

    println!("\n=== RUNNING {} CAUSAL INTERVENTIONS (x 2 TEMPI x 12 ENSEMBLES x 2 PARTNERS) ===", jobs.len());
    for job in &jobs {
        println!("\n----------------------------------------------------------------------------------------------------------");
        println!("JOB: {} (layer=L{:02}, pair=i={}, kind={:?})", job.name.trim(), job.layer, job.pair, job.kind);
        for (ti, tname) in [(0, "T=240ms"), (1, "T=320ms")] {
            let mut flip_diff: Vec<Vec<f64>> = (0..N_TAPS).map(|_| vec![0.0f64; TAIL_F * 1280]).collect();
            let mut dec_delta_diff = vec![0.0f64; DECOMP_LEN * ATTN_DIM];
            let mut dec_t1_diff = vec![0.0f64; DECOMP_LEN * ATTN_DIM];
            let mut dec_t2_diff = vec![0.0f64; DECOMP_LEN * ATTN_DIM];

            let mut tot_valid = 0usize;
            let mut tot_slots = 0usize;
            let mut max_id_err = 0.0f64;
            let mut max_gpu_err = 0.0f64;
            let mut max_vunch_err = 0.0f64;
            let mut sum_rms_d = 0.0f64;
            let mut sum_rms_t1 = 0.0f64;
            let mut sum_rms_t2 = 0.0f64;
            let mut sum_p0 = 0.0f64;
            let mut sum_dp = 0.0f64;

            for e in 0..n_ens {
                let spec = match job.kind {
                    JobKind::TailPos => RopeFlipSpec::FlipTailPos {
                        layer_1based: job.layer,
                        pair: job.pair,
                        flip_from: JOIN_PADDED,
                    },
                    JobKind::DiffStem => RopeFlipSpec::FlipPrefixKeysForTail {
                        layer_1based: job.layer,
                        pair: job.pair,
                        join_padded: JOIN_PADDED,
                        key_mask: diff_masks[ti][e].clone(),
                    },
                    JobKind::CommonStem => RopeFlipSpec::FlipPrefixKeysForTail {
                        layer_1based: job.layer,
                        pair: job.pair,
                        join_padded: JOIN_PADDED,
                        key_mask: common_masks[ti][e].clone(),
                    },
                };

                let (r0, c0) = run_encoder_spec(&encoder, &stems[ti][e][0], &spec, true);
                let (r1, c1) = run_encoder_spec(&encoder, &stems[ti][e][1], &spec, true);
                for tap in 0..N_TAPS {
                    for i in 0..TAIL_F * 1280 {
                        flip_diff[tap][i] += (r0[tap][i] as f64 - r1[tap][i] as f64) * inv_n;
                    }
                }
                let d0 = compute_clip_decomp(c0.as_ref().unwrap());
                let d1 = compute_clip_decomp(c1.as_ref().unwrap());
                for d in [&d0, &d1] {
                    tot_valid += d.valid_slots;
                    tot_slots += d.total_slots;
                    max_id_err = max_id_err.max(d.max_id_err);
                    max_gpu_err = max_gpu_err.max(d.max_gpu_err);
                    max_vunch_err = max_vunch_err.max(d.max_vunch_err);
                    sum_rms_d += d.rms_delta / (2 * n_ens) as f64;
                    sum_rms_t1 += d.rms_t1_mass / (2 * n_ens) as f64;
                    sum_rms_t2 += d.rms_t2_select / (2 * n_ens) as f64;
                    sum_p0 += d.mean_p0 / (2 * n_ens) as f64;
                    sum_dp += d.mean_dp_abs / (2 * n_ens) as f64;
                }
                for i in 0..DECOMP_LEN * ATTN_DIM {
                    dec_delta_diff[i] += (d0.delta_frames[i] - d1.delta_frames[i]) * inv_n;
                    dec_t1_diff[i] += (d0.t1_frames[i] - d1.t1_frames[i]) * inv_n;
                    dec_t2_diff[i] += (d0.t2_frames[i] - d1.t2_frames[i]) * inv_n;
                }
            }

            // Print Astra pre-output-proj decomposition summary (per-clip + partner-diff W1 k3/k4/k5)
            let valid_pct = 100.0 * tot_valid as f64 / tot_slots.max(1) as f64;
            let sel_share = 100.0 * sum_rms_t2 / (sum_rms_t1 + sum_rms_t2).max(1e-15);
            let dd_k3 = cvec_norm(&dft_vec_48(&dec_delta_diff, ATTN_DIM, 12, 0, 3).0, &dft_vec_48(&dec_delta_diff, ATTN_DIM, 12, 0, 3).1);
            let t1_k3 = cvec_norm(&dft_vec_48(&dec_t1_diff, ATTN_DIM, 12, 0, 3).0, &dft_vec_48(&dec_t1_diff, ATTN_DIM, 12, 0, 3).1);
            let t2_k3 = cvec_norm(&dft_vec_48(&dec_t2_diff, ATTN_DIM, 12, 0, 3).0, &dft_vec_48(&dec_t2_diff, ATTN_DIM, 12, 0, 3).1);
            let dd_k5 = cvec_norm(&dft_vec_48(&dec_delta_diff, ATTN_DIM, 12, 0, 5).0, &dft_vec_48(&dec_delta_diff, ATTN_DIM, 12, 0, 5).1);
            let t1_k5 = cvec_norm(&dft_vec_48(&dec_t1_diff, ATTN_DIM, 12, 0, 5).0, &dft_vec_48(&dec_t1_diff, ATTN_DIM, 12, 0, 5).1);
            let t2_k5 = cvec_norm(&dft_vec_48(&dec_t2_diff, ATTN_DIM, 12, 0, 5).0, &dft_vec_48(&dec_t2_diff, ATTN_DIM, 12, 0, 5).1);
            let dd_k4 = cvec_norm(&dft_vec_48(&dec_delta_diff, ATTN_DIM, 12, 0, 4).0, &dft_vec_48(&dec_delta_diff, ATTN_DIM, 12, 0, 4).1);
            let t1_k4 = cvec_norm(&dft_vec_48(&dec_t1_diff, ATTN_DIM, 12, 0, 4).0, &dft_vec_48(&dec_t1_diff, ATTN_DIM, 12, 0, 4).1);
            let t2_k4 = cvec_norm(&dft_vec_48(&dec_t2_diff, ATTN_DIM, 12, 0, 4).0, &dft_vec_48(&dec_t2_diff, ATTN_DIM, 12, 0, 4).1);
            println!(
                "  [{tname}] ATTN_DECOMP(L{:02}): valid={valid_pct:5.1}% p0={sum_p0:.3} |dp|={sum_dp:.4} | per-clip RMS: d={sum_rms_d:.4} mass={sum_rms_t1:.4} sel={sum_rms_t2:.4} (sel%={sel_share:4.1}%) | err(id={max_id_err:.1e},gpu={max_gpu_err:.1e},v={max_vunch_err:.1e})",
                job.layer
            );
            println!(
                "  [{tname}] ATTN_DIFF_W1(2048): k3(tot={dd_k3:.4}, mass={t1_k3:.4}, sel={t2_k3:.4}) | k4(tot={dd_k4:.4}, mass={t1_k4:.4}, sel={t2_k4:.4}) | k5(tot={dd_k5:.4}, mass={t1_k5:.4}, sel={t2_k5:.4})"
            );

            // Print downstream signed vector delta at relevant taps >= job.layer (W1 & W2)
            for tap in 0..N_TAPS {
                if TAP_LAYERS[tap] < job.layer {
                    continue;
                }
                for (wi, wname) in [(0, "W1"), (1, "W2")] {
                    let ws = w_starts[wi];
                    let b3 = dft_vec_48(&base_diff[ti][tap], 1280, ws, ws, 3);
                    let f3 = dft_vec_48(&flip_diff[tap], 1280, ws, ws, 3);
                    let (nb3, nf3, nd3, cos3) = cvec_delta_stats(&b3, &f3);

                    let b4 = dft_vec_48(&base_diff[ti][tap], 1280, ws, ws, 4);
                    let f4 = dft_vec_48(&flip_diff[tap], 1280, ws, ws, 4);
                    let (nb4, nf4, nd4, cos4) = cvec_delta_stats(&b4, &f4);

                    let b5 = dft_vec_48(&base_diff[ti][tap], 1280, ws, ws, 5);
                    let f5 = dft_vec_48(&flip_diff[tap], 1280, ws, ws, 5);
                    let (nb5, nf5, nd5, cos5) = cvec_delta_stats(&b5, &f5);

                    println!(
                        "    [{tname}] {:3} {wname} | k3: {nb3:.4}->{nf3:.4} d/b={:5.2} cos={cos3:+.3} | k4: {nb4:.4}->{nf4:.4} d/b={:5.2} cos={cos4:+.3} | k5: {nb5:.4}->{nf5:.4} d/b={:5.2} cos={cos5:+.3}",
                        TAP_NAMES[tap],
                        nd3 / nb3.max(1e-12),
                        nd4 / nb4.max(1e-12),
                        nd5 / nb5.max(1e-12),
                    );
                }
            }
            let _ = std::io::stdout().flush();
        }
    }

    println!("\nVOXTRAL_ROPE_CAUSAL_OK elapsed={:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}
