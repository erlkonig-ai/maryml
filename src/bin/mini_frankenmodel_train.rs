//! Controlled 4-arm offline qualification of the Inkling 2 Mini -> SmolVLA
//! Frankenmodel graft on the 85 real Pollen `reachy-mini-emotions-library` clips
//! (pure Rust + Burn CUDA on GB10, zero Python, zero disposable minds).
//!
//! Arms (evaluated on the exact same 17 unseen held-out clips, in the exact same
//! absolute-normalized metric denominator, against Global Mean-Pose,
//! Hold-Current-Pose, and Damped-Velocity baselines, strictly on inference `Bk`):
//!   A: `july_s1_repro`        — Pass 2, no state, absolute targets, pure L_flow
//!   B: `state_delta`          — Pass 2, state_proj(s0,v0) + delta targets, pure L_flow
//!   C: `state_delta_smooth`   — Pass 2, state_proj(s0,v0) + delta + implied-endpoint smoothness
//!   D: `pass0_shallow_smooth` — Pass 0 (shallow 1-pass), state_proj(s0,v0) + delta + smoothness

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use burn::backend::Autodiff;
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::{Distribution, TensorData};
use mary::models::inkling::seam::Bk as Inner;
use mary::models::smolvla::denoiser::ExpertDenoiser;
use mary::models::smolvla::graft::{
    GraftActionHead, GraftConfig, flow_matching_smooth_loss, masked_denoise_masks,
};
use mary::models::smolvla::layers::ExpertLayer;
use mary::models::smolvla::projections::Linear;
use mary::nn::weight_loader::{SingleFileLoader, WeightLoader};

type B = Autodiff<Inner>;
const MAGIC: &[u8; 8] = b"MFRK0001";
const ADIM: usize = 9;
const ACT_DIM: usize = 32;

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32_vec(r: &mut impl Read, n: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

struct WindowRec {
    clip_idx: usize,
    is_held: bool,
    s0: [f32; ADIM],
    v0: [f32; ADIM],
    actions: Vec<f32>, // [chunk * ADIM]
}

struct Dataset {
    n_clips: usize,
    lp_max: usize,
    hidden: usize,
    chunk: usize,
    valid_lens: Vec<usize>,
    feats_p0: Vec<f32>,
    feats_p2: Vec<f32>,
    feats_fin: Vec<f32>,
    windows: Vec<WindowRec>,
}

fn load_dataset(path: &Path) -> Result<Dataset> {
    let mut r = BufReader::new(File::open(path).with_context(|| format!("open {}", path.display()))?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    ensure!(&magic == MAGIC, "bad dataset magic");
    let n_clips = read_u32(&mut r)? as usize;
    let n_windows = read_u32(&mut r)? as usize;
    let lp_max = read_u32(&mut r)? as usize;
    let hidden = read_u32(&mut r)? as usize;
    let chunk = read_u32(&mut r)? as usize;
    let adim = read_u32(&mut r)? as usize;
    ensure!(adim == ADIM, "unexpected adim {adim}");

    let mut valid_lens = Vec::with_capacity(n_clips);
    for _ in 0..n_clips {
        valid_lens.push(read_u32(&mut r)? as usize);
        let _is_held = read_u32(&mut r)?;
    }
    let feat_len = n_clips * lp_max * hidden;
    let feats_p0 = read_f32_vec(&mut r, feat_len)?;
    let feats_p2 = read_f32_vec(&mut r, feat_len)?;
    let feats_fin = read_f32_vec(&mut r, feat_len)?;

    let mut windows = Vec::with_capacity(n_windows);
    for _ in 0..n_windows {
        let clip_idx = read_u32(&mut r)? as usize;
        let is_held = read_u32(&mut r)? != 0;
        let s0_v = read_f32_vec(&mut r, ADIM)?;
        let v0_v = read_f32_vec(&mut r, ADIM)?;
        let actions = read_f32_vec(&mut r, chunk * ADIM)?;
        let mut s0 = [0.0f32; ADIM];
        let mut v0 = [0.0f32; ADIM];
        s0.copy_from_slice(&s0_v);
        v0.copy_from_slice(&v0_v);
        windows.push(WindowRec {
            clip_idx,
            is_held,
            s0,
            v0,
            actions,
        });
    }
    Ok(Dataset {
        n_clips,
        lp_max,
        hidden,
        chunk,
        valid_lens,
        feats_p0,
        feats_p2,
        feats_fin,
        windows,
    })
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.uniform01().max(1e-7);
        let u2 = self.uniform01();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

struct AdamState {
    m: Tensor<Inner, 2>,
    v: Tensor<Inner, 2>,
}

struct AdamW {
    b1: f32,
    b2: f32,
    eps: f32,
    wd: f32,
    step: usize,
    st: HashMap<String, AdamState>,
}

impl AdamW {
    fn new(wd: f32) -> Self {
        Self {
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
            wd,
            step: 0,
            st: HashMap::new(),
        }
    }
    fn step_param(
        &mut self,
        key: &str,
        lr: f32,
        p: Tensor<Inner, 2>,
        g: Tensor<Inner, 2>,
    ) -> Tensor<Inner, 2> {
        let s = self.st.entry(key.into()).or_insert_with(|| {
            let (sh, d) = (p.dims(), p.device());
            AdamState {
                m: Tensor::zeros(sh, &d),
                v: Tensor::zeros(sh, &d),
            }
        });
        s.m = s.m.clone() * self.b1 + g.clone() * (1.0 - self.b1);
        s.v = s.v.clone() * self.b2 + g.clone() * g * (1.0 - self.b2);
        let t = self.step as f32 + 1.0;
        let mh = s.m.clone() / (1.0 - self.b1.powf(t));
        let vh = s.v.clone() / (1.0 - self.b2.powf(t));
        let upd = mh / (vh.sqrt() + self.eps) + p.clone() * self.wd;
        p - upd * lr
    }
}

struct Lora {
    a: Tensor<B, 2>,
    b: Tensor<B, 2>,
    scale: f64,
}

impl Lora {
    fn new(inf: usize, outf: usize, r: usize, alpha: f32, dev: &CudaDevice) -> Self {
        let bound = (1.0 / inf as f64).sqrt();
        let a = Tensor::<B, 2>::random([r, inf], Distribution::Uniform(-bound, bound), dev)
            .require_grad();
        let b = Tensor::<B, 2>::zeros([outf, r], dev).require_grad();
        Self {
            a,
            b,
            scale: alpha as f64 / r as f64,
        }
    }
    fn delta(&self) -> Tensor<B, 2> {
        self.b.clone().matmul(self.a.clone()).mul_scalar(self.scale)
    }
    fn delta_inner(&self) -> Tensor<Inner, 2> {
        self.b
            .clone()
            .inner()
            .matmul(self.a.clone().inner())
            .mul_scalar(self.scale)
    }
    fn nparam(&self) -> usize {
        self.a.dims()[0] * self.a.dims()[1] + self.b.dims()[0] * self.b.dims()[1]
    }
}

struct NormStats {
    abs_mean: [f32; ADIM],
    abs_std: [f32; ADIM],
    del_mean: [f32; ADIM],
    del_std: [f32; ADIM],
    vel_std: [f32; ADIM],
}

fn compute_train_stats(ds: &Dataset, train_idx: &[usize]) -> NormStats {
    let mut abs_sum = [0.0f64; ADIM];
    let mut del_sum = [0.0f64; ADIM];
    let mut count = 0.0f64;
    for &wi in train_idx {
        let w = &ds.windows[wi];
        for step in 0..ds.chunk {
            for d in 0..ADIM {
                let a = w.actions[step * ADIM + d] as f64;
                abs_sum[d] += a;
                del_sum[d] += a - w.s0[d] as f64;
            }
            count += 1.0;
        }
    }
    let mut abs_mean = [0.0f32; ADIM];
    let mut del_mean = [0.0f32; ADIM];
    for d in 0..ADIM {
        abs_mean[d] = (abs_sum[d] / count) as f32;
        del_mean[d] = (del_sum[d] / count) as f32;
    }

    let mut abs_var = [0.0f64; ADIM];
    let mut del_var = [0.0f64; ADIM];
    let mut vel_var = [0.0f64; ADIM];
    for &wi in train_idx {
        let w = &ds.windows[wi];
        for d in 0..ADIM {
            let v = w.v0[d] as f64;
            vel_var[d] += v * v;
        }
        for step in 0..ds.chunk {
            for d in 0..ADIM {
                let a = w.actions[step * ADIM + d] as f64;
                let da = a - w.s0[d] as f64;
                abs_var[d] += (a - abs_mean[d] as f64).powi(2);
                del_var[d] += (da - del_mean[d] as f64).powi(2);
            }
        }
    }
    let mut abs_std = [0.0f32; ADIM];
    let mut del_std = [0.0f32; ADIM];
    let mut vel_std = [0.0f32; ADIM];
    for d in 0..ADIM {
        abs_std[d] = ((abs_var[d] / count).sqrt() as f32).max(1e-3);
        del_std[d] = ((del_var[d] / count).sqrt() as f32).max(1e-3);
        vel_std[d] = ((vel_var[d] / train_idx.len() as f64).sqrt() as f32).max(1e-4);
    }
    NormStats {
        abs_mean,
        abs_std,
        del_mean,
        del_std,
        vel_std,
    }
}

/// Score predicted absolute physical trajectories `preds: [N][chunk*ADIM]`
/// against held-out ground truth in the COMMON absolute-normalized denominator
/// (using train `abs_mean`/`abs_std`), plus normalized RMS second-difference jerk.
fn score_predictions(
    ds: &Dataset,
    held_idx: &[usize],
    preds: &[Vec<f32>],
    stats: &NormStats,
) -> (f64, f64, f64) {
    let mut sq_err = 0.0f64;
    let mut cnt = 0.0f64;
    let mut pred_j2 = 0.0f64;
    let mut gt_j2 = 0.0f64;
    let mut jcnt = 0.0f64;

    for (pi, &wi) in held_idx.iter().enumerate() {
        let w = &ds.windows[wi];
        let p = &preds[pi];
        for step in 0..ds.chunk {
            for d in 0..ADIM {
                let pn = (p[step * ADIM + d] - stats.abs_mean[d]) / stats.abs_std[d];
                let gn = (w.actions[step * ADIM + d] - stats.abs_mean[d]) / stats.abs_std[d];
                sq_err += ((pn - gn) as f64).powi(2);
                cnt += 1.0;
            }
        }
        for step in 1..(ds.chunk - 1) {
            for d in 0..ADIM {
                let pn_m = (p[(step - 1) * ADIM + d] - stats.abs_mean[d]) / stats.abs_std[d];
                let pn_0 = (p[step * ADIM + d] - stats.abs_mean[d]) / stats.abs_std[d];
                let pn_p = (p[(step + 1) * ADIM + d] - stats.abs_mean[d]) / stats.abs_std[d];
                let gn_m = (w.actions[(step - 1) * ADIM + d] - stats.abs_mean[d]) / stats.abs_std[d];
                let gn_0 = (w.actions[step * ADIM + d] - stats.abs_mean[d]) / stats.abs_std[d];
                let gn_p = (w.actions[(step + 1) * ADIM + d] - stats.abs_mean[d]) / stats.abs_std[d];
                pred_j2 += ((pn_p - 2.0 * pn_0 + pn_m) as f64).powi(2);
                gt_j2 += ((gn_p - 2.0 * gn_0 + gn_m) as f64).powi(2);
                jcnt += 1.0;
            }
        }
    }
    (sq_err / cnt, (pred_j2 / jcnt).sqrt(), (gt_j2 / jcnt).sqrt())
}

struct ArmSpec {
    name: &'static str,
    feat_kind: u8, // 0 = Pass 0, 1 = Pass 2, 2 = Final, 3 = Blind (zeros)
    state_conditioned: bool,
    delta_actions: bool,
    lambda_vel: f64,
    lambda_acc: f64,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let ds_path = PathBuf::from(arg(&args, "--dataset").context("--dataset required")?);
    let smolvla_path = PathBuf::from(arg(&args, "--smolvla").context("--smolvla required")?);
    let steps: usize = arg(&args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(1200);
    let batch: usize = arg(&args, "--batch").and_then(|s| s.parse().ok()).unwrap_or(16);
    let lr_max: f32 = arg(&args, "--lr").and_then(|s| s.parse().ok()).unwrap_or(3e-4);
    let rank: usize = arg(&args, "--rank").and_then(|s| s.parse().ok()).unwrap_or(8);
    let alpha: f32 = arg(&args, "--alpha").and_then(|s| s.parse().ok()).unwrap_or(16.0);
    let only_filter: Option<String> = arg(&args, "--only");

    let ds = load_dataset(&ds_path)?;
    let train_idx: Vec<usize> = (0..ds.windows.len()).filter(|&i| !ds.windows[i].is_held).collect();
    let held_idx: Vec<usize> = (0..ds.windows.len()).filter(|&i| ds.windows[i].is_held).collect();
    let stats = compute_train_stats(&ds, &train_idx);

    println!(
        "=== INKLING 2 MINI -> SMOLVLA FRANKENMODEL 4-ARM ABLATION (GB10 CUDA, ZERO SAMPLING) ==="
    );
    println!(
        "Dataset: {} clips, {} windows ({} train, {} held-out unseen clips), Lp_max={}, hidden={}, steps={steps}, batch={batch}",
        ds.n_clips,
        ds.windows.len(),
        train_idx.len(),
        held_idx.len(),
        ds.lp_max,
        ds.hidden
    );

    // Baselines on held-out unseen clips (common absolute-normalized denominator!)
    let pred_mean: Vec<Vec<f32>> = held_idx
        .iter()
        .map(|_| {
            let mut v = Vec::with_capacity(ds.chunk * ADIM);
            for _ in 0..ds.chunk {
                v.extend_from_slice(&stats.abs_mean);
            }
            v
        })
        .collect();
    let pred_hold: Vec<Vec<f32>> = held_idx
        .iter()
        .map(|&wi| {
            let s0 = ds.windows[wi].s0;
            let mut v = Vec::with_capacity(ds.chunk * ADIM);
            for _ in 0..ds.chunk {
                v.extend_from_slice(&s0);
            }
            v
        })
        .collect();
    // Fit single scalar damping gamma on train split for damped constant-velocity baseline
    let mut best_gamma = 0.85f32;
    let mut best_tr_mse = f64::MAX;
    for gi in 0..=18 {
        let g = 0.60 + 0.02 * gi as f32;
        let mut se = 0.0f64;
        let mut c = 0.0f64;
        for &wi in &train_idx {
            let w = &ds.windows[wi];
            let mut cur = w.s0;
            let mut vel = w.v0;
            for step in 0..ds.chunk {
                for d in 0..ADIM {
                    let e = (cur[d] - w.actions[step * ADIM + d]) / stats.abs_std[d];
                    se += (e as f64).powi(2);
                    c += 1.0;
                    vel[d] *= g;
                    cur[d] += vel[d];
                }
            }
        }
        if se / c < best_tr_mse {
            best_tr_mse = se / c;
            best_gamma = g;
        }
    }
    let pred_vel: Vec<Vec<f32>> = held_idx
        .iter()
        .map(|&wi| {
            let w = &ds.windows[wi];
            let mut cur = w.s0;
            let mut vel = w.v0;
            let mut v = Vec::with_capacity(ds.chunk * ADIM);
            for _ in 0..ds.chunk {
                v.extend_from_slice(&cur);
                for d in 0..ADIM {
                    vel[d] *= best_gamma;
                    cur[d] += vel[d];
                }
            }
            v
        })
        .collect();

    let (mse_mean, j_mean, gt_jerk) = score_predictions(&ds, &held_idx, &pred_mean, &stats);
    let (mse_hold, j_hold, _) = score_predictions(&ds, &held_idx, &pred_hold, &stats);
    let (mse_vel, j_vel, _) = score_predictions(&ds, &held_idx, &pred_vel, &stats);
    println!("Baselines on {} unseen held-out windows (common train-norm abs MSE | norm jerk, GT jerk={gt_jerk:.5}):", held_idx.len());
    println!("  Global mean-pose   : MSE = {mse_mean:.5} (1.000x mean) | jerk = {j_mean:.5}");
    println!("  Hold current pose  : MSE = {mse_hold:.5} ({:.3}x mean, 1.000x hold) | jerk = {j_hold:.5}", mse_hold / mse_mean);
    println!("  Damped const-vel   : MSE = {mse_vel:.5} ({:.3}x mean, {:.3}x hold, gamma={best_gamma:.2}) | jerk = {j_vel:.5}", mse_vel / mse_mean, mse_vel / mse_hold);

    let dev = CudaDevice::default();
    let loader = WeightLoader::SingleFile(SingleFileLoader::new(&smolvla_path));
    // Load frozen action head ONCE for train (Autodiff<Inner>) and ONCE for eval (Inner, zero autodiff!)
    let head_train = GraftActionHead::<B>::load(&loader, GraftConfig::inkling2_mini(), &dev);
    let head_eval = GraftActionHead::<Inner>::load(&loader, GraftConfig::inkling2_mini(), &dev);

    // Pre-generate deterministic held-out initial noise so all 4 arms see identical ODE noise
    let mut eval_rng = Rng::new(0xE7A1_2026_1208);
    let eval_noises: Vec<Vec<f32>> = (0..held_idx.len())
        .map(|_| (0..ds.chunk * ACT_DIM).map(|_| eval_rng.normal()).collect())
        .collect();

    let arms = [
        ArmSpec {
            name: "A_july_s1_repro_p2",
            feat_kind: 1,
            state_conditioned: false,
            delta_actions: false,
            lambda_vel: 0.0,
            lambda_acc: 0.0,
        },
        ArmSpec {
            name: "B_state_delta_p2",
            feat_kind: 1,
            state_conditioned: true,
            delta_actions: true,
            lambda_vel: 0.0,
            lambda_acc: 0.0,
        },
        ArmSpec {
            name: "C_state_delta_smooth_p2",
            feat_kind: 1,
            state_conditioned: true,
            delta_actions: true,
            lambda_vel: 2.0,
            lambda_acc: 4.0,
        },
        ArmSpec {
            name: "D_state_delta_smooth_p0",
            feat_kind: 0,
            state_conditioned: true,
            delta_actions: true,
            lambda_vel: 2.0,
            lambda_acc: 4.0,
        },
        ArmSpec {
            name: "E_state_delta_smooth_final",
            feat_kind: 2,
            state_conditioned: true,
            delta_actions: true,
            lambda_vel: 2.0,
            lambda_acc: 4.0,
        },
        ArmSpec {
            name: "F_blind_zero_hidden_ctrl",
            feat_kind: 3,
            state_conditioned: true,
            delta_actions: true,
            lambda_vel: 2.0,
            lambda_acc: 4.0,
        },
    ];
    let feats_zero = vec![0.0f32; ds.feats_p2.len()];

    let lora_names = [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ];
    let lin_dims = |lyr: &ExpertLayer<B>, nm: &str| -> (usize, usize) {
        let lin = match nm {
            "q_proj" => &lyr.q_proj,
            "k_proj" => &lyr.k_proj,
            "v_proj" => &lyr.v_proj,
            "o_proj" => &lyr.o_proj,
            "gate_proj" => &lyr.gate_proj,
            "up_proj" => &lyr.up_proj,
            "down_proj" => &lyr.down_proj,
            _ => unreachable!(),
        };
        let d = lin.weight.dims();
        (d[1], d[0])
    };

    struct ArmSummary {
        name: &'static str,
        final_flow: f32,
        held_mse: f64,
        vs_mean: f64,
        vs_hold: f64,
        held_jerk: f64,
        train_s: f64,
    }
    let mut results: Vec<ArmSummary> = Vec::new();

    for (ai, arm) in arms.iter().enumerate() {
        if let Some(ref flt) = only_filter {
            let keep = flt.split(',').any(|tok| arm.name.starts_with(tok.trim()));
            if !keep {
                continue;
            }
        }
        let t_arm = Instant::now();
        let mut rng = Rng::new(0xA100_0001 + (ai as u64) * 97);
        let feats_src = match arm.feat_kind {
            0 => &ds.feats_p0,
            1 => &ds.feats_p2,
            2 => &ds.feats_fin,
            _ => &feats_zero,
        };

        let mut head_tr = GraftActionHead::<B> {
            vlm_kv: head_train.vlm_kv.clone(),
            denoiser: ExpertDenoiser::load(&loader, &head_train.cfg, &dev),
            proj: mary::models::smolvla::projections::Projections::load(&loader, "model", &dev),
            cfg: head_train.cfg.clone(),
            graft: GraftConfig {
                backbone_hidden: ds.hidden,
                state_conditioned: arm.state_conditioned,
                delta_actions: arm.delta_actions,
            },
        };
        let _ = &mut head_tr;

        let pb = (2.0 / ds.hidden as f64).sqrt() * 0.5;
        let mut projector = Tensor::<B, 2>::random(
            [head_tr.cfg.vlm.width, ds.hidden],
            Distribution::Normal(0.0, pb),
            &dev,
        )
        .require_grad();
        let mut loras: HashMap<String, Lora> = HashMap::new();
        for l in 0..head_tr.denoiser.n_layers() {
            for nm in lora_names {
                let (inf, outf) = lin_dims(head_tr.denoiser.layer(l), nm);
                loras.insert(format!("{l}.{nm}"), Lora::new(inf, outf, rank, alpha, &dev));
            }
        }
        let n_lora: usize = loras.values().map(|x| x.nparam()).sum();
        if ai == 0 {
            println!(
                "Trainable per arm: projector {} + LoRA(r{rank}) {} = {} params",
                head_tr.cfg.vlm.width * ds.hidden,
                n_lora,
                head_tr.cfg.vlm.width * ds.hidden + n_lora
            );
        }

        let mut opt = AdamW::new(1e-4);
        let mut last_flow = 0.0f32;
        println!("\n--- Training {} ---", arm.name);

        for step in 1..=steps {
            let p = step as f32 / steps as f32;
            let lr = if step <= 60 {
                lr_max * (step as f32 / 60.0)
            } else {
                lr_max * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };

            let mut h_batch = Vec::with_capacity(batch * ds.lp_max * ds.hidden);
            let mut v_lens = Vec::with_capacity(batch);
            let mut st_batch = vec![0.0f32; batch * ACT_DIM];
            let mut a_batch = vec![0.0f32; batch * ds.chunk * ACT_DIM];
            let mut eps_batch = vec![0.0f32; batch * ds.chunk * ACT_DIM];
            let mut t_batch = Vec::with_capacity(batch);

            for bi in 0..batch {
                let wi = train_idx[rng.range(train_idx.len())];
                let w = &ds.windows[wi];
                let c_off = w.clip_idx * ds.lp_max * ds.hidden;
                h_batch.extend_from_slice(&feats_src[c_off..c_off + ds.lp_max * ds.hidden]);
                v_lens.push(ds.valid_lens[w.clip_idx]);

                for d in 0..ADIM {
                    st_batch[bi * ACT_DIM + d] = (w.s0[d] - stats.abs_mean[d]) / stats.abs_std[d];
                    st_batch[bi * ACT_DIM + ADIM + d] = w.v0[d] / stats.vel_std[d];
                }
                let t_val = 0.02 + 0.96 * rng.uniform01();
                t_batch.push(t_val);
                for stp in 0..ds.chunk {
                    for d in 0..ADIM {
                        let raw = w.actions[stp * ADIM + d];
                        let tgt = if arm.delta_actions {
                            ((raw - w.s0[d]) - stats.del_mean[d]) / stats.del_std[d]
                        } else {
                            (raw - stats.abs_mean[d]) / stats.abs_std[d]
                        };
                        a_batch[(bi * ds.chunk + stp) * ACT_DIM + d] = tgt;
                    }
                    for d in 0..ACT_DIM {
                        eps_batch[(bi * ds.chunk + stp) * ACT_DIM + d] = rng.normal();
                    }
                }
            }

            let h_t = Tensor::<B, 3>::from_data(
                TensorData::new(h_batch, [batch, ds.lp_max, ds.hidden]),
                &dev,
            );
            let st_t = if arm.state_conditioned {
                Some(Tensor::<B, 3>::from_data(
                    TensorData::new(st_batch, [batch, 1, ACT_DIM]),
                    &dev,
                ))
            } else {
                None
            };
            let a_t = Tensor::<B, 3>::from_data(
                TensorData::new(a_batch, [batch, ds.chunk, ACT_DIM]),
                &dev,
            );
            let eps_t = Tensor::<B, 3>::from_data(
                TensorData::new(eps_batch, [batch, ds.chunk, ACT_DIM]),
                &dev,
            );
            let t_t = Tensor::<B, 1>::from_data(TensorData::new(t_batch, [batch]), &dev);
            let t3 = t_t.clone().reshape([batch, 1, 1]);
            let x_t = eps_t.clone().mul(t3.clone()) + a_t.clone().mul(t3.neg().add_scalar(1.0));
            let v_star = eps_t - a_t.clone();

            let adapted: Vec<ExpertLayer<B>> = (0..head_tr.denoiser.n_layers())
                .map(|l| {
                    head_tr.denoiser.layer(l).map_linears(|nm, lin| {
                        let delta = loras[&format!("{l}.{nm}")].delta();
                        Linear {
                            weight: lin.weight.clone() + delta,
                            bias: lin.bias.clone(),
                        }
                    })
                })
                .collect();

            let (ck, cv) = head_tr.build_prefix_kv(&projector, h_t, st_t, &dev);
            let (sp, qp, sm, cm) = masked_denoise_masks::<B>(
                ds.lp_max,
                &v_lens,
                arm.state_conditioned,
                ds.chunk,
                &dev,
            );
            let v_hat = head_tr.predict_velocity(
                &adapted, ck, cv, x_t.clone(), t_t.clone(), sp, qp, sm, cm, &dev,
            );
            let (loss, l_flow, l_vel, l_acc) = flow_matching_smooth_loss(
                v_hat,
                v_star,
                x_t,
                a_t,
                t_t,
                ADIM,
                arm.lambda_vel,
                arm.lambda_acc,
            );

            let grads = loss.backward();
            opt.step += 1;

            if let Some(gp) = projector.grad(&grads) {
                let np = opt.step_param("projector", lr, projector.inner(), gp);
                projector = Tensor::<B, 2>::from_inner(np).require_grad();
            }
            for (k, lo) in loras.iter_mut() {
                if let Some(ga) = lo.a.grad(&grads) {
                    let na = opt.step_param(&format!("{k}.a"), lr, lo.a.clone().inner(), ga);
                    lo.a = Tensor::<B, 2>::from_inner(na).require_grad();
                }
                if let Some(gb) = lo.b.grad(&grads) {
                    let nb = opt.step_param(&format!("{k}.b"), lr, lo.b.clone().inner(), gb);
                    lo.b = Tensor::<B, 2>::from_inner(nb).require_grad();
                }
            }

            if step == 1 || step % 300 == 0 || step == steps {
                last_flow = l_flow.inner().into_scalar();
                let lv: f32 = l_vel.inner().into_scalar();
                let la: f32 = l_acc.inner().into_scalar();
                println!(
                    "  step {:>4}/{steps} | flow={last_flow:.4} vel={lv:.5} acc={la:.5} ({:.1}s)",
                    step,
                    t_arm.elapsed().as_secs_f64()
                );
            }
        }

        // Held-out evaluation STRICTLY on plain inference backend `Inner` (no Autodiff!)
        let eval_head = GraftActionHead::<Inner> {
            vlm_kv: head_eval.vlm_kv.clone(),
            denoiser: ExpertDenoiser::load(&loader, &head_eval.cfg, &dev),
            proj: mary::models::smolvla::projections::Projections::load(&loader, "model", &dev),
            cfg: head_eval.cfg.clone(),
            graft: GraftConfig {
                backbone_hidden: ds.hidden,
                state_conditioned: arm.state_conditioned,
                delta_actions: arm.delta_actions,
            },
        };
        let eval_layers: Vec<ExpertLayer<Inner>> = (0..eval_head.denoiser.n_layers())
            .map(|l| {
                eval_head.denoiser.layer(l).map_linears(|nm, lin| {
                    let delta = loras[&format!("{l}.{nm}")].delta_inner();
                    Linear {
                        weight: lin.weight.clone() + delta,
                        bias: lin.bias.clone(),
                    }
                })
            })
            .collect();
        let proj_inner = projector.inner();

        let mut held_preds: Vec<Vec<f32>> = Vec::with_capacity(held_idx.len());
        let eval_bs = 16usize;
        for start in (0..held_idx.len()).step_by(eval_bs) {
            let end = (start + eval_bs).min(held_idx.len());
            let bsz = end - start;
            let mut h_b = Vec::with_capacity(bsz * ds.lp_max * ds.hidden);
            let mut vl = Vec::with_capacity(bsz);
            let mut st_b = vec![0.0f32; bsz * ACT_DIM];
            let mut n_b = Vec::with_capacity(bsz * ds.chunk * ACT_DIM);
            for (bi, pos_i) in (start..end).enumerate() {
                let w = &ds.windows[held_idx[pos_i]];
                let c_off = w.clip_idx * ds.lp_max * ds.hidden;
                h_b.extend_from_slice(&feats_src[c_off..c_off + ds.lp_max * ds.hidden]);
                vl.push(ds.valid_lens[w.clip_idx]);
                for d in 0..ADIM {
                    st_b[bi * ACT_DIM + d] = (w.s0[d] - stats.abs_mean[d]) / stats.abs_std[d];
                    st_b[bi * ACT_DIM + ADIM + d] = w.v0[d] / stats.vel_std[d];
                }
                n_b.extend_from_slice(&eval_noises[pos_i]);
            }
            let h_t = Tensor::<Inner, 3>::from_data(
                TensorData::new(h_b, [bsz, ds.lp_max, ds.hidden]),
                &dev,
            );
            let st_t = if arm.state_conditioned {
                Some(Tensor::<Inner, 3>::from_data(
                    TensorData::new(st_b, [bsz, 1, ACT_DIM]),
                    &dev,
                ))
            } else {
                None
            };
            let n_t = Tensor::<Inner, 3>::from_data(
                TensorData::new(n_b, [bsz, ds.chunk, ACT_DIM]),
                &dev,
            );
            let out = eval_head.rollout_masked_with_layers(
                &eval_layers,
                &proj_inner,
                h_t,
                &vl,
                st_t,
                n_t,
                eval_head.cfg.num_steps,
                &dev,
            );
            let out_v: Vec<f32> = out.into_data().convert::<f32>().to_vec().unwrap();
            for (bi, pos_i) in (start..end).enumerate() {
                let w = &ds.windows[held_idx[pos_i]];
                let mut pred = vec![0.0f32; ds.chunk * ADIM];
                for stp in 0..ds.chunk {
                    for d in 0..ADIM {
                        let y = out_v[(bi * ds.chunk + stp) * ACT_DIM + d];
                        pred[stp * ADIM + d] = if arm.delta_actions {
                            w.s0[d] + (y * stats.del_std[d] + stats.del_mean[d])
                        } else {
                            y * stats.abs_std[d] + stats.abs_mean[d]
                        };
                    }
                }
                held_preds.push(pred);
            }
        }

        let (hmse, hjerk, _) = score_predictions(&ds, &held_idx, &held_preds, &stats);
        let vs_mean = hmse / mse_mean;
        let vs_hold = hmse / mse_hold;
        println!(
            "  => {} HELD-OUT: MSE={hmse:.5} ({vs_mean:.3}x mean, {vs_hold:.3}x hold) | jerk={hjerk:.5} (GT={gt_jerk:.5}) | {:.1}s",
            arm.name,
            t_arm.elapsed().as_secs_f64()
        );
        results.push(ArmSummary {
            name: arm.name,
            final_flow: last_flow,
            held_mse: hmse,
            vs_mean,
            vs_hold,
            held_jerk: hjerk,
            train_s: t_arm.elapsed().as_secs_f64(),
        });
    }

    println!("\n=== SUMMARY TABLE (17 UNSEEN HELD-OUT CLIPS, {} WINDOWS, GT JERK={gt_jerk:.5}) ===", held_idx.len());
    println!("{:<26} | {:>9} | {:>8} | {:>8} | {:>9} | {:>6}", "Arm", "Held MSE", "vs Mean", "vs Hold", "Norm Jerk", "Time");
    println!("{:<26} | {:9.5} | {:7.3}x | {:7.3}x | {:9.5} |      -", "Baseline: Global Mean", mse_mean, 1.0, mse_mean / mse_hold, j_mean);
    println!("{:<26} | {:9.5} | {:7.3}x | {:7.3}x | {:9.5} |      -", "Baseline: Hold Current s0", mse_hold, mse_hold / mse_mean, 1.0, j_hold);
    println!("{:<26} | {:9.5} | {:7.3}x | {:7.3}x | {:9.5} |      -", "Baseline: Damped ConstVel", mse_vel, mse_vel / mse_mean, mse_vel / mse_hold, j_vel);
    for r in &results {
        println!(
            "{:<26} | {:9.5} | {:7.3}x | {:7.3}x | {:9.5} | {:5.1}s",
            r.name, r.held_mse, r.vs_mean, r.vs_hold, r.held_jerk, r.train_s
        );
        let _ = r.final_flow;
    }
    println!("MINI_FRANKEN_TRAIN_OK");
    Ok(())
}
