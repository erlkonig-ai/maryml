//! Frankenmodel graft seam: retarget SmolVLA's 98M flow-matching action expert
//! onto hidden states tapped from another backbone (such as Inkling 2 Mini's
//! 2304-wide looped core via `MiniSession::append_tapped` or
//! `MiniSession::append_with_images_tapped`).
//!
//! Compared to July 2026's exploratory Gemma-4 S1 prototype (`wiki:3df5caa2`):
//! - Loads ONLY the 16 SmolVLA VLM `input_layernorm + k_proj + v_proj` layers
//!   (`9.85M` params, ~39 MB in f32) instead of the entire 350M VLM tower.
//! - Properly appends current proprioceptive state via `state_proj(s_0)` to the
//!   pseudo-prefix (`[B, Lp + 1, 960]`) and supports state-relative delta actions
//!   (`a = s_0 + delta`) so the expert knows where the head currently is.
//! - Supplies an implied-endpoint temporal smoothness loss
//!   (`flow_matching_smooth_loss`) over `a_hat = x_t - t * v_hat` (first- and
//!   second-difference matching) to eliminate high-frequency trajectory jitter.
//! - Stays 100% backend-generic `<B: Backend>` so inference runs directly on
//!   Inkling 2 Mini's `Bk = Cuda<f32>` device tensors with zero host roundtrip.

use std::path::Path;

use burn::prelude::*;
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Distribution, TensorData};
use ed25519_dalek::SigningKey;
use triblespace::prelude::blobencodings::UTF8String;
use triblespace::prelude::{BlobStorePut, Fragment, Id, Pile, entity};

use super::config::{SmolVlaConfig, TowerConfig};
use super::denoiser::ExpertDenoiser;
use super::layers::{ExpertLayer, ROPE_MAX_WAVELENGTH, RmsNorm};
use super::pipeline::denoise_masks;
use super::projections::{Linear, Projections};
use super::rope::apply_rope;
use super::sampler::sample_actions;
use super::suffix::embed_suffix;
use crate::nn::weight_loader::WeightLoader;

/// Configuration of the foreign-backbone graft seam.
#[derive(Debug, Clone, Copy)]
pub struct GraftConfig {
    /// Width of the tapped backbone hidden state (2304 for Inkling 2 Mini).
    pub backbone_hidden: usize,
    /// Append `state_proj(s_0)` to the projected prefix (`[B, Lp+1, 960]`).
    pub state_conditioned: bool,
    /// Predict relative deltas `a - s_0` (reconstructed as `s_0 + delta` at rollout).
    pub delta_actions: bool,
}

impl GraftConfig {
    /// Inkling 2 Mini (`inkling2_loop`, hidden_size = 2304) with state
    /// conditioning and delta-action parameterization.
    pub fn inkling2_mini() -> Self {
        Self {
            backbone_hidden: 2304,
            state_conditioned: true,
            delta_actions: true,
        }
    }
}

/// Lightweight per-layer VLM K/V projection slice: `input_layernorm`, `k_proj`
/// (960->320), `v_proj` (960->320). Omits Q/O/MLP (~97% smaller than full VLM).
#[derive(Clone)]
pub struct VlmKvLayer<B: Backend> {
    pub input_layernorm: RmsNorm<B>,
    pub k_proj: Linear<B>,
    pub v_proj: Linear<B>,
}

impl<B: Backend> VlmKvLayer<B> {
    pub fn load(loader: &WeightLoader, prefix: &str, cfg: TowerConfig, device: &B::Device) -> Self {
        Self {
            input_layernorm: RmsNorm::load(
                loader,
                &format!("{prefix}.input_layernorm.weight"),
                cfg.rms_norm_eps,
                device,
            ),
            k_proj: Linear::load(loader, &format!("{prefix}.self_attn.k_proj"), false, device),
            v_proj: Linear::load(loader, &format!("{prefix}.self_attn.v_proj"), false, device),
        }
    }
}

/// All 16 SmolVLA VLM K/V projection layers (`9.85M` params total).
#[derive(Clone)]
pub struct VlmKvProjections<B: Backend> {
    pub layers: Vec<VlmKvLayer<B>>,
}

impl<B: Backend> VlmKvProjections<B> {
    pub fn load(loader: &WeightLoader, cfg: &SmolVlaConfig, device: &B::Device) -> Self {
        let prefix = "model.vlm_with_expert.vlm.model.text_model";
        let layers = (0..cfg.vlm.n_layers)
            .map(|i| VlmKvLayer::load(loader, &format!("{prefix}.layers.{i}"), cfg.vlm, device))
            .collect();
        Self { layers }
    }

    /// Map a pseudo-VLM residual stream `r: [B, L, 960]` into the stacked
    /// per-layer prefix KV cache `([n_layers, B, L, Hkv, Dh], ...)` with K
    /// RoPE'd at positions `0..L`.
    pub fn project_kv(
        &self,
        r: Tensor<B, 3>,
        cfg: &SmolVlaConfig,
        device: &B::Device,
    ) -> (Tensor<B, 5>, Tensor<B, 5>) {
        let [b, l, _] = r.dims();
        let (hkv, dh) = (cfg.vlm.n_kv_heads, cfg.vlm.head_dim);
        let pos: Vec<f32> = (0..l).map(|i| i as f32).collect();
        let positions = Tensor::<B, 2>::from_data(TensorData::new(pos.repeat(b), [b, l]), device);

        let mut ks = Vec::with_capacity(self.layers.len());
        let mut vs = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let h = layer.input_layernorm.forward(r.clone());
            let k = layer.k_proj.forward(h.clone()).reshape([b, l, hkv, dh]);
            let k = apply_rope(k, positions.clone(), ROPE_MAX_WAVELENGTH, device);
            let v = layer.v_proj.forward(h).reshape([b, l, hkv, dh]);
            ks.push(k);
            vs.push(v);
        }
        (Tensor::stack(ks, 0), Tensor::stack(vs, 0))
    }
}

/// Grafted SmolVLA action head consuming tapped backbone hidden states.
pub struct GraftActionHead<B: Backend> {
    pub vlm_kv: VlmKvProjections<B>,
    pub denoiser: ExpertDenoiser<B>,
    pub proj: Projections<B>,
    pub cfg: SmolVlaConfig,
    pub graft: GraftConfig,
}

impl<B: Backend> GraftActionHead<B> {
    /// Load only the frozen action-head components (`VlmKvProjections`,
    /// `ExpertDenoiser`, `Projections`) from a `WeightLoader` (~109.7M params).
    pub fn load(loader: &WeightLoader, graft: GraftConfig, device: &B::Device) -> Self {
        let cfg = SmolVlaConfig::smolvla_base();
        Self {
            vlm_kv: VlmKvProjections::load(loader, &cfg, device),
            denoiser: ExpertDenoiser::load(loader, &cfg, device),
            proj: Projections::load(loader, "model", device),
            cfg,
            graft,
        }
    }

    /// Load the grafted backbone->VLM projector `[960, backbone_hidden]` from a
    /// self-contained bundle `.pile` (`graft.projector.weight`).
    pub fn load_projector(loader: &WeightLoader, device: &B::Device) -> Tensor<B, 2> {
        loader.load_tensor("graft.projector.weight", device)
    }

    /// Export ALL action-head weights with `merged_layers` already baked in plus
    /// `graft.projector.weight`, using the exact tensor names read by [`Self::load`]
    /// and [`Self::load_projector`]. Combine with `gate_a` / `gate_b` via
    /// [`persist_bf16_tensors_to_pile`] or [`persist_f32_tensors_to_pile`] to create
    /// one self-contained pure-pile Frankenmodel bundle (zero safetensors at runtime).
    pub fn export_merged_tensors(
        &self,
        merged_layers: &[ExpertLayer<B>],
        projector: &Tensor<B, 2>,
    ) -> Vec<(String, Vec<f32>, Vec<usize>)> {
        let mut out = Vec::with_capacity(self.vlm_kv.layers.len() * 3 + merged_layers.len() * 9 + 12);
        let push_1d = |out: &mut Vec<(String, Vec<f32>, Vec<usize>)>, name: String, t: &Tensor<B, 1>| {
            let [d] = t.dims();
            let v: Vec<f32> = t.clone().into_data().convert::<f32>().to_vec().unwrap();
            out.push((name, v, vec![d]));
        };
        let push_2d = |out: &mut Vec<(String, Vec<f32>, Vec<usize>)>, name: String, t: &Tensor<B, 2>| {
            let [r, c] = t.dims();
            let v: Vec<f32> = t.clone().into_data().convert::<f32>().to_vec().unwrap();
            out.push((name, v, vec![r, c]));
        };
        let push_lin = |out: &mut Vec<(String, Vec<f32>, Vec<usize>)>, prefix: &str, l: &Linear<B>| {
            push_2d(out, format!("{prefix}.weight"), &l.weight);
            if let Some(ref b) = l.bias {
                push_1d(out, format!("{prefix}.bias"), b);
            }
        };

        let vlm_p = "model.vlm_with_expert.vlm.model.text_model";
        for (i, l) in self.vlm_kv.layers.iter().enumerate() {
            let lp = format!("{vlm_p}.layers.{i}");
            push_1d(&mut out, format!("{lp}.input_layernorm.weight"), &l.input_layernorm.weight);
            push_lin(&mut out, &format!("{lp}.self_attn.k_proj"), &l.k_proj);
            push_lin(&mut out, &format!("{lp}.self_attn.v_proj"), &l.v_proj);
        }

        let exp_p = "model.vlm_with_expert.lm_expert";
        for (i, l) in merged_layers.iter().enumerate() {
            let lp = format!("{exp_p}.layers.{i}");
            push_1d(&mut out, format!("{lp}.input_layernorm.weight"), &l.input_layernorm.weight);
            push_lin(&mut out, &format!("{lp}.self_attn.q_proj"), &l.q_proj);
            push_lin(&mut out, &format!("{lp}.self_attn.k_proj"), &l.k_proj);
            push_lin(&mut out, &format!("{lp}.self_attn.v_proj"), &l.v_proj);
            push_lin(&mut out, &format!("{lp}.self_attn.o_proj"), &l.o_proj);
            push_1d(&mut out, format!("{lp}.post_attention_layernorm.weight"), &l.post_attention_layernorm.weight);
            push_lin(&mut out, &format!("{lp}.mlp.gate_proj"), &l.gate_proj);
            push_lin(&mut out, &format!("{lp}.mlp.up_proj"), &l.up_proj);
            push_lin(&mut out, &format!("{lp}.mlp.down_proj"), &l.down_proj);
        }
        push_1d(&mut out, format!("{exp_p}.norm.weight"), &self.denoiser.norm().weight);

        push_lin(&mut out, "model.state_proj", &self.proj.state_proj);
        push_lin(&mut out, "model.action_in_proj", &self.proj.action_in_proj);
        push_lin(&mut out, "model.action_out_proj", &self.proj.action_out_proj);
        push_lin(&mut out, "model.action_time_mlp_in", &self.proj.action_time_mlp_in);
        push_lin(&mut out, "model.action_time_mlp_out", &self.proj.action_time_mlp_out);

        push_2d(&mut out, "graft.projector.weight".to_owned(), projector);
        out
    }

    /// Project tapped backbone hidden states `[B, Lp, backbone_hidden]` through
    /// `projector: [960, backbone_hidden]`, optionally append `state_proj(s_0)`
    /// (`state_32: [B, 1, 32]`), and produce the 16-layer pseudo-prefix KV cache.
    pub fn build_prefix_kv(
        &self,
        projector: &Tensor<B, 2>,
        hidden: Tensor<B, 3>,
        state_32: Option<Tensor<B, 3>>,
        device: &B::Device,
    ) -> (Tensor<B, 5>, Tensor<B, 5>) {
        // [B, Lp, D_in] @ [1, D_in, 960] -> [B, Lp, 960]
        let r = hidden.matmul(projector.clone().transpose().unsqueeze());
        let r = match (self.graft.state_conditioned, state_32) {
            (true, Some(st)) => {
                let st_tok = self.proj.state_proj.forward(st); // [B, 1, 960]
                Tensor::cat(vec![r, st_tok], 1)
            }
            _ => r,
        };
        self.vlm_kv.project_kv(r, &self.cfg, device)
    }

    /// One flow-matching velocity prediction `v_hat: [B, chunk, 32]` over an
    /// explicit layer stack (base or LoRA-adapted) and precomputed masks.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_velocity(
        &self,
        layers: &[ExpertLayer<B>],
        caches_k: Tensor<B, 5>,
        caches_v: Tensor<B, 5>,
        x_t: Tensor<B, 3>,
        t: Tensor<B, 1>,
        suffix_positions: Tensor<B, 2>,
        qpos: Tensor<B, 2>,
        self_mask: Tensor<B, 3, Bool>,
        cross_mask: Tensor<B, 3, Bool>,
        device: &B::Device,
    ) -> Tensor<B, 3> {
        let sfx = embed_suffix::<B>(
            &self.proj,
            &self.cfg,
            self.cfg.min_period,
            self.cfg.max_period,
            x_t,
            t,
            device,
        );
        let e = ExpertDenoiser::<B>::forward_layers(
            layers,
            self.denoiser.norm(),
            sfx,
            suffix_positions,
            qpos,
            caches_k,
            caches_v,
            self_mask,
            cross_mask,
            device,
        );
        self.proj.action_out_proj.forward(e)
    }

    /// Full `num_steps`-step flow-matching ODE rollout on the inference backend
    /// `B` with optional per-sample prefix padding mask (`valid_lens[i] <= lp_max`).
    /// Returns `[B, chunk, 32]` in normalized target space.
    #[allow(clippy::too_many_arguments)]
    pub fn rollout_masked_with_layers(
        &self,
        layers: &[ExpertLayer<B>],
        projector: &Tensor<B, 2>,
        hidden: Tensor<B, 3>,
        valid_lens: &[usize],
        state_32: Option<Tensor<B, 3>>,
        noise: Tensor<B, 3>,
        num_steps: usize,
        device: &B::Device,
    ) -> Tensor<B, 3> {
        let [bsz, lp_max, _] = hidden.dims();
        let has_state = self.graft.state_conditioned && state_32.is_some();
        let (ck, cv) = self.build_prefix_kv(projector, hidden, state_32, device);
        let chunk = noise.dims()[1];
        let (sp, qp, sm, cm) =
            masked_denoise_masks::<B>(lp_max, valid_lens, has_state, chunk, device);

        let denoise = |x_t: Tensor<B, 3>, t_val: f64| {
            let tt = Tensor::<B, 1>::from_data(TensorData::new(vec![t_val as f32; bsz], [bsz]), device);
            self.predict_velocity(
                layers,
                ck.clone(),
                cv.clone(),
                x_t,
                tt,
                sp.clone(),
                qp.clone(),
                sm.clone(),
                cm.clone(),
                device,
            )
        };
        sample_actions(noise, num_steps, denoise)
    }

    /// Full `num_steps`-step flow-matching ODE rollout on the inference backend
    /// `B` for unpadded prefixes. Returns `[B, chunk, 32]`.
    pub fn rollout_with_layers(
        &self,
        layers: &[ExpertLayer<B>],
        projector: &Tensor<B, 2>,
        hidden: Tensor<B, 3>,
        state_32: Option<Tensor<B, 3>>,
        noise: Tensor<B, 3>,
        num_steps: usize,
        device: &B::Device,
    ) -> Tensor<B, 3> {
        let [bsz, lp, _] = hidden.dims();
        let lens = vec![lp; bsz];
        self.rollout_masked_with_layers(
            layers, projector, hidden, &lens, state_32, noise, num_steps, device,
        )
    }
}

/// Build batched suffix positions, renormalized cross-attn query positions,
/// self-attention mask `[B, chunk, l_tot + chunk]`, and cross-attention mask
/// `[B, chunk, l_tot]` where padded prefix slots `valid_lens[b]..lp_max` are
/// masked out while the optional trailing state token at `lp_max` is always visible.
pub fn masked_denoise_masks<B: Backend>(
    lp_max: usize,
    valid_lens: &[usize],
    has_state: bool,
    chunk: usize,
    device: &B::Device,
) -> (Tensor<B, 2>, Tensor<B, 2>, Tensor<B, 3, Bool>, Tensor<B, 3, Bool>) {
    let bsz = valid_lens.len();
    let l_tot = lp_max + usize::from(has_state);
    let total = l_tot + chunk;

    let mut sp_vec = Vec::with_capacity(bsz * chunk);
    let mut qp_vec = Vec::with_capacity(bsz * chunk);
    let mut sm_vec = vec![0.0f32; bsz * chunk * total];
    let mut cm_vec = vec![0.0f32; bsz * chunk * l_tot];

    for (bi, &vlen) in valid_lens.iter().enumerate() {
        let vlen = vlen.min(lp_max);
        for i in 0..chunk {
            sp_vec.push((l_tot + i) as f32);
            qp_vec.push(i as f32);
            let sm_row = (bi * chunk + i) * total;
            let cm_row = (bi * chunk + i) * l_tot;
            for j in 0..vlen {
                sm_vec[sm_row + j] = 1.0;
                cm_vec[cm_row + j] = 1.0;
            }
            if has_state {
                sm_vec[sm_row + lp_max] = 1.0;
                cm_vec[cm_row + lp_max] = 1.0;
            }
            for j in 0..=i {
                sm_vec[sm_row + l_tot + j] = 1.0;
            }
        }
    }

    let sp = Tensor::<B, 2>::from_data(TensorData::new(sp_vec, [bsz, chunk]), device);
    let qp = Tensor::<B, 2>::from_data(TensorData::new(qp_vec, [bsz, chunk]), device);
    let sm = Tensor::<B, 3>::from_data(TensorData::new(sm_vec, [bsz, chunk, total]), device)
        .greater_elem(0.5);
    let cm = Tensor::<B, 3>::from_data(TensorData::new(cm_vec, [bsz, chunk, l_tot]), device)
        .greater_elem(0.5);
    let _ = denoise_masks::<B>;
    (sp, qp, sm, cm)
}

/// Flow-matching MSE plus implied-endpoint temporal velocity (`diff1`) and
/// acceleration (`diff2`) smoothness on the `expressive_dim` active action dims.
///
/// Linear flow path: `x_t = t * noise + (1 - t) * a`, `v* = noise - a`.
/// Implied clean trajectory: `a_hat = x_t - t * v_hat` (exact identity `a_hat == a`
/// when `v_hat == v*`). Matching `diff1(a_hat)` and `diff2(a_hat)` against
/// `diff1(a)` and `diff2(a)` directly suppresses high-frequency step-to-step
/// jitter without distorting true fast expressive motion.
pub fn flow_matching_smooth_loss<B: Backend>(
    v_hat: Tensor<B, 3>,
    v_star: Tensor<B, 3>,
    x_t: Tensor<B, 3>,
    a_clean: Tensor<B, 3>,
    t: Tensor<B, 1>,
    expressive_dim: usize,
    lambda_vel: f64,
    lambda_acc: f64,
) -> (Tensor<B, 1>, Tensor<B, 1>, Tensor<B, 1>, Tensor<B, 1>) {
    let [b, chunk, _] = v_hat.dims();
    let vh = v_hat.slice([0..b, 0..chunk, 0..expressive_dim]);
    let vs = v_star.slice([0..b, 0..chunk, 0..expressive_dim]);
    let flow_mse = (vh.clone() - vs).powf_scalar(2.0).mean();

    if lambda_vel == 0.0 && lambda_acc == 0.0 {
        let z = flow_mse.clone().mul_scalar(0.0);
        return (flow_mse.clone(), flow_mse, z.clone(), z);
    }

    let xt = x_t.slice([0..b, 0..chunk, 0..expressive_dim]);
    let ac = a_clean.slice([0..b, 0..chunk, 0..expressive_dim]);
    let t3 = t.reshape([b, 1, 1]);
    let a_hat = xt - vh.mul(t3);

    let d1_hat = a_hat.clone().slice([0..b, 1..chunk, 0..expressive_dim])
        - a_hat.clone().slice([0..b, 0..(chunk - 1), 0..expressive_dim]);
    let d1_gt = ac.clone().slice([0..b, 1..chunk, 0..expressive_dim])
        - ac.clone().slice([0..b, 0..(chunk - 1), 0..expressive_dim]);
    let vel_mse = (d1_hat.clone() - d1_gt.clone()).powf_scalar(2.0).mean();

    let d2_hat = d1_hat.clone().slice([0..b, 1..(chunk - 1), 0..expressive_dim])
        - d1_hat.slice([0..b, 0..(chunk - 2), 0..expressive_dim]);
    let d2_gt = d1_gt.clone().slice([0..b, 1..(chunk - 1), 0..expressive_dim])
        - d1_gt.slice([0..b, 0..(chunk - 2), 0..expressive_dim]);
    let acc_mse = (d2_hat - d2_gt).powf_scalar(2.0).mean();

    let total = flow_mse.clone()
        + vel_mse.clone().mul_scalar(lambda_vel)
        + acc_mse.clone().mul_scalar(lambda_acc);
    (total, flow_mse, vel_mse, acc_mse)
}

/// Extract `[x, y, z, roll, pitch, yaw]` (ZYX intrinsic / XYZ extrinsic Euler
/// angles in radians) from a 4x4 row-major SE(3) homogeneous head pose matrix
/// in Pollen's `reachy-mini-emotions-library`.
pub fn se3_matrix_to_xyz_rpy(m: &[[f64; 4]; 4]) -> [f32; 6] {
    let x = m[0][3] as f32;
    let y = m[1][3] as f32;
    let z = m[2][3] as f32;
    let sy = (-m[2][0]).clamp(-1.0, 1.0);
    let pitch = sy.asin();
    let (roll, yaw) = if (1.0 - sy.abs()) > 1e-6 {
        (m[2][1].atan2(m[2][2]), m[1][0].atan2(m[0][0]))
    } else {
        ((-m[1][2]).atan2(m[1][1]), 0.0)
    };
    [x, y, z, roll as f32, pitch as f32, yaw as f32]
}

/// Configuration for [`CalibUncertaintyGate`]: a lightweight attention-pooled
/// zero-oracle epistemic uncertainty gate (`Calib-JP-IDK`) sitting directly on
/// tapped backbone hidden states (`[B, Lp, backbone_hidden]`).
#[derive(Debug, Clone, Copy)]
pub struct CalibGateConfig {
    /// Width of tapped backbone hidden states (2304 for Inkling 2 Mini).
    pub backbone_hidden: usize,
    /// Internal attention / MLP width (e.g. 256).
    pub d_gate: usize,
    /// Number of cross-attention pooling heads (`d_gate % n_heads == 0`).
    pub n_heads: usize,
    /// Number of determinate action classes (`logits` has `n_actions + 1`
    /// columns, with the final column `n_actions` reserved for `IDK`).
    pub n_actions: usize,
    /// Initial logit bias on the `IDK` class (e.g. `-3.0` anti-confound init
    /// during competence warmup).
    pub init_idk_bias: f32,
}

impl CalibGateConfig {
    /// Default binary-direction + `IDK` (`{LEFT, RIGHT, IDK}`) gate over
    /// Inkling 2 Mini's 2304-wide `pass0_tap_images` hidden states.
    pub fn inkling2_mini_binary() -> Self {
        Self {
            backbone_hidden: 2304,
            d_gate: 256,
            n_heads: 4,
            n_actions: 2,
            init_idk_bias: -3.0,
        }
    }

    /// 2D quadrant + `IDK` (`{UL, UR, DL, DR, IDK}`) gate over Inkling 2 Mini's
    /// 2304-wide `pass0_tap_images` hidden states, derived automatically from
    /// continuous `(dpitch, dyaw)` gaze deltas via [`gaze_quadrant_index`].
    pub fn inkling2_mini_quadrants() -> Self {
        Self {
            backbone_hidden: 2304,
            d_gate: 256,
            n_heads: 4,
            n_actions: 4,
            init_idk_bias: -3.0,
        }
    }

    pub fn n_classes(&self) -> usize {
        self.n_actions + 1
    }

    pub fn idk_class(&self) -> usize {
        self.n_actions
    }
}

/// Derive a 2D image quadrant (`0=UL, 1=UR, 2=DL, 3=DR`) automatically from a
/// continuous Reachy head gaze delta `(dpitch, dyaw)` under desk-Reachy sign
/// conventions (`dyaw > 0` looks left, `dpitch > 0` tilts down).
pub fn gaze_quadrant_index(dpitch: f32, dyaw: f32) -> usize {
    let row = usize::from(dpitch >= 0.0);
    let col = usize::from(dyaw <= 0.0);
    row * 2 + col
}

/// Backend-generic attention-pooled visual/multimodal epistemic uncertainty
/// gate (`Calib-JP-IDK`, `wiki:e2b7041c`).
///
/// Consumes `[B, Lp, backbone_hidden]` tapped backbone features plus the causal
/// final token `h_last: [B, backbone_hidden]` and additive attention mask
/// `mask: [B, Lp]` (`0.0` valid, `-1e9` pad), returning `[B, n_actions + 1]`
/// logits where the final column is `IDK` (hold still / abstain).
#[derive(Clone)]
pub struct CalibUncertaintyGate<B: Backend> {
    pub cfg: CalibGateConfig,
    pub wq: Tensor<B, 2>,
    pub wk: Tensor<B, 2>,
    pub wv: Tensor<B, 2>,
    pub wh: Tensor<B, 2>,
    pub b1: Tensor<B, 2>,
    pub wo: Tensor<B, 2>,
    pub bo: Tensor<B, 2>,
}

impl<B: Backend> CalibUncertaintyGate<B> {
    pub fn new(cfg: CalibGateConfig, device: &B::Device) -> Self {
        assert_eq!(cfg.d_gate % cfg.n_heads, 0, "d_gate must be divisible by n_heads");
        let n_cls = cfg.n_classes();
        let sc_in = (1.0 / cfg.backbone_hidden as f64).sqrt();
        let sc_out = (1.0 / cfg.d_gate as f64).sqrt();
        let mut bo_init = vec![0.0f32; n_cls];
        bo_init[cfg.idk_class()] = cfg.init_idk_bias;
        Self {
            cfg,
            wq: Tensor::<B, 2>::random([cfg.backbone_hidden, cfg.d_gate], Distribution::Uniform(-sc_in, sc_in), device),
            wk: Tensor::<B, 2>::random([cfg.backbone_hidden, cfg.d_gate], Distribution::Uniform(-sc_in, sc_in), device),
            wv: Tensor::<B, 2>::random([cfg.backbone_hidden, cfg.d_gate], Distribution::Uniform(-sc_in, sc_in), device),
            wh: Tensor::<B, 2>::random([cfg.backbone_hidden, cfg.d_gate], Distribution::Uniform(-sc_in, sc_in), device),
            b1: Tensor::<B, 2>::zeros([1, cfg.d_gate], device),
            wo: Tensor::<B, 2>::random([cfg.d_gate, n_cls], Distribution::Uniform(-sc_out, sc_out), device),
            bo: Tensor::<B, 2>::from_data(TensorData::new(bo_init, [1, n_cls]), device),
        }
    }

    /// Enable autodiff gradient tracking on every gate parameter.
    pub fn require_grad(mut self) -> Self {
        self.wq = self.wq.require_grad();
        self.wk = self.wk.require_grad();
        self.wv = self.wv.require_grad();
        self.wh = self.wh.require_grad();
        self.b1 = self.b1.require_grad();
        self.wo = self.wo.require_grad();
        self.bo = self.bo.require_grad();
        self
    }

    /// Update only the `IDK` logit bias (e.g. gentle midpoint simplex unlock
    /// `-1.5` or `-0.5` when transitioning from competence warmup to
    /// `calib_jp_idk_loss`).
    pub fn set_idk_bias(&mut self, val: f32, device: &B::Device) {
        let mut bv: Vec<f32> = self.bo.clone().into_data().convert::<f32>().to_vec().unwrap();
        bv[self.cfg.idk_class()] = val;
        self.bo = Tensor::<B, 2>::from_data(TensorData::new(bv, [1, self.cfg.n_classes()]), device);
    }

    /// Forward pass returning `[B, n_actions + 1]` logits (`IDK` is column
    /// `cfg.idk_class()`).
    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        h_last: Tensor<B, 2>,
        mask: Tensor<B, 2>,
    ) -> Tensor<B, 2> {
        self.forward_with_attention(x, h_last, mask).0
    }

    /// Forward pass returning both `[B, n_actions + 1]` logits and the
    /// head-averaged token attention weights `[B, Lp]` over the input sequence
    /// (valid positions sum to 1.0; masked pad positions receive ~0.0).
    pub fn forward_with_attention(
        &self,
        x: Tensor<B, 3>,
        h_last: Tensor<B, 2>,
        mask: Tensor<B, 2>,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let [bsz, lp, d_in] = x.dims();
        debug_assert_eq!(d_in, self.cfg.backbone_hidden);
        let nh = self.cfg.n_heads;
        let dh = self.cfg.d_gate / nh;

        // RMS-normalize incoming backbone features so scale stays invariant across loop passes.
        let x_rms = (x.clone().powf_scalar(2.0).mean_dim(2) + 1e-6).sqrt();
        let xn = x / x_rms;
        let hl_rms = (h_last.clone().powf_scalar(2.0).mean_dim(1) + 1e-6).sqrt();
        let hln = h_last / hl_rms;

        let q = hln.clone().matmul(self.wq.clone()).reshape([bsz, nh, 1, dh]);
        let xn2 = xn.reshape([bsz * lp, d_in]);
        let k = xn2.clone().matmul(self.wk.clone()).reshape([bsz, lp, nh, dh]).swap_dims(1, 2);
        let v = xn2.matmul(self.wv.clone()).reshape([bsz, lp, nh, dh]).swap_dims(1, 2);

        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar((dh as f32).sqrt().recip());
        let attn = softmax(scores + mask.reshape([bsz, 1, 1, lp]), 3);
        let mean_attn = attn.clone().mean_dim(1).reshape([bsz, lp]);
        let ctx = attn.matmul(v).reshape([bsz, self.cfg.d_gate]);
        let hproj = hln.matmul(self.wh.clone());
        let h = gelu(ctx + hproj + self.b1.clone());
        (h.matmul(self.wo.clone()) + self.bo.clone(), mean_attn)
    }

    /// Export all 7 gate weight tensors as `(name, f32_values, shape)` under
    /// `prefix` (e.g. `"gate_a"` -> `"gate_a.wq"`, ..., `"gate_a.bo"`), ready
    /// for native TribleSpace pile persistence via [`persist_f32_tensors_to_pile`].
    pub fn export_tensors(&self, prefix: &str) -> Vec<(String, Vec<f32>, Vec<usize>)> {
        let dump2 = |name: &str, t: &Tensor<B, 2>| -> (String, Vec<f32>, Vec<usize>) {
            let [r, c] = t.dims();
            let v: Vec<f32> = t.clone().into_data().convert::<f32>().to_vec().unwrap();
            (format!("{prefix}.{name}"), v, vec![r, c])
        };
        vec![
            dump2("wq", &self.wq),
            dump2("wk", &self.wk),
            dump2("wv", &self.wv),
            dump2("wh", &self.wh),
            dump2("b1", &self.b1),
            dump2("wo", &self.wo),
            dump2("bo", &self.bo),
        ]
    }

    /// Load all 7 gate weight tensors from any [`WeightLoader`] (including
    /// [`WeightLoader::from_pile`] with zero safetensors dependencies).
    pub fn load(
        loader: &WeightLoader,
        prefix: &str,
        cfg: CalibGateConfig,
        device: &B::Device,
    ) -> Self {
        Self {
            cfg,
            wq: loader.load_tensor(&format!("{prefix}.wq"), device),
            wk: loader.load_tensor(&format!("{prefix}.wk"), device),
            wv: loader.load_tensor(&format!("{prefix}.wv"), device),
            wh: loader.load_tensor(&format!("{prefix}.wh"), device),
            b1: loader.load_tensor(&format!("{prefix}.b1"), device),
            wo: loader.load_tensor(&format!("{prefix}.wo"), device),
            bo: loader.load_tensor(&format!("{prefix}.bo"), device),
        }
    }
}

/// Ordered linear-projection names inside each SmolVLA [`ExpertLayer`] adapted
/// by [`GraftLoraAdapter`].
pub const GRAFT_LORA_PROJS: [&str; 7] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

/// Persistent, backend-generic Frankenmodel graft adapter: backbone-to-VLM
/// linear projector (`[vlm_width, backbone_hidden]`) plus low-rank `(A, B)`
/// LoRA weights for every [`ExpertLayer`] linear projection.
///
/// Exported as ordinary content-addressed F32 tensor leaves via
/// [`persist_f32_tensors_to_pile`] and reloaded bit-exact via
/// [`WeightLoader::from_pile`] — keeping `smolvla_base` frozen and deduplicated.
#[derive(Clone)]
pub struct GraftLoraAdapter<B: Backend> {
    pub projector: Tensor<B, 2>,
    pub scale: f32,
    /// Per expert layer `0..n_layers`, ordered by [`GRAFT_LORA_PROJS`]: `(a [rank, in], b [out, rank])`.
    pub layers: Vec<[(Tensor<B, 2>, Tensor<B, 2>); 7]>,
}

impl<B: Backend> GraftLoraAdapter<B> {
    /// Export the projector, scale scalar, and all `n_layers x 7 x 2` LoRA
    /// tensors under `prefix` for native pile persistence.
    pub fn export_tensors(&self, prefix: &str) -> Vec<(String, Vec<f32>, Vec<usize>)> {
        let mut out = Vec::with_capacity(2 + self.layers.len() * 14);
        let [pr, pc] = self.projector.dims();
        out.push((
            format!("{prefix}.projector"),
            self.projector.clone().into_data().convert::<f32>().to_vec().unwrap(),
            vec![pr, pc],
        ));
        out.push((format!("{prefix}.lora_scale"), vec![self.scale], vec![1]));
        for (l, lyr) in self.layers.iter().enumerate() {
            for (pi, nm) in GRAFT_LORA_PROJS.iter().enumerate() {
                let (ref a, ref b) = lyr[pi];
                let [ar, ac] = a.dims();
                let [br, bc] = b.dims();
                out.push((
                    format!("{prefix}.lora.{l}.{nm}.a"),
                    a.clone().into_data().convert::<f32>().to_vec().unwrap(),
                    vec![ar, ac],
                ));
                out.push((
                    format!("{prefix}.lora.{l}.{nm}.b"),
                    b.clone().into_data().convert::<f32>().to_vec().unwrap(),
                    vec![br, bc],
                ));
            }
        }
        out
    }

    /// Reload a persisted [`GraftLoraAdapter`] from any [`WeightLoader`].
    pub fn load(
        loader: &WeightLoader,
        prefix: &str,
        n_layers: usize,
        device: &B::Device,
    ) -> Self {
        let projector: Tensor<B, 2> = loader.load_tensor(&format!("{prefix}.projector"), device);
        let scale_t: Tensor<B, 1> = loader.load_tensor(&format!("{prefix}.lora_scale"), device);
        let scale = scale_t.into_data().convert::<f32>().to_vec().unwrap()[0];
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let pair = |nm: &str| {
                let a: Tensor<B, 2> = loader.load_tensor(&format!("{prefix}.lora.{l}.{nm}.a"), device);
                let b: Tensor<B, 2> = loader.load_tensor(&format!("{prefix}.lora.{l}.{nm}.b"), device);
                (a, b)
            };
            layers.push([
                pair("q_proj"),
                pair("k_proj"),
                pair("v_proj"),
                pair("o_proj"),
                pair("gate_proj"),
                pair("up_proj"),
                pair("down_proj"),
            ]);
        }
        Self { projector, scale, layers }
    }

    /// Merge all LoRA deltas (`scale * B @ A`) into `denoiser`'s frozen
    /// [`ExpertLayer`] weights for zero-overhead inference rollouts.
    pub fn merge_into(&self, denoiser: &ExpertDenoiser<B>) -> Vec<ExpertLayer<B>> {
        assert_eq!(self.layers.len(), denoiser.n_layers());
        (0..denoiser.n_layers())
            .map(|l| {
                denoiser.layer(l).map_linears(|nm, lin| {
                    let pi = GRAFT_LORA_PROJS
                        .iter()
                        .position(|&p| p == nm)
                        .unwrap_or_else(|| panic!("unknown expert projection {nm}"));
                    let (ref a, ref b) = self.layers[l][pi];
                    let delta = b.clone().matmul(a.clone()).mul_scalar(self.scale);
                    Linear {
                        weight: lin.weight.clone() + delta,
                        bias: lin.bias.clone(),
                    }
                })
            })
            .collect()
    }
}

/// Persist named F32 tensors directly into an on-disk TribleSpace `.pile`
/// using Mary's native content-addressed model-graph format (`format::put_raw` +
/// `ingest::build_model_root` + `model_collection::publish_model_fragment`).
///
/// Works without the `import` feature and reloads via [`WeightLoader::from_pile`].
/// Returns the content-derived 32-hex model root [`Id`].
pub fn persist_f32_tensors_to_pile(
    tensors: &[(String, Vec<f32>, Vec<usize>)],
    pile_path: &Path,
    signing_key: &SigningKey,
    source: &str,
    label: &str,
) -> anyhow::Result<Id> {
    if !pile_path.exists() {
        std::fs::File::create(pile_path)
            .map_err(|e| anyhow::anyhow!("create pile {}: {e}", pile_path.display()))?;
    }
    let mut pile = Pile::open(pile_path)
        .map_err(|e| anyhow::anyhow!("open pile {}: {e:?}", pile_path.display()))?;
    pile.refresh()
        .map_err(|e| anyhow::anyhow!("refresh pile {}: {e:?}", pile_path.display()))?;
    let _col = crate::model_collection::model_collection_or_create(&mut pile, signing_key)?;

    let mut members: Vec<Id> = Vec::with_capacity(tensors.len());
    let mut facts = Fragment::empty();
    for (name, data, shape) in tensors {
        let shp: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
        let leaf = crate::format::put_raw(&mut pile, data, &shp)
            .map_err(|e| anyhow::anyhow!("put_raw {name}: {e}"))?;
        let leaf_id = leaf.root().expect("leaf root");
        facts += leaf;
        let kind = match shape.len() {
            1 => "vector",
            2 => "matrix",
            3 => "conv",
            _ => "tensor",
        };
        let name_h = pile
            .put::<UTF8String, _>(name.clone())
            .map_err(|e| anyhow::anyhow!("put name {name}: {e:?}"))?;
        let kind_h = pile
            .put::<UTF8String, _>(kind.to_owned())
            .map_err(|e| anyhow::anyhow!("put kind {name}: {e:?}"))?;
        let m = entity! { _ @
            crate::format::attrs::kind: kind_h,
            crate::format::attrs::safetensor_path: name_h,
            crate::format::attrs::weight: leaf_id,
        };
        members.push(m.root().expect("member root"));
        facts += m;
    }
    let root = crate::ingest::build_model_root(
        &mut pile,
        source,
        "f32",
        members,
        facts,
        &[label.to_owned()],
    )
    .map_err(|e| anyhow::anyhow!("build_model_root: {e}"))?;
    let root_id = root.root().expect("model root id");
    crate::model_collection::publish_model_fragment(&mut pile, signing_key, root)?;
    pile.close()
        .map_err(|e| anyhow::anyhow!("close pile {}: {e:?}", pile_path.display()))?;
    Ok(root_id)
}

/// Persist named tensors as native BF16 TribleSpace leaves (`format::put_raw_bf16`)
/// for compact self-contained runtime bundles (2x smaller than F32, reloads natively
/// via [`WeightLoader::from_pile`] with zero `safetensors` / `import` dependency).
pub fn persist_bf16_tensors_to_pile(
    tensors: &[(String, Vec<f32>, Vec<usize>)],
    pile_path: &Path,
    signing_key: &SigningKey,
    source: &str,
    label: &str,
) -> anyhow::Result<Id> {
    if !pile_path.exists() {
        std::fs::File::create(pile_path)
            .map_err(|e| anyhow::anyhow!("create pile {}: {e}", pile_path.display()))?;
    }
    let mut pile = Pile::open(pile_path)
        .map_err(|e| anyhow::anyhow!("open pile {}: {e:?}", pile_path.display()))?;
    pile.refresh()
        .map_err(|e| anyhow::anyhow!("refresh pile {}: {e:?}", pile_path.display()))?;
    let _col = crate::model_collection::model_collection_or_create(&mut pile, signing_key)?;

    let mut members: Vec<Id> = Vec::with_capacity(tensors.len());
    let mut facts = Fragment::empty();
    for (name, data, shape) in tensors {
        let shp: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
        let mut raw_bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            raw_bytes.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        let leaf = crate::format::put_raw_bf16(&mut pile, anybytes::Bytes::from(raw_bytes), &shp)
            .map_err(|e| anyhow::anyhow!("put_raw_bf16 {name}: {e}"))?;
        let leaf_id = leaf.root().expect("leaf root");
        facts += leaf;
        let kind = match shape.len() {
            1 => "vector",
            2 => "matrix",
            3 => "conv",
            _ => "tensor",
        };
        let name_h = pile
            .put::<UTF8String, _>(name.clone())
            .map_err(|e| anyhow::anyhow!("put name {name}: {e:?}"))?;
        let kind_h = pile
            .put::<UTF8String, _>(kind.to_owned())
            .map_err(|e| anyhow::anyhow!("put kind {name}: {e:?}"))?;
        let m = entity! { _ @
            crate::format::attrs::kind: kind_h,
            crate::format::attrs::safetensor_path: name_h,
            crate::format::attrs::weight: leaf_id,
        };
        members.push(m.root().expect("member root"));
        facts += m;
    }
    let root = crate::ingest::build_model_root(
        &mut pile,
        source,
        "bf16",
        members,
        facts,
        &[label.to_owned()],
    )
    .map_err(|e| anyhow::anyhow!("build_model_root: {e}"))?;
    let root_id = root.root().expect("model root id");
    crate::model_collection::publish_model_fragment(&mut pile, signing_key, root)?;
    pile.close()
        .map_err(|e| anyhow::anyhow!("close pile {}: {e:?}", pile_path.display()))?;
    Ok(root_id)
}

/// Zero-oracle Bayes-proper `Calib-JP-IDK` loss (`-log(p_y + alpha * p_idk)`):
/// - `logits`: `[B, n_actions + 1]`, with `IDK` in the final column (`n_actions`).
/// - `target_onehot`: `[B, n_actions + 1]` strictly over real actions `0..n_actions`
///   (column `n_actions` MUST be `0.0` — never supplies oracle `IDK` labels).
/// - `alpha`: abstention reward in `(0.0, 1.0)`; Bayes-optimal decision abstains
///   iff `max_y q(y | x) < alpha`. Passing `alpha == 0.0` reduces to standard CE.
pub fn calib_jp_idk_loss<B: Backend>(
    logits: Tensor<B, 2>,
    target_onehot: Tensor<B, 2>,
    alpha: f32,
) -> Tensor<B, 1> {
    let [bsz, n_cls] = logits.dims();
    let probs = softmax(logits, 1);
    let py = (probs.clone() * target_onehot).sum_dim(1); // [B, 1]
    if alpha <= 0.0 {
        (py + 1e-7).log().neg().mean()
    } else {
        let pidk = probs.slice([0..bsz, (n_cls - 1)..n_cls]); // [B, 1]
        (py + pidk * alpha + 1e-7).log().neg().mean()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::Autodiff;
    use burn_ndarray::NdArray;

    type TestB = Autodiff<NdArray<f32>>;

    #[test]
    fn se3_identity_and_yaw_roundtrip() {
        let yaw = 0.37_f64;
        let pitch = -0.19_f64;
        let roll = 0.11_f64;
        let (cy, sy) = (yaw.cos(), yaw.sin());
        let (cp, sp) = (pitch.cos(), pitch.sin());
        let (cr, sr) = (roll.cos(), roll.sin());
        let m = [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, 0.012],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, -0.005],
            [-sp, cp * sr, cp * cr, 0.008],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let out = se3_matrix_to_xyz_rpy(&m);
        assert!((out[0] - 0.012).abs() < 1e-6);
        assert!((out[1] + 0.005).abs() < 1e-6);
        assert!((out[2] - 0.008).abs() < 1e-6);
        assert!((out[3] - roll as f32).abs() < 1e-5);
        assert!((out[4] - pitch as f32).abs() < 1e-5);
        assert!((out[5] - yaw as f32).abs() < 1e-5);
    }

    #[test]
    fn calib_uncertainty_gate_respects_padding_mask_and_bayes_gradient_direction() {
        let dev = Default::default();
        let cfg = CalibGateConfig {
            backbone_hidden: 16,
            d_gate: 8,
            n_heads: 2,
            n_actions: 2,
            init_idk_bias: -1.0,
        };
        let gate = CalibUncertaintyGate::<TestB>::new(cfg, &dev).require_grad();

        // 1. Padding-mask invariance: changing masked pad tokens must not alter logits.
        let mut x1 = vec![0.25f32; 2 * 5 * 16];
        let mut x2 = x1.clone();
        for k in 0..16 {
            x1[3 * 16 + k] = 10.0;
            x2[3 * 16 + k] = -77.0;
            x1[4 * 16 + k] = -5.0;
            x2[4 * 16 + k] = 99.0;
        }
        let hl = vec![0.5f32; 2 * 16];
        let mask = vec![
            0.0, 0.0, 0.0, -1e9, -1e9,
            0.0, 0.0, 0.0, -1e9, -1e9,
        ];
        let lg1: Vec<f32> = gate
            .forward(
                Tensor::from_data(TensorData::new(x1, [2, 5, 16]), &dev),
                Tensor::from_data(TensorData::new(hl.clone(), [2, 16]), &dev),
                Tensor::from_data(TensorData::new(mask.clone(), [2, 5]), &dev),
            )
            .into_data()
            .convert::<f32>()
            .to_vec()
            .unwrap();
        let lg2: Vec<f32> = gate
            .forward(
                Tensor::from_data(TensorData::new(x2, [2, 5, 16]), &dev),
                Tensor::from_data(TensorData::new(hl, [2, 16]), &dev),
                Tensor::from_data(TensorData::new(mask, [2, 5]), &dev),
            )
            .into_data()
            .convert::<f32>()
            .to_vec()
            .unwrap();
        let max_diff = lg1.iter().zip(&lg2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "masked pad tokens leaked into gate logits: max_diff={max_diff}");

        // 2. Exact Bayes gradient direction of calib_jp_idk_loss (alpha = 0.70):
        //    - Under 50/50 disagreement (q = 0.50 < 0.70) at symmetric z=[0,0,-0.5],
        //      IDK pulls ahead of both actions (g_idk < g_0 and g_idk < g_1).
        //    - Under 100% agreement (q = 1.00 > 0.70), the true action pulls decisively
        //      ahead of IDK at z=[0,0,-0.5] (g_0 < g_idk), and once p_0 + alpha*p_idk > alpha
        //      (e.g. z=[2,-1,-0.5]), dL/dz_idk > 0 pushes IDK strictly down.
        let z_amb = Tensor::<TestB, 2>::from_data(
            TensorData::new(vec![0.0f32, 0.0, -0.5, 0.0, 0.0, -0.5], [2, 3]),
            &dev,
        )
        .require_grad();
        let y_amb = Tensor::<TestB, 2>::from_data(
            TensorData::new(vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0], [2, 3]),
            &dev,
        );
        let l_amb = calib_jp_idk_loss(z_amb.clone(), y_amb, 0.70);
        let g_amb: Vec<f32> = z_amb
            .grad(&l_amb.backward())
            .unwrap()
            .into_data()
            .convert::<f32>()
            .to_vec()
            .unwrap();
        let g_amb_0 = g_amb[0] + g_amb[3];
        let g_amb_1 = g_amb[1] + g_amb[4];
        let g_amb_idk = g_amb[2] + g_amb[5];
        assert!(
            g_amb_idk < g_amb_0 - 1e-3 && g_amb_idk < g_amb_1 - 1e-3,
            "50/50 disagreement (q=0.5 < 0.7) must push IDK ahead of actions, got {:?}",
            g_amb
        );

        let z_det = Tensor::<TestB, 2>::from_data(
            TensorData::new(vec![0.0f32, 0.0, -0.5, 2.0, -1.0, -0.5], [2, 3]),
            &dev,
        )
        .require_grad();
        let y_det = Tensor::<TestB, 2>::from_data(
            TensorData::new(vec![1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0], [2, 3]),
            &dev,
        );
        let l_det = calib_jp_idk_loss(z_det.clone(), y_det, 0.70);
        let g_det: Vec<f32> = z_det
            .grad(&l_det.backward())
            .unwrap()
            .into_data()
            .convert::<f32>()
            .to_vec()
            .unwrap();
        assert!(
            g_det[0] < g_det[2] - 1e-3,
            "100% agreement at [0,0,-0.5] must pull action 0 ahead of IDK, got {:?}",
            g_det
        );
        assert!(
            g_det[5] > 1e-3,
            "100% agreement at [2,-1,-0.5] (p_0 + a*p_idk > a) must push IDK down (positive grad), got {:?}",
            g_det
        );

        // 3. Verify gradients flow cleanly into every CalibUncertaintyGate parameter.
        let x = Tensor::<TestB, 3>::from_data(TensorData::new(vec![0.3f32; 2 * 4 * 16], [2, 4, 16]), &dev);
        let hl_t = Tensor::<TestB, 2>::from_data(TensorData::new(vec![0.4f32; 2 * 16], [2, 16]), &dev);
        let m_t = Tensor::<TestB, 2>::zeros([2, 4], &dev);
        let y_t = Tensor::<TestB, 2>::from_data(
            TensorData::new(vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0], [2, 3]),
            &dev,
        );
        let lg = gate.forward(x, hl_t, m_t);
        let loss = calib_jp_idk_loss(lg, y_t, 0.70);
        let grads = loss.backward();
        assert!(gate.wq.grad(&grads).is_some());
        assert!(gate.wk.grad(&grads).is_some());
        assert!(gate.wv.grad(&grads).is_some());
        assert!(gate.wh.grad(&grads).is_some());
        assert!(gate.b1.grad(&grads).is_some());
        assert!(gate.wo.grad(&grads).is_some());
        assert!(gate.bo.grad(&grads).is_some());

        // 4. Quadrant derivation and 4-action Calib-JP-IDK Bayes threshold check
        //    (uniform 50/50 vertical split UR/DR: q_max = 0.50 < 0.65 pushes IDK ahead).
        assert_eq!(gaze_quadrant_index(-0.1, 0.2), 0); // UL
        assert_eq!(gaze_quadrant_index(-0.1, -0.2), 1); // UR
        assert_eq!(gaze_quadrant_index(0.1, 0.2), 2); // DL
        assert_eq!(gaze_quadrant_index(0.1, -0.2), 3); // DR

        let z_q = Tensor::<TestB, 2>::from_data(
            TensorData::new(
                vec![
                    0.0f32, 0.0, 0.0, 0.0, -0.5,
                    0.0f32, 0.0, 0.0, 0.0, -0.5,
                ],
                [2, 5],
            ),
            &dev,
        )
        .require_grad();
        let y_q = Tensor::<TestB, 2>::from_data(
            TensorData::new(
                vec![
                    0.0f32, 1.0, 0.0, 0.0, 0.0, // UR
                    0.0f32, 0.0, 0.0, 1.0, 0.0, // DR
                ],
                [2, 5],
            ),
            &dev,
        );
        let l_q = calib_jp_idk_loss(z_q.clone(), y_q, 0.65);
        let g_q: Vec<f32> = z_q
            .grad(&l_q.backward())
            .unwrap()
            .into_data()
            .convert::<f32>()
            .to_vec()
            .unwrap();
        let g_ur = g_q[1] + g_q[6];
        let g_dr = g_q[3] + g_q[8];
        let g_idk = g_q[4] + g_q[9];
        assert!(
            g_idk < g_ur - 1e-3 && g_idk < g_dr - 1e-3,
            "4-quadrant 50/50 vertical split (q=0.5 < 0.65) must pull IDK ahead, got {:?}",
            g_q
        );
    }

    #[test]
    fn graft_gate_and_lora_adapter_roundtrip_bit_exact_through_pile() {
        let dev = Default::default();
        let cfg = CalibGateConfig {
            backbone_hidden: 12,
            d_gate: 8,
            n_heads: 2,
            n_actions: 4,
            init_idk_bias: -1.25,
        };
        let gate = CalibUncertaintyGate::<NdArray<f32>>::new(cfg, &dev);
        let mk_ab = |r: usize, c: usize, v: f32| {
            (
                Tensor::<NdArray<f32>, 2>::from_data(TensorData::new(vec![v; 2 * c], [2, c]), &dev),
                Tensor::<NdArray<f32>, 2>::from_data(TensorData::new(vec![v * 0.5; r * 2], [r, 2]), &dev),
            )
        };
        let adapter = GraftLoraAdapter::<NdArray<f32>> {
            projector: Tensor::from_data(TensorData::new(vec![0.125f32; 6 * 12], [6, 12]), &dev),
            scale: 2.0,
            layers: vec![[
                mk_ab(4, 6, 0.1),
                mk_ab(4, 6, 0.2),
                mk_ab(4, 6, 0.3),
                mk_ab(6, 4, 0.4),
                mk_ab(8, 6, 0.5),
                mk_ab(8, 6, 0.6),
                mk_ab(6, 8, 0.7),
            ]],
        };

        let mut tensors = gate.export_tensors("gate_a");
        tensors.extend(adapter.export_tensors("graft"));

        let tmp = std::env::temp_dir().join(format!(
            "mary-graft-roundtrip-{}.pile",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        let key = SigningKey::from_bytes(&[0x42u8; 32]);
        let root_id = persist_f32_tensors_to_pile(
            &tensors,
            &tmp,
            &key,
            "mary/graft-unit-test",
            "graft-test.pile",
        )
        .expect("persist to pile");
        assert_eq!(format!("{root_id:x}").len(), 32);

        let loader = WeightLoader::from_pile(&tmp).expect("reload from pile");
        let gate2 = CalibUncertaintyGate::<NdArray<f32>>::load(&loader, "gate_a", cfg, &dev);
        let adapter2 = GraftLoraAdapter::<NdArray<f32>>::load(&loader, "graft", 1, &dev);
        let _ = std::fs::remove_file(&tmp);

        // Bit-exact gate forward parity
        let x = Tensor::from_data(TensorData::new(vec![0.25f32; 2 * 4 * 12], [2, 4, 12]), &dev);
        let hl = Tensor::from_data(TensorData::new(vec![0.5f32; 2 * 12], [2, 12]), &dev);
        let mask = Tensor::zeros([2, 4], &dev);
        let lg1: Vec<f32> = gate.forward(x.clone(), hl.clone(), mask.clone()).into_data().to_vec().unwrap();
        let lg2: Vec<f32> = gate2.forward(x, hl, mask).into_data().to_vec().unwrap();
        let gate_diff = lg1.iter().zip(&lg2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(gate_diff, 0.0, "gate pile roundtrip must be bit-exact");

        // Bit-exact projector + LoRA delta parity
        let p1: Vec<f32> = adapter.projector.into_data().to_vec().unwrap();
        let p2: Vec<f32> = adapter2.projector.into_data().to_vec().unwrap();
        assert_eq!(p1, p2, "projector pile roundtrip must be bit-exact");
        assert_eq!(adapter.scale, adapter2.scale);
        for pi in 0..7 {
            let d1: Vec<f32> = adapter.layers[0][pi].1.clone().matmul(adapter.layers[0][pi].0.clone()).into_data().to_vec().unwrap();
            let d2: Vec<f32> = adapter2.layers[0][pi].1.clone().matmul(adapter2.layers[0][pi].0.clone()).into_data().to_vec().unwrap();
            assert_eq!(d1, d2, "lora delta {pi} pile roundtrip must be bit-exact");
        }
    }

    #[test]
    fn graft_bf16_bundle_roundtrips_through_pile_within_bf16_ulp() {
        let dev = Default::default();
        let cfg = CalibGateConfig {
            backbone_hidden: 12,
            d_gate: 8,
            n_heads: 2,
            n_actions: 4,
            init_idk_bias: -1.25,
        };
        let gate = CalibUncertaintyGate::<NdArray<f32>>::new(cfg, &dev);
        let proj = Tensor::<NdArray<f32>, 2>::from_data(TensorData::new(vec![0.375f32; 6 * 12], [6, 12]), &dev);
        let mut tensors = gate.export_tensors("gate_a");
        let p_vec: Vec<f32> = proj.clone().into_data().to_vec().unwrap();
        tensors.push(("graft.projector.weight".to_owned(), p_vec, vec![6, 12]));

        let tmp = std::env::temp_dir().join(format!(
            "mary-graft-bf16-roundtrip-{}.pile",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        let key = SigningKey::from_bytes(&[0x43u8; 32]);
        let root_id = persist_bf16_tensors_to_pile(
            &tensors,
            &tmp,
            &key,
            "mary/graft-bf16-test",
            "graft-bf16-test.pile",
        )
        .expect("persist bf16 bundle to pile");
        assert_eq!(format!("{root_id:x}").len(), 32);

        let loader = WeightLoader::from_pile(&tmp).expect("reload bf16 pile");
        let gate2 = CalibUncertaintyGate::<NdArray<f32>>::load(&loader, "gate_a", cfg, &dev);
        let proj2 = GraftActionHead::<NdArray<f32>>::load_projector(&loader, &dev);
        let _ = std::fs::remove_file(&tmp);

        let x = Tensor::from_data(TensorData::new(vec![0.25f32; 2 * 4 * 12], [2, 4, 12]), &dev);
        let hl = Tensor::from_data(TensorData::new(vec![0.5f32; 2 * 12], [2, 12]), &dev);
        let mask = Tensor::zeros([2, 4], &dev);
        let lg1: Vec<f32> = gate.forward(x.clone(), hl.clone(), mask.clone()).into_data().to_vec().unwrap();
        let lg2: Vec<f32> = gate2.forward(x, hl, mask).into_data().to_vec().unwrap();
        let gate_diff = lg1.iter().zip(&lg2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(gate_diff < 5e-2, "bf16 gate roundtrip diff {gate_diff} too large");

        let p1: Vec<f32> = proj.into_data().to_vec().unwrap();
        let p2: Vec<f32> = proj2.into_data().to_vec().unwrap();
        assert_eq!(p1, p2, "0.375 is exact in bf16");
    }

    #[test]
    fn calib_gate_forward_with_attention_matches_forward_and_zeros_pad() {
        let dev = Default::default();
        let cfg = CalibGateConfig {
            backbone_hidden: 12,
            d_gate: 8,
            n_heads: 2,
            n_actions: 2,
            init_idk_bias: -1.5,
        };
        let gate = CalibUncertaintyGate::<NdArray<f32>>::new(cfg, &dev);
        let x = Tensor::from_data(TensorData::new(vec![0.25f32; 2 * 5 * 12], [2, 5, 12]), &dev);
        let hl = Tensor::from_data(TensorData::new(vec![0.5f32; 2 * 12], [2, 12]), &dev);
        let mask = Tensor::from_data(
            TensorData::new(
                vec![
                    0.0f32, 0.0, 0.0, -1e9, -1e9,
                    0.0, 0.0, 0.0, 0.0, -1e9,
                ],
                [2, 5],
            ),
            &dev,
        );
        let lg_only: Vec<f32> = gate.forward(x.clone(), hl.clone(), mask.clone()).into_data().to_vec().unwrap();
        let (lg_t, attn_t) = gate.forward_with_attention(x, hl, mask);
        let lg_both: Vec<f32> = lg_t.into_data().to_vec().unwrap();
        let attn: Vec<f32> = attn_t.into_data().to_vec().unwrap();
        assert_eq!(lg_only, lg_both, "forward_with_attention logits must match forward exactly");
        let sum0: f32 = attn[0..3].iter().sum();
        let sum1: f32 = attn[5..9].iter().sum();
        assert!((sum0 - 1.0).abs() < 1e-5, "row 0 valid attention sum {sum0}");
        assert!((sum1 - 1.0).abs() < 1e-5, "row 1 valid attention sum {sum1}");
        assert!(attn[3] < 1e-6 && attn[4] < 1e-6 && attn[9] < 1e-6, "padded positions must receive ~0 attention: {attn:?}");
    }
}
