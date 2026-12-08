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

use burn::prelude::*;
use burn::tensor::TensorData;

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
