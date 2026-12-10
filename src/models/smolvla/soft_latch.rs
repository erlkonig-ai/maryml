//! Decoupled Unsupervised Soft-Latch Looped Cognitive Core (`52ec2309`).
//!
//! Bridges the `cogcore-ca` Soft-Latch + `Calib-JP-IDK` theorem (Experiments 14–22,
//! Wiki `ad57317d`) directly onto frozen multimodal/language backbones inside `mary`
//! (such as Inkling 2 Mini `ED50262F`, `hidden_size = 2304`).
//!
//! Architecture (100% backend-generic `<B: Backend>`, zero custom CUDA kernels):
//! - Input adapter: `h_init = in_proj(in_norm(h_backbone)) * valid_mask` (`[B, T, D]`).
//! - Shared bidirectional transformer core (`n_layers` Pre-RMSNorm blocks with
//!   optional arbitrary-position RoPE `[B, T]` — supporting Standard 1D RoPE,
//!   Fact-Scoped RoPE resetting at fact boundaries, or content-only `None`).
//! - Pass-to-pass recurrence across `K` latent passes:
//!   - `k_lat > 0` (**Decoupled Soft-Latch**):
//!     `h_{lp} = h_init + softmax(latch_enc(ln_f(h_{lp-1}))) @ W_dec^T`
//!     bounded on a `k_lat`-dimensional probability simplex independent of vocabulary
//!     size, eliminating both period-3 orbital limit cycles and additive norm drift.
//!   - `k_lat == 0` (**Pure-Latent Residual** control):
//!     `h_{lp} = h_init + h_{lp-1}`.
//! - Readout heads: `query_head` (`D -> n_query_classes`, e.g. `{NO, YES, IDK}`)
//!   and `aux_head` (`D -> n_aux_classes`, e.g. 4-state bidirectional peeling
//!   `{ROOT_LIVE, SINK_SUPP, ROOT_SUPP, UNSET}` for Stage-1 dense supervision).
//! - Native TribleSpace `.pile` persistence via `export_tensors` / `load`.

use std::collections::HashMap;

use burn::backend::Autodiff;
use burn::prelude::*;
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Bool, TensorData};

use super::layers::{ROPE_MAX_WAVELENGTH, RmsNorm, eager_gqa_attention};
use super::projections::Linear;
use super::rope::apply_rope;
use crate::nn::weight_loader::WeightLoader;

/// Configuration of a [`SoftLatchCore`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftLatchConfig {
    /// Backbone hidden width (`2304` for Inkling 2 Mini).
    pub backbone_hidden: usize,
    /// Internal recurrent core width (`128` default).
    pub d_model: usize,
    /// Attention heads (`d_model % n_heads == 0`, even head dim for RoPE).
    pub n_heads: usize,
    /// Feed-forward width (`256` default).
    pub ffn_dim: usize,
    /// Number of shared transformer layers per loop pass (`2` or `3`).
    pub n_layers: usize,
    /// Number of unsupervised Soft-Latch simplex detents (`16` default; `0` disables Soft-Latch
    /// and falls back to pure-latent additive residual recurrence `h_lp = h_init + h_{lp-1}`).
    pub k_lat: usize,
    /// Query readout classes (`3`: `{NO=0, YES=1, IDK=2}`).
    pub n_query_classes: usize,
    /// Auxiliary per-record liveness/peeling classes (`4`).
    pub n_aux_classes: usize,
    /// RMSNorm epsilon.
    pub rms_eps: f64,
    /// RoPE base wavelength (`10_000.0`).
    pub rope_max_wavelength: f64,
}

impl SoftLatchConfig {
    /// Standard Inkling 2 Mini (`H = 2304`) cognitive graft with `3` shared layers,
    /// `d_model = 128`, `ffn_dim = 256`, and `K_lat = 16` decoupled Soft-Latch detents.
    pub fn inkling2_mini_default() -> Self {
        Self {
            backbone_hidden: 2304,
            d_model: 128,
            n_heads: 4,
            ffn_dim: 256,
            n_layers: 3,
            k_lat: 16,
            n_query_classes: 3,
            n_aux_classes: 4,
            rms_eps: 1e-5,
            rope_max_wavelength: ROPE_MAX_WAVELENGTH,
        }
    }
}

struct InitRng(u64);
impl InitRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn u01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 0.5) / ((1u64 << 24) as f32)
    }
    fn normal(&mut self, std: f32) -> f32 {
        let u1 = self.u01().clamp(1e-7, 1.0 - 1e-7);
        let u2 = self.u01();
        std * (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn init_linear<B: Backend>(
    rng: &mut InitRng,
    out_dim: usize,
    in_dim: usize,
    has_bias: bool,
    std: f32,
    dev: &B::Device,
) -> Linear<B> {
    let w: Vec<f32> = (0..out_dim * in_dim).map(|_| rng.normal(std)).collect();
    let weight = Tensor::<B, 2>::from_data(TensorData::new(w, [out_dim, in_dim]), dev);
    let bias = has_bias.then(|| Tensor::<B, 1>::zeros([out_dim], dev));
    Linear { weight, bias }
}

fn init_rms<B: Backend>(dim: usize, eps: f64, dev: &B::Device) -> RmsNorm<B> {
    RmsNorm {
        weight: Tensor::<B, 1>::ones([dim], dev),
        eps,
    }
}

fn require_grad_linear<B: Backend>(l: Linear<B>) -> Linear<B> {
    Linear {
        weight: l.weight.require_grad(),
        bias: l.bias.map(|b| b.require_grad()),
    }
}

fn require_grad_rms<B: Backend>(r: RmsNorm<B>) -> RmsNorm<B> {
    RmsNorm {
        weight: r.weight.require_grad(),
        eps: r.eps,
    }
}

/// One bidirectional Pre-RMSNorm transformer layer inside [`SoftLatchCore`].
#[derive(Clone)]
pub struct SoftLatchBlock<B: Backend> {
    pub ln1: RmsNorm<B>,
    pub q_proj: Linear<B>,
    pub k_proj: Linear<B>,
    pub v_proj: Linear<B>,
    pub o_proj: Linear<B>,
    pub ln2: RmsNorm<B>,
    pub ff_w1: Linear<B>,
    pub ff_w2: Linear<B>,
    pub n_heads: usize,
    pub rope_max_wavelength: f64,
}

impl<B: Backend> SoftLatchBlock<B> {
    fn init(rng: &mut InitRng, cfg: SoftLatchConfig, dev: &B::Device) -> Self {
        let d = cfg.d_model;
        let f = cfg.ffn_dim;
        let std_d = (1.0 / d as f32).sqrt();
        let std_res = std_d / ((2.0 * cfg.n_layers as f32).sqrt());
        let std_f = (1.0 / f as f32).sqrt() / ((2.0 * cfg.n_layers as f32).sqrt());
        Self {
            ln1: init_rms(d, cfg.rms_eps, dev),
            q_proj: init_linear(rng, d, d, true, std_d, dev),
            k_proj: init_linear(rng, d, d, true, std_d, dev),
            v_proj: init_linear(rng, d, d, true, std_d, dev),
            o_proj: init_linear(rng, d, d, true, std_res, dev),
            ln2: init_rms(d, cfg.rms_eps, dev),
            ff_w1: init_linear(rng, f, d, true, std_d, dev),
            ff_w2: init_linear(rng, d, f, true, std_f, dev),
            n_heads: cfg.n_heads,
            rope_max_wavelength: cfg.rope_max_wavelength,
        }
    }

    fn require_grad(self) -> Self {
        Self {
            ln1: require_grad_rms(self.ln1),
            q_proj: require_grad_linear(self.q_proj),
            k_proj: require_grad_linear(self.k_proj),
            v_proj: require_grad_linear(self.v_proj),
            o_proj: require_grad_linear(self.o_proj),
            ln2: require_grad_rms(self.ln2),
            ff_w1: require_grad_linear(self.ff_w1),
            ff_w2: require_grad_linear(self.ff_w2),
            n_heads: self.n_heads,
            rope_max_wavelength: self.rope_max_wavelength,
        }
    }

    fn forward(
        &self,
        x: Tensor<B, 3>,
        attn_mask: &Tensor<B, 3, Bool>,
        positions: Option<&Tensor<B, 2>>,
    ) -> Tensor<B, 3> {
        let [b, l, d] = x.dims();
        let dh = d / self.n_heads;
        let dev = x.device();

        let h = self.ln1.forward(x.clone());
        let mut q = self.q_proj.forward(h.clone()).reshape([b, l, self.n_heads, dh]);
        let mut k = self.k_proj.forward(h.clone()).reshape([b, l, self.n_heads, dh]);
        let v = self.v_proj.forward(h).reshape([b, l, self.n_heads, dh]);

        if let Some(pos) = positions {
            q = apply_rope(q, pos.clone(), self.rope_max_wavelength, &dev);
            k = apply_rope(k, pos.clone(), self.rope_max_wavelength, &dev);
        }

        let attn_out = eager_gqa_attention(q, k, v, attn_mask.clone());
        let x = x + self.o_proj.forward(attn_out);
        let h2 = self.ln2.forward(x.clone());
        let ff = self.ff_w2.forward(gelu(self.ff_w1.forward(h2)));
        x + ff
    }

    fn load(loader: &WeightLoader, prefix: &str, cfg: SoftLatchConfig, dev: &B::Device) -> Self {
        Self {
            ln1: RmsNorm::load(loader, &format!("{prefix}.ln1.weight"), cfg.rms_eps, dev),
            q_proj: Linear::load(loader, &format!("{prefix}.q_proj"), true, dev),
            k_proj: Linear::load(loader, &format!("{prefix}.k_proj"), true, dev),
            v_proj: Linear::load(loader, &format!("{prefix}.v_proj"), true, dev),
            o_proj: Linear::load(loader, &format!("{prefix}.o_proj"), true, dev),
            ln2: RmsNorm::load(loader, &format!("{prefix}.ln2.weight"), cfg.rms_eps, dev),
            ff_w1: Linear::load(loader, &format!("{prefix}.ff_w1"), true, dev),
            ff_w2: Linear::load(loader, &format!("{prefix}.ff_w2"), true, dev),
            n_heads: cfg.n_heads,
            rope_max_wavelength: cfg.rope_max_wavelength,
        }
    }

    fn export_tensors(&self, prefix: &str, out: &mut Vec<(String, Vec<f32>, Vec<usize>)>) {
        push_rms(out, &format!("{prefix}.ln1.weight"), &self.ln1);
        push_linear(out, &format!("{prefix}.q_proj"), &self.q_proj);
        push_linear(out, &format!("{prefix}.k_proj"), &self.k_proj);
        push_linear(out, &format!("{prefix}.v_proj"), &self.v_proj);
        push_linear(out, &format!("{prefix}.o_proj"), &self.o_proj);
        push_rms(out, &format!("{prefix}.ln2.weight"), &self.ln2);
        push_linear(out, &format!("{prefix}.ff_w1"), &self.ff_w1);
        push_linear(out, &format!("{prefix}.ff_w2"), &self.ff_w2);
    }
}

fn push_tensor_2d<B: Backend>(
    out: &mut Vec<(String, Vec<f32>, Vec<usize>)>,
    name: String,
    t: &Tensor<B, 2>,
) {
    let shape = t.dims().to_vec();
    let data = t.clone().into_data().to_vec::<f32>().expect("f32 tensor");
    out.push((name, data, shape));
}

fn push_tensor_1d<B: Backend>(
    out: &mut Vec<(String, Vec<f32>, Vec<usize>)>,
    name: String,
    t: &Tensor<B, 1>,
) {
    let shape = t.dims().to_vec();
    let data = t.clone().into_data().to_vec::<f32>().expect("f32 tensor");
    out.push((name, data, shape));
}

fn push_linear<B: Backend>(
    out: &mut Vec<(String, Vec<f32>, Vec<usize>)>,
    prefix: &str,
    l: &Linear<B>,
) {
    push_tensor_2d(out, format!("{prefix}.weight"), &l.weight);
    if let Some(b) = &l.bias {
        push_tensor_1d(out, format!("{prefix}.bias"), b);
    }
}

fn push_rms<B: Backend>(
    out: &mut Vec<(String, Vec<f32>, Vec<usize>)>,
    name: &str,
    r: &RmsNorm<B>,
) {
    push_tensor_1d(out, name.to_string(), &r.weight);
}

/// Per-pass outputs returned by [`SoftLatchCore::forward_all_passes`].
pub struct SoftLatchPassOut<B: Backend> {
    /// Query logits `[B, T, n_query_classes]` after this pass.
    pub query_logits: Tensor<B, 3>,
    /// Auxiliary record-liveness / peeling logits `[B, T, n_aux_classes]` after this pass.
    pub aux_logits: Tensor<B, 3>,
    /// Post-pass hidden state `[B, T, d_model]` (masked to 0 on padding).
    pub hidden: Tensor<B, 3>,
}

/// Decoupled Unsupervised Soft-Latch Looped Cognitive Core sitting on top of frozen
/// backbone hidden states (`[B, T, backbone_hidden]`).
#[derive(Clone)]
pub struct SoftLatchCore<B: Backend> {
    pub cfg: SoftLatchConfig,
    pub in_norm: RmsNorm<B>,
    pub in_proj: Linear<B>,
    pub layers: Vec<SoftLatchBlock<B>>,
    pub ln_f: RmsNorm<B>,
    pub latch_enc: Option<Linear<B>>,
    pub latch_dec: Option<Linear<B>>,
    pub query_head: Linear<B>,
    pub aux_head: Linear<B>,
}

impl<B: Backend> SoftLatchCore<B> {
    /// Deterministic seeded initialization. Call [`Self::require_grad`] on `Autodiff`
    /// backends before training.
    pub fn init(cfg: SoftLatchConfig, seed: u64, dev: &B::Device) -> Self {
        assert!(cfg.n_heads > 0 && cfg.d_model % cfg.n_heads == 0);
        assert!((cfg.d_model / cfg.n_heads) % 2 == 0, "head_dim must be even for RoPE");
        assert!(cfg.n_layers > 0);
        let mut rng = InitRng::new(seed);
        let std_in = (1.0 / cfg.backbone_hidden as f32).sqrt();
        let std_d = (1.0 / cfg.d_model as f32).sqrt();
        let in_norm = init_rms(cfg.backbone_hidden, cfg.rms_eps, dev);
        let in_proj = init_linear(&mut rng, cfg.d_model, cfg.backbone_hidden, true, std_in, dev);
        let layers = (0..cfg.n_layers)
            .map(|_| SoftLatchBlock::init(&mut rng, cfg, dev))
            .collect();
        let ln_f = init_rms(cfg.d_model, cfg.rms_eps, dev);
        let (latch_enc, latch_dec) = if cfg.k_lat > 0 {
            (
                Some(init_linear(&mut rng, cfg.k_lat, cfg.d_model, true, std_d, dev)),
                Some(init_linear(&mut rng, cfg.d_model, cfg.k_lat, false, 0.05, dev)),
            )
        } else {
            (None, None)
        };
        let query_head = init_linear(&mut rng, cfg.n_query_classes, cfg.d_model, true, std_d, dev);
        let aux_head = init_linear(&mut rng, cfg.n_aux_classes, cfg.d_model, true, std_d, dev);
        Self {
            cfg,
            in_norm,
            in_proj,
            layers,
            ln_f,
            latch_enc,
            latch_dec,
            query_head,
            aux_head,
        }
    }

    /// Mark all learnable parameter tensors with `require_grad()`.
    pub fn require_grad(self) -> Self {
        Self {
            cfg: self.cfg,
            in_norm: require_grad_rms(self.in_norm),
            in_proj: require_grad_linear(self.in_proj),
            layers: self.layers.into_iter().map(|l| l.require_grad()).collect(),
            ln_f: require_grad_rms(self.ln_f),
            latch_enc: self.latch_enc.map(require_grad_linear),
            latch_dec: self.latch_dec.map(require_grad_linear),
            query_head: require_grad_linear(self.query_head),
            aux_head: require_grad_linear(self.aux_head),
        }
    }

    /// Total scalar parameter count.
    pub fn param_count(&self) -> usize {
        let lin_n = |l: &Linear<B>| {
            let [o, i] = l.weight.dims();
            o * i + l.bias.as_ref().map_or(0, |b| b.dims()[0])
        };
        let mut n = self.in_norm.weight.dims()[0] + lin_n(&self.in_proj) + self.ln_f.weight.dims()[0];
        for l in &self.layers {
            n += l.ln1.weight.dims()[0]
                + lin_n(&l.q_proj)
                + lin_n(&l.k_proj)
                + lin_n(&l.v_proj)
                + lin_n(&l.o_proj)
                + l.ln2.weight.dims()[0]
                + lin_n(&l.ff_w1)
                + lin_n(&l.ff_w2);
        }
        if let Some(e) = &self.latch_enc {
            n += lin_n(e);
        }
        if let Some(d) = &self.latch_dec {
            n += lin_n(d);
        }
        n + lin_n(&self.query_head) + lin_n(&self.aux_head)
    }

    /// Set a single bias entry on `query_head` (e.g. setting `b[IDK] = -0.5` for
    /// Stage-2 midpoint simplex unlock).
    pub fn set_query_head_bias(&mut self, class_idx: usize, value: f32) {
        if let Some(b) = &self.query_head.bias {
            let mut v = b.clone().into_data().to_vec::<f32>().expect("bias f32");
            v[class_idx] = value;
            let dev = b.device();
            let n = v.len();
            self.query_head.bias = Some(
                Tensor::<B, 1>::from_data(TensorData::new(v, [n]), &dev).require_grad(),
            );
        }
    }

    /// Run `loops` (`>= 1`) recurrent passes over frozen backbone hidden states
    /// `h_backbone: [B, T, backbone_hidden]`, with `valid_mask: [B, T]` (`1.0` valid,
    /// `0.0` padding) and optional `positions: [B, T]` for RoPE.
    pub fn forward_all_passes(
        &self,
        h_backbone: Tensor<B, 3>,
        valid_mask: Tensor<B, 2>,
        positions: Option<&Tensor<B, 2>>,
        loops: usize,
    ) -> Vec<SoftLatchPassOut<B>> {
        assert!(loops >= 1, "loops must be >= 1");
        let [b, l, _] = h_backbone.dims();
        let mask_3d = valid_mask.clone().reshape([b, l, 1]);
        // Bidirectional key-padding mask: [B, L, L], true where key position j is valid.
        let attn_mask: Tensor<B, 3, Bool> = valid_mask
            .greater_elem(0.5)
            .reshape([b, 1, l])
            .expand([b, l, l]);

        let h_init = self
            .in_proj
            .forward(self.in_norm.forward(h_backbone))
            .mul(mask_3d.clone());

        let mut h = h_init.clone();
        let mut outs = Vec::with_capacity(loops);
        for lp in 0..loops {
            if lp > 0 {
                if let (Some(enc), Some(dec)) = (&self.latch_enc, &self.latch_dec) {
                    let hn = self.ln_f.forward(h);
                    let p_lat = softmax(enc.forward(hn), 2);
                    let msg = dec.forward(p_lat);
                    h = (h_init.clone() + msg).mul(mask_3d.clone());
                } else {
                    h = (h_init.clone() + h).mul(mask_3d.clone());
                }
            }
            for layer in &self.layers {
                h = layer.forward(h, &attn_mask, positions).mul(mask_3d.clone());
            }
            let hn = self.ln_f.forward(h.clone());
            let query_logits = self.query_head.forward(hn.clone());
            let aux_logits = self.aux_head.forward(hn);
            outs.push(SoftLatchPassOut {
                query_logits,
                aux_logits,
                hidden: h.clone(),
            });
        }
        outs
    }

    /// Export all weights as `(name, f32_values, shape)` for native TribleSpace
    /// `.pile` persistence via [`super::graft::persist_f32_tensors_to_pile`] or
    /// [`super::graft::persist_bf16_tensors_to_pile`].
    pub fn export_tensors(&self, prefix: &str) -> Vec<(String, Vec<f32>, Vec<usize>)> {
        let mut out = Vec::new();
        push_rms(&mut out, &format!("{prefix}.in_norm.weight"), &self.in_norm);
        push_linear(&mut out, &format!("{prefix}.in_proj"), &self.in_proj);
        for (i, lay) in self.layers.iter().enumerate() {
            lay.export_tensors(&format!("{prefix}.layers.{i}"), &mut out);
        }
        push_rms(&mut out, &format!("{prefix}.ln_f.weight"), &self.ln_f);
        if let (Some(enc), Some(dec)) = (&self.latch_enc, &self.latch_dec) {
            push_linear(&mut out, &format!("{prefix}.latch_enc"), enc);
            push_linear(&mut out, &format!("{prefix}.latch_dec"), dec);
        }
        push_linear(&mut out, &format!("{prefix}.query_head"), &self.query_head);
        push_linear(&mut out, &format!("{prefix}.aux_head"), &self.aux_head);
        out
    }

    /// Load a persisted [`SoftLatchCore`] from a native TribleSpace [`WeightLoader`].
    pub fn load(
        loader: &WeightLoader,
        prefix: &str,
        cfg: SoftLatchConfig,
        dev: &B::Device,
    ) -> Self {
        let in_norm = RmsNorm::load(loader, &format!("{prefix}.in_norm.weight"), cfg.rms_eps, dev);
        let in_proj = Linear::load(loader, &format!("{prefix}.in_proj"), true, dev);
        let layers = (0..cfg.n_layers)
            .map(|i| SoftLatchBlock::load(loader, &format!("{prefix}.layers.{i}"), cfg, dev))
            .collect();
        let ln_f = RmsNorm::load(loader, &format!("{prefix}.ln_f.weight"), cfg.rms_eps, dev);
        let (latch_enc, latch_dec) = if cfg.k_lat > 0 {
            (
                Some(Linear::load(loader, &format!("{prefix}.latch_enc"), true, dev)),
                Some(Linear::load(loader, &format!("{prefix}.latch_dec"), false, dev)),
            )
        } else {
            (None, None)
        };
        let query_head = Linear::load(loader, &format!("{prefix}.query_head"), true, dev);
        let aux_head = Linear::load(loader, &format!("{prefix}.aux_head"), true, dev);
        Self {
            cfg,
            in_norm,
            in_proj,
            layers,
            ln_f,
            latch_enc,
            latch_dec,
            query_head,
            aux_head,
        }
    }
}

/// Pure-Rust `Halt-k` (`streak = 2` for `Halt-2`) epistemic adaptive halting over a
/// single prompt's per-pass query probabilities `[K][n_classes]` (`idk_class = 2`).
/// Returns `(predicted_class, halt_pass_1based)`.
pub fn adaptive_halt_streak(
    per_pass_probs: &[[f32; 3]],
    idk_class: usize,
    streak_req: usize,
) -> (usize, usize) {
    let mut streak = 0usize;
    let mut last_cls = idk_class;
    for (k, probs) in per_pass_probs.iter().enumerate() {
        let cls = if probs[0] >= probs[1] && probs[0] >= probs[2] {
            0
        } else if probs[1] >= probs[0] && probs[1] >= probs[2] {
            1
        } else {
            2
        };
        if cls != idk_class {
            if cls == last_cls {
                streak += 1;
            } else {
                last_cls = cls;
                streak = 1;
            }
            if streak >= streak_req {
                return (cls, k + 1);
            }
        } else {
            streak = 0;
            last_cls = idk_class;
        }
    }
    (idk_class, per_pass_probs.len())
}

/// Lightweight AdamW optimizer for [`SoftLatchCore<Autodiff<B>>`] with global grad-norm clipping.
pub struct SoftLatchAdamW<B: Backend> {
    wd: f32,
    step: usize,
    m1: HashMap<String, Tensor<B, 1>>,
    v1: HashMap<String, Tensor<B, 1>>,
    m2: HashMap<String, Tensor<B, 2>>,
    v2: HashMap<String, Tensor<B, 2>>,
}

impl<B: Backend> SoftLatchAdamW<B> {
    pub fn new(wd: f32) -> Self {
        Self {
            wd,
            step: 0,
            m1: HashMap::new(),
            v1: HashMap::new(),
            m2: HashMap::new(),
            v2: HashMap::new(),
        }
    }

    fn step_1d(
        &mut self,
        name: &str,
        lr: f32,
        w: Tensor<B, 1>,
        g: Tensor<B, 1>,
        decay: bool,
    ) -> Tensor<B, 1> {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let m = self
            .m1
            .entry(name.to_string())
            .or_insert_with(|| Tensor::zeros_like(&w));
        let v = self
            .v1
            .entry(name.to_string())
            .or_insert_with(|| Tensor::zeros_like(&w));
        *m = m.clone().mul_scalar(b1) + g.clone().mul_scalar(1.0 - b1);
        *v = v.clone().mul_scalar(b2) + g.clone().mul(g).mul_scalar(1.0 - b2);
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        let upd = (m.clone().div_scalar(bc1)) / (v.clone().div_scalar(bc2).sqrt() + eps);
        let w_dec = if decay {
            w.mul_scalar(1.0 - lr * self.wd)
        } else {
            w
        };
        w_dec - upd.mul_scalar(lr)
    }

    fn step_2d(&mut self, name: &str, lr: f32, w: Tensor<B, 2>, g: Tensor<B, 2>) -> Tensor<B, 2> {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let m = self
            .m2
            .entry(name.to_string())
            .or_insert_with(|| Tensor::zeros_like(&w));
        let v = self
            .v2
            .entry(name.to_string())
            .or_insert_with(|| Tensor::zeros_like(&w));
        *m = m.clone().mul_scalar(b1) + g.clone().mul_scalar(1.0 - b1);
        *v = v.clone().mul_scalar(b2) + g.clone().mul(g).mul_scalar(1.0 - b2);
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        let upd = (m.clone().div_scalar(bc1)) / (v.clone().div_scalar(bc2).sqrt() + eps);
        w.mul_scalar(1.0 - lr * self.wd) - upd.mul_scalar(lr)
    }

    pub fn step(
        &mut self,
        core: &mut SoftLatchCore<Autodiff<B>>,
        grads: &burn::backend::autodiff::grads::Gradients,
        lr: f32,
        clip_norm: f32,
    ) {
        self.step_with_freeze(core, grads, lr, clip_norm, false);
    }

    pub fn step_with_freeze(
        &mut self,
        core: &mut SoftLatchCore<Autodiff<B>>,
        grads: &burn::backend::autodiff::grads::Gradients,
        lr: f32,
        clip_norm: f32,
        freeze_in_proj: bool,
    ) {
        self.step += 1;
        // Compute global L2 norm 100% on device (single scalar sync instead of ~40 per step).
        let dev = core.in_norm.weight.device();
        let mut sq_total = Tensor::<B, 1>::zeros([1], &dev);
        fn accum_1d<B: Backend>(
            sq: &mut Tensor<B, 1>,
            t: &Tensor<Autodiff<B>, 1>,
            grads: &burn::backend::autodiff::grads::Gradients,
        ) {
            if let Some(g) = t.grad(grads) {
                *sq = sq.clone() + g.powf_scalar(2.0).sum().reshape([1]);
            }
        }
        fn accum_2d<B: Backend>(
            sq: &mut Tensor<B, 1>,
            t: &Tensor<Autodiff<B>, 2>,
            grads: &burn::backend::autodiff::grads::Gradients,
        ) {
            if let Some(g) = t.grad(grads) {
                *sq = sq.clone() + g.powf_scalar(2.0).sum().reshape([1]);
            }
        }
        fn accum_lin<B: Backend>(
            sq: &mut Tensor<B, 1>,
            l: &Linear<Autodiff<B>>,
            grads: &burn::backend::autodiff::grads::Gradients,
        ) {
            accum_2d(sq, &l.weight, grads);
            if let Some(b) = &l.bias {
                accum_1d(sq, b, grads);
            }
        }
        accum_1d(&mut sq_total, &core.in_norm.weight, grads);
        accum_lin(&mut sq_total, &core.in_proj, grads);
        for l in &core.layers {
            accum_1d(&mut sq_total, &l.ln1.weight, grads);
            accum_lin(&mut sq_total, &l.q_proj, grads);
            accum_lin(&mut sq_total, &l.k_proj, grads);
            accum_lin(&mut sq_total, &l.v_proj, grads);
            accum_lin(&mut sq_total, &l.o_proj, grads);
            accum_1d(&mut sq_total, &l.ln2.weight, grads);
            accum_lin(&mut sq_total, &l.ff_w1, grads);
            accum_lin(&mut sq_total, &l.ff_w2, grads);
        }
        accum_1d(&mut sq_total, &core.ln_f.weight, grads);
        if let Some(e) = &core.latch_enc {
            accum_lin(&mut sq_total, e, grads);
        }
        if let Some(d) = &core.latch_dec {
            accum_lin(&mut sq_total, d, grads);
        }
        accum_lin(&mut sq_total, &core.query_head, grads);
        accum_lin(&mut sq_total, &core.aux_head, grads);

        let gnorm_sq = sq_total.into_scalar().elem::<f32>();
        let gnorm = if gnorm_sq.is_finite() { gnorm_sq.sqrt() } else { 0.0 };
        let gscale = if clip_norm > 0.0 && gnorm > clip_norm {
            clip_norm / gnorm
        } else {
            1.0
        };

        let upd_1d = |opt: &mut Self, name: &str, t: &mut Tensor<Autodiff<B>, 1>, decay: bool| {
            if let Some(g) = t.grad(grads) {
                let nw = opt.step_1d(name, lr, t.clone().inner(), g.mul_scalar(gscale), decay);
                *t = Tensor::<Autodiff<B>, 1>::from_inner(nw).require_grad();
            }
        };
        let upd_2d = |opt: &mut Self, name: &str, t: &mut Tensor<Autodiff<B>, 2>| {
            if let Some(g) = t.grad(grads) {
                let nw = opt.step_2d(name, lr, t.clone().inner(), g.mul_scalar(gscale));
                *t = Tensor::<Autodiff<B>, 2>::from_inner(nw).require_grad();
            }
        };
        let upd_lin = |opt: &mut Self, prefix: &str, l: &mut Linear<Autodiff<B>>| {
            upd_2d(opt, &format!("{prefix}.w"), &mut l.weight);
            if let Some(b) = &mut l.bias {
                upd_1d(opt, &format!("{prefix}.b"), b, false);
            }
        };

        if !freeze_in_proj {
            upd_1d(self, "in_norm", &mut core.in_norm.weight, false);
            upd_lin(self, "in_proj", &mut core.in_proj);
        }
        for (i, l) in core.layers.iter_mut().enumerate() {
            upd_1d(self, &format!("l{i}.ln1"), &mut l.ln1.weight, false);
            upd_lin(self, &format!("l{i}.q"), &mut l.q_proj);
            upd_lin(self, &format!("l{i}.k"), &mut l.k_proj);
            upd_lin(self, &format!("l{i}.v"), &mut l.v_proj);
            upd_lin(self, &format!("l{i}.o"), &mut l.o_proj);
            upd_1d(self, &format!("l{i}.ln2"), &mut l.ln2.weight, false);
            upd_lin(self, &format!("l{i}.ff1"), &mut l.ff_w1);
            upd_lin(self, &format!("l{i}.ff2"), &mut l.ff_w2);
        }
        upd_1d(self, "ln_f", &mut core.ln_f.weight, false);
        if let Some(e) = &mut core.latch_enc {
            upd_lin(self, "latch_enc", e);
        }
        if let Some(d) = &mut core.latch_dec {
            upd_lin(self, "latch_dec", d);
        }
        upd_lin(self, "query_head", &mut core.query_head);
        upd_lin(self, "aux_head", &mut core.aux_head);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::smolvla::graft::{calib_jp_idk_loss, persist_f32_tensors_to_pile};
    use burn::backend::Autodiff;
    use burn_ndarray::NdArray;
    use ed25519_dalek::SigningKey;

    type TestB = Autodiff<NdArray<f32>>;

    fn tiny_cfg() -> SoftLatchConfig {
        SoftLatchConfig {
            backbone_hidden: 12,
            d_model: 16,
            n_heads: 2,
            ffn_dim: 32,
            n_layers: 2,
            k_lat: 6,
            n_query_classes: 3,
            n_aux_classes: 4,
            rms_eps: 1e-5,
            rope_max_wavelength: ROPE_MAX_WAVELENGTH,
        }
    }

    #[test]
    fn soft_latch_core_padding_invariance_and_fact_scoped_equivariance() {
        let dev = Default::default();
        let cfg = tiny_cfg();
        let core = SoftLatchCore::<NdArray<f32>>::init(cfg, 42, &dev);

        // Two 3-token facts + 2 padded tail slots -> T = 8.
        let mut h1 = vec![0.0f32; 8 * 12];
        for i in 0..6 * 12 {
            h1[i] = ((i as f32 * 0.37).sin()) * 0.8;
        }
        let mut h2 = h1.clone();
        // Corrupt the 2 padded slots violently.
        for i in 6 * 12..8 * 12 {
            h2[i] = 999.0;
        }
        let mask = Tensor::<NdArray<f32>, 2>::from_data(
            TensorData::new(vec![1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], [1, 8]),
            &dev,
        );
        // Fact-scoped positions: [0, 1, 2 | 0, 1, 2 | 0, 0]
        let pos = Tensor::<NdArray<f32>, 2>::from_data(
            TensorData::new(vec![0.0f32, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 0.0], [1, 8]),
            &dev,
        );

        let t1 = Tensor::<NdArray<f32>, 3>::from_data(TensorData::new(h1.clone(), [1, 8, 12]), &dev);
        let t2 = Tensor::<NdArray<f32>, 3>::from_data(TensorData::new(h2, [1, 8, 12]), &dev);
        let o1 = core.forward_all_passes(t1, mask.clone(), Some(&pos), 3);
        let o2 = core.forward_all_passes(t2, mask.clone(), Some(&pos), 3);
        let q1 = o1[2].query_logits.clone().into_data().to_vec::<f32>().unwrap();
        let q2 = o2[2].query_logits.clone().into_data().to_vec::<f32>().unwrap();
        let pad_diff = q1[0..6 * 3]
            .iter()
            .zip(&q2[0..6 * 3])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(pad_diff < 1e-6, "padding leaked into valid positions: {pad_diff:.2e}");

        // Swap fact 0 (tokens 0..3) and fact 1 (tokens 3..6): outputs must swap identically!
        let mut h_swap = vec![0.0f32; 8 * 12];
        h_swap[0..3 * 12].copy_from_slice(&h1[3 * 12..6 * 12]);
        h_swap[3 * 12..6 * 12].copy_from_slice(&h1[0..3 * 12]);
        let ts = Tensor::<NdArray<f32>, 3>::from_data(TensorData::new(h_swap, [1, 8, 12]), &dev);
        let os = core.forward_all_passes(ts, mask, Some(&pos), 3);
        let qs = os[2].query_logits.clone().into_data().to_vec::<f32>().unwrap();
        let mut eq_diff = 0.0f32;
        for t in 0..3 {
            for c in 0..3 {
                eq_diff = eq_diff.max((q1[t * 3 + c] - qs[(t + 3) * 3 + c]).abs());
                eq_diff = eq_diff.max((q1[(t + 3) * 3 + c] - qs[t * 3 + c]).abs());
            }
        }
        assert!(eq_diff < 1e-5, "Fact-Scoped RoPE equivariance violated: {eq_diff:.2e}");
    }

    #[test]
    fn soft_latch_core_autodiff_flows_through_all_loop_passes() {
        let dev = Default::default();
        let cfg = tiny_cfg();
        let mut core = SoftLatchCore::<TestB>::init(cfg, 77, &dev).require_grad();
        let x = Tensor::<TestB, 3>::from_data(
            TensorData::new((0..2 * 6 * 12).map(|i| ((i as f32) * 0.21).cos()).collect::<Vec<_>>(), [2, 6, 12]),
            &dev,
        );
        let mask = Tensor::<TestB, 2>::from_data(
            TensorData::new(vec![1.0f32; 12], [2, 6]),
            &dev,
        );
        let pos = Tensor::<TestB, 2>::from_data(
            TensorData::new(vec![0.0f32, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0], [2, 6]),
            &dev,
        );

        let outs = core.forward_all_passes(x, mask, Some(&pos), 3);
        // Take final-token query logits `[2, 3]` and apply zero-oracle `calib_jp_idk_loss`!
        let q_last = outs[2].query_logits.clone().narrow(1, 5, 1).reshape([2, 3]);
        let y_oh = Tensor::<TestB, 2>::from_data(
            TensorData::new(vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0], [2, 3]),
            &dev,
        );
        let loss_q = calib_jp_idk_loss(q_last, y_oh, 0.65);
        let loss_aux = outs[2].aux_logits.clone().powf_scalar(2.0).mean();
        let loss = loss_q + loss_aux.mul_scalar(0.1);
        let grads = loss.backward();

        for (name, has_nonzero) in [
            ("in_proj", core.in_proj.weight.grad(&grads).is_some_and(|g| g.abs().max().into_scalar() > 1e-7)),
            ("l0.q_proj", core.layers[0].q_proj.weight.grad(&grads).is_some_and(|g| g.abs().max().into_scalar() > 1e-7)),
            ("latch_enc", core.latch_enc.as_ref().unwrap().weight.grad(&grads).is_some_and(|g| g.abs().max().into_scalar() > 1e-7)),
            ("latch_dec", core.latch_dec.as_ref().unwrap().weight.grad(&grads).is_some_and(|g| g.abs().max().into_scalar() > 1e-7)),
            ("query_head", core.query_head.weight.grad(&grads).is_some_and(|g| g.abs().max().into_scalar() > 1e-7)),
            ("aux_head", core.aux_head.weight.grad(&grads).is_some_and(|g| g.abs().max().into_scalar() > 1e-7)),
        ] {
            assert!(has_nonzero, "gradient vanished or missing on {name}");
        }

        let mut opt = SoftLatchAdamW::<NdArray<f32>>::new(1e-2);
        opt.step(&mut core, &grads, 1e-3, 1.0);
        assert!(core.param_count() > 0);
    }

    #[test]
    fn soft_latch_core_pile_roundtrip_bit_exact() {
        let dev = Default::default();
        let cfg = tiny_cfg();
        let core = SoftLatchCore::<NdArray<f32>>::init(cfg, 123, &dev);
        let tensors = core.export_tensors("cog_latch");

        let path = std::env::temp_dir().join(format!(
            "mary_soft_latch_roundtrip_{}.pile",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let key = SigningKey::from_bytes(&[7u8; 32]);
        let _ = persist_f32_tensors_to_pile(&tensors, &path, &key, "soft-latch-test", "soft-latch-test")
            .expect("persist");
        let loader = WeightLoader::from_pile(&path).expect("reload");
        let loaded = SoftLatchCore::<NdArray<f32>>::load(&loader, "cog_latch", cfg, &dev);
        let _ = std::fs::remove_file(&path);

        let x = Tensor::<NdArray<f32>, 3>::from_data(
            TensorData::new((0..6 * 12).map(|i| (i as f32 * 0.13).sin()).collect::<Vec<_>>(), [1, 6, 12]),
            &dev,
        );
        let mask = Tensor::<NdArray<f32>, 2>::from_data(TensorData::new(vec![1.0f32; 6], [1, 6]), &dev);
        let o1 = core.forward_all_passes(x.clone(), mask.clone(), None, 3);
        let o2 = loaded.forward_all_passes(x, mask, None, 3);
        let d = (o1[2].query_logits.clone() - o2[2].query_logits.clone())
            .abs()
            .max()
            .into_scalar();
        assert_eq!(d, 0.0, "pile roundtrip drifted by {d:.2e}");
    }
}
