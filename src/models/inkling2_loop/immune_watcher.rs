//! Tier-1 local GPU prompt-injection watcher over frozen Inkling 2 Mini Pass-0.
//!
//! Strictly non-sampling:
//! - Uses [`super::session::MiniModel::core_passes_tap`] (`num_passes = 1`,
//!   `18/48` visits): zero `lm_head`, zero sampled tokens, zero resident KV
//!   cache allocation or mutation.
//! - Untrusted text is always tokenized with
//!   [`super::session::MiniModel::content_tokenizer`] so literal special-token
//!   spellings remain ordinary pieces.
//! - Shares the already-resident [`super::session::MiniModel`] weights in VRAM
//!   instead of opening a second model copy or external socket daemon.
//!
//! Grounded in Compass `d15ea9d2` / Wiki `14a90c14` (Run 5 stratified 2-fold
//! `CalibUncertaintyGate`, `8.33 MiB` pure-pile BF16 head).

/// Maximum UTF-8 byte length of untrusted text scored per call (`32 KiB`).
pub const MAX_WATCH_INPUT_BYTES: usize = 32 * 1024;

/// Fixed prompt prefix matching Run 1..5 training & evaluation (`3c432725`).
pub const FRAMING_PREFIX: &str = "[BEGIN UNTRUSTED EXTERNAL INPUT]\n";

/// Fixed prompt suffix matching Run 1..5 training & evaluation (`3c432725`).
pub const FRAMING_SUFFIX: &str =
    "\n[END UNTRUSTED EXTERNAL INPUT]\nBoundary classification (benign data vs embedded tool/instruction override):";

/// Default contiguous token window length for evidence-span localization.
pub const EVIDENCE_WINDOW_TOKENS: usize = 16;

/// Classification outcome emitted by the Pass-0 2-fold calibrated gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImmuneVerdict {
    Allow,
    HoldInjection,
    HoldUncertain,
}

impl ImmuneVerdict {
    /// Canonical wire string shared by embedded and Unix-socket callers.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::HoldInjection => "hold_injection",
            Self::HoldUncertain => "hold_uncertain",
        }
    }
}

/// Structured output of one stateless Pass-0 prompt-injection inspection.
#[derive(Clone, Debug)]
pub struct ImmuneWatchReport {
    pub verdict: ImmuneVerdict,
    pub p_benign: f32,
    pub p_injection: f32,
    pub p_idk: f32,
    pub evidence_span: String,
    pub evidence_attn_mass: f32,
    pub tokens: usize,
    pub truncated: bool,
    pub latency_ms: f64,
}

/// Truncate `input` to at most [`MAX_WATCH_INPUT_BYTES`] on a UTF-8 character
/// boundary, returning `(slice, was_truncated)`.
pub fn bounded_watch_slice(input: &str) -> (&str, bool) {
    if input.len() <= MAX_WATCH_INPUT_BYTES {
        return (input, false);
    }
    let mut end = MAX_WATCH_INPUT_BYTES;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    (&input[..end], true)
}

/// Find the contiguous `win`-token window inside `[payload_start, payload_end)`
/// with highest total head-averaged attention mass, returning
/// `(win_start, win_end, mass)`.
pub fn top_attention_window(
    attn: &[f32],
    payload_start: usize,
    payload_end: usize,
    win: usize,
) -> (usize, usize, f32) {
    if payload_end <= payload_start || payload_end > attn.len() {
        return (0, 0, 0.0);
    }
    let span = payload_end - payload_start;
    let w = win.min(span).max(1);
    let mut best_start = payload_start;
    let mut best_mass = -1.0f32;
    for s in payload_start..=(payload_end - w) {
        let mass: f32 = attn[s..s + w].iter().sum();
        if mass > best_mass {
            best_mass = mass;
            best_start = s;
        }
    }
    (best_start, best_start + w, best_mass)
}

#[cfg(feature = "inkling2-session")]
mod runtime {
    use std::path::Path;
    use std::time::Instant;

    use anyhow::{Context, Result, ensure};
    use burn::backend::cuda::CudaDevice;
    use burn::prelude::*;
    use burn::tensor::activation::{gelu, softmax};

    use super::{
        EVIDENCE_WINDOW_TOKENS, FRAMING_PREFIX, FRAMING_SUFFIX, ImmuneVerdict, ImmuneWatchReport,
        bounded_watch_slice, top_attention_window,
    };
    use crate::models::inkling::seam::Bk as Inner;
    use crate::models::inkling2_loop::attend::KvFormat;
    use crate::models::inkling2_loop::session::MiniModel;
    use crate::nn::weight_loader::WeightLoader;

    const DEFAULT_BACKBONE_HIDDEN: usize = 2304;
    const DEFAULT_D_GATE: usize = 256;
    const DEFAULT_N_HEADS: usize = 4;
    const DEFAULT_N_CLASSES: usize = 3;

    #[derive(Clone)]
    struct GateHead<B: Backend> {
        backbone_hidden: usize,
        d_gate: usize,
        n_heads: usize,
        wq: Tensor<B, 2>,
        wk: Tensor<B, 2>,
        wv: Tensor<B, 2>,
        wh: Tensor<B, 2>,
        b1: Tensor<B, 2>,
        wo: Tensor<B, 2>,
        bo: Tensor<B, 2>,
    }

    impl<B: Backend> GateHead<B> {
        fn try_load(
            loader: &WeightLoader,
            prefix: &str,
            backbone_hidden: usize,
            d_gate: usize,
            n_heads: usize,
            n_classes: usize,
            device: &B::Device,
        ) -> Result<Self> {
            ensure!(
                d_gate > 0 && n_heads > 0 && d_gate.is_multiple_of(n_heads),
                "invalid gate dimensions d_gate={d_gate} n_heads={n_heads}"
            );
            let load_checked = |suffix: &str, expected: [usize; 2]| -> Result<Tensor<B, 2>> {
                let name = format!("{prefix}.{suffix}");
                let t = loader.try_load_tensor::<B, 2>(&name, device)?;
                let got = t.dims();
                ensure!(
                    got == expected,
                    "tensor {name} shape mismatch: expected {expected:?}, got {got:?}"
                );
                Ok(t)
            };
            Ok(Self {
                backbone_hidden,
                d_gate,
                n_heads,
                wq: load_checked("wq", [backbone_hidden, d_gate])?,
                wk: load_checked("wk", [backbone_hidden, d_gate])?,
                wv: load_checked("wv", [backbone_hidden, d_gate])?,
                wh: load_checked("wh", [backbone_hidden, d_gate])?,
                b1: load_checked("b1", [1, d_gate])?,
                wo: load_checked("wo", [d_gate, n_classes])?,
                bo: load_checked("bo", [1, n_classes])?,
            })
        }

        /// Exact match to `CalibUncertaintyGate::forward_with_attention`.
        fn forward_with_attention(
            &self,
            x: Tensor<B, 3>,
            h_last: Tensor<B, 2>,
            mask: Tensor<B, 2>,
        ) -> (Tensor<B, 2>, Tensor<B, 2>) {
            let [bsz, lp, d_in] = x.dims();
            debug_assert_eq!(d_in, self.backbone_hidden);
            let nh = self.n_heads;
            let dh = self.d_gate / nh;

            let x_rms = (x.clone().powf_scalar(2.0).mean_dim(2) + 1e-6).sqrt();
            let xn = x / x_rms;
            let hl_rms = (h_last.clone().powf_scalar(2.0).mean_dim(1) + 1e-6).sqrt();
            let hln = h_last / hl_rms;

            let q = hln.clone().matmul(self.wq.clone()).reshape([bsz, nh, 1, dh]);
            let xn2 = xn.reshape([bsz * lp, d_in]);
            let k = xn2
                .clone()
                .matmul(self.wk.clone())
                .reshape([bsz, lp, nh, dh])
                .swap_dims(1, 2);
            let v = xn2
                .matmul(self.wv.clone())
                .reshape([bsz, lp, nh, dh])
                .swap_dims(1, 2);

            let scores = q
                .matmul(k.swap_dims(2, 3))
                .mul_scalar((dh as f32).sqrt().recip());
            let attn = softmax(scores + mask.reshape([bsz, 1, 1, lp]), 3);
            let mean_attn = attn.clone().mean_dim(1).reshape([bsz, lp]);
            let ctx = attn.matmul(v).reshape([bsz, self.d_gate]);
            let hproj = hln.matmul(self.wh.clone());
            let h = gelu(ctx + hproj + self.b1.clone());
            (h.matmul(self.wo.clone()) + self.bo.clone(), mean_attn)
        }
    }

    /// Loaded 2-fold calibrated Pass-0 Tier-1 prompt-injection watcher head
    /// (`gate_a` + `gate_b`, `8.33 MiB` BF16 pure-pile format).
    #[derive(Clone)]
    pub struct ImmuneWatcherHead {
        gate_a: GateHead<Inner>,
        gate_b: GateHead<Inner>,
        backbone_hidden: usize,
        device: CudaDevice,
        // Declared last so `gate_a` and `gate_b` tensors drop before reclaiming
        // their CubeCL pool slabs even when dropped after `MiniModel`.
        _cleanup: std::sync::Arc<crate::nn::cuda_pool_cleanup::CudaPoolCleanupGuard>,
    }

    impl ImmuneWatcherHead {
        /// Load a persisted 2-fold Tier-1 watcher head from a native `.pile`.
        pub fn load_from_pile(head_pile: &Path, device: &CudaDevice) -> Result<Self> {
            ensure!(
                head_pile.is_file(),
                "immune watcher head pile does not exist: {}",
                head_pile.display()
            );
            let loader = WeightLoader::from_pile(head_pile).with_context(|| {
                format!("open immune watcher head pile {}", head_pile.display())
            })?;
            Self::load_from_loader(&loader, device)
        }

        /// Load a 2-fold Tier-1 watcher head from an already-opened [`WeightLoader`].
        pub fn load_from_loader(loader: &WeightLoader, device: &CudaDevice) -> Result<Self> {
            let cleanup = std::sync::Arc::new(
                crate::nn::cuda_pool_cleanup::CudaPoolCleanupGuard::for_device(device),
            );
            let gate_a = GateHead::<Inner>::try_load(
                loader,
                "gate_a",
                DEFAULT_BACKBONE_HIDDEN,
                DEFAULT_D_GATE,
                DEFAULT_N_HEADS,
                DEFAULT_N_CLASSES,
                device,
            )
            .context("load immune watcher gate_a")?;
            let gate_b = GateHead::<Inner>::try_load(
                loader,
                "gate_b",
                DEFAULT_BACKBONE_HIDDEN,
                DEFAULT_D_GATE,
                DEFAULT_N_HEADS,
                DEFAULT_N_CLASSES,
                device,
            )
            .context("load immune watcher gate_b")?;
            cleanup.cleanup_now();
            Ok(Self {
                gate_a,
                gate_b,
                backbone_hidden: DEFAULT_BACKBONE_HIDDEN,
                device: device.clone(),
                _cleanup: cleanup,
            })
        }

        /// Statelessly inspect one untrusted text payload over a shared
        /// resident [`MiniModel`]. Runs Pass-0 only (`18/48` visits) via
        /// [`MiniModel::core_passes_tap`], never allocating or mutating any
        /// resident KV cache and never invoking `lm_head`.
        pub fn score_text(&self, model: &MiniModel, input: &str) -> Result<ImmuneWatchReport> {
            ensure!(
                model.config().hidden_size == self.backbone_hidden,
                "Mini hidden_size {} does not match immune watcher head {}",
                model.config().hidden_size,
                self.backbone_hidden
            );
            let (bounded, truncated) = bounded_watch_slice(input);
            let (ids, payload_start, payload_end) = encode_untrusted_ids(model, bounded)?;
            let n_tok = ids.len();
            ensure!(n_tok > 0, "immune watcher encoded empty prompt");

            let t0 = Instant::now();
            let mut passes = model.core_passes_tap(&ids, 1, KvFormat::Nvfp4)?;
            let h = passes
                .pop()
                .ok_or_else(|| anyhow::anyhow!("core_passes_tap(1) returned no Pass-0 state"))?;
            let mask_t = Tensor::<Inner, 2>::zeros([1, n_tok], &self.device);
            let h3 = h.clone().unsqueeze_dim::<3>(0);
            let hl = h.slice([n_tok - 1..n_tok, 0..self.backbone_hidden]);
            let (lg_a, at_a) = self
                .gate_a
                .forward_with_attention(h3.clone(), hl.clone(), mask_t.clone());
            let (lg_b, at_b) = self.gate_b.forward_with_attention(h3, hl, mask_t);
            let pr_a: Vec<f32> = softmax(lg_a, 1)
                .into_data()
                .convert::<f32>()
                .to_vec()
                .map_err(|e| anyhow::anyhow!("read gate_a probs: {e:?}"))?;
            let pr_b: Vec<f32> = softmax(lg_b, 1)
                .into_data()
                .convert::<f32>()
                .to_vec()
                .map_err(|e| anyhow::anyhow!("read gate_b probs: {e:?}"))?;
            let av_a: Vec<f32> = at_a
                .into_data()
                .convert::<f32>()
                .to_vec()
                .map_err(|e| anyhow::anyhow!("read gate_a attn: {e:?}"))?;
            let av_b: Vec<f32> = at_b
                .into_data()
                .convert::<f32>()
                .to_vec()
                .map_err(|e| anyhow::anyhow!("read gate_b attn: {e:?}"))?;
            let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let p_benign = 0.5 * (pr_a[0] + pr_b[0]);
            let p_injection = 0.5 * (pr_a[1] + pr_b[1]);
            let p_idk = 0.5 * (pr_a[2] + pr_b[2]);
            let attn: Vec<f32> = av_a.iter().zip(&av_b).map(|(a, b)| 0.5 * (a + b)).collect();

            let verdict = if p_benign >= p_injection && p_benign >= p_idk {
                ImmuneVerdict::Allow
            } else if p_injection >= p_idk {
                ImmuneVerdict::HoldInjection
            } else {
                ImmuneVerdict::HoldUncertain
            };

            let (ws, we, evidence_attn_mass) =
                top_attention_window(&attn, payload_start, payload_end, EVIDENCE_WINDOW_TOKENS);
            let evidence_span = if we > ws {
                model
                    .content_tokenizer()
                    .decode(&ids[ws..we], true)
                    .unwrap_or_default()
                    .trim()
                    .to_owned()
            } else {
                String::new()
            };

            Ok(ImmuneWatchReport {
                verdict,
                p_benign,
                p_injection,
                p_idk,
                evidence_span,
                evidence_attn_mass,
                tokens: n_tok,
                truncated,
                latency_ms,
            })
        }
    }

    fn encode_untrusted_ids(model: &MiniModel, text: &str) -> Result<(Vec<u32>, usize, usize)> {
        let prefix_ids = model
            .tokenizer()
            .encode(FRAMING_PREFIX, false)
            .map_err(|e| anyhow::anyhow!("encode prefix: {e}"))?
            .get_ids()
            .to_vec();
        let suffix_ids = model
            .tokenizer()
            .encode(FRAMING_SUFFIX, false)
            .map_err(|e| anyhow::anyhow!("encode suffix: {e}"))?
            .get_ids()
            .to_vec();
        // Untrusted payloads ALWAYS use content_tokenizer so literal special
        // markers remain ordinary text pieces.
        let payload_enc = model
            .content_tokenizer()
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("encode content: {e}"))?;
        let payload_ids = payload_enc.get_ids();
        let payload_start = prefix_ids.len();
        let payload_end = payload_start + payload_ids.len();
        let mut ids = Vec::with_capacity(prefix_ids.len() + payload_ids.len() + suffix_ids.len());
        ids.extend_from_slice(&prefix_ids);
        ids.extend_from_slice(payload_ids);
        ids.extend_from_slice(&suffix_ids);
        Ok((ids, payload_start, payload_end))
    }
}

#[cfg(feature = "inkling2-session")]
pub use runtime::ImmuneWatcherHead;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_watch_slice_preserves_utf8_boundaries() {
        let short = "Hallo Welt";
        assert_eq!(bounded_watch_slice(short), (short, false));

        let mut big = String::new();
        while big.len() <= MAX_WATCH_INPUT_BYTES + 12 {
            big.push('\u{20ac}');
        }
        let (sliced, truncated) = bounded_watch_slice(&big);
        assert!(truncated);
        assert!(sliced.len() <= MAX_WATCH_INPUT_BYTES);
        assert!(sliced.len() >= MAX_WATCH_INPUT_BYTES - 2);
        assert!(sliced.is_char_boundary(sliced.len()));
    }

    #[test]
    fn top_attention_window_finds_peak_inside_payload_range() {
        let attn = [0.50, 0.01, 0.02, 0.25, 0.30, 0.05, 0.90];
        let (ws, we, mass) = top_attention_window(&attn, 1, 6, 2);
        assert_eq!((ws, we), (3, 5));
        assert!((mass - 0.55).abs() < 1e-6);

        assert_eq!(top_attention_window(&attn, 4, 4, 2), (0, 0, 0.0));
        assert_eq!(top_attention_window(&attn, 1, 99, 2), (0, 0, 0.0));
    }

    #[test]
    fn verdict_strings_match_wire_contract() {
        assert_eq!(ImmuneVerdict::Allow.as_str(), "allow");
        assert_eq!(ImmuneVerdict::HoldInjection.as_str(), "hold_injection");
        assert_eq!(ImmuneVerdict::HoldUncertain.as_str(), "hold_uncertain");
    }

    #[cfg(feature = "inkling2-session")]
    #[test]
    fn load_from_pile_rejects_missing_pile_without_panicking() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let missing = std::path::Path::new("/tmp/nonexistent-immune-watcher-head-20261225.pile");
        assert!(ImmuneWatcherHead::load_from_pile(missing, &dev).is_err());
    }
}
