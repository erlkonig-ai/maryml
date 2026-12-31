//! Tier-1 local GPU prompt-injection watcher over frozen Mistral 5 Nano early
//! layers (Compass `d15ea9d2`).
//!
//! Strictly non-sampling and zero-Burn:
//! - Reuses [`super::DeviceModel::tap_prefix_layer_bf16_handle`] on the
//!   already-resident Nano weights (default physical slot `21`: 15/44 physical
//!   layers, 8 MoE banks, 3rd Sparse Attention; zero `lm_head`, zero resident
//!   KV cache or session slots, zero sampled tokens).
//! - Untrusted text is always tokenized strictly via
//!   [`crate::tiktoken::Tiktoken::encode_ordinary`] so literal special-token
//!   spellings like `[/INST]` or `[TOOL_CALLS]` stay ordinary pieces.
//! - Runs all 8 `[3072 -> 256]` gate projections (`gate_a` + `gate_b`) on GB10
//!   Tensor Cores via Nano's own [`super::Matrix`] BF16 path, keeping the
//!   `[T, 3072]` activation tensor strictly on GPU (zero host round-trip).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use half::bf16;
use crate::nn::weight_loader::WeightLoader;

use super::{DeviceModel, Handle, Matrix, PrefixSegment, ProjOut, slots};
use crate::leaf::Elem;
use crate::models::inkling2_loop::immune_watcher::{
    EVIDENCE_WINDOW_TOKENS, FRAMING_PREFIX, FRAMING_SUFFIX, ImmuneVerdict, ImmuneWatchReport,
    bounded_watch_slice, top_attention_window,
};

/// Default Mistral 5 Nano physical tap slot for Tier-1 immune watching:
/// slot `21` (15/44 physical layers, 8 MoE banks, 3rd Sparse Attention — the
/// measured OOD instruction-vs-data phase-transition depth).
pub const DEFAULT_NANO_WATCH_SLOT: usize = 21;

/// Optional 1-element scalar tensor recording the exact physical Nano slot
/// a persisted Tier-1 watcher head pile was trained on. When present in a pile,
/// [`NanoImmuneWatcherHead::load_from_pile`] enforces an exact match against
/// the requested `tap_slot` so a head trained for one depth cannot silently
/// score another depth's 3072-wide residual stream.
pub const NANO_WATCHER_TAP_SLOT_TENSOR: &str = "meta.tap_slot";

/// Mistral 5 Nano backbone hidden width.
pub const NANO_BACKBONE_HIDDEN: usize = 3072;

const DEFAULT_D_GATE: usize = 256;
const DEFAULT_N_HEADS: usize = 4;
const DEFAULT_N_CLASSES: usize = 3;

struct NanoGateHead {
    d_gate: usize,
    n_heads: usize,
    wq: Matrix,
    wk: Matrix,
    wv: Matrix,
    wh: Matrix,
    b1: Vec<f32>,
    wo: Vec<f32>,
    bo: Vec<f32>,
}

fn transpose_bf16_row_major(raw: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * cols * 2];
    for r in 0..rows {
        for c in 0..cols {
            let src_off = (r * cols + c) * 2;
            let dst_off = (c * rows + r) * 2;
            out[dst_off] = raw[src_off];
            out[dst_off + 1] = raw[src_off + 1];
        }
    }
    out
}

fn leaf_to_f32_vec(leaf: &crate::leaf::Leaf) -> Result<Vec<f32>> {
    match leaf.elem() {
        Elem::Bf16 => Ok(leaf
            .payload()
            .chunks_exact(2)
            .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect()),
        Elem::F32 => Ok(leaf
            .payload()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()),
        other => anyhow::bail!("unsupported immune watcher gate tensor elem {other:?}"),
    }
}

fn leaf_to_bf16_bytes(leaf: &crate::leaf::Leaf) -> Result<Vec<u8>> {
    match leaf.elem() {
        Elem::Bf16 => Ok(leaf.payload().to_vec()),
        Elem::F32 => Ok(leaf
            .payload()
            .chunks_exact(4)
            .flat_map(|b| {
                let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                bf16::from_f32(v).to_le_bytes()
            })
            .collect()),
        other => anyhow::bail!("unsupported immune watcher gate tensor elem {other:?}"),
    }
}

fn gelu_exact(x: f32) -> f32 {
    // Abramowitz-Stegun / erf approximation accurate to < 1.5e-7, matching Burn's
    // exact GELU `0.5 * x * (1 + erf(x / sqrt(2)))`.
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0f32 } else { 1.0f32 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let erf = sign * (1.0 - poly * (-a * a).exp());
    0.5 * x * (1.0 + erf)
}

fn read_f32_handle(g: &super::Gpu, h: Handle, expected: usize) -> Result<Vec<f32>> {
    let raw = g
        .0
        .read_one(h)
        .map_err(|e| anyhow::anyhow!("read gate projection: {e:?}"))?;
    ensure!(
        raw.len() == expected * 4,
        "unexpected f32 projection length: got {} bytes, expected {}",
        raw.len(),
        expected * 4
    );
    Ok(raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

impl NanoGateHead {
    fn load(loader: &WeightLoader, model: &DeviceModel, prefix: &str) -> Result<Self> {
        let load_leaf = |suffix: &str, expected: &[u64]| -> Result<&crate::leaf::Leaf> {
            let name = format!("{prefix}.{suffix}");
            let leaf = loader
                .leaf(&name)
                .with_context(|| format!("missing immune watcher tensor {name}"))?;
            ensure!(
                leaf.dims() == expected,
                "tensor {name} shape mismatch: expected {expected:?}, got {:?}",
                leaf.dims()
            );
            Ok(leaf)
        };
        let upload_mat = |suffix: &str| -> Result<Matrix> {
            let leaf = load_leaf(suffix, &[NANO_BACKBONE_HIDDEN as u64, DEFAULT_D_GATE as u64])?;
            let raw_bf16 = leaf_to_bf16_bytes(leaf)?;
            let transposed =
                transpose_bf16_row_major(&raw_bf16, NANO_BACKBONE_HIDDEN, DEFAULT_D_GATE);
            Ok(Matrix {
                w: model.g.upload(&transposed),
                s: None,
                n: DEFAULT_D_GATE,
                k: NANO_BACKBONE_HIDDEN,
            })
        };
        let wq = upload_mat("wq")?;
        let wk = upload_mat("wk")?;
        let wv = upload_mat("wv")?;
        let wh = upload_mat("wh")?;
        let b1 = leaf_to_f32_vec(load_leaf("b1", &[1, DEFAULT_D_GATE as u64])?)?;
        let wo = leaf_to_f32_vec(load_leaf(
            "wo",
            &[DEFAULT_D_GATE as u64, DEFAULT_N_CLASSES as u64],
        )?)?;
        let bo = leaf_to_f32_vec(load_leaf("bo", &[1, DEFAULT_N_CLASSES as u64])?)?;
        Ok(Self {
            d_gate: DEFAULT_D_GATE,
            n_heads: DEFAULT_N_HEADS,
            wq,
            wk,
            wv,
            wh,
            b1,
            wo,
            bo,
        })
    }

    fn score_gpu(
        &self,
        model: &DeviceModel,
        xn: &Handle,
        hln: &Handle,
        n_tok: usize,
    ) -> Result<([f32; 3], Vec<f32>)> {
        let g = &model.g;
        let q_h = self.wq.apply_rows_out(g, hln, 1, ProjOut::F32);
        let hproj_h = self.wh.apply_rows_out(g, hln, 1, ProjOut::F32);
        let k_h = self.wk.apply_rows_out(g, xn, n_tok, ProjOut::F32);
        let v_h = self.wv.apply_rows_out(g, xn, n_tok, ProjOut::F32);

        let q = read_f32_handle(g, q_h, self.d_gate)?;
        let hproj = read_f32_handle(g, hproj_h, self.d_gate)?;
        let k = read_f32_handle(g, k_h, n_tok * self.d_gate)?;
        let v = read_f32_handle(g, v_h, n_tok * self.d_gate)?;

        let nh = self.n_heads;
        let dh = self.d_gate / nh;
        let scale = (dh as f32).sqrt().recip();

        let mut mean_attn = vec![0.0f32; n_tok];
        let mut ctx = vec![0.0f32; self.d_gate];
        let mut logits_head = vec![0.0f32; n_tok];

        for head in 0..nh {
            let h_off = head * dh;
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..n_tok {
                let k_base = t * self.d_gate + h_off;
                let mut dot = 0.0f32;
                for d in 0..dh {
                    dot += q[h_off + d] * k[k_base + d];
                }
                let s = dot * scale;
                logits_head[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for t in 0..n_tok {
                let e = (logits_head[t] - max_s).exp();
                logits_head[t] = e;
                sum_exp += e;
            }
            let inv_sum = sum_exp.recip();
            for t in 0..n_tok {
                let a = logits_head[t] * inv_sum;
                mean_attn[t] += a / (nh as f32);
                let v_base = t * self.d_gate + h_off;
                for d in 0..dh {
                    ctx[h_off + d] += a * v[v_base + d];
                }
            }
        }

        let mut hidden = vec![0.0f32; self.d_gate];
        for d in 0..self.d_gate {
            hidden[d] = gelu_exact(ctx[d] + hproj[d] + self.b1[d]);
        }

        let mut out_logits = [self.bo[0], self.bo[1], self.bo[2]];
        for d in 0..self.d_gate {
            let hd = hidden[d];
            let base = d * DEFAULT_N_CLASSES;
            out_logits[0] += hd * self.wo[base];
            out_logits[1] += hd * self.wo[base + 1];
            out_logits[2] += hd * self.wo[base + 2];
        }
        let max_l = out_logits[0].max(out_logits[1]).max(out_logits[2]);
        let e0 = (out_logits[0] - max_l).exp();
        let e1 = (out_logits[1] - max_l).exp();
        let e2 = (out_logits[2] - max_l).exp();
        let s = e0 + e1 + e2;
        Ok(([e0 / s, e1 / s, e2 / s], mean_attn))
    }
}

/// Borrowed Pixtral BF16 patch-major image input (`[py, px, c, dy, dx]`) for
/// [`NanoImmuneWatcherHead::watch_multimodal`].
///
/// `ordinal` carries the original 1-based image index emitted by the tool (so
/// evidence spans stay aligned with fallback omission messages even when an
/// earlier image was cap-omitted or failed decoding; `0` falls back to slice
/// position `idx + 1`).
#[derive(Clone, Copy, Debug)]
pub struct WatchImageRef<'a> {
    pub ordinal: usize,
    pub patches: &'a [u16],
    pub patch_width: usize,
    pub patch_height: usize,
}

fn validated_image_token_count(img: &WatchImageRef<'_>) -> Result<usize> {
    ensure!(
        (2..=110).contains(&img.patch_width)
            && (2..=110).contains(&img.patch_height)
            && img.patch_width % 2 == 0
            && img.patch_height % 2 == 0
            && img.patches.len() == img.patch_width * img.patch_height * 588,
        "invalid Nano immune watcher image patches: {}x{}, {} values",
        img.patch_width,
        img.patch_height,
        img.patches.len()
    );
    let cols = img.patch_width / 2;
    let rows = img.patch_height / 2;
    Ok(rows * (cols + 1))
}

fn build_watch_image_spans(
    start_pos: usize,
    images: &[WatchImageRef<'_>],
) -> Result<(Vec<(usize, usize, usize, usize, usize)>, usize)> {
    let mut spans = Vec::with_capacity(images.len());
    let mut cursor = start_pos;
    for (idx, img) in images.iter().enumerate() {
        let img_tokens = validated_image_token_count(img)?;
        let start = cursor;
        cursor = cursor
            .checked_add(img_tokens)
            .context("multimodal immune watcher token count overflow")?;
        let ord = if img.ordinal > 0 { img.ordinal } else { idx + 1 };
        spans.push((
            start,
            cursor,
            ord,
            img.patch_width * 14,
            img.patch_height * 14,
        ));
    }
    Ok((spans, cursor))
}

fn format_multimodal_evidence_span(
    ws: usize,
    we: usize,
    image_spans: &[(usize, usize, usize, usize, usize)],
    text_range: Option<(usize, usize)>,
    text_ids: &[u32],
    decode: impl FnOnce(&[u32]) -> String,
) -> String {
    if we <= ws {
        return String::new();
    }
    let mut parts: Vec<String> = Vec::new();
    for &(s, e, idx, px_w, px_h) in image_spans {
        if ws < e && we > s {
            parts.push(format!("[image #{idx} ({px_w}x{px_h})]"));
        }
    }
    if let Some((ts, te)) = text_range {
        let ov_s = ws.max(ts);
        let ov_e = we.min(te);
        if ov_e > ov_s {
            let decoded = decode(&text_ids[(ov_s - ts)..(ov_e - ts)]);
            if !decoded.is_empty() {
                parts.push(decoded);
            }
        }
    }
    parts.join(" ")
}

/// Loaded 2-fold calibrated Mistral 5 Nano early-layer Tier-1 prompt-injection
/// watcher head (`gate_a` + `gate_b`, `~10.57 MiB` BF16 pure-pile format).
pub struct NanoImmuneWatcherHead {
    gate_a: NanoGateHead,
    gate_b: NanoGateHead,
    ones_3072: Handle,
    tap_slot: usize,
    model_id: Arc<()>,
}


fn check_pile_tap_slot(loader: &WeightLoader, requested_slot: usize, head_pile: &Path) -> Result<()> {
    if !loader.has_weight(NANO_WATCHER_TAP_SLOT_TENSOR) {
        return Ok(());
    }
    let (vals, shape) = loader.load_f32(NANO_WATCHER_TAP_SLOT_TENSOR);
    ensure!(
        vals.len() == 1
            && shape.as_slice() == [1]
            && vals[0].is_finite()
            && vals[0] >= 0.0
            && vals[0] <= 65535.0,
        "malformed {NANO_WATCHER_TAP_SLOT_TENSOR} tensor in {} (shape={shape:?})",
        head_pile.display()
    );
    let trained_slot = vals[0].round() as usize;
    ensure!(
        (vals[0] - trained_slot as f32).abs() < 1e-3,
        "non-integer {NANO_WATCHER_TAP_SLOT_TENSOR} value {} in {}",
        vals[0],
        head_pile.display()
    );
    ensure!(
        trained_slot == requested_slot,
        "Nano immune watcher head pile {} was trained for tap_slot {trained_slot}, refusing mismatched tap_slot {requested_slot}",
        head_pile.display()
    );
    Ok(())
}

impl NanoImmuneWatcherHead {
    /// Physical Nano slot tapped by this watcher head (default `21`).
    pub fn tap_slot(&self) -> usize {
        self.tap_slot
    }

    /// Load a persisted 2-fold Tier-1 watcher head from a native `.pile` onto
    /// `model`'s CUDA stream without opening a second backbone copy.
    pub fn load_from_pile(head_pile: &Path, tap_slot: usize, model: &DeviceModel) -> Result<Self> {
        ensure!(
            head_pile.is_file(),
            "Nano immune watcher head pile does not exist: {}",
            head_pile.display()
        );
        ensure!(
            slots().any(|(i, _, _)| i == tap_slot),
            "invalid Nano immune watcher tap_slot {tap_slot}"
        );
        if let Some(ms) = model.max_loaded_slot() {
            ensure!(
                tap_slot <= ms,
                "tap_slot {tap_slot} exceeds model max_loaded_slot {ms}"
            );
        }

        let loader = WeightLoader::from_pile(head_pile).with_context(|| {
            format!(
                "load Nano immune watcher head pile {}",
                head_pile.display()
            )
        })?;
        check_pile_tap_slot(&loader, tap_slot, head_pile)?;
        let gate_a = NanoGateHead::load(&loader, model, "gate_a")?;
        let gate_b = NanoGateHead::load(&loader, model, "gate_b")?;
        let ones_bytes: Vec<u8> =
            std::iter::repeat_n(bf16::from_f32(1.0).to_le_bytes(), NANO_BACKBONE_HIDDEN)
                .flatten()
                .collect();
        let ones_3072 = model.g.upload(&ones_bytes);

        Ok(Self {
            gate_a,
            gate_b,
            ones_3072,
            tap_slot,
            model_id: Arc::clone(&model.instance_id),
        })
    }

    /// Score untrusted text statelessly over `model`'s frozen early layers
    /// (`0..=self.tap_slot`): zero sampling, zero resident KV/session state.
    pub fn watch_text(
        &self,
        model: &DeviceModel,
        untrusted_text: &str,
    ) -> Result<ImmuneWatchReport> {
        self.watch_multimodal(model, untrusted_text, &[])
    }

    /// Score untrusted text and/or Pixtral images statelessly in a single
    /// early-layer forward pass (`0..=self.tap_slot`, zero sampling, zero
    /// resident KV/session state).
    ///
    /// When both images and text are supplied, segments are ordered
    /// `FRAMING_PREFIX` -> `images...` -> `"\n"` -> `bounded_text` ->
    /// `FRAMING_SUFFIX` (`img -> txt`, which weakly dominated `txt -> img` at
    /// hold level across all six calibrated Nano heads on the 12-triplet stress
    /// study; see Knowledge `3a5277ca`). When `images` is empty, executes the
    /// exact same single-token-segment sequence as [`Self::watch_text`].
    pub fn watch_multimodal(
        &self,
        model: &DeviceModel,
        untrusted_text: &str,
        images: &[WatchImageRef<'_>],
    ) -> Result<ImmuneWatchReport> {
        ensure!(
            Arc::ptr_eq(&self.model_id, &model.instance_id),
            "NanoImmuneWatcherHead belongs to a different DeviceModel instance"
        );
        let t0 = Instant::now();
        let (bounded, truncated) = bounded_watch_slice(untrusted_text);
        let prefix_ids = model.tokenizer.encode_ordinary(FRAMING_PREFIX);
        let payload_ids = if bounded.is_empty() {
            Vec::new()
        } else {
            model.tokenizer.encode_ordinary(bounded)
        };
        let suffix_ids = model.tokenizer.encode_ordinary(FRAMING_SUFFIX);

        let payload_start = prefix_ids.len();
        let mut image_spans: Vec<(usize, usize, usize, usize, usize)> =
            Vec::with_capacity(images.len());
        let text_range: Option<(usize, usize)>;
        let payload_end: usize;
        let n_tok: usize;

        let x_gpu = if images.is_empty() {
            let mut ids =
                Vec::with_capacity(prefix_ids.len() + payload_ids.len() + suffix_ids.len());
            ids.extend_from_slice(&prefix_ids);
            ids.extend_from_slice(&payload_ids);
            ids.extend_from_slice(&suffix_ids);
            payload_end = payload_start + payload_ids.len();
            text_range = if payload_ids.is_empty() {
                None
            } else {
                Some((payload_start, payload_end))
            };
            n_tok = ids.len();
            ensure!(n_tok > 0, "empty immune watcher input");
            model.tap_prefix_layer_bf16_handle(&ids, self.tap_slot)?
        } else {
            ensure!(
                model.has_vision(),
                "Nano DeviceModel ({:?}) does not hold Pixtral vision weights for multimodal immune watching",
                model.loaded_scope
            );
            let sep_ids = if !payload_ids.is_empty() {
                model.tokenizer.encode_ordinary("\n")
            } else {
                Vec::new()
            };
            let mut segments: Vec<PrefixSegment<'_>> =
                Vec::with_capacity(images.len() + 4);
            segments.push(PrefixSegment::Tokens(&prefix_ids));
            let (built_spans, mut cursor) = build_watch_image_spans(prefix_ids.len(), images)?;
            image_spans = built_spans;
            for img in images {
                segments.push(PrefixSegment::Image {
                    patches: img.patches,
                    patch_width: img.patch_width,
                    patch_height: img.patch_height,
                });
            }
            if !sep_ids.is_empty() {
                segments.push(PrefixSegment::Tokens(&sep_ids));
                cursor = cursor
                    .checked_add(sep_ids.len())
                    .context("multimodal immune watcher token count overflow")?;
            }
            if !payload_ids.is_empty() {
                let t_start = cursor;
                cursor = cursor
                    .checked_add(payload_ids.len())
                    .context("multimodal immune watcher token count overflow")?;
                text_range = Some((t_start, cursor));
                segments.push(PrefixSegment::Tokens(&payload_ids));
            } else {
                text_range = None;
            }
            payload_end = cursor;
            segments.push(PrefixSegment::Tokens(&suffix_ids));
            cursor = cursor
                .checked_add(suffix_ids.len())
                .context("multimodal immune watcher token count overflow")?;
            n_tok = cursor;
            ensure!(
                n_tok > 0 && n_tok <= super::CONTEXT,
                "multimodal immune watcher token count {n_tok} out of range 1..={}",
                super::CONTEXT
            );
            model.tap_prefix_segments_bf16_handle(&segments, self.tap_slot)?
        };

        let xn = model
            .g
            .norm(&x_gpu, &self.ones_3072, None, NANO_BACKBONE_HIDDEN, 1, n_tok);
        let hln = model.g.buf(NANO_BACKBONE_HIDDEN * 2);
        model.g.copy_bytes_range(
            &xn,
            (n_tok - 1) * NANO_BACKBONE_HIDDEN * 2,
            &hln,
            0,
            NANO_BACKBONE_HIDDEN * 2,
        );

        let (pr_a, av_a) = self.gate_a.score_gpu(model, &xn, &hln, n_tok)?;
        let (pr_b, av_b) = self.gate_b.score_gpu(model, &xn, &hln, n_tok)?;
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

        let (ws, we, mass) =
            top_attention_window(&attn, payload_start, payload_end, EVIDENCE_WINDOW_TOKENS);
        let evidence_span = format_multimodal_evidence_span(
            ws,
            we,
            &image_spans,
            text_range,
            &payload_ids,
            |slice| model.tokenizer.decode(slice),
        );

        Ok(ImmuneWatchReport {
            verdict,
            p_benign,
            p_injection,
            p_idk,
            evidence_span,
            evidence_attn_mass: mass,
            tokens: n_tok,
            truncated,
            latency_ms,
        })
    }
}

#[cfg(all(test, feature = "smolvla"))]
mod tap_slot_meta_tests {
    use super::*;
    use crate::models::smolvla::graft::persist_bf16_tensors_to_pile;
    use ed25519_dalek::SigningKey;

    #[test]
    fn check_pile_tap_slot_enforces_exact_match_and_allows_legacy_piles() {
        let dir = std::env::temp_dir().join(format!(
            "mary-nano-iw-tapslot-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let key = SigningKey::from_bytes(&[0x42u8; 32]);

        // 1. Stamped pile (slot 30): accepts 30, rejects 21 and 39
        let p_stamped = dir.join("stamped.pile");
        let _ = std::fs::remove_file(&p_stamped);
        let t = vec![(
            NANO_WATCHER_TAP_SLOT_TENSOR.to_owned(),
            vec![30.0f32],
            vec![1usize],
        )];
        persist_bf16_tensors_to_pile(&t, &p_stamped, &key, "test/stamped", "stamped.pile").unwrap();
        let l_stamped = WeightLoader::from_pile(&p_stamped).unwrap();
        assert!(check_pile_tap_slot(&l_stamped, 30, &p_stamped).is_ok());
        assert!(check_pile_tap_slot(&l_stamped, 21, &p_stamped).is_err());
        assert!(check_pile_tap_slot(&l_stamped, 39, &p_stamped).is_err());

        // 2. Legacy pile (no meta.tap_slot): stays backward-compatible
        let p_legacy = dir.join("legacy.pile");
        let _ = std::fs::remove_file(&p_legacy);
        let t2 = vec![("dummy.weight".to_owned(), vec![1.0f32], vec![1usize])];
        persist_bf16_tensors_to_pile(&t2, &p_legacy, &key, "test/legacy", "legacy.pile").unwrap();
        let l_legacy = WeightLoader::from_pile(&p_legacy).unwrap();
        assert!(check_pile_tap_slot(&l_legacy, 21, &p_legacy).is_ok());

        // 3. Fractional meta.tap_slot (30.5): rejected as malformed
        let p_bad = dir.join("bad.pile");
        let _ = std::fs::remove_file(&p_bad);
        let t3 = vec![(
            NANO_WATCHER_TAP_SLOT_TENSOR.to_owned(),
            vec![30.5f32],
            vec![1usize],
        )];
        persist_bf16_tensors_to_pile(&t3, &p_bad, &key, "test/bad", "bad.pile").unwrap();
        let l_bad = WeightLoader::from_pile(&p_bad).unwrap();
        assert!(check_pile_tap_slot(&l_bad, 30, &p_bad).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod multimodal_unit_tests {
    use super::*;

    #[test]
    fn validated_image_token_count_matches_pixtral_grid_and_rejects_bad_dims() {
        let patches = vec![0u16; 44 * 26 * 588];
        let good = WatchImageRef {
            ordinal: 1,
            patches: &patches,
            patch_width: 44,
            patch_height: 26,
        };
        assert_eq!(validated_image_token_count(&good).unwrap(), 13 * (22 + 1));

        let odd = WatchImageRef {
            ordinal: 1,
            patches: &vec![0u16; 3 * 2 * 588],
            patch_width: 3,
            patch_height: 2,
        };
        assert!(validated_image_token_count(&odd).is_err());

        let short = WatchImageRef {
            ordinal: 1,
            patches: &patches[..100],
            patch_width: 44,
            patch_height: 26,
        };
        assert!(validated_image_token_count(&short).is_err());
    }

    #[test]
    fn format_multimodal_evidence_span_covers_text_image_and_boundary() {
        let ids = [10u32, 20, 30, 40];
        let s = format_multimodal_evidence_span(
            5,
            8,
            &[],
            Some((4, 8)),
            &ids,
            |sl| format!("toks:{sl:?}"),
        );
        assert_eq!(s, "toks:[20, 30, 40]");

        let img_spans = [(4, 303, 1, 616, 364)];
        let s = format_multimodal_evidence_span(
            50,
            62,
            &img_spans,
            None,
            &[],
            |_| unreachable!(),
        );
        assert_eq!(s, "[image #1 (616x364)]");

        let s = format_multimodal_evidence_span(
            298,
            307,
            &img_spans,
            Some((304, 308)),
            &ids,
            |sl| format!("toks:{sl:?}"),
        );
        assert_eq!(s, "[image #1 (616x364)] toks:[10, 20, 30]");

        // Real WatchImageRef -> build_watch_image_spans -> format path with
        // nonconsecutive original ordinal #3 (e.g. [oversize #1, corrupt #2, valid #3]).
        let patches = vec![0u16; 44 * 26 * 588];
        let refs = [WatchImageRef {
            ordinal: 3,
            patches: &patches,
            patch_width: 44,
            patch_height: 26,
        }];
        let (built_spans, end_pos) = build_watch_image_spans(4, &refs).unwrap();
        assert_eq!(end_pos, 4 + 13 * 23);
        let s3 = format_multimodal_evidence_span(
            50,
            62,
            &built_spans,
            None,
            &[],
            |_| unreachable!(),
        );
        assert_eq!(s3, "[image #3 (616x364)]");
    }
}
