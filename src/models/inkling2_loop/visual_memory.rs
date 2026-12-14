//! Zero-shot NVFP4 visual memory impressions for Inkling 2 Mini.
//!
//! Because Mini's ViT bakes 2D axial RoPE and `32x32` position embeddings into
//! every projected visual token, and its global decoder layers (`L5, L11, L17,
//! L23`) use content-addressed attention with relative bias and sinks (no
//! decoder RoPE), compact `NVFP4` subsets of projected tokens (`1,296 B/tok`
//! at `hidden = 2304`: `1,152` E2M1 packed code bytes + `144` E4M3 scale bytes)
//! can be stored beside a memory and injected directly into a fresh wake via
//! [`super::chat::ImagePart`] and [`super::session::MiniSession::append_with_image_rows`]
//! without running the ViT again.
//!
//! Selection policy (grounded in Compass `11038dc0` / Wiki `b4d3d3cf`):
//! * `max_tokens` (default `16`, `20.25 KiB` at `hidden = 2304`, `0.14x` of a
//!   `144 KiB` desk JPEG) is a **ceiling**, never a padded repeat count. If an
//!   image's native grid `gh * gw <= max_tokens` (including `1x1`, `1x2`,
//!   `2x1`, `2x2`), all original rows are retained verbatim in raster order.
//! * **Cue-guided (`cue: Some(summary)`):** `gist_grid` (bounded by `(gh, gw)`,
//!   default `2x2` = `4` room-gist tokens) plus the top `max_tokens - k_gist`
//!   projected tokens ranked by mean attention mass across all 8 global visits
//!   (`AllVis`), emitted in raster order.
//! * **Wordless (`cue: None`):** ViT-only `spatial_pool` over an aspect-matched
//!   grid `(th, tw)` bounded by `th <= gh`, `tw <= gw`, `th * tw <= max_tokens`
//!   (e.g. `4x4` for `9x16`, `1x16` for `1x32`), with **zero decoder passes**
//!   (generic descriptive cues collapse onto attention sinks/borders).

use anyhow::{Result, ensure};

use super::chat::ImagePart;

/// Default maximum visual tokens per stored impression (`16 * 1,296 B = 20.25 KiB` for Mini).
pub const DEFAULT_MAX_TOKENS: usize = 16;

/// Default room-gist spatial-pool grid for cue-guided hybrid impressions (`2x2 = 4` tokens).
pub const DEFAULT_GIST_GRID: (usize, usize) = (2, 2);

/// Configuration for extracting a compact NVFP4 visual impression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImpressionConfig {
    /// Maximum number of visual tokens to emit (ceiling; smaller grids keep their native count).
    pub max_tokens: usize,
    /// Room-gist spatial-pool grid for cue-guided impressions (each axis bounded by the image grid).
    pub gist_grid: (usize, usize),
}

impl Default for ImpressionConfig {
    fn default() -> Self {
        Self {
            max_tokens: DEFAULT_MAX_TOKENS,
            gist_grid: DEFAULT_GIST_GRID,
        }
    }
}

impl ImpressionConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.max_tokens > 0, "ImpressionConfig::max_tokens must be > 0");
        ensure!(
            self.gist_grid.0 > 0 && self.gist_grid.1 > 0,
            "ImpressionConfig::gist_grid {:?} must have positive dimensions",
            self.gist_grid
        );
        Ok(())
    }
}

/// Bytes per NVFP4 visual token for a model with `hidden` width:
/// `hidden / 2` packed E2M1 nibbles + `hidden / 16` E4M3 block scales.
///
/// Matches [`crate::models::inkling::fp4quant::quantize_nvfp4`], which requires
/// `hidden > 0` and `hidden % 64 == 0` (`1,296` bytes/token for Mini's `2304`).
pub fn bytes_per_token(hidden: usize) -> Result<usize> {
    ensure!(
        hidden > 0 && hidden.is_multiple_of(64),
        "NVFP4 visual impression hidden width {hidden} must be a positive multiple of 64"
    );
    Ok(hidden / 2 + hidden / 16)
}

/// Number of NVFP4 visual tokens carried by a raw `[codes || scales]` payload of `byte_len` bytes.
pub fn token_count_for_bytes(byte_len: usize, hidden: usize) -> Result<usize> {
    let bpt = bytes_per_token(hidden)?;
    ensure!(byte_len > 0, "NVFP4 visual impression payload is empty");
    ensure!(
        byte_len.is_multiple_of(bpt),
        "NVFP4 visual impression byte length {byte_len} is not a multiple of {bpt} bytes/token (hidden={hidden})"
    );
    Ok(byte_len / bpt)
}

/// A compact, model-width-keyed NVFP4 visual impression.
///
/// The payload `bytes` is raw `[codes || scales]` with no framing header:
/// * `codes`: `tokens * (hidden / 2)` bytes of packed E2M1 nibbles (row-major),
/// * `scales`: `tokens * (hidden / 16)` bytes of E4M3 per-16-element scales (row-major).
///
/// The exact token count is recovered from `bytes.len()` and the owning model's
/// `hidden` width via [`VisualImpression::from_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisualImpression {
    pub tokens: usize,
    pub hidden: usize,
    pub bytes: Vec<u8>,
}

impl VisualImpression {
    /// Wrap and validate raw `[codes || scales]` NVFP4 bytes for a model of width `hidden`.
    pub fn from_bytes(bytes: Vec<u8>, hidden: usize) -> Result<Self> {
        let tokens = token_count_for_bytes(bytes.len(), hidden)?;
        Ok(Self {
            tokens,
            hidden,
            bytes,
        })
    }

    /// Raw `[codes || scales]` NVFP4 bytes suitable for storing as a `RawBytes` blob.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Slice of packed E2M1 code bytes (`tokens * hidden / 2`).
    pub fn codes(&self) -> &[u8] {
        let code_len = self.tokens * (self.hidden / 2);
        &self.bytes[..code_len]
    }

    /// Slice of E4M3 scale bytes (`tokens * hidden / 16`).
    pub fn scales(&self) -> &[u8] {
        let code_len = self.tokens * (self.hidden / 2);
        &self.bytes[code_len..]
    }

    /// Construct the [`ImagePart`] that renders exactly `self.tokens` Mini
    /// `<|unused_200054|>` placeholders, keyed by `origin` (e.g. the content
    /// hash of `self.as_bytes()`).
    pub fn image_part(&self, origin: [u8; 32]) -> Result<ImagePart> {
        ImagePart::new(origin, (1, self.tokens))
    }
}

/// Choose a pooled output grid `(th, tw)` with `1 <= th <= gh`, `1 <= tw <= gw`,
/// and `th * tw <= max_tokens`, maximizing token utilization `th * tw` first and
/// closest log-aspect ratio to `gh / gw` second.
///
/// Never upsamples or repeats cells along a narrow axis (e.g. `1x32` at budget
/// `16` yields `(1, 16)`, `9x16` yields `(4, 4)`).
pub fn bounded_pool_grid(grid: (usize, usize), max_tokens: usize) -> Result<(usize, usize)> {
    let (gh, gw) = grid;
    ensure!(gh > 0 && gw > 0, "image grid {grid:?} must be non-empty");
    ensure!(max_tokens > 0, "max_tokens must be > 0");
    if gh.saturating_mul(gw) <= max_tokens {
        return Ok((gh, gw));
    }
    let target_log_aspect = (gh as f64 / gw as f64).ln();
    let mut best = (1usize, 1usize);
    let mut best_area = 0usize;
    let mut best_aspect_err = f64::INFINITY;
    let max_th = gh.min(max_tokens);
    for th in 1..=max_th {
        let tw = (max_tokens / th).min(gw);
        if tw == 0 {
            continue;
        }
        let area = th * tw;
        let aspect_err = ((th as f64 / tw as f64).ln() - target_log_aspect).abs();
        let better_area = area > best_area;
        let better_aspect = area == best_area && aspect_err < best_aspect_err - 1e-12;
        let tie_more_2d = area == best_area
            && (aspect_err - best_aspect_err).abs() <= 1e-12
            && th.min(tw) > best.0.min(best.1);
        if better_area || better_aspect || tie_more_2d {
            best = (th, tw);
            best_area = area;
            best_aspect_err = aspect_err;
        }
    }
    Ok(best)
}

/// Average-pool a `[gh, gw, hidden]` visual feature grid into `[th, tw, hidden]`.
///
/// Requires `1 <= th <= gh` and `1 <= tw <= gw` so every output cell averages at
/// least one distinct source token without duplicating rows.
pub fn spatial_pool(
    feats: &[f32],
    grid: (usize, usize),
    hidden: usize,
    out_grid: (usize, usize),
) -> Result<Vec<f32>> {
    let (gh, gw) = grid;
    let (th, tw) = out_grid;
    ensure!(gh > 0 && gw > 0, "image grid {grid:?} must be non-empty");
    ensure!(
        th > 0 && tw > 0 && th <= gh && tw <= gw,
        "pool grid {out_grid:?} must satisfy 1 <= out <= source {grid:?}"
    );
    let expected = gh
        .checked_mul(gw)
        .and_then(|n| n.checked_mul(hidden))
        .ok_or_else(|| anyhow::anyhow!("feature size overflow for {grid:?} x {hidden}"))?;
    ensure!(
        feats.len() == expected,
        "feature len {} != expected {} ({gh}x{gw}x{hidden})",
        feats.len(),
        expected
    );
    if (th, tw) == (gh, gw) {
        return Ok(feats.to_vec());
    }
    let mut out = vec![0.0f32; th * tw * hidden];
    for r in 0..th {
        let y0 = (r * gh) / th;
        let y1 = (((r + 1) * gh) / th).max(y0 + 1).min(gh);
        for c in 0..tw {
            let x0 = (c * gw) / tw;
            let x1 = (((c + 1) * gw) / tw).max(x0 + 1).min(gw);
            let cnt = ((y1 - y0) * (x1 - x0)) as f32;
            let dst = &mut out[(r * tw + c) * hidden..(r * tw + c + 1) * hidden];
            for y in y0..y1 {
                for x in x0..x1 {
                    let src = &feats[(y * gw + x) * hidden..(y * gw + x + 1) * hidden];
                    for d in 0..hidden {
                        dst[d] += src[d];
                    }
                }
            }
            let inv = 1.0 / cnt;
            for v in dst {
                *v *= inv;
            }
        }
    }
    Ok(out)
}

/// Select `k` rows with highest `scores` and emit them in ascending raster order.
pub fn select_top_k_raster(
    feats: &[f32],
    scores: &[f32],
    hidden: usize,
    k: usize,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let n = scores.len();
    ensure!(
        feats.len() == n * hidden,
        "feature len {} != scores.len() ({n}) * hidden ({hidden})",
        feats.len()
    );
    let k = k.min(n);
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    idx.truncate(k);
    idx.sort_unstable();
    let mut out = Vec::with_capacity(k * hidden);
    for &i in &idx {
        out.extend_from_slice(&feats[i * hidden..(i + 1) * hidden]);
    }
    Ok((out, idx))
}

/// Build the cue-guided hybrid token rows: bounded room-gist spatial pool
/// followed by the top-scored detail tokens in raster order, capped at
/// `config.max_tokens`. When `gh * gw <= config.max_tokens`, returns all
/// original rows verbatim without pooling or truncation.
pub fn select_hybrid_rows(
    feats: &[f32],
    grid: (usize, usize),
    hidden: usize,
    scores: &[f32],
    config: ImpressionConfig,
) -> Result<(Vec<f32>, usize)> {
    config.validate()?;
    let (gh, gw) = grid;
    let n = gh * gw;
    ensure!(
        scores.len() == n && feats.len() == n * hidden,
        "grid {grid:?} (n={n}) mismatches scores ({}) or feats ({} for hidden={hidden})",
        scores.len(),
        feats.len()
    );
    if n <= config.max_tokens {
        return Ok((feats.to_vec(), n));
    }
    let raw_gist = (config.gist_grid.0.min(gh), config.gist_grid.1.min(gw));
    let gist = if raw_gist.0 * raw_gist.1 <= config.max_tokens {
        raw_gist
    } else {
        bounded_pool_grid(grid, config.max_tokens)?
    };
    let k_gist = gist.0 * gist.1;
    let k_detail = (config.max_tokens - k_gist).min(n);
    let mut out = spatial_pool(feats, grid, hidden, gist)?;
    if k_detail > 0 {
        let (detail, _) = select_top_k_raster(feats, scores, hidden, k_detail)?;
        out.extend_from_slice(&detail);
    }
    let total = out.len() / hidden;
    Ok((out, total))
}

/// Build the wordless visual token rows: bounded aspect-matched spatial pool
/// capped at `config.max_tokens`. When `gh * gw <= config.max_tokens`, returns
/// all original rows verbatim.
pub fn select_wordless_rows(
    feats: &[f32],
    grid: (usize, usize),
    hidden: usize,
    config: ImpressionConfig,
) -> Result<(Vec<f32>, usize)> {
    config.validate()?;
    let (gh, gw) = grid;
    let n = gh * gw;
    ensure!(
        feats.len() == n * hidden,
        "grid {grid:?} (n={n}) mismatches feats len {} for hidden={hidden}",
        feats.len()
    );
    if n <= config.max_tokens {
        return Ok((feats.to_vec(), n));
    }
    let pool = bounded_pool_grid(grid, config.max_tokens)?;
    let out = spatial_pool(feats, grid, hidden, pool)?;
    Ok((out, pool.0 * pool.1))
}

#[cfg(feature = "inkling2-session")]
mod gpu {
    use std::sync::Arc;

    use anyhow::{Context, Result, anyhow, ensure};
    use burn::backend::cuda::CudaDevice;
    use burn::tensor::{Tensor, TensorData};
    use cubecl::Runtime;
    use cubecl::cuda::CudaRuntime;

    use crate::models::inkling::fp4quant::{dequantize_nvfp4, quantize_nvfp4};
    use crate::models::inkling::seam::Bk;
    use crate::models::inkling2_loop::chat::Marker;
    use crate::models::inkling2_loop::session::MiniModel;
    use crate::models::inkling2_loop::vision_input::ImageTokens;

    use super::{
        ImpressionConfig, VisualImpression, bytes_per_token, select_hybrid_rows,
        select_wordless_rows,
    };

    /// Quantize `[tokens, hidden]` f32 visual feature rows on GPU into a
    /// [`VisualImpression`] using the production NVFP4 codec.
    pub fn encode_nvfp4_rows(
        dev: &CudaDevice,
        rows: &[f32],
        tokens: usize,
        hidden: usize,
    ) -> Result<VisualImpression> {
        let bpt = bytes_per_token(hidden)?;
        ensure!(tokens > 0, "cannot encode 0 visual tokens");
        ensure!(
            rows.len() == tokens * hidden,
            "visual rows len {} != tokens ({tokens}) * hidden ({hidden})",
            rows.len()
        );
        let t = Tensor::<Bk, 2>::from_data(TensorData::new(rows.to_vec(), [tokens, hidden]), dev);
        let prim = t.into_primitive().tensor();
        let client = prim.client.clone();
        let (codes_h, scales_h) = quantize_nvfp4::<CudaRuntime>(&client, &prim.handle, tokens, hidden);
        let codes = client
            .read_one(codes_h)
            .map_err(|e| anyhow!("read NVFP4 visual codes from GPU: {e:?}"))?;
        let scales = client
            .read_one(scales_h)
            .map_err(|e| anyhow!("read NVFP4 visual scales from GPU: {e:?}"))?;
        let code_len = tokens * (hidden / 2);
        let scale_len = tokens * (hidden / 16);
        ensure!(
            codes.len() == code_len && scales.len() == scale_len,
            "unexpected NVFP4 buffer lengths: codes={} (exp {code_len}), scales={} (exp {scale_len})",
            codes.len(),
            scales.len()
        );
        let mut bytes = Vec::with_capacity(tokens * bpt);
        bytes.extend_from_slice(&codes);
        bytes.extend_from_slice(&scales);
        Ok(VisualImpression {
            tokens,
            hidden,
            bytes,
        })
    }

    /// Dequantize a [`VisualImpression`] on GPU back to flat `[tokens * hidden]`
    /// f32 rows ready for [`MiniSession::append_with_image_rows`].
    pub fn decode_nvfp4_rows(
        dev: &CudaDevice,
        impression: &VisualImpression,
    ) -> Result<Vec<f32>> {
        let bpt = bytes_per_token(impression.hidden)?;
        ensure!(
            impression.tokens > 0 && impression.bytes.len() == impression.tokens * bpt,
            "malformed VisualImpression: tokens={}, hidden={}, bytes={}",
            impression.tokens,
            impression.hidden,
            impression.bytes.len()
        );
        let client = CudaRuntime::client(dev);
        let codes_h = client.create_from_slice(impression.codes());
        let scales_h = client.create_from_slice(impression.scales());
        let dq_h = dequantize_nvfp4::<CudaRuntime>(
            &client,
            &codes_h,
            &scales_h,
            impression.tokens,
            impression.hidden,
        );
        let raw = client
            .read_one(dq_h)
            .map_err(|e| anyhow!("read dequantized visual rows from GPU: {e:?}"))?;
        let expected_f32 = impression.tokens * impression.hidden;
        ensure!(
            raw.len() == expected_f32 * std::mem::size_of::<f32>(),
            "unexpected dequantized byte len {} (expected {})",
            raw.len(),
            expected_f32 * std::mem::size_of::<f32>()
        );
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    impl MiniModel {
        /// Extract a compact NVFP4 [`VisualImpression`] from preprocessed
        /// [`ImageTokens`] and an optional verbal memory `cue`.
        ///
        /// * When `cue` is `Some(text)` (non-empty after tokenization) and the
        ///   image exceeds `config.max_tokens`, runs a single stateless
        ///   `probe_image_attention` pass over `[image] + [cue]` and selects
        ///   bounded room-gist + top-`AllVis` detail tokens.
        /// * When `cue` is `None` (wordless `memory::image`) or the image
        ///   already fits within `config.max_tokens`, skips the decoder pass
        ///   entirely and runs ViT-only spatial pooling (or keeps all rows).
        pub fn extract_visual_impression(
            self: &Arc<Self>,
            image: &ImageTokens,
            cue: Option<&str>,
            config: ImpressionConfig,
        ) -> Result<VisualImpression> {
            config.validate()?;
            let mut projected = self
                .project_images(std::slice::from_ref(image))
                .context("project image for visual impression")?;
            let feat = projected
                .pop()
                .ok_or_else(|| anyhow!("project_images returned no features"))?;
            self.extract_visual_impression_from_rows(&feat.values, image.grid, cue, config)
        }

        /// Same as [`Self::extract_visual_impression`] when projected visual
        /// rows (`gh * gw * hidden`) are already available, skipping ViT work.
        pub fn extract_visual_impression_from_rows(
            self: &Arc<Self>,
            image_rows: &[f32],
            grid: (usize, usize),
            cue: Option<&str>,
            config: ImpressionConfig,
        ) -> Result<VisualImpression> {
            config.validate()?;
            let hidden = self.config().hidden_size;
            let (gh, gw) = grid;
            let n_tok = gh
                .checked_mul(gw)
                .ok_or_else(|| anyhow!("image grid {grid:?} overflow"))?;
            ensure!(
                n_tok > 0 && image_rows.len() == n_tok * hidden,
                "image_rows len {} != grid {grid:?} ({n_tok}) * hidden ({hidden})",
                image_rows.len()
            );

            // Fast path: already within budget -> retain every original row verbatim.
            if n_tok <= config.max_tokens {
                return encode_nvfp4_rows(self.device(), image_rows, n_tok, hidden);
            }

            let cue_ids: Vec<u32> = match cue.map(str::trim).filter(|s| !s.is_empty()) {
                Some(text) => self
                    .content_tokenizer()
                    .encode(text, false)
                    .map_err(|e| anyhow!("tokenize visual impression cue: {e}"))?
                    .get_ids()
                    .to_vec(),
                None => Vec::new(),
            };

            if cue_ids.is_empty() {
                let (rows, k_out) = select_wordless_rows(image_rows, grid, hidden, config)?;
                return encode_nvfp4_rows(self.device(), &rows, k_out, hidden);
            }

            // Build minimal single-image prompt for stateless AllVis attention scoring:
            // <|message_user|><|content_image|><|unused_200054|>...<|end_message|>
            // <|message_user|><|content_text|>{cue}<|end_message|>
            let img_tok_id = self.image_token_id();
            let mut ids = Vec::with_capacity(n_tok + cue_ids.len() + 6);
            ids.push(Marker::MessageUser.id());
            ids.push(Marker::ContentImage.id());
            let key_start = ids.len();
            ids.extend(std::iter::repeat_n(img_tok_id, n_tok));
            let key_end = ids.len();
            ids.push(Marker::EndMessage.id());
            ids.push(Marker::MessageUser.id());
            ids.push(Marker::ContentText.id());
            let q_start = ids.len();
            ids.extend_from_slice(&cue_ids);
            let q_end = ids.len();
            ids.push(Marker::EndMessage.id());

            let visits = self.probe_image_attention(&ids, image_rows, key_start..key_end, q_start..q_end)?;
            ensure!(!visits.is_empty(), "probe_image_attention returned 0 global visits");
            let mut mean_all = vec![0.0f32; n_tok];
            for v in &visits {
                for (dst, &m) in mean_all.iter_mut().zip(&v.mean_head_mass) {
                    *dst += m;
                }
            }
            let inv_v = 1.0 / visits.len() as f32;
            for x in &mut mean_all {
                *x *= inv_v;
            }
            let (rows, k_out) = select_hybrid_rows(image_rows, grid, hidden, &mean_all, config)?;
            encode_nvfp4_rows(self.device(), &rows, k_out, hidden)
        }

        /// Decode a [`VisualImpression`] on GPU into flat `[tokens * hidden]`
        /// f32 rows ready for [`super::session::MiniSession::append_with_image_rows`].
        pub fn decode_visual_impression(&self, impression: &VisualImpression) -> Result<Vec<f32>> {
            let hidden = self.config().hidden_size;
            ensure!(
                impression.hidden == hidden,
                "VisualImpression hidden width {} != model hidden width {hidden}",
                impression.hidden
            );
            decode_nvfp4_rows(self.device(), impression)
        }
    }
}

#[cfg(feature = "inkling2-session")]
pub use gpu::{decode_nvfp4_rows, encode_nvfp4_rows};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_per_token_and_payload_validation() {
        assert_eq!(bytes_per_token(2304).unwrap(), 1296);
        assert_eq!(token_count_for_bytes(16 * 1296, 2304).unwrap(), 16);
        assert_eq!(token_count_for_bytes(1296, 2304).unwrap(), 1);
        assert!(bytes_per_token(0).is_err());
        assert!(bytes_per_token(32).is_err());
        assert!(token_count_for_bytes(0, 2304).is_err());
        assert!(token_count_for_bytes(16 * 1296 + 1, 2304).is_err());

        let raw = vec![0x55u8; 16 * 1296];
        let imp = VisualImpression::from_bytes(raw.clone(), 2304).unwrap();
        assert_eq!(imp.tokens, 16);
        assert_eq!(imp.codes().len(), 16 * 1152);
        assert_eq!(imp.scales().len(), 16 * 144);
        assert_eq!(imp.as_bytes(), raw.as_slice());
    }

    #[test]
    fn bounded_pool_and_small_or_narrow_grids_never_upsample() {
        // Small grids already within budget stay exact (no 1 -> 16 duplication!).
        for grid in [(1, 1), (1, 2), (2, 1), (2, 2), (3, 4), (4, 4)] {
            assert_eq!(bounded_pool_grid(grid, 16).unwrap(), grid);
            let h = 4;
            let n = grid.0 * grid.1;
            let feats: Vec<f32> = (0..n * h).map(|i| i as f32).collect();
            let scores: Vec<f32> = (0..n).map(|i| i as f32).collect();

            let (wl, wl_k) = select_wordless_rows(&feats, grid, h, ImpressionConfig::default()).unwrap();
            assert_eq!(wl_k, n);
            assert_eq!(wl, feats);

            let (hyb, hyb_k) = select_hybrid_rows(&feats, grid, h, &scores, ImpressionConfig::default()).unwrap();
            assert_eq!(hyb_k, n);
            assert_eq!(hyb, feats);
        }

        // Narrow panoramic grids bound each axis to <= source grid (never repeat rows).
        assert_eq!(bounded_pool_grid((1, 32), 16).unwrap(), (1, 16));
        assert_eq!(bounded_pool_grid((32, 1), 16).unwrap(), (16, 1));
        assert_eq!(bounded_pool_grid((2, 16), 16).unwrap(), (2, 8));
        assert_eq!(bounded_pool_grid((16, 2), 16).unwrap(), (8, 2));
        assert_eq!(bounded_pool_grid((9, 16), 16).unwrap(), (4, 4));
        assert_eq!(bounded_pool_grid((10, 16), 16).unwrap(), (4, 4));

        // Cue-guided hybrid on narrow 1x32 grid bounds gist to (1, 2) + 14 detail = 16 tokens.
        let h = 4;
        let n = 32;
        let feats: Vec<f32> = (0..n * h).map(|i| i as f32).collect();
        let scores: Vec<f32> = (0..n).map(|i| (i * 7 % 31) as f32).collect();
        let (hyb, hyb_k) = select_hybrid_rows(&feats, (1, 32), h, &scores, ImpressionConfig::default()).unwrap();
        assert_eq!(hyb_k, 16);
        assert_eq!(hyb.len(), 16 * h);
        // First 2 rows are exact left-half [0..16) and right-half [16..32) means.
        let expected_left_d0: f32 = (0..16).map(|x| (x * h) as f32).sum::<f32>() / 16.0;
        let expected_right_d0: f32 = (16..32).map(|x| (x * h) as f32).sum::<f32>() / 16.0;
        assert!((hyb[0] - expected_left_d0).abs() < 1e-5);
        assert!((hyb[h] - expected_right_d0).abs() < 1e-5);
    }

    #[test]
    fn hybrid_emits_gist_then_top_k_in_raster_order() {
        let h = 2;
        let (gh, gw) = (4, 8);
        let n = gh * gw;
        let feats: Vec<f32> = (0..n).flat_map(|i| [i as f32, -(i as f32)]).collect();
        let mut scores = vec![0.0f32; n];
        scores[29] = 10.0;
        scores[3] = 9.0;
        scores[17] = 8.0;
        scores[12] = 7.0;
        let cfg = ImpressionConfig {
            max_tokens: 8,
            gist_grid: (2, 2),
        };
        let (rows, k) = select_hybrid_rows(&feats, (gh, gw), h, &scores, cfg).unwrap();
        assert_eq!(k, 8);
        // Detail rows 4..8 must appear in ascending raster order: 3, 12, 17, 29.
        let picked_first_dims: Vec<f32> = (4..8).map(|i| rows[i * h]).collect();
        assert_eq!(picked_first_dims, vec![3.0, 12.0, 17.0, 29.0]);
    }

    #[cfg(feature = "tokenizer")]
    #[test]
    fn visual_impression_renders_exact_placeholder_count_through_chat_codec() {
        use crate::models::inkling2_loop::chat::{
            ChatCodec, Effort, History, Marker, Message, Part, Tools,
        };
        use tokenizers::models::bpe::BPE;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::{AddedToken, Tokenizer};

        // Build minimal byte-level tokenizer matching chat_image_tests.
        let mut bytes_vocab: tokenizers::models::bpe::Vocab = Default::default();
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xA1..=0xAC)
            .chain(0xAE..=0xFF)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut extra = 0u32;
        for b in 0u8..=255 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + extra);
                extra += 1;
            }
        }
        for (b, c) in bs.into_iter().zip(cs) {
            bytes_vocab.insert(char::from_u32(c).unwrap().to_string(), b as u32);
        }
        let build = |with_markers: bool| {
            let mut vocab = bytes_vocab.clone();
            if with_markers {
                for marker in Marker::ALL {
                    vocab.insert(marker.spelling().into(), marker.id());
                }
            }
            let model = BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap();
            let mut tok = Tokenizer::new(model);
            tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
            tok.with_decoder(Some(ByteLevel::default()));
            if with_markers {
                tok.add_special_tokens(&Marker::ALL.map(|m| AddedToken::from(m.spelling(), true)));
            }
            tok
        };
        let codec = ChatCodec::new(build(true), build(false), Tools::default(), Effort::default()).unwrap();

        for grid in [(1, 1), (1, 2), (2, 1), (2, 2), (1, 32), (9, 16)] {
            let h = 64;
            let n = grid.0 * grid.1;
            let feats = vec![1.0f32; n * h];
            let (_, k_out) = select_wordless_rows(&feats, grid, h, ImpressionConfig::default()).unwrap();
            let bpt = bytes_per_token(h).unwrap();
            let imp = VisualImpression::from_bytes(vec![0u8; k_out * bpt], h).unwrap();
            let part = imp.image_part([0xAB; 32]).unwrap();
            let prompt = codec
                .render(&History {
                    system: "sys".into(),
                    rendered_opening: None,
                    messages: vec![Message::ToolParts {
                        name: "memory".into(),
                        parts: vec![Part::Text("desk note".into()), Part::Image(part)],
                    }],
                })
                .unwrap();
            assert_eq!(prompt.images.len(), 1);
            let span = prompt.images[0];
            assert_eq!(span.len, k_out, "grid {grid:?} rendered wrong placeholder count");
            assert_eq!(span.image.origin(), [0xAB; 32]);
            assert!(
                prompt.token_ids[span.start..span.start + span.len]
                    .iter()
                    .all(|&id| id == Marker::ImagePlaceholder.id())
            );
            assert_eq!(prompt.token_ids[span.start - 1], Marker::ContentImage.id());
            assert_eq!(prompt.token_ids[span.start + span.len], Marker::EndMessage.id());
        }
    }

    #[cfg(feature = "inkling2-session")]
    #[test]
    fn nvfp4_visual_impression_roundtrip_gpu() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let hidden = 2304;
        for tokens in [1usize, 2, 4, 16] {
            let rows: Vec<f32> = (0..tokens * hidden)
                .map(|i| ((i as f32 * 0.0137).sin() * 1.7 + (i as f32 * 0.0031).cos() * 0.5))
                .collect();
            let imp = encode_nvfp4_rows(&dev, &rows, tokens, hidden).unwrap();
            assert_eq!(imp.tokens, tokens);
            assert_eq!(imp.as_bytes().len(), tokens * 1296);

            let reloaded = VisualImpression::from_bytes(imp.as_bytes().to_vec(), hidden).unwrap();
            let dq = decode_nvfp4_rows(&dev, &reloaded).unwrap();
            assert_eq!(dq.len(), rows.len());
            assert!(dq.iter().all(|v| v.is_finite()));

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in rows.iter().zip(&dq) {
                dot += a as f64 * b as f64;
                na += a as f64 * a as f64;
                nb += b as f64 * b as f64;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(cos > 0.99, "tokens={tokens} NVFP4 roundtrip cosine too low: {cos:.6}");
        }
    }
}
