//! Image preprocessing for the Nemotron-H vision encoder (C-RADIO).
//!
//! Control-plane image preparation on the host before device upload:
//! - dynamic single-tile patch grid selection matching `NemotronH_Omni_Reasoning_V3ImageProcessor`,
//! - separable F32 antialiased Keys bicubic resize (`a = -0.5`, `align_corners = false`,
//!   horizontal pass then vertical pass, skipped when dimensions already match),
//! - `(pixel * rescale_factor - norm_mean) / norm_std` normalization (bypassing the vision
//!   tower's internal input conditioner), and
//! - patch packing into `[num_patches, 3 * patch_size * patch_size]` with `[C, py, px]` layout
//!   matching `RadioPatchEmbeddings::_image_to_patches`.
//!
//! Zero neural-network arithmetic runs on CPU; the resulting patch matrix is uploaded directly to
//! the CUDA vision tower.

use super::ingress::config::VisionCompanionConfig;

const CHANNELS: usize = 3;

/// Decoded 8-bit image pixels, row-major, top-left origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pixels<'a> {
    /// `width * height * 3` bytes in interleaved RGB order.
    Rgb8(&'a [u8]),
    /// `width * height * 4` bytes in interleaved RGBA order. The alpha channel is
    /// discarded to match `PIL.Image.convert("RGB")`.
    Rgba8(&'a [u8]),
}

/// Decoded 8-bit image raster with explicit dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Raster<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: Pixels<'a>,
}

/// Resolved patch grid geometry for one preprocessed image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionGrid {
    pub patch_rows: usize,
    pub patch_cols: usize,
    pub patch_size: usize,
    pub downsample_factor: usize,
}

impl VisionGrid {
    /// Total number of ViT input patches (`patch_rows * patch_cols`).
    pub fn num_patches(&self) -> usize {
        self.patch_rows * self.patch_cols
    }

    /// Post-pixel-shuffle token grid height (`patch_rows / downsample_factor`).
    pub fn token_rows(&self) -> usize {
        self.patch_rows / self.downsample_factor
    }

    /// Post-pixel-shuffle token grid width (`patch_cols / downsample_factor`).
    pub fn token_cols(&self) -> usize {
        self.patch_cols / self.downsample_factor
    }

    /// Number of projected image tokens emitted to the language model.
    pub fn num_image_tokens(&self) -> usize {
        self.token_rows() * self.token_cols()
    }

    /// Resized pixel height (`patch_rows * patch_size`).
    pub fn target_height(&self) -> usize {
        self.patch_rows * self.patch_size
    }

    /// Resized pixel width (`patch_cols * patch_size`).
    pub fn target_width(&self) -> usize {
        self.patch_cols * self.patch_size
    }
}

/// Host-prepared image patches ready for device upload into the vision tower.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedVisionImage {
    pub grid: VisionGrid,
    /// Flattened elements per patch (`3 * patch_size * patch_size`).
    pub patch_input_dim: usize,
    /// Row-major `[num_patches, patch_input_dim]` normalized F32 patch values,
    /// with each patch laid out as `[channel 0..3][py 0..patch_size][px 0..patch_size]`.
    pub patches: Vec<f32>,
}

impl PreparedVisionImage {
    pub fn num_patches(&self) -> usize {
        self.grid.num_patches()
    }

    pub fn num_image_tokens(&self) -> usize {
        self.grid.num_image_tokens()
    }

    pub fn patch_rows(&self) -> usize {
        self.grid.patch_rows
    }

    pub fn patch_cols(&self) -> usize {
        self.grid.patch_cols
    }
}

/// Compute the per-image patch budget for a batch of `num_images` images.
fn per_image_patch_budget(
    config: &VisionCompanionConfig,
    num_images: usize,
) -> Result<usize, String> {
    if num_images == 0 {
        return Err("vision image batch must contain at least one image".into());
    }
    let factor = config.downsample_factor()?;
    let factor_sq = factor
        .checked_mul(factor)
        .ok_or("downsample_factor^2 overflow")?;
    let min_patches = config.preprocessor.min_num_patches;
    let max_patches = config.preprocessor.max_num_patches;
    let avail_tokens = config.preprocessor.max_model_len.saturating_sub(4);
    let model_budget = avail_tokens
        .checked_mul(factor_sq)
        .ok_or("max_model_len patch budget overflow")?;
    let min_batch_budget = min_patches
        .checked_mul(num_images)
        .ok_or("min_num_patches batch budget overflow")?;
    let budget = model_budget.max(min_batch_budget);
    let bounded = if max_patches > 0 {
        budget.min(max_patches)
    } else {
        budget
    };
    Ok(bounded.max(min_patches))
}

/// Solve the dynamic `(patch_rows, patch_cols)` grid for one image of size
/// `(width, height)` within a batch of `num_images` images.
pub fn compute_image_patch_grid_for_batch(
    config: &VisionCompanionConfig,
    width: usize,
    height: usize,
    num_images: usize,
) -> Result<VisionGrid, String> {
    config.validate()?;
    if width == 0 || height == 0 {
        return Err(format!(
            "image dimensions must be positive, got {width}x{height}"
        ));
    }
    let factor = config.downsample_factor()?;
    let ps = config.patch_size;
    let min_patches = config.preprocessor.min_num_patches;
    let tokens_available = per_image_patch_budget(config, num_images)?;

    // Matches Python `round(orig / patch_size + 0.5)` (round-half-to-even).
    let closest_h = (height as f64 / ps as f64 + 0.5).round_ties_even() as usize;
    let closest_w = (width as f64 / ps as f64 + 0.5).round_ties_even() as usize;
    let patches = closest_h
        .checked_mul(closest_w)
        .filter(|&n| n > 0)
        .ok_or("image patch count overflow")?;

    let scale = (tokens_available as f64 / patches as f64).sqrt().min(1.0);
    let mut target_h = (scale * closest_h as f64).floor() as usize;
    let mut target_w = (scale * closest_w as f64).floor() as usize;
    if target_h == 0 || target_w == 0 {
        return Err(format!(
            "image aspect ratio {width}x{height} collapses below 1 patch under budget {tokens_available}"
        ));
    }

    if tokens_available > min_patches && target_h.saturating_mul(target_w) < min_patches {
        let up = (min_patches as f64 / (target_h * target_w) as f64).sqrt();
        target_h = (up * target_h as f64).ceil() as usize;
        target_w = (up * target_w as f64).ceil() as usize;
    }

    let rem_h = target_h % factor;
    if rem_h != 0 {
        let inc_h = factor - rem_h;
        if target_h.saturating_add(inc_h).saturating_mul(target_w) <= tokens_available {
            target_h += inc_h;
        } else {
            target_h = factor.max(target_h - rem_h);
        }
    }

    let rem_w = target_w % factor;
    if rem_w != 0 {
        let inc_w = factor - rem_w;
        if target_h.saturating_mul(target_w.saturating_add(inc_w)) <= tokens_available {
            target_w += inc_w;
        } else {
            target_w = factor.max(target_w - rem_w);
        }
    }

    if target_h == 0 || target_w == 0 || target_h % factor != 0 || target_w % factor != 0 {
        return Err(format!(
            "solved patch grid {target_h}x{target_w} is not a positive multiple of downsample_factor {factor}"
        ));
    }

    target_h
        .checked_mul(target_w)
        .and_then(|n| n.checked_mul(config.patch_input_dim().ok()?))
        .ok_or("prepared image patch buffer extent overflow")?;
    target_h
        .checked_mul(ps)
        .and_then(|h| target_w.checked_mul(ps).and_then(|w| h.checked_mul(w)))
        .ok_or("resized pixel buffer extent overflow")?;

    Ok(VisionGrid {
        patch_rows: target_h,
        patch_cols: target_w,
        patch_size: ps,
        downsample_factor: factor,
    })
}

/// Solve the dynamic `(patch_rows, patch_cols)` grid for a single image.
pub fn compute_image_patch_grid(
    config: &VisionCompanionConfig,
    width: usize,
    height: usize,
) -> Result<VisionGrid, String> {
    compute_image_patch_grid_for_batch(config, width, height, 1)
}

/// Keys cubic kernel (`a = -0.5`) used by PyTorch antialiased bicubic interpolation.
#[inline]
fn bicubic_kernel(distance: f32) -> f32 {
    let x = distance.abs();
    if x < 1.0 {
        ((1.5 * x - 2.5) * x) * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * (-0.5)
    } else {
        0.0
    }
}

struct AxisTaps {
    offsets: Vec<(usize, usize)>,
    weights: Vec<f32>,
}

/// Precompute normalized 1D antialiased bicubic filter taps (`align_corners = false`).
fn build_bicubic_taps(in_size: usize, out_size: usize) -> AxisTaps {
    let scale = in_size as f32 / out_size as f32;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let inverse = 1.0 / filter_scale;

    let max_taps_est = (support.ceil() as usize) * 2 + 2;
    let mut offsets = Vec::with_capacity(out_size);
    let mut weights = Vec::with_capacity(out_size * max_taps_est);

    for p in 0..out_size {
        let center = scale * (p as f32 + 0.5);
        let lo = (center - support + 0.5).max(0.0) as usize;
        let hi = (center + support + 0.5).min(in_size as f32) as usize;
        let start = weights.len();
        let mut total = 0.0f32;
        for j in lo..hi {
            let w = bicubic_kernel((j as f32 - center + 0.5) * inverse);
            total += w;
            weights.push(w);
        }
        if total != 0.0 {
            let inv_total = 1.0 / total;
            for w in &mut weights[start..] {
                *w *= inv_total;
            }
        }
        offsets.push((lo, hi - lo));
    }

    AxisTaps { offsets, weights }
}

/// Resize planar `[3, in_h, in_w]` F32 pixels to `[3, out_h, out_w]` using
/// separable F32 antialiased bicubic interpolation (horizontal pass, then vertical pass).
fn resize_bicubic_antialias(
    src: &[f32],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
) -> Vec<f32> {
    if in_w == out_w && in_h == out_h {
        return src.to_vec();
    }

    let horiz = if in_w != out_w {
        let taps = build_bicubic_taps(in_w, out_w);
        let mut mid = vec![0.0f32; CHANNELS * in_h * out_w];
        for c in 0..CHANNELS {
            let src_plane = &src[c * in_h * in_w..(c + 1) * in_h * in_w];
            let dst_plane = &mut mid[c * in_h * out_w..(c + 1) * in_h * out_w];
            for y in 0..in_h {
                let src_row = &src_plane[y * in_w..(y + 1) * in_w];
                let dst_row = &mut dst_plane[y * out_w..(y + 1) * out_w];
                let mut w_cursor = 0usize;
                for (x, dst_px) in dst_row.iter_mut().enumerate() {
                    let (lo, len) = taps.offsets[x];
                    let ws = &taps.weights[w_cursor..w_cursor + len];
                    w_cursor += len;
                    let mut acc = 0.0f32;
                    for (k, &w) in ws.iter().enumerate() {
                        acc += src_row[lo + k] * w;
                    }
                    *dst_px = acc;
                }
            }
        }
        mid
    } else {
        src.to_vec()
    };

    if in_h == out_h {
        return horiz;
    }

    let taps = build_bicubic_taps(in_h, out_h);
    let mut out = vec![0.0f32; CHANNELS * out_h * out_w];
    for c in 0..CHANNELS {
        let mid_plane = &horiz[c * in_h * out_w..(c + 1) * in_h * out_w];
        let dst_plane = &mut out[c * out_h * out_w..(c + 1) * out_h * out_w];
        let mut w_cursor = 0usize;
        for y in 0..out_h {
            let (lo, len) = taps.offsets[y];
            let ws = &taps.weights[w_cursor..w_cursor + len];
            w_cursor += len;
            let dst_row = &mut dst_plane[y * out_w..(y + 1) * out_w];
            for (k, &w) in ws.iter().enumerate() {
                let src_row = &mid_plane[(lo + k) * out_w..(lo + k + 1) * out_w];
                if k == 0 {
                    for x in 0..out_w {
                        dst_row[x] = src_row[x] * w;
                    }
                } else {
                    for x in 0..out_w {
                        dst_row[x] += src_row[x] * w;
                    }
                }
            }
        }
    }
    out
}

fn validate_raster(raster: Raster<'_>) -> Result<(&[u8], usize), String> {
    if raster.width == 0 || raster.height == 0 {
        return Err(format!(
            "image dimensions must be positive, got {}x{}",
            raster.width, raster.height
        ));
    }
    let (bytes, stride) = match raster.pixels {
        Pixels::Rgb8(b) => (b, 3usize),
        Pixels::Rgba8(b) => (b, 4usize),
    };
    let expected = raster
        .width
        .checked_mul(raster.height)
        .and_then(|n| n.checked_mul(stride))
        .ok_or("image raster byte extent overflow")?;
    if bytes.len() != expected {
        return Err(format!(
            "image pixel buffer length mismatch: expected {expected} bytes for {}x{} (stride {stride}), got {}",
            raster.width,
            raster.height,
            bytes.len()
        ));
    }
    Ok((bytes, stride))
}

fn prepare_image_with_grid(
    config: &VisionCompanionConfig,
    raster: Raster<'_>,
    grid: VisionGrid,
) -> Result<PreparedVisionImage, String> {
    let (bytes, stride) = validate_raster(raster)?;
    let in_w = raster.width;
    let in_h = raster.height;
    let target_w = grid.target_width();
    let target_h = grid.target_height();
    let ps = grid.patch_size;
    let patch_input_dim = config.patch_input_dim()?;

    let rescale = config.preprocessor.rescale_factor as f32;
    let mean = [
        config.norm_mean[0] as f32,
        config.norm_mean[1] as f32,
        config.norm_mean[2] as f32,
    ];
    let inv_std = [
        1.0f32 / config.norm_std[0] as f32,
        1.0f32 / config.norm_std[1] as f32,
        1.0f32 / config.norm_std[2] as f32,
    ];

    let mut patches = vec![0.0f32; grid.num_patches() * patch_input_dim];
    let ps_sq = ps * ps;

    if in_w == target_w && in_h == target_h {
        for pr in 0..grid.patch_rows {
            for pc in 0..grid.patch_cols {
                let patch_dst = &mut patches[(pr * grid.patch_cols + pc) * patch_input_dim..]
                    [..patch_input_dim];
                for py in 0..ps {
                    let y = pr * ps + py;
                    for px in 0..ps {
                        let x = pc * ps + px;
                        let src_off = (y * in_w + x) * stride;
                        let inner = py * ps + px;
                        for c in 0..CHANNELS {
                            let val = bytes[src_off + c] as f32;
                            patch_dst[c * ps_sq + inner] = (val * rescale - mean[c]) * inv_std[c];
                        }
                    }
                }
            }
        }
    } else {
        let mut planar = vec![0.0f32; CHANNELS * in_h * in_w];
        let plane_len = in_h * in_w;
        for y in 0..in_h {
            for x in 0..in_w {
                let p = y * in_w + x;
                let src_off = p * stride;
                planar[p] = bytes[src_off] as f32;
                planar[plane_len + p] = bytes[src_off + 1] as f32;
                planar[2 * plane_len + p] = bytes[src_off + 2] as f32;
            }
        }
        let resized = resize_bicubic_antialias(&planar, in_w, in_h, target_w, target_h);
        let target_plane = target_h * target_w;

        for pr in 0..grid.patch_rows {
            for pc in 0..grid.patch_cols {
                let patch_dst = &mut patches[(pr * grid.patch_cols + pc) * patch_input_dim..]
                    [..patch_input_dim];
                for c in 0..CHANNELS {
                    let plane = &resized[c * target_plane..(c + 1) * target_plane];
                    let ch_dst = &mut patch_dst[c * ps_sq..(c + 1) * ps_sq];
                    for py in 0..ps {
                        let row_off = (pr * ps + py) * target_w + pc * ps;
                        let row_dst = &mut ch_dst[py * ps..(py + 1) * ps];
                        for px in 0..ps {
                            row_dst[px] = (plane[row_off + px] * rescale - mean[c]) * inv_std[c];
                        }
                    }
                }
            }
        }
    }

    Ok(PreparedVisionImage {
        grid,
        patch_input_dim,
        patches,
    })
}

/// Resize, normalize, and pack one decoded 8-bit image for the vision encoder.
pub fn prepare_image(
    config: &VisionCompanionConfig,
    raster: Raster<'_>,
) -> Result<PreparedVisionImage, String> {
    let grid = compute_image_patch_grid(config, raster.width, raster.height)?;
    prepare_image_with_grid(config, raster, grid)
}

/// Resize, normalize, and pack a batch of decoded 8-bit images using the shared
/// per-batch patch budget rule.
pub fn prepare_images(
    config: &VisionCompanionConfig,
    rasters: &[Raster<'_>],
) -> Result<Vec<PreparedVisionImage>, String> {
    if rasters.is_empty() {
        return Err("vision image batch must contain at least one image".into());
    }
    let mut out = Vec::with_capacity(rasters.len());
    for &raster in rasters {
        let grid =
            compute_image_patch_grid_for_batch(config, raster.width, raster.height, rasters.len())?;
        out.push(prepare_image_with_grid(config, raster, grid)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::nemotron_h::ingress::config::{
        RadioVisionArgs, VisionConfig, VisionPreprocessorConfig,
    };

    fn production_config() -> VisionCompanionConfig {
        let norm_mean = [0.48145466, 0.4578275, 0.40821073];
        let norm_std = [0.26862954, 0.26130258, 0.27577711];
        let cfg = VisionCompanionConfig {
            model_type: "nemotron_h_omni".into(),
            downsample_ratio: 0.5,
            ps_version: "v2".into(),
            patch_size: 16,
            vit_hidden_size: 1280,
            projector_hidden_size: 20480,
            llm_hidden_size: 4096,
            llm_layer_norm_epsilon: 1e-5,
            num_nextn_predict_layers: 1,
            vision_final_layernorm: true,
            img_context_token: "<image>".into(),
            img_context_token_id: 18,
            force_image_size: 512,
            image_tag_type: "internvl".into(),
            use_thumbnail: false,
            video_temporal_patch_size: 2,
            norm_mean,
            norm_std,
            vision_config: VisionConfig {
                model_type: "radio".into(),
                hidden_size: 1280,
                num_hidden_layers: 32,
                num_attention_heads: 16,
                mlp_ratio: 4.0,
                patch_size: 16,
                image_size: 224,
                max_img_size: 2048,
                min_num_patches: 1024,
                max_num_patches: 13312,
                num_channels: 3,
                num_cls_tokens: 3,
                num_registers: 7,
                layer_norm_eps: 1e-6,
                layerscale_value: 1.0,
                drop_path_rate: 0.0,
                hidden_act: "gelu".into(),
                qkv_bias: true,
                use_swiglu_ffn: false,
                summary_idxs: vec![0, 1],
                video_temporal_patch_size: 2,
                norm_mean,
                norm_std,
                args: RadioVisionArgs {
                    cls_token_per_teacher: true,
                    cpe_max_size: 2048,
                    max_num_patches: 13312,
                    min_num_patches: 1024,
                    model: "vit_huge_patch16_224".into(),
                    register_multiple: 10,
                },
            },
            preprocessor: VisionPreprocessorConfig {
                downsample_factor: 2,
                downsample_ratio: 0.5,
                patch_size: 16,
                min_num_patches: 1024,
                max_num_patches: 13312,
                norm_mean,
                norm_std,
                rescale_factor: 1.0 / 255.0,
                max_model_len: 16384,
                video_maintain_aspect_ratio: true,
                video_target_num_patches: 1024,
            },
        };
        cfg.validate().unwrap();
        cfg
    }

    fn tiny_config(
        patch_size: usize,
        min_patches: usize,
        max_patches: usize,
    ) -> VisionCompanionConfig {
        let mut cfg = production_config();
        cfg.patch_size = patch_size;
        cfg.vision_config.patch_size = patch_size;
        cfg.preprocessor.patch_size = patch_size;
        cfg.vision_config.max_img_size = patch_size * 8;
        cfg.vision_config.args.cpe_max_size = patch_size * 8;
        cfg.vision_config.min_num_patches = min_patches;
        cfg.vision_config.max_num_patches = max_patches;
        cfg.vision_config.args.min_num_patches = min_patches;
        cfg.vision_config.args.max_num_patches = max_patches;
        cfg.preprocessor.min_num_patches = min_patches;
        cfg.preprocessor.max_num_patches = max_patches;
        cfg.norm_mean = [0.0, 0.5, 1.0];
        cfg.norm_std = [1.0, 0.5, 0.25];
        cfg.vision_config.norm_mean = cfg.norm_mean;
        cfg.vision_config.norm_std = cfg.norm_std;
        cfg.preprocessor.norm_mean = cfg.norm_mean;
        cfg.preprocessor.norm_std = cfg.norm_std;
        cfg.validate().unwrap();
        cfg
    }

    #[test]
    fn dynamic_grid_solver_matches_aspect_ratios_and_bounds() {
        let cfg = production_config();

        // Exact 512x512 square sits at min_num_patches = 1024 (32x32 -> 256 tokens).
        let g = compute_image_patch_grid(&cfg, 512, 512).unwrap();
        assert_eq!((g.patch_rows, g.patch_cols), (32, 32));
        assert_eq!(g.num_patches(), 1024);
        assert_eq!(g.num_image_tokens(), 256);

        // Tiny square upscales to 32x32 = 1024 patches.
        let g = compute_image_patch_grid(&cfg, 16, 16).unwrap();
        assert_eq!((g.patch_rows, g.patch_cols), (32, 32));
        assert_eq!(g.num_image_tokens(), 256);

        // Minimal 1x1 upscales cleanly to 32x32.
        let g = compute_image_patch_grid(&cfg, 1, 1).unwrap();
        assert_eq!((g.patch_rows, g.patch_cols), (32, 32));

        // 1920x1080 landscape fits natively under max_num_patches = 13312.
        let g = compute_image_patch_grid(&cfg, 1920, 1080).unwrap();
        assert_eq!((g.patch_rows, g.patch_cols), (68, 120));
        assert_eq!(g.num_patches(), 8160);
        assert_eq!(g.num_image_tokens(), 2040);

        // 1080x1920 portrait is the exact transpose.
        let g = compute_image_patch_grid(&cfg, 1080, 1920).unwrap();
        assert_eq!((g.patch_rows, g.patch_cols), (120, 68));
        assert_eq!(g.num_image_tokens(), 2040);

        // Huge 4000x3000 downscales under 13312 and rounds to even dims.
        let g = compute_image_patch_grid(&cfg, 4000, 3000).unwrap();
        assert_eq!((g.patch_rows, g.patch_cols), (100, 132));
        assert!(g.num_patches() <= 13312);
        assert_eq!(g.patch_rows % 2, 0);
        assert_eq!(g.patch_cols % 2, 0);
        assert_eq!(g.num_image_tokens(), 3300);

        // All tested aspect ratios maintain downsample divisibility and stay within bounds.
        for &(w, h) in &[
            (64, 256),
            (256, 64),
            (333, 555),
            (1024, 1024),
            (2048, 2048),
            (4096, 2048),
            (1200, 5000),
            (6000, 6000),
        ] {
            let g = compute_image_patch_grid(&cfg, w, h).unwrap();
            assert_eq!(g.patch_rows % 2, 0, "rows odd for {w}x{h}");
            assert_eq!(g.patch_cols % 2, 0, "cols odd for {w}x{h}");
            assert!(g.num_patches() >= 1024, "below min for {w}x{h}");
            assert!(g.num_patches() <= 13312, "above max for {w}x{h}");
        }

        // Reject degenerate 0-dimension and extreme aspect ratio collapsing below 1 patch.
        assert!(compute_image_patch_grid(&cfg, 0, 100).is_err());
        assert!(compute_image_patch_grid(&cfg, 100, 0).is_err());
        assert!(compute_image_patch_grid(&cfg, 1_000_000, 1).is_err());
    }

    #[test]
    fn bicubic_resize_preserves_constants_and_interior_linear_ramps() {
        // Constant image stays exact across both upsampling and downsampling.
        let src_const = [13.0f32, 127.0, 241.0];
        let mut img = vec![0.0f32; 3 * 9 * 11];
        for c in 0..3 {
            for p in 0..9 * 11 {
                img[c * 9 * 11 + p] = src_const[c];
            }
        }
        for &(ow, oh) in &[(4, 4), (24, 18), (11, 5), (3, 17)] {
            let out = resize_bicubic_antialias(&img, 11, 9, ow, oh);
            for c in 0..3 {
                for p in 0..ow * oh {
                    let got = out[c * ow * oh + p];
                    assert!(
                        (got - src_const[c]).abs() < 1e-4,
                        "const mismatch at {ow}x{oh} ch {c}: got {got}, want {}",
                        src_const[c]
                    );
                }
            }
        }

        // Keys cubic (a = -0.5) reproduces linear functions f(x) = a + b*(x + 0.5) exactly
        // wherever the 4-tap support lies strictly inside the source domain.
        let in_w = 16usize;
        let in_h = 12usize;
        let mut ramp = vec![0.0f32; 3 * in_h * in_w];
        for y in 0..in_h {
            for x in 0..in_w {
                let p = y * in_w + x;
                ramp[p] = 10.0 + 3.0 * (x as f32 + 0.5);
                ramp[in_h * in_w + p] = 20.0 + 5.0 * (y as f32 + 0.5);
                ramp[2 * in_h * in_w + p] = 1.0 + 2.0 * (x as f32 + 0.5) + 4.0 * (y as f32 + 0.5);
            }
        }
        let (out_w, out_h) = (24usize, 18usize);
        let resized = resize_bicubic_antialias(&ramp, in_w, in_h, out_w, out_h);
        let sx = in_w as f32 / out_w as f32;
        let sy = in_h as f32 / out_h as f32;
        for y in 4..out_h - 4 {
            let cy = (y as f32 + 0.5) * sy;
            for x in 4..out_w - 4 {
                let cx = (x as f32 + 0.5) * sx;
                let p = y * out_w + x;
                let want0 = 10.0 + 3.0 * cx;
                let want1 = 20.0 + 5.0 * cy;
                let want2 = 1.0 + 2.0 * cx + 4.0 * cy;
                assert!((resized[p] - want0).abs() < 1e-4);
                assert!((resized[out_h * out_w + p] - want1).abs() < 1e-4);
                assert!((resized[2 * out_h * out_w + p] - want2).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn patch_packing_uses_channel_first_order_and_exact_normalization() {
        // 4x4 image, patch_size=2 -> 2x2 patches, no resize needed.
        let cfg = tiny_config(2, 4, 16);
        let mut rgb = Vec::with_capacity(4 * 4 * 3);
        let mut rgba = Vec::with_capacity(4 * 4 * 4);
        for y in 0..4u8 {
            for x in 0..4u8 {
                let r = y * 40 + x * 5;
                let g = 100 + y * 20 + x * 3;
                let b = 200 - y * 10 - x * 4;
                rgb.extend_from_slice(&[r, g, b]);
                rgba.extend_from_slice(&[r, g, b, 17]);
            }
        }

        let prep_rgb = prepare_image(
            &cfg,
            Raster {
                width: 4,
                height: 4,
                pixels: Pixels::Rgb8(&rgb),
            },
        )
        .unwrap();
        let prep_rgba = prepare_image(
            &cfg,
            Raster {
                width: 4,
                height: 4,
                pixels: Pixels::Rgba8(&rgba),
            },
        )
        .unwrap();
        assert_eq!(prep_rgb, prep_rgba);
        assert_eq!((prep_rgb.patch_rows(), prep_rgb.patch_cols()), (2, 2));
        assert_eq!(prep_rgb.num_patches(), 4);
        assert_eq!(prep_rgb.num_image_tokens(), 1);
        assert_eq!(prep_rgb.patch_input_dim, 12);

        // Verify patch (pr=1, pc=0) -> patch index 2, layout [C, py, px].
        let p2 = &prep_rgb.patches[2 * 12..3 * 12];
        for c in 0..3usize {
            let mean = cfg.norm_mean[c] as f32;
            let std = cfg.norm_std[c] as f32;
            for py in 0..2usize {
                for px in 0..2usize {
                    let y = 2 + py;
                    let x = px;
                    let raw = rgb[(y * 4 + x) * 3 + c] as f32;
                    let want = (raw / 255.0 - mean) / std;
                    let got = p2[c * 4 + py * 2 + px];
                    assert!(
                        (got - want).abs() < 1e-6,
                        "c={c} py={py} px={px}: got {got}, want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn resized_path_and_validation_errors_behave_cleanly() {
        let cfg = tiny_config(2, 4, 16);
        // Constant 3x5 image resized to 4x4 (2x2 patches).
        let mut rgb = Vec::with_capacity(3 * 5 * 3);
        for _ in 0..15 {
            rgb.extend_from_slice(&[51, 102, 204]);
        }
        let prep = prepare_image(
            &cfg,
            Raster {
                width: 3,
                height: 5,
                pixels: Pixels::Rgb8(&rgb),
            },
        )
        .unwrap();
        assert_eq!((prep.patch_rows(), prep.patch_cols()), (4, 2));
        for patch in prep.patches.chunks_exact(12) {
            for c in 0..3 {
                let raw = [51.0f32, 102.0, 204.0][c];
                let want = (raw / 255.0 - cfg.norm_mean[c] as f32) / cfg.norm_std[c] as f32;
                for i in 0..4 {
                    assert!((patch[c * 4 + i] - want).abs() < 1e-5);
                }
            }
        }

        // Wrong byte length must fail.
        assert!(
            prepare_image(
                &cfg,
                Raster {
                    width: 4,
                    height: 4,
                    pixels: Pixels::Rgb8(&[0u8; 47]),
                },
            )
            .is_err()
        );
    }
}
