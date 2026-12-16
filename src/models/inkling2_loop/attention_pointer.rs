//! Zero-shot Pass-0 attention pointing for frozen Inkling 2 Mini.
//!
//! Shared vision-to-coordinate seam for both physical robot gaze (Compass
//! `4c2c4978`) and computer-screen UI pointing (Compass `63ce11db`) using only
//! `MiniModel::open_pass0_only` (`18/48` visits: `L5 p0`, `L11 p0`, `L17 p0`,
//! zero extra weights, zero sampled tokens).
//!
//! Grounded in Wiki `433d0d62` (real Reachy desk gaze) and Wiki `774a652a`
//! (desktop UI grounding, probes `origin/lane/ui-foveal-pointer-20261215`
//! `25dae810` and `origin/lane/ui-real-app-eval-20261215` `c300d981`):
//! * Subtracting a once-per-screen query-independent neutral Pass-0 baseline
//!   (`max(0, cue - neutral)` per visit) strips flat-border / `row=0` ViT
//!   register sinks.
//! * In Inkling 2 Mini's causal Pass-0 decoder, earlier attention visits
//!   `L5 p0` and `L11 p0` peak on the next raster-order token (`i + 1`, ~`+1`
//!   tile rightward lag, acting as a causal end-of-word summary slot), while
//!   `L17 p0` peaks directly on token `i`. Aligning `L5 p0` and `L11 p0` back
//!   by one raster-order token ([`shift_causal_lag_1`]) before averaging with
//!   `L17 p0` ([`causal_aligned_pass0_map`]) locks all three visits onto the
//!   same patch — lifting 7 unmodified real-app/browser screens from `76.0%`
//!   to `84.0%` exact BBoxHit (`100%` on overlapping dropdowns & top-vs-bottom
//!   disambiguation, `MedCtr 32.4 -> 22.9 px`) while hitting `100.0%` (`64/64`)
//!   on held-out `Dense16` at both `960x560` (`16.4 px`) and `1280x720`
//!   (`13.8 px`, `0.9976` AbsAUC, `0.0%` FA\@90R).
//! * `peak_l5_mass` from the same forward pass provides the sharpest
//!   absent-target hold signal on cluttered real apps (`0.9638` AbsAUC /
//!   `7.1%` FA\@90R; `0.9927–0.9932` on `Dense16`).

use anyhow::{Result, ensure};

/// Configuration for [`readout_pass0_visits`] and [`MiniModel::pass0_point_with_baseline`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionPointerConfig {
    /// Relative peak floor in `(0.0, 1.0]` for the `3x3` local centroid around
    /// the maximum patch (`0.40` for UI buttons/controls; `0.25` for broad
    /// physical gaze targets; `1.0` for pure argmax).
    pub centroid_rel_threshold: f32,
}

impl Default for AttentionPointerConfig {
    fn default() -> Self {
        Self::ui_default()
    }
}

impl AttentionPointerConfig {
    /// Tight UI-control preset (`0.40x max` `3x3` local centroid on causal-aligned Pass-0).
    pub const fn ui_default() -> Self {
        Self {
            centroid_rel_threshold: 0.40,
        }
    }

    /// Broad physical-object gaze preset (`0.25x max` `3x3` local centroid).
    pub const fn gaze_default() -> Self {
        Self {
            centroid_rel_threshold: 0.25,
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.centroid_rel_threshold.is_finite()
                && self.centroid_rel_threshold > 0.0
                && self.centroid_rel_threshold <= 1.0,
            "centroid_rel_threshold ({}) must be finite in (0.0, 1.0]",
            self.centroid_rel_threshold
        );
        Ok(())
    }
}

/// Output of one Pass-0 attention pointing step in normalized `[0, 1]^2` image
/// coordinates (`u`: left->right, `v`: top->bottom) plus absent-target hold signals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionPoint {
    pub u: f32,
    pub v: f32,
    /// Peak patch mass (or neutral-subtracted delta peak) on the causal-aligned
    /// `Pass0(3v)` map (`0.9976–1.0000` AUROC on dense labeled UIs).
    pub peak_p0_mass: f32,
    /// Peak patch mass (or neutral-subtracted delta peak) on `L5 p0` — the
    /// sharpest absent-target hold signal on cluttered real apps/browsers
    /// (`0.9638` AUROC / `7.1%` FA\@90R).
    pub peak_l5_mass: f32,
    /// Peak patch mass (or neutral-subtracted delta peak) on `L17 p0`.
    pub peak_l17_mass: f32,
    /// Sum of patch mass (or positive delta mass) across the causal-aligned
    /// `Pass0(3v)` map.
    pub total_p0_mass: f32,
    pub grid: (usize, usize),
}

/// Cached once-per-frame ViT projection + query-independent Pass-0 neutral
/// attention maps (`L5 p0`, `L11 p0`, `L17 p0`) for fast multi-cue pointing on
/// the same frame without re-running the ViT or neutral baseline.
#[derive(Clone, Debug)]
pub struct Pass0NeutralBaseline {
    pub grid: (usize, usize),
    pub image_width: usize,
    pub image_height: usize,
    pub tile_px: usize,
    pub feats: Vec<f32>,
    pub l5_map: Vec<f32>,
    pub l11_map: Vec<f32>,
    pub l17_map: Vec<f32>,
}

/// Shift a 1D raster-order attention map back by one causal sequence token
/// (`out[i] = map[i + 1]`, clamping the final token to `map[n - 1]`).
///
/// Aligns `L5 p0` and `L11 p0` — whose causal attention concentrates on the
/// summary patch immediately following a target in raster order — onto `L17 p0`.
pub fn shift_causal_lag_1(map: &[f32]) -> Vec<f32> {
    let n = map.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(if i + 1 < n { map[i + 1] } else { map[i] });
    }
    out
}

/// Combine the three Pass-0 visits (`L5 p0`, `L11 p0`, `L17 p0`) into one
/// spatially aligned map `(shift_causal_lag_1(l5) + shift_causal_lag_1(l11) + l17) / 3`.
pub fn causal_aligned_pass0_map(l5: &[f32], l11: &[f32], l17: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        !l5.is_empty() && l5.len() == l11.len() && l5.len() == l17.len(),
        "Pass-0 visit maps ({}, {}, {}) must be non-empty and equal length",
        l5.len(),
        l11.len(),
        l17.len()
    );
    let s5 = shift_causal_lag_1(l5);
    let s11 = shift_causal_lag_1(l11);
    Ok(s5
        .iter()
        .zip(s11.iter())
        .zip(l17.iter())
        .map(|((&a, &b), &c)| (a + b + c) / 3.0)
        .collect())
}

/// Compute a `3x3` local weighted centroid around the highest-scoring patch,
/// mapping padded grid cells cleanly back into `[0, 1]^2` coordinates of the
/// original `(image_width, image_height)` image when `tile_px > 0`.
///
/// Returns `(u, v, max_score, sum_score)`.
pub fn centroid_3x3_local(
    scores: &[f32],
    grid: (usize, usize),
    image_size: Option<(usize, usize, usize)>, // (image_width, image_height, tile_px)
    rel_threshold: f32,
) -> Result<(f32, f32, f32, f32)> {
    let (gh, gw) = grid;
    ensure!(gh > 0 && gw > 0, "grid {grid:?} must be non-empty");
    let n = gh
        .checked_mul(gw)
        .ok_or_else(|| anyhow::anyhow!("grid {grid:?} overflow"))?;
    ensure!(
        scores.len() == n,
        "scores len {} != grid {grid:?} ({n})",
        scores.len()
    );
    ensure!(
        rel_threshold.is_finite() && rel_threshold > 0.0 && rel_threshold <= 1.0,
        "rel_threshold ({rel_threshold}) must be finite in (0.0, 1.0]"
    );

    let mut best_i = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    let mut sum_s = 0.0f32;
    for (i, &s) in scores.iter().enumerate() {
        ensure!(s.is_finite(), "non-finite attention score at index {i}");
        sum_s += s;
        if s > best_s {
            best_s = s;
            best_i = i;
        }
    }

    let cell_uv = |r: usize, c: usize| -> (f64, f64) {
        if let Some((img_w, img_h, tile_px)) = image_size
            && img_w > 0
            && img_h > 0
            && tile_px > 0
        {
            let u = (((c as f64 + 0.5) * tile_px as f64) / img_w as f64).clamp(0.0, 1.0);
            let v = (((r as f64 + 0.5) * tile_px as f64) / img_h as f64).clamp(0.0, 1.0);
            (u, v)
        } else {
            ((c as f64 + 0.5) / gw as f64, (r as f64 + 0.5) / gh as f64)
        }
    };

    let br = best_i / gw;
    let bc = best_i % gw;
    if rel_threshold >= 0.999 || best_s <= 0.0 {
        let (u, v) = cell_uv(br, bc);
        return Ok((u as f32, v as f32, best_s, sum_s));
    }

    let thr = rel_threshold * best_s;
    let mut wsum = 0.0f64;
    let mut usum = 0.0f64;
    let mut vsum = 0.0f64;
    for r in br.saturating_sub(1)..=(br + 1).min(gh - 1) {
        for c in bc.saturating_sub(1)..=(bc + 1).min(gw - 1) {
            let s = scores[r * gw + c];
            if s >= thr {
                let w = s.max(1e-8) as f64;
                let (cu, cv) = cell_uv(r, c);
                wsum += w;
                usum += w * cu;
                vsum += w * cv;
            }
        }
    }
    if wsum > 0.0 {
        Ok(((usum / wsum) as f32, (vsum / wsum) as f32, best_s, sum_s))
    } else {
        let (u, v) = cell_uv(br, bc);
        Ok((u as f32, v as f32, best_s, sum_s))
    }
}

/// Clamped positive neutral-subtraction `max(0.0, cue[i] - neutral[i])`.
pub fn neutral_subtract_map(cue: &[f32], neutral: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        cue.len() == neutral.len() && !cue.is_empty(),
        "cue ({}) and neutral ({}) attention maps must be non-empty and equal length",
        cue.len(),
        neutral.len()
    );
    Ok(cue
        .iter()
        .zip(neutral.iter())
        .map(|(&c, &n)| (c - n).max(0.0))
        .collect())
}

/// Pure readout from `(l5_map, l11_map, l17_map)` (and optional neutral baseline
/// `(neutral_l5, neutral_l11, neutral_l17)`) into an [`AttentionPoint`].
pub fn readout_pass0_visits(
    l5_map: &[f32],
    l11_map: &[f32],
    l17_map: &[f32],
    neutral_maps: Option<(&[f32], &[f32], &[f32])>,
    grid: (usize, usize),
    image_size: Option<(usize, usize, usize)>,
    cfg: AttentionPointerConfig,
) -> Result<AttentionPoint> {
    cfg.validate()?;
    let n = grid.0.saturating_mul(grid.1);
    ensure!(
        n > 0 && l5_map.len() == n && l11_map.len() == n && l17_map.len() == n,
        "map lengths ({}, {}, {}) must match grid {grid:?} ({n})",
        l5_map.len(),
        l11_map.len(),
        l17_map.len()
    );

    let (eff_l5, eff_l11, eff_l17) = match neutral_maps {
        Some((n5, n11, n17)) => (
            neutral_subtract_map(l5_map, n5)?,
            neutral_subtract_map(l11_map, n11)?,
            neutral_subtract_map(l17_map, n17)?,
        ),
        None => (l5_map.to_vec(), l11_map.to_vec(), l17_map.to_vec()),
    };

    let peak_l5_mass = eff_l5.iter().copied().fold(0.0f32, f32::max);
    let peak_l17_mass = eff_l17.iter().copied().fold(0.0f32, f32::max);
    let causal_p0 = causal_aligned_pass0_map(&eff_l5, &eff_l11, &eff_l17)?;
    let (u, v, peak_p0_mass, total_p0_mass) =
        centroid_3x3_local(&causal_p0, grid, image_size, cfg.centroid_rel_threshold)?;

    Ok(AttentionPoint {
        u,
        v,
        peak_p0_mass,
        peak_l5_mass,
        peak_l17_mass,
        total_p0_mass,
        grid,
    })
}

/// Clamped integer crop window in original screen raster pixels for 2-stage
/// zoomed foveal Pass-0 refinement (`640x360 -> 1280x720`, `20 px` native patch
/// stride, lifting 7 real GORBIE/Erlkönig/Firefox screens from `84.0%` to
/// `94.7%` exact BBoxHit / `97.3%` given Stage-1 coverage; `ui-pass1-foveal`
/// `13728614`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FovealCropRect {
    pub x0: usize,
    pub y0: usize,
    pub width: usize,
    pub height: usize,
}

/// Compute a clamped integer crop window of size `(crop_w, crop_h)` centered on
/// normalized Stage-1 point `(u, v)` inside a `(screen_w, screen_h)` raster.
pub fn compute_foveal_crop(
    screen_w: usize,
    screen_h: usize,
    stage1_u: f32,
    stage1_v: f32,
    crop_w: usize,
    crop_h: usize,
) -> Result<FovealCropRect> {
    ensure!(
        screen_w > 0 && screen_h > 0 && crop_w > 0 && crop_h > 0,
        "foveal crop requires non-zero screen ({screen_w}x{screen_h}) and crop ({crop_w}x{crop_h})"
    );
    ensure!(
        stage1_u.is_finite() && stage1_v.is_finite(),
        "foveal stage-1 coordinates must be finite"
    );
    let w = crop_w.min(screen_w);
    let h = crop_h.min(screen_h);
    let cx = stage1_u.clamp(0.0, 1.0) * screen_w as f32;
    let cy = stage1_v.clamp(0.0, 1.0) * screen_h as f32;
    let x0 = ((cx - w as f32 * 0.5).round() as isize).clamp(0, (screen_w - w) as isize) as usize;
    let y0 = ((cy - h as f32 * 0.5).round() as isize).clamp(0, (screen_h - h) as isize) as usize;
    Ok(FovealCropRect {
        x0,
        y0,
        width: w,
        height: h,
    })
}

/// Map a normalized crop-space point `(crop_u, crop_v)` back into normalized
/// `[0, 1]^2` original screen coordinates using the exact clamped [`FovealCropRect`].
pub fn map_foveal_point(
    crop: FovealCropRect,
    screen_w: usize,
    screen_h: usize,
    crop_u: f32,
    crop_v: f32,
) -> Result<(f32, f32)> {
    ensure!(
        screen_w > 0 && screen_h > 0 && crop.x0 + crop.width <= screen_w && crop.y0 + crop.height <= screen_h,
        "foveal crop {crop:?} exceeds screen {screen_w}x{screen_h}"
    );
    let u = ((crop.x0 as f32 + crop_u.clamp(0.0, 1.0) * crop.width as f32) / screen_w as f32)
        .clamp(0.0, 1.0);
    let v = ((crop.y0 as f32 + crop_v.clamp(0.0, 1.0) * crop.height as f32) / screen_h as f32)
        .clamp(0.0, 1.0);
    Ok((u, v))
}

/// Extract [`FovealCropRect`] from an `Rgb8` screen buffer and bilinearly resize
/// it to `(out_w, out_h)` with zero external image-crate dependency.
pub fn crop_and_zoom_rgb8(
    src_rgb: &[u8],
    screen_w: usize,
    screen_h: usize,
    crop: FovealCropRect,
    out_w: usize,
    out_h: usize,
) -> Result<Vec<u8>> {
    ensure!(
        src_rgb.len() == screen_w.saturating_mul(screen_h).saturating_mul(3),
        "src_rgb length {} does not match {}x{}x3",
        src_rgb.len(),
        screen_w,
        screen_h
    );
    ensure!(
        crop.width > 0
            && crop.height > 0
            && crop.x0 + crop.width <= screen_w
            && crop.y0 + crop.height <= screen_h
            && out_w > 0
            && out_h > 0,
        "invalid crop {crop:?} or output {out_w}x{out_h} for {screen_w}x{screen_h}"
    );
    let mut out = vec![0u8; out_w * out_h * 3];
    for oy in 0..out_h {
        let sy = (((oy as f32 + 0.5) / out_h as f32) * crop.height as f32 - 0.5)
            .clamp(0.0, (crop.height - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(crop.height - 1);
        let fy = sy - y0 as f32;
        let gy0 = crop.y0 + y0;
        let gy1 = crop.y0 + y1;
        for ox in 0..out_w {
            let sx = (((ox as f32 + 0.5) / out_w as f32) * crop.width as f32 - 0.5)
                .clamp(0.0, (crop.width - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(crop.width - 1);
            let fx = sx - x0 as f32;
            let gx0 = crop.x0 + x0;
            let gx1 = crop.x0 + x1;
            let dst = (oy * out_w + ox) * 3;
            let i00 = (gy0 * screen_w + gx0) * 3;
            let i01 = (gy0 * screen_w + gx1) * 3;
            let i10 = (gy1 * screen_w + gx0) * 3;
            let i11 = (gy1 * screen_w + gx1) * 3;
            for c in 0..3 {
                let top = src_rgb[i00 + c] as f32 * (1.0 - fx) + src_rgb[i01 + c] as f32 * fx;
                let bot = src_rgb[i10 + c] as f32 * (1.0 - fx) + src_rgb[i11 + c] as f32 * fx;
                out[dst + c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(out)
}

#[cfg(feature = "inkling2-session")]
mod gpu {
    use std::sync::Arc;

    use anyhow::{Context, Result, anyhow, ensure};

    use super::{
        AttentionPoint, AttentionPointerConfig, Pass0NeutralBaseline, compute_foveal_crop,
        crop_and_zoom_rgb8, map_foveal_point, readout_pass0_visits,
    };
    use crate::models::inkling2_loop::chat::Marker;
    use crate::models::inkling2_loop::session::{AttnVisitMass, MiniModel};
    use crate::models::inkling2_loop::vision_input::ImageTokens;

    fn split_pass0_visits(
        visits: &[AttnVisitMass],
        n_tok: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let mut l5 = None;
        let mut l11 = None;
        let mut l17 = None;
        for v in visits {
            ensure!(
                v.mean_head_mass.len() == n_tok,
                "visit L{} p{} mass len {} != expected {n_tok}",
                v.layer,
                v.pass,
                v.mean_head_mass.len()
            );
            match v.layer {
                5 => l5 = Some(v.mean_head_mass.clone()),
                11 => l11 = Some(v.mean_head_mass.clone()),
                17 => l17 = Some(v.mean_head_mass.clone()),
                _ => {}
            }
        }
        Ok((
            l5.ok_or_else(|| anyhow!("probe_image_attention_pass0 missing L5 p0 visit"))?,
            l11.ok_or_else(|| anyhow!("probe_image_attention_pass0 missing L11 p0 visit"))?,
            l17.ok_or_else(|| anyhow!("probe_image_attention_pass0 missing L17 p0 visit"))?,
        ))
    }

    fn run_pass0_maps_on_feats(
        model: &Arc<MiniModel>,
        feats: &[f32],
        n_tok: usize,
        prompt_text: &str,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let sys_ids = model
            .content_tokenizer()
            .encode("Thinking effort level: 0", false)
            .map_err(|e| anyhow!("encode sys prompt: {e}"))?
            .get_ids()
            .to_vec();
        let q_ids = model
            .content_tokenizer()
            .encode(prompt_text, false)
            .map_err(|e| anyhow!("encode cue prompt {prompt_text:?}: {e}"))?
            .get_ids()
            .to_vec();
        ensure!(!q_ids.is_empty(), "attention pointer prompt cannot be empty");

        let img_id = model.image_token_id();
        let mut ids = Vec::with_capacity(sys_ids.len() + n_tok + q_ids.len() + 10);
        ids.push(Marker::MessageSystem.id());
        ids.push(Marker::ContentText.id());
        ids.extend_from_slice(&sys_ids);
        ids.push(Marker::EndMessage.id());
        ids.push(Marker::MessageUser.id());
        ids.push(Marker::ContentImage.id());
        let key_start = ids.len();
        ids.extend(std::iter::repeat_n(img_id, n_tok));
        let key_end = ids.len();
        ids.push(Marker::EndMessage.id());
        ids.push(Marker::MessageUser.id());
        ids.push(Marker::ContentText.id());
        let q_start = ids.len();
        ids.extend_from_slice(&q_ids);
        let q_end = ids.len();
        ids.push(Marker::EndMessage.id());

        let visits =
            model.probe_image_attention_pass0(&ids, feats, key_start..key_end, q_start..q_end)?;
        split_pass0_visits(&visits, n_tok)
    }

    impl MiniModel {
        /// Project an image once through the frozen ViT and capture its
        /// query-independent Pass-0 neutral baseline (`"Describe this screen."`
        /// or `"Describe this image."`) for reuse across multiple cues on the
        /// same frame via [`Self::pass0_point_with_baseline`].
        ///
        /// `image_width` and `image_height` must be the exact raster dimensions
        /// passed into `vision_input::preprocess` (validated against `image.grid`).
        pub fn pass0_neutral_baseline(
            self: &Arc<Self>,
            image: &ImageTokens,
            image_width: usize,
            image_height: usize,
            neutral_prompt: &str,
        ) -> Result<Pass0NeutralBaseline> {
            let geom = self.vision_geometry()?;
            let expected_grid = geom.grid(image_width, image_height);
            ensure!(
                expected_grid == image.grid,
                "image dimensions {image_width}x{image_height} imply grid {expected_grid:?}, but ImageTokens has {:?}",
                image.grid
            );
            let tile_px = geom.tile();
            let mut projs = self
                .project_images(std::slice::from_ref(image))
                .context("project image for Pass-0 neutral baseline")?;
            let feats = projs
                .pop()
                .ok_or_else(|| anyhow!("project_images returned empty"))?
                .values;
            let n_tok = image.grid.0 * image.grid.1;
            let (l5_map, l11_map, l17_map) =
                run_pass0_maps_on_feats(self, &feats, n_tok, neutral_prompt)?;
            Ok(Pass0NeutralBaseline {
                grid: image.grid,
                image_width,
                image_height,
                tile_px,
                feats,
                l5_map,
                l11_map,
                l17_map,
            })
        }

        /// Locate a natural-language cue prompt (e.g. `"Locate the Save button."`)
        /// on a cached [`Pass0NeutralBaseline`] in a single Pass-0 forward pass
        /// (skipping ViT re-projection, subtracting static register sinks, and
        /// aligning `L5`/`L11` by one causal raster token onto `L17`).
        pub fn pass0_point_with_baseline(
            self: &Arc<Self>,
            baseline: &Pass0NeutralBaseline,
            cue_prompt: &str,
            cfg: AttentionPointerConfig,
        ) -> Result<AttentionPoint> {
            let n_tok = baseline.grid.0 * baseline.grid.1;
            let (l5_map, l11_map, l17_map) =
                run_pass0_maps_on_feats(self, &baseline.feats, n_tok, cue_prompt)?;
            readout_pass0_visits(
                &l5_map,
                &l11_map,
                &l17_map,
                Some((&baseline.l5_map, &baseline.l11_map, &baseline.l17_map)),
                baseline.grid,
                Some((baseline.image_width, baseline.image_height, baseline.tile_px)),
                cfg,
            )
        }

        /// Two-stage `2x`-zoomed foveal Pass-0 UI refinement (`640x360 -> 1280x720`,
        /// halving native patch stride from `40 -> 20 px` for `20 px` stacked links
        /// and tiny pills; lifts 7 unmodified real screens `84.0% -> 94.7%` exact
        /// BBoxHit / `97.3%` given Stage-1 coverage).
        ///
        /// Preserves Stage-1's global `peak_l5_mass` absent-target hold signal
        /// (`0.9638` AbsAUC / `7.1%` FA@90R) on the returned [`AttentionPoint`]: if
        /// `stage1_min_l5` is `Some(thr)` and `stage1.peak_l5_mass < thr`, Stage-2
        /// is skipped and the Stage-1 point is returned directly.
        pub fn pass0_point_foveal_2x(
            self: &Arc<Self>,
            stage1_baseline: &Pass0NeutralBaseline,
            orig_rgb: &[u8],
            screen_w: usize,
            screen_h: usize,
            neutral_prompt: &str,
            cue_prompt: &str,
            cfg: AttentionPointerConfig,
            stage1_min_l5: Option<f32>,
        ) -> Result<AttentionPoint> {
            let s1 = self.pass0_point_with_baseline(stage1_baseline, cue_prompt, cfg)?;
            if let Some(thr) = stage1_min_l5 {
                if s1.peak_l5_mass < thr {
                    return Ok(s1);
                }
            }
            let crop = compute_foveal_crop(screen_w, screen_h, s1.u, s1.v, 640, 360)?;
            let out_w = crop.width * 2;
            let out_h = crop.height * 2;
            let zoomed = crop_and_zoom_rgb8(orig_rgb, screen_w, screen_h, crop, out_w, out_h)?;
            let geom = self.vision_geometry()?;
            let raster = super::super::vision_input::Raster {
                width: out_w,
                height: out_h,
                pixels: super::super::vision_input::Pixels::Rgb8(&zoomed),
            };
            let toks = super::super::vision_input::preprocess(geom, raster)
                .map_err(|e| anyhow!("foveal preprocess: {e}"))?;
            let crop_base = self.pass0_neutral_baseline(&toks, out_w, out_h, neutral_prompt)?;
            let mut s2 = self.pass0_point_with_baseline(&crop_base, cue_prompt, cfg)?;
            let (u, v) = map_foveal_point(crop, screen_w, screen_h, s2.u, s2.v)?;
            s2.u = u;
            s2.v = v;
            // Preserve Stage-1's sharper global L5 absent-target signal (0.9638 vs 0.9271 AbsAUC).
            s2.peak_l5_mass = s1.peak_l5_mass;
            Ok(s2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_alignment_merges_lag1_early_visits_onto_l17_target_patch() {
        let grid = (6, 10);
        let n = 60;
        let neutral = vec![0.005f32; n];
        let mut l5 = neutral.clone();
        let mut l11 = neutral.clone();
        let mut l17 = neutral.clone();

        // Target is at (row=2, col=4) -> idx = 24.
        // L5 and L11 peak one raster-order token later at idx = 25; L17 peaks at idx = 24.
        l5[25] = 0.095;
        l11[25] = 0.125;
        l17[24] = 0.155;

        let pt = readout_pass0_visits(
            &l5,
            &l11,
            &l17,
            Some((&neutral, &neutral, &neutral)),
            grid,
            None,
            AttentionPointerConfig::ui_default(),
        )
        .unwrap();
        // Aligned onto (row=2, col=4) -> u = 4.5/10 = 0.45, v = 2.5/6 = 0.4167
        assert!((pt.u - 0.45).abs() < 1e-4, "expected u=0.45, got {}", pt.u);
        assert!(
            (pt.v - (2.5 / 6.0)).abs() < 1e-4,
            "expected v=0.4167, got {}",
            pt.v
        );
        assert!((pt.peak_l5_mass - 0.090).abs() < 1e-5);
        assert!((pt.peak_l17_mass - 0.150).abs() < 1e-5);
        // All three deltas (0.09, 0.12, 0.15) align constructively onto idx=24 -> mean 0.12
        assert!((pt.peak_p0_mass - 0.120).abs() < 1e-5);
    }

    #[test]
    fn causal_lag_wraps_cleanly_at_right_row_boundary() {
        // 2x3 grid: right edge of row 0 is idx=2; next causal raster token is (row=1, col=0) = idx=3.
        let m = vec![0.0, 0.0, 0.0, 0.8, 0.0, 0.0];
        let s = shift_causal_lag_1(&m);
        assert_eq!(s, vec![0.0, 0.0, 0.8, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn neutral_subtraction_removes_row0_register_sink_across_all_visits() {
        let grid = (6, 10);
        let n = 60;
        let mut n5 = vec![0.005f32; n];
        let mut n11 = vec![0.005f32; n];
        let mut n17 = vec![0.005f32; n];
        // Strong static register sink on row 0, col 3
        n5[4] = 0.090;
        n11[4] = 0.110;
        n17[3] = 0.140;

        let mut c5 = n5.clone();
        let mut c11 = n11.clone();
        let mut c17 = n17.clone();
        // Real target at (row=4, col=8) = idx 48 (lag-1 on L5/L11 at idx 49), weaker than raw sink
        c5[49] = 0.065;
        c11[49] = 0.075;
        c17[48] = 0.105;

        let raw_pt = readout_pass0_visits(
            &c5,
            &c11,
            &c17,
            None,
            grid,
            None,
            AttentionPointerConfig::ui_default(),
        )
        .unwrap();
        assert!(raw_pt.v < 0.25, "expected raw sink hijack near top, got v={}", raw_pt.v);

        let nsub_pt = readout_pass0_visits(
            &c5,
            &c11,
            &c17,
            Some((&n5, &n11, &n17)),
            grid,
            None,
            AttentionPointerConfig::ui_default(),
        )
        .unwrap();
        assert!((nsub_pt.u - 0.85).abs() < 1e-4, "expected u=0.85, got {}", nsub_pt.u);
        assert!((nsub_pt.v - 0.75).abs() < 1e-4, "expected v=0.75, got {}", nsub_pt.v);
        assert!((nsub_pt.peak_l5_mass - 0.060).abs() < 1e-5);
    }

    #[test]
    fn tight_vs_broad_centroid_threshold_controls_neighbor_pull() {
        let grid = (6, 10);
        let mut scores = vec![0.0f32; 60];
        scores[2 * 10 + 5] = 0.10;
        scores[2 * 10 + 6] = 0.035;

        let (u_broad, _, _, _) = centroid_3x3_local(&scores, grid, None, 0.25).unwrap();
        let (u_tight, _, _, _) = centroid_3x3_local(&scores, grid, None, 0.40).unwrap();
        assert!(u_broad > 0.57, "broad u={u_broad}");
        assert!((u_tight - 0.55).abs() < 1e-5, "tight u={u_tight}");
    }

    #[test]
    fn padded_tile_mapping_corrects_non_multiple_dimensions() {
        let mut scores = vec![0.0f32; 60];
        scores[0] = 1.0;
        let (u, v, _, _) = centroid_3x3_local(&scores, (6, 10), Some((384, 224, 40)), 0.40).unwrap();
        assert!((u - 20.0 / 384.0).abs() < 1e-5);
        assert!((v - 20.0 / 224.0).abs() < 1e-5);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(AttentionPointerConfig { centroid_rel_threshold: 0.0 }.validate().is_err());
        assert!(neutral_subtract_map(&[1.0], &[1.0, 2.0]).is_err());
        assert!(causal_aligned_pass0_map(&[1.0], &[1.0, 2.0], &[1.0]).is_err());
        assert!(centroid_3x3_local(&[f32::NAN; 4], (2, 2), None, 0.40).is_err());
        assert!(compute_foveal_crop(0, 720, 0.5, 0.5, 640, 360).is_err());
        assert!(compute_foveal_crop(1280, 720, f32::NAN, 0.5, 640, 360).is_err());
    }

    #[test]
    fn foveal_crop_clamps_corners_and_maps_partial_tile_edges_cleanly() {
        // Non-multiple Mac raster 944x868 (Sol aa8800f0 corner/partial-tile check)
        let crop_tl = compute_foveal_crop(944, 868, 0.01, 0.02, 640, 360).unwrap();
        assert_eq!(crop_tl, FovealCropRect { x0: 0, y0: 0, width: 640, height: 360 });
        let crop_br = compute_foveal_crop(944, 868, 0.99, 0.98, 640, 360).unwrap();
        assert_eq!(crop_br, FovealCropRect { x0: 304, y0: 508, width: 640, height: 360 });
        // Extreme crop_u = 1.0 maps strictly inside [0, 1] without exceeding screen bounds
        let (u_end, v_end) = map_foveal_point(crop_br, 944, 868, 1.0, 1.0).unwrap();
        assert!((u_end - 1.0).abs() < 1e-6 && (v_end - 1.0).abs() < 1e-6);
        let (u_mid, v_mid) = map_foveal_point(crop_br, 944, 868, 0.5, 0.5).unwrap();
        assert!((u_mid - (304.0 + 320.0) / 944.0).abs() < 1e-5);
        assert!((v_mid - (508.0 + 180.0) / 868.0).abs() < 1e-5);
    }

    #[test]
    fn crop_and_zoom_rgb8_preserves_exact_solid_patch_and_dimensions() {
        let mut src = vec![10u8; 8 * 6 * 3];
        for y in 2..4 {
            for x in 4..6 {
                let i = (y * 8 + x) * 3;
                src[i..i + 3].copy_from_slice(&[200, 100, 50]);
            }
        }
        let crop = FovealCropRect { x0: 4, y0: 2, width: 2, height: 2 };
        let zoomed = crop_and_zoom_rgb8(&src, 8, 6, crop, 4, 4).unwrap();
        assert_eq!(zoomed.len(), 4 * 4 * 3);
        for px in zoomed.chunks_exact(3) {
            assert_eq!(px, &[200, 100, 50]);
        }
    }
}
