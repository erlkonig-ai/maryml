//! Zero-extra-weight streaming visual novelty gating and sparse delta-patch
//! compression for frozen Inkling 2 Mini ViT features.
//!
//! Designed for continuous video perception (watching a film in real time,
//! Compass `16e4791c`, or 24/7 room presence through Reachy, Compass `82065a08`)
//! over the exact `[gh * gw, hidden]` projected ViT grids produced by
//! [`super::session::MiniModel::project_images`] without loading any extra model
//! weights or running decoder passes during frame gating.
//!
//! Real-room calibration on unmodified historical `KIND_GAZE` desk photos
//! (`400x240`, `6x10 = 60` ViT patches, ~8.3 ms/frame on GB10; Wiki & Compass
//! `16e4791c`, probe `lane/video-delta-stream-20261215` `8a691c07`):
//! * Localized within-shot events vs exposure/monitor-glow/noise distractors:
//!   `ViT_MaxCos` hits `0.9989` AUROC (`100.0%` R@5%FA, geometric cliff midpoint
//!   `0.5314`) vs `Pixel_MSE` `0.1806` (`0.0%`).
//! * Shot cuts vs localized within-shot events: `ViT_MeanCos` hits `1.0000`
//!   AUROC (`100.0%` R@5%FA, geometric cliff midpoint `0.1236`).
//! * Keyframe encoding via pure-ViT `2x2` gist + salient-deviation patches
//!   (`16` tokens) plus sparse `4`-patch deltas (`+ 2x2` gist = `8` tokens)
//!   reaches `9.6x` compression (`+35.7 pts` over matched-budget uniform spatial
//!   pooling on cluttered desk clips with `±6%` exposure drift; `0` accuracy
//!   loss under GPU NVFP4 `VisualImpression` storage). Note: isolated `4`-patch
//!   deltas preserve object identity (`100%` color/shape), motion direction
//!   (`93.8%`), and shot order (`100%`), while fine 2D corner localization of a
//!   1-frame transient event still benefits from a full frame or Pass-0 gaze.

use anyhow::{Result, ensure};

use super::visual_memory::{bounded_pool_grid, select_top_k_raster, spatial_pool};

/// Default `ViT_MaxCos` threshold separating localized within-shot events from
/// exposure shifts, monitor glow, and sensor noise (real-room cliff midpoint).
pub const DEFAULT_TAU_DELTA_MAX_COS: f32 = 0.53;

/// Default `ViT_MeanCos` threshold separating shot cuts from localized within-shot
/// events (real-room cliff midpoint).
pub const DEFAULT_TAU_CUT_MEAN_COS: f32 = 0.12;

/// Default keyframe visual token budget (`2x2` gist + `12` salient patches).
pub const DEFAULT_KEYFRAME_TOKENS: usize = 16;

/// Default sparse changed-patch count per within-shot delta frame.
pub const DEFAULT_DELTA_TOKENS: usize = 4;

/// Default `delta_top_k` (`1` = `MaxCos`, backward-compatible Mini default).
pub const DEFAULT_DELTA_TOP_K: usize = 1;

/// Calibrated Mistral 5 Nano Pixtral (`392×224`, `8×14 = 112` patches) `Top4Cos`
/// within-shot delta threshold (`0.9805` AUROC, Knowledge `fc3b713a`).
pub const DEFAULT_NANO_TAU_DELTA_TOP4_COS: f32 = 0.84;

/// Calibrated Mistral 5 Nano Pixtral `MeanCos` shot-cut threshold (`1.0000` AUROC,
/// Knowledge `fc3b713a`).
pub const DEFAULT_NANO_TAU_CUT_MEAN_COS: f32 = 0.44;

/// Calibrated Mistral 5 Nano Pixtral `Top4Cos` top-k patch count.
pub const DEFAULT_NANO_DELTA_TOP_K: usize = 4;

/// Configuration for [`VideoStreamEncoder`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoStreamConfig {
    /// Minimum per-patch cosine distance `max_p (1 - cos(cur, ref))` required to
    /// emit a within-shot [`VideoFrameDecision::Delta`].
    pub tau_delta: f32,
    /// Minimum mean cosine distance `mean_p (1 - cos(cur, ref))` required to
    /// emit a fresh [`VideoFrameDecision::Keyframe`].
    pub tau_cut: f32,
    /// Maximum tokens emitted for a [`VideoFrameDecision::Keyframe`]. If
    /// `gh * gw <= keyframe_tokens`, all source patches are kept verbatim.
    pub keyframe_tokens: usize,
    /// Room-gist spatial-pool grid prepended to compressed keyframes (and to
    /// delta frames when `delta_include_gist` is `true`).
    pub gist_grid: (usize, usize),
    /// Number of top-changed raw ViT patches emitted per within-shot delta frame
    /// (`0` disables delta frames, emitting keyframes on shot cuts only).
    pub delta_tokens: usize,
    /// When `true`, prepend a bounded `gist_grid` spatial pool to each delta
    /// frame ahead of its `delta_tokens` changed patches.
    pub delta_include_gist: bool,
    /// Number of largest per-patch cosine distances averaged to compute
    /// `delta_cos_dist` against `tau_delta` (`1` = `MaxCos`, `4` = `Top4Cos`).
    pub delta_top_k: usize,
}

impl Default for VideoStreamConfig {
    fn default() -> Self {
        Self {
            tau_delta: DEFAULT_TAU_DELTA_MAX_COS,
            tau_cut: DEFAULT_TAU_CUT_MEAN_COS,
            keyframe_tokens: DEFAULT_KEYFRAME_TOKENS,
            gist_grid: (2, 2),
            delta_tokens: DEFAULT_DELTA_TOKENS,
            delta_include_gist: true,
            delta_top_k: DEFAULT_DELTA_TOP_K,
        }
    }
}

impl VideoStreamConfig {
    /// Calibrated default for Mistral 5 Nano's 30-layer Pixtral ViT
    /// (`392×224`, `8×14 = 112` patches; `Top4Cos` gating + `16`-token keyframes
    /// + `4+4`-token NVFP4 deltas; Knowledge `fc3b713a`).
    pub fn nano_pixtral_default() -> Self {
        Self {
            tau_delta: DEFAULT_NANO_TAU_DELTA_TOP4_COS,
            tau_cut: DEFAULT_NANO_TAU_CUT_MEAN_COS,
            keyframe_tokens: DEFAULT_KEYFRAME_TOKENS,
            gist_grid: (2, 2),
            delta_tokens: DEFAULT_DELTA_TOKENS,
            delta_include_gist: true,
            delta_top_k: DEFAULT_NANO_DELTA_TOP_K,
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.tau_delta.is_finite() && (0.0..=2.0).contains(&self.tau_delta),
            "VideoStreamConfig::tau_delta ({}) must be finite in [0.0, 2.0]",
            self.tau_delta
        );
        ensure!(
            self.tau_cut.is_finite() && (0.0..=2.0).contains(&self.tau_cut),
            "VideoStreamConfig::tau_cut ({}) must be finite in [0.0, 2.0]",
            self.tau_cut
        );
        ensure!(
            self.keyframe_tokens > 0,
            "VideoStreamConfig::keyframe_tokens must be > 0"
        );
        ensure!(
            self.gist_grid.0 > 0 && self.gist_grid.1 > 0,
            "VideoStreamConfig::gist_grid {:?} must have positive dimensions",
            self.gist_grid
        );
        ensure!(
            self.delta_top_k > 0,
            "VideoStreamConfig::delta_top_k must be > 0"
        );
        Ok(())
    }
}

/// Action taken by [`VideoStreamEncoder::step`] for one projected video frame.
#[derive(Clone, Debug, PartialEq)]
pub enum VideoFrameDecision {
    /// Emit a compressed (or full) keyframe (first frame, shot cut, or grid change).
    Keyframe {
        tokens: usize,
        rows: Vec<f32>,
        mean_cos_dist: f32,
        max_cos_dist: f32,
        delta_cos_dist: f32,
    },
    /// Emit sparse changed ViT patches (plus optional room gist) for a localized
    /// within-shot event, along with the change-weighted normalized centroid
    /// `(u, v)` in `[0, 1]^2` (left->right, top->bottom) and raster patch indices.
    Delta {
        tokens: usize,
        rows: Vec<f32>,
        centroid_uv: (f32, f32),
        changed_indices: Vec<usize>,
        mean_cos_dist: f32,
        max_cos_dist: f32,
        delta_cos_dist: f32,
    },
    /// Static or nuisance-only frame (e.g., exposure/lighting drift): emit zero
    /// tokens and keep the previous reference grid intact.
    Dropped {
        mean_cos_dist: f32,
        max_cos_dist: f32,
        delta_cos_dist: f32,
    },
}

/// Compute per-patch cosine distances `1 - cos(reference[p], current[p])`,
/// returning `(dists, mean_cos_dist, max_cos_dist)`.
pub fn patch_cosine_distances(
    reference: &[f32],
    current: &[f32],
    hidden: usize,
) -> Result<(Vec<f32>, f32, f32)> {
    ensure!(hidden > 0, "hidden width must be > 0");
    ensure!(
        reference.len() == current.len() && !reference.is_empty() && reference.len().is_multiple_of(hidden),
        "reference ({}) and current ({}) must be non-empty equal multiples of hidden ({hidden})",
        reference.len(),
        current.len()
    );
    ensure!(
        reference.iter().all(|v| v.is_finite()) && current.iter().all(|v| v.is_finite()),
        "patch_cosine_distances requires finite feature values"
    );
    let n = reference.len() / hidden;
    let mut dists = Vec::with_capacity(n);
    let mut sum = 0.0f64;
    let mut max_d = 0.0f32;
    for p in 0..n {
        let va = &reference[p * hidden..(p + 1) * hidden];
        let vb = &current[p * hidden..(p + 1) * hidden];
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for d in 0..hidden {
            let x = va[d] as f64;
            let y = vb[d] as f64;
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        let dist = if na == 0.0 && nb == 0.0 {
            0.0f32
        } else {
            let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
            let cos = (dot / denom).clamp(-1.0, 1.0);
            (1.0 - cos) as f32
        };
        dists.push(dist);
        sum += dist as f64;
        if dist > max_d {
            max_d = dist;
        }
    }
    Ok((dists, (sum / n as f64) as f32, max_d))
}

/// Mean of the `k` largest per-patch cosine distances `1 - cos(reference[p], current[p])`.
///
/// Clamps `k` to the number of patches when `k > n_patches`, and fails loudly on
/// `k == 0`, mismatched dimensions, or non-finite inputs. Calibrated on Mistral 5 Nano's
/// 30-layer Pixtral ViT (`392×224`, `8×14 = 112` patches, `k = 4`; Knowledge `03c029d6`),
/// where `Top4Cos` (`0.9805` AUROC) rejects single-patch lighting outliers better than `MaxCos`.
fn top_k_mean_distance(dists: &[f32], k: usize) -> f32 {
    debug_assert!(k > 0 && !dists.is_empty());
    let mut sorted = dists.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let eff_k = k.min(sorted.len());
    let sum: f64 = sorted.iter().take(eff_k).map(|&v| v as f64).sum();
    (sum / eff_k as f64) as f32
}

pub fn top_k_patch_cosine_distance(
    reference: &[f32],
    current: &[f32],
    hidden: usize,
    k: usize,
) -> Result<f32> {
    ensure!(k > 0, "top_k_patch_cosine_distance requires k > 0");
    let (dists, _, _) = patch_cosine_distances(reference, current, hidden)?;
    Ok(top_k_mean_distance(&dists, k))
}

/// Compress a `[gh, gw, hidden]` projected ViT grid into at most `max_tokens`
/// rows using zero decoder passes:
/// * If `gh * gw <= max_tokens`, retain all source rows verbatim.
/// * Otherwise prepend a bounded `gist_grid` spatial pool and fill the remaining
///   budget with the patches furthest in cosine distance from the frame's own
///   mean patch embedding (in ascending raster order).
pub fn hybrid_vit_salient_rows(
    feats: &[f32],
    grid: (usize, usize),
    hidden: usize,
    max_tokens: usize,
    gist_grid: (usize, usize),
) -> Result<(Vec<f32>, usize)> {
    let (gh, gw) = grid;
    ensure!(gh > 0 && gw > 0 && hidden > 0, "invalid grid {grid:?} or hidden {hidden}");
    ensure!(max_tokens > 0, "max_tokens must be > 0");
    let n = gh
        .checked_mul(gw)
        .ok_or_else(|| anyhow::anyhow!("grid {grid:?} overflow"))?;
    ensure!(
        feats.len() == n * hidden,
        "feature len {} != grid {grid:?} ({n}) * hidden ({hidden})",
        feats.len()
    );
    ensure!(
        feats.iter().all(|v| v.is_finite()),
        "hybrid_vit_salient_rows requires finite feature values"
    );
    if n <= max_tokens {
        return Ok((feats.to_vec(), n));
    }

    let eff_gist = (gist_grid.0.min(gh), gist_grid.1.min(gw));
    let (th, tw) = if eff_gist.0 * eff_gist.1 <= max_tokens {
        eff_gist
    } else {
        bounded_pool_grid(grid, max_tokens)?
    };
    let k_gist = th * tw;
    let gist = spatial_pool(feats, grid, hidden, (th, tw))?;
    let k_sal = max_tokens.saturating_sub(k_gist);
    if k_sal == 0 {
        return Ok((gist, k_gist));
    }

    let mut mean = vec![0.0f64; hidden];
    for p in 0..n {
        let row = &feats[p * hidden..(p + 1) * hidden];
        for d in 0..hidden {
            mean[d] += row[d] as f64;
        }
    }
    let inv_n = 1.0 / n as f64;
    let mut norm_m = 0.0f64;
    for v in &mut mean {
        *v *= inv_n;
        norm_m += *v * *v;
    }
    norm_m = norm_m.sqrt().max(1e-12);

    let mut dev_scores = Vec::with_capacity(n);
    for p in 0..n {
        let row = &feats[p * hidden..(p + 1) * hidden];
        let mut dot = 0.0f64;
        let mut nr = 0.0f64;
        for d in 0..hidden {
            let x = row[d] as f64;
            dot += x * mean[d];
            nr += x * x;
        }
        let cos = (dot / (nr.sqrt().max(1e-12) * norm_m)).clamp(-1.0, 1.0);
        dev_scores.push((1.0 - cos) as f32);
    }

    let (sal_rows, _) = select_top_k_raster(feats, &dev_scores, hidden, k_sal)?;
    let mut out = Vec::with_capacity((k_gist + k_sal) * hidden);
    out.extend_from_slice(&gist);
    out.extend_from_slice(&sal_rows);
    Ok((out, k_gist + k_sal))
}

/// Per-stream stateful exposure-invariant visual novelty gate and sparse delta
/// encoder over projected Mini ViT grids.
#[derive(Clone, Debug)]
pub struct VideoStreamEncoder {
    config: VideoStreamConfig,
    prev_ref: Option<(Vec<f32>, (usize, usize), usize)>,
}

impl VideoStreamEncoder {
    pub fn new(config: VideoStreamConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            prev_ref: None,
        })
    }

    pub fn config(&self) -> VideoStreamConfig {
        self.config
    }

    /// Clear the carried reference frame so the next frame emits a keyframe.
    pub fn reset(&mut self) {
        self.prev_ref = None;
    }

    /// Gate and encode one projected `[gh, gw, hidden]` frame against the stream's
    /// carried reference grid. Static/nuisance frames return [`VideoFrameDecision::Dropped`]
    /// without mutating the reference grid so slow exposure drift cannot accumulate.
    pub fn step(
        &mut self,
        feats: &[f32],
        grid: (usize, usize),
        hidden: usize,
    ) -> Result<VideoFrameDecision> {
        let (gh, gw) = grid;
        ensure!(gh > 0 && gw > 0 && hidden > 0, "invalid grid {grid:?} or hidden {hidden}");
        let n = gh
            .checked_mul(gw)
            .ok_or_else(|| anyhow::anyhow!("grid {grid:?} overflow"))?;
        ensure!(
            feats.len() == n * hidden,
            "feature len {} != grid {grid:?} ({n}) * hidden ({hidden})",
            feats.len()
        );

        let compatible_ref = matches!(
            &self.prev_ref,
            Some((_, pg, ph)) if *pg == grid && *ph == hidden
        );
        if !compatible_ref {
            let (rows, tokens) = hybrid_vit_salient_rows(
                feats,
                grid,
                hidden,
                self.config.keyframe_tokens,
                self.config.gist_grid,
            )?;
            self.prev_ref = Some((feats.to_vec(), grid, hidden));
            return Ok(VideoFrameDecision::Keyframe {
                tokens,
                rows,
                mean_cos_dist: 1.0,
                max_cos_dist: 1.0,
                delta_cos_dist: 1.0,
            });
        }

        let (prev_feats, _, _) = self.prev_ref.as_ref().unwrap();
        let (dists, mean_cos_dist, max_cos_dist) =
            patch_cosine_distances(prev_feats, feats, hidden)?;
        let delta_cos_dist = top_k_mean_distance(&dists, self.config.delta_top_k);

        if mean_cos_dist >= self.config.tau_cut {
            let (rows, tokens) = hybrid_vit_salient_rows(
                feats,
                grid,
                hidden,
                self.config.keyframe_tokens,
                self.config.gist_grid,
            )?;
            self.prev_ref = Some((feats.to_vec(), grid, hidden));
            return Ok(VideoFrameDecision::Keyframe {
                tokens,
                rows,
                mean_cos_dist,
                max_cos_dist,
                delta_cos_dist,
            });
        }

        if self.config.delta_tokens > 0 && delta_cos_dist >= self.config.tau_delta {
            let k_sel = self.config.delta_tokens.min(n);
            let (sel_rows, changed_indices) = select_top_k_raster(feats, &dists, hidden, k_sel)?;

            let mut wsum = 0.0f32;
            let mut usum = 0.0f32;
            let mut vsum = 0.0f32;
            for &p in &changed_indices {
                let r = p / gw;
                let c = p % gw;
                let w = dists[p].max(1e-4);
                wsum += w;
                usum += w * ((c as f32 + 0.5) / gw as f32);
                vsum += w * ((r as f32 + 0.5) / gh as f32);
            }
            let centroid_uv = (usum / wsum, vsum / wsum);

            let (rows, tokens) = if self.config.delta_include_gist {
                let eff = (self.config.gist_grid.0.min(gh), self.config.gist_grid.1.min(gw));
                let k_gist = eff.0 * eff.1;
                let gist = spatial_pool(feats, grid, hidden, eff)?;
                let mut out = Vec::with_capacity((k_gist + k_sel) * hidden);
                out.extend_from_slice(&gist);
                out.extend_from_slice(&sel_rows);
                (out, k_gist + k_sel)
            } else {
                (sel_rows, k_sel)
            };

            self.prev_ref = Some((feats.to_vec(), grid, hidden));
            return Ok(VideoFrameDecision::Delta {
                tokens,
                rows,
                centroid_uv,
                changed_indices,
                mean_cos_dist,
                max_cos_dist,
                delta_cos_dist,
            });
        }

        Ok(VideoFrameDecision::Dropped {
            mean_cos_dist,
            max_cos_dist,
            delta_cos_dist,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_grid(gh: usize, gw: usize, hidden: usize, base_val: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; gh * gw * hidden];
        for p in 0..(gh * gw) {
            let row = &mut out[p * hidden..(p + 1) * hidden];
            row[0] = base_val;
            row[1] = 0.25 + 0.01 * (p as f32);
            row[2] = 0.1;
        }
        out
    }

    #[test]
    fn config_validation_rejects_invalid_bounds() {
        assert!(VideoStreamConfig::default().validate().is_ok());
        assert!(VideoStreamEncoder::new(VideoStreamConfig {
            tau_delta: f32::NAN,
            ..Default::default()
        })
        .is_err());
        assert!(VideoStreamEncoder::new(VideoStreamConfig {
            tau_cut: -0.1,
            ..Default::default()
        })
        .is_err());
        assert!(VideoStreamEncoder::new(VideoStreamConfig {
            keyframe_tokens: 0,
            ..Default::default()
        })
        .is_err());
    }

    #[test]
    fn static_and_uniformly_scaled_frames_are_dropped_without_drifting_ref() {
        let (gh, gw, h) = (6, 10, 8);
        let mut enc = VideoStreamEncoder::new(VideoStreamConfig::default()).unwrap();
        let f0 = synthetic_grid(gh, gw, h, 1.0);
        match enc.step(&f0, (gh, gw), h).unwrap() {
            VideoFrameDecision::Keyframe { tokens, rows, .. } => {
                assert_eq!(tokens, 16);
                assert_eq!(rows.len(), 16 * h);
            }
            other => panic!("expected first frame Keyframe, got {other:?}"),
        }

        // Uniform 1.6x exposure scale preserves cosine direction identically -> Dropped
        let f1: Vec<f32> = f0.iter().map(|&x| x * 1.6).collect();
        match enc.step(&f1, (gh, gw), h).unwrap() {
            VideoFrameDecision::Dropped {
                mean_cos_dist,
                max_cos_dist,
                delta_cos_dist,
            } => {
                assert!((delta_cos_dist - max_cos_dist).abs() < 1e-6);
                assert!(mean_cos_dist < 1e-5, "mean_cos_dist={mean_cos_dist}");
                assert!(max_cos_dist < 1e-5, "max_cos_dist={max_cos_dist}");
            }
            other => panic!("expected Dropped on uniform scaling, got {other:?}"),
        }
    }

    #[test]
    fn localized_patch_change_emits_delta_with_exact_centroid_and_optional_gist() {
        let (gh, gw, h) = (6, 10, 8);
        let f0 = synthetic_grid(gh, gw, h, 1.0);
        let mut f1 = f0.clone();
        // Flip 2 adjacent patches in top-right corner (row=1, col=8 and row=1, col=9)
        for p in [1 * gw + 8, 1 * gw + 9] {
            let row = &mut f1[p * h..(p + 1) * h];
            row[0] = -1.0;
            row[3] = 2.0;
        }

        // With 2x2 gist enabled (default): 4 gist + 4 delta = 8 tokens
        let mut enc = VideoStreamEncoder::new(VideoStreamConfig::default()).unwrap();
        enc.step(&f0, (gh, gw), h).unwrap();
        match enc.step(&f1, (gh, gw), h).unwrap() {
            VideoFrameDecision::Delta {
                tokens,
                rows,
                centroid_uv,
                changed_indices,
                mean_cos_dist,
                max_cos_dist,
                delta_cos_dist,
            } => {
                assert!((delta_cos_dist - max_cos_dist).abs() < 1e-6);
                assert_eq!(tokens, 8);
                assert_eq!(rows.len(), 8 * h);
                assert!(mean_cos_dist < 0.12);
                assert!(max_cos_dist > 0.9);
                assert!(changed_indices.contains(&(1 * gw + 8)));
                assert!(changed_indices.contains(&(1 * gw + 9)));
                assert!(centroid_uv.0 > 0.75, "expected right-side u, got {}", centroid_uv.0);
                assert!(centroid_uv.1 < 0.40, "expected top-side v, got {}", centroid_uv.1);
            }
            other => panic!("expected localized Delta, got {other:?}"),
        }

        // Without gist: strictly 4 delta tokens
        let mut enc_nogist = VideoStreamEncoder::new(VideoStreamConfig {
            delta_include_gist: false,
            ..Default::default()
        })
        .unwrap();
        enc_nogist.step(&f0, (gh, gw), h).unwrap();
        match enc_nogist.step(&f1, (gh, gw), h).unwrap() {
            VideoFrameDecision::Delta { tokens, rows, .. } => {
                assert_eq!(tokens, 4);
                assert_eq!(rows.len(), 4 * h);
            }
            other => panic!("expected 4-tok Delta, got {other:?}"),
        }
    }

    #[test]
    fn global_scene_change_emits_hybrid_salient_keyframe_within_budget() {
        let (gh, gw, h) = (6, 10, 8);
        let f0 = synthetic_grid(gh, gw, h, 1.0);
        let mut f_cut = synthetic_grid(gh, gw, h, -1.0);
        // Make patch 27 strongly salient relative to f_cut's mean
        f_cut[27 * h + 5] = 4.0;

        let mut enc = VideoStreamEncoder::new(VideoStreamConfig::default()).unwrap();
        enc.step(&f0, (gh, gw), h).unwrap();
        match enc.step(&f_cut, (gh, gw), h).unwrap() {
            VideoFrameDecision::Keyframe {
                tokens,
                rows,
                mean_cos_dist,
                ..
            } => {
                assert_eq!(tokens, 16);
                assert_eq!(rows.len(), 16 * h);
                assert!(mean_cos_dist > 1.0);
            }
            other => panic!("expected shot-cut Keyframe, got {other:?}"),
        }
    }

    #[test]
    fn resolution_switch_and_small_grid_handled_cleanly() {
        let h = 8;
        let mut enc = VideoStreamEncoder::new(VideoStreamConfig::default()).unwrap();
        let f_large = synthetic_grid(6, 10, h, 1.0);
        enc.step(&f_large, (6, 10), h).unwrap();

        // Switch to small 2x4 grid (8 <= 16 budget): emits verbatim 8-tok Keyframe, no panic
        let f_small = synthetic_grid(2, 4, h, 1.0);
        match enc.step(&f_small, (2, 4), h).unwrap() {
            VideoFrameDecision::Keyframe { tokens, rows, .. } => {
                assert_eq!(tokens, 8);
                assert_eq!(rows, f_small);
            }
            other => panic!("expected verbatim Keyframe on grid switch, got {other:?}"),
        }
    }

    #[test]
    fn nonfinite_features_fail_loudly_and_never_drop_or_poison_ref() {
        let (gh, gw, h) = (2, 4, 8);
        let good = synthetic_grid(gh, gw, h, 1.0);
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad = good.clone();
            bad[3] = bad_val;
            assert!(
                patch_cosine_distances(&good, &bad, h).is_err(),
                "non-finite current ({bad_val}) must fail loudly rather than yielding max_d=0.0"
            );
            assert!(
                patch_cosine_distances(&bad, &good, h).is_err(),
                "non-finite reference ({bad_val}) must fail loudly"
            );
            assert!(
                hybrid_vit_salient_rows(&bad, (gh, gw), h, 16, (2, 2)).is_err(),
                "hybrid_vit_salient_rows must reject non-finite ({bad_val})"
            );

            // Initial non-finite frame is rejected and does not poison prev_ref.
            let mut enc = VideoStreamEncoder::new(VideoStreamConfig::default()).unwrap();
            assert!(enc.step(&bad, (gh, gw), h).is_err());
            assert!(matches!(
                enc.step(&good, (gh, gw), h).unwrap(),
                VideoFrameDecision::Keyframe { .. }
            ));

            // Subsequent non-finite frame fails loudly (never Dropped) and preserves prev_ref.
            assert!(enc.step(&bad, (gh, gw), h).is_err());
            assert!(matches!(
                enc.step(&good, (gh, gw), h).unwrap(),
                VideoFrameDecision::Dropped { max_cos_dist, .. } if max_cos_dist < 1e-5
            ));
        }
    }

    #[test]
    fn top_k_patch_cosine_distance_averages_largest_k_and_validates() {
        let h = 4;
        // 6 patches: patch 0 orthogonal (dist 1.0), patch 2 opposite (dist 2.0),
        // patch 4 orthogonal (dist 1.0), patch 5 opposite (dist 2.0), patches 1 & 3 identical (0.0).
        let mut a = vec![0.0f32; 6 * h];
        let mut b = vec![0.0f32; 6 * h];
        for p in 0..6 {
            a[p * h] = 1.0;
            b[p * h] = 1.0;
        }
        // patch 0: orthogonal
        b[0 * h] = 0.0;
        b[0 * h + 1] = 1.0;
        // patch 2: opposite
        b[2 * h] = -1.0;
        // patch 4: orthogonal
        b[4 * h] = 0.0;
        b[4 * h + 1] = 1.0;
        // patch 5: opposite
        b[5 * h] = -1.0;

        assert!(top_k_patch_cosine_distance(&a, &b, h, 0).is_err());
        let d1 = top_k_patch_cosine_distance(&a, &b, h, 1).unwrap();
        let d2 = top_k_patch_cosine_distance(&a, &b, h, 2).unwrap();
        let d4 = top_k_patch_cosine_distance(&a, &b, h, 4).unwrap();
        let d99 = top_k_patch_cosine_distance(&a, &b, h, 99).unwrap();
        assert!((d1 - 2.0).abs() < 1e-6, "d1={d1}");
        assert!((d2 - 2.0).abs() < 1e-6, "d2={d2}");
        assert!((d4 - 1.5).abs() < 1e-6, "d4={d4}");
        assert!((d99 - 1.0).abs() < 1e-6, "d99={d99}");
        assert!((top_k_patch_cosine_distance(&a, &a, h, 4).unwrap()).abs() < 1e-6);
        // Two identical zero patches have distance 0.0; zero vs non-zero has distance 1.0.
        let zeros = vec![0.0f32; 2 * h];
        assert_eq!(top_k_patch_cosine_distance(&zeros, &zeros, h, 2).unwrap(), 0.0);
        let mut one_nz = zeros.clone();
        one_nz[0] = 1.0;
        assert!((top_k_patch_cosine_distance(&zeros, &one_nz, h, 1).unwrap() - 1.0).abs() < 1e-6);

        let mut bad = b.clone();
        bad[0] = f32::NAN;
        assert!(top_k_patch_cosine_distance(&a, &bad, h, 4).is_err());
    }

    #[test]
    fn top_k_gating_rejects_single_patch_outlier_and_accepts_four_patch_event() {
        let nano_cfg = VideoStreamConfig::nano_pixtral_default();
        assert!(nano_cfg.validate().is_ok());
        assert_eq!(nano_cfg.delta_top_k, DEFAULT_NANO_DELTA_TOP_K);
        assert!(
            VideoStreamConfig {
                delta_top_k: 0,
                ..nano_cfg
            }
            .validate()
            .is_err()
        );

        let grid = (4, 4); // 16 patches
        let h = 4;
        let mut base = vec![0.0f32; 16 * h];
        for p in 0..16 {
            base[p * h] = 1.0;
        }
        let mut enc = VideoStreamEncoder::new(VideoStreamConfig {
            tau_delta: 0.84,
            tau_cut: 0.44,
            delta_top_k: 4,
            keyframe_tokens: 8,
            gist_grid: (2, 2),
            delta_tokens: 4,
            delta_include_gist: true,
        })
        .unwrap();

        assert!(matches!(
            enc.step(&base, grid, h).unwrap(),
            VideoFrameDecision::Keyframe { .. }
        ));

        // 1-patch lighting outlier (opposite vector -> max_cos = 2.0, top4_cos = 0.50 < 0.84): MUST Drop!
        let mut outlier = base.clone();
        outlier[0] = -1.0;
        match enc.step(&outlier, grid, h).unwrap() {
            VideoFrameDecision::Dropped {
                max_cos_dist,
                delta_cos_dist,
                ..
            } => {
                assert!((max_cos_dist - 2.0).abs() < 1e-5);
                assert!((delta_cos_dist - 0.5).abs() < 1e-5);
            }
            other => panic!("expected Dropped on single-patch outlier, got {other:?}"),
        }

        // 4-patch local event (4 orthogonal patches -> mean = 0.25 < 0.44, top4 = 1.0 >= 0.84): MUST emit Delta!
        let mut local = base.clone();
        for p in [5usize, 6, 9, 10] {
            local[p * h] = 0.0;
            local[p * h + 1] = 1.0;
        }
        match enc.step(&local, grid, h).unwrap() {
            VideoFrameDecision::Delta {
                tokens,
                changed_indices,
                delta_cos_dist,
                max_cos_dist,
                mean_cos_dist,
                ..
            } => {
                assert_eq!(tokens, 8); // 2x2 gist + 4 changed
                assert_eq!(changed_indices, vec![5, 6, 9, 10]);
                assert!((delta_cos_dist - 1.0).abs() < 1e-5);
                assert!((max_cos_dist - 1.0).abs() < 1e-5);
                assert!((mean_cos_dist - 0.25).abs() < 1e-5);
            }
            other => panic!("expected Delta on 4-patch event, got {other:?}"),
        }
    }

    #[test]
    fn top4_preserves_raster_indices_centroid_and_promotes_delta_ref_for_departure() {
        // Exact 8x14 = 112 patch Pixtral grid (Astra 6a1c7995 + Pisib c8128e65)
        let grid = (8usize, 14usize);
        let n = grid.0 * grid.1;
        let h = 4usize;
        let mut frame_a = vec![0.0f32; n * h];
        for p in 0..n {
            frame_a[p * h] = 1.0; // e0
        }
        // Bottom-right 2x2 block on 8x14: rows 6,7 x cols 12,13 -> indices [96, 97, 110, 111]
        let mut frame_b = frame_a.clone();
        for p in [96usize, 97, 110, 111] {
            frame_b[p * h] = 0.0;
            frame_b[p * h + 1] = 1.0; // e1 (cos dist 1.0, mean = 4/112 < 0.44, top4 = 1.0 >= 0.84)
        }

        let mut enc = VideoStreamEncoder::new(VideoStreamConfig::nano_pixtral_default()).unwrap();
        let seq = [&frame_a, &frame_a, &frame_b, &frame_b, &frame_a, &frame_a];
        let mut kinds = Vec::with_capacity(6);
        for (idx, frame) in seq.iter().enumerate() {
            let dec = enc.step(frame, grid, h).unwrap();
            match &dec {
                VideoFrameDecision::Keyframe { .. } => kinds.push("K"),
                VideoFrameDecision::Dropped { .. } => kinds.push("drop"),
                VideoFrameDecision::Delta {
                    changed_indices,
                    centroid_uv,
                    delta_cos_dist,
                    mean_cos_dist,
                    ..
                } => {
                    kinds.push("D");
                    // Astra 6a1c7995: bottom-right indices & exact centroid (13/14, 7/8) must survive Top4 sorting!
                    assert_eq!(changed_indices, &vec![96, 97, 110, 111], "frame {idx} indices");
                    assert!((centroid_uv.0 - 13.0 / 14.0).abs() < 1e-5, "u={}", centroid_uv.0);
                    assert!((centroid_uv.1 - 7.0 / 8.0).abs() < 1e-5, "v={}", centroid_uv.1);
                    assert!((delta_cos_dist - 1.0).abs() < 1e-5);
                    assert!((mean_cos_dist - 4.0 / 112.0).abs() < 1e-5);
                }
            }
        }
        // Pisib c8128e65: Delta promotes prev_ref so 2nd B drops and return to A emits departure Delta!
        assert_eq!(kinds, vec!["K", "drop", "D", "drop", "D", "drop"]);
    }
}
