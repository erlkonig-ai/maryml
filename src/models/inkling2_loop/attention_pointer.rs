//! Zero-shot Pass-0 attention pointing for frozen Inkling 2 Mini.
//!
//! Shared vision-to-coordinate seam for both physical robot gaze (Compass
//! `4c2c4978`) and computer-screen UI pointing (Compass `63ce11db`) using only
//! `MiniModel::open_pass0_only` (`18/48` visits, zero extra weights, zero
//! sampled tokens).
//!
//! Grounded in Wiki `433d0d62` (real Reachy desk gaze) and Wiki `f9391413`
//! (1280x720 desktop UI grounding, probe `origin/lane/ui-foveal-pointer-20261215`
//! `25dae810`):
//! * Subtracting a once-per-screen query-independent neutral Pass-0 baseline
//!   (`mass(cue) - mass("Describe this screen.")`) removes flat-border / `row=0`
//!   ViT register sinks and unlocks `L17_p0` as a sharp local pointer while
//!   `Pass0(3v)` delta peak from the exact same forward pass serves as an
//!   absent-target hold gate (`95.3%` exact BBoxHit / `20.3 px` med error /
//!   `0.9976` AbsAUC / `0.0%` FA\@90R at `960x560` in `105 ms`; `98.4%` exact
//!   BBoxHit / `100.0%` identical-grey `MonoBBox` at `1280x720` in `158 ms`
//!   across 16 simultaneous competing controls).
//! * Without a neutral baseline (e.g. fast real-time moving camera frames),
//!   average all three Pass-0 visits (`Pass0(3v)`) with `centroid_rel_threshold = 0.25`.

use anyhow::{Result, ensure};

/// Configuration for [`readout_pass0_visits`] and [`MiniModel::pass0_point_with_baseline`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionPointerConfig {
    /// Relative peak floor in `(0.0, 1.0]` for the `3x3` local centroid around
    /// the maximum patch (`0.60` for tight UI buttons/controls; `0.25` for broad
    /// physical gaze targets; `1.0` for pure argmax).
    pub centroid_rel_threshold: f32,
    /// When `true` and a neutral baseline is supplied, compute `(u, v)` from
    /// neutral-subtracted `L17_p0` while still computing `peak_p0_mass` from
    /// neutral-subtracted `Pass0(3v)` for absent-target gating. Without a
    /// baseline, falls back to `Pass0(3v)` to avoid raw `L17_p0` flat-canvas sinks.
    pub prefer_l17_with_baseline: bool,
}

impl Default for AttentionPointerConfig {
    fn default() -> Self {
        Self::ui_default()
    }
}

impl AttentionPointerConfig {
    /// Tight UI-control preset (`0.60x max` local centroid + neutral-subtracted `L17_p0`).
    pub const fn ui_default() -> Self {
        Self {
            centroid_rel_threshold: 0.60,
            prefer_l17_with_baseline: true,
        }
    }

    /// Broad physical-object gaze preset (`0.25x max` local centroid).
    pub const fn gaze_default() -> Self {
        Self {
            centroid_rel_threshold: 0.25,
            prefer_l17_with_baseline: true,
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
    /// Peak patch mass (or neutral-subtracted delta peak) across `Pass0(3v)` —
    /// primary absent-target hold signal (`> 0.99` AUROC on labeled UI controls).
    pub peak_p0_mass: f32,
    /// Peak patch mass (or neutral-subtracted delta peak) on `L17_p0`.
    pub peak_l17_mass: f32,
    /// Sum of patch mass (or positive delta mass) across `Pass0(3v)`.
    pub total_p0_mass: f32,
    pub grid: (usize, usize),
}

/// Cached once-per-frame ViT projection + query-independent Pass-0 neutral
/// attention maps (`Pass0(3v)` mean and `L17_p0`) for fast multi-cue pointing
/// on the same frame without re-running the ViT or neutral baseline.
#[derive(Clone, Debug)]
pub struct Pass0NeutralBaseline {
    pub grid: (usize, usize),
    pub image_width: usize,
    pub image_height: usize,
    pub tile_px: usize,
    pub feats: Vec<f32>,
    pub p0_mean_map: Vec<f32>,
    pub l17_map: Vec<f32>,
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

/// Pure readout from `(p0_mean_map, l17_map)` (and optional neutral baseline
/// `(neutral_p0, neutral_l17)`) into an [`AttentionPoint`].
pub fn readout_pass0_maps(
    p0_mean_map: &[f32],
    l17_map: &[f32],
    neutral_maps: Option<(&[f32], &[f32])>,
    grid: (usize, usize),
    image_size: Option<(usize, usize, usize)>,
    cfg: AttentionPointerConfig,
) -> Result<AttentionPoint> {
    cfg.validate()?;
    let n = grid.0.saturating_mul(grid.1);
    ensure!(
        n > 0 && p0_mean_map.len() == n && l17_map.len() == n,
        "map lengths ({}, {}) must match grid {grid:?} ({n})",
        p0_mean_map.len(),
        l17_map.len()
    );

    let (eff_p0, eff_l17, use_l17) = match neutral_maps {
        Some((np0, nl17)) => (
            neutral_subtract_map(p0_mean_map, np0)?,
            neutral_subtract_map(l17_map, nl17)?,
            cfg.prefer_l17_with_baseline,
        ),
        None => (p0_mean_map.to_vec(), l17_map.to_vec(), false),
    };

    let peak_p0_mass = eff_p0.iter().copied().fold(0.0f32, f32::max);
    let total_p0_mass: f32 = eff_p0.iter().copied().sum();
    let peak_l17_mass = eff_l17.iter().copied().fold(0.0f32, f32::max);

    let loc_map = if use_l17 { &eff_l17 } else { &eff_p0 };
    let (u, v, _, _) = centroid_3x3_local(loc_map, grid, image_size, cfg.centroid_rel_threshold)?;

    Ok(AttentionPoint {
        u,
        v,
        peak_p0_mass,
        peak_l17_mass,
        total_p0_mass,
        grid,
    })
}

#[cfg(feature = "inkling2-session")]
mod gpu {
    use std::sync::Arc;

    use anyhow::{Context, Result, anyhow, ensure};

    use super::{AttentionPoint, AttentionPointerConfig, Pass0NeutralBaseline, readout_pass0_maps};
    use crate::models::inkling2_loop::chat::Marker;
    use crate::models::inkling2_loop::session::{AttnVisitMass, MiniModel};
    use crate::models::inkling2_loop::vision_input::ImageTokens;

    fn split_p0_and_l17(visits: &[AttnVisitMass], n_tok: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(!visits.is_empty(), "probe_image_attention_pass0 returned 0 visits");
        let mut p0_mean = vec![0.0f32; n_tok];
        let mut l17 = None;
        for v in visits {
            ensure!(
                v.mean_head_mass.len() == n_tok,
                "visit L{} p{} mass len {} != expected {n_tok}",
                v.layer,
                v.pass,
                v.mean_head_mass.len()
            );
            for (d, &s) in p0_mean.iter_mut().zip(&v.mean_head_mass) {
                *d += s;
            }
            if v.layer == 17 {
                l17 = Some(v.mean_head_mass.clone());
            }
        }
        let inv = 1.0 / visits.len() as f32;
        for x in &mut p0_mean {
            *x *= inv;
        }
        let l17_map = l17.unwrap_or_else(|| p0_mean.clone());
        Ok((p0_mean, l17_map))
    }

    fn run_pass0_maps_on_feats(
        model: &Arc<MiniModel>,
        feats: &[f32],
        n_tok: usize,
        prompt_text: &str,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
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

        let visits = model.probe_image_attention_pass0(&ids, feats, key_start..key_end, q_start..q_end)?;
        split_p0_and_l17(&visits, n_tok)
    }

    impl MiniModel {
        /// Project an image once through the frozen ViT and capture its
        /// query-independent Pass-0 neutral baseline (`"Describe this screen."`
        /// or `"Describe this image."`) for reuse across multiple cues on the
        /// same frame via [`Self::pass0_point_with_baseline`].
        pub fn pass0_neutral_baseline(
            self: &Arc<Self>,
            image: &ImageTokens,
            image_width: usize,
            image_height: usize,
            neutral_prompt: &str,
        ) -> Result<Pass0NeutralBaseline> {
            let geom = self.vision_geometry()?;
            let tile_px = geom.native_patch * geom.merge;
            let mut projs = self
                .project_images(std::slice::from_ref(image))
                .context("project image for Pass-0 neutral baseline")?;
            let feats = projs
                .pop()
                .ok_or_else(|| anyhow!("project_images returned empty"))?
                .values;
            let n_tok = image.grid.0 * image.grid.1;
            let (p0_mean_map, l17_map) =
                run_pass0_maps_on_feats(self, &feats, n_tok, neutral_prompt)?;
            Ok(Pass0NeutralBaseline {
                grid: image.grid,
                image_width,
                image_height,
                tile_px,
                feats,
                p0_mean_map,
                l17_map,
            })
        }

        /// Locate a natural-language cue prompt (e.g. `"Locate the blue POST button on this screen."`)
        /// on a cached [`Pass0NeutralBaseline`] in a single Pass-0 forward pass
        /// (skipping ViT re-projection and subtracting static register sinks).
        pub fn pass0_point_with_baseline(
            self: &Arc<Self>,
            baseline: &Pass0NeutralBaseline,
            cue_prompt: &str,
            cfg: AttentionPointerConfig,
        ) -> Result<AttentionPoint> {
            let n_tok = baseline.grid.0 * baseline.grid.1;
            let (p0_mean_map, l17_map) =
                run_pass0_maps_on_feats(self, &baseline.feats, n_tok, cue_prompt)?;
            readout_pass0_maps(
                &p0_mean_map,
                &l17_map,
                Some((&baseline.p0_mean_map, &baseline.l17_map)),
                baseline.grid,
                Some((baseline.image_width, baseline.image_height, baseline.tile_px)),
                cfg,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_subtraction_removes_row0_register_sink_and_locks_onto_target() {
        let grid = (6, 10);
        let n = 60;
        let mut neutral_p0 = vec![0.005f32; n];
        let mut neutral_l17 = vec![0.005f32; n];
        // Strong static register sink on row 0, col 3
        neutral_p0[3] = 0.080;
        neutral_l17[3] = 0.140;

        // Cue map keeps the static sink at row 0, col 3, while raising real target at row 4, col 8
        let mut cue_p0 = neutral_p0.clone();
        let mut cue_l17 = neutral_l17.clone();
        cue_p0[4 * 10 + 8] = 0.065; // weaker than raw 0.080 sink!
        cue_l17[4 * 10 + 8] = 0.110; // weaker than raw 0.140 sink!

        // Without neutral baseline, raw Pass0 gets pulled onto the row=0 register sink (v ~ 0.083)
        let raw_pt = readout_pass0_maps(
            &cue_p0,
            &cue_l17,
            None,
            grid,
            None,
            AttentionPointerConfig::ui_default(),
        )
        .unwrap();
        assert!(raw_pt.v < 0.25, "expected raw sink hijack near top, got v={}", raw_pt.v);

        // With neutral baseline, sink cancels to 0.0 and L17_p0 locks cleanly onto (row=4, col=8)
        let nsub_pt = readout_pass0_maps(
            &cue_p0,
            &cue_l17,
            Some((&neutral_p0, &neutral_l17)),
            grid,
            None,
            AttentionPointerConfig::ui_default(),
        )
        .unwrap();
        assert!((nsub_pt.u - 0.85).abs() < 1e-4, "expected u=0.85, got {}", nsub_pt.u);
        assert!((nsub_pt.v - 0.75).abs() < 1e-4, "expected v=0.75, got {}", nsub_pt.v);
        assert!((nsub_pt.peak_p0_mass - 0.060).abs() < 1e-5);
        assert!((nsub_pt.peak_l17_mass - 0.105).abs() < 1e-5);
    }

    #[test]
    fn tight_vs_broad_centroid_threshold_controls_neighbor_pull() {
        let grid = (6, 10);
        let mut scores = vec![0.0f32; 60];
        // Peak at (r=2, c=5) = 0.10, weaker neighbor at (r=2, c=6) = 0.04
        scores[2 * 10 + 5] = 0.10;
        scores[2 * 10 + 6] = 0.04;

        let (u_broad, _, _, _) = centroid_3x3_local(&scores, grid, None, 0.25).unwrap();
        let (u_tight, _, _, _) = centroid_3x3_local(&scores, grid, None, 0.60).unwrap();
        // Broad (0.25*0.10 = 0.025) includes 0.04 neighbor -> shifts right past 0.55
        assert!(u_broad > 0.57, "broad u={u_broad}");
        // Tight (0.60*0.10 = 0.060) excludes 0.04 neighbor -> stays exact on cell center 0.55
        assert!((u_tight - 0.55).abs() < 1e-5, "tight u={u_tight}");
    }

    #[test]
    fn padded_tile_mapping_corrects_non_multiple_dimensions() {
        // 384x224 padded to 400x240 (6x10 grid with tile=40)
        let mut scores = vec![0.0f32; 60];
        scores[0] = 1.0; // center of cell (0,0) is pixel (20, 20)
        let (u, v, _, _) = centroid_3x3_local(&scores, (6, 10), Some((384, 224, 40)), 0.60).unwrap();
        assert!((u - 20.0 / 384.0).abs() < 1e-5);
        assert!((v - 20.0 / 224.0).abs() < 1e-5);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(AttentionPointerConfig {
            centroid_rel_threshold: 0.0,
            prefer_l17_with_baseline: true,
        }
        .validate()
        .is_err());
        assert!(neutral_subtract_map(&[1.0], &[1.0, 2.0]).is_err());
        assert!(centroid_3x3_local(&[f32::NAN; 4], (2, 2), None, 0.60).is_err());
    }
}
