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

/// Readout head selection for [`readout_pass0_visits_with_head`] and
/// [`MiniModel::pass0_point_with_baseline`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionReadout {
    /// Equal-thirds causal-aligned Pass-0 mean `(shift(L5) + shift(L11) + L17) / 3`.
    /// Default for text-labeled UI controls (`Real7` `93.3%` in `Fov2x`) and physical gaze.
    CausalPass0,
    /// Single visual-semantic super-head `shift(L11_h01)` (zero extra FLOPs).
    /// Specialized for unlabeled monochrome SVG icon toolbars (`Toolbar8` `92.2%` single-pass /
    /// `95.3%` `Fov2x` with `0` wrong-button clicks; `9035cc2d`).
    IconHeadL11H01,
}

/// Configuration for [`readout_pass0_visits`], [`readout_pass0_visits_with_head`], and
/// [`MiniModel::pass0_point_with_baseline`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionPointerConfig {
    /// Relative peak floor in `(0.0, 1.0]` for the `3x3` local centroid around
    /// the maximum patch (`0.40` for UI buttons/controls; `0.25` for broad
    /// physical gaze targets; `1.0` for pure argmax).
    pub centroid_rel_threshold: f32,
    /// Which Pass-0 attention map drives `(u, v)` localization (`CausalPass0` by default).
    pub readout: AttentionReadout,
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
            readout: AttentionReadout::CausalPass0,
        }
    }

    /// Unlabeled monochrome SVG icon preset (`0.40x max` `3x3` local centroid on `L11_h01`).
    pub const fn ui_icon_default() -> Self {
        Self {
            centroid_rel_threshold: 0.40,
            readout: AttentionReadout::IconHeadL11H01,
        }
    }

    /// Broad physical-object gaze preset (`0.25x max` `3x3` local centroid).
    pub const fn gaze_default() -> Self {
        Self {
            centroid_rel_threshold: 0.25,
            readout: AttentionReadout::CausalPass0,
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

/// Hard visual-token budget for single-pass desktop UI grounding (`27x48 = 1,296`
/// tiles = `1920x1080` at `16:9` with `40 px` tiles). Replaces 2-stage foveal cropping
/// with higher localization accuracy (`206/219` direct native, `100%` on `Toolbar8` &
/// `MenuBar2`, `90.6%` on packed `28x28` toolbars), zero Stage-2 `row=0` sinks, and
/// ~`1.9x` lower multi-query latency (`~505 ms` fresh 1Q, `~150 ms` per extra query).
pub const DEFAULT_UI_TARGET_TOKENS: usize = 1_296;

/// 10-fold & 8-fold set-grouped CV (`<= 5%` train FA, hard `<= 1,296`-token budget)
/// median `L5` threshold for [`PresenceGate::dual_default`].
pub const DEFAULT_DUAL_PRESENCE_L5: f32 = 0.008_848_0;
/// 10-fold & 8-fold set-grouped CV (`<= 5%` train FA, hard `<= 1,296`-token budget)
/// median `L11_h01` threshold for [`PresenceGate::dual_default`].
pub const DEFAULT_DUAL_PRESENCE_L11_H01: f32 = 0.059_096_9;
/// 10-fold & 8-fold set-grouped CV (`<= 3%` train FA, hard `<= 1,296`-token budget)
/// median `L5` threshold for [`PresenceGate::dual_strict`].
pub const STRICT_DUAL_PRESENCE_L5: f32 = 0.011_414_9;
/// 10-fold & 8-fold set-grouped CV (`<= 3%` train FA, hard `<= 1,296`-token budget)
/// median `L11_h01` threshold for [`PresenceGate::dual_strict`].
pub const STRICT_DUAL_PRESENCE_L11_H01: f32 = 0.072_263_4;

/// Target-presence gate evaluated on an [`AttentionPoint`] returned by single-pass
/// Pass-0 pointing (zero extra FLOPs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PresenceGate {
    /// Always accept the returned point (localization-only mode).
    None,
    /// Accept when `peak_l5_mass >= min_l5` (text-labeled controls).
    MinL5(f32),
    /// Accept when `peak_l5_mass >= min_l5 || peak_l11_h01_mass >= min_l11_h01`.
    /// Covers both text-labeled controls (`L5`) and unlabeled monochrome icons (`L11_h01`)
    /// in one zero-extra-FLOP Pass-0 run (`180/203 = 88.7%` 10-fold & 8-fold CV gated hits
    /// with `0` wrong-button clicks at `<= 5%` train FA; `16/16` held-out `MenuBar2` at
    /// `0/8` FA).
    Dual { min_l5: f32, min_l11_h01: f32 },
}

impl PresenceGate {
    /// High-availability `<= 1,296`-token dual preset (`<= 5%` train FA CV median:
    /// `L5 >= 0.0088480 || L11_h01 >= 0.0590969`; `88.7%` CV gated hits, `0` GWB).
    pub const fn dual_default() -> Self {
        Self::Dual {
            min_l5: DEFAULT_DUAL_PRESENCE_L5,
            min_l11_h01: DEFAULT_DUAL_PRESENCE_L11_H01,
        }
    }

    /// Strict low-FA `<= 1,296`-token dual preset (`<= 3%` train FA CV median:
    /// `L5 >= 0.0114149 || L11_h01 >= 0.0722634`; `4.3%` held-out FA in both 10-fold
    /// and strict 8-fold set-grouped CV, `0` GWB).
    pub const fn dual_strict() -> Self {
        Self::Dual {
            min_l5: STRICT_DUAL_PRESENCE_L5,
            min_l11_h01: STRICT_DUAL_PRESENCE_L11_H01,
        }
    }

    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::None => Ok(()),
            Self::MinL5(t) => {
                ensure!(t.is_finite() && t >= 0.0, "min_l5 ({t}) must be finite and >= 0");
                Ok(())
            }
            Self::Dual { min_l5, min_l11_h01 } => {
                ensure!(
                    min_l5.is_finite() && min_l5 >= 0.0 && min_l11_h01.is_finite() && min_l11_h01 >= 0.0,
                    "dual thresholds ({min_l5}, {min_l11_h01}) must be finite and >= 0"
                );
                Ok(())
            }
        }
    }

    /// Return `true` if `pt` satisfies this presence gate.
    pub fn is_present(&self, pt: &AttentionPoint) -> bool {
        match *self {
            Self::None => true,
            Self::MinL5(min_l5) => pt.peak_l5_mass >= min_l5,
            Self::Dual { min_l5, min_l11_h01 } => pt.is_present_dual(min_l5, min_l11_h01),
        }
    }
}

/// Zero-extra-FLOP 6-head Pass-0 presence/polarity cluster (`(layer, head_idx)` in
/// `AttnVisitMass::per_head_mass`), selected strictly via 4-fold Leave-One-Icon-Class-Out
/// (`LOCO`) on minimal-pair Firefox icons (`OOS_AUC = 0.9225`, `961d8e99`) and verified
/// zero-shot at the fixed `CausalPass0` point on unmodified full-screen apps (`Real7`:
/// `PA AUC = 0.9738`, `HA AUC = 0.9714` vs `0.9446` global `L5`, `f23520f4`) and `IconOnly`
/// (`HA AUC = 0.8662` vs `0.7425` global `L5`; `PA AUC = 0.9201` vs `0.9618` at `CP0`).
/// Exposed as an observation field on [`AttentionPoint`]; thresholds are calibrated separately.
/// All six heads sit in `L05`/`L11` and share causal lag-1 alignment.
pub const PASS0_PRESENCE_CLUSTER_HEADS: [(usize, usize); 6] = [
    (5, 13),
    (5, 14),
    (5, 20),
    (11, 0),
    (11, 1),
    (11, 7),
];

/// Output of one Pass-0 attention pointing step in normalized `[0, 1]^2` image
/// coordinates (`u`: left->right, `v`: top->bottom) plus absent-target hold signals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionPoint {
    pub u: f32,
    pub v: f32,
    /// Peak patch mass (or neutral-subtracted delta peak) on the active readout map
    /// (`CausalPass0` or `IconHeadL11H01`).
    pub peak_p0_mass: f32,
    /// Peak patch mass (or neutral-subtracted delta peak) on `L5 p0` — sharp
    /// absent-target hold signal on text-labeled real apps/browsers (`0.9638`–`0.9824` AUROC).
    pub peak_l5_mass: f32,
    /// Peak patch mass (or neutral-subtracted delta peak) on single head `L11_h01` — sharp
    /// absent-target hold signal on unlabeled monochrome SVG icons (`0.9912` AUROC on
    /// theme+phrase-balanced `Toolbar8`, `0.9287` on packed `28x28` `Packed8`). Zero when
    /// constructed from layer-mean maps only without per-head `L11_h01`.
    pub peak_l11_h01_mass: f32,
    /// Mean `3x3` colocated patch max around `(u, v)` of the six neutral-subtracted,
    /// lag-1-aligned [`PASS0_PRESENCE_CLUSTER_HEADS`] (`L05_h13/14/20`, `L11_h00/01/07`).
    /// Zero when constructed without per-head cluster maps.
    pub coloc_top6_mass: f32,
    /// Peak patch mass (or neutral-subtracted delta peak) on `L17 p0`.
    pub peak_l17_mass: f32,
    /// Sum of patch mass (or positive delta mass) across the active readout map.
    pub total_p0_mass: f32,
    pub grid: (usize, usize),
}

impl AttentionPoint {
    /// Zero-extra-FLOP dual presence test (`peak_l5_mass >= min_l5 || peak_l11_h01_mass >= min_l11_h01`)
    /// combining early lexical/OCR presence (`L5`) with visual-semantic glyph presence (`L11_h01`).
    pub fn is_present_dual(&self, min_l5: f32, min_l11_h01: f32) -> bool {
        self.peak_l5_mass >= min_l5 || self.peak_l11_h01_mass >= min_l11_h01
    }
}

/// Cached once-per-frame ViT projection + query-independent Pass-0 neutral
/// attention maps (`L5 p0`, `L11 p0`, `L11_h01 p0`, `L17 p0`, plus the six
/// [`PASS0_PRESENCE_CLUSTER_HEADS`]) for fast multi-cue pointing on the same
/// frame without re-running the ViT or neutral baseline.
#[derive(Clone, Debug)]
pub struct Pass0NeutralBaseline {
    pub grid: (usize, usize),
    pub image_width: usize,
    pub image_height: usize,
    pub tile_px: usize,
    pub feats: Vec<f32>,
    pub l5_map: Vec<f32>,
    pub l11_map: Vec<f32>,
    pub l11_h01_map: Vec<f32>,
    pub l17_map: Vec<f32>,
    pub top6_maps: [Vec<f32>; 6],
}

/// Maximum value inside the `3x3` patch neighborhood centered on normalized `(u, v)`
/// on a `grid = (rows, cols)` attention map.
pub fn coloc_3x3_max(map: &[f32], grid: (usize, usize), u: f32, v: f32) -> Result<f32> {
    let (rows, cols) = grid;
    let n = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("grid {grid:?} overflow"))?;
    ensure!(
        n > 0 && map.len() == n,
        "map len {} must match non-empty grid {grid:?} ({n})",
        map.len()
    );
    ensure!(u.is_finite() && v.is_finite(), "u ({u}) and v ({v}) must be finite");
    let c0 = (u * cols as f32).floor().clamp(0.0, (cols - 1) as f32) as isize;
    let r0 = (v * rows as f32).floor().clamp(0.0, (rows - 1) as f32) as isize;
    let mut best = f32::NEG_INFINITY;
    for dr in -1..=1 {
        let r = r0 + dr;
        if r < 0 || r >= rows as isize {
            continue;
        }
        for dc in -1..=1 {
            let c = c0 + dc;
            if c < 0 || c >= cols as isize {
                continue;
            }
            best = best.max(map[(r as usize) * cols + (c as usize)]);
        }
    }
    Ok(best)
}

/// Mean `3x3` colocated mass at `(u, v)` across the six neutral-subtracted,
/// lag-1-aligned [`PASS0_PRESENCE_CLUSTER_HEADS`] maps.
///
/// Evaluates only the at-most-9 raster-aligned cells `min(r * cols + c + 1, n - 1)`
/// around `(u, v)` per head with zero heap allocations, producing bit-identical
/// results to full neutral subtraction + [`shift_causal_lag_1`] + [`coloc_3x3_max`].
pub fn coloc_cluster_mass(
    cue_heads: &[&[f32]; 6],
    neutral_heads: Option<&[&[f32]; 6]>,
    grid: (usize, usize),
    u: f32,
    v: f32,
) -> Result<f32> {
    let (rows, cols) = grid;
    let n = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("grid {grid:?} overflow"))?;
    ensure!(n > 0, "grid {grid:?} must be non-empty");
    ensure!(
        u.is_finite() && v.is_finite(),
        "u ({u}) and v ({v}) must be finite"
    );
    for i in 0..6 {
        ensure!(
            cue_heads[i].len() == n,
            "cue_heads[{i}] len {} must match grid {grid:?} ({n})",
            cue_heads[i].len()
        );
        if let Some(nh) = neutral_heads {
            ensure!(
                nh[i].len() == n,
                "neutral_heads[{i}] len {} must match grid {grid:?} ({n})",
                nh[i].len()
            );
        }
    }
    let c0 = (u * cols as f32).floor().clamp(0.0, (cols - 1) as f32) as isize;
    let r0 = (v * rows as f32).floor().clamp(0.0, (rows - 1) as f32) as isize;
    let r_lo = (r0 - 1).max(0) as usize;
    let r_hi = (r0 + 1).min(rows as isize - 1) as usize;
    let c_lo = (c0 - 1).max(0) as usize;
    let c_hi = (c0 + 1).min(cols as isize - 1) as usize;
    let mut sum = 0.0f32;
    for i in 0..6 {
        let cue = cue_heads[i];
        let neut = neutral_heads.map(|nh| nh[i]);
        let mut best = f32::NEG_INFINITY;
        for r in r_lo..=r_hi {
            let row_base = r * cols;
            for c in c_lo..=c_hi {
                let idx = row_base + c;
                let src = if idx + 1 < n { idx + 1 } else { idx };
                let val = match neut {
                    Some(nh) => (cue[src] - nh[src]).max(0.0),
                    None => cue[src],
                };
                best = best.max(val);
            }
        }
        sum += best;
    }
    Ok(sum / 6.0)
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
    readout_pass0_visits_with_head(
        l5_map,
        l11_map,
        l17_map,
        None,
        neutral_maps,
        None,
        grid,
        image_size,
        cfg,
    )
}

/// Pure readout from `(l5_map, l11_map, l17_map)` plus optional single super-head `l11_h01_map`
/// (and optional neutral baselines) into an [`AttentionPoint`].
///
/// Populates `peak_l11_h01_mass` whenever `l11_h01_map` is supplied (zero extra FLOPs from
/// `AttnVisitMass::per_head_mass[1]`), and routes `(u, v)` through `L11_h01` when
/// `cfg.readout == AttentionReadout::IconHeadL11H01`.
#[allow(clippy::too_many_arguments)]
pub fn readout_pass0_visits_with_head(
    l5_map: &[f32],
    l11_map: &[f32],
    l17_map: &[f32],
    l11_h01_map: Option<&[f32]>,
    neutral_maps: Option<(&[f32], &[f32], &[f32])>,
    neutral_l11_h01: Option<&[f32]>,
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

    let eff_h01_shifted = match l11_h01_map {
        Some(h01) => {
            ensure!(
                h01.len() == n,
                "l11_h01_map length {} must match grid {grid:?} ({n})",
                h01.len()
            );
            let sub = match neutral_l11_h01 {
                Some(nh01) => neutral_subtract_map(h01, nh01)?,
                None => h01.to_vec(),
            };
            Some(shift_causal_lag_1(&sub))
        }
        None => {
            ensure!(
                cfg.readout != AttentionReadout::IconHeadL11H01,
                "IconHeadL11H01 readout requires l11_h01_map"
            );
            None
        }
    };

    let peak_l5_mass = eff_l5.iter().copied().fold(0.0f32, f32::max);
    let peak_l17_mass = eff_l17.iter().copied().fold(0.0f32, f32::max);
    let peak_l11_h01_mass = eff_h01_shifted
        .as_deref()
        .map_or(0.0f32, |m| m.iter().copied().fold(0.0f32, f32::max));

    let active_map = match cfg.readout {
        AttentionReadout::CausalPass0 => causal_aligned_pass0_map(&eff_l5, &eff_l11, &eff_l17)?,
        AttentionReadout::IconHeadL11H01 => eff_h01_shifted.unwrap(),
    };
    let (u, v, peak_p0_mass, total_p0_mass) =
        centroid_3x3_local(&active_map, grid, image_size, cfg.centroid_rel_threshold)?;

    Ok(AttentionPoint {
        u,
        v,
        peak_p0_mass,
        peak_l5_mass,
        peak_l11_h01_mass,
        coloc_top6_mass: 0.0,
        peak_l17_mass,
        total_p0_mass,
        grid,
    })
}

/// Aspect-preserving hard-budget scaler: finds the largest scale `<= max_scale`
/// over integer tile row counts `r` (`c = max_tokens / r`) such that
/// `ceil(out_w / tile_px) * ceil(out_h / tile_px) <= max_tokens` strictly.
pub fn target_dims_for_token_budget(
    orig_w: usize,
    orig_h: usize,
    tile_px: usize,
    max_tokens: usize,
    max_scale: f64,
) -> Result<(usize, usize)> {
    ensure!(
        orig_w > 0 && orig_h > 0 && tile_px > 0 && max_tokens > 0,
        "token-budget scaling requires non-zero dims ({orig_w}x{orig_h}), tile_px ({tile_px}), and max_tokens ({max_tokens})"
    );
    ensure!(
        max_scale.is_finite() && max_scale > 0.0,
        "max_scale ({max_scale}) must be finite and > 0"
    );
    let mut best_scale = 0.0f64;
    let mut best_dims = None;
    for r in 1..=max_tokens {
        let c = max_tokens / r;
        if c == 0 {
            continue;
        }
        let max_h = (r * tile_px) as f64;
        let max_w = (c * tile_px) as f64;
        let s = (max_w / orig_w as f64)
            .min(max_h / orig_h as f64)
            .min(max_scale);
        if s > best_scale {
            let w = ((orig_w as f64 * s).floor() as usize).clamp(1, c * tile_px);
            let h = ((orig_h as f64 * s).floor() as usize).clamp(1, r * tile_px);
            if w.div_ceil(tile_px) * h.div_ceil(tile_px) <= max_tokens {
                best_scale = s;
                best_dims = Some((w, h));
            }
        }
    }
    best_dims.ok_or_else(|| {
        anyhow::anyhow!(
            "cannot fit {orig_w}x{orig_h} into max_tokens={max_tokens} at tile_px={tile_px}"
        )
    })
}

/// Bilinearly resize a full `Rgb8` screen buffer from `(src_w, src_h)` to
/// `(out_w, out_h)` with zero external image-crate dependency.
pub fn resize_rgb8_bilinear(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
) -> Result<Vec<u8>> {
    ensure!(
        src_w > 0 && src_h > 0 && out_w > 0 && out_h > 0,
        "resize requires non-zero dimensions ({src_w}x{src_h} -> {out_w}x{out_h})"
    );
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| anyhow::anyhow!("source dimensions {src_w}x{src_h} overflow"))?;
    ensure!(
        src_rgb.len() == expected,
        "src_rgb length {} does not match {}x{}x3",
        src_rgb.len(),
        src_w,
        src_h
    );
    if out_w == src_w && out_h == src_h {
        return Ok(src_rgb.to_vec());
    }
    let out_len = out_w
        .checked_mul(out_h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| anyhow::anyhow!("output dimensions {out_w}x{out_h} overflow"))?;
    let mut out = vec![0u8; out_len];
    for oy in 0..out_h {
        let sy = (((oy as f32 + 0.5) / out_h as f32) * src_h as f32 - 0.5)
            .clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        for ox in 0..out_w {
            let sx = (((ox as f32 + 0.5) / out_w as f32) * src_w as f32 - 0.5)
                .clamp(0.0, (src_w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let dst = (oy * out_w + ox) * 3;
            let i00 = (y0 * src_w + x0) * 3;
            let i01 = (y0 * src_w + x1) * 3;
            let i10 = (y1 * src_w + x0) * 3;
            let i11 = (y1 * src_w + x1) * 3;
            for c in 0..3 {
                let top = src_rgb[i00 + c] as f32 * (1.0 - fx) + src_rgb[i01 + c] as f32 * fx;
                let bot = src_rgb[i10 + c] as f32 * (1.0 - fx) + src_rgb[i11 + c] as f32 * fx;
                out[dst + c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(out)
}

/// Result of target-blind [`decide_ui_click`] / [`MiniModel::ground_ui_click`].
/// Always retains the underlying [`AttentionPoint`] (including `(u, v)`) even when
/// `accepted == false` so callers and audits can inspect abstained destinations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiClickGround {
    pub pt: AttentionPoint,
    pub accepted: bool,
}

/// Apply `gate` to a grounded Pass-0 [`AttentionPoint`] for a click action.
pub fn decide_ui_click(pt: AttentionPoint, gate: PresenceGate) -> Result<UiClickGround> {
    gate.validate()?;
    let accepted = gate.is_present(&pt);
    Ok(UiClickGround { pt, accepted })
}

/// Result of target-blind [`decide_ui_type`] / [`MiniModel::ground_ui_type`].
///
/// Consumes [`InputSnap::bbox_px`] strictly: even when `gate` accepts a visible
/// label at high `L5` (e.g. a removed input field), `bbox_px == None` returns
/// [`Self::AbstainedNoInputBox`] so the caller emits zero clicks and zero keystrokes
/// (preventing leaked characters into whatever field currently holds focus).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UiTypeOutcome {
    /// Presence gate passed AND a concrete horizontal input box was detected (`snap.bbox_px.is_some()`).
    Target { pt: AttentionPoint, snap: InputSnap },
    /// Presence gate rejected the cue before running pixel-box snapping.
    AbstainedPresence { pt: AttentionPoint },
    /// Presence gate passed, but no horizontal input box was found (`snap.bbox_px == None`).
    AbstainedNoInputBox { pt: AttentionPoint, snap: InputSnap },
}

impl UiTypeOutcome {
    /// Return normalized `(u, v)` click/focus coordinates only when safe to click & type.
    pub fn target_uv(&self) -> Option<(f32, f32)> {
        match *self {
            Self::Target { snap, .. } => Some((snap.u, snap.v)),
            Self::AbstainedPresence { .. } | Self::AbstainedNoInputBox { .. } => None,
        }
    }
}

/// Apply `gate` and [`snap_label_to_input_box`] to a grounded Pass-0 [`AttentionPoint`]
/// for a text-entry (`ui_type`) action.
pub fn decide_ui_type(
    pt: AttentionPoint,
    orig_rgb: &[u8],
    orig_w: usize,
    orig_h: usize,
    gate: PresenceGate,
) -> Result<UiTypeOutcome> {
    gate.validate()?;
    if !gate.is_present(&pt) {
        return Ok(UiTypeOutcome::AbstainedPresence { pt });
    }
    let snap = snap_label_to_input_box(orig_rgb, orig_w, orig_h, pt.u, pt.v)?;
    if snap.bbox_px.is_some() {
        Ok(UiTypeOutcome::Target { pt, snap })
    } else {
        Ok(UiTypeOutcome::AbstainedNoInputBox { pt, snap })
    }
}

#[cfg(feature = "inkling2-session")]
mod gpu {
    use std::sync::Arc;

    use anyhow::{Context, Result, anyhow, ensure};

    use super::{
        AttentionPoint, AttentionPointerConfig, PASS0_PRESENCE_CLUSTER_HEADS,
        Pass0NeutralBaseline, PresenceGate, UiClickGround, UiTypeOutcome, coloc_cluster_mass,
        decide_ui_click, decide_ui_type, readout_pass0_visits_with_head, resize_rgb8_bilinear,
        target_dims_for_token_budget,
    };
    use crate::models::inkling2_loop::chat::Marker;
    use crate::models::inkling2_loop::session::{AttnVisitMass, MiniModel};
    use crate::models::inkling2_loop::vision_input::ImageTokens;

    struct Pass0ExtractedMaps {
        l5: Vec<f32>,
        l11: Vec<f32>,
        l11_h01: Vec<f32>,
        l17: Vec<f32>,
        top6: [Vec<f32>; 6],
    }

    fn split_pass0_visits(
        visits: &[AttnVisitMass],
        n_tok: usize,
    ) -> Result<Pass0ExtractedMaps> {
        let mut l5 = None;
        let mut l11 = None;
        let mut l11_h01 = None;
        let mut l17 = None;
        let mut top6: [Option<Vec<f32>>; 6] = Default::default();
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
                11 => {
                    l11 = Some(v.mean_head_mass.clone());
                    let h01 = v
                        .per_head_mass
                        .get(1)
                        .ok_or_else(|| anyhow!("L11 p0 visit missing head 1"))?;
                    ensure!(
                        h01.len() == n_tok,
                        "L11_h01 mass len {} != expected {n_tok}",
                        h01.len()
                    );
                    l11_h01 = Some(h01.clone());
                }
                17 => l17 = Some(v.mean_head_mass.clone()),
                _ => {}
            }
            for (ci, &(cl, ch)) in PASS0_PRESENCE_CLUSTER_HEADS.iter().enumerate() {
                if v.layer == cl {
                    let hm = v
                        .per_head_mass
                        .get(ch)
                        .ok_or_else(|| anyhow!("L{cl} p0 visit missing head {ch}"))?;
                    ensure!(
                        hm.len() == n_tok,
                        "L{cl}_h{ch:02} mass len {} != expected {n_tok}",
                        hm.len()
                    );
                    top6[ci] = Some(hm.clone());
                }
            }
        }
        let mut top6_vec = Vec::with_capacity(6);
        for (i, slot) in top6.into_iter().enumerate() {
            let (cl, ch) = PASS0_PRESENCE_CLUSTER_HEADS[i];
            top6_vec.push(
                slot.ok_or_else(|| {
                    anyhow!("probe_image_attention_pass0 missing L{cl}_h{ch:02} visit")
                })?,
            );
        }
        let top6_arr: [Vec<f32>; 6] = top6_vec
            .try_into()
            .map_err(|_| anyhow!("expected 6 cluster head maps"))?;
        Ok(Pass0ExtractedMaps {
            l5: l5.ok_or_else(|| anyhow!("probe_image_attention_pass0 missing L5 p0 visit"))?,
            l11: l11.ok_or_else(|| anyhow!("probe_image_attention_pass0 missing L11 p0 visit"))?,
            l11_h01: l11_h01
                .ok_or_else(|| anyhow!("probe_image_attention_pass0 missing L11_h01 visit"))?,
            l17: l17.ok_or_else(|| anyhow!("probe_image_attention_pass0 missing L17 p0 visit"))?,
            top6: top6_arr,
        })
    }

    fn run_pass0_maps_on_feats(
        model: &Arc<MiniModel>,
        feats: &[f32],
        n_tok: usize,
        prompt_text: &str,
    ) -> Result<Pass0ExtractedMaps> {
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
            let extracted = run_pass0_maps_on_feats(self, &feats, n_tok, neutral_prompt)?;
            Ok(Pass0NeutralBaseline {
                grid: image.grid,
                image_width,
                image_height,
                tile_px,
                feats,
                l5_map: extracted.l5,
                l11_map: extracted.l11,
                l11_h01_map: extracted.l11_h01,
                l17_map: extracted.l17,
                top6_maps: extracted.top6,
            })
        }

        /// Run one Pass-0 query on a cached [`Pass0NeutralBaseline`] and return the raw
        /// `(l5, l11, l11_h01, l17)` cue attention maps for diagnostic inspection beside
        /// [`Self::pass0_point_with_baseline`].
        pub fn pass0_maps_with_baseline(
            self: &Arc<Self>,
            baseline: &Pass0NeutralBaseline,
            cue_prompt: &str,
        ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
            let n_tok = baseline.grid.0 * baseline.grid.1;
            let extracted = run_pass0_maps_on_feats(self, &baseline.feats, n_tok, cue_prompt)?;
            Ok((extracted.l5, extracted.l11, extracted.l11_h01, extracted.l17))
        }

        /// Locate a natural-language cue prompt (e.g. `"Locate the Save button."`)
        /// on a cached [`Pass0NeutralBaseline`] in a single Pass-0 forward pass
        /// (skipping ViT re-projection, subtracting static register sinks, aligning
        /// `L5`/`L11` by one causal raster token onto `L17`, and populating
        /// [`AttentionPoint::coloc_top6_mass`] via a zero-allocation `3x3` readout
        /// with no extra model forward pass).
        pub fn pass0_point_with_baseline(
            self: &Arc<Self>,
            baseline: &Pass0NeutralBaseline,
            cue_prompt: &str,
            cfg: AttentionPointerConfig,
        ) -> Result<AttentionPoint> {
            let n_tok = baseline.grid.0 * baseline.grid.1;
            let extracted = run_pass0_maps_on_feats(self, &baseline.feats, n_tok, cue_prompt)?;
            let mut pt = readout_pass0_visits_with_head(
                &extracted.l5,
                &extracted.l11,
                &extracted.l17,
                Some(&extracted.l11_h01),
                Some((&baseline.l5_map, &baseline.l11_map, &baseline.l17_map)),
                Some(&baseline.l11_h01_map),
                baseline.grid,
                Some((baseline.image_width, baseline.image_height, baseline.tile_px)),
                cfg,
            )?;
            let cue_refs: [&[f32]; 6] = std::array::from_fn(|i| extracted.top6[i].as_slice());
            let neut_refs: [&[f32]; 6] = std::array::from_fn(|i| baseline.top6_maps[i].as_slice());
            pt.coloc_top6_mass =
                coloc_cluster_mass(&cue_refs, Some(&neut_refs), baseline.grid, pt.u, pt.v)?;
            Ok(pt)
        }

        /// Single-pass hard-token-budget screen baseline (`max_tokens`, e.g.
        /// [`super::DEFAULT_UI_TARGET_TOKENS`] = `1,296`, `~1920x1080` at `16:9`):
        /// scales `orig_rgb` directly from native screen pixels without `1280`
        /// pre-downscaling, preprocesses, and captures the once-per-screen ViT
        /// projection + query-independent neutral Pass-0 baseline for reuse
        /// across multiple [`Self::pass0_point_with_baseline`] queries.
        pub fn pass0_screen_baseline_rgb8(
            self: &Arc<Self>,
            orig_rgb: &[u8],
            orig_w: usize,
            orig_h: usize,
            max_tokens: usize,
            neutral_prompt: &str,
        ) -> Result<Pass0NeutralBaseline> {
            let geom = self.vision_geometry()?;
            let tile_px = geom.tile();
            let (rw, rh) = target_dims_for_token_budget(orig_w, orig_h, tile_px, max_tokens, 2.0)?;
            let scaled = resize_rgb8_bilinear(orig_rgb, orig_w, orig_h, rw, rh)?;
            let raster = super::super::vision_input::Raster {
                width: rw,
                height: rh,
                pixels: super::super::vision_input::Pixels::Rgb8(&scaled),
            };
            let toks = super::super::vision_input::preprocess(geom, raster)
                .map_err(|e| anyhow!("screen preprocess: {e}"))?;
            let n_tok = toks.grid.0 * toks.grid.1;
            ensure!(
                n_tok <= max_tokens,
                "preprocessed grid {:?} ({n_tok} tokens) exceeded max_tokens ({max_tokens})",
                toks.grid
            );
            self.pass0_neutral_baseline(&toks, rw, rh, neutral_prompt)
        }

        /// Target-blind click grounding on a cached [`Pass0NeutralBaseline`]:
        /// runs one Pass-0 query and evaluates `gate`, always returning the
        /// underlying [`AttentionPoint`] alongside `accepted`.
        pub fn ground_ui_click(
            self: &Arc<Self>,
            baseline: &Pass0NeutralBaseline,
            cue_prompt: &str,
            cfg: AttentionPointerConfig,
            gate: PresenceGate,
        ) -> Result<UiClickGround> {
            gate.validate()?;
            let pt = self.pass0_point_with_baseline(baseline, cue_prompt, cfg)?;
            decide_ui_click(pt, gate)
        }

        /// Target-blind text-entry (`ui_type`) grounding on a cached [`Pass0NeutralBaseline`]:
        /// checks `gate` first, then runs [`super::snap_label_to_input_box`] on the native
        /// `orig_rgb` frame and returns [`UiTypeOutcome::Target`] only when a concrete
        /// horizontal input box (`snap.bbox_px.is_some()`) is present.
        #[allow(clippy::too_many_arguments)]
        pub fn ground_ui_type(
            self: &Arc<Self>,
            baseline: &Pass0NeutralBaseline,
            orig_rgb: &[u8],
            orig_w: usize,
            orig_h: usize,
            cue_prompt: &str,
            cfg: AttentionPointerConfig,
            gate: PresenceGate,
        ) -> Result<UiTypeOutcome> {
            gate.validate()?;
            let pt = self.pass0_point_with_baseline(baseline, cue_prompt, cfg)?;
            decide_ui_type(pt, orig_rgb, orig_w, orig_h, gate)
        }
    }
}

/// Outcome of [`snap_label_to_input_box`] for `ui_type`-style callers targeting an input field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputSnapOutcome {
    /// Query point already lay inside a detected horizontal input box — returned unchanged.
    AlreadyInside,
    /// Query point landed on a text label above a clean horizontal input box — snapped to box centre.
    SnappedBelowLabel,
    /// Query point landed on a text label to the left of a clean horizontal input box — snapped to box centre.
    SnappedRightOfLabel,
    /// No qualifying horizontal input box found nearby — returned unchanged.
    Unchanged,
}

/// Result of [`snap_label_to_input_box`] in normalized `[0, 1]^2` coordinates plus detected pixel box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InputSnap {
    pub u: f32,
    pub v: f32,
    pub outcome: InputSnapOutcome,
    /// Detected horizontal input box `[x0, y0, x1, y1]` in full-screen pixel coordinates, if any.
    pub bbox_px: Option<[usize; 4]>,
}

/// Pure-Rust, theme-agnostic (light & dark) pixel-geometry snapper for callers explicitly
/// targeting a text input field (e.g., `ui_type(label, text)`).
///
/// Frozen Pass-0 attention ([`MiniModel::pass0_screen_baseline_rgb8`] +
/// [`MiniModel::pass0_point_with_baseline`]) already hits filled or
/// placeholder-labeled inputs directly (`7/7` on `Real7`), but on completely blank unlabeled
/// inputs it attends to the external text label sitting directly above or to the left of the
/// empty rectangle. This helper inspects only the local RGB raster around `(u, v)`:
/// 1. If `(u, v)` is already inside a detected horizontal input box, it returns `(u, v)` unchanged.
/// 2. Otherwise, it checks for a clean, uniform-interior horizontal input box directly to the
///    right (same row: left-labeled forms) or directly below (same column: top-labeled &
///    helper-subtext forms) and snaps to the box centre.
///
/// Intended ONLY for input-field actions (`ui_type`), never blindly for generic links/buttons.
pub fn snap_label_to_input_box(
    rgb: &[u8],
    width: usize,
    height: usize,
    u: f32,
    v: f32,
) -> Result<InputSnap> {
    ensure!(width > 0 && height > 0, "image dimensions must be non-zero");
    ensure!(
        rgb.len() == width * height * 3,
        "rgb buffer length {} does not match {}x{}x3",
        rgb.len(),
        width,
        height
    );
    ensure!(u.is_finite() && v.is_finite(), "coordinates ({u}, {v}) must be finite");

    let px = (u.clamp(0.0, 1.0) * (width - 1) as f32) as f64;
    let py = (v.clamp(0.0, 1.0) * (height - 1) as f32) as f64;
    // Scale geometric windows gracefully for HiDPI / 2x rasters (`1.0` at <=1280px, `1.5` at 1920px, `2.0` at 2560px)
    let scale = (width.max(height) as f64 / 1280.0).clamp(1.0, 2.5);
    let win_up = (96.0 * scale).round() as isize;
    let win_dn = (160.0 * scale).round() as isize;

    let y_win_lo = (py as isize - win_up).max(1) as usize;
    let y_win_hi = ((py as isize + win_dn).min(height as isize - 2)).max(y_win_lo as isize) as usize;
    if y_win_hi <= y_win_lo + 20 {
        return Ok(InputSnap { u, v, outcome: InputSnapOutcome::Unchanged, bbox_px: None });
    }

    let luma = |x: usize, y: usize| -> f32 {
        let i = (y * width + x) * 3;
        0.299 * rgb[i] as f32 + 0.587 * rgb[i + 1] as f32 + 0.114 * rgb[i + 2] as f32
    };

    // 1. Collect contiguous horizontal luminance-edge runs (`len >= 80 px`, gap tolerance <= 3 px)
    let mut raw_runs: Vec<(usize, usize, usize)> = Vec::new(); // (y, x0, x1)
    for y in y_win_lo..y_win_hi {
        let mut in_run = false;
        let mut x_start = 0usize;
        let mut last_hit = 0usize;
        for x in 1..(width - 1) {
            let l_prev = luma(x, y - 1);
            let l_cur = luma(x, y);
            let l_next = luma(x, y + 1);
            let is_edge = (l_cur - l_prev).abs() >= 4.0 || (l_next - l_prev).abs() >= 5.0;
            if is_edge {
                if !in_run {
                    in_run = true;
                    x_start = x;
                }
                last_hit = x;
            } else if in_run && x - last_hit > 3 {
                if last_hit >= x_start + 80 {
                    raw_runs.push((y, x_start, last_hit));
                }
                in_run = false;
            }
        }
        if in_run && last_hit >= x_start + 80 {
            raw_runs.push((y, x_start, last_hit));
        }
    }

    // Deduplicate adjacent 1-2 px double-fired border rows with matching [x0, x1]
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (y, x0, x1) in raw_runs {
        if let Some(prev) = runs
            .iter_mut()
            .rev()
            .take(12)
            .find(|p| {
                y <= p.0 + 2 && x0.abs_diff(p.1) <= 10 && x1.abs_diff(p.2) <= 10
            })
        {
            // Keep the wider span on the earlier row
            if x1 - x0 > prev.2 - prev.1 {
                prev.1 = x0;
                prev.2 = x1;
            }
        } else {
            runs.push((y, x0, x1));
        }
    }

    // 2. Pair matching horizontal runs into closed horizontal input rectangles `[x0, y0, x1, y1]`
    #[derive(Clone, Copy)]
    struct CandBox {
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        uniform_frac: f32,
    }
    let min_box_h = (20.0 * scale).round() as usize;
    let max_box_h = (88.0 * scale).round() as usize;
    let min_box_w = (90.0 * scale).round() as usize;
    let max_x_jitter = (16.0 * scale).round() as usize;
    let mut boxes: Vec<CandBox> = Vec::new();
    for i in 0..runs.len() {
        let (y0, x0a, x1a) = runs[i];
        for &(y1, x0b, x1b) in &runs[(i + 1)..] {
            if y1 <= y0 + min_box_h {
                continue;
            }
            if y1 > y0 + max_box_h {
                break;
            }
            if x0a.abs_diff(x0b) > max_x_jitter || x1a.abs_diff(x1b) > max_x_jitter {
                continue;
            }
            let x0 = x0a.min(x0b);
            let x1 = x1a.max(x1b);
            let w_box = x1 - x0;
            let h_box = y1 - y0;
            if w_box < min_box_w || (w_box as f32) < 2.0 * (h_box as f32) {
                continue;
            }

            // Left & right vertical edge verification (allowing rounded corners up to 18 px)
            let y_in_lo = y0 + (h_box / 4).clamp(4, 10);
            let y_in_hi = y1.saturating_sub((h_box / 4).clamp(4, 10));
            if y_in_hi <= y_in_lo + 4 {
                continue;
            }
            let mut left_hits = 0usize;
            let mut right_hits = 0usize;
            let mut rows_chk = 0usize;
            for yy in y_in_lo..=y_in_hi {
                rows_chk += 1;
                let lx_lo = x0.saturating_sub(14).max(1);
                let lx_hi = (x0 + 8).min(width - 2);
                if (lx_lo..=lx_hi).any(|xx| (luma(xx + 1, yy) - luma(xx - 1, yy)).abs() >= 4.0) {
                    left_hits += 1;
                }
                let rx_lo = x1.saturating_sub(8).max(1);
                let rx_hi = (x1 + 14).min(width - 2);
                if (rx_lo..=rx_hi).any(|xx| (luma(xx + 1, yy) - luma(xx - 1, yy)).abs() >= 4.0) {
                    right_hits += 1;
                }
            }
            if (left_hits as f32) < 0.55 * rows_chk as f32
                || (right_hits as f32) < 0.55 * rows_chk as f32
            {
                continue;
            }

            // Interior uniformity check (sample on a coarse 4x2 grid inside [x0+10..x1-10, y0+5..y1-5])
            let ix0 = (x0 + 10).min(x1);
            let ix1 = x1.saturating_sub(10).max(ix0);
            let iy0 = (y0 + 5).min(y1);
            let iy1 = y1.saturating_sub(5).max(iy0);
            if ix1 <= ix0 + 8 || iy1 <= iy0 + 4 {
                continue;
            }
            let mut samples = Vec::new();
            let mut chromas = Vec::new();
            let mut yy = iy0;
            while yy <= iy1 {
                let mut xx = ix0;
                while xx <= ix1 {
                    let i = (yy * width + xx) * 3;
                    let (r, g, b) = (rgb[i], rgb[i + 1], rgb[i + 2]);
                    samples.push(0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32);
                    chromas.push(r.max(g).max(b) - r.min(g).min(b));
                    xx += 4;
                }
                yy += 2;
            }
            if samples.len() < 16 {
                continue;
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            chromas.sort_unstable();
            // Reject saturated colored CTA/primary buttons (e.g. solid blue/green/red buttons);
            // real text input boxes (light, dark, slate) have neutral low-chroma interiors.
            if chromas[chromas.len() / 2] > 42 {
                continue;
            }
            let l_med = samples[samples.len() / 2];
            let uni_cnt = samples.iter().filter(|&&l| (l - l_med).abs() <= 7.0).count();
            let uniform_frac = uni_cnt as f32 / samples.len() as f32;
            if uniform_frac < 0.65 {
                continue;
            }

            // Distinctness check: interior fill differs from outside OR visible top & bottom borders
            let mut out_samples = Vec::new();
            let mut bord_top_diff = 0usize;
            let mut bord_bot_diff = 0usize;
            let mut bx_cnt = 0usize;
            let mut xx = ix0;
            while xx <= ix1 {
                bx_cnt += 1;
                if y0 >= 5 {
                    out_samples.push(luma(xx, y0 - 5));
                }
                if y1 + 5 < height {
                    out_samples.push(luma(xx, y1 + 5));
                }
                let bt = (luma(xx, y0) - l_med)
                    .abs()
                    .max((luma(xx, y0.saturating_sub(1)) - l_med).abs())
                    .max((luma(xx, (y0 + 1).min(height - 1)) - l_med).abs());
                let bb = (luma(xx, y1) - l_med)
                    .abs()
                    .max((luma(xx, y1.saturating_sub(1)) - l_med).abs())
                    .max((luma(xx, (y1 + 1).min(height - 1)) - l_med).abs());
                if bt >= 5.0 {
                    bord_top_diff += 1;
                }
                if bb >= 5.0 {
                    bord_bot_diff += 1;
                }
                xx += 6;
            }
            out_samples.sort_by(|a, b| a.total_cmp(b));
            let l_out = if out_samples.is_empty() {
                l_med
            } else {
                out_samples[out_samples.len() / 2]
            };
            let fill_distinct = (l_med - l_out).abs() >= 3.0;
            let borders_distinct = bx_cnt > 0
                && (bord_top_diff as f32) >= 0.70 * bx_cnt as f32
                && (bord_bot_diff as f32) >= 0.70 * bx_cnt as f32;
            if !fill_distinct && !borders_distinct {
                continue;
            }

            // Deduplicate nested/nearly identical candidates (keep higher uniformity / tighter height)
            if let Some(prev) = boxes.iter_mut().find(|b| {
                b.x0.abs_diff(x0) <= 18
                    && b.x1.abs_diff(x1) <= 18
                    && b.y0.abs_diff(y0) <= 8
                    && b.y1.abs_diff(y1) <= 8
            }) {
                if uniform_frac > prev.uniform_frac {
                    *prev = CandBox { x0, y0, x1, y1, uniform_frac };
                }
            } else {
                boxes.push(CandBox { x0, y0, x1, y1, uniform_frac });
            }
        }
    }

    // Step 1: If `(px, py)` already lies inside a detected input box, leave it untouched!
    if let Some(b) = boxes.iter().find(|b| {
        px >= b.x0 as f64 - 2.0
            && px <= b.x1 as f64 + 2.0
            && py >= b.y0 as f64 - 2.0
            && py <= b.y1 as f64 + 2.0
    }) {
        return Ok(InputSnap {
            u,
            v,
            outcome: InputSnapOutcome::AlreadyInside,
            bbox_px: Some([b.x0, b.y0, b.x1, b.y1]),
        });
    }

    // Step 2: Check Zone B (left-labeled: clean input box directly to the right on the exact same row)
    let max_right_gap = 260.0 * scale;
    let row_pad = 4.0 * scale;
    let best_right = boxes
        .iter()
        .filter(|b| {
            b.uniform_frac >= 0.72
                && (b.x0 as f64) > px
                && (b.x0 as f64) - px <= max_right_gap
                && py >= b.y0 as f64 - row_pad
                && py <= b.y1 as f64 + row_pad
        })
        .min_by(|a, b| {
            let da = (a.x0 as f64 - px).abs();
            let db = (b.x0 as f64 - px).abs();
            da.total_cmp(&db)
        });
    if let Some(b) = best_right {
        let su = ((0.5 * (b.x0 + b.x1) as f64) / (width - 1).max(1) as f64).clamp(0.0, 1.0) as f32;
        let sv = ((0.5 * (b.y0 + b.y1) as f64) / (height - 1).max(1) as f64).clamp(0.0, 1.0) as f32;
        return Ok(InputSnap {
            u: su,
            v: sv,
            outcome: InputSnapOutcome::SnappedRightOfLabel,
            bbox_px: Some([b.x0, b.y0, b.x1, b.y1]),
        });
    }

    // Step 3: Check Zone A (top-labeled: clean input box directly below in the same column)
    let max_below_gap = 72.0 * scale;
    let col_pad = 28.0 * scale;
    let best_below = boxes
        .iter()
        .filter(|b| {
            b.uniform_frac >= 0.72
                && (b.y0 as f64) > py
                && (b.y0 as f64) - py <= max_below_gap
                && px >= b.x0 as f64 - col_pad
                && px <= b.x1 as f64 + col_pad
        })
        .min_by(|a, b| {
            let da = a.y0 as f64 - py;
            let db = b.y0 as f64 - py;
            da.total_cmp(&db)
        });
    if let Some(b) = best_below {
        let su = ((0.5 * (b.x0 + b.x1) as f64) / (width - 1).max(1) as f64).clamp(0.0, 1.0) as f32;
        let sv = ((0.5 * (b.y0 + b.y1) as f64) / (height - 1).max(1) as f64).clamp(0.0, 1.0) as f32;
        return Ok(InputSnap {
            u: su,
            v: sv,
            outcome: InputSnapOutcome::SnappedBelowLabel,
            bbox_px: Some([b.x0, b.y0, b.x1, b.y1]),
        });
    }

    Ok(InputSnap {
        u,
        v,
        outcome: InputSnapOutcome::Unchanged,
        bbox_px: None,
    })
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
        assert!(
            AttentionPointerConfig {
                centroid_rel_threshold: 0.0,
                readout: AttentionReadout::CausalPass0,
            }
            .validate()
            .is_err()
        );
        assert!(PresenceGate::MinL5(-0.01).validate().is_err());
        assert!(PresenceGate::Dual { min_l5: f32::NAN, min_l11_h01: 0.05 }.validate().is_err());
        assert!(neutral_subtract_map(&[1.0], &[1.0, 2.0]).is_err());
        assert!(causal_aligned_pass0_map(&[1.0], &[1.0, 2.0], &[1.0]).is_err());
        assert!(centroid_3x3_local(&[f32::NAN; 4], (2, 2), None, 0.40).is_err());
        assert!(target_dims_for_token_budget(0, 720, 40, DEFAULT_UI_TARGET_TOKENS, 2.0).is_err());
        assert!(target_dims_for_token_budget(1280, 720, 40, 0, 2.0).is_err());
        assert!(target_dims_for_token_budget(1280, 720, 40, 1296, f64::NAN).is_err());
        assert!(resize_rgb8_bilinear(&[0u8; 10], 4, 4, 2, 2).is_err());
    }

    #[test]
    fn icon_head_readout_and_dual_presence_gate_cover_both_text_and_icons() {
        let grid = (6, 10);
        let n = 60;
        let neut = vec![0.002f32; n];
        // Unlabeled icon case: L5/L11/L17 weak everywhere (0.003 delta), L11_h01 peaks sharply at (row=3, col=6) [lag-1 idx 37]
        let mut l5 = neut.clone();
        let mut l11 = neut.clone();
        let mut l17 = neut.clone();
        let mut h01 = neut.clone();
        l5[11] = 0.005; // weak noise near top
        l11[11] = 0.005;
        l17[10] = 0.005;
        h01[37] = 0.122; // delta = 0.120 at lag-1 -> aligned onto idx 36 = (row=3, col=6)

        // IconHeadL11H01 without h01 map must fail loudly
        assert!(
            readout_pass0_visits(&l5, &l11, &l17, Some((&neut, &neut, &neut)), grid, None, AttentionPointerConfig::ui_icon_default()).is_err()
        );

        let pt_icon = readout_pass0_visits_with_head(
            &l5,
            &l11,
            &l17,
            Some(&h01),
            Some((&neut, &neut, &neut)),
            Some(&neut),
            grid,
            None,
            AttentionPointerConfig::ui_icon_default(),
        )
        .unwrap();
        assert!((pt_icon.u - 0.65).abs() < 1e-4, "expected u=0.65, got {}", pt_icon.u);
        assert!((pt_icon.v - (3.5 / 6.0)).abs() < 1e-4, "expected v=0.5833, got {}", pt_icon.v);
        assert!((pt_icon.peak_l5_mass - 0.003).abs() < 1e-5);
        assert!((pt_icon.peak_l11_h01_mass - 0.120).abs() < 1e-5);

        let gate_l5 = PresenceGate::MinL5(DEFAULT_DUAL_PRESENCE_L5);
        let gate_dual = PresenceGate::dual_default();
        let gate_strict = PresenceGate::dual_strict();
        gate_dual.validate().unwrap();
        gate_strict.validate().unwrap();
        // L5 alone misses the unlabeled icon; both dual presets accept it cleanly
        assert!(!gate_l5.is_present(&pt_icon));
        assert!(gate_dual.is_present(&pt_icon));
        assert!(gate_strict.is_present(&pt_icon));

        // Text-only case: L5 strong (0.012), h01 weak (0.030) -> L5, dual_default, and dual_strict accept
        let mut l5_txt = neut.clone();
        let mut h01_txt = neut.clone();
        l5_txt[25] = 0.014;
        h01_txt[25] = 0.032;
        let pt_txt = readout_pass0_visits_with_head(
            &l5_txt,
            &l11,
            &l17,
            Some(&h01_txt),
            Some((&neut, &neut, &neut)),
            Some(&neut),
            grid,
            None,
            AttentionPointerConfig::ui_default(),
        )
        .unwrap();
        assert!(gate_l5.is_present(&pt_txt));
        assert!(gate_dual.is_present(&pt_txt));
        assert!(gate_strict.is_present(&pt_txt));

        // Borderline case: L5 = 0.010, h01 = 0.065 -> accepted by dual_default, held by dual_strict
        let mut l5_mid = neut.clone();
        let mut h01_mid = neut.clone();
        l5_mid[25] = 0.012;
        h01_mid[25] = 0.067;
        let pt_mid = readout_pass0_visits_with_head(
            &l5_mid,
            &l11,
            &l17,
            Some(&h01_mid),
            Some((&neut, &neut, &neut)),
            Some(&neut),
            grid,
            None,
            AttentionPointerConfig::ui_default(),
        )
        .unwrap();
        assert!(gate_dual.is_present(&pt_mid));
        assert!(!gate_strict.is_present(&pt_mid));

        // Absent case: both weak -> both dual gates abstain cleanly
        let pt_abs = readout_pass0_visits_with_head(
            &l5,
            &l11,
            &l17,
            Some(&h01_txt),
            Some((&neut, &neut, &neut)),
            Some(&neut),
            grid,
            None,
            AttentionPointerConfig::ui_default(),
        )
        .unwrap();
        assert!(!gate_dual.is_present(&pt_abs));
        assert!(!gate_strict.is_present(&pt_abs));
    }

    #[test]
    fn hard_token_budget_scaler_respects_bound_across_aspect_ratios() {
        // Exact 16:9 standard & HiDPI screens land cleanly at 1920x1080 (27x48 = 1,296 tokens)
        assert_eq!(
            target_dims_for_token_budget(1280, 720, 40, DEFAULT_UI_TARGET_TOKENS, 2.0).unwrap(),
            (1920, 1080)
        );
        assert_eq!(
            target_dims_for_token_budget(3840, 2160, 40, DEFAULT_UI_TARGET_TOKENS, 2.0).unwrap(),
            (1920, 1080)
        );
        // All Real7 aspect ratios + ultra-wide / portrait stay strictly <= 1,296 tokens
        for &(ow, oh) in &[
            (1316, 858),
            (1584, 816),
            (944, 868),
            (768, 1219),
            (1280, 720),
            (2560, 1440),
            (3440, 1440),
            (1080, 2400),
            (10000, 10),
        ] {
            let (rw, rh) =
                target_dims_for_token_budget(ow, oh, 40, DEFAULT_UI_TARGET_TOKENS, 2.0).unwrap();
            let toks = rw.div_ceil(40) * rh.div_ceil(40);
            assert!(
                toks <= DEFAULT_UI_TARGET_TOKENS,
                "{ow}x{oh} -> {rw}x{rh} used {toks} > {}",
                DEFAULT_UI_TARGET_TOKENS
            );
            assert!(rw >= 1 && rh >= 1);
        }
    }

    #[test]
    fn resize_rgb8_bilinear_preserves_identity_and_solid_color() {
        let mut src = vec![0u8; 4 * 3 * 3];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i * 17 % 251) as u8;
        }
        // Identity dimensions return exact input bytes
        assert_eq!(resize_rgb8_bilinear(&src, 4, 3, 4, 3).unwrap(), src);

        // Solid color stays exact under upscaling and downscaling
        let solid: Vec<u8> = std::iter::repeat_n([200u8, 100, 50], 6 * 4).flatten().collect();
        let up = resize_rgb8_bilinear(&solid, 6, 4, 15, 10).unwrap();
        assert_eq!(up.len(), 15 * 10 * 3);
        for px in up.chunks_exact(3) {
            assert_eq!(px, &[200, 100, 50]);
        }
        let dn = resize_rgb8_bilinear(&up, 15, 10, 3, 2).unwrap();
        assert_eq!(dn.len(), 3 * 2 * 3);
        for px in dn.chunks_exact(3) {
            assert_eq!(px, &[200, 100, 50]);
        }
    }

    fn draw_rect(rgb: &mut [u8], w: usize, x0: usize, y0: usize, x1: usize, y1: usize, fill: [u8; 3], border: [u8; 3]) {
        for y in y0..=y1 {
            for x in x0..=x1 {
                let on_b = x == x0 || x == x1 || y == y0 || y == y1;
                let col = if on_b { border } else { fill };
                let i = (y * w + x) * 3;
                rgb[i..i + 3].copy_from_slice(&col);
            }
        }
    }

    #[test]
    fn snap_label_to_input_box_handles_top_left_already_inside_twocol_and_empty_controls() {
        let (w, h) = (640usize, 360usize);
        // Dark-mode two-column + left-labeled synthetic screen
        let mut rgb = vec![28u8; w * h * 3];
        // Left-column top-labeled input: [40, 100, 280, 140]
        draw_rect(&mut rgb, w, 40, 100, 280, 140, [36, 36, 36], [56, 56, 56]);
        // Right-column top-labeled input: [330, 100, 570, 140]
        draw_rect(&mut rgb, w, 330, 100, 570, 140, [36, 36, 36], [56, 56, 56]);
        // Left-labeled input: label at x=60, y=240; box at [190, 220, 540, 260]
        draw_rect(&mut rgb, w, 190, 220, 540, 260, [36, 36, 36], [56, 56, 56]);

        // 1. Top-labeled left column snaps cleanly into left column (never crosses to right!)
        let s1 = snap_label_to_input_box(&rgb, w, h, 90.0 / w as f32, 65.0 / h as f32).unwrap();
        assert_eq!(s1.outcome, InputSnapOutcome::SnappedBelowLabel);
        assert!(s1.u * w as f32 >= 40.0 && s1.u * w as f32 <= 280.0);
        assert!(s1.v * h as f32 >= 100.0 && s1.v * h as f32 <= 140.0);

        // 2. Top-labeled right column snaps cleanly into right column
        let s2 = snap_label_to_input_box(&rgb, w, h, 390.0 / w as f32, 65.0 / h as f32).unwrap();
        assert_eq!(s2.outcome, InputSnapOutcome::SnappedBelowLabel);
        assert!(s2.u * w as f32 >= 330.0 && s2.u * w as f32 <= 570.0);

        // 3. Left-labeled snaps rightward on the same row
        let s3 = snap_label_to_input_box(&rgb, w, h, 65.0 / w as f32, 240.0 / h as f32).unwrap();
        assert_eq!(s3.outcome, InputSnapOutcome::SnappedRightOfLabel);
        assert!(s3.u * w as f32 >= 190.0 && s3.u * w as f32 <= 540.0);
        assert!(s3.v * h as f32 >= 220.0 && s3.v * h as f32 <= 260.0);

        // 4. Already inside a box stays completely unchanged!
        let (u_in, v_in) = (110.0 / w as f32, 118.0 / h as f32);
        let s4 = snap_label_to_input_box(&rgb, w, h, u_in, v_in).unwrap();
        assert_eq!(s4.outcome, InputSnapOutcome::AlreadyInside);
        assert_eq!((s4.u, s4.v), (u_in, v_in));

        // 5. No box nearby -> Unchanged
        let (u_far, v_far) = (50.0 / w as f32, 320.0 / h as f32);
        let s5 = snap_label_to_input_box(&rgb, w, h, u_far, v_far).unwrap();
        assert_eq!(s5.outcome, InputSnapOutcome::Unchanged);
        assert_eq!((s5.u, s5.v), (u_far, v_far));

        // 6. Pure-white-on-pure-white 1-px bordered modal input (07_browser_modal_overlap regression):
        //    point inside must classify AlreadyInside, not fall through to a footer bar below!
        let mut white_rgb = vec![255u8; w * h * 3];
        draw_rect(&mut white_rgb, w, 100, 120, 500, 158, [255, 255, 255], [185, 192, 200]);
        draw_rect(&mut white_rgb, w, 80, 210, 520, 260, [249, 250, 251], [229, 231, 235]);
        let (u_w, v_w) = (180.0 / (w - 1) as f32, 139.0 / (h - 1) as f32);
        let s6 = snap_label_to_input_box(&white_rgb, w, h, u_w, v_w).unwrap();
        assert_eq!(s6.outcome, InputSnapOutcome::AlreadyInside);
        assert_eq!((s6.u, s6.v), (u_w, v_w));
    }

    #[test]
    fn decide_ui_click_and_decide_ui_type_enforce_presence_and_input_box_abstention() {
        let (w, h) = (640usize, 360usize);
        let mut rgb = vec![28u8; w * h * 3];
        // One real input box at [40, 100, 280, 140]; right side [330..570] has NO input box (removed field!)
        draw_rect(&mut rgb, w, 40, 100, 280, 140, [36, 36, 36], [56, 56, 56]);

        let gate = PresenceGate::dual_default();
        let make_pt = |u: f32, v: f32, l5: f32, h01: f32| AttentionPoint {
            u,
            v,
            peak_p0_mass: l5,
            peak_l5_mass: l5,
            peak_l11_h01_mass: h01,
            coloc_top6_mass: 0.0,
            peak_l17_mass: l5,
            total_p0_mass: l5,
            grid: (9, 16),
        };

        // Click accepted vs abstained preserves coordinates in both cases
        let pt_present = make_pt(90.0 / w as f32, 65.0 / h as f32, 0.022, 0.030);
        let pt_absent = make_pt(0.5, 0.5, 0.002, 0.010);
        let c_ok = decide_ui_click(pt_present, gate).unwrap();
        assert!(c_ok.accepted);
        let c_no = decide_ui_click(pt_absent, gate).unwrap();
        assert!(!c_no.accepted && (c_no.pt.u - 0.5).abs() < 1e-6);

        // Type on present label above box -> Target with snapped coordinates inside [40..280, 100..140]
        let t_ok = decide_ui_type(pt_present, &rgb, w, h, gate).unwrap();
        let (tu, tv) = t_ok.target_uv().expect("present input box should target");
        assert!(tu * w as f32 >= 40.0 && tu * w as f32 <= 280.0);
        assert!(tv * h as f32 >= 100.0 && tv * h as f32 <= 140.0);

        // Type on absent cue -> AbstainedPresence
        let t_abs = decide_ui_type(pt_absent, &rgb, w, h, gate).unwrap();
        assert!(matches!(t_abs, UiTypeOutcome::AbstainedPresence { .. }));
        assert!(t_abs.target_uv().is_none());

        // Removed-field control (Astra 39800151 / Sol 5d56b2ae): HIGH L5 (0.022) on visible label
        // whose input box was removed, even with a saturated primary CTA button directly below it
        // -> MUST return AbstainedNoInputBox with target_uv() == None!
        draw_rect(&mut rgb, w, 330, 100, 510, 140, [37, 99, 235], [37, 99, 235]);
        let pt_removed = make_pt(390.0 / w as f32, 65.0 / h as f32, 0.022, 0.030);
        let t_rem = decide_ui_type(pt_removed, &rgb, w, h, gate).unwrap();
        assert!(matches!(t_rem, UiTypeOutcome::AbstainedNoInputBox { .. }));
        assert!(t_rem.target_uv().is_none());
    }

    #[test]
    fn coloc_3x3_max_respects_bounds_and_ignores_distant_sinks() {
        let grid = (5usize, 6usize);
        let mut map = vec![0.01f32; grid.0 * grid.1];
        // Distant background sink at (0, 0) (10x stronger than target)
        map[0] = 0.50;
        // Real target peak at (2, 4), adjacent to proposed point at (2, 3)
        map[2 * 6 + 4] = 0.08;
        let u = 3.5 / 6.0;
        let v = 2.5 / 5.0;
        let val = coloc_3x3_max(&map, grid, u, v).unwrap();
        assert!((val - 0.08).abs() < 1e-6, "expected 0.08 inside 3x3, got {val}");
        // Corner cell (0, 0) stays in bounds and sees the sink
        let corner = coloc_3x3_max(&map, grid, 0.01, 0.01).unwrap();
        assert!((corner - 0.50).abs() < 1e-6);
        // Invalid grid or NaN fails loudly
        assert!(coloc_3x3_max(&map, (5, 5), u, v).is_err());
        assert!(coloc_3x3_max(&map, grid, f32::NAN, v).is_err());
    }

    #[test]
    fn coloc_cluster_mass_neutral_subtracts_shifts_and_averages_six_heads() {
        let grid = (4usize, 5usize);
        let n = grid.0 * grid.1;
        // Target cell (2, 2) -> index 12; lag-1 causal peak sits at index 13 before shift!
        let mut cue_vecs = [
            vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n],
            vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n],
        ];
        let mut neut_vecs = [
            vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n],
            vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n],
        ];
        let expected_deltas = [0.02f32, 0.04, 0.06, 0.08, 0.10, 0.12];
        for i in 0..6 {
            // Static sink at target cell (index 12+1=13 -> neutral=0.05, cue=0.05+delta)
            neut_vecs[i][13] = 0.05;
            cue_vecs[i][13] = 0.05 + expected_deltas[i];
            // Unrelated background sink far away at (0, 0)
            neut_vecs[i][0] = 0.90;
            cue_vecs[i][0] = 0.90;
        }
        let c_refs: [&[f32]; 6] = std::array::from_fn(|i| cue_vecs[i].as_slice());
        let n_refs: [&[f32]; 6] = std::array::from_fn(|i| neut_vecs[i].as_slice());
        let u = 2.5 / 5.0;
        let v = 2.5 / 4.0;
        let got = coloc_cluster_mass(&c_refs, Some(&n_refs), grid, u, v).unwrap();
        let want: f32 = expected_deltas.iter().sum::<f32>() / 6.0; // 0.07
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }

    #[test]
    fn coloc_cluster_mass_matches_full_subtract_shift_across_boundaries() {
        let grid = (5usize, 7usize);
        let n = grid.0 * grid.1;
        let cue_vecs: [Vec<f32>; 6] = std::array::from_fn(|h| {
            (0..n)
                .map(|i| (((i * 17 + h * 31 + 3) % 97) as f32) * 0.003)
                .collect()
        });
        let neut_vecs: [Vec<f32>; 6] = std::array::from_fn(|h| {
            (0..n)
                .map(|i| (((i * 13 + h * 19 + 7) % 89) as f32) * 0.003)
                .collect()
        });
        let c_refs: [&[f32]; 6] = std::array::from_fn(|i| cue_vecs[i].as_slice());
        let n_refs: [&[f32]; 6] = std::array::from_fn(|i| neut_vecs[i].as_slice());

        let ref_eval = |neut: Option<&[&[f32]; 6]>, u: f32, v: f32| -> f32 {
            let mut sum = 0.0f32;
            for i in 0..6 {
                let sub = match neut {
                    Some(nh) => neutral_subtract_map(c_refs[i], nh[i]).unwrap(),
                    None => c_refs[i].to_vec(),
                };
                let aligned = shift_causal_lag_1(&sub);
                sum += coloc_3x3_max(&aligned, grid, u, v).unwrap();
            }
            sum / 6.0
        };

        // Cover top-left, interior, right-edge (row-wrap lag-1), bottom-left, bottom-right (clamped n-1)
        let probes = [
            (0.0, 0.0),
            (0.5, 0.5),
            (0.99, 0.25),
            (0.99, 0.99),
            (0.01, 0.99),
            (1.0, 1.0),
        ];
        for &(u, v) in &probes {
            let got_sub = coloc_cluster_mass(&c_refs, Some(&n_refs), grid, u, v).unwrap();
            let want_sub = ref_eval(Some(&n_refs), u, v);
            assert_eq!(
                got_sub.to_bits(),
                want_sub.to_bits(),
                "subtracted mismatch at ({u},{v}): got={got_sub} want={want_sub}"
            );
            let got_raw = coloc_cluster_mass(&c_refs, None, grid, u, v).unwrap();
            let want_raw = ref_eval(None, u, v);
            assert_eq!(
                got_raw.to_bits(),
                want_raw.to_bits(),
                "raw mismatch at ({u},{v}): got={got_raw} want={want_raw}"
            );
        }

        // Validation errors match full reference
        let short = vec![0.0f32; n - 1];
        let mut bad_c = c_refs;
        bad_c[3] = &short;
        assert!(coloc_cluster_mass(&bad_c, Some(&n_refs), grid, 0.5, 0.5).is_err());
        let mut bad_n = n_refs;
        bad_n[5] = &short;
        assert!(coloc_cluster_mass(&c_refs, Some(&bad_n), grid, 0.5, 0.5).is_err());
        assert!(coloc_cluster_mass(&c_refs, None, grid, f32::NAN, 0.5).is_err());
    }
}
