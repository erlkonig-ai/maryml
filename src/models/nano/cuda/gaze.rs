//! Stateless zero-Burn Mistral 5 Nano early-layer attention-to-gaze prober.
//!
//! Shares an already-resident [`DeviceModel`] (zero extra weight VRAM, zero
//! resident session slots, zero persistent KV cache, zero sampled tokens) to:
//!   1. Run the 30-layer Pixtral ViT front end once (`extract_visual_features`).
//!   2. Optionally compare L2-normalized patch features against a settled
//!      [`GazeNoveltyAnchor`] and return [`GazeProbeOutcome::NoveltyHold`]
//!      without touching any LLM layers on static scenes.
//!   3. Otherwise run the full-causal early MQA attention probe (`0..=max_slot`,
//!      default `30` with `NANO_GAZE_LOC_HEADS_S30`) and return the localized
//!      `(u, v)` centroid, unnormalized causal mass, `3x3` peak box mass,
//!      border-invariant top-9 patch mass, optional `*21_h14` presence mass,
//!      and `should_hold` gate decision.

use std::ops::Range;
use std::time::Instant;

use anyhow::{Result, ensure};
use half::bf16;

use super::attn_probe::{
    NANO_GAZE_LOC_HEADS_S30, NANO_GAZE_PRESENCE_HEAD_S21, NanoSparseAttentionMap, box3x3_mass,
    centroid3x3_uv, mean_head_cluster, top_k_mass,
};
use super::{DeviceModel, LoadedScope};
use crate::models::nano::visual_memory::NANO_VISUAL_HIDDEN as HIDDEN;

pub const PATCH_SIZE: usize = 14;
pub const SPATIAL_MERGE: usize = 2;
pub const PIXTRAL_TILE_PX: usize = PATCH_SIZE * SPATIAL_MERGE; // 28 px per visual token
pub const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

const TOK_BOS: u32 = 1;
const TOK_BEGIN_INST: u32 = 3;
const TOK_END_INST: u32 = 4;
const MAX_CUE_TOKENS: usize = 256;

const S21_LOC_HEADS: &[(usize, usize)] = &[(21, 15), (21, 10), (21, 8), (21, 3)];

/// Default localization MQA head cluster for a requested `max_slot` (`>= 21`).
pub fn default_loc_heads(max_slot: usize) -> Result<&'static [(usize, usize)]> {
    if max_slot >= 30 {
        Ok(NANO_GAZE_LOC_HEADS_S30)
    } else if max_slot >= 21 {
        Ok(S21_LOC_HEADS)
    } else {
        anyhow::bail!("max_slot must be >= 21 for semantic Nano gaze pointing (got {max_slot})")
    }
}

/// Configuration for one stateless Mistral 5 Nano gaze probe.
#[derive(Clone, Debug, PartialEq)]
pub struct GazeProbeConfig {
    /// Target Pixtral input width in pixels (positive multiple of 28, `28..=1540`).
    pub attn_width: usize,
    /// Target Pixtral input height in pixels (positive multiple of 28, `28..=1540`).
    pub attn_height: usize,
    /// Highest physical Nano slot to evaluate (`21` or `30`; default `30`).
    pub max_slot: usize,
    /// Optional minimum unnormalized causal image-patch mass on the localization cluster.
    pub attn_min_mass: Option<f32>,
    /// Optional minimum `3x3` peak box mass on the localization cluster.
    pub attn_min_box3: Option<f32>,
    /// Optional minimum border-invariant top-9 patch mass (`top_k_mass(map, 9)`).
    pub attn_min_top9: Option<f32>,
    /// Optional minimum unnormalized causal image-patch mass on `*21_h14`.
    pub presence_min_mass: Option<f32>,
    /// Optional exposure-invariant Pixtral ViT cosine-distance novelty threshold.
    /// When `anchor` is supplied and `max_patch_cos_dist < threshold`, skips LLM layers.
    pub novelty_max_cos: Option<f32>,
}

impl Default for GazeProbeConfig {
    fn default() -> Self {
        Self {
            attn_width: 392,
            attn_height: 224,
            max_slot: 30,
            attn_min_mass: None,
            attn_min_box3: None,
            attn_min_top9: Some(0.36),
            presence_min_mass: None,
            novelty_max_cos: Some(0.25),
        }
    }
}

impl GazeProbeConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.attn_width >= PIXTRAL_TILE_PX
                && self.attn_height >= PIXTRAL_TILE_PX
                && self.attn_width <= 1540
                && self.attn_height <= 1540
                && self.attn_width % PIXTRAL_TILE_PX == 0
                && self.attn_height % PIXTRAL_TILE_PX == 0,
            "gaze attn dimensions {}x{} must be multiples of {PIXTRAL_TILE_PX} in 28..=1540",
            self.attn_width,
            self.attn_height
        );
        let _ = default_loc_heads(self.max_slot)?;
        for (name, opt) in [
            ("attn_min_mass", self.attn_min_mass),
            ("attn_min_box3", self.attn_min_box3),
            ("attn_min_top9", self.attn_min_top9),
            ("presence_min_mass", self.presence_min_mass),
        ] {
            if let Some(v) = opt {
                ensure!(
                    v.is_finite() && (0.0..=1.0).contains(&v),
                    "{name} ({v}) must be finite in [0.0, 1.0]"
                );
            }
        }
        if let Some(v) = self.novelty_max_cos {
            ensure!(
                v.is_finite() && (0.0..=2.0).contains(&v),
                "novelty_max_cos ({v}) must be finite in [0.0, 2.0]"
            );
        }
        Ok(())
    }
}

/// Exposure-invariant per-patch L2-normalized Pixtral ViT anchor for static-scene skipping.
#[derive(Clone, Debug, PartialEq)]
pub struct GazeNoveltyAnchor {
    pub gh: usize,
    pub gw: usize,
    pub hidden: usize,
    unit_feats: Vec<f32>,
}

impl GazeNoveltyAnchor {
    /// Normalize `[gh * gw, hidden]` Pixtral features row-wise to unit L2 norm.
    pub fn from_features(feats: &[f32], gh: usize, gw: usize, hidden: usize) -> Result<Self> {
        let n = gh.checked_mul(gw).ok_or_else(|| anyhow::anyhow!("grid overflow"))?;
        ensure!(
            n > 0 && hidden > 0 && feats.len() == n * hidden,
            "novelty features len {} != {gh}*{gw}*{hidden}",
            feats.len()
        );
        let mut unit_feats = Vec::with_capacity(feats.len());
        for row in feats.chunks_exact(hidden) {
            let norm_sq: f32 = row.iter().map(|&v| v * v).sum();
            let inv = if norm_sq > 1e-12 && norm_sq.is_finite() {
                norm_sq.sqrt().recip()
            } else {
                0.0
            };
            unit_feats.extend(row.iter().map(|&v| v * inv));
        }
        Ok(Self {
            gh,
            gw,
            hidden,
            unit_feats,
        })
    }

    /// Maximum per-patch cosine distance `1 - dot(a, b)` across all `(gh * gw)` patches.
    /// Returns `None` if grid or hidden dimensions differ.
    pub fn max_cos_dist(&self, other: &Self) -> Option<f32> {
        if self.gh != other.gh || self.gw != other.gw || self.hidden != other.hidden {
            return None;
        }
        let mut max_d = 0.0f32;
        for (a, b) in self
            .unit_feats
            .chunks_exact(self.hidden)
            .zip(other.unit_feats.chunks_exact(self.hidden))
        {
            let dot: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
            let d = (1.0 - dot).clamp(0.0, 2.0);
            if d > max_d {
                max_d = d;
            }
        }
        Some(max_d)
    }
}

/// Scalar gaze readout produced from Nano's early Sparse Attention maps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoGazeReadout {
    pub u: f32,
    pub v: f32,
    pub loc_img_mass: f32,
    pub loc_box3_mass: f32,
    pub loc_top9_mass: f32,
    pub presence_img_mass: Option<f32>,
    pub should_hold: bool,
}

/// Result of one stateless Mistral 5 Nano gaze probe.
#[derive(Clone, Debug)]
pub enum GazeProbeOutcome {
    /// Static scene skipped the LLM pass (`max_cos_dist < novelty_max_cos`).
    NoveltyHold {
        max_cos_dist: f32,
        vit_ms: f64,
    },
    /// Full early-layer MQA probe ran (`0..=max_slot`).
    Evaluated {
        readout: NanoGazeReadout,
        max_cos_dist: Option<f32>,
        vit_ms: f64,
        llm_ms: f64,
        anchor: GazeNoveltyAnchor,
    },
}

/// Bilinear RGB8 image resize (`sw x sh` -> `dw x dh`).
pub fn resize_rgb_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh && src.len() == sw * sh * 3 {
        return src.to_vec();
    }
    let mut dst = vec![0u8; dw * dh * 3];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for dy in 0..dh {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for dx in 0..dw {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let o = (dy * dw + dx) * 3;
            for c in 0..3 {
                let p00 = src[(y0 * sw + x0) * 3 + c] as f32;
                let p10 = src[(y0 * sw + x1) * 3 + c] as f32;
                let p01 = src[(y1 * sw + x0) * 3 + c] as f32;
                let p11 = src[(y1 * sw + x1) * 3 + c] as f32;
                let top = p00 * (1.0 - wx) + p10 * wx;
                let bot = p01 * (1.0 - wx) + p11 * wx;
                dst[o + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

/// Validate Pixtral frame dimensions and encode RGB8 pixels into BF16 `[py, px, c, dy, dx]`.
pub fn encode_rgb_to_pixtral(
    rgb: &[u8],
    w: usize,
    h: usize,
) -> Result<(Vec<u16>, usize, usize, usize, usize)> {
    ensure!(
        w > 0 && h > 0 && w % PIXTRAL_TILE_PX == 0 && h % PIXTRAL_TILE_PX == 0,
        "Pixtral dimensions {w}x{h} must be positive multiples of {PIXTRAL_TILE_PX}"
    );
    ensure!(
        rgb.len() == w * h * 3,
        "RGB buffer len {} != {}*{}*3",
        rgb.len(),
        w,
        h
    );
    let pw = w / PATCH_SIZE;
    let ph = h / PATCH_SIZE;
    let gw = pw / SPATIAL_MERGE;
    let gh = ph / SPATIAL_MERGE;
    let mut patches = Vec::with_capacity(ph * pw * 3 * PATCH_SIZE * PATCH_SIZE);
    for py in 0..ph {
        for px in 0..pw {
            for c in 0..3 {
                let mean = CLIP_MEAN[c];
                let inv_std = 1.0 / CLIP_STD[c];
                for dy in 0..PATCH_SIZE {
                    let y = py * PATCH_SIZE + dy;
                    for dx in 0..PATCH_SIZE {
                        let x = px * PATCH_SIZE + dx;
                        let v = rgb[(y * w + x) * 3 + c] as f32 / 255.0;
                        patches.push(bf16::from_f32((v - mean) * inv_std).to_bits());
                    }
                }
            }
        }
    }
    Ok((patches, pw, ph, gh, gw))
}

/// Normalize a free-form `body intent` string into `(prefix, target_noun, suffix)`
/// so `ids` carries the full instruction while `query_range` focuses strictly on
/// the target noun tokens (avoiding boilerplate `"Look at the "` border sinks).
pub fn split_attention_cue(raw: &str) -> (String, String, String) {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    for lead in [
        "look at the ",
        "look at ",
        "watch the ",
        "watch ",
        "find the ",
        "find ",
        "focus on the ",
        "focus on ",
        "gaze at the ",
        "gaze at ",
        "track the ",
        "track ",
        "turn to the ",
        "turn to ",
    ] {
        if lower.starts_with(lead) && trimmed.len() > lead.len() {
            let prefix = trimmed[..lead.len()].to_string();
            let rest = trimmed[lead.len()..].trim();
            let (noun, suffix) = match rest.strip_suffix(['.', '!', '?']) {
                Some(n) if !n.is_empty() => (n.to_string(), rest[n.len()..].to_string()),
                _ => (rest.to_string(), ".".to_string()),
            };
            return (prefix, noun, suffix);
        }
    }
    let (noun, suffix) = match trimmed.strip_suffix(['.', '!', '?']) {
        Some(n) if !n.is_empty() => (n.to_string(), trimmed[n.len()..].to_string()),
        _ => (trimmed.to_string(), ".".to_string()),
    };
    ("Look at the ".to_string(), noun, suffix)
}

/// Encode a free-form gaze cue into Nano instruction suffix tokens plus the target-noun
/// query token range (bounded to `MAX_CUE_TOKENS`).
pub fn build_nano_cue_suffix(
    model: &DeviceModel,
    cue_text: &str,
) -> Result<(Vec<u32>, Range<usize>)> {
    let trimmed = cue_text.trim();
    ensure!(!trimmed.is_empty(), "gaze cue must be non-empty");
    let (p_txt, n_txt, s_txt) = split_attention_cue(trimmed);
    let p_str = format!("\n{p_txt}");
    let pn_str = format!("\n{p_txt}{n_txt}");
    let full_str = format!("\n{p_txt}{n_txt}{s_txt}");
    let p_ids = model.tokenizer.encode(&p_str, false);
    let pn_ids = model.tokenizer.encode(&pn_str, false);
    let mut full_ids = model.tokenizer.encode(&full_str, false);
    if full_ids.len() > MAX_CUE_TOKENS {
        full_ids.truncate(MAX_CUE_TOKENS);
    }
    ensure!(!full_ids.is_empty(), "gaze cue encoded to zero tokens");
    let ns = p_ids.len().min(pn_ids.len()).min(full_ids.len() - 1);
    let ne = pn_ids.len().max(ns + 1).min(full_ids.len());
    full_ids.push(TOK_END_INST);
    Ok((full_ids, ns..ne))
}

/// Evaluate specialist localization heads (`loc_heads`) and optional presence head
/// (`presence_heads`) on `maps` for `query_idx`, applying unnormalized causal mass
/// and spatial concentration (`box3`, `top9`) gates.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_nano_gaze(
    maps: &[NanoSparseAttentionMap],
    loc_heads: &[(usize, usize)],
    presence_heads: Option<&[(usize, usize)]>,
    query_idx: usize,
    attn_min_mass: Option<f32>,
    attn_min_box3: Option<f32>,
    attn_min_top9: Option<f32>,
    presence_min_mass: Option<f32>,
) -> Result<NanoGazeReadout> {
    let (loc_map, loc_img_mass) = mean_head_cluster(maps, loc_heads, query_idx)?;
    let gh = maps[0].gh;
    let gw = maps[0].gw;
    let (u, v) = centroid3x3_uv(&loc_map, gh, gw);
    let loc_box3_mass = box3x3_mass(&loc_map, gh, gw);
    let loc_top9_mass = top_k_mass(&loc_map, 9);
    let presence_img_mass = match presence_heads {
        Some(ph) => Some(mean_head_cluster(maps, ph, query_idx)?.1),
        None => None,
    };
    let fail_loc = attn_min_mass.is_some_and(|thr| !loc_img_mass.is_finite() || loc_img_mass < thr);
    let fail_box3 =
        attn_min_box3.is_some_and(|thr| !loc_box3_mass.is_finite() || loc_box3_mass < thr);
    let fail_top9 =
        attn_min_top9.is_some_and(|thr| !loc_top9_mass.is_finite() || loc_top9_mass < thr);
    let fail_pres = presence_min_mass
        .is_some_and(|thr| presence_img_mass.is_none_or(|m| !m.is_finite() || m < thr));
    Ok(NanoGazeReadout {
        u,
        v,
        loc_img_mass,
        loc_box3_mass,
        loc_top9_mass,
        presence_img_mass,
        should_hold: fail_loc || fail_box3 || fail_top9 || fail_pres,
    })
}

impl DeviceModel {
    /// Whether this loaded `DeviceModel` holds Pixtral vision weights and early
    /// Sparse Attention layers through `max_slot` (`>= 21`) for stateless gaze probing.
    pub fn can_probe_gaze(&self, max_slot: usize) -> bool {
        if max_slot < 21 {
            return false;
        }
        match self.loaded_scope {
            LoadedScope::Full => true,
            LoadedScope::Prefix {
                max_slot: loaded,
                include_vision: true,
            } => loaded >= max_slot,
            LoadedScope::TextOnly
            | LoadedScope::VisionOnly
            | LoadedScope::Slice { .. }
            | LoadedScope::Prefix {
                include_vision: false,
                ..
            } => false,
        }
    }

    /// Run one stateless zero-Burn gaze probe directly over pre-encoded Pixtral
    /// BF16 patches (`[ph, pw, 3, 14, 14]`, `pw = width/14`, `ph = height/14`).
    ///
    /// Consumes zero resident session slots, zero persistent KV cache, and zero
    /// sampled tokens. When `anchor` is supplied and `cfg.novelty_max_cos` is set,
    /// checks Pixtral ViT cosine distance before running any LLM layers and returns
    /// [`GazeProbeOutcome::NoveltyHold`] on static frames.
    pub fn probe_gaze_patches(
        &self,
        patches: &[u16],
        pw: usize,
        ph: usize,
        cue: &str,
        cfg: &GazeProbeConfig,
        anchor: Option<&GazeNoveltyAnchor>,
    ) -> Result<GazeProbeOutcome> {
        cfg.validate()?;
        ensure!(
            self.can_probe_gaze(cfg.max_slot),
            "Nano DeviceModel ({:?}) cannot run gaze probe at max_slot={}",
            self.loaded_scope,
            cfg.max_slot
        );
        ensure!(
            (2..=110).contains(&pw)
                && (2..=110).contains(&ph)
                && pw % 2 == 0
                && ph % 2 == 0
                && patches.len() == pw * ph * 588,
            "invalid Pixtral gaze patch grid {pw}x{ph} ({} u16s)",
            patches.len()
        );
        let loc_heads = default_loc_heads(cfg.max_slot)?;
        let presence_heads = (cfg.max_slot >= 21).then_some(NANO_GAZE_PRESENCE_HEAD_S21);
        let gh = ph / 2;
        let gw = pw / 2;

        let t_vit = Instant::now();
        let features = self.vision(patches, pw, ph)?;
        let feats_f32 = self.download_image_features_f32(&features, gh * gw)?;
        let vit_ms = t_vit.elapsed().as_secs_f64() * 1e3;

        let cur_anchor = GazeNoveltyAnchor::from_features(&feats_f32, gh, gw, HIDDEN)?;
        let max_cos_dist = anchor.and_then(|prev| prev.max_cos_dist(&cur_anchor));
        if let (Some(thr), Some(dist)) = (cfg.novelty_max_cos, max_cos_dist) {
            if dist < thr {
                drop(features);
                self.g.0.memory_cleanup();
                return Ok(GazeProbeOutcome::NoveltyHold {
                    max_cos_dist: dist,
                    vit_ms,
                });
            }
        }

        let t_llm = Instant::now();
        let (suffix_ids, qr) = build_nano_cue_suffix(self, cue)?;
        let maps = self.probe_image_attention_prefix(
            &[TOK_BOS, TOK_BEGIN_INST],
            &features,
            gh,
            gw,
            &suffix_ids,
            std::slice::from_ref(&qr),
            cfg.max_slot,
        )?;
        drop(features);
        self.g.0.memory_cleanup();
        let llm_ms = t_llm.elapsed().as_secs_f64() * 1e3;

        let readout = evaluate_nano_gaze(
            &maps,
            loc_heads,
            presence_heads,
            0,
            cfg.attn_min_mass,
            cfg.attn_min_box3,
            cfg.attn_min_top9,
            cfg.presence_min_mass,
        )?;
        Ok(GazeProbeOutcome::Evaluated {
            readout,
            max_cos_dist,
            vit_ms,
            llm_ms,
            anchor: cur_anchor,
        })
    }

    /// Resize an RGB8 frame (`src_w x src_h`) to `cfg.attn_width x cfg.attn_height`,
    /// pack Pixtral BF16 patches, and run [`Self::probe_gaze_patches`].
    pub fn probe_gaze_rgb(
        &self,
        rgb: &[u8],
        src_w: usize,
        src_h: usize,
        cue: &str,
        cfg: &GazeProbeConfig,
        anchor: Option<&GazeNoveltyAnchor>,
    ) -> Result<GazeProbeOutcome> {
        cfg.validate()?;
        ensure!(
            src_w > 0 && src_h > 0 && rgb.len() == src_w * src_h * 3,
            "invalid RGB buffer len {} for {src_w}x{src_h}",
            rgb.len()
        );
        let resized = resize_rgb_bilinear(rgb, src_w, src_h, cfg.attn_width, cfg.attn_height);
        let (patches, pw, ph, _gh, _gw) =
            encode_rgb_to_pixtral(&resized, cfg.attn_width, cfg.attn_height)?;
        self.probe_gaze_patches(&patches, pw, ph, cue, cfg, anchor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaze_config_validates_geometry_and_thresholds() {
        let def = GazeProbeConfig::default();
        assert!(def.validate().is_ok());

        let mut bad = def.clone();
        bad.attn_width = 300;
        assert!(bad.validate().is_err());

        let mut bad_slot = def.clone();
        bad_slot.max_slot = 12;
        assert!(bad_slot.validate().is_err());

        let mut bad_thr = def.clone();
        bad_thr.attn_min_top9 = Some(1.5);
        assert!(bad_thr.validate().is_err());

        let mut bad_nov = def;
        bad_nov.novelty_max_cos = Some(f32::NAN);
        assert!(bad_nov.validate().is_err());
    }

    #[test]
    fn novelty_anchor_is_exposure_invariant_and_detects_local_change() {
        let a = GazeNoveltyAnchor::from_features(&[1.0, 0.0, 0.0, 1.0], 1, 2, 2).unwrap();
        let scaled = GazeNoveltyAnchor::from_features(&[3.0, 0.0, 0.0, 3.0], 1, 2, 2).unwrap();
        assert!(a.max_cos_dist(&scaled).unwrap() < 1e-6);

        let moved = GazeNoveltyAnchor::from_features(&[1.0, 0.0, 1.0, 0.0], 1, 2, 2).unwrap();
        assert!((a.max_cos_dist(&moved).unwrap() - 1.0).abs() < 1e-5);

        let other_grid = GazeNoveltyAnchor::from_features(&[1.0, 0.0], 1, 1, 2).unwrap();
        assert!(a.max_cos_dist(&other_grid).is_none());
    }

    #[test]
    fn split_attention_cue_strips_leading_imperative_and_punctuation() {
        assert_eq!(
            split_attention_cue("Look at the wooden guitar."),
            ("Look at the ".into(), "wooden guitar".into(), ".".into())
        );
        assert_eq!(
            split_attention_cue("coffee mug"),
            ("Look at the ".into(), "coffee mug".into(), ".".into())
        );
        assert_eq!(
            split_attention_cue("Track JP!"),
            ("Track ".into(), "JP".into(), "!".into())
        );
    }

    #[test]
    fn encode_rgb_to_pixtral_packs_and_rejects_bad_dims() {
        let ok_rgb = vec![128u8; 56 * 28 * 3];
        let (patches, pw, ph, gh, gw) = encode_rgb_to_pixtral(&ok_rgb, 56, 28).unwrap();
        assert_eq!((pw, ph, gh, gw), (4, 2, 1, 2));
        assert_eq!(patches.len(), 4 * 2 * 588);
        assert!(encode_rgb_to_pixtral(&vec![0u8; 30 * 28 * 3], 30, 28).is_err());
    }

    #[test]
    fn evaluate_nano_gaze_top9_separates_localized_corner_from_diffuse_absent() {
        let gh = 8;
        let gw = 14;
        let n = gh * gw;
        let mut mqa_absent = vec![vec![vec![0.0f32; n]; 16]];
        mqa_absent[0][0] = vec![0.50 / n as f32; n];
        let mut mass_absent = vec![vec![0.0f32; 16]];
        mass_absent[0][0] = 0.50;
        let map_absent = NanoSparseAttentionMap {
            slot: 30,
            gh,
            gw,
            mqa_per_head: mqa_absent,
            mqa_head_img_mass: mass_absent,
            mqa_head_full_sum: vec![vec![1.0f32; 16]],
            indexer_softmax: vec![vec![0.0f32; n]],
            indexer_raw: vec![vec![0.0f32; n]],
        };
        let r_absent = evaluate_nano_gaze(
            &[map_absent],
            &[(30, 0)],
            None,
            0,
            None,
            None,
            Some(0.36),
            None,
        )
        .unwrap();
        assert!(r_absent.should_hold, "diffuse absent room must hold under top9=0.36");

        let mut corner = vec![0.0f32; n];
        for r in 0..3 {
            for c in 0..3 {
                corner[r * gw + c] = 0.45 / 9.0;
            }
        }
        let mut mqa_corner = vec![vec![vec![0.0f32; n]; 16]];
        mqa_corner[0][0] = corner;
        let mut mass_corner = vec![vec![0.0f32; 16]];
        mass_corner[0][0] = 0.45;
        let map_corner = NanoSparseAttentionMap {
            slot: 30,
            gh,
            gw,
            mqa_per_head: mqa_corner,
            mqa_head_img_mass: mass_corner,
            mqa_head_full_sum: vec![vec![1.0f32; 16]],
            indexer_softmax: vec![vec![0.0f32; n]],
            indexer_raw: vec![vec![0.0f32; n]],
        };
        let r_corner = evaluate_nano_gaze(
            &[map_corner],
            &[(30, 0)],
            None,
            0,
            None,
            None,
            Some(0.36),
            None,
        )
        .unwrap();
        assert!(!r_corner.should_hold, "localized corner must act under top9=0.36");
        assert!((r_corner.loc_top9_mass - 0.45).abs() < 1e-5);
    }

    #[test]
    #[ignore = "requires GB10 GPU + NANO_PILE"]
    fn nano_gaze_probe_gpu_novelty_hold_and_evaluated_smoke() {
        let pile_path = std::env::var("NANO_PILE")
            .expect("set NANO_PILE to Mistral 5 Nano model.pile");
        let _pool = crate::models::nano::cuda::BoundedDevicePool::install(
            std::num::NonZeroU64::new(30u64 << 30).unwrap(),
        );
        let store = crate::persist::read_model_pile_snapshot_read_only(std::path::Path::new(&pile_path))
            .expect("open Nano pile");
        let snap = crate::model_collection::snapshot_model_collection_in(&store).expect("snap");
        let root = crate::selection::select_model_root(
            snap.facts(),
            snap.store(),
            crate::selection::ModelSelector::Only,
        )
        .expect("root");
        let source = crate::models::nano::Nano::from_snapshot(&snap, root).expect("Nano::from_snapshot");
        let loader = crate::models::nano::cuda::Loader::new(crate::models::nano::cuda::CudaDevice::new(0))
            .expect("loader");
        let (model, _timing) = loader
            .upload_prefix_with_vision_timed(source, 30)
            .expect("upload prefix 0..=30 + vision");
        assert!(model.can_probe_gaze(30));
        assert!(model.can_probe_gaze(21));
        assert!(!model.can_probe_gaze(39));
        assert!(!model.can_probe_gaze(12));

        // 1. Uniform neutral grey frame -> should hold under top9=0.36 and return anchor.
        let cfg = GazeProbeConfig::default();
        let grey = vec![110u8; 392 * 224 * 3];
        let out1 = model
            .probe_gaze_rgb(&grey, 392, 224, "Look at the wooden guitar.", &cfg, None)
            .expect("probe 1");
        let (anchor1, r1, vit1, llm1) = match out1 {
            GazeProbeOutcome::Evaluated { readout, vit_ms, llm_ms, anchor, .. } => (anchor, readout, vit_ms, llm_ms),
            _ => panic!("expected Evaluated without anchor"),
        };
        assert!(r1.should_hold, "uniform grey frame must hold under top9=0.36 (got top9={})", r1.loc_top9_mass);
        assert!(r1.loc_top9_mass < 0.36);

        // 2. Identical frame with anchor1 -> NoveltyHold (max_cos_dist ~ 0, LLM skipped!).
        let out2 = model
            .probe_gaze_rgb(&grey, 392, 224, "Look at the wooden guitar.", &cfg, Some(&anchor1))
            .expect("probe 2");
        match out2 {
            GazeProbeOutcome::NoveltyHold { max_cos_dist, vit_ms } => {
                assert!(max_cos_dist < 1e-4, "identical frame cos dist {max_cos_dist}");
                eprintln!("GPU_GAZE_SMOKE: eval1 top9={:.4} vit={:.1}ms llm={:.1}ms | hold2 cos={:.6} vit={:.1}ms", r1.loc_top9_mass, vit1, llm1, max_cos_dist, vit_ms);
            }
            _ => panic!("expected NoveltyHold on identical frame"),
        }

        // 3. Strongly changed frame (bright red square on dark blue) with anchor1 -> wakes and runs LLM!
        let mut changed = vec![20u8; 392 * 224 * 3];
        for y in 0..224 {
            for x in 0..392 {
                let o = (y * 392 + x) * 3;
                if (60..160).contains(&y) && (220..320).contains(&x) {
                    changed[o] = 230; changed[o + 1] = 30; changed[o + 2] = 20;
                } else {
                    changed[o] = 20; changed[o + 1] = 40; changed[o + 2] = 180;
                }
            }
        }
        let out3 = model
            .probe_gaze_rgb(&changed, 392, 224, "Look at the red square.", &cfg, Some(&anchor1))
            .expect("probe 3");
        match out3 {
            GazeProbeOutcome::Evaluated { readout, max_cos_dist, vit_ms, llm_ms, .. } => {
                let d = max_cos_dist.expect("cos dist present");
                assert!(d >= 0.25, "changed frame must exceed novelty threshold (got {d})");
                eprintln!("GPU_GAZE_SMOKE: changed3 cos={:.4} u={:.3} v={:.3} top9={:.4} vit={:.1}ms llm={:.1}ms", d, readout.u, readout.v, readout.loc_top9_mass, vit_ms, llm_ms);
            }
            _ => panic!("expected Evaluated on changed scene"),
        }
    }
}
