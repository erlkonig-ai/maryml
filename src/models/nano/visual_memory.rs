//! Zero-Burn NVFP4 visual memory impressions for Mistral 5 Nano (`hidden = 3072`,
//! `1,728 B/tok` = `1,536` packed E2M1 code bytes + `192` E4M3 scale bytes;
//! `27.0 KiB` at `K = 16` tokens).
//!
//! Uses the exact same `[codes || scales]` byte format as
//! [`crate::models::inkling2_loop::visual_memory::VisualImpression`] (and
//! [`crate::models::inkling::fp4quant`]: per-16-element E4M3 block scale with
//! `scale2 = 1.0`, low nibble first), so `faculties::memory::KIND_VISUAL_IMPRESSION_NVFP4`
//! and `drive::context::validate_nvfp4_visual_impression_bytes` work with zero
//! schema changes.

use anyhow::{Result, ensure};
use half::bf16;

pub use crate::models::inkling2_loop::visual_memory::{
    DEFAULT_MAX_TOKENS, ImpressionConfig, VisualImpression, bounded_pool_grid, bytes_per_token,
    select_hybrid_rows, select_top_k_raster, select_wordless_rows, spatial_pool,
};

/// Mistral 5 Nano projected visual token width.
pub const NANO_VISUAL_HIDDEN: usize = 3072;

/// Bytes per NVFP4 visual token for Mistral 5 Nano (`3072/2 + 3072/16 = 1,728`).
pub const NANO_VISUAL_BYTES_PER_TOKEN: usize = NANO_VISUAL_HIDDEN / 2 + NANO_VISUAL_HIDDEN / 16;

/// Hard per-impression ceiling on compact visual memory tokens (`16`, matching
/// `drive::context::MAX_NVFP4_VISUAL_IMPRESSION_TOKENS`).
pub const MAX_NANO_VISUAL_IMPRESSION_TOKENS: usize = DEFAULT_MAX_TOKENS;

/// Pack `[tokens, hidden]` `f32` visual features into a `[codes || scales]`
/// NVFP4 [`VisualImpression`] (`scale2 = 1.0`, per-16 E4M3 block scale, low
/// nibble first).
pub fn pack_visual_impression_nvfp4(feats: &[f32], hidden: usize) -> Result<VisualImpression> {
    let bpt = bytes_per_token(hidden)?;
    ensure!(
        !feats.is_empty() && feats.len().is_multiple_of(hidden),
        "visual feature len {} must be a positive multiple of hidden={hidden}",
        feats.len()
    );
    let tokens = feats.len() / hidden;
    let code_bytes = tokens * (hidden / 2);
    let scale_bytes = tokens * (hidden / 16);
    let mut bytes = vec![0u8; tokens * bpt];
    let (codes, scales) = bytes.split_at_mut(code_bytes);
    debug_assert_eq!(scales.len(), scale_bytes);

    for (blk_idx, block) in feats.chunks_exact(16).enumerate() {
        let (scale_b, unit) = crate::nvfp4::block_unit(block, 1.0);
        scales[blk_idx] = scale_b;
        let code_base = blk_idx * 8;
        for j in 0..8 {
            let lo = crate::nvfp4::code_of(block[2 * j], unit);
            let hi = crate::nvfp4::code_of(block[2 * j + 1], unit);
            codes[code_base + j] = lo | (hi << 4);
        }
    }
    VisualImpression::from_bytes(bytes, hidden)
}

/// Decode a `[codes || scales]` NVFP4 visual impression payload into
/// `[tokens * hidden]` BF16 (`u16` bits) ready for `Session::append_visual_features`.
/// Pack a [`crate::models::inkling2_loop::video_stream::VideoFrameDecision`]
/// (`Keyframe` or `Delta`) into a compact NVFP4 [`VisualImpression`] (`1,728 B/tok`
/// for `hidden = 3072`) ready for `Session::append_visual_impression`.
///
/// Returns `Ok(None)` for [`VideoFrameDecision::Dropped`], and fails loudly if
/// `tokens` exceeds [`MAX_NANO_VISUAL_IMPRESSION_TOKENS`] or `rows.len() != tokens * hidden`.
pub fn pack_video_decision_nvfp4(
    decision: &crate::models::inkling2_loop::video_stream::VideoFrameDecision,
) -> Result<Option<VisualImpression>> {
    use crate::models::inkling2_loop::video_stream::VideoFrameDecision;
    let (tokens, rows) = match decision {
        VideoFrameDecision::Dropped { .. } => return Ok(None),
        VideoFrameDecision::Keyframe { tokens, rows, .. }
        | VideoFrameDecision::Delta { tokens, rows, .. } => (*tokens, rows.as_slice()),
    };
    ensure!(
        tokens > 0 && tokens <= MAX_NANO_VISUAL_IMPRESSION_TOKENS,
        "video decision token count {tokens} outside 1..={MAX_NANO_VISUAL_IMPRESSION_TOKENS}"
    );
    ensure!(
        rows.len() == tokens * NANO_VISUAL_HIDDEN,
        "video decision feature len {} != tokens ({tokens}) * NANO_VISUAL_HIDDEN ({NANO_VISUAL_HIDDEN})",
        rows.len()
    );
    Ok(Some(pack_visual_impression_nvfp4(rows, NANO_VISUAL_HIDDEN)?))
}

pub fn decode_visual_impression_bf16(payload: &[u8], hidden: usize) -> Result<(Vec<u16>, usize)> {
    let bpt = bytes_per_token(hidden)?;
    ensure!(
        !payload.is_empty() && payload.len().is_multiple_of(bpt),
        "malformed NVFP4 visual impression payload ({} bytes is not a positive multiple of {bpt} bytes/token for hidden={hidden})",
        payload.len()
    );
    let tokens = payload.len() / bpt;
    ensure!(
        tokens <= MAX_NANO_VISUAL_IMPRESSION_TOKENS,
        "NVFP4 visual impression has {tokens} tokens, exceeding ceiling {MAX_NANO_VISUAL_IMPRESSION_TOKENS}"
    );
    let code_bytes = tokens * (hidden / 2);
    let (codes, scales) = payload.split_at(code_bytes);
    let mut out = vec![0u16; tokens * hidden];
    for (blk_idx, &scale_b) in scales.iter().enumerate() {
        let unit = crate::nvfp4::e4m3_to_f32(scale_b);
        let code_base = blk_idx * 8;
        let out_base = blk_idx * 16;
        for j in 0..8 {
            let packed = codes[code_base + j];
            let v0 = crate::nvfp4::decode_code(packed & 0xF) * unit;
            let v1 = crate::nvfp4::decode_code((packed >> 4) & 0xF) * unit;
            out[out_base + 2 * j] = bf16::from_f32(v0).to_bits();
            out[out_base + 2 * j + 1] = bf16::from_f32(v1).to_bits();
        }
    }
    Ok((out, tokens))
}


/// Number of cue-attended detail slots [`select_hybrid_rows`] will actually
/// select for `grid` under `config` (`0` when `gh * gw <= config.max_tokens`
/// or when the clamped spatial gist grid consumes the entire `max_tokens`
/// budget, e.g. `3x3` with `max_tokens = 4, gist_grid = (2, 2)`).
pub fn hybrid_detail_budget(grid: (usize, usize), config: ImpressionConfig) -> Result<usize> {
    config.validate()?;
    let (gh, gw) = grid;
    let n = gh * gw;
    ensure!(n > 0, "visual grid must be non-empty");
    if n <= config.max_tokens {
        return Ok(0);
    }
    let raw_gist = (config.gist_grid.0.min(gh), config.gist_grid.1.min(gw));
    let gist = if raw_gist.0 * raw_gist.1 <= config.max_tokens {
        raw_gist
    } else {
        bounded_pool_grid(grid, config.max_tokens)?
    };
    let k_gist = gist.0 * gist.1;
    Ok((config.max_tokens - k_gist).min(n))
}

/// Select and pack `[gh * gw, hidden]` projected visual features into a compact
/// NVFP4 [`VisualImpression`] (`<= config.max_tokens`).
///
/// Returns `(impression, used_attended_selection)`:
/// * When [`hybrid_detail_budget`] is positive and `scores` is `Some(s)`, runs
///   [`select_hybrid_rows`] (spatial gist + top-attended tokens in raster order)
///   and returns `used_attended_selection = true`.
/// * Otherwise falls back to [`select_wordless_rows`] (`SpatialPool`, or
///   verbatim retention when `gh * gw <= config.max_tokens`) and returns
///   `used_attended_selection = false`.
pub fn encode_cued_impression_rows(
    feats: &[f32],
    grid: (usize, usize),
    hidden: usize,
    scores: Option<&[f32]>,
    config: ImpressionConfig,
) -> Result<(VisualImpression, bool)> {
    config.validate()?;
    let (gh, gw) = grid;
    let n = gh * gw;
    ensure!(
        n > 0 && feats.len() == n * hidden,
        "visual feature len {} != {}*{}*{}",
        feats.len(),
        gh,
        gw,
        hidden
    );
    let k_detail = hybrid_detail_budget(grid, config)?;
    let (selected, used_attended) = if k_detail > 0 {
        if let Some(sc) = scores {
            let (rows, _) = select_hybrid_rows(feats, grid, hidden, sc, config)?;
            (rows, true)
        } else {
            let (rows, _) = select_wordless_rows(feats, grid, hidden, config)?;
            (rows, false)
        }
    } else {
        let (rows, _) = select_wordless_rows(feats, grid, hidden, config)?;
        (rows, false)
    };
    let imp = pack_visual_impression_nvfp4(&selected, hidden)?;
    Ok((imp, used_attended))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nano_nvfp4_visual_impression_roundtrip_size_and_validation() {
        assert_eq!(bytes_per_token(NANO_VISUAL_HIDDEN).unwrap(), 1728);
        assert_eq!(NANO_VISUAL_BYTES_PER_TOKEN, 1728);

        // Synthetic 16 x 3072 visual feature rows with realistic activation spread
        let mut x = 0x1234_5678u64;
        let rows: Vec<f32> = (0..16 * NANO_VISUAL_HIDDEN)
            .map(|i| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((x >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                u * (0.5 + (i % 7) as f32 * 0.35)
            })
            .collect();

        let imp = pack_visual_impression_nvfp4(&rows, NANO_VISUAL_HIDDEN).unwrap();
        assert_eq!(imp.tokens, 16);
        assert_eq!(imp.as_bytes().len(), 16 * 1728);

        let (decoded_bf16, tok) =
            decode_visual_impression_bf16(imp.as_bytes(), NANO_VISUAL_HIDDEN).unwrap();
        assert_eq!(tok, 16);
        assert_eq!(decoded_bf16.len(), 16 * NANO_VISUAL_HIDDEN);

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b_bits) in rows.iter().zip(&decoded_bf16) {
            let b = bf16::from_bits(b_bits).to_f32() as f64;
            let af = a as f64;
            dot += af * b;
            na += af * af;
            nb += b * b;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.99, "expected NVFP4 round-trip cosine > 0.99, got {cos}");

        // Reject empty, misaligned, and > 16-token payloads
        assert!(decode_visual_impression_bf16(&[], NANO_VISUAL_HIDDEN).is_err());
        assert!(decode_visual_impression_bf16(&vec![0u8; 1729], NANO_VISUAL_HIDDEN).is_err());
        assert!(decode_visual_impression_bf16(&vec![0u8; 17 * 1728], NANO_VISUAL_HIDDEN).is_err());

        // Wordless pooling retains small grids verbatim and caps narrow/large grids
        assert_eq!(bounded_pool_grid((2, 2), 16).unwrap(), (2, 2));
        assert_eq!(bounded_pool_grid((1, 32), 16).unwrap(), (1, 16));
        assert_eq!(bounded_pool_grid((18, 24), 16).unwrap(), (4, 4));
    }

    #[test]
    fn encode_cued_impression_rows_tracks_actual_selection_outcome_and_narrow_grids() {
        let cfg = ImpressionConfig::default();
        // 1x16 (448x28) fits verbatim -> used_attended MUST be false even when scores supplied
        let feats_16: Vec<f32> = (0..16 * NANO_VISUAL_HIDDEN)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let scores_16: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let (imp16, used16) = encode_cued_impression_rows(
            &feats_16,
            (1, 16),
            NANO_VISUAL_HIDDEN,
            Some(&scores_16),
            cfg,
        )
        .unwrap();
        assert!(!used16);
        assert_eq!(imp16.bytes.len(), 16 * NANO_VISUAL_BYTES_PER_TOKEN);

        // 1x17 (476x28) exceeds max_tokens=16 -> clamps 2x2 gist to 1x2 + 14 attended -> used_attended=true
        let feats_17: Vec<f32> = (0..17 * NANO_VISUAL_HIDDEN)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.05)
            .collect();
        let scores_17: Vec<f32> = (0..17).map(|i| if i == 16 { 10.0 } else { i as f32 * 0.1 }).collect();
        let (imp17, used17) = encode_cued_impression_rows(
            &feats_17,
            (1, 17),
            NANO_VISUAL_HIDDEN,
            Some(&scores_17),
            cfg,
        )
        .unwrap();
        assert!(used17);
        assert_eq!(imp17.bytes.len(), 16 * NANO_VISUAL_BYTES_PER_TOKEN);

        // Opposing scores on identical 8x14 image produce distinct NVFP4 impressions
        let feats_112: Vec<f32> = (0..112 * NANO_VISUAL_HIDDEN)
            .map(|i| {
                let row = i / NANO_VISUAL_HIDDEN;
                let col = i % NANO_VISUAL_HIDDEN;
                ((row as f32 * 0.03) + ((col % 19) as f32 - 9.0) * 0.02)
            })
            .collect();
        let mut sc_a = vec![0.01f32; 112];
        let mut sc_b = vec![0.01f32; 112];
        for i in 0..12 {
            sc_a[i] = 1.0;
            sc_b[111 - i] = 1.0;
        }
        let (imp_a, ua) = encode_cued_impression_rows(&feats_112, (8, 14), NANO_VISUAL_HIDDEN, Some(&sc_a), cfg).unwrap();
        let (imp_b, ub) = encode_cued_impression_rows(&feats_112, (8, 14), NANO_VISUAL_HIDDEN, Some(&sc_b), cfg).unwrap();
        let (imp_w, uw) = encode_cued_impression_rows(&feats_112, (8, 14), NANO_VISUAL_HIDDEN, None, cfg).unwrap();
        assert!(ua && ub && !uw);
        assert_ne!(imp_a.bytes, imp_b.bytes);
        assert_ne!(imp_a.bytes, imp_w.bytes);

        // Non-default configs where gist fills max_tokens (k_detail == 0):
        // must report used_attended = false and yield identical gist-only bytes
        // regardless of opposing attention scores.
        for &(grid, max_tokens, gist_grid) in &[((3usize, 3usize), 4usize, (2usize, 2usize)), ((5, 5), 16, (4, 4))] {
            let n = grid.0 * grid.1;
            let f_edge: Vec<f32> = (0..n * NANO_VISUAL_HIDDEN)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
                .collect();
            let s1: Vec<f32> = (0..n).map(|i| (i + 1) as f32).collect();
            let s2: Vec<f32> = (0..n).map(|i| (n - i) as f32).collect();
            let edge_cfg = ImpressionConfig { max_tokens, gist_grid };
            assert_eq!(hybrid_detail_budget(grid, edge_cfg).unwrap(), 0);
            let (i1, u1) = encode_cued_impression_rows(&f_edge, grid, NANO_VISUAL_HIDDEN, Some(&s1), edge_cfg).unwrap();
            let (i2, u2) = encode_cued_impression_rows(&f_edge, grid, NANO_VISUAL_HIDDEN, Some(&s2), edge_cfg).unwrap();
            assert!(!u1 && !u2, "expected used_attended=false when k_detail=0 for {grid:?}");
            assert_eq!(i1.bytes, i2.bytes, "gist-only output must be score-invariant for {grid:?}");
        }
    }

    #[test]
    fn pack_video_decision_nvfp4_handles_dropped_keyframe_delta_and_token_cap() {
        use crate::models::inkling2_loop::video_stream::{VideoFrameDecision, VideoStreamConfig, VideoStreamEncoder};

        let dropped = VideoFrameDecision::Dropped {
            mean_cos_dist: 0.01,
            max_cos_dist: 0.05,
            delta_cos_dist: 0.02,
        };
        assert!(pack_video_decision_nvfp4(&dropped).unwrap().is_none());

        let grid = (4, 8); // 32 patches
        let n = grid.0 * grid.1;
        let mut f0 = vec![0.0f32; n * NANO_VISUAL_HIDDEN];
        for i in 0..f0.len() {
            f0[i] = ((i % 31) as f32 - 15.0) * 0.04;
        }
        let mut f1 = f0.clone();
        for p in [9usize, 10, 17, 18] {
            for d in 0..NANO_VISUAL_HIDDEN {
                f1[p * NANO_VISUAL_HIDDEN + d] = -f0[p * NANO_VISUAL_HIDDEN + d];
            }
        }
        let mut enc = VideoStreamEncoder::new(VideoStreamConfig::nano_pixtral_default()).unwrap();
        let d_kf = enc.step(&f0, grid, NANO_VISUAL_HIDDEN).unwrap();
        let imp_kf = pack_video_decision_nvfp4(&d_kf).unwrap().unwrap();
        assert_eq!(imp_kf.tokens, 16);
        assert_eq!(imp_kf.as_bytes().len(), 16 * NANO_VISUAL_BYTES_PER_TOKEN);
        let (bf16_kf, tok_kf) = decode_visual_impression_bf16(imp_kf.as_bytes(), NANO_VISUAL_HIDDEN).unwrap();
        assert_eq!(tok_kf, 16);
        assert_eq!(bf16_kf.len(), 16 * NANO_VISUAL_HIDDEN);

        let d_delta = enc.step(&f1, grid, NANO_VISUAL_HIDDEN).unwrap();
        assert!(matches!(d_delta, VideoFrameDecision::Delta { tokens: 8, .. }));
        let imp_delta = pack_video_decision_nvfp4(&d_delta).unwrap().unwrap();
        assert_eq!(imp_delta.tokens, 8);
        assert_eq!(imp_delta.as_bytes().len(), 8 * NANO_VISUAL_BYTES_PER_TOKEN);
        let (bf16_d, tok_d) = decode_visual_impression_bf16(imp_delta.as_bytes(), NANO_VISUAL_HIDDEN).unwrap();
        assert_eq!(tok_d, 8);
        // Verify cosine fidelity > 0.99 against f32 delta rows
        let VideoFrameDecision::Delta { rows, .. } = d_delta else { unreachable!() };
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b_bits) in rows.iter().zip(bf16_d.iter()) {
            let b = half::bf16::from_bits(b_bits).to_f32() as f64;
            let af = a as f64;
            dot += af * b;
            na += af * af;
            nb += b * b;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.99, "expected NVFP4 delta cos > 0.99, got {cos}");

        // Over-cap (> 16 tokens) fails loudly at pack time
        let over = VideoFrameDecision::Keyframe {
            tokens: 17,
            rows: vec![0.1f32; 17 * NANO_VISUAL_HIDDEN],
            mean_cos_dist: 1.0,
            max_cos_dist: 1.0,
            delta_cos_dist: 1.0,
        };
        assert!(pack_video_decision_nvfp4(&over).is_err());

        // Astra 6a1c7995 + Pisib dad391ca: 4 x 2304 Mini rows (9216 == 3 x 3072) MUST be rejected!
        let mini_wrong_hidden = VideoFrameDecision::Keyframe {
            tokens: 4,
            rows: vec![0.1f32; 4 * 2304],
            mean_cos_dist: 1.0,
            max_cos_dist: 1.0,
            delta_cos_dist: 1.0,
        };
        assert!(pack_video_decision_nvfp4(&mini_wrong_hidden).is_err());
    }
}
