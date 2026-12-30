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
    select_wordless_rows, spatial_pool,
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
}
