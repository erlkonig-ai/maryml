//! Zero-Sampling Compressed Visual Memory Study on Frozen Inkling 2 Mini (`11038dc0`).
//!
//! Strictly non-sampling (zero generated tokens; synthetic multi-object scenes
//! composited on real Reachy room backgrounds + unmodified `KIND_GAZE` Reachy
//! room photographs read read-only from `self.pile`):
//!
//! Evaluates whether a frozen Inkling 2 Mini wake can *see* a compact visual
//! memory (`K = 4..64` visual tokens injected directly via
//! `MiniSession::append_with_image_rows`, stored in production `NVFP4` at
//! `1,296 bytes/token` — `20.25 KiB` at `K=16`, smaller than a real JPEG!)
//! instead of today's blind `[image memory @ ...]` placeholder.
//!
//! Compares side-by-side:
//! - `Full` (`N` native vision-tower tokens, `f32` and `+NVFP4`)
//! - `Blind` (`0` visual tokens, `[image memory @ ...]`)
//! - `SpatialPool` (uniform 2D grid average pooling, 0 params)
//! - `ToMe` (iterative cosine-similarity weighted token merging, 0 params)
//! - `SalientDev` (context-free L2 deviation from image mean, 0 params)
//! - `AttnPick_All` (top-K by Inkling 2 Mini's own global decoder attention across all 8 global visits)
//! - `AttnPick_P0` (top-K by Pass-0 global attention only: `L5 + L11_p0 + L17_p0`)
//! - `AttnPick_MaxH` (top-K by max-head global attention)
//! - `Hybrid_25_75` (`K/4` SpatialPool gist + `3K/4` AttnPick_All detail)
//! - Production GPU `NVFP4` (`quantize_nvfp4` -> `dequantize_nvfp4`) round-trip on surviving tokens.

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use anybytes::{Bytes, View};
use burn::backend::cuda::CudaDevice;
use burn::tensor::{Tensor, TensorData};
use mary::model_collection::{
    open_model_collection, parse_collection_handle, snapshot_model_collection_for,
};
use mary::models::inkling::fp4quant::{dequantize_nvfp4, quantize_nvfp4};
use mary::models::inkling::seam::{Bk, client_of, handle_of, tensor_of};
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession, Rows};
use mary::models::inkling2_loop::vision_input::{Geometry, Pixels, Raster, preprocess};
use mary::persist::read_model_pile_snapshot_read_only;
use triblespace::core::attribute::Attribute;
use triblespace::core::metadata;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
use triblespace::prelude::inlineencodings::{F64, GenId, Handle};
use triblespace::prelude::*;

const KIND_GAZE: Id = id_hex!("F8026BC298568981365790167D946E00");

fn pinned_foreign<S: triblespace::core::inline::InlineEncoding>(id: Id) -> Attribute<S> {
    Attribute::<S>::from_fragment_unchecked(triblespace::core::trible::Fragment::rooted(
        id,
        TribleSet::new(),
    ))
}

mod body_capture {
    use super::*;
    use std::sync::LazyLock;
    #[allow(non_upper_case_globals)]
    pub static frame: LazyLock<Attribute<Handle<RawBytes>>> =
        LazyLock::new(|| pinned_foreign(id_hex!("FC033C3E4E74105D83E8C44004AD8EB7")));
    #[allow(non_upper_case_globals)]
    pub static note: LazyLock<Attribute<Handle<UTF8String>>> =
        LazyLock::new(|| pinned_foreign(id_hex!("4E12AEBAB07830F8EEEF997957EA27D4")));
}

mod body_gaze {
    use super::*;
    use std::sync::LazyLock;
    #[allow(non_upper_case_globals)]
    pub static aimed_in: LazyLock<Attribute<GenId>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("35A2E6E4E5867735C9E325B50305FA91")));
    #[allow(non_upper_case_globals)]
    pub static u: LazyLock<Attribute<F64>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("4978742E89B52D0749B49B2C09C84DC7")));
    #[allow(non_upper_case_globals)]
    pub static v: LazyLock<Attribute<F64>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("96EA6B952DC6B90BD9A403254FED1713")));
}

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn u01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            let j = self.range(i + 1);
            xs.swap(i, j);
        }
    }
}

fn encode_str(model: &MiniModel, s: &str) -> Result<Vec<u32>> {
    let enc = model
        .content_tokenizer()
        .encode(s, false)
        .map_err(|e| anyhow::anyhow!("encode {s:?}: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = logits.iter().map(|&x| ((x - max_v) as f64).exp()).sum();
    let lse = max_v as f64 + sum_exp.ln();
    logits.iter().map(|&x| (x as f64 - lse) as f32).collect()
}

fn resize_rgb(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let sy = (((y as f32 + 0.5) / dh as f32) * sh as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for x in 0..dw {
            let sx =
                (((x as f32 + 0.5) / dw as f32) * sw as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let i00 = (y0 * sw + x0) * 3;
            let i10 = (y0 * sw + x1) * 3;
            let i01 = (y1 * sw + x0) * 3;
            let i11 = (y1 * sw + x1) * 3;
            let dst = (y * dw + x) * 3;
            for c in 0..3 {
                let top = src[i00 + c] as f32 * (1.0 - fx) + src[i10 + c] as f32 * fx;
                let bot = src[i01 + c] as f32 * (1.0 - fx) + src[i11 + c] as f32 * fx;
                out[dst + c] = (top * (1.0 - fy) + bot * fy).clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// GPU NVFP4 round-trip (`quantize_nvfp4` -> `dequantize_nvfp4`) over `[rows, h]`
/// f32 visual tokens. Returns `(dequantized_rows, packed_bytes, mean_cosine)`.
fn nvfp4_roundtrip_rows(rows: &[f32], n_tok: usize, h: usize, dev: &CudaDevice) -> (Vec<f32>, usize, f32) {
    assert_eq!(rows.len(), n_tok * h);
    assert!(h % 16 == 0, "NVFP4 requires hidden width divisible by 16");
    if n_tok == 0 {
        return (Vec::new(), 0, 1.0);
    }
    let t = Tensor::<Bk, 2>::from_data(TensorData::new(rows.to_vec(), [n_tok, h]), dev);
    let client = client_of(&t);
    let src_h = handle_of(t);
    let (codes, scales) = quantize_nvfp4(&client, &src_h, n_tok, h);
    let back_h = dequantize_nvfp4(&client, &codes, &scales, n_tok, h);
    let back_t = tensor_of(client, dev.clone(), back_h, n_tok, h);
    let back: Vec<f32> = back_t
        .into_data()
        .convert::<f32>()
        .to_vec()
        .expect("dequant f32");
    // Exact NVFP4 byte footprint: 4-bit codes (h/2 bytes) + 8-bit E4M3 scale per 16 (h/16 bytes)
    let packed_bytes = n_tok * (h / 2 + h / 16);
    let mut cos_sum = 0.0f64;
    for r in 0..n_tok {
        let a = &rows[r * h..(r + 1) * h];
        let b = &back[r * h..(r + 1) * h];
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        cos_sum += dot / ((na * nb).sqrt().max(1e-12));
    }
    (back, packed_bytes, (cos_sum / n_tok as f64) as f32)
}

/// Uniform 2D spatial average pooling from `(gh, gw)` projected tokens to `(th, tw)` cells.
fn spatial_pool(feats: &[f32], gh: usize, gw: usize, h: usize, th: usize, tw: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; th * tw * h];
    for r in 0..th {
        let y0 = (r * gh) / th;
        let y1 = (((r + 1) * gh) / th).max(y0 + 1).min(gh);
        for c in 0..tw {
            let x0 = (c * gw) / tw;
            let x1 = (((c + 1) * gw) / tw).max(x0 + 1).min(gw);
            let cnt = ((y1 - y0) * (x1 - x0)) as f32;
            let dst = (r * tw + c) * h;
            for y in y0..y1 {
                for x in x0..x1 {
                    let src = (y * gw + x) * h;
                    for d in 0..h {
                        out[dst + d] += feats[src + d];
                    }
                }
            }
            for d in 0..h {
                out[dst + d] /= cnt;
            }
        }
    }
    out
}

fn spatial_grid_for_k(k: usize, gh: usize, gw: usize) -> (usize, usize) {
    match k {
        64 => (8, 8),
        32 => (4, 8),
        16 => (4, 4),
        8 => (2, 4),
        4 => (2, 2),
        other => {
            let side = (other as f32).sqrt().round().max(1.0) as usize;
            (side.min(gh), (other / side).max(1).min(gw))
        }
    }
}

/// Top-K token selection preserving original raster order (index ascending).
fn select_top_k_raster(feats: &[f32], scores: &[f32], h: usize, k: usize) -> (Vec<f32>, Vec<usize>) {
    let n = scores.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut picked: Vec<usize> = order.into_iter().take(k.min(n)).collect();
    picked.sort_unstable();
    let mut out = Vec::with_capacity(picked.len() * h);
    for &idx in &picked {
        out.extend_from_slice(&feats[idx * h..(idx + 1) * h]);
    }
    (out, picked)
}

/// Context-free saliency: L2 deviation from image mean token `||f_i - mean(f)||_2`.
fn salient_dev_scores(feats: &[f32], n: usize, h: usize) -> Vec<f32> {
    let mut mean = vec![0.0f64; h];
    for i in 0..n {
        let row = &feats[i * h..(i + 1) * h];
        for d in 0..h {
            mean[d] += row[d] as f64;
        }
    }
    for d in 0..h {
        mean[d] /= n as f64;
    }
    (0..n)
        .map(|i| {
            let row = &feats[i * h..(i + 1) * h];
            let mut s = 0.0f64;
            for d in 0..h {
                let diff = row[d] as f64 - mean[d];
                s += diff * diff;
            }
            s.sqrt() as f32
        })
        .collect()
}

/// Iterative cosine-similarity Token Merging (ToMe) down to `k` weighted centroids,
/// ordered by earliest member raster index.
fn tome_merge(feats: &[f32], n: usize, h: usize, target_k: usize) -> Vec<f32> {
    if target_k >= n {
        return feats.to_vec();
    }
    struct Cluster {
        vec: Vec<f32>,
        norm: f32,
        weight: f32,
        first_idx: usize,
    }
    let norm_of = |v: &[f32]| -> f32 {
        v.iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt()
            .max(1e-12) as f32
    };
    let mut clusters: Vec<Cluster> = (0..n)
        .map(|i| {
            let v = feats[i * h..(i + 1) * h].to_vec();
            let norm = norm_of(&v);
            Cluster {
                vec: v,
                norm,
                weight: 1.0,
                first_idx: i,
            }
        })
        .collect();

    // Precompute pairwise cosine upper triangle and greedily merge top pairs in rounds
    // (bipartite / greedy exact merge until clusters.len() == target_k).
    while clusters.len() > target_k {
        let m = clusters.len();
        let to_merge = ((m - target_k).min(m / 2)).max(1);
        // Find best match for each even-indexed token against odd-indexed tokens (standard ToMe bipartite)
        let mut best_for_a: Vec<(usize, usize, f32)> = Vec::with_capacity(m / 2);
        for a_i in (0..m).step_by(2) {
            let mut best_b = usize::MAX;
            let mut best_sim = f32::NEG_INFINITY;
            let va = &clusters[a_i].vec;
            let na = clusters[a_i].norm;
            for b_i in (1..m).step_by(2) {
                let vb = &clusters[b_i].vec;
                let mut dot = 0.0f32;
                for d in 0..h {
                    dot += va[d] * vb[d];
                }
                let sim = dot / (na * clusters[b_i].norm);
                if sim > best_sim {
                    best_sim = sim;
                    best_b = b_i;
                }
            }
            if best_b != usize::MAX {
                best_for_a.push((a_i, best_b, best_sim));
            }
        }
        best_for_a.sort_by(|x, y| y.2.total_cmp(&x.2));
        let mut merged_away = vec![false; m];
        for &(a_i, b_i, _) in best_for_a.iter().take(to_merge) {
            merged_away[a_i] = true;
            let wa = clusters[a_i].weight;
            let wb = clusters[b_i].weight;
            let wtot = wa + wb;
            let a_first = clusters[a_i].first_idx;
            let a_vec = clusters[a_i].vec.clone();
            let cb = &mut clusters[b_i];
            for d in 0..h {
                cb.vec[d] = (cb.vec[d] * wb + a_vec[d] * wa) / wtot;
            }
            cb.weight = wtot;
            cb.norm = norm_of(&cb.vec);
            cb.first_idx = cb.first_idx.min(a_first);
        }
        let mut next = Vec::with_capacity(m - to_merge);
        for (i, c) in clusters.into_iter().enumerate() {
            if !merged_away[i] {
                next.push(c);
            }
        }
        clusters = next;
    }
    clusters.sort_by_key(|c| c.first_idx);
    let mut out = Vec::with_capacity(clusters.len() * h);
    for c in clusters {
        out.extend_from_slice(&c.vec);
    }
    out
}

/// Hybrid visual memory: `k_gist` coarse SpatialPool tokens followed by `k - k_gist`
/// top attention-picked detail tokens (in raster order).
fn hybrid_gist_and_attn(
    feats: &[f32],
    scores: &[f32],
    gh: usize,
    gw: usize,
    h: usize,
    k: usize,
) -> Vec<f32> {
    let (th, tw) = match k {
        32 => (2, 4), // 8 gist + 24 attn
        16 => (2, 2), // 4 gist + 12 attn
        8 => (1, 2),  // 2 gist + 6 attn
        _ => (2, 2),
    };
    let k_gist = th * tw;
    let k_attn = k.saturating_sub(k_gist);
    let mut out = spatial_pool(feats, gh, gw, h, th, tw);
    let (detail, _) = select_top_k_raster(feats, scores, h, k_attn);
    out.extend_from_slice(&detail);
    out
}

// ============================================================================
// Suite 1: Controlled 4-Quadrant Multi-Object Scenes on Real Room Backgrounds
// ============================================================================

const S1_W: usize = 640;
const S1_H: usize = 400;
const COLOR_RGB: [[f32; 3]; 4] = [
    [232.0, 32.0, 32.0],  // red
    [32.0, 82.0, 236.0],  // blue
    [36.0, 198.0, 58.0],  // green
    [242.0, 212.0, 28.0], // yellow
];
const COLOR_NAMES: [&str; 4] = ["red", "blue", "green", "yellow"];
const SHAPE_NAMES: [&str; 4] = ["circle", "square", "triangle", "cross"];
const QUAD_NAMES: [&str; 4] = ["top-left", "top-right", "bottom-left", "bottom-right"];

#[derive(Clone, Copy)]
struct QuadObj {
    color: usize,
    shape: usize,
    cx: f32,
    cy: f32,
    r: f32,
}

struct ControlledScene {
    objs: [QuadObj; 4], // indexed by quadrant 0=TL, 1=TR, 2=BL, 3=BR
    att_q: usize,
    unatt_q: usize,
    rgb: Vec<u8>,
}

fn shape_coverage(shape: usize, dx: f32, dy: f32, r: f32) -> f32 {
    match shape {
        0 => (r + 1.0 - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0), // circle
        1 => (r * 0.88 + 1.0 - dx.abs().max(dy.abs())).clamp(0.0, 1.0), // square
        2 => {
            // upward equilateral-ish triangle
            let top_y = -1.12 * r;
            let bot_y = 0.88 * r;
            let h = bot_y - top_y;
            let d_bot = dy - bot_y;
            let half_b = 1.12 * r;
            let norm = (h * h + half_b * half_b).sqrt();
            let d_right = (h * dx - half_b * (dy - top_y)) / norm;
            let d_left = (-h * dx - half_b * (dy - top_y)) / norm;
            (1.0 - d_bot.max(d_right).max(d_left)).clamp(0.0, 1.0)
        }
        _ => {
            // bold plus / cross
            let arm = r * 0.34;
            let len = r * 1.02;
            let hbar = (len + 1.0 - dx.abs()).min(arm + 1.0 - dy.abs());
            let vbar = (arm + 1.0 - dx.abs()).min(len + 1.0 - dy.abs());
            hbar.max(vbar).clamp(0.0, 1.0)
        }
    }
}

fn build_controlled_scenes(
    rng: &mut Rng,
    real_bgs: &[(usize, usize, Arc<Vec<u8>>)],
    n_scenes: usize,
) -> Vec<ControlledScene> {
    let mut scenes = Vec::with_capacity(n_scenes);
    for i in 0..n_scenes {
        let mut colors = [0usize, 1, 2, 3];
        let mut shapes = [0usize, 1, 2, 3];
        rng.shuffle(&mut colors);
        rng.shuffle(&mut shapes);
        let att_q = i % 4;
        let unatt_q = (att_q + 1 + rng.range(3)) % 4;
        let mut objs = [QuadObj {
            color: 0,
            shape: 0,
            cx: 0.0,
            cy: 0.0,
            r: 36.0,
        }; 4];
        for q in 0..4 {
            let x_lo = if (q & 1) == 0 { 68.0 } else { 388.0 };
            let x_hi = if (q & 1) == 0 { 252.0 } else { 572.0 };
            let y_lo = if (q >> 1) == 0 { 56.0 } else { 256.0 };
            let y_hi = if (q >> 1) == 0 { 144.0 } else { 344.0 };
            let cx = x_lo + (x_hi - x_lo) * rng.u01();
            let cy = y_lo + (y_hi - y_lo) * rng.u01();
            objs[q] = QuadObj {
                color: colors[q],
                shape: shapes[q],
                cx,
                cy,
                r: 36.0,
            };
        }
        let (bw, bh, brgb) = &real_bgs[i % real_bgs.len()];
        let mut rgb = resize_rgb(brgb, *bw, *bh, S1_W, S1_H);
        // Slightly darken room background (0.68x) + crisp dark outline around each shape
        // so real cluttered backgrounds stay realistic while shapes remain unambiguously legible.
        for p in rgb.iter_mut() {
            *p = ((*p as f32) * 0.68) as u8;
        }
        for y in 0..S1_H {
            let yf = y as f32;
            for x in 0..S1_W {
                let xf = x as f32;
                let off = (y * S1_W + x) * 3;
                let mut r = rgb[off] as f32;
                let mut g = rgb[off + 1] as f32;
                let mut b = rgb[off + 2] as f32;
                for o in &objs {
                    let dx = xf - o.cx;
                    let dy = yf - o.cy;
                    let cov_out = shape_coverage(o.shape, dx, dy, o.r + 3.0);
                    let cov_in = shape_coverage(o.shape, dx, dy, o.r);
                    if cov_out > 0.0 {
                        r = r * (1.0 - cov_out) + 18.0 * cov_out;
                        g = g * (1.0 - cov_out) + 18.0 * cov_out;
                        b = b * (1.0 - cov_out) + 18.0 * cov_out;
                    }
                    if cov_in > 0.0 {
                        let col = COLOR_RGB[o.color];
                        r = r * (1.0 - cov_in) + col[0] * cov_in;
                        g = g * (1.0 - cov_in) + col[1] * cov_in;
                        b = b * (1.0 - cov_in) + col[2] * cov_in;
                    }
                }
                rgb[off] = r.clamp(0.0, 255.0) as u8;
                rgb[off + 1] = g.clamp(0.0, 255.0) as u8;
                rgb[off + 2] = b.clamp(0.0, 255.0) as u8;
            }
        }
        scenes.push(ControlledScene {
            objs,
            att_q,
            unatt_q,
            rgb,
        });
    }
    scenes
}

// ============================================================================
// Suite 2: Real Unmodified KIND_GAZE Desk Photographs from self.pile
// ============================================================================

struct RealPhoto {
    gaze_hex: String,
    obj_key: &'static str,
    phrase: &'static str,
    jpeg_bytes: usize,
    w: usize,
    h: usize,
    rgb_full: Arc<Vec<u8>>,
    u: f32,
    v: f32,
}

fn normalize_desk_object(note: &str) -> Option<(&'static str, &'static str)> {
    let low = note.to_lowercase();
    if low.contains("guitar") {
        return Some(("guitar", "acoustic guitar on the wall"));
    }
    if low.contains("piano") {
        return Some(("piano", "upright piano"));
    }
    if low.contains("monitor") || low.contains("screen") {
        return Some(("monitor", "computer monitor"));
    }
    if low.contains("headphone") {
        return Some(("headphones", "headphones"));
    }
    if low.contains("cushion") || low.contains("cat bed") || low.contains("pi") {
        return Some(("cushion", "grey cushion"));
    }
    if low.contains("framed drawing") {
        return Some(("drawing", "framed drawing on the wall"));
    }
    if low.contains("bookshelf") {
        return Some(("bookshelf", "bookshelf"));
    }
    if low.contains("white mug") || low.contains("mug") {
        return Some(("mug", "white mug"));
    }
    if low.contains("white charger") {
        return Some(("charger", "white charger on the desk"));
    }
    if low.contains("lite head") || low.contains("robot") {
        return Some(("robot", "white robot head"));
    }
    if low.contains("lamp") {
        return Some(("lamp", "hanging globe lamp"));
    }
    None
}

// ============================================================================
// Chat Framing & Forced-Choice Scoring Helpers (ZERO SAMPLING)
// ============================================================================

struct PromptParts {
    sys_prefix: Vec<u32>,
    blind_prefix: Vec<u32>,
    img_id: u32,
}

impl PromptParts {
    fn new(model: &MiniModel) -> Result<Self> {
        let mut sys_prefix = Vec::new();
        sys_prefix.push(Marker::MessageSystem.id());
        sys_prefix.push(Marker::ContentText.id());
        sys_prefix.extend(encode_str(model, "Thinking effort level: 0")?);
        sys_prefix.push(Marker::EndMessage.id());

        let mut blind_prefix = sys_prefix.clone();
        blind_prefix.push(Marker::MessageUser.id());
        blind_prefix.push(Marker::ContentText.id());
        blind_prefix.extend(encode_str(
            model,
            "[image memory @ 2026-12-13T12:00:00..2026-12-13T12:00:00]",
        )?);
        blind_prefix.push(Marker::EndMessage.id());

        Ok(Self {
            sys_prefix,
            blind_prefix,
            img_id: model.image_token_id(),
        })
    }

    /// Build `[system, user_image(k_tokens), user_text(prompt), model_text(answer_prefix)]`.
    /// Returns `(ids, img_range, user_text_range)`.
    fn build_with_image(
        &self,
        model: &MiniModel,
        k_tokens: usize,
        user_text: &str,
        answer_prefix: Option<&str>,
    ) -> Result<(Vec<u32>, std::ops::Range<usize>, std::ops::Range<usize>)> {
        let mut ids = self.sys_prefix.clone();
        ids.push(Marker::MessageUser.id());
        ids.push(Marker::ContentImage.id());
        let img_start = ids.len();
        ids.extend(std::iter::repeat_n(self.img_id, k_tokens));
        let img_end = ids.len();
        ids.push(Marker::EndMessage.id());

        ids.push(Marker::MessageUser.id());
        ids.push(Marker::ContentText.id());
        let q_start = ids.len();
        ids.extend(encode_str(model, user_text)?);
        let q_end = ids.len();
        ids.push(Marker::EndMessage.id());

        if let Some(ap) = answer_prefix {
            ids.push(Marker::MessageModel.id());
            ids.push(Marker::ContentText.id());
            if !ap.is_empty() {
                ids.extend(encode_str(model, ap)?);
            }
        }
        Ok((ids, img_start..img_end, q_start..q_end))
    }

    fn build_blind(
        &self,
        model: &MiniModel,
        user_text: &str,
        answer_prefix: &str,
    ) -> Result<Vec<u32>> {
        let mut ids = self.blind_prefix.clone();
        ids.push(Marker::MessageUser.id());
        ids.push(Marker::ContentText.id());
        ids.extend(encode_str(model, user_text)?);
        ids.push(Marker::EndMessage.id());
        ids.push(Marker::MessageModel.id());
        ids.push(Marker::ContentText.id());
        if !answer_prefix.is_empty() {
            ids.extend(encode_str(model, answer_prefix)?);
        }
        Ok(ids)
    }
}

/// Evaluate single-token forced-choice candidates at the last position of `ids`.
/// Returns `(correct, true_cand_nll_normalized_over_candidates, raw_true_token_nll)`.
fn score_forced_choice(
    session: &mut MiniSession,
    ids: &[u32],
    image_rows: Option<&[f32]>,
    cand_tok_ids: &[u32],
    truth_idx: usize,
) -> Result<(bool, f32, f32)> {
    session.reset();
    let lg = match image_rows {
        Some(rows) => session.append_with_image_rows(ids, rows, Rows::Last)?,
        None => session.append(ids, Rows::Last)?,
    };
    let lsm = log_softmax(&lg.values);
    let mut best_i = 0usize;
    let mut best_lp = f32::NEG_INFINITY;
    let mut cand_lps = Vec::with_capacity(cand_tok_ids.len());
    for (i, &tid) in cand_tok_ids.iter().enumerate() {
        let lp = lsm[tid as usize];
        cand_lps.push(lp);
        if lp > best_lp {
            best_lp = lp;
            best_i = i;
        }
    }
    let m = best_lp;
    let lse = m + cand_lps
        .iter()
        .map(|&v| ((v - m) as f64).exp())
        .sum::<f64>()
        .ln() as f32;
    let norm_nll = -(cand_lps[truth_idx] - lse);
    let raw_nll = -cand_lps[truth_idx];
    Ok((best_i == truth_idx, norm_nll, raw_nll))
}

/// Evaluate multi-token teacher-forced mean NLL of `target_ids` following `prefix_ids`.
fn score_span_nll(
    session: &mut MiniSession,
    prefix_ids: &[u32],
    target_ids: &[u32],
    image_rows: Option<&[f32]>,
) -> Result<f32> {
    ensure!(!target_ids.is_empty() && target_ids.len() <= 60);
    let mut full = Vec::with_capacity(prefix_ids.len() + target_ids.len());
    full.extend_from_slice(prefix_ids);
    full.extend_from_slice(target_ids);
    // We need logits at positions `prefix_len - 1 .. prefix_len + target_len - 1`
    let tail_n = target_ids.len() + 1;
    session.reset();
    let lg = match image_rows {
        Some(rows) => session.append_with_image_rows(&full, rows, Rows::Tail(tail_n))?,
        None => session.append(&full, Rows::Tail(tail_n))?,
    };
    let vocab = lg.vocab;
    let mut nll_sum = 0.0f64;
    for (k, &tid) in target_ids.iter().enumerate() {
        let row = &lg.values[k * vocab..(k + 1) * vocab];
        let lsm = log_softmax(row);
        nll_sum += -(lsm[tid as usize] as f64);
    }
    Ok((nll_sum / target_ids.len() as f64) as f32)
}

fn verify_single_token_candidates(
    model: &MiniModel,
    prefix: &str,
    candidates: &[&str],
) -> Result<Vec<u32>> {
    let p_ids = encode_str(model, prefix)?;
    let mut out = Vec::with_capacity(candidates.len());
    for &c in candidates {
        let joined = encode_str(model, &format!("{prefix}{c}"))?;
        ensure!(
            joined.starts_with(&p_ids),
            "BPE boundary mismatch for prefix={prefix:?} cand={c:?}"
        );
        let tail = &joined[p_ids.len()..];
        ensure!(
            tail.len() == 1,
            "candidate {c:?} after {prefix:?} is {} tokens ({tail:?}), expected 1",
            tail.len()
        );
        out.push(tail[0]);
    }
    Ok(out)
}

#[derive(Default)]
struct S1Accum {
    n: usize,
    att_col_ok: usize,
    att_shp_ok: usize,
    unatt_col_ok: usize,
    unatt_shp_ok: usize,
    att_nll_sum: f64,
    unatt_nll_sum: f64,
    swap_att_col_ok: usize,
    swap_att_shp_ok: usize,
    swap_n: usize,
    bytes_sum: usize,
    cos_sum: f64,
    cos_n: usize,
}

#[derive(Default)]
struct S2Accum {
    n: usize,
    lr_ok: usize,
    quad_ok: usize,
    cap_nll_true: f64,
    cap_nll_swap: f64,
    bytes_sum: usize,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(
        arg(&args, "--pile")
            .unwrap_or_else(|| "/home/liora/.local/share/triblespace/custody/self.pile".into()),
    );
    let model_col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let body_col_str = arg(&args, "--body-collection").unwrap_or_else(|| {
        "blake3:7e4125dea3f76494d05dc3df7b99a8c060a1ed6bf46967272984059e585a6a80".into()
    });
    let root_hex =
        arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let n_s1: usize = arg(&args, "--n-scenes")
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let max_s2: usize = arg(&args, "--n-real")
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let focused = args.iter().any(|s| s == "--focused");
    let suite4_only = args.iter().any(|s| s == "--suite4");
    let suite4d_only = args.iter().any(|s| s == "--suite4d");
    let suite4e_only = args.iter().any(|s| s == "--suite4e");
    let suite4f_only = args.iter().any(|s| s == "--suite4f");
    let skip_s123 = suite4_only || suite4d_only || suite4e_only || suite4f_only;

    let dev = CudaDevice::default();
    let t0 = Instant::now();
    println!("=== ZERO-SAMPLING COMPRESSED VISUAL MEMORY STUDY ON FROZEN INKLING 2 MINI (11038dc0) ===");
    println!("  Strict non-sampling: 0 generated tokens | Production GPU NVFP4 codec (1,296 B/tok)");
    std::io::stdout().flush().ok();

    // 1. Read real unmodified KIND_GAZE desk frames from self.pile (read-only).
    let store = read_model_pile_snapshot_read_only(&pile_path)?;
    let body_handle = parse_collection_handle(&body_col_str)?;
    let opened = open_model_collection(&store, body_handle)?;
    let snap = snapshot_model_collection_for(&store, opened)?;
    let facts = snap.facts();

    let mut frame_cache: HashMap<Id, (usize, usize, usize, Arc<Vec<u8>>, String)> = HashMap::new();
    let mut decode_cap = |cap_id: Id| -> Option<(usize, usize, usize, Arc<Vec<u8>>, String)> {
        if let Some(hit) = frame_cache.get(&cap_id) {
            return Some(hit.clone());
        }
        let fh = find!(
            (h: Inline<Handle<RawBytes>>),
            pattern!(facts, [{ cap_id @ body_capture::frame: ?h }])
        )
        .next()?
        .0;
        let raw: Bytes = store.get::<Bytes, RawBytes>(fh).ok()?;
        let raw_len = raw.len();
        let img = image::load_from_memory(raw.as_ref()).ok()?.to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let rgb = Arc::new(img.into_raw());
        let note = find!(
            (nh: Inline<Handle<UTF8String>>),
            pattern!(facts, [{ cap_id @ body_capture::note: ?nh }])
        )
        .next()
        .and_then(|(nh,)| store.get::<View<str>, UTF8String>(nh).ok())
        .map(|v| v.to_string())
        .unwrap_or_default();
        let entry = (raw_len, w, h, rgb, note);
        frame_cache.insert(cap_id, entry.clone());
        Some(entry)
    };

    let mut gaze_rows: Vec<(Id, Id, f64, f64)> = find!(
        (g: Id, aim: Id, u: f64, v: f64),
        pattern!(facts, [{
            ?g @ metadata::tag: &KIND_GAZE,
            body_gaze::aimed_in: ?aim,
            body_gaze::u: ?u,
            body_gaze::v: ?v,
        }])
    )
    .collect();
    gaze_rows.sort_by_key(|r| format!("{:x}", r.0));

    let mut real_photos: Vec<RealPhoto> = Vec::new();
    let mut seen_aims = std::collections::HashSet::new();
    for (g_id, aim_id, u, v) in &gaze_rows {
        if !seen_aims.insert(*aim_id) {
            continue;
        }
        let Some((jpeg_bytes, w, h, rgb, note)) = decode_cap(*aim_id) else {
            continue;
        };
        let Some((obj_key, phrase)) = normalize_desk_object(&note) else {
            continue;
        };
        real_photos.push(RealPhoto {
            gaze_hex: format!("{:x}", g_id)[..8].to_string(),
            obj_key,
            phrase,
            jpeg_bytes,
            w,
            h,
            rgb_full: rgb,
            u: *u as f32,
            v: *v as f32,
        });
    }
    ensure!(
        real_photos.len() >= 6,
        "expected >= 6 real KIND_GAZE photos in self.pile, got {}",
        real_photos.len()
    );
    real_photos.truncate(max_s2);
    let mean_jpeg_kib = real_photos.iter().map(|p| p.jpeg_bytes as f64).sum::<f64>()
        / (real_photos.len() as f64 * 1024.0);
    println!(
        "LOADED_REAL_PHOTOS n={} mean_jpeg_kib={:.1} elapsed_s={:.2}",
        real_photos.len(),
        mean_jpeg_kib,
        t0.elapsed().as_secs_f64()
    );
    drop(snap);
    drop(store);

    // 2. Open frozen Inkling 2 Mini.
    let model_col = parse_collection_handle(&model_col_str)?;
    let root = Id::from_hex(&root_hex).context("parse root id")?;
    let t_open = Instant::now();
    let model = Arc::new(MiniModel::open(&pile_path, model_col, root)?);
    let h_dim = model.config().hidden_size;
    let geom: Geometry = model.vision_geometry()?;
    println!(
        "MODEL_OPENED ms={:.1} hidden={} img_tok_id={}",
        t_open.elapsed().as_secs_f64() * 1000.0,
        h_dim,
        model.image_token_id()
    );

    let prompts = PromptParts::new(&model)?;
    // Verify exact single-token BPE boundaries for all forced-choice candidate sets!
    let col_prefix = "The color is";
    let col_cands = [" red", " blue", " green", " yellow"];
    let col_tids = verify_single_token_candidates(&model, col_prefix, &col_cands)?;
    let shp_prefix = "The shape is a";
    let shp_cands = [" circle", " square", " triangle", " cross"];
    let shp_tids = verify_single_token_candidates(&model, shp_prefix, &shp_cands)?;
    let lr_prefix = "It is on the";
    let lr_cands = [" left", " right"];
    let lr_tids = verify_single_token_candidates(&model, lr_prefix, &lr_cands)?;
    let ud_prefix = "It is in the";
    let ud_cands = [" top", " bottom"];
    let ud_tids = verify_single_token_candidates(&model, ud_prefix, &ud_cands)?;
    println!(
        "BPE_VERIFIED col={:?} shp={:?} lr={:?} ud={:?}",
        col_tids, shp_tids, lr_tids, ud_tids
    );
    std::io::stdout().flush().ok();

    let mut session = MiniSession::new(Arc::clone(&model));

    // ========================================================================
    // SUITE 1: Controlled 4-Quadrant Subjective Visual Memory (640x400 -> 160 tok)
    // ========================================================================
    let mut rng = Rng::new(2026_1213_1103);
    let real_bgs: Vec<(usize, usize, Arc<Vec<u8>>)> = real_photos
        .iter()
        .map(|p| (p.w, p.h, Arc::clone(&p.rgb_full)))
        .collect();
    let scenes = build_controlled_scenes(&mut rng, &real_bgs, n_s1);

    // Precompute projected visual features and Mini decoder global attention profiles
    struct S1Precomp {
        gh: usize,
        gw: usize,
        feats: Vec<f32>, // [N, H]
        attn_all: Vec<f32>,
        attn_l11: Vec<f32>,
        attn_p0: Vec<f32>,
        attn_maxh: Vec<f32>,
        sal_dev: Vec<f32>,
    }

    let mut visit_quad_hits: BTreeMap<(usize, usize), (f64, f64, usize)> = BTreeMap::new();
    let mut s1_pre: Vec<S1Precomp> = Vec::with_capacity(scenes.len());

    let t_s1_prep = Instant::now();
    for sc in &scenes {
        let raster = Raster {
            width: S1_W,
            height: S1_H,
            pixels: Pixels::Rgb8(&sc.rgb),
        };
        let itok = preprocess(geom, raster).map_err(|e| anyhow::anyhow!("preprocess s1: {e}"))?;
        let (gh, gw) = itok.grid;
        let n_tok = itok.tokens();
        let mut proj = model.project_images(&[itok])?;
        let feat = proj.pop().unwrap();
        let focus_prompt = format!(
            "Focus closely on the colored shape in the {} corner of the image.",
            QUAD_NAMES[sc.att_q]
        );
        let (ids, img_rng, q_rng) = prompts.build_with_image(&model, n_tok, &focus_prompt, None)?;
        let visits = session.probe_image_attention(&ids, &feat.values, img_rng, q_rng)?;

        let mut mean_all = vec![0.0f32; n_tok];
        let mut mean_l11 = vec![0.0f32; n_tok];
        let mut mean_p0 = vec![0.0f32; n_tok];
        let mut maxh_all = vec![0.0f32; n_tok];
        let mut n_l11 = 0usize;
        let mut n_p0 = 0usize;

        let target_obj = sc.objs[sc.att_q];
        let tok_x = target_obj.cx / (S1_W as f32 / gw as f32);
        let tok_y = target_obj.cy / (S1_H as f32 / gh as f32);
        let q_x_lo = if (sc.att_q & 1) == 0 { 0 } else { gw / 2 };
        let q_x_hi = if (sc.att_q & 1) == 0 { gw / 2 } else { gw };
        let q_y_lo = if (sc.att_q >> 1) == 0 { 0 } else { gh / 2 };
        let q_y_hi = if (sc.att_q >> 1) == 0 { gh / 2 } else { gh };

        for (layer, pass, mm, mx) in &visits {
            let mut ord: Vec<usize> = (0..n_tok).collect();
            ord.sort_by(|&a, &b| mm[b].total_cmp(&mm[a]));
            let mut in_q = 0usize;
            let mut near_obj = 0usize;
            for &idx in ord.iter().take(16) {
                let r = idx / gw;
                let c = idx % gw;
                if r >= q_y_lo && r < q_y_hi && c >= q_x_lo && c < q_x_hi {
                    in_q += 1;
                }
                if ((c as f32 + 0.5) - tok_x).abs() <= 2.0 && ((r as f32 + 0.5) - tok_y).abs() <= 2.0
                {
                    near_obj += 1;
                }
            }
            let e = visit_quad_hits.entry((*layer, *pass)).or_insert((0.0, 0.0, 0));
            e.0 += in_q as f64 / 16.0;
            e.1 += near_obj as f64 / 16.0;
            e.2 += 1;

            for k in 0..n_tok {
                mean_all[k] += mm[k];
                maxh_all[k] += mx[k];
                if *layer == 11 && (*pass == 0 || *pass == 1) {
                    mean_l11[k] += mm[k];
                }
                if *pass == 0 && *layer <= 17 {
                    mean_p0[k] += mm[k];
                }
            }
            if *layer == 11 && (*pass == 0 || *pass == 1) {
                n_l11 += 1;
            }
            if *pass == 0 && *layer <= 17 {
                n_p0 += 1;
            }
        }
        let n_vis = visits.len() as f32;
        for k in 0..n_tok {
            mean_all[k] /= n_vis;
            maxh_all[k] /= n_vis;
            if n_l11 > 0 {
                mean_l11[k] /= n_l11 as f32;
            }
            if n_p0 > 0 {
                mean_p0[k] /= n_p0 as f32;
            }
        }
        let sal_dev = salient_dev_scores(&feat.values, n_tok, h_dim);
        s1_pre.push(S1Precomp {
            gh,
            gw,
            feats: feat.values,
            attn_all: mean_all,
            attn_l11: mean_l11,
            attn_p0: mean_p0,
            attn_maxh: maxh_all,
            sal_dev,
        });
    }

    println!(
        "\n=== SUITE 1: MINI DECODER ATTENTION LOCALIZATION ON ATTENDED QUADRANT (n={} scenes, 160 tok, prep={:.1}s) ===",
        scenes.len(),
        t_s1_prep.elapsed().as_secs_f64()
    );
    println!("  (Chance top-16 in attended quadrant = 25.0%; chance within +-2 tok of object center ~ 10.0%)");
    for ((layer, pass), (qsum, osum, cnt)) in &visit_quad_hits {
        println!(
            "  Visit L{:02} p{} | top16_in_att_quad={:5.1}% | top16_on_object={:5.1}%",
            layer,
            pass,
            100.0 * qsum / *cnt as f64,
            100.0 * osum / *cnt as f64
        );
    }
    std::io::stdout().flush().ok();

    // Define all compression arms to benchmark on Suite 1
    #[derive(Clone, Copy)]
    enum ArmKind {
        Full,
        FullNvfp4,
        Blind,
        SpatialPool(usize, bool),
        ToMe(usize, bool),
        SalientDev(usize, bool),
        AttnAll(usize, bool),
        AttnL11(usize, bool),
        AttnP0(usize, bool),
        AttnMaxH(usize, bool),
        Hybrid(usize, bool),
        HybridL11(usize, usize, bool), // (gist_k, attn_k, fp4)
    }

    let s1_arms: Vec<(&'static str, ArmKind)> = if skip_s123 {
        vec![]
    } else if focused {
        vec![
            ("Full_160_NVFP4", ArmKind::FullNvfp4),
            ("Blind_0_placeholder", ArmKind::Blind),
            ("SpatialPool_16_NVFP4", ArmKind::SpatialPool(16, true)),
            ("SpatialPool_4_NVFP4", ArmKind::SpatialPool(4, true)),
            ("AttnL11_16_NVFP4", ArmKind::AttnL11(16, true)),
            ("AttnL11_8_NVFP4", ArmKind::AttnL11(8, true)),
            ("AttnL11_4_NVFP4", ArmKind::AttnL11(4, true)),
            ("AttnAll_4_NVFP4", ArmKind::AttnAll(4, true)),
            ("HybridL11_4g4a_NVFP4", ArmKind::HybridL11(4, 4, true)),
            ("HybridL11_4g12a_NVFP4", ArmKind::HybridL11(4, 12, true)),
            ("HybridL11_16g4a_NVFP4", ArmKind::HybridL11(16, 4, true)),
        ]
    } else {
        vec![
            ("Full_160_f32", ArmKind::Full),
            ("Full_160_NVFP4", ArmKind::FullNvfp4),
            ("Blind_0_placeholder", ArmKind::Blind),
            ("SpatialPool_64_f32", ArmKind::SpatialPool(64, false)),
            ("SpatialPool_32_f32", ArmKind::SpatialPool(32, false)),
            ("SpatialPool_32_NVFP4", ArmKind::SpatialPool(32, true)),
            ("SpatialPool_16_f32", ArmKind::SpatialPool(16, false)),
            ("SpatialPool_16_NVFP4", ArmKind::SpatialPool(16, true)),
            ("SpatialPool_8_f32", ArmKind::SpatialPool(8, false)),
            ("SpatialPool_4_f32", ArmKind::SpatialPool(4, false)),
            ("ToMe_64_f32", ArmKind::ToMe(64, false)),
            ("ToMe_32_f32", ArmKind::ToMe(32, false)),
            ("ToMe_32_NVFP4", ArmKind::ToMe(32, true)),
            ("ToMe_16_f32", ArmKind::ToMe(16, false)),
            ("ToMe_16_NVFP4", ArmKind::ToMe(16, true)),
            ("ToMe_8_f32", ArmKind::ToMe(8, false)),
            ("ToMe_4_f32", ArmKind::ToMe(4, false)),
            ("SalientDev_32_f32", ArmKind::SalientDev(32, false)),
            ("SalientDev_16_f32", ArmKind::SalientDev(16, false)),
            ("SalientDev_8_f32", ArmKind::SalientDev(8, false)),
            ("AttnPick_All_64_f32", ArmKind::AttnAll(64, false)),
            ("AttnPick_All_32_f32", ArmKind::AttnAll(32, false)),
            ("AttnPick_All_32_NVFP4", ArmKind::AttnAll(32, true)),
            ("AttnPick_All_16_f32", ArmKind::AttnAll(16, false)),
            ("AttnPick_All_16_NVFP4", ArmKind::AttnAll(16, true)),
            ("AttnPick_All_8_f32", ArmKind::AttnAll(8, false)),
            ("AttnPick_All_8_NVFP4", ArmKind::AttnAll(8, true)),
            ("AttnPick_All_4_f32", ArmKind::AttnAll(4, false)),
            ("AttnPick_P0_16_f32", ArmKind::AttnP0(16, false)),
            ("AttnPick_P0_8_f32", ArmKind::AttnP0(8, false)),
            ("AttnPick_MaxH_16_f32", ArmKind::AttnMaxH(16, false)),
            ("Hybrid_32_f32", ArmKind::Hybrid(32, false)),
            ("Hybrid_32_NVFP4", ArmKind::Hybrid(32, true)),
            ("Hybrid_16_f32", ArmKind::Hybrid(16, false)),
            ("Hybrid_16_NVFP4", ArmKind::Hybrid(16, true)),
            ("Hybrid_8_f32", ArmKind::Hybrid(8, false)),
            ("Hybrid_8_NVFP4", ArmKind::Hybrid(8, true)),
        ]
    };

    let build_arm_rows = |kind: ArmKind, p: &S1Precomp| -> (Option<Vec<f32>>, usize, usize, Option<f32>) {
        let n_full = p.gh * p.gw;
        let quantize_if = |rows: Vec<f32>, k: usize, do_fp4: bool| -> (Option<Vec<f32>>, usize, usize, Option<f32>) {
            if do_fp4 {
                let (dq, bytes, cos) = nvfp4_roundtrip_rows(&rows, k, h_dim, &dev);
                (Some(dq), k, bytes, Some(cos))
            } else {
                // BF16 storage equivalent for uncompressed tokens
                (Some(rows), k, k * h_dim * 2, None)
            }
        };
        match kind {
            ArmKind::Full => (Some(p.feats.clone()), n_full, n_full * h_dim * 2, None),
            ArmKind::FullNvfp4 => quantize_if(p.feats.clone(), n_full, true),
            ArmKind::Blind => (None, 0, 56, None),
            ArmKind::SpatialPool(k, fp4) => {
                let (th, tw) = spatial_grid_for_k(k, p.gh, p.gw);
                let r = spatial_pool(&p.feats, p.gh, p.gw, h_dim, th, tw);
                quantize_if(r, th * tw, fp4)
            }
            ArmKind::ToMe(k, fp4) => {
                let r = tome_merge(&p.feats, n_full, h_dim, k);
                quantize_if(r, k.min(n_full), fp4)
            }
            ArmKind::SalientDev(k, fp4) => {
                let (r, idx) = select_top_k_raster(&p.feats, &p.sal_dev, h_dim, k);
                quantize_if(r, idx.len(), fp4)
            }
            ArmKind::AttnAll(k, fp4) => {
                let (r, idx) = select_top_k_raster(&p.feats, &p.attn_all, h_dim, k);
                quantize_if(r, idx.len(), fp4)
            }
            ArmKind::AttnL11(k, fp4) => {
                let (r, idx) = select_top_k_raster(&p.feats, &p.attn_l11, h_dim, k);
                quantize_if(r, idx.len(), fp4)
            }
            ArmKind::AttnP0(k, fp4) => {
                let (r, idx) = select_top_k_raster(&p.feats, &p.attn_p0, h_dim, k);
                quantize_if(r, idx.len(), fp4)
            }
            ArmKind::AttnMaxH(k, fp4) => {
                let (r, idx) = select_top_k_raster(&p.feats, &p.attn_maxh, h_dim, k);
                quantize_if(r, idx.len(), fp4)
            }
            ArmKind::Hybrid(k, fp4) => {
                let r = hybrid_gist_and_attn(&p.feats, &p.attn_all, p.gh, p.gw, h_dim, k);
                let k_out = r.len() / h_dim;
                quantize_if(r, k_out, fp4)
            }
            ArmKind::HybridL11(kg, ka, fp4) => {
                let (th, tw) = spatial_grid_for_k(kg, p.gh, p.gw);
                let mut r = spatial_pool(&p.feats, p.gh, p.gw, h_dim, th, tw);
                let (det, _) = select_top_k_raster(&p.feats, &p.attn_l11, h_dim, ka);
                r.extend_from_slice(&det);
                let k_out = r.len() / h_dim;
                quantize_if(r, k_out, fp4)
            }
        }
    };

    println!("\n=== SUITE 1: FRESH-WAKE RECALL TABLE (Attended vs Unattended Quadrant, 4-way chance=25.0%) ===");
    println!(
        "{:<22} | {:>4} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>6} | {:>6} | {:>8}",
        "Arm", "Tok", "KiB", "AttCol", "AttShp", "UnaCol", "UnaShp", "AttNLL", "UnaNLL", "SwapAtt"
    );
    println!("{}", "-".repeat(108));
    std::io::stdout().flush().ok();

    for &(name, kind) in &s1_arms {
        let mut acc = S1Accum::default();
        // Prebuild all scene representations for this arm so contrastive swap uses another scene's exact compressed memory
        let mut arm_rows: Vec<(Option<Vec<f32>>, usize)> = Vec::with_capacity(scenes.len());
        for p in &s1_pre {
            let (rows, k_tok, bytes, cos) = build_arm_rows(kind, p);
            acc.bytes_sum += bytes;
            if let Some(c) = cos {
                acc.cos_sum += c as f64;
                acc.cos_n += 1;
            }
            arm_rows.push((rows, k_tok));
        }

        let do_swap = matches!(
            kind,
            ArmKind::Full
                | ArmKind::FullNvfp4
                | ArmKind::SpatialPool(16, _)
                | ArmKind::ToMe(16, false)
                | ArmKind::AttnAll(16, _)
                | ArmKind::AttnL11(4, true)
                | ArmKind::Hybrid(16, true)
                | ArmKind::HybridL11(16, 4, true)
        );

        for (i, sc) in scenes.iter().enumerate() {
            let (ref rows_opt, k_tok) = arm_rows[i];
            let eval_quad = |session: &mut MiniSession,
                             q_idx: usize,
                             r_opt: Option<&[f32]>,
                             kt: usize|
             -> Result<(bool, bool, f32)> {
                let q_col = format!(
                    "Look at the {} corner of this image. What color is the shape there? Choose one: red, blue, green, or yellow.",
                    QUAD_NAMES[q_idx]
                );
                let q_shp = format!(
                    "Look at the {} corner of this image. What shape is there? Choose one: circle, square, triangle, or cross.",
                    QUAD_NAMES[q_idx]
                );
                let (ids_c, ids_s) = if r_opt.is_some() {
                    (
                        prompts.build_with_image(&model, kt, &q_col, Some(col_prefix))?.0,
                        prompts.build_with_image(&model, kt, &q_shp, Some(shp_prefix))?.0,
                    )
                } else {
                    (
                        prompts.build_blind(&model, &q_col, col_prefix)?,
                        prompts.build_blind(&model, &q_shp, shp_prefix)?,
                    )
                };
                let (ok_c, nll_c, _) =
                    score_forced_choice(session, &ids_c, r_opt, &col_tids, sc.objs[q_idx].color)?;
                let (ok_s, nll_s, _) =
                    score_forced_choice(session, &ids_s, r_opt, &shp_tids, sc.objs[q_idx].shape)?;
                Ok((ok_c, ok_s, 0.5 * (nll_c + nll_s)))
            };

            let (ac, as_, anll) = eval_quad(&mut session, sc.att_q, rows_opt.as_deref(), k_tok)?;
            let (uc, us_, unll) = eval_quad(&mut session, sc.unatt_q, rows_opt.as_deref(), k_tok)?;
            acc.n += 1;
            if ac {
                acc.att_col_ok += 1;
            }
            if as_ {
                acc.att_shp_ok += 1;
            }
            if uc {
                acc.unatt_col_ok += 1;
            }
            if us_ {
                acc.unatt_shp_ok += 1;
            }
            acc.att_nll_sum += anll as f64;
            acc.unatt_nll_sum += unll as f64;

            if do_swap {
                let j = (i + 1) % scenes.len();
                let (ref sw_rows, sw_k) = arm_rows[j];
                let (sc_ok, ss_ok, _) =
                    eval_quad(&mut session, sc.att_q, sw_rows.as_deref(), sw_k)?;
                acc.swap_n += 1;
                if sc_ok {
                    acc.swap_att_col_ok += 1;
                }
                if ss_ok {
                    acc.swap_att_shp_ok += 1;
                }
            }
        }

        let k_disp = arm_rows[0].1;
        let kib = acc.bytes_sum as f64 / (acc.n as f64 * 1024.0);
        let swap_str = if acc.swap_n > 0 {
            format!(
                "{:4.1}%",
                50.0 * (acc.swap_att_col_ok + acc.swap_att_shp_ok) as f64 / acc.swap_n as f64
            )
        } else {
            "   -".into()
        };
        let cos_note = if acc.cos_n > 0 {
            format!(" (fp4_cos={:.4})", acc.cos_sum / acc.cos_n as f64)
        } else {
            String::new()
        };
        println!(
            "{:<22} | {:>4} | {:>6.1}K | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.3} | {:>6.3} | {:>8}{}",
            name,
            k_disp,
            kib,
            100.0 * acc.att_col_ok as f64 / acc.n as f64,
            100.0 * acc.att_shp_ok as f64 / acc.n as f64,
            100.0 * acc.unatt_col_ok as f64 / acc.n as f64,
            100.0 * acc.unatt_shp_ok as f64 / acc.n as f64,
            acc.att_nll_sum / acc.n as f64,
            acc.unatt_nll_sum / acc.n as f64,
            swap_str,
            cos_note
        );
        std::io::stdout().flush().ok();
    }

    // ========================================================================
    // SUITE 2: Real Unmodified KIND_GAZE Room Photographs (1280x720 -> 640x360 = 144 tok)
    // ========================================================================
    const S2_W: usize = 640;
    const S2_H: usize = 360;
    let mut s2_pre: Vec<S1Precomp> = Vec::with_capacity(real_photos.len());
    let mut s2_visit_hits: BTreeMap<(usize, usize), (f64, usize)> = BTreeMap::new();

    for rp in &real_photos {
        let rgb = resize_rgb(&rp.rgb_full, rp.w, rp.h, S2_W, S2_H);
        let raster = Raster {
            width: S2_W,
            height: S2_H,
            pixels: Pixels::Rgb8(&rgb),
        };
        let itok = preprocess(geom, raster).map_err(|e| anyhow::anyhow!("preprocess s2: {e}"))?;
        let (gh, gw) = itok.grid;
        let n_tok = itok.tokens();
        let mut proj = model.project_images(&[itok])?;
        let feat = proj.pop().unwrap();

        let focus_prompt = format!(
            "Look closely at the {} in this room photograph.",
            rp.phrase
        );
        let (ids, img_rng, q_rng) = prompts.build_with_image(&model, n_tok, &focus_prompt, None)?;
        let visits = session.probe_image_attention(&ids, &feat.values, img_rng, q_rng)?;

        let tok_x = (rp.u / rp.w as f32) * gw as f32;
        let tok_y = (rp.v / rp.h as f32) * gh as f32;
        let mut mean_all = vec![0.0f32; n_tok];
        let mut mean_l11 = vec![0.0f32; n_tok];
        let mut mean_p0 = vec![0.0f32; n_tok];
        let mut maxh_all = vec![0.0f32; n_tok];
        let mut n_l11 = 0usize;
        let mut n_p0 = 0usize;

        for (layer, pass, mm, mx) in &visits {
            let mut ord: Vec<usize> = (0..n_tok).collect();
            ord.sort_by(|&a, &b| mm[b].total_cmp(&mm[a]));
            let mut near = 0usize;
            for &idx in ord.iter().take(16) {
                let r = idx / gw;
                let c = idx % gw;
                if ((c as f32 + 0.5) - tok_x).abs() <= 2.5
                    && ((r as f32 + 0.5) - tok_y).abs() <= 2.5
                {
                    near += 1;
                }
            }
            let e = s2_visit_hits.entry((*layer, *pass)).or_insert((0.0, 0));
            e.0 += near as f64 / 16.0;
            e.1 += 1;

            for k in 0..n_tok {
                mean_all[k] += mm[k];
                maxh_all[k] += mx[k];
                if *layer == 11 && (*pass == 0 || *pass == 1) {
                    mean_l11[k] += mm[k];
                }
                if *pass == 0 && *layer <= 17 {
                    mean_p0[k] += mm[k];
                }
            }
            if *layer == 11 && (*pass == 0 || *pass == 1) {
                n_l11 += 1;
            }
            if *pass == 0 && *layer <= 17 {
                n_p0 += 1;
            }
        }
        let n_vis = visits.len() as f32;
        for k in 0..n_tok {
            mean_all[k] /= n_vis;
            maxh_all[k] /= n_vis;
            if n_l11 > 0 {
                mean_l11[k] /= n_l11 as f32;
            }
            if n_p0 > 0 {
                mean_p0[k] /= n_p0 as f32;
            }
        }
        let sal_dev = salient_dev_scores(&feat.values, n_tok, h_dim);
        s2_pre.push(S1Precomp {
            gh,
            gw,
            feats: feat.values,
            attn_all: mean_all,
            attn_l11: mean_l11,
            attn_p0: mean_p0,
            attn_maxh: maxh_all,
            sal_dev,
        });
    }

    println!(
        "\n=== SUITE 2: REAL UNMODIFIED REACHY ROOM PHOTOS (n={}, 144 tok, mean JPEG={:.1} KiB) ===",
        real_photos.len(),
        mean_jpeg_kib
    );
    for ((layer, pass), (osum, cnt)) in &s2_visit_hits {
        println!(
            "  Real-Desk Visit L{:02} p{} | top16_within_2.5tok_of_gt_uv={:5.1}%",
            layer,
            pass,
            100.0 * osum / *cnt as f64
        );
    }

    let s2_arms: Vec<(&'static str, ArmKind)> = if suite4d_only || suite4e_only || suite4f_only {
        vec![]
    } else if suite4_only {
        vec![
            ("Full_144_NVFP4", ArmKind::FullNvfp4),
            ("AttnAll_4_NVFP4", ArmKind::AttnAll(4, true)),
            ("HybridAll_4g4a_NVFP4", ArmKind::Hybrid(8, true)),
            ("HybridAll_4g12a_NVFP4", ArmKind::Hybrid(16, true)),
        ]
    } else if focused {
        vec![
            ("Full_144_NVFP4", ArmKind::FullNvfp4),
            ("Blind_0_placeholder", ArmKind::Blind),
            ("SpatialPool_16_NVFP4", ArmKind::SpatialPool(16, true)),
            ("SpatialPool_4_NVFP4", ArmKind::SpatialPool(4, true)),
            ("AttnL11_16_NVFP4", ArmKind::AttnL11(16, true)),
            ("AttnL11_8_NVFP4", ArmKind::AttnL11(8, true)),
            ("AttnL11_4_NVFP4", ArmKind::AttnL11(4, true)),
            ("HybridL11_4g4a_NVFP4", ArmKind::HybridL11(4, 4, true)),
            ("HybridL11_4g12a_NVFP4", ArmKind::HybridL11(4, 12, true)),
            ("HybridL11_16g4a_NVFP4", ArmKind::HybridL11(16, 4, true)),
        ]
    } else {
        vec![
            ("Full_144_f32", ArmKind::Full),
            ("Full_144_NVFP4", ArmKind::FullNvfp4),
            ("Blind_0_placeholder", ArmKind::Blind),
            ("SpatialPool_32_NVFP4", ArmKind::SpatialPool(32, true)),
            ("SpatialPool_16_NVFP4", ArmKind::SpatialPool(16, true)),
            ("ToMe_32_NVFP4", ArmKind::ToMe(32, true)),
            ("ToMe_16_NVFP4", ArmKind::ToMe(16, true)),
            ("SalientDev_16_f32", ArmKind::SalientDev(16, false)),
            ("AttnPick_All_32_NVFP4", ArmKind::AttnAll(32, true)),
            ("AttnPick_All_16_f32", ArmKind::AttnAll(16, false)),
            ("AttnPick_All_16_NVFP4", ArmKind::AttnAll(16, true)),
            ("AttnPick_All_8_NVFP4", ArmKind::AttnAll(8, true)),
            ("Hybrid_32_NVFP4", ArmKind::Hybrid(32, true)),
            ("Hybrid_16_NVFP4", ArmKind::Hybrid(16, true)),
            ("Hybrid_8_NVFP4", ArmKind::Hybrid(8, true)),
        ]
    };

    println!(
        "\n{:<22} | {:>4} | {:>7} | {:>8} | {:>7} | {:>7} | {:>7} | {:>9}",
        "Arm", "Tok", "KiB", "vs_JPEG", "LR_Acc", "Qd_Acc", "CapNLL", "SwapMarg"
    );
    println!("{}", "-".repeat(92));
    std::io::stdout().flush().ok();

    for &(name, kind) in &s2_arms {
        let mut acc = S2Accum::default();
        let mut arm_rows: Vec<(Option<Vec<f32>>, usize)> = Vec::with_capacity(real_photos.len());
        for p in &s2_pre {
            let (rows, k_tok, bytes, _) = build_arm_rows(kind, p);
            acc.bytes_sum += bytes;
            arm_rows.push((rows, k_tok));
        }

        for (i, rp) in real_photos.iter().enumerate() {
            let (ref rows_opt, k_tok) = arm_rows[i];
            let truth_lr = if rp.u < (rp.w as f32 * 0.5) { 0 } else { 1 };
            let truth_ud = if rp.v < (rp.h as f32 * 0.5) { 0 } else { 1 };

            let q_lr = format!(
                "In this room photo, is the {} on the left side or the right side? Answer with one word: left or right.",
                rp.phrase
            );
            let q_ud = format!(
                "In this room photo, is the {} in the top half or the bottom half? Answer with one word: top or bottom.",
                rp.phrase
            );
            let q_cap = "Briefly describe the main object visible in this room photo.";
            let cap_prefix = "The photo shows the";
            let cap_target = format!(" {} on the {} {}.", rp.phrase, if truth_lr == 0 { "left" } else { "right" }, if truth_ud == 0 { "upper side" } else { "lower side" });
            let cap_p_ids = encode_str(&model, cap_prefix)?;
            let cap_j_ids = encode_str(&model, &format!("{cap_prefix}{cap_target}"))?;
            let cap_t_ids = &cap_j_ids[cap_p_ids.len()..];

            let (ids_lr, ids_ud, ids_cap) = if rows_opt.is_some() {
                (
                    prompts.build_with_image(&model, k_tok, &q_lr, Some(lr_prefix))?.0,
                    prompts.build_with_image(&model, k_tok, &q_ud, Some(ud_prefix))?.0,
                    prompts.build_with_image(&model, k_tok, q_cap, Some(cap_prefix))?.0,
                )
            } else {
                (
                    prompts.build_blind(&model, &q_lr, lr_prefix)?,
                    prompts.build_blind(&model, &q_ud, ud_prefix)?,
                    prompts.build_blind(&model, q_cap, cap_prefix)?,
                )
            };

            let (ok_lr, _, _) =
                score_forced_choice(&mut session, &ids_lr, rows_opt.as_deref(), &lr_tids, truth_lr)?;
            let (ok_ud, _, _) =
                score_forced_choice(&mut session, &ids_ud, rows_opt.as_deref(), &ud_tids, truth_ud)?;
            let nll_true = score_span_nll(&mut session, &ids_cap, cap_t_ids, rows_opt.as_deref())?;

            // Contrastive swap against a different real room photo (different object if available)
            let sw_idx = (1..real_photos.len())
                .map(|off| (i + off) % real_photos.len())
                .find(|&j| real_photos[j].obj_key != rp.obj_key)
                .unwrap_or((i + 1) % real_photos.len());
            let (ref sw_rows, sw_k) = arm_rows[sw_idx];
            let ids_cap_sw = if sw_rows.is_some() {
                prompts.build_with_image(&model, sw_k, q_cap, Some(cap_prefix))?.0
            } else {
                prompts.build_blind(&model, q_cap, cap_prefix)?
            };
            let nll_swap = score_span_nll(&mut session, &ids_cap_sw, cap_t_ids, sw_rows.as_deref())?;

            acc.n += 1;
            if ok_lr {
                acc.lr_ok += 1;
            }
            if ok_lr && ok_ud {
                acc.quad_ok += 1;
            }
            acc.cap_nll_true += nll_true as f64;
            acc.cap_nll_swap += nll_swap as f64;
        }

        let k_disp = arm_rows[0].1;
        let kib = acc.bytes_sum as f64 / (acc.n as f64 * 1024.0);
        let ratio = kib / mean_jpeg_kib;
        let nll_t = acc.cap_nll_true / acc.n as f64;
        let nll_s = acc.cap_nll_swap / acc.n as f64;
        println!(
            "{:<22} | {:>4} | {:>6.1}K | {:>6.2}x  | {:>6.1}% | {:>6.1}% | {:>7.3} | {:>+8.3}",
            name,
            k_disp,
            kib,
            ratio,
            100.0 * acc.lr_ok as f64 / acc.n as f64,
            100.0 * acc.quad_ok as f64 / acc.n as f64,
            nll_t,
            nll_s - nll_t
        );
        std::io::stdout().flush().ok();
    }

    // ========================================================================
    // SUITE 3: Astra's Same-Image Two-Recollections + Irrelevant-Memory Zero-Token Gate (322f0b9b)
    // ========================================================================
    const UNRELATED_NOTES: [&str; 6] = [
        "Journal note: Finished the Cargo lockfile cleanup and verified all unit tests pass on main.",
        "Journal note: Reviewed the ML-DSA-44 commit signature format and checked the migration order.",
        "Journal note: Updated the shared calendar entry for Thursday afternoon and closed the reminder.",
        "Journal note: Read Rilke's Spanische Taenzerin during a quiet evening pause before checking the ledger.",
        "Journal note: Reconciled the pending inbox receipt after the host restart without losing any messages.",
        "Journal note: Verified that the nightly disk baseline recovered forty gigabytes after removing old targets.",
    ];

    let compute_auroc = |pos: &[f64], neg: &[f64]| -> f64 {
        if pos.is_empty() || neg.is_empty() {
            return 0.5;
        }
        let mut wins = 0.0f64;
        for &p in pos {
            for &n in neg {
                if p > n {
                    wins += 1.0;
                } else if (p - n).abs() < 1e-12 {
                    wins += 0.5;
                }
            }
        }
        wins / (pos.len() as f64 * neg.len() as f64)
    };

    let mut s3_jacc_sum = 0.0f64;
    let mut s3_sa_on_a = 0usize;
    let mut s3_sa_on_b = 0usize;
    let mut s3_sb_on_a = 0usize;
    let mut s3_sb_on_b = 0usize;
    let mut s3_pos_all: Vec<f64> = Vec::new();
    let mut s3_neg_all: Vec<f64> = Vec::new();
    let mut s3_pos_by_vis: BTreeMap<(usize, usize), Vec<f64>> = BTreeMap::new();
    let mut s3_neg_by_vis: BTreeMap<(usize, usize), Vec<f64>> = BTreeMap::new();
    let mut s3_pos_maxh: Vec<f64> = Vec::new();
    let mut s3_neg_maxh: Vec<f64> = Vec::new();

    if !skip_s123 {
    for (i, sc) in scenes.iter().enumerate() {
        let p = &s1_pre[i];
        let n_tok = p.gh * p.gw;
        let rec_a = format!(
            "Journal note: I looked at the colored shape in the {} corner of the room.",
            QUAD_NAMES[sc.att_q]
        );
        let rec_b = format!(
            "Journal note: I looked at the colored shape in the {} corner of the room.",
            QUAD_NAMES[sc.unatt_q]
        );
        let rec_c = UNRELATED_NOTES[i % UNRELATED_NOTES.len()];

        let run_rec = |text: &str| -> Result<(Vec<f32>, f64, f64, Vec<(usize, usize, f64)>)> {
            let (ids, img_rng, q_rng) = prompts.build_with_image(&model, n_tok, text, None)?;
            let visits = session.probe_image_attention(&ids, &p.feats, img_rng, q_rng)?;
            let mut mean_l11 = vec![0.0f32; n_tok];
            let mut n_l11 = 0usize;
            let mut all_sum = 0.0f64;
            let mut maxh_sum = 0.0f64;
            let mut per_v = Vec::with_capacity(visits.len());
            for (layer, pass, mm, mx) in &visits {
                let s_mm: f64 = mm.iter().map(|&x| x as f64).sum();
                let s_mx: f64 = mx.iter().map(|&x| x as f64).sum();
                per_v.push((*layer, *pass, s_mm));
                all_sum += s_mm;
                maxh_sum += s_mx;
                if *layer == 11 && (*pass == 0 || *pass == 1) {
                    for k in 0..n_tok {
                        mean_l11[k] += mm[k];
                    }
                    n_l11 += 1;
                }
            }
            if n_l11 > 0 {
                for v in &mut mean_l11 {
                    *v /= n_l11 as f32;
                }
            }
            Ok((
                mean_l11,
                all_sum / visits.len() as f64,
                maxh_sum / visits.len() as f64,
                per_v,
            ))
        };

        let (scores_a, sum_a, maxh_a, pv_a) = run_rec(&rec_a)?;
        let (scores_b, sum_b, maxh_b, pv_b) = run_rec(&rec_b)?;
        let (_scores_c, sum_c, maxh_c, pv_c) = run_rec(rec_c)?;

        s3_pos_all.push(sum_a);
        s3_pos_all.push(sum_b);
        s3_neg_all.push(sum_c);
        s3_pos_maxh.push(maxh_a);
        s3_pos_maxh.push(maxh_b);
        s3_neg_maxh.push(maxh_c);
        for (l, pa, v) in pv_a {
            s3_pos_by_vis.entry((l, pa)).or_default().push(v);
        }
        for (l, pa, v) in pv_b {
            s3_pos_by_vis.entry((l, pa)).or_default().push(v);
        }
        for (l, pa, v) in pv_c {
            s3_neg_by_vis.entry((l, pa)).or_default().push(v);
        }

        // Test K=4 L11 NVFP4 (5.06 KiB!) on Rec_A vs Rec_B from the exact same image!
        let (rows_a, idx_a) = select_top_k_raster(&p.feats, &scores_a, h_dim, 4);
        let (rows_b, idx_b) = select_top_k_raster(&p.feats, &scores_b, h_dim, 4);
        let set_a: std::collections::HashSet<usize> = idx_a.iter().copied().collect();
        let set_b: std::collections::HashSet<usize> = idx_b.iter().copied().collect();
        let inter = set_a.intersection(&set_b).count() as f64;
        let uni = set_a.union(&set_b).count().max(1) as f64;
        s3_jacc_sum += inter / uni;

        let (dq_a, _, _) = nvfp4_roundtrip_rows(&rows_a, idx_a.len(), h_dim, &dev);
        let (dq_b, _, _) = nvfp4_roundtrip_rows(&rows_b, idx_b.len(), h_dim, &dev);

        let eval_col = |session: &mut MiniSession, q_idx: usize, r: &[f32], kt: usize| -> Result<bool> {
            let q_col = format!(
                "Look at the {} corner of this image. What color is the shape there? Choose one: red, blue, green, or yellow.",
                QUAD_NAMES[q_idx]
            );
            let (ids_c, _, _) = prompts.build_with_image(&model, kt, &q_col, Some(col_prefix))?;
            let (ok, _, _) = score_forced_choice(session, &ids_c, Some(r), &col_tids, sc.objs[q_idx].color)?;
            Ok(ok)
        };
        if eval_col(&mut session, sc.att_q, &dq_a, idx_a.len())? {
            s3_sa_on_a += 1;
        }
        if eval_col(&mut session, sc.unatt_q, &dq_a, idx_a.len())? {
            s3_sa_on_b += 1;
        }
        if eval_col(&mut session, sc.att_q, &dq_b, idx_b.len())? {
            s3_sb_on_a += 1;
        }
        if eval_col(&mut session, sc.unatt_q, &dq_b, idx_b.len())? {
            s3_sb_on_b += 1;
        }
    }

    let n3 = scenes.len() as f64;
    let mean_pos_all = s3_pos_all.iter().sum::<f64>() / s3_pos_all.len() as f64;
    let mean_neg_all = s3_neg_all.iter().sum::<f64>() / s3_neg_all.len() as f64;
    let mean_pos_maxh = s3_pos_maxh.iter().sum::<f64>() / s3_pos_maxh.len() as f64;
    let mean_neg_maxh = s3_neg_maxh.iter().sum::<f64>() / s3_neg_maxh.len() as f64;
    println!("\n=== SUITE 3: SAME-IMAGE TWO-RECOLLECTIONS & ZERO-TOKEN RELEVANCE GATE (322f0b9b, L11 K=4 NVFP4 = 5.06 KiB) ===");
    println!(
        "  Same-image Top-4 Jaccard(Rec_A, Rec_B) = {:.3}",
        s3_jacc_sum / n3
    );
    println!(
        "  Rec_A tokens (5.06 KiB) -> ColorAcc on A = {:5.1}%, on B = {:5.1}%",
        100.0 * s3_sa_on_a as f64 / n3,
        100.0 * s3_sa_on_b as f64 / n3
    );
    println!(
        "  Rec_B tokens (5.06 KiB) -> ColorAcc on A = {:5.1}%, on B = {:5.1}%",
        100.0 * s3_sb_on_a as f64 / n3,
        100.0 * s3_sb_on_b as f64 / n3
    );
    println!(
        "  Zero-Token Relevance Gate (Visual n={} vs Unrelated n={}):",
        s3_pos_all.len(),
        s3_neg_all.len()
    );
    println!(
        "    AllGlobal mean_mass: vis={:.4} vs unrel={:.4} | AUROC={:.4}",
        mean_pos_all,
        mean_neg_all,
        compute_auroc(&s3_pos_all, &s3_neg_all)
    );
    println!(
        "    AllGlobal maxh_mass: vis={:.4} vs unrel={:.4} | AUROC={:.4}",
        mean_pos_maxh,
        mean_neg_maxh,
        compute_auroc(&s3_pos_maxh, &s3_neg_maxh)
    );
    for ((l, pa), pv) in &s3_pos_by_vis {
        let nv = &s3_neg_by_vis[&(*l, *pa)];
        let mp = pv.iter().sum::<f64>() / pv.len() as f64;
        let mn = nv.iter().sum::<f64>() / nv.len() as f64;
        println!(
            "    Visit L{:02} p{} mass:  vis={:.4} vs unrel={:.4} | AUROC={:.4}",
            l,
            pa,
            mp,
            mn,
            compute_auroc(pv, nv)
        );
    }
    } // end if !skip_s123

    // ========================================================================
    // SUITE 4D: Dissolving Multi-Image Slot-0 Sink Bias (n=24 4-image interleaved queries)
    // ========================================================================
    if suite4d_only {
        let build_multi_img_prompt = |imgs: &[(&[f32], usize, &str)],
                                      final_note: &str|
         -> Result<(Vec<u32>, Vec<std::ops::Range<usize>>, Vec<f32>, std::ops::Range<usize>)> {
            let mut ids = prompts.sys_prefix.clone();
            let mut img_ranges = Vec::with_capacity(imgs.len());
            let mut rows = Vec::new();
            for &(feats, n_tok, caption) in imgs {
                ids.push(Marker::MessageUser.id());
                ids.push(Marker::ContentImage.id());
                let st = ids.len();
                ids.extend(std::iter::repeat_n(prompts.img_id, n_tok));
                let en = ids.len();
                img_ranges.push(st..en);
                rows.extend_from_slice(feats);
                ids.push(Marker::EndMessage.id());

                ids.push(Marker::MessageUser.id());
                ids.push(Marker::ContentText.id());
                ids.extend(encode_str(&model, caption)?);
                ids.push(Marker::EndMessage.id());

                ids.push(Marker::MessageModel.id());
                ids.push(Marker::ContentText.id());
                ids.extend(encode_str(&model, "Noted.")?);
                ids.push(Marker::EndMessage.id());
            }
            ids.push(Marker::MessageUser.id());
            ids.push(Marker::ContentText.id());
            let q_st = ids.len();
            ids.extend(encode_str(&model, final_note)?);
            let q_en = ids.len();
            ids.push(Marker::EndMessage.id());
            Ok((ids, img_ranges, rows, q_st..q_en))
        };

        const ANCHORS: [&str; 4] = [
            "Desk check Alpha.",
            "Desk check Beta.",
            "Desk check Gamma.",
            "Desk check Delta.",
        ];
        const ANCHOR_NAMES: [&str; 4] = ["Alpha", "Beta", "Gamma", "Delta"];
        const NEUTRAL_NOTE: &str = "Journal note: Continuing ordinary work on the checklist.";
        const HARD_METAPHORS_4D: [&str; 6] = [
            "Journal note: I spotted a red flag in the top-left corner of the benchmark table and squared the green CI check.",
            "Journal note: The yellow warning triangle in systemd stayed quiet while the blue-green deploy circled back cleanly.",
            "Journal note: Looking at the big picture, the cross-family review framed the bottom-right corner case cleanly.",
            "Journal note: We green-lit the square-bracket parser after tracing the red test failure to a stale lockfile.",
            "Journal note: In the top-right corner of the chart, the blue curve crossed the yellow baseline right on schedule.",
            "Journal note: I drew a mental circle around the remaining tasks so the morning picture stays clear and light.",
        ];

        struct RouteMetrics {
            tot: usize,
            hits: [usize; 4],
            cnts: [usize; 4],
            conf: [[usize; 4]; 4], // [true_slot][picked_slot]
        }
        impl RouteMetrics {
            fn new() -> Self {
                Self {
                    tot: 0,
                    hits: [0; 4],
                    cnts: [0; 4],
                    conf: [[0; 4]; 4],
                }
            }
            fn record(&mut self, truth: usize, scores: &[f64; 4]) -> usize {
                let pick = (0..4)
                    .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                    .unwrap();
                self.tot += 1;
                self.cnts[truth] += 1;
                self.conf[truth][pick] += 1;
                if pick == truth {
                    self.hits[truth] += 1;
                }
                pick
            }
            fn print(&self, label: &str) {
                let h: usize = self.hits.iter().sum();
                println!(
                    "  {:<26} | {:>2}/{:<2} ({:5.1}%) | s0={}/{} s1={}/{} s2={}/{} s3={}/{}",
                    label,
                    h,
                    self.tot,
                    100.0 * h as f64 / self.tot.max(1) as f64,
                    self.hits[0], self.cnts[0],
                    self.hits[1], self.cnts[1],
                    self.hits[2], self.cnts[2],
                    self.hits[3], self.cnts[3],
                );
            }
            fn print_conf(&self, label: &str) {
                println!("  4x4 Confusion [true_slot x picked_slot] for {label}:");
                for r in 0..4 {
                    println!(
                        "    true s{r} -> p0={:>2} p1={:>2} p2={:>2} p3={:>2}",
                        self.conf[r][0], self.conf[r][1], self.conf[r][2], self.conf[r][3]
                    );
                }
            }
        }

        let mut rm_raw_all = RouteMetrics::new();
        let mut rm_raw_l11 = RouteMetrics::new();
        let mut rm_raw_l17 = RouteMetrics::new();
        let mut rm_raw_maxh = RouteMetrics::new();
        let mut rm_trim4 = RouteMetrics::new();
        let mut rm_top4_tok = RouteMetrics::new();
        let mut rm_delta_all = RouteMetrics::new();
        let mut rm_delta_l11 = RouteMetrics::new();
        let mut rm_ratio_all = RouteMetrics::new();
        let mut rm_ratio_l11 = RouteMetrics::new();
        let mut rm_by_visit: BTreeMap<(usize, usize), RouteMetrics> = BTreeMap::new();

        let mut neutral_slot_sum = [0.0f64; 4];
        let mut neutral_tok0_sum = [0.0f64; 4];
        let mut n_groups_done = 0usize;

        // End-to-end recall: Auto-Routed (0 oracle) vs Known-Image-Handle (exact same multi-image attention!)
        let mut e2e_k4_col = 0usize;
        let mut e2e_k4_shp = 0usize;
        let mut e2e_hyb_col = 0usize;
        let mut e2e_hyb_shp = 0usize;
        let mut known_k4_col = 0usize;
        let mut known_k4_shp = 0usize;
        let mut known_hyb_col = 0usize;
        let mut known_hyb_shp = 0usize;
        let mut e2e_tot = 0usize;

        // 4-Image relevance gate: visual (n=32) vs easy unrelated (n=8) vs hard metaphor (n=8)
        let mut gate_vis_raw = Vec::new();
        let mut gate_eas_raw = Vec::new();
        let mut gate_hrd_raw = Vec::new();
        let mut gate_vis_delta = Vec::new();
        let mut gate_eas_delta = Vec::new();
        let mut gate_hrd_delta = Vec::new();
        let mut gate_vis_dl11 = Vec::new();
        let mut gate_eas_dl11 = Vec::new();
        let mut gate_hrd_dl11 = Vec::new();

        // 2 scene quartets x 4 cyclic slot rotations x 4 target slots = 32 fully deconfounded queries
        // (each scene keeps its fixed target corner across all 4 slots; anchor labels permute independently).
        const ANCHOR_PERMS: [[usize; 4]; 8] = [
            [0, 1, 2, 3],
            [1, 3, 0, 2],
            [2, 0, 3, 1],
            [3, 2, 1, 0],
            [2, 3, 1, 0],
            [0, 2, 3, 1],
            [3, 1, 0, 2],
            [1, 0, 2, 3],
        ];
        let n_quartets = (scenes.len() / 4).min(2);
        let eval_note_4img = |session: &mut MiniSession,
                              imgs: &[(&[f32], usize, &str)],
                              note: &str|
         -> Result<(
            [f64; 4],                        // raw_all_sum
            [f64; 4],                        // raw_l11_sum
            [f64; 4],                        // raw_l17_sum
            [f64; 4],                        // raw_maxh_sum
            [f64; 4],                        // trim4_all_sum (drop first 4 tok of each img)
            [f64; 4],                        // top4_tok_sum
            Vec<Vec<f32>>,                   // per_slot_tok_scores (AllGlobal)
            Vec<(usize, usize, [f64; 4])>,   // per_visit slot sums
            [f64; 4],                        // tok0_mass per slot
        )> {
            let (ids, irngs, rows, qrng) = build_multi_img_prompt(imgs, note)?;
            let span_base = irngs[0].start;
            let span_end = irngs[3].end;
            let visits = session.probe_image_attention(&ids, &rows, span_base..span_end, qrng)?;
            let n_tok_each = irngs[0].len();
            let mut raw_all = [0.0f64; 4];
            let mut raw_l11 = [0.0f64; 4];
            let mut raw_l17 = [0.0f64; 4];
            let mut raw_maxh = [0.0f64; 4];
            let mut trim4 = [0.0f64; 4];
            let mut tok0 = [0.0f64; 4];
            let mut tok_scores = vec![vec![0.0f32; n_tok_each]; 4];
            let mut per_vis = Vec::with_capacity(visits.len());
            let mut n_l11 = 0usize;
            let mut n_l17 = 0usize;
            for (layer, pass, mm, mx) in &visits {
                let mut vs = [0.0f64; 4];
                for m in 0..4 {
                    let lo = irngs[m].start - span_base;
                    let hi = irngs[m].end - span_base;
                    let s: f64 = mm[lo..hi].iter().map(|&x| x as f64).sum();
                    let smx: f64 = mx[lo..hi].iter().map(|&x| x as f64).sum();
                    let st4: f64 = mm[lo + 4..hi].iter().map(|&x| x as f64).sum();
                    vs[m] = s;
                    raw_all[m] += s;
                    raw_maxh[m] += smx;
                    trim4[m] += st4;
                    tok0[m] += mm[lo] as f64;
                    if *layer == 11 {
                        raw_l11[m] += s;
                    }
                    if *layer == 17 {
                        raw_l17[m] += s;
                    }
                    for (k, &v) in mm[lo..hi].iter().enumerate() {
                        tok_scores[m][k] += v;
                    }
                }
                if *layer == 11 {
                    n_l11 += 1;
                }
                if *layer == 17 {
                    n_l17 += 1;
                }
                per_vis.push((*layer, *pass, vs));
            }
            let nv = visits.len() as f64;
            let mut top4_tok = [0.0f64; 4];
            for m in 0..4 {
                raw_all[m] /= nv;
                raw_maxh[m] /= nv;
                trim4[m] /= nv;
                tok0[m] /= nv;
                if n_l11 > 0 {
                    raw_l11[m] /= n_l11 as f64;
                }
                if n_l17 > 0 {
                    raw_l17[m] /= n_l17 as f64;
                }
                for v in &mut tok_scores[m] {
                    *v /= nv as f32;
                }
                let mut sorted = tok_scores[m].clone();
                sorted.sort_by(|a, b| b.total_cmp(a));
                top4_tok[m] = sorted.iter().take(4).map(|&x| x as f64).sum();
            }
            Ok((
                raw_all, raw_l11, raw_l17, raw_maxh, trim4, top4_tok, tok_scores, per_vis, tok0,
            ))
        };

        for qg in 0..n_quartets {
            let base_i = qg * 4;
            for rot in 0..4 {
                let run_idx = qg * 4 + rot;
                let aperm = ANCHOR_PERMS[run_idx % ANCHOR_PERMS.len()];
                // Rotate the same 4 scenes across slots 0..3; each scene retains its fixed target corner `sc.att_q`.
                let slot_scenes: [usize; 4] = [
                    base_i + (rot % 4),
                    base_i + ((rot + 1) % 4),
                    base_i + ((rot + 2) % 4),
                    base_i + ((rot + 3) % 4),
                ];
                let imgs: Vec<(&[f32], usize, &str)> = (0..4)
                    .map(|s| {
                        let p = &s1_pre[slot_scenes[s]];
                        (p.feats.as_slice(), p.gh * p.gw, ANCHORS[aperm[s]])
                    })
                    .collect();

                // 1. Neutral baseline attention over this 4-image transcript (cancels static position/sink bias!)
                let (base_all, base_l11, _, _, _, _, base_tok_scores, _, base_tok0) =
                    eval_note_4img(&mut session, &imgs, NEUTRAL_NOTE)?;
                n_groups_done += 1;
                for m in 0..4 {
                    neutral_slot_sum[m] += base_all[m];
                    neutral_tok0_sum[m] += base_tok0[m];
                }

                // Easy unrelated & hard metaphor negatives on the exact same 4-image transcript
                let (e_all, e_l11, _, _, _, _, _, _, _) = eval_note_4img(
                    &mut session,
                    &imgs,
                    UNRELATED_NOTES[run_idx % UNRELATED_NOTES.len()],
                )?;
                let (h_all, h_l11, _, _, _, _, _, _, _) = eval_note_4img(
                    &mut session,
                    &imgs,
                    HARD_METAPHORS_4D[run_idx % HARD_METAPHORS_4D.len()],
                )?;
                gate_eas_raw.push(e_all.iter().copied().fold(0.0f64, f64::max));
                gate_hrd_raw.push(h_all.iter().copied().fold(0.0f64, f64::max));
                gate_eas_delta.push(
                    (0..4)
                        .map(|m| e_all[m] - base_all[m])
                        .fold(f64::NEG_INFINITY, f64::max),
                );
                gate_hrd_delta.push(
                    (0..4)
                        .map(|m| h_all[m] - base_all[m])
                        .fold(f64::NEG_INFINITY, f64::max),
                );
                gate_eas_dl11.push(
                    (0..4)
                        .map(|m| e_l11[m] - base_l11[m])
                        .fold(f64::NEG_INFINITY, f64::max),
                );
                gate_hrd_dl11.push(
                    (0..4)
                        .map(|m| h_l11[m] - base_l11[m])
                        .fold(f64::NEG_INFINITY, f64::max),
                );

                for target_slot in 0..4 {
                    let sc_idx = slot_scenes[target_slot];
                    let sc = &scenes[sc_idx];
                    let note = format!(
                        "Journal note: During Desk check {}, I looked closely at the colored shape in the {} corner.",
                        ANCHOR_NAMES[aperm[target_slot]],
                        QUAD_NAMES[sc.att_q]
                    );
                    let (raw_all, raw_l11, raw_l17, raw_maxh, trim4, top4_tok, tok_scores, per_vis, _) =
                        eval_note_4img(&mut session, &imgs, &note)?;

                    let mut delta_all = [0.0f64; 4];
                    let mut delta_l11 = [0.0f64; 4];
                    let mut ratio_all = [0.0f64; 4];
                    let mut ratio_l11 = [0.0f64; 4];
                    for m in 0..4 {
                        delta_all[m] = raw_all[m] - base_all[m];
                        delta_l11[m] = raw_l11[m] - base_l11[m];
                        ratio_all[m] = raw_all[m] / base_all[m].max(1e-6);
                        ratio_l11[m] = raw_l11[m] / base_l11[m].max(1e-6);
                    }

                    rm_raw_all.record(target_slot, &raw_all);
                    rm_raw_l11.record(target_slot, &raw_l11);
                    rm_raw_l17.record(target_slot, &raw_l17);
                    rm_raw_maxh.record(target_slot, &raw_maxh);
                    rm_trim4.record(target_slot, &trim4);
                    rm_top4_tok.record(target_slot, &top4_tok);
                    let win_slot = rm_delta_all.record(target_slot, &delta_all);
                    rm_delta_l11.record(target_slot, &delta_l11);
                    rm_ratio_all.record(target_slot, &ratio_all);
                    rm_ratio_l11.record(target_slot, &ratio_l11);
                    for (l, pa, vs) in per_vis {
                        rm_by_visit
                            .entry((l, pa))
                            .or_insert_with(RouteMetrics::new)
                            .record(target_slot, &vs);
                    }

                    gate_vis_raw.push(raw_all.iter().copied().fold(0.0f64, f64::max));
                    gate_vis_delta.push(delta_all.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                    gate_vis_dl11.push(delta_l11.iter().copied().fold(f64::NEG_INFINITY, f64::max));

                    let eval_slot_recall = |session: &mut MiniSession, chosen_slot: usize| -> Result<(bool, bool, bool, bool)> {
                        let win_p = &s1_pre[slot_scenes[chosen_slot]];
                        let delta_tok: Vec<f32> = tok_scores[chosen_slot]
                            .iter()
                            .zip(&base_tok_scores[chosen_slot])
                            .map(|(&a, &b)| a - b)
                            .collect();
                        let (k4_rows, k4_idx) = select_top_k_raster(&win_p.feats, &delta_tok, h_dim, 4);
                        let (dq_k4, _, _) = nvfp4_roundtrip_rows(&k4_rows, k4_idx.len(), h_dim, &dev);
                        let hyb_rows = hybrid_gist_and_attn(&win_p.feats, &delta_tok, win_p.gh, win_p.gw, h_dim, 16);
                        let hyb_k = hyb_rows.len() / h_dim;
                        let (dq_hyb, _, _) = nvfp4_roundtrip_rows(&hyb_rows, hyb_k, h_dim, &dev);

                        let q_col = format!(
                            "Look at the {} corner of this image. What color is the shape there? Choose one: red, blue, green, or yellow.",
                            QUAD_NAMES[sc.att_q]
                        );
                        let q_shp = format!(
                            "Look at the {} corner of this image. What shape is there? Choose one: circle, square, triangle, or cross.",
                            QUAD_NAMES[sc.att_q]
                        );
                        let (ids_c4, _, _) = prompts.build_with_image(&model, k4_idx.len(), &q_col, Some(col_prefix))?;
                        let (ids_s4, _, _) = prompts.build_with_image(&model, k4_idx.len(), &q_shp, Some(shp_prefix))?;
                        let (ids_ch, _, _) = prompts.build_with_image(&model, hyb_k, &q_col, Some(col_prefix))?;
                        let (ids_sh, _, _) = prompts.build_with_image(&model, hyb_k, &q_shp, Some(shp_prefix))?;

                        let (ok_c4, _, _) = score_forced_choice(session, &ids_c4, Some(&dq_k4), &col_tids, sc.objs[sc.att_q].color)?;
                        let (ok_s4, _, _) = score_forced_choice(session, &ids_s4, Some(&dq_k4), &shp_tids, sc.objs[sc.att_q].shape)?;
                        let (ok_ch, _, _) = score_forced_choice(session, &ids_ch, Some(&dq_hyb), &col_tids, sc.objs[sc.att_q].color)?;
                        let (ok_sh, _, _) = score_forced_choice(session, &ids_sh, Some(&dq_hyb), &shp_tids, sc.objs[sc.att_q].shape)?;
                        Ok((ok_c4, ok_s4, ok_ch, ok_sh))
                    };

                    let (ok_c4, ok_s4, ok_ch, ok_sh) = eval_slot_recall(&mut session, win_slot)?;
                    let (kc4, ks4, kch, ksh) = if win_slot == target_slot {
                        (ok_c4, ok_s4, ok_ch, ok_sh)
                    } else {
                        eval_slot_recall(&mut session, target_slot)?
                    };
                    e2e_tot += 1;
                    if ok_c4 { e2e_k4_col += 1; }
                    if ok_s4 { e2e_k4_shp += 1; }
                    if ok_ch { e2e_hyb_col += 1; }
                    if ok_sh { e2e_hyb_shp += 1; }
                    if kc4 { known_k4_col += 1; }
                    if ks4 { known_k4_shp += 1; }
                    if kch { known_hyb_col += 1; }
                    if ksh { known_hyb_shp += 1; }
                }
            }
        }

        let ng = n_groups_done as f64;
        println!(
            "\n=== SUITE 4D: DECONFOUNDED 4-IMAGE ROUTING & SINK DIAGNOSIS (n={}, 2 quartets x 4 rot x 4 slots, 640 vis tok) ===",
            e2e_tot
        );
        println!(
            "  Neutral baseline slot mass: s0={:.4}, s1={:.4}, s2={:.4}, s3={:.4}",
            neutral_slot_sum[0] / ng,
            neutral_slot_sum[1] / ng,
            neutral_slot_sum[2] / ng,
            neutral_slot_sum[3] / ng
        );
        println!(
            "  Neutral token-0 mass/slot:  s0={:.5}, s1={:.5}, s2={:.5}, s3={:.5}",
            neutral_tok0_sum[0] / ng,
            neutral_tok0_sum[1] / ng,
            neutral_tok0_sum[2] / ng,
            neutral_tok0_sum[3] / ng
        );
        rm_raw_all.print("Raw AllGlobal sum");
        rm_raw_l11.print("Raw L11 sum");
        rm_raw_l17.print("Raw L17 sum");
        rm_raw_maxh.print("Raw MaxHead sum");
        rm_trim4.print("ZeroPass drop-first-4-tok");
        rm_top4_tok.print("ZeroPass top4-tok sum");
        rm_delta_all.print("Delta AllGlobal (note-base)");
        rm_delta_l11.print("Delta L11       (note-base)");
        rm_ratio_all.print("Ratio AllGlobal (note/base)");
        rm_ratio_l11.print("Ratio L11       (note/base)");
        rm_raw_all.print_conf("Raw AllGlobal");
        rm_delta_all.print_conf("Delta AllGlobal");
        rm_ratio_all.print_conf("Ratio AllGlobal");
        for ((l, pa), rm) in &rm_by_visit {
            rm.print(&format!("Raw Visit L{:02} p{}", l, pa));
        }
        println!(
            "  Auto-Routed (Delta-All, 0 oracle) K=4  (5.06 KiB NVFP4): Color={}/{} ({:.1}%), Shape={}/{} ({:.1}%)",
            e2e_k4_col, e2e_tot, 100.0 * e2e_k4_col as f64 / e2e_tot as f64,
            e2e_k4_shp, e2e_tot, 100.0 * e2e_k4_shp as f64 / e2e_tot as f64
        );
        println!(
            "  Known-Handle (same multi-img attn) K=4 (5.06 KiB NVFP4): Color={}/{} ({:.1}%), Shape={}/{} ({:.1}%)",
            known_k4_col, e2e_tot, 100.0 * known_k4_col as f64 / e2e_tot as f64,
            known_k4_shp, e2e_tot, 100.0 * known_k4_shp as f64 / e2e_tot as f64
        );
        println!(
            "  Auto-Routed (Delta-All, 0 oracle) Hyb16(20.2 KiB NVFP4): Color={}/{} ({:.1}%), Shape={}/{} ({:.1}%)",
            e2e_hyb_col, e2e_tot, 100.0 * e2e_hyb_col as f64 / e2e_tot as f64,
            e2e_hyb_shp, e2e_tot, 100.0 * e2e_hyb_shp as f64 / e2e_tot as f64
        );
        println!(
            "  Known-Handle (same multi-img attn)Hyb16(20.2 KiB NVFP4): Color={}/{} ({:.1}%), Shape={}/{} ({:.1}%)",
            known_hyb_col, e2e_tot, 100.0 * known_hyb_col as f64 / e2e_tot as f64,
            known_hyb_shp, e2e_tot, 100.0 * known_hyb_shp as f64 / e2e_tot as f64
        );
        println!(
            "  4-Image Gate AUROC (vis n={} vs easy n={} / hard_metaphor n={}):",
            gate_vis_raw.len(), gate_eas_raw.len(), gate_hrd_raw.len()
        );
        println!(
            "    max_slot Raw   AllGlobal: AUROC(Eas)={:.4} | AUROC(Hrd)={:.4}",
            compute_auroc(&gate_vis_raw, &gate_eas_raw),
            compute_auroc(&gate_vis_raw, &gate_hrd_raw)
        );
        println!(
            "    max_slot Delta AllGlobal: AUROC(Eas)={:.4} | AUROC(Hrd)={:.4}",
            compute_auroc(&gate_vis_delta, &gate_eas_delta),
            compute_auroc(&gate_vis_delta, &gate_hrd_delta)
        );
        println!(
            "    max_slot Delta L11:       AUROC(Eas)={:.4} | AUROC(Hrd)={:.4}",
            compute_auroc(&gate_vis_dl11, &gate_eas_dl11),
            compute_auroc(&gate_vis_dl11, &gate_hrd_dl11)
        );
        std::io::stdout().flush().ok();
    }

    // ========================================================================
    // SUITE 4: Multi-Image Interleaved Transcript Routing + Hard-Negative Metaphor Gate
    // ========================================================================
    if suite4_only {
        // Helper: build a 4-image interleaved conversation ending in a verbal memory text.
        // Returns `(ids, img_ranges[4], concat_image_rows, query_range)`.
        let build_multi_img_prompt = |imgs: &[(&[f32], usize, &str)],
                                      final_note: &str|
         -> Result<(Vec<u32>, Vec<std::ops::Range<usize>>, Vec<f32>, std::ops::Range<usize>)> {
            let mut ids = prompts.sys_prefix.clone();
            let mut img_ranges = Vec::with_capacity(imgs.len());
            let mut rows = Vec::new();
            for &(feats, n_tok, caption) in imgs {
                ids.push(Marker::MessageUser.id());
                ids.push(Marker::ContentImage.id());
                let st = ids.len();
                ids.extend(std::iter::repeat_n(prompts.img_id, n_tok));
                let en = ids.len();
                img_ranges.push(st..en);
                rows.extend_from_slice(feats);
                ids.push(Marker::EndMessage.id());

                ids.push(Marker::MessageUser.id());
                ids.push(Marker::ContentText.id());
                ids.extend(encode_str(&model, caption)?);
                ids.push(Marker::EndMessage.id());

                ids.push(Marker::MessageModel.id());
                ids.push(Marker::ContentText.id());
                ids.extend(encode_str(&model, "Noted.")?);
                ids.push(Marker::EndMessage.id());
            }
            ids.push(Marker::MessageUser.id());
            ids.push(Marker::ContentText.id());
            let q_st = ids.len();
            ids.extend(encode_str(&model, final_note)?);
            let q_en = ids.len();
            ids.push(Marker::EndMessage.id());
            Ok((ids, img_ranges, rows, q_st..q_en))
        };

        // --- Part 4A-1: 4 Real Unmodified Desk Photos Interleaved (576 visual tokens!) ---
        // Pick 4 distinct object types from real_photos so every transcript has 4 unique real objects.
        let mut distinct_real: Vec<usize> = Vec::new();
        let mut seen_keys = std::collections::HashSet::new();
        for (idx, rp) in real_photos.iter().enumerate() {
            if seen_keys.insert(rp.obj_key) {
                distinct_real.push(idx);
            }
        }
        if distinct_real.len() >= 4 {
            let mut n_4a1 = 0usize;
            let mut slot_hits_all = [0usize; 4];
            let mut slot_tot = [0usize; 4];
            let mut vis_hits_4a1: BTreeMap<(usize, usize), usize> = BTreeMap::new();
            let mut true_mass_sum = 0.0f64;
            let mut dist_mass_sum = 0.0f64;
            let mut pos_max_img_mass: Vec<f64> = Vec::new();
            let mut neg_max_img_mass: Vec<f64> = Vec::new();
            let mut pos_l11_max: Vec<f64> = Vec::new();
            let mut neg_l11_max: Vec<f64> = Vec::new();

            // 4 cyclic rotations of the 4 distinct real photos x 4 target slots = 16 balanced queries
            let quad_ids = [distinct_real[0], distinct_real[1], distinct_real[2], distinct_real[3]];
            for rot in 0..4 {
                let order = [
                    quad_ids[rot % 4],
                    quad_ids[(rot + 1) % 4],
                    quad_ids[(rot + 2) % 4],
                    quad_ids[(rot + 3) % 4],
                ];
                let imgs: Vec<(&[f32], usize, &str)> = order
                    .iter()
                    .enumerate()
                    .map(|(s, &ri)| {
                        let p = &s2_pre[ri];
                        let cap = match s {
                            0 => "Room capture 1.",
                            1 => "Room capture 2.",
                            2 => "Room capture 3.",
                            _ => "Room capture 4.",
                        };
                        (p.feats.as_slice(), p.gh * p.gw, cap)
                    })
                    .collect();

                for target_slot in 0..4 {
                    let rp = &real_photos[order[target_slot]];
                    let note = format!(
                        "Journal note: Looking back at the {}, I remembered how it sat in the room.",
                        rp.phrase
                    );
                    let (ids, irngs, rows, qrng) = build_multi_img_prompt(&imgs, &note)?;
                    let span_base = irngs[0].start;
                    let span_end = irngs[3].end;
                    let visits = session.probe_image_attention(&ids, &rows, span_base..span_end, qrng)?;

                    let mut all_slot_mass = [0.0f64; 4];
                    let mut l11_slot_mass = [0.0f64; 4];
                    let mut n_l11 = 0usize;
                    for (layer, pass, mm, _) in &visits {
                        let mut v_mass = [0.0f64; 4];
                        for m in 0..4 {
                            let lo = irngs[m].start - span_base;
                            let hi = irngs[m].end - span_base;
                            let s: f64 = mm[lo..hi].iter().map(|&x| x as f64).sum();
                            v_mass[m] = s;
                            all_slot_mass[m] += s;
                            if *layer == 11 && (*pass == 0 || *pass == 1) {
                                l11_slot_mass[m] += s;
                            }
                        }
                        if *layer == 11 && (*pass == 0 || *pass == 1) {
                            n_l11 += 1;
                        }
                        let best_v = (0..4)
                            .max_by(|&a, &b| v_mass[a].total_cmp(&v_mass[b]))
                            .unwrap();
                        if best_v == target_slot {
                            *vis_hits_4a1.entry((*layer, *pass)).or_insert(0) += 1;
                        }
                    }
                    let nv = visits.len() as f64;
                    for m in 0..4 {
                        all_slot_mass[m] /= nv;
                        if n_l11 > 0 {
                            l11_slot_mass[m] /= n_l11 as f64;
                        }
                    }
                    let best = (0..4)
                        .max_by(|&a, &b| all_slot_mass[a].total_cmp(&all_slot_mass[b]))
                        .unwrap();
                    n_4a1 += 1;
                    slot_tot[target_slot] += 1;
                    if best == target_slot {
                        slot_hits_all[target_slot] += 1;
                    }
                    true_mass_sum += all_slot_mass[target_slot];
                    for m in 0..4 {
                        if m != target_slot {
                            dist_mass_sum += all_slot_mass[m] / 3.0;
                        }
                    }
                    pos_max_img_mass.push(all_slot_mass.iter().copied().fold(0.0f64, f64::max));
                    pos_l11_max.push(l11_slot_mass.iter().copied().fold(0.0f64, f64::max));
                }

                // Unrelated memory on the EXACT same 4-image transcript!
                let unrel = UNRELATED_NOTES[rot % UNRELATED_NOTES.len()];
                let (ids, irngs, rows, qrng) = build_multi_img_prompt(&imgs, unrel)?;
                let span_base = irngs[0].start;
                let span_end = irngs[3].end;
                let visits = session.probe_image_attention(&ids, &rows, span_base..span_end, qrng)?;
                let mut all_slot_mass = [0.0f64; 4];
                let mut l11_slot_mass = [0.0f64; 4];
                let mut n_l11 = 0usize;
                for (layer, pass, mm, _) in &visits {
                    for m in 0..4 {
                        let lo = irngs[m].start - span_base;
                        let hi = irngs[m].end - span_base;
                        let s: f64 = mm[lo..hi].iter().map(|&x| x as f64).sum();
                        all_slot_mass[m] += s;
                        if *layer == 11 && (*pass == 0 || *pass == 1) {
                            l11_slot_mass[m] += s;
                        }
                    }
                    if *layer == 11 && (*pass == 0 || *pass == 1) {
                        n_l11 += 1;
                    }
                }
                let nv = visits.len() as f64;
                for m in 0..4 {
                    all_slot_mass[m] /= nv;
                    if n_l11 > 0 {
                        l11_slot_mass[m] /= n_l11 as f64;
                    }
                }
                neg_max_img_mass.push(all_slot_mass.iter().copied().fold(0.0f64, f64::max));
                neg_l11_max.push(l11_slot_mass.iter().copied().fold(0.0f64, f64::max));
            }

            let tot_hit: usize = slot_hits_all.iter().sum();
            println!(
                "\n=== SUITE 4A-1: 4-IMAGE INTERLEAVED REAL DESK TRANSCRIPT ROUTING (n={}, 576 vis tok, chance=25.0%) ===",
                n_4a1
            );
            println!(
                "  AllGlobal Top-1 Image Routing: {}/{} ({:.1}%) | by slot [oldest..newest]: s0={}/{}, s1={}/{}, s2={}/{}, s3={}/{}",
                tot_hit,
                n_4a1,
                100.0 * tot_hit as f64 / n_4a1 as f64,
                slot_hits_all[0], slot_tot[0],
                slot_hits_all[1], slot_tot[1],
                slot_hits_all[2], slot_tot[2],
                slot_hits_all[3], slot_tot[3],
            );
            println!(
                "  Mean slot mass: true_img={:.4} vs distractor_img={:.4} (ratio {:.2}x)",
                true_mass_sum / n_4a1 as f64,
                dist_mass_sum / n_4a1 as f64,
                (true_mass_sum / dist_mass_sum.max(1e-9))
            );
            println!(
                "  4-Image Zero-Token Gate (max_slot_mass, vis n={} vs unrel n={}): AllGlobal AUROC={:.4}, L11_p01 AUROC={:.4}",
                pos_max_img_mass.len(),
                neg_max_img_mass.len(),
                compute_auroc(&pos_max_img_mass, &neg_max_img_mass),
                compute_auroc(&pos_l11_max, &neg_l11_max)
            );
            for ((l, pa), hits) in &vis_hits_4a1 {
                println!(
                    "    Visit L{:02} p{} Top-1 Routing: {}/{} ({:5.1}%)",
                    l,
                    pa,
                    hits,
                    n_4a1,
                    100.0 * *hits as f64 / n_4a1 as f64
                );
            }
            std::io::stdout().flush().ok();
        }

        // --- Part 4A-2: 4-Image Controlled Scenes End-to-End Auto-Routed K=4 NVFP4 (5.06 KiB!) ---
        let mut n_4a2 = 0usize;
        let mut route_ok_4a2 = 0usize;
        let mut e2e_col_ok = 0usize;
        let mut e2e_shp_ok = 0usize;
        let mut slot_ok_4a2 = [0usize; 4];
        let mut slot_cnt_4a2 = [0usize; 4];
        const ANCHORS: [&str; 4] = ["Desk check Alpha.", "Desk check Beta.", "Desk check Gamma.", "Desk check Delta."];
        const ANCHOR_NAMES: [&str; 4] = ["Alpha", "Beta", "Gamma", "Delta"];
        let n_groups = (scenes.len() / 4).min(4); // 4 groups x 4 target slots = 16 end-to-end tests
        for g in 0..n_groups {
            let base_i = g * 4;
            let imgs: Vec<(&[f32], usize, &str)> = (0..4)
                .map(|s| {
                    let p = &s1_pre[base_i + s];
                    (p.feats.as_slice(), p.gh * p.gw, ANCHORS[s])
                })
                .collect();
            for target_slot in 0..4 {
                let sc = &scenes[base_i + target_slot];
                let note = format!(
                    "Journal note: During Desk check {}, I looked closely at the colored shape in the {} corner.",
                    ANCHOR_NAMES[target_slot],
                    QUAD_NAMES[sc.att_q]
                );
                let (ids, irngs, rows, qrng) = build_multi_img_prompt(&imgs, &note)?;
                let span_base = irngs[0].start;
                let span_end = irngs[3].end;
                let visits = session.probe_image_attention(&ids, &rows, span_base..span_end, qrng)?;
                let n_tok_each = s1_pre[base_i].gh * s1_pre[base_i].gw;
                let mut slot_scores = vec![vec![0.0f32; n_tok_each]; 4];
                let mut slot_sums = [0.0f64; 4];
                for (_, _, mm, _) in &visits {
                    for m in 0..4 {
                        let lo = irngs[m].start - span_base;
                        let hi = irngs[m].end - span_base;
                        for (k, &val) in mm[lo..hi].iter().enumerate() {
                            slot_scores[m][k] += val;
                            slot_sums[m] += val as f64;
                        }
                    }
                }
                let picked_slot = (0..4)
                    .max_by(|&a, &b| slot_sums[a].total_cmp(&slot_sums[b]))
                    .unwrap();
                n_4a2 += 1;
                slot_cnt_4a2[target_slot] += 1;
                if picked_slot == target_slot {
                    route_ok_4a2 += 1;
                    slot_ok_4a2[target_slot] += 1;
                }
                // Extract top-4 NVFP4 (5.06 KiB) from the AUTO-ROUTED winning image (zero oracle!)
                let win_p = &s1_pre[base_i + picked_slot];
                let (top_rows, top_idx) =
                    select_top_k_raster(&win_p.feats, &slot_scores[picked_slot], h_dim, 4);
                let (dq, _, _) = nvfp4_roundtrip_rows(&top_rows, top_idx.len(), h_dim, &dev);
                let q_col = format!(
                    "Look at the {} corner of this image. What color is the shape there? Choose one: red, blue, green, or yellow.",
                    QUAD_NAMES[sc.att_q]
                );
                let q_shp = format!(
                    "Look at the {} corner of this image. What shape is there? Choose one: circle, square, triangle, or cross.",
                    QUAD_NAMES[sc.att_q]
                );
                let (ids_c, _, _) = prompts.build_with_image(&model, top_idx.len(), &q_col, Some(col_prefix))?;
                let (ids_s, _, _) = prompts.build_with_image(&model, top_idx.len(), &q_shp, Some(shp_prefix))?;
                let (ok_c, _, _) = score_forced_choice(&mut session, &ids_c, Some(&dq), &col_tids, sc.objs[sc.att_q].color)?;
                let (ok_s, _, _) = score_forced_choice(&mut session, &ids_s, Some(&dq), &shp_tids, sc.objs[sc.att_q].shape)?;
                if ok_c {
                    e2e_col_ok += 1;
                }
                if ok_s {
                    e2e_shp_ok += 1;
                }
            }
        }
        println!(
            "\n=== SUITE 4A-2: 4-IMAGE CONTROLLED END-TO-END AUTO-ROUTED 5.06 KiB NVFP4 RECALL (n={}, 640 vis tok) ===",
            n_4a2
        );
        println!(
            "  Top-1 Image Routing: {}/{} ({:.1}%) [s0={}/{}, s1={}/{}, s2={}/{}, s3={}/{}]",
            route_ok_4a2, n_4a2, 100.0 * route_ok_4a2 as f64 / n_4a2 as f64,
            slot_ok_4a2[0], slot_cnt_4a2[0],
            slot_ok_4a2[1], slot_cnt_4a2[1],
            slot_ok_4a2[2], slot_cnt_4a2[2],
            slot_ok_4a2[3], slot_cnt_4a2[3],
        );
        println!(
            "  End-to-End Auto-Routed K=4 NVFP4 (5.06 KiB, ZERO oracle image index): ColorAcc={}/{} ({:.1}%), ShapeAcc={}/{} ({:.1}%)",
            e2e_col_ok, n_4a2, 100.0 * e2e_col_ok as f64 / n_4a2 as f64,
            e2e_shp_ok, n_4a2, 100.0 * e2e_shp_ok as f64 / n_4a2 as f64,
        );
        std::io::stdout().flush().ok();

        // --- Part 4B: Hard-Negative Metaphorical Visual-Word Relevance Gate ---
        const HARD_METAPHORS: [&str; 6] = [
            "Journal note: I spotted a red flag in the top-left corner of the benchmark table and squared the green CI check.",
            "Journal note: The yellow warning triangle in systemd stayed quiet while the blue-green deploy circled back cleanly.",
            "Journal note: Looking at the big picture, the cross-family review framed the bottom-right corner case cleanly.",
            "Journal note: We green-lit the square-bracket parser after tracing the red test failure to a stale lockfile.",
            "Journal note: In the top-right corner of the chart, the blue curve crossed the yellow baseline right on schedule.",
            "Journal note: I drew a mental circle around the remaining tasks so the morning picture stays clear and light.",
        ];
        #[derive(Default)]
        struct GateStats {
            all_sum: Vec<f64>,
            l11_sum: Vec<f64>,
            all_top4: Vec<f64>,
            l11_top4: Vec<f64>,
            all_conc: Vec<f64>,
            l11_conc: Vec<f64>,
        }
        let mut gs_vis = GateStats::default();
        let mut gs_easy = GateStats::default();
        let mut gs_hard = GateStats::default();

        let score_gate_note = |session: &mut MiniSession, p: &S1Precomp, text: &str, out: &mut GateStats| -> Result<()> {
            let n_tok = p.gh * p.gw;
            let (ids, img_rng, q_rng) = prompts.build_with_image(&model, n_tok, text, None)?;
            let visits = session.probe_image_attention(&ids, &p.feats, img_rng, q_rng)?;
            let mut mean_all = vec![0.0f64; n_tok];
            let mut mean_l11 = vec![0.0f64; n_tok];
            let mut n_l11 = 0usize;
            for (layer, pass, mm, _) in &visits {
                for k in 0..n_tok {
                    mean_all[k] += mm[k] as f64;
                    if *layer == 11 && (*pass == 0 || *pass == 1) {
                        mean_l11[k] += mm[k] as f64;
                    }
                }
                if *layer == 11 && (*pass == 0 || *pass == 1) {
                    n_l11 += 1;
                }
            }
            let nv = visits.len() as f64;
            for k in 0..n_tok {
                mean_all[k] /= nv;
                if n_l11 > 0 {
                    mean_l11[k] /= n_l11 as f64;
                }
            }
            let top4_of = |v: &[f64]| -> (f64, f64, f64) {
                let sum: f64 = v.iter().sum();
                let mut s = v.to_vec();
                s.sort_by(|a, b| b.total_cmp(a));
                let t4: f64 = s.iter().take(4).sum();
                (sum, t4, t4 / sum.max(1e-9))
            };
            let (asum, at4, aconc) = top4_of(&mean_all);
            let (lsum, lt4, lconc) = top4_of(&mean_l11);
            out.all_sum.push(asum);
            out.l11_sum.push(lsum);
            out.all_top4.push(at4);
            out.l11_top4.push(lt4);
            out.all_conc.push(aconc);
            out.l11_conc.push(lconc);
            Ok(())
        };

        for (i, sc) in scenes.iter().enumerate() {
            let p = &s1_pre[i];
            let rec_v = format!(
                "Journal note: I looked at the colored shape in the {} corner of the room.",
                QUAD_NAMES[sc.att_q]
            );
            score_gate_note(&mut session, p, &rec_v, &mut gs_vis)?;
            score_gate_note(&mut session, p, UNRELATED_NOTES[i % UNRELATED_NOTES.len()], &mut gs_easy)?;
            score_gate_note(&mut session, p, HARD_METAPHORS[i % HARD_METAPHORS.len()], &mut gs_hard)?;
        }

        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        println!(
            "\n=== SUITE 4B: HARD-NEGATIVE METAPHORICAL VISUAL-WORD RELEVANCE GATE (vis n={}, easy n={}, hard_metaphor n={}) ===",
            gs_vis.all_sum.len(),
            gs_easy.all_sum.len(),
            gs_hard.all_sum.len()
        );
        println!(
            "  {:<22} | {:>7} | {:>7} | {:>7} | {:>10} | {:>10}",
            "Signal", "VisMean", "EasMean", "HrdMean", "AUROC(Eas)", "AUROC(Hrd)"
        );
        println!("  {}", "-".repeat(76));
        for (label, vp, ep, hp) in [
            ("AllGlobal total_mass", &gs_vis.all_sum, &gs_easy.all_sum, &gs_hard.all_sum),
            ("L11_p01   total_mass", &gs_vis.l11_sum, &gs_easy.l11_sum, &gs_hard.l11_sum),
            ("AllGlobal top4_mass", &gs_vis.all_top4, &gs_easy.all_top4, &gs_hard.all_top4),
            ("L11_p01   top4_mass", &gs_vis.l11_top4, &gs_easy.l11_top4, &gs_hard.l11_top4),
            ("AllGlobal top4/sum", &gs_vis.all_conc, &gs_easy.all_conc, &gs_hard.all_conc),
            ("L11_p01   top4/sum", &gs_vis.l11_conc, &gs_easy.l11_conc, &gs_hard.l11_conc),
        ] {
            println!(
                "  {:<22} | {:>7.4} | {:>7.4} | {:>7.4} | {:>10.4} | {:>10.4}",
                label,
                mean(vp),
                mean(ep),
                mean(hp),
                compute_auroc(vp, ep),
                compute_auroc(vp, hp)
            );
        }
        std::io::stdout().flush().ok();
    }

    // ========================================================================
    // SUITE 4E: Held-Out Fixed-Handle Per-Token Ranking Ablation + 2x2 Anchor-Unconfounded 4-Image Gate (Astra c5410e2b)
    // ========================================================================
    if suite4e_only {
        let build_multi_img_prompt = |imgs: &[(&[f32], usize, &str)],
                                      final_note: &str|
         -> Result<(Vec<u32>, Vec<std::ops::Range<usize>>, Vec<f32>, std::ops::Range<usize>)> {
            let mut ids = prompts.sys_prefix.clone();
            let mut img_ranges = Vec::with_capacity(imgs.len());
            let mut rows = Vec::new();
            for &(feats, n_tok, caption) in imgs {
                ids.push(Marker::MessageUser.id());
                ids.push(Marker::ContentImage.id());
                let st = ids.len();
                ids.extend(std::iter::repeat_n(prompts.img_id, n_tok));
                let en = ids.len();
                img_ranges.push(st..en);
                rows.extend_from_slice(feats);
                ids.push(Marker::EndMessage.id());

                ids.push(Marker::MessageUser.id());
                ids.push(Marker::ContentText.id());
                ids.extend(encode_str(&model, caption)?);
                ids.push(Marker::EndMessage.id());

                ids.push(Marker::MessageModel.id());
                ids.push(Marker::ContentText.id());
                ids.extend(encode_str(&model, "Noted.")?);
                ids.push(Marker::EndMessage.id());
            }
            ids.push(Marker::MessageUser.id());
            ids.push(Marker::ContentText.id());
            let q_st = ids.len();
            ids.extend(encode_str(&model, final_note)?);
            let q_en = ids.len();
            ids.push(Marker::EndMessage.id());
            Ok((ids, img_ranges, rows, q_st..q_en))
        };

        const ANCHORS_E: [&str; 4] = [
            "Desk check Alpha.",
            "Desk check Beta.",
            "Desk check Gamma.",
            "Desk check Delta.",
        ];
        const ANCHOR_NAMES_E: [&str; 4] = ["Alpha", "Beta", "Gamma", "Delta"];
        const ANCHOR_PERMS_E: [[usize; 4]; 8] = [
            [0, 1, 2, 3],
            [1, 3, 0, 2],
            [2, 0, 3, 1],
            [3, 2, 1, 0],
            [2, 3, 1, 0],
            [0, 2, 3, 1],
            [3, 1, 0, 2],
            [1, 0, 2, 3],
        ];
        const NEUTRAL_E: &str = "Journal note: Continuing ordinary work on the checklist.";
        const HARD_META_BODY: [&str; 4] = [
            "I spotted a red flag in the top-left corner of the benchmark table and squared the green CI check.",
            "the yellow warning triangle in systemd stayed quiet while the blue-green deploy circled back cleanly.",
            "we green-lit the square-bracket parser after tracing the red test failure to a stale lockfile.",
            "in the top-right corner of the chart, the blue curve crossed the yellow baseline right on schedule.",
        ];

        struct MultiAttn {
            // Per-slot total masses [4]
            all_sum: [f64; 4],
            excl_p0_sum: [f64; 4], // L11 p1/p2 + L17 p1/p2
            l11_sum: [f64; 4],
            l17p1_sum: [f64; 4],
            // Per-slot per-token scores [4][n_tok]
            all_tok: Vec<Vec<f32>>,
            excl_p0_tok: Vec<Vec<f32>>,
            l17p1_tok: Vec<Vec<f32>>,
        }

        let run_multi_attn = |session: &mut MiniSession,
                              imgs: &[(&[f32], usize, &str)],
                              note: &str|
         -> Result<MultiAttn> {
            let (ids, irngs, rows, qrng) = build_multi_img_prompt(imgs, note)?;
            let span_base = irngs[0].start;
            let span_end = irngs[3].end;
            let visits = session.probe_image_attention(&ids, &rows, span_base..span_end, qrng)?;
            let n_tok = irngs[0].len();
            let mut all_sum = [0.0f64; 4];
            let mut excl_p0_sum = [0.0f64; 4];
            let mut l11_sum = [0.0f64; 4];
            let mut l17p1_sum = [0.0f64; 4];
            let mut all_tok = vec![vec![0.0f32; n_tok]; 4];
            let mut excl_p0_tok = vec![vec![0.0f32; n_tok]; 4];
            let mut l17p1_tok = vec![vec![0.0f32; n_tok]; 4];
            let mut n_ep0 = 0usize;
            let mut n_l11 = 0usize;
            for (layer, pass, mm, _) in &visits {
                let is_ep0 = (*layer == 11 || *layer == 17) && (*pass == 1 || *pass == 2);
                let is_l11 = *layer == 11;
                let is_l17p1 = *layer == 17 && *pass == 1;
                if is_ep0 { n_ep0 += 1; }
                if is_l11 { n_l11 += 1; }
                for m in 0..4 {
                    let lo = irngs[m].start - span_base;
                    let hi = irngs[m].end - span_base;
                    let s: f64 = mm[lo..hi].iter().map(|&x| x as f64).sum();
                    all_sum[m] += s;
                    if is_ep0 { excl_p0_sum[m] += s; }
                    if is_l11 { l11_sum[m] += s; }
                    if is_l17p1 { l17p1_sum[m] += s; }
                    for (k, &v) in mm[lo..hi].iter().enumerate() {
                        all_tok[m][k] += v;
                        if is_ep0 { excl_p0_tok[m][k] += v; }
                        if is_l17p1 { l17p1_tok[m][k] += v; }
                    }
                }
            }
            let nv = visits.len() as f64;
            for m in 0..4 {
                all_sum[m] /= nv;
                if n_ep0 > 0 { excl_p0_sum[m] /= n_ep0 as f64; }
                if n_l11 > 0 { l11_sum[m] /= n_l11 as f64; }
                for k in 0..n_tok {
                    all_tok[m][k] /= nv as f32;
                    if n_ep0 > 0 { excl_p0_tok[m][k] /= n_ep0 as f32; }
                }
            }
            Ok(MultiAttn {
                all_sum,
                excl_p0_sum,
                l11_sum,
                l17p1_sum,
                all_tok,
                excl_p0_tok,
                l17p1_tok,
            })
        };

        // Strictly HELD-OUT scenes 16..24 (disjoint from Suite 4D's scenes 0..8!)
        ensure!(scenes.len() >= 24, "Suite 4E requires >= 24 scenes so 16..24 are strictly held out");
        let mut tot_e = 0usize;
        // 5 fixed-handle token ranking arms:
        // 0: AllVisits_Raw, 1: AllVisits_Delta, 2: ExclP0_Raw (L11/L17 p1+p2), 3: ExclP0_Delta, 4: L17p1_Raw
        const ARM_NAMES_E: [&str; 5] = [
            "FixedHandle_AllVis_Raw",
            "FixedHandle_AllVis_Delta",
            "FixedHandle_ExclP0_Raw",
            "FixedHandle_ExclP0_Delta",
            "FixedHandle_L17p1_Raw",
        ];
        let mut k4_col = [0usize; 5];
        let mut k4_shp = [0usize; 5];
        let mut hyb_col = [0usize; 5];
        let mut hyb_shp = [0usize; 5];

        // 2x2 Factorial Gate scores: [group 0=V+A, 1=V-A, 2=N+A(hard), 3=N-A(hard)]
        // Tracked across 5 signals: RawAll, RawL17p1, DeltaAll, DeltaL11, DeltaExclP0
        const SIG_NAMES_E: [&str; 5] = [
            "max_slot Raw   AllGlobal",
            "max_slot Raw   L17_p1",
            "max_slot Delta AllGlobal",
            "max_slot Delta L11",
            "max_slot Delta ExclP0",
        ];
        let mut gate_scores: [[Vec<f64>; 4]; 5] = Default::default();
        let mut l17p1_route_hits = 0usize;
        let mut exclp0_route_hits = 0usize;

        let push_gate = |gs: &mut [[Vec<f64>; 4]; 5], grp: usize, ma: &MultiAttn, base: &MultiAttn| {
            let mx = |a: &[f64; 4]| a.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mxd = |a: &[f64; 4], b: &[f64; 4]| {
                (0..4).map(|m| a[m] - b[m]).fold(f64::NEG_INFINITY, f64::max)
            };
            gs[0][grp].push(mx(&ma.all_sum));
            gs[1][grp].push(mx(&ma.l17p1_sum));
            gs[2][grp].push(mxd(&ma.all_sum, &base.all_sum));
            gs[3][grp].push(mxd(&ma.l11_sum, &base.l11_sum));
            gs[4][grp].push(mxd(&ma.excl_p0_sum, &base.excl_p0_sum));
        };

        for qg in 0..2 {
            let base_i = 16 + qg * 4; // strictly held-out scenes 16..23!
            for rot in 0..4 {
                let run_idx = qg * 4 + rot;
                let aperm = ANCHOR_PERMS_E[run_idx % ANCHOR_PERMS_E.len()];
                let slot_scenes: [usize; 4] = [
                    base_i + (rot % 4),
                    base_i + ((rot + 1) % 4),
                    base_i + ((rot + 2) % 4),
                    base_i + ((rot + 3) % 4),
                ];
                let imgs: Vec<(&[f32], usize, &str)> = (0..4)
                    .map(|s| {
                        let p = &s1_pre[slot_scenes[s]];
                        (p.feats.as_slice(), p.gh * p.gw, ANCHORS_E[aperm[s]])
                    })
                    .collect();

                let base_ma = run_multi_attn(&mut session, &imgs, NEUTRAL_E)?;

                for target_slot in 0..4 {
                    let sc = &scenes[slot_scenes[target_slot]];
                    let anchor_name = ANCHOR_NAMES_E[aperm[target_slot]];
                    let meta_body = HARD_META_BODY[(run_idx + target_slot) % HARD_META_BODY.len()];

                    // 4 factorial notes on the exact same 4-image transcript:
                    let note_va = format!(
                        "Journal note: During Desk check {}, I looked closely at the colored shape in the {} corner.",
                        anchor_name, QUAD_NAMES[sc.att_q]
                    );
                    let note_v_noa = format!(
                        "Journal note: In one of those room snapshots, I looked closely at the colored shape in the {} corner.",
                        QUAD_NAMES[sc.att_q]
                    );
                    let note_na = format!(
                        "Journal note: During Desk check {}, {}",
                        anchor_name, meta_body
                    );
                    let note_n_noa = format!("Journal note: {}", meta_body);

                    let ma_va = run_multi_attn(&mut session, &imgs, &note_va)?;
                    let ma_v_noa = run_multi_attn(&mut session, &imgs, &note_v_noa)?;
                    let ma_na = run_multi_attn(&mut session, &imgs, &note_na)?;
                    let ma_n_noa = run_multi_attn(&mut session, &imgs, &note_n_noa)?;

                    push_gate(&mut gate_scores, 0, &ma_va, &base_ma);
                    push_gate(&mut gate_scores, 1, &ma_v_noa, &base_ma);
                    push_gate(&mut gate_scores, 2, &ma_na, &base_ma);
                    push_gate(&mut gate_scores, 3, &ma_n_noa, &base_ma);

                    let pick_l17p1 = (0..4)
                        .max_by(|&a, &b| ma_va.l17p1_sum[a].total_cmp(&ma_va.l17p1_sum[b]))
                        .unwrap();
                    if pick_l17p1 == target_slot {
                        l17p1_route_hits += 1;
                    }
                    let pick_ep0 = (0..4)
                        .max_by(|&a, &b| ma_va.excl_p0_sum[a].total_cmp(&ma_va.excl_p0_sum[b]))
                        .unwrap();
                    if pick_ep0 == target_slot {
                        exclp0_route_hits += 1;
                    }

                    // Fixed-handle per-token ranking ablation on target_slot using ma_va:
                    let p_tgt = &s1_pre[slot_scenes[target_slot]];
                    let all_delta: Vec<f32> = ma_va.all_tok[target_slot]
                        .iter()
                        .zip(&base_ma.all_tok[target_slot])
                        .map(|(&a, &b)| a - b)
                        .collect();
                    let ep0_delta: Vec<f32> = ma_va.excl_p0_tok[target_slot]
                        .iter()
                        .zip(&base_ma.excl_p0_tok[target_slot])
                        .map(|(&a, &b)| a - b)
                        .collect();
                    let rankers: [&[f32]; 5] = [
                        &ma_va.all_tok[target_slot],
                        &all_delta,
                        &ma_va.excl_p0_tok[target_slot],
                        &ep0_delta,
                        &ma_va.l17p1_tok[target_slot],
                    ];

                    let q_col = format!(
                        "Look at the {} corner of this image. What color is the shape there? Choose one: red, blue, green, or yellow.",
                        QUAD_NAMES[sc.att_q]
                    );
                    let q_shp = format!(
                        "Look at the {} corner of this image. What shape is there? Choose one: circle, square, triangle, or cross.",
                        QUAD_NAMES[sc.att_q]
                    );

                    for (ai, scores_tok) in rankers.iter().enumerate() {
                        let (k4_r, k4_i) = select_top_k_raster(&p_tgt.feats, scores_tok, h_dim, 4);
                        let (dq4, _, _) = nvfp4_roundtrip_rows(&k4_r, k4_i.len(), h_dim, &dev);
                        let hyb_r = hybrid_gist_and_attn(&p_tgt.feats, scores_tok, p_tgt.gh, p_tgt.gw, h_dim, 16);
                        let hk = hyb_r.len() / h_dim;
                        let (dqh, _, _) = nvfp4_roundtrip_rows(&hyb_r, hk, h_dim, &dev);

                        let (ic4, _, _) = prompts.build_with_image(&model, k4_i.len(), &q_col, Some(col_prefix))?;
                        let (is4, _, _) = prompts.build_with_image(&model, k4_i.len(), &q_shp, Some(shp_prefix))?;
                        let (ich, _, _) = prompts.build_with_image(&model, hk, &q_col, Some(col_prefix))?;
                        let (ish, _, _) = prompts.build_with_image(&model, hk, &q_shp, Some(shp_prefix))?;

                        let (oc4, _, _) = score_forced_choice(&mut session, &ic4, Some(&dq4), &col_tids, sc.objs[sc.att_q].color)?;
                        let (os4, _, _) = score_forced_choice(&mut session, &is4, Some(&dq4), &shp_tids, sc.objs[sc.att_q].shape)?;
                        let (och, _, _) = score_forced_choice(&mut session, &ich, Some(&dqh), &col_tids, sc.objs[sc.att_q].color)?;
                        let (osh, _, _) = score_forced_choice(&mut session, &ish, Some(&dqh), &shp_tids, sc.objs[sc.att_q].shape)?;
                        if oc4 { k4_col[ai] += 1; }
                        if os4 { k4_shp[ai] += 1; }
                        if och { hyb_col[ai] += 1; }
                        if osh { hyb_shp[ai] += 1; }
                    }
                    tot_e += 1;
                }
            }
        }

        let ne = tot_e as f64;
        println!(
            "\n=== SUITE 4E: HELD-OUT FIXED-HANDLE TOKEN RANKING ABLATION (scenes 16..23, n={}, 640 vis tok) ===",
            tot_e
        );
        println!(
            "  Held-out Routing replication: Raw L17_p1 = {}/{} ({:.1}%), Raw ExclP0 = {}/{} ({:.1}%)",
            l17p1_route_hits, tot_e, 100.0 * l17p1_route_hits as f64 / ne,
            exclp0_route_hits, tot_e, 100.0 * exclp0_route_hits as f64 / ne
        );
        println!(
            "  {:<26} | {:>13} | {:>13} | {:>13} | {:>13}",
            "Token Ranker (Fixed Handle)", "K4 Col(5.1K)", "K4 Shp(5.1K)", "Hyb16 Col", "Hyb16 Shp"
        );
        println!("  {}", "-".repeat(88));
        for ai in 0..5 {
            println!(
                "  {:<26} | {:>2}/{:<2} ({:5.1}%) | {:>2}/{:<2} ({:5.1}%) | {:>2}/{:<2} ({:5.1}%) | {:>2}/{:<2} ({:5.1}%)",
                ARM_NAMES_E[ai],
                k4_col[ai], tot_e, 100.0 * k4_col[ai] as f64 / ne,
                k4_shp[ai], tot_e, 100.0 * k4_shp[ai] as f64 / ne,
                hyb_col[ai], tot_e, 100.0 * hyb_col[ai] as f64 / ne,
                hyb_shp[ai], tot_e, 100.0 * hyb_shp[ai] as f64 / ne
            );
        }

        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        println!(
            "\n=== SUITE 4E: 2x2 ANCHOR-UNCONFOUNDED 4-IMAGE RELEVANCE GATE (n=32 per cell, hard-metaphor negatives) ==="
        );
        println!(
            "  {:<24} | {:>6} {:>6} {:>6} {:>6} | {:>10} | {:>10} | {:>10}",
            "Signal", "V+A", "V-A", "N+A", "N-A", "V+A vs N+A", "V-A vs N-A", "V-A vs N+A"
        );
        println!("  {}", "-".repeat(92));
        for si in 0..5 {
            let va = &gate_scores[si][0];
            let v_noa = &gate_scores[si][1];
            let na = &gate_scores[si][2];
            let n_noa = &gate_scores[si][3];
            println!(
                "  {:<24} | {:>6.3} {:>6.3} {:>6.3} {:>6.3} | {:>10.4} | {:>10.4} | {:>10.4}",
                SIG_NAMES_E[si],
                mean(va),
                mean(v_noa),
                mean(na),
                mean(n_noa),
                compute_auroc(va, na),
                compute_auroc(v_noa, n_noa),
                compute_auroc(v_noa, na)
            );
        }
        std::io::stdout().flush().ok();
    }

    // ========================================================================
    // SUITE 4F: Wordless memory::image Compression (cue=None) + Astra L23 Control (822e6fea)
    // ========================================================================
    if suite4f_only {
        const NEUTRAL_IMG_CUE: &str =
            "Briefly describe the room, objects, and layout visible in this photograph.";

        // Helper: compute AllVis attention on a single image under a fixed neutral wordless cue.
        let wordless_allvis = |session: &mut MiniSession, feats: &[f32], n_tok: usize| -> Result<Vec<f32>> {
            let (ids, img_rng, q_rng) = prompts.build_with_image(&model, n_tok, NEUTRAL_IMG_CUE, None)?;
            let visits = session.probe_image_attention(&ids, feats, img_rng, q_rng)?;
            let mut mean_all = vec![0.0f32; n_tok];
            for (_, _, mm, _) in &visits {
                for k in 0..n_tok {
                    mean_all[k] += mm[k];
                }
            }
            let nv = visits.len().max(1) as f32;
            for v in &mut mean_all {
                *v /= nv;
            }
            Ok(mean_all)
        };

        let build_wordless_arm = |arm_idx: usize,
                                  feats: &[f32],
                                  gh: usize,
                                  gw: usize,
                                  sal_dev: &[f32],
                                  gen_attn: &[f32]|
         -> (Vec<f32>, usize, usize) {
            let n_full = gh * gw;
            let raw = match arm_idx {
                0 => feats.to_vec(),
                1 => {
                    let (th, tw) = spatial_grid_for_k(16, gh, gw);
                    spatial_pool(feats, gh, gw, h_dim, th, tw)
                }
                2 => select_top_k_raster(feats, sal_dev, h_dim, 16).0,
                3 => hybrid_gist_and_attn(feats, sal_dev, gh, gw, h_dim, 16),
                4 => hybrid_gist_and_attn(feats, gen_attn, gh, gw, h_dim, 16),
                _ => unreachable!(),
            };
            let k_out = raw.len() / h_dim;
            let (q, bytes, _) = nvfp4_roundtrip_rows(&raw, k_out, h_dim, &dev);
            let _ = n_full;
            (q, k_out, bytes)
        };

        const WL_ARMS: [&str; 5] = [
            "Full_NVFP4",
            "SpatialPool_16_NVFP4",
            "SalientDev_16_NVFP4",
            "HybridSalient_4g12s",
            "HybridGeneric_4g12a",
        ];

        // 4F-1: Real unmodified KIND_GAZE desk photos (n=10), wordless (no object phrase given during compression!)
        let mut s2_gen_attn: Vec<Vec<f32>> = Vec::with_capacity(s2_pre.len());
        for p in &s2_pre {
            s2_gen_attn.push(wordless_allvis(&mut session, &p.feats, p.gh * p.gw)?);
        }
        println!(
            "\n=== SUITE 4F-1: WORDLESS REAL REACHY DESK PHOTOS (n={}, cue=None, 16 tok = 20.2 KiB) ===",
            real_photos.len()
        );
        println!(
            "  {:<22} | {:>4} | {:>7} | {:>8} | {:>7} | {:>7} | {:>7} | {:>9}",
            "Wordless Arm", "Tok", "KiB", "vs_JPEG", "LR_Acc", "Qd_Acc", "CapNLL", "SwapMarg"
        );
        println!("  {}", "-".repeat(90));
        for ai in 0..5 {
            let mut acc = S2Accum::default();
            let mut arm_rows: Vec<(Vec<f32>, usize)> = Vec::with_capacity(real_photos.len());
            for (i, p) in s2_pre.iter().enumerate() {
                let (r, kt, bytes) =
                    build_wordless_arm(ai, &p.feats, p.gh, p.gw, &p.sal_dev, &s2_gen_attn[i]);
                acc.bytes_sum += bytes;
                arm_rows.push((r, kt));
            }
            for (i, rp) in real_photos.iter().enumerate() {
                let (ref rows, k_tok) = arm_rows[i];
                let truth_lr = if rp.u < (rp.w as f32 * 0.5) { 0 } else { 1 };
                let truth_ud = if rp.v < (rp.h as f32 * 0.5) { 0 } else { 1 };
                let q_lr = format!(
                    "In this room photo, is the {} on the left side or the right side? Answer with one word: left or right.",
                    rp.phrase
                );
                let q_ud = format!(
                    "In this room photo, is the {} in the top half or the bottom half? Answer with one word: top or bottom.",
                    rp.phrase
                );
                let q_cap = "Briefly describe the main object visible in this room photo.";
                let cap_prefix = "The photo shows the";
                let cap_target = format!(
                    " {} on the {} {}.",
                    rp.phrase,
                    if truth_lr == 0 { "left" } else { "right" },
                    if truth_ud == 0 { "upper side" } else { "lower side" }
                );
                let cap_p_ids = encode_str(&model, cap_prefix)?;
                let cap_j_ids = encode_str(&model, &format!("{cap_prefix}{cap_target}"))?;
                let cap_t_ids = &cap_j_ids[cap_p_ids.len()..];

                let ids_lr = prompts.build_with_image(&model, k_tok, &q_lr, Some(lr_prefix))?.0;
                let ids_ud = prompts.build_with_image(&model, k_tok, &q_ud, Some(ud_prefix))?.0;
                let ids_cap = prompts.build_with_image(&model, k_tok, q_cap, Some(cap_prefix))?.0;
                let (ok_lr, _, _) =
                    score_forced_choice(&mut session, &ids_lr, Some(rows), &lr_tids, truth_lr)?;
                let (ok_ud, _, _) =
                    score_forced_choice(&mut session, &ids_ud, Some(rows), &ud_tids, truth_ud)?;
                let nll_true = score_span_nll(&mut session, &ids_cap, cap_t_ids, Some(rows))?;

                let sw_idx = (1..real_photos.len())
                    .map(|off| (i + off) % real_photos.len())
                    .find(|&j| real_photos[j].obj_key != rp.obj_key)
                    .unwrap_or((i + 1) % real_photos.len());
                let (ref sw_rows, sw_k) = arm_rows[sw_idx];
                let ids_cap_sw = prompts.build_with_image(&model, sw_k, q_cap, Some(cap_prefix))?.0;
                let nll_swap = score_span_nll(&mut session, &ids_cap_sw, cap_t_ids, Some(sw_rows))?;

                acc.n += 1;
                if ok_lr { acc.lr_ok += 1; }
                if ok_lr && ok_ud { acc.quad_ok += 1; }
                acc.cap_nll_true += nll_true as f64;
                acc.cap_nll_swap += nll_swap as f64;
            }
            let k_disp = arm_rows[0].1;
            let kib = (acc.bytes_sum as f64 / acc.n as f64) / 1024.0;
            let cap_true = acc.cap_nll_true / acc.n as f64;
            let cap_swap = acc.cap_nll_swap / acc.n as f64;
            println!(
                "  {:<22} | {:>4} | {:>7.1} | {:>7.2}x | {:>6.1}% | {:>6.1}% | {:>7.3} | {:>+9.3}",
                WL_ARMS[ai],
                k_disp,
                kib,
                kib / mean_jpeg_kib,
                100.0 * acc.lr_ok as f64 / acc.n as f64,
                100.0 * acc.quad_ok as f64 / acc.n as f64,
                cap_true,
                cap_swap - cap_true
            );
        }

        // 4F-2: Wordless controlled 4-quadrant scenes (n=24, 48 uniformly queried quadrants = att_q + unatt_q)
        let mut s1_gen_attn: Vec<Vec<f32>> = Vec::with_capacity(s1_pre.len());
        for p in &s1_pre {
            s1_gen_attn.push(wordless_allvis(&mut session, &p.feats, p.gh * p.gw)?);
        }
        println!(
            "\n=== SUITE 4F-2: WORDLESS CONTROLLED SCENES (n={} scenes, {} queried quadrants, chance=25%) ===",
            scenes.len(),
            scenes.len() * 2
        );
        println!(
            "  {:<22} | {:>4} | {:>7} | {:>8} | {:>8} | {:>8}",
            "Wordless Arm", "Tok", "KiB", "AllCol", "AllShp", "MeanNLL"
        );
        println!("  {}", "-".repeat(70));
        for ai in 0..5 {
            let mut col_ok = 0usize;
            let mut shp_ok = 0usize;
            let mut nll_sum = 0.0f64;
            let mut n_q = 0usize;
            let mut bytes_sum = 0usize;
            let mut k_disp = 0usize;
            for (i, sc) in scenes.iter().enumerate() {
                let p = &s1_pre[i];
                let (rows, k_tok, bytes) =
                    build_wordless_arm(ai, &p.feats, p.gh, p.gw, &p.sal_dev, &s1_gen_attn[i]);
                k_disp = k_tok;
                bytes_sum += bytes;
                for &q_idx in &[sc.att_q, sc.unatt_q] {
                    let q_col = format!(
                        "Look at the {} corner of this image. What color is the shape there? Choose one: red, blue, green, or yellow.",
                        QUAD_NAMES[q_idx]
                    );
                    let q_shp = format!(
                        "Look at the {} corner of this image. What shape is there? Choose one: circle, square, triangle, or cross.",
                        QUAD_NAMES[q_idx]
                    );
                    let ids_c = prompts.build_with_image(&model, k_tok, &q_col, Some(col_prefix))?.0;
                    let ids_s = prompts.build_with_image(&model, k_tok, &q_shp, Some(shp_prefix))?.0;
                    let (ok_c, nll_c, _) = score_forced_choice(
                        &mut session,
                        &ids_c,
                        Some(&rows),
                        &col_tids,
                        sc.objs[q_idx].color,
                    )?;
                    let (ok_s, nll_s, _) = score_forced_choice(
                        &mut session,
                        &ids_s,
                        Some(&rows),
                        &shp_tids,
                        sc.objs[q_idx].shape,
                    )?;
                    n_q += 1;
                    if ok_c { col_ok += 1; }
                    if ok_s { shp_ok += 1; }
                    nll_sum += 0.5 * (nll_c + nll_s) as f64;
                }
            }
            let kib = (bytes_sum as f64 / scenes.len() as f64) / 1024.0;
            println!(
                "  {:<22} | {:>4} | {:>7.1} | {:>7.1}% | {:>7.1}% | {:>8.3}",
                WL_ARMS[ai],
                k_disp,
                kib,
                100.0 * col_ok as f64 / n_q as f64,
                100.0 * shp_ok as f64 / n_q as f64,
                nll_sum / n_q as f64
            );
        }

        // 4F-3: Astra 822e6fea exact L23 isolation control on strictly held-out scenes 16..23 (n=32)
        // Compares: AllVis (8 visits) vs ExclEarlyP0_KeepL23 (L11/L17 p1+p2 + L23 = 5 visits)
        //           vs ExclP0_NoL23 (L11/L17 p1+p2 = 4 visits) vs L23_Only (1 visit).
        let build_multi_img_f = |imgs: &[(&[f32], usize, &str)],
                                 final_note: &str|
         -> Result<(Vec<u32>, Vec<std::ops::Range<usize>>, Vec<f32>, std::ops::Range<usize>)> {
            let mut ids = prompts.sys_prefix.clone();
            let mut img_ranges = Vec::with_capacity(imgs.len());
            let mut rows = Vec::new();
            for &(feats, n_tok, caption) in imgs {
                ids.push(Marker::MessageUser.id());
                ids.push(Marker::ContentImage.id());
                let st = ids.len();
                ids.extend(std::iter::repeat_n(prompts.img_id, n_tok));
                let en = ids.len();
                img_ranges.push(st..en);
                rows.extend_from_slice(feats);
                ids.push(Marker::EndMessage.id());

                ids.push(Marker::MessageUser.id());
                ids.push(Marker::ContentText.id());
                ids.extend(encode_str(&model, caption)?);
                ids.push(Marker::EndMessage.id());

                ids.push(Marker::MessageModel.id());
                ids.push(Marker::ContentText.id());
                ids.extend(encode_str(&model, "Noted.")?);
                ids.push(Marker::EndMessage.id());
            }
            ids.push(Marker::MessageUser.id());
            ids.push(Marker::ContentText.id());
            let q_st = ids.len();
            ids.extend(encode_str(&model, final_note)?);
            let q_en = ids.len();
            ids.push(Marker::EndMessage.id());
            Ok((ids, img_ranges, rows, q_st..q_en))
        };

        const ANCHORS_F: [&str; 4] = [
            "Desk check Alpha.",
            "Desk check Beta.",
            "Desk check Gamma.",
            "Desk check Delta.",
        ];
        const ANCHOR_NAMES_F: [&str; 4] = ["Alpha", "Beta", "Gamma", "Delta"];
        const ANCHOR_PERMS_F: [[usize; 4]; 8] = [
            [0, 1, 2, 3],
            [1, 3, 0, 2],
            [2, 0, 3, 1],
            [3, 2, 1, 0],
            [2, 3, 1, 0],
            [0, 2, 3, 1],
            [3, 1, 0, 2],
            [1, 0, 2, 3],
        ];
        const NEUTRAL_F: &str = "Journal note: Continuing ordinary work on the checklist.";

        struct L23Attn {
            all_tok: Vec<Vec<f32>>,
            keep_l23_tok: Vec<Vec<f32>>, // {L11/L17 p1+p2, L23} = 5 visits
            no_l23_tok: Vec<Vec<f32>>,   // {L11/L17 p1+p2} = 4 visits
            l23_only_tok: Vec<Vec<f32>>, // {L23} = 1 visit
            keep_l23_sum: [f64; 4],
        }

        let run_l23_attn = |session: &mut MiniSession,
                            imgs: &[(&[f32], usize, &str)],
                            note: &str|
         -> Result<L23Attn> {
            let (ids, irngs, rows, qrng) = build_multi_img_f(imgs, note)?;
            let span_base = irngs[0].start;
            let span_end = irngs[3].end;
            let visits = session.probe_image_attention(&ids, &rows, span_base..span_end, qrng)?;
            let n_tok = irngs[0].len();
            let mut all_tok = vec![vec![0.0f32; n_tok]; 4];
            let mut keep_l23_tok = vec![vec![0.0f32; n_tok]; 4];
            let mut no_l23_tok = vec![vec![0.0f32; n_tok]; 4];
            let mut l23_only_tok = vec![vec![0.0f32; n_tok]; 4];
            let mut keep_l23_sum = [0.0f64; 4];
            let mut n_keep = 0usize;
            let mut n_no = 0usize;
            let mut n_l23 = 0usize;
            for (layer, pass, mm, _) in &visits {
                let is_early_p0 = *pass == 0 && *layer <= 17;
                let is_l23 = *layer == 23;
                let is_no = (*layer == 11 || *layer == 17) && (*pass == 1 || *pass == 2);
                let is_keep = !is_early_p0;
                if is_keep { n_keep += 1; }
                if is_no { n_no += 1; }
                if is_l23 { n_l23 += 1; }
                for m in 0..4 {
                    let lo = irngs[m].start - span_base;
                    let hi = irngs[m].end - span_base;
                    let s: f64 = mm[lo..hi].iter().map(|&x| x as f64).sum();
                    if is_keep { keep_l23_sum[m] += s; }
                    for (k, &v) in mm[lo..hi].iter().enumerate() {
                        all_tok[m][k] += v;
                        if is_keep { keep_l23_tok[m][k] += v; }
                        if is_no { no_l23_tok[m][k] += v; }
                        if is_l23 { l23_only_tok[m][k] += v; }
                    }
                }
            }
            let nv = visits.len().max(1) as f32;
            for m in 0..4 {
                if n_keep > 0 { keep_l23_sum[m] /= n_keep as f64; }
                for k in 0..n_tok {
                    all_tok[m][k] /= nv;
                    if n_keep > 0 { keep_l23_tok[m][k] /= n_keep as f32; }
                    if n_no > 0 { no_l23_tok[m][k] /= n_no as f32; }
                    if n_l23 > 0 { l23_only_tok[m][k] /= n_l23 as f32; }
                }
            }
            Ok(L23Attn { all_tok, keep_l23_tok, no_l23_tok, l23_only_tok, keep_l23_sum })
        };

        const L23_ARMS: [&str; 7] = [
            "AllVis_Raw (8v)",
            "AllVis_Delta (8v)",
            "ExclEarlyP0_KeepL23_Raw (5v)",
            "ExclEarlyP0_KeepL23_Del (5v)",
            "ExclP0_NoL23_Raw (4v)",
            "ExclP0_NoL23_Delta (4v)",
            "L23_Only_Raw (1v)",
        ];
        let mut tot_f = 0usize;
        let mut keep_l23_route_hits = 0usize;
        let mut k4_c = [0usize; 7];
        let mut k4_s = [0usize; 7];
        let mut h16_c = [0usize; 7];
        let mut h16_s = [0usize; 7];

        for g in 0..2 {
            let base_q = [16 + 4 * g, 16 + 4 * g + 1, 16 + 4 * g + 2, 16 + 4 * g + 3];
            for rot in 0..4 {
                let run_idx = g * 4 + rot;
                let aperm = ANCHOR_PERMS_F[run_idx];
                let slot_scenes: [usize; 4] = [
                    base_q[(0 + rot) % 4],
                    base_q[(1 + rot) % 4],
                    base_q[(2 + rot) % 4],
                    base_q[(3 + rot) % 4],
                ];
                let imgs: Vec<(&[f32], usize, &str)> = (0..4)
                    .map(|m| {
                        let p = &s1_pre[slot_scenes[m]];
                        (p.feats.as_slice(), p.gh * p.gw, ANCHORS_F[aperm[m]])
                    })
                    .collect();
                let base_a = run_l23_attn(&mut session, &imgs, NEUTRAL_F)?;
                for target_slot in 0..4 {
                    let sc = &scenes[slot_scenes[target_slot]];
                    let note_va = format!(
                        "Journal note: During Desk check {}, I looked closely at the colored shape in the {} corner.",
                        ANCHOR_NAMES_F[aperm[target_slot]], QUAD_NAMES[sc.att_q]
                    );
                    let ma = run_l23_attn(&mut session, &imgs, &note_va)?;
                    let pick_keep = (0..4)
                        .max_by(|&a, &b| ma.keep_l23_sum[a].total_cmp(&ma.keep_l23_sum[b]))
                        .unwrap();
                    if pick_keep == target_slot {
                        keep_l23_route_hits += 1;
                    }
                    let p_tgt = &s1_pre[slot_scenes[target_slot]];
                    let sub = |a: &[f32], b: &[f32]| -> Vec<f32> {
                        a.iter().zip(b).map(|(&x, &y)| x - y).collect()
                    };
                    let d_all = sub(&ma.all_tok[target_slot], &base_a.all_tok[target_slot]);
                    let d_keep = sub(&ma.keep_l23_tok[target_slot], &base_a.keep_l23_tok[target_slot]);
                    let d_no = sub(&ma.no_l23_tok[target_slot], &base_a.no_l23_tok[target_slot]);
                    let rankers: [&[f32]; 7] = [
                        &ma.all_tok[target_slot],
                        &d_all,
                        &ma.keep_l23_tok[target_slot],
                        &d_keep,
                        &ma.no_l23_tok[target_slot],
                        &d_no,
                        &ma.l23_only_tok[target_slot],
                    ];
                    let q_col = format!(
                        "Look at the {} corner of this image. What color is the shape there? Choose one: red, blue, green, or yellow.",
                        QUAD_NAMES[sc.att_q]
                    );
                    let q_shp = format!(
                        "Look at the {} corner of this image. What shape is there? Choose one: circle, square, triangle, or cross.",
                        QUAD_NAMES[sc.att_q]
                    );
                    for (ai, scores_tok) in rankers.iter().enumerate() {
                        let (k4_r, k4_i) = select_top_k_raster(&p_tgt.feats, scores_tok, h_dim, 4);
                        let (k4_q, _, _) = nvfp4_roundtrip_rows(&k4_r, k4_i.len(), h_dim, &dev);
                        let id_c = prompts.build_with_image(&model, k4_i.len(), &q_col, Some(col_prefix))?.0;
                        let id_s = prompts.build_with_image(&model, k4_i.len(), &q_shp, Some(shp_prefix))?.0;
                        if score_forced_choice(&mut session, &id_c, Some(&k4_q), &col_tids, sc.objs[sc.att_q].color)?.0 {
                            k4_c[ai] += 1;
                        }
                        if score_forced_choice(&mut session, &id_s, Some(&k4_q), &shp_tids, sc.objs[sc.att_q].shape)?.0 {
                            k4_s[ai] += 1;
                        }

                        let hyb_r = hybrid_gist_and_attn(&p_tgt.feats, scores_tok, p_tgt.gh, p_tgt.gw, h_dim, 16);
                        let hyb_k = hyb_r.len() / h_dim;
                        let (hyb_q, _, _) = nvfp4_roundtrip_rows(&hyb_r, hyb_k, h_dim, &dev);
                        let id_hc = prompts.build_with_image(&model, hyb_k, &q_col, Some(col_prefix))?.0;
                        let id_hs = prompts.build_with_image(&model, hyb_k, &q_shp, Some(shp_prefix))?.0;
                        if score_forced_choice(&mut session, &id_hc, Some(&hyb_q), &col_tids, sc.objs[sc.att_q].color)?.0 {
                            h16_c[ai] += 1;
                        }
                        if score_forced_choice(&mut session, &id_hs, Some(&hyb_q), &shp_tids, sc.objs[sc.att_q].shape)?.0 {
                            h16_s[ai] += 1;
                        }
                    }
                    tot_f += 1;
                }
            }
        }
        let nf = tot_f as f64;
        println!(
            "\n=== SUITE 4F-3: ASTRA L23 ISOLATION CONTROL (held-out scenes 16..23, n={}, anchor-named) ===",
            tot_f
        );
        println!(
            "  Routing Raw ExclEarlyP0_KeepL23 (5v) = {}/{} ({:.1}%)",
            keep_l23_route_hits, tot_f, 100.0 * keep_l23_route_hits as f64 / nf
        );
        println!(
            "  {:<28} | {:>13} | {:>13} | {:>13} | {:>13}",
            "Token Ranker (Fixed Handle)", "K4 Col(5.1K)", "K4 Shp(5.1K)", "Hyb16 Col", "Hyb16 Shp"
        );
        println!("  {}", "-".repeat(90));
        for ai in 0..7 {
            println!(
                "  {:<28} | {:>2}/{:<2} ({:5.1}%) | {:>2}/{:<2} ({:5.1}%) | {:>2}/{:<2} ({:5.1}%) | {:>2}/{:<2} ({:5.1}%)",
                L23_ARMS[ai],
                k4_c[ai], tot_f, 100.0 * k4_c[ai] as f64 / nf,
                k4_s[ai], tot_f, 100.0 * k4_s[ai] as f64 / nf,
                h16_c[ai], tot_f, 100.0 * h16_c[ai] as f64 / nf,
                h16_s[ai], tot_f, 100.0 * h16_s[ai] as f64 / nf
            );
        }
        std::io::stdout().flush().ok();
    }

    println!(
        "\n=== MINI_IMAGE_MEMORY_PROBE_DONE elapsed_s={:.1} ===",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
