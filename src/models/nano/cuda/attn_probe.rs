//! Zero-shot early-layer multimodal attention probing for Mistral 5 Nano
//! (`DeviceModel::capture_image_attention_prefix` / `probe_suffix_attention`).
//!
//! Runs physical slots `0..=max_slot` (covering early `Mixer::Sparse` slots
//! `*5`, `*12`, `*21`, `*30`) using ephemeral scratch state — zero resident
//! sessions, zero persistent KV cache, zero `lm_head`, and zero sampled tokens.
//! At every `Mixer::Sparse` slot `<= max_slot`, extracts BOTH:
//! - Exact unnormalized full-causal **MQA** (`16` heads, `d=256`, scale `1/16`)
//!   attention probability mass on `[IMG]` patches (strictly before any
//!   patch-only renormalization, preserving each head's true image-mass sum), and
//! - Exact causal **Indexer** (`4` heads, `d=128`, `wp * ReLU(iq · ik)`) scores
//!   and causal softmax probabilities on `[IMG]` patches.

use std::ops::Range;

use anyhow::{Result, ensure};

use super::*;

pub const MQA_HEADS: usize = 16;
pub const MQA_HEAD_DIM: usize = 256;
pub const INDEXER_HEADS: usize = 4;
pub const INDEXER_DIM: usize = 128;

/// Decode one IEEE FP8 E4M3FN byte to `f32`, matching CUDA `cvt.rn.f16x2.e4m3x2`.
#[inline]
pub fn decode_e4m3_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant * (1.0f32 / 512.0f32))
    } else if exp == 15 && (b & 0x07) == 7 {
        0.0f32
    } else {
        sign * (1.0f32 + mant * 0.125f32) * 2.0f32.powi(exp - 7)
    }
}

/// Immutable cached multimodal prefix (`[prefix_ids, image_grid(gh, gw)]`) through
/// physical slots `0..=max_slot`, reusable across multiple cue suffixes without
/// rerunning ViT or image prefill.
pub struct NanoAttentionPrefix {
    pub prefix_len: usize,
    pub gh: usize,
    pub gw: usize,
    pub max_slot: usize,
    pub max_suffix_len: usize,
    /// Absolute token positions of the `gh * gw` `[IMG]` tokens (row-major,
    /// strictly excluding `IMG_BREAK` and `IMG_END` separator positions).
    pub img_token_positions: Vec<usize>,
    /// Per-layer `Product` (GDP) recurrent states at `prefix_len`, indexed by `layer_idx`.
    gdp_states: Vec<Option<Vec<Handle>>>,
    /// Per-layer `Sparse` KV caches (`[ik_code, ik_scale, kv]`), indexed by `layer_idx`.
    /// Rows `[0..prefix_len)` are immutable; suffix probes overwrite `[prefix_len..)`.
    sparse_caches: Vec<Option<[Handle; 3]>>,
}

/// Attention maps extracted at one `Mixer::Sparse` physical slot (`*5`, `*12`, `*21`, `*30`).
#[derive(Clone, Debug)]
pub struct NanoSparseAttentionMap {
    pub slot: usize,
    pub gh: usize,
    pub gw: usize,
    /// `[query_range_idx][head 0..16][gh * gw]` — UNNORMALIZED full-causal MQA
    /// softmax probability mass on each `[IMG]` token (zero patch-only renorm).
    pub mqa_per_head: Vec<Vec<Vec<f32>>>,
    /// `[query_range_idx][head 0..16]` — sum of unnormalized causal MQA mass on
    /// all `gh * gw` image tokens per head (preserved before any patch normalization).
    pub mqa_head_img_mass: Vec<Vec<f32>>,
    /// `[query_range_idx][head 0..16]` — full `[0..=q_pos]` causal softmax sum check (~1.0).
    pub mqa_head_full_sum: Vec<Vec<f32>>,
    /// `[query_range_idx][gh * gw]` — causal softmax over Indexer scores on `[0..=q_pos]`
    /// extracted at `[IMG]` positions (zero patch-only renorm).
    pub indexer_softmax: Vec<Vec<f32>>,
    /// `[query_range_idx][gh * gw]` — raw ReLU-weighted Indexer scores
    /// `sum_{ih=0..4} wp[q, ih] * max(0, iq[q, ih] · ik[j])` at `[IMG]` positions.
    pub indexer_raw: Vec<Vec<f32>>,
}

/// Synthetic-frozen Mistral 5 Nano `*30` specialist MQA spatial pointer heads
/// (selected purely on synthetic swap suites; verified blind on 10 desk photos + mirrors).
pub const NANO_GAZE_LOC_HEADS_S30: &[(usize, usize)] = &[(30, 0), (30, 5), (30, 9), (30, 3)];

/// Mistral 5 Nano `*21_h14` unnormalized causal image-mass presence head
/// (ranked #1 by synthetic `MassAUC` at `*21`; disentangled from spatial pointing).
pub const NANO_GAZE_PRESENCE_HEAD_S21: &[(usize, usize)] = &[(21, 14)];

/// Shift a 2D patch grid 1 patch backward along row-major causal scan order
/// (the causal lag-1 alignment discovered on Inkling 2 Mini), clamping the last cell.
pub fn shift_causal_lag_1(scores: &[f32]) -> Vec<f32> {
    let n = scores.len();
    let mut out = vec![0.0f32; n];
    for j in 0..n {
        out[j] = if j + 1 < n { scores[j + 1] } else { scores[j] };
    }
    out
}

/// Argmax `(u, v)` in `[0, 1]^2` on a `gh x gw` grid.
pub fn argmax_uv(scores: &[f32], gh: usize, gw: usize) -> (f32, f32) {
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in scores.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best = i;
        }
    }
    let r = best / gw;
    let c = best % gw;
    ((c as f32 + 0.5) / gw as f32, (r as f32 + 0.5) / gh as f32)
}

/// 3x3 quarter-max local centroid around the peak patch on a `gh x gw` grid.
pub fn centroid3x3_uv(scores: &[f32], gh: usize, gw: usize) -> (f32, f32) {
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in scores.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best = i;
        }
    }
    if !(best_val.is_finite() && best_val > 0.0) {
        return argmax_uv(scores, gh, gw);
    }
    let pr = (best / gw) as isize;
    let pc = (best % gw) as isize;
    let thr = 0.25 * best_val;
    let mut su = 0.0f32;
    let mut sv = 0.0f32;
    let mut sw = 0.0f32;
    for dr in -1..=1 {
        for dc in -1..=1 {
            let rr = pr + dr;
            let cc = pc + dc;
            if rr >= 0 && rr < gh as isize && cc >= 0 && cc < gw as isize {
                let w = scores[rr as usize * gw + cc as usize];
                if w.is_finite() && w >= thr {
                    su += w * (cc as f32 + 0.5) / gw as f32;
                    sv += w * (rr as f32 + 0.5) / gh as f32;
                    sw += w;
                }
            }
        }
    }
    if sw > 0.0 {
        (su / sw, sv / sw)
    } else {
        argmax_uv(scores, gh, gw)
    }
}

/// Top-k weighted centroid over positive scores on a `gh x gw` grid.
pub fn top_k_soft_uv(scores: &[f32], gh: usize, gw: usize, k: usize) -> (f32, f32) {
    let mut idx: Vec<usize> = (0..scores.len())
        .filter(|&i| scores[i].is_finite() && scores[i] > 0.0)
        .collect();
    if idx.is_empty() {
        return argmax_uv(scores, gh, gw);
    }
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    idx.truncate(k.max(1));
    let mut su = 0.0f32;
    let mut sv = 0.0f32;
    let mut sw = 0.0f32;
    for i in idx {
        let w = scores[i];
        let r = i / gw;
        let c = i % gw;
        su += w * (c as f32 + 0.5) / gw as f32;
        sv += w * (r as f32 + 0.5) / gh as f32;
        sw += w;
    }
    if sw > 0.0 {
        (su / sw, sv / sw)
    } else {
        argmax_uv(scores, gh, gw)
    }
}

fn read_bf16_vec(g: &Gpu, h: &Handle, expected_elems: usize, label: &str) -> Result<Vec<f32>> {
    let raw = g
        .0
        .read_one(h.clone())
        .map_err(|e| anyhow::anyhow!("read Nano {label}: {e:?}"))?;
    ensure!(
        raw.len() == expected_elems * 2,
        "unexpected {label} byte len: got {}, expected {}",
        raw.len(),
        expected_elems * 2
    );
    Ok(raw
        .chunks_exact(2)
        .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect())
}

impl DeviceModel {
    fn run_prefix_chunk(
        &self,
        pos: usize,
        rows: usize,
        score_cap: usize,
        max_slot: usize,
        x: &Handle,
        gdp_states: &mut [Option<Vec<Handle>>],
        sparse_caches: &mut [Option<[Handle; 3]>],
    ) {
        let span = Span {
            offset: 0,
            len: rows,
            pos,
        };
        for (layer_idx, (i, kind, experts)) in slots().enumerate() {
            if i > max_slot {
                break;
            }
            let p = format!("layers.{i}");
            let read = |b: &str| {
                self.read(
                    x,
                    &format!("{p}.{b}_connection.reader.read_logit"),
                    &format!("{p}.{b}_norm.weight"),
                    rows,
                )
            };
            let shortcut = experts.then(|| {
                self.read(
                    x,
                    &format!("{p}.shortcut_moe_reader.read_logit"),
                    &format!("{p}.shortcut_moe_pre_norm.weight"),
                    rows,
                )
            });
            if kind != Mixer::Dense {
                let h = read("attention");
                let a = format!("{p}.attention");
                let y = if kind == Mixer::Product {
                    let st = gdp_states[layer_idx]
                        .as_deref()
                        .expect("GDP state allocated");
                    let parts = [(span, st, None)];
                    self.product(&a, &h, &parts, rows)
                } else {
                    let sc = sparse_caches[layer_idx]
                        .as_ref()
                        .expect("Sparse cache allocated");
                    let cache = SparseCacheRef {
                        prefix: None,
                        prefix_len: 0,
                        priv_cache: sc,
                    };
                    let parts = [(span, cache)];
                    self.sparse(&a, &h, &parts, score_cap, rows)
                };
                self.write(x, &format!("{p}.attention_connection.writer"), &y, rows);
            }
            if kind == Mixer::Dense || experts {
                let h = read("ffn");
                let y = if let Some(s) = shortcut {
                    self.moe(&p, &s, &h, rows)
                } else {
                    let h = self.project_rows(&format!("{p}.ffn.ffn.w1"), &h, rows, true);
                    self.project_rows(&format!("{p}.ffn.ffn.w2"), &h, rows, false)
                };
                self.write(x, &format!("{p}.ffn_connection.writer"), &y, rows);
            }
        }
    }

    /// Capture an immutable multimodal attention prefix (`[prefix_ids, image_grid(gh, gw)]`)
    /// through physical slots `0..=max_slot` (`max_slot` must be loaded).
    ///
    /// Runs strictly in dense short-context regime (`prefix_len + max_suffix_len <= 2048`),
    /// uses zero resident sessions, and leaves the model completely stateless.
    pub fn capture_image_attention_prefix(
        &self,
        prefix_ids: &[u32],
        image_features: &Handle,
        gh: usize,
        gw: usize,
        max_slot: usize,
        max_suffix_len: usize,
    ) -> Result<NanoAttentionPrefix> {
        ensure!(
            matches!(
                self.loaded_scope,
                LoadedScope::Full | LoadedScope::Prefix { .. }
            ),
            "vision-only or slice Nano DeviceModel cannot run prefix attention probes"
        );
        let loaded_limit = self.max_loaded_slot().unwrap_or(usize::MAX);
        ensure!(
            slots().any(|(i, _, _)| i == max_slot) && max_slot <= loaded_limit,
            "invalid or unloaded Nano max_slot {max_slot} (loaded_limit={loaded_limit})"
        );
        ensure!(gh > 0 && gw > 0, "image grid {gh}x{gw} must be non-empty");
        ensure!(
            prefix_ids.iter().all(|&id| (id as usize) < VOCAB),
            "prefix token id out of Nano vocab range"
        );
        let img_total = gh * (gw + 1);
        let prefix_len = prefix_ids.len() + img_total;
        let total_cap = prefix_len + max_suffix_len.max(1);
        ensure!(
            total_cap <= 2048,
            "attention probe total_cap {total_cap} exceeds dense 2048-token window"
        );

        let mut gdp_states: Vec<Option<Vec<Handle>>> = Vec::new();
        let mut sparse_caches: Vec<Option<[Handle; 3]>> = Vec::new();
        for (i, kind, _) in slots() {
            if i > max_slot {
                break;
            }
            match kind {
                Mixer::Product => {
                    let st = GDP_STATE_BYTES
                        .map(|size| self.g.upload(&vec![0u8; size]))
                        .to_vec();
                    gdp_states.push(Some(st));
                    sparse_caches.push(None);
                }
                Mixer::Sparse => {
                    gdp_states.push(None);
                    sparse_caches.push(Some(self.alloc_sparse_cache(total_cap, false)));
                }
                Mixer::Dense => {
                    gdp_states.push(None);
                    sparse_caches.push(None);
                }
            }
        }

        // 1. Prefix tokens (e.g. `[BOS, BeginInst]`)
        if !prefix_ids.is_empty() {
            let rows = prefix_ids.len();
            let x = self.g.buf(rows * 3 * 6144);
            let emb = self.g.buf(rows * 6144);
            let bytes: Vec<u8> = prefix_ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            self.g.run(
                "embed_rows",
                36,
                rows,
                256,
                &[
                    &self.vectors["tok_embeddings.weight"],
                    &self.g.upload(&bytes),
                    &x,
                    &emb,
                ],
                &[],
            );
            drop(emb);
            self.run_prefix_chunk(
                0,
                rows,
                total_cap,
                max_slot,
                &x,
                &mut gdp_states,
                &mut sparse_caches,
            );
        }

        // 2. Image grid rows (`[IMG... IMG_BREAK ... IMG_END]`)
        {
            let rows = img_total;
            let x = self.g.buf(rows * 3 * 6144);
            let emb = self.g.buf(rows * 6144);
            self.g.run(
                "image_grid_rows",
                36,
                rows,
                256,
                &[
                    image_features,
                    &self.vectors["tok_embeddings.weight"],
                    &x,
                    &emb,
                ],
                &[0, gw, gh],
            );
            drop(emb);
            self.run_prefix_chunk(
                prefix_ids.len(),
                rows,
                total_cap,
                max_slot,
                &x,
                &mut gdp_states,
                &mut sparse_caches,
            );
        }

        let mut img_token_positions = Vec::with_capacity(gh * gw);
        for r in 0..gh {
            for c in 0..gw {
                img_token_positions.push(prefix_ids.len() + r * (gw + 1) + c);
            }
        }

        Ok(NanoAttentionPrefix {
            prefix_len,
            gh,
            gw,
            max_slot,
            max_suffix_len,
            img_token_positions,
            gdp_states,
            sparse_caches,
        })
    }

    /// Probe exact causal MQA (`16` heads) and Indexer (`4` heads) attention from
    /// `suffix_ids` onto the image patches in an immutable [`NanoAttentionPrefix`]
    /// at every `Mixer::Sparse` slot `<= prefix.max_slot`.
    pub fn probe_suffix_attention(
        &self,
        prefix: &NanoAttentionPrefix,
        suffix_ids: &[u32],
        query_ranges: &[Range<usize>],
    ) -> Result<Vec<NanoSparseAttentionMap>> {
        ensure!(!suffix_ids.is_empty(), "suffix_ids must not be empty");
        ensure!(
            suffix_ids.len() <= prefix.max_suffix_len,
            "suffix_ids len {} exceeds prefix max_suffix_len {}",
            suffix_ids.len(),
            prefix.max_suffix_len
        );
        ensure!(
            suffix_ids.iter().all(|&id| (id as usize) < VOCAB),
            "suffix token id out of Nano vocab range"
        );
        ensure!(!query_ranges.is_empty(), "query_ranges must not be empty");
        for qr in query_ranges {
            ensure!(
                !qr.is_empty() && qr.end <= suffix_ids.len(),
                "invalid query_range {:?} for suffix len {}",
                qr,
                suffix_ids.len()
            );
        }

        let rows = suffix_ids.len();
        let total = prefix.prefix_len + rows;
        let g = &self.g;

        // Clone ONLY the tiny Product (GDP) states on device so `prefix` stays immutable.
        let gdp_work: Vec<Option<Vec<Handle>>> = prefix
            .gdp_states
            .iter()
            .map(|opt| {
                opt.as_ref().map(|handles| {
                    handles
                        .iter()
                        .zip(&GDP_STATE_BYTES)
                        .map(|(src, &size)| {
                            let dst = g.buf(size);
                            g.copy_bytes_range(src, 0, &dst, 0, size);
                            dst
                        })
                        .collect()
                })
            })
            .collect();

        let x = g.buf(rows * 3 * 6144);
        let emb = g.buf(rows * 6144);
        let bytes: Vec<u8> = suffix_ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        g.run(
            "embed_rows",
            36,
            rows,
            256,
            &[
                &self.vectors["tok_embeddings.weight"],
                &g.upload(&bytes),
                &x,
                &emb,
            ],
            &[],
        );
        drop(emb);

        let span = Span {
            offset: 0,
            len: rows,
            pos: prefix.prefix_len,
        };
        let mut results = Vec::new();
        let n_img = prefix.gh * prefix.gw;

        for (layer_idx, (i, kind, experts)) in slots().enumerate() {
            if i > prefix.max_slot {
                break;
            }
            let p = format!("layers.{i}");
            let read = |b: &str| {
                self.read(
                    &x,
                    &format!("{p}.{b}_connection.reader.read_logit"),
                    &format!("{p}.{b}_norm.weight"),
                    rows,
                )
            };
            let shortcut = (experts && i < prefix.max_slot).then(|| {
                self.read(
                    &x,
                    &format!("{p}.shortcut_moe_reader.read_logit"),
                    &format!("{p}.shortcut_moe_pre_norm.weight"),
                    rows,
                )
            });

            if kind != Mixer::Dense {
                let h = read("attention");
                let a = format!("{p}.attention");
                if kind == Mixer::Product {
                    let st = gdp_work[layer_idx]
                        .as_deref()
                        .expect("GDP work state");
                    let parts = [(span, st, None)];
                    let y = self.product(&a, &h, &parts, rows);
                    self.write(&x, &format!("{p}.attention_connection.writer"), &y, rows);
                } else {
                    let sc = prefix.sparse_caches[layer_idx]
                        .as_ref()
                        .expect("Sparse cache");
                    let cache = SparseCacheRef {
                        prefix: None,
                        prefix_len: 0,
                        priv_cache: sc,
                    };
                    let parts = [(span, cache)];

                    // 1. Write suffix K/V/IK into [prefix_len..total) and compute MQA Q + Indexer Q/W.
                    let packed = g.pack(&h, rows * 3072, None);
                    self.sparse_cache_only_with_packed(&a, &h, &packed, &parts, rows);
                    let wq =
                        self.project_packed_mxfp8(&format!("{a}.wq"), &packed.0, &packed.1, rows);
                    let iq = self.project_rows(
                        &format!("{a}.indexer.wq_b"),
                        &g.norm(
                            &h,
                            &self.vectors[&format!("{a}.indexer.q_input_norm.weight")],
                            Some(&self.vectors[&format!("{a}.indexer.q_input_norm.bias")]),
                            3072,
                            1,
                            rows,
                        ),
                        rows,
                        false,
                    );
                    let wp =
                        self.project_rows(&format!("{a}.indexer.weights_proj"), &h, rows, false);

                    // 2. Read compact Q/K/IK buffers and compute exact causal attention maps.
                    let wq_f = read_bf16_vec(g, &wq, rows * MQA_HEADS * MQA_HEAD_DIM, "wq")?;
                    let iq_f = read_bf16_vec(g, &iq, rows * INDEXER_HEADS * INDEXER_DIM, "iq")?;
                    let wp_f = read_bf16_vec(g, &wp, rows * INDEXER_HEADS, "wp")?;

                    let kv_raw = g
                        .0
                        .read_one(sc[2].clone())
                        .map_err(|e| anyhow::anyhow!("read Nano kv cache: {e:?}"))?;
                    let ik_code_raw = g
                        .0
                        .read_one(sc[0].clone())
                        .map_err(|e| anyhow::anyhow!("read Nano ik_code: {e:?}"))?;
                    let ik_scale_raw = g
                        .0
                        .read_one(sc[1].clone())
                        .map_err(|e| anyhow::anyhow!("read Nano ik_scale: {e:?}"))?;

                    // Decode exact E4M3 keys [0..total) for MQA (d=256) and Indexer (d=128).
                    let mut k_f = vec![0.0f32; total * MQA_HEAD_DIM];
                    for pos in 0..total {
                        let base = pos * 528;
                        let s0 = f32::from_le_bytes(
                            kv_raw[base + 128..base + 132].try_into().unwrap(),
                        );
                        for d in 0..128 {
                            k_f[pos * MQA_HEAD_DIM + d] = decode_e4m3_f32(kv_raw[base + d]) * s0;
                        }
                        let g1 = base + 132;
                        let s1 =
                            f32::from_le_bytes(kv_raw[g1 + 128..g1 + 132].try_into().unwrap());
                        for d in 0..128 {
                            k_f[pos * MQA_HEAD_DIM + 128 + d] =
                                decode_e4m3_f32(kv_raw[g1 + d]) * s1;
                        }
                    }
                    let mut ik_f = vec![0.0f32; total * INDEXER_DIM];
                    for pos in 0..total {
                        let s = f32::from_le_bytes(
                            ik_scale_raw[pos * 4..pos * 4 + 4].try_into().unwrap(),
                        );
                        let base = pos * 128;
                        for d in 0..128 {
                            ik_f[pos * INDEXER_DIM + d] =
                                decode_e4m3_f32(ik_code_raw[base + d]) * s;
                        }
                    }

                    let mut mqa_per_head = Vec::with_capacity(query_ranges.len());
                    let mut mqa_head_img_mass = Vec::with_capacity(query_ranges.len());
                    let mut mqa_head_full_sum = Vec::with_capacity(query_ranges.len());
                    let mut indexer_softmax = Vec::with_capacity(query_ranges.len());
                    let mut indexer_raw = Vec::with_capacity(query_ranges.len());

                    let mut scores_buf = vec![0.0f32; total];
                    for qr in query_ranges {
                        let q_cnt = qr.len() as f32;
                        let mut h_maps = vec![vec![0.0f32; n_img]; MQA_HEADS];
                        let mut h_img_sum = vec![0.0f32; MQA_HEADS];
                        let mut h_full_sum = vec![0.0f32; MQA_HEADS];
                        let mut idx_sm_map = vec![0.0f32; n_img];
                        let mut idx_raw_map = vec![0.0f32; n_img];

                        for q_rel in qr.clone() {
                            let n_keys = prefix.prefix_len + q_rel + 1;

                            // MQA 16 heads (exact causal softmax over [0..n_keys], scale 1/16)
                            for head in 0..MQA_HEADS {
                                let q_vec = &wq_f[(q_rel * MQA_HEADS + head) * MQA_HEAD_DIM..]
                                    [..MQA_HEAD_DIM];
                                let mut mx = f32::NEG_INFINITY;
                                for j in 0..n_keys {
                                    let k_vec = &k_f[j * MQA_HEAD_DIM..][..MQA_HEAD_DIM];
                                    let mut dot = 0.0f32;
                                    for d in 0..MQA_HEAD_DIM {
                                        dot += q_vec[d] * k_vec[d];
                                    }
                                    let sc_val = dot * (1.0f32 / 16.0f32);
                                    scores_buf[j] = sc_val;
                                    if sc_val > mx {
                                        mx = sc_val;
                                    }
                                }
                                let mut denom = 0.0f32;
                                for j in 0..n_keys {
                                    let e = (scores_buf[j] - mx).exp();
                                    scores_buf[j] = e;
                                    denom += e;
                                }
                                let inv = if denom > 0.0 { 1.0f32 / denom } else { 0.0f32 };
                                let mut full_s = 0.0f32;
                                for j in 0..n_keys {
                                    scores_buf[j] *= inv;
                                    full_s += scores_buf[j];
                                }
                                h_full_sum[head] += full_s / q_cnt;
                                let mut img_s = 0.0f32;
                                for (patch_i, &tok_pos) in
                                    prefix.img_token_positions.iter().enumerate()
                                {
                                    let p_val = scores_buf[tok_pos];
                                    h_maps[head][patch_i] += p_val / q_cnt;
                                    img_s += p_val;
                                }
                                h_img_sum[head] += img_s / q_cnt;
                            }

                            // Indexer 4 heads: sum_{ih} wp[q, ih] * ReLU(iq[q, ih] · ik[j])
                            let mut mx_idx = f32::NEG_INFINITY;
                            for j in 0..n_keys {
                                let ik_vec = &ik_f[j * INDEXER_DIM..][..INDEXER_DIM];
                                let mut acc = 0.0f32;
                                for ih in 0..INDEXER_HEADS {
                                    let iq_vec = &iq_f[(q_rel * INDEXER_HEADS + ih) * INDEXER_DIM..]
                                        [..INDEXER_DIM];
                                    let w_val = wp_f[q_rel * INDEXER_HEADS + ih];
                                    let mut dot = 0.0f32;
                                    for d in 0..INDEXER_DIM {
                                        dot += iq_vec[d] * ik_vec[d];
                                    }
                                    acc += w_val * dot.max(0.0);
                                }
                                scores_buf[j] = acc;
                                if acc > mx_idx {
                                    mx_idx = acc;
                                }
                            }
                            for (patch_i, &tok_pos) in
                                prefix.img_token_positions.iter().enumerate()
                            {
                                idx_raw_map[patch_i] += scores_buf[tok_pos] / q_cnt;
                            }
                            let mut denom_i = 0.0f32;
                            for j in 0..n_keys {
                                let e = (scores_buf[j] - mx_idx).exp();
                                scores_buf[j] = e;
                                denom_i += e;
                            }
                            let inv_i = if denom_i > 0.0 {
                                1.0f32 / denom_i
                            } else {
                                0.0f32
                            };
                            for (patch_i, &tok_pos) in
                                prefix.img_token_positions.iter().enumerate()
                            {
                                idx_sm_map[patch_i] += (scores_buf[tok_pos] * inv_i) / q_cnt;
                            }
                        }

                        mqa_per_head.push(h_maps);
                        mqa_head_img_mass.push(h_img_sum);
                        mqa_head_full_sum.push(h_full_sum);
                        indexer_softmax.push(idx_sm_map);
                        indexer_raw.push(idx_raw_map);
                    }

                    results.push(NanoSparseAttentionMap {
                        slot: i,
                        gh: prefix.gh,
                        gw: prefix.gw,
                        mqa_per_head,
                        mqa_head_img_mass,
                        mqa_head_full_sum,
                        indexer_softmax,
                        indexer_raw,
                    });

                    // 3. Only finish attend/wo/write if another layer follows `i`.
                    if i < prefix.max_slot {
                        let y = g.buf(rows * 8192);
                        let dummy_ids = g.buf(4);
                        let kernel = if rows >= 8 { "attend_mqa8" } else { "attend" };
                        let gx = if rows >= 8 { 2 } else { 16 };
                        g.run(
                            kernel,
                            gx,
                            rows,
                            256,
                            &[&wq, &sc[2], &sc[2], &dummy_ids, &y],
                            &[prefix.prefix_len, 0, 0, 0, 0],
                        );
                        let y_out = self.project_rows(&format!("{a}.wo"), &y, rows, false);
                        self.write(
                            &x,
                            &format!("{p}.attention_connection.writer"),
                            &y_out,
                            rows,
                        );
                    }
                }
            }
            if i < prefix.max_slot && (kind == Mixer::Dense || experts) {
                let h = read("ffn");
                let y = if let Some(s) = shortcut {
                    self.moe(&p, &s, &h, rows)
                } else {
                    let h = self.project_rows(&format!("{p}.ffn.ffn.w1"), &h, rows, true);
                    self.project_rows(&format!("{p}.ffn.ffn.w2"), &h, rows, false)
                };
                self.write(&x, &format!("{p}.ffn_connection.writer"), &y, rows);
            }
        }

        drop(gdp_work);
        Ok(results)
    }

    /// Download projected Pixtral visual features (`[n_tokens, HIDDEN]` BF16) to host `f32`
    /// for CPU-side exposure-invariant `NoveltyGate` cosine-distance checks.
    pub fn download_image_features_f32(
        &self,
        image_features: &Handle,
        n_tokens: usize,
    ) -> Result<Vec<f32>> {
        read_bf16_vec(&self.g, image_features, n_tokens * super::super::visual_memory::NANO_VISUAL_HIDDEN, "image_features")
    }

    /// One-shot convenience wrapper around [`Self::capture_image_attention_prefix`]
    /// and [`Self::probe_suffix_attention`].
    pub fn probe_image_attention_prefix(
        &self,
        prefix_ids: &[u32],
        image_features: &Handle,
        gh: usize,
        gw: usize,
        suffix_ids: &[u32],
        query_ranges: &[Range<usize>],
        max_slot: usize,
    ) -> Result<Vec<NanoSparseAttentionMap>> {
        let prefix = self.capture_image_attention_prefix(
            prefix_ids,
            image_features,
            gh,
            gw,
            max_slot,
            suffix_ids.len(),
        )?;
        self.probe_suffix_attention(&prefix, suffix_ids, query_ranges)
    }
}


/// Sum the 3x3 patch neighborhood mass centered on the peak patch of a `[gh * gw]` map.
pub fn box3x3_mass(map: &[f32], gh: usize, gw: usize) -> f32 {
    if map.is_empty() || gh == 0 || gw == 0 {
        return 0.0;
    }
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in map.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    let br = (best_i / gw) as isize;
    let bc = (best_i % gw) as isize;
    let mut sum = 0.0f32;
    for dr in -1..=1 {
        for dc in -1..=1 {
            let rr = br + dr;
            let cc = bc + dc;
            if rr >= 0 && rr < gh as isize && cc >= 0 && cc < gw as isize {
                sum += map[rr as usize * gw + cc as usize];
            }
        }
    }
    sum
}

/// Sum of the `k` largest finite patch attention weights anywhere in `map`.
///
/// Unlike [`box3x3_mass`], which clips to 4 cells at a corner and 6 cells at an edge,
/// `top_k_mass(map, 9)` always sums 9 patches with zero border clipping.
pub fn top_k_mass(map: &[f32], k: usize) -> f32 {
    if k == 0 || map.is_empty() {
        return 0.0;
    }
    let mut vals: Vec<f32> = map.iter().copied().filter(|v| v.is_finite()).collect();
    vals.sort_by(|a, b| b.total_cmp(a));
    vals.into_iter().take(k).sum()
}

/// Average unnormalized causal MQA patch maps and total image-patch probability mass
/// across a named list of `(physical_slot, mqa_head)` pairs for `query_idx`.
///
/// Preserves full causal probability mass before any patch-only renormalization so
/// downstream callers can gate absent targets cleanly on `mean_img_mass`.
pub fn mean_head_cluster(
    maps: &[NanoSparseAttentionMap],
    heads: &[(usize, usize)],
    query_idx: usize,
) -> Result<(Vec<f32>, f32)> {
    ensure!(!heads.is_empty(), "head cluster must be non-empty");
    ensure!(!maps.is_empty(), "sparse attention maps must be non-empty");
    let gh = maps[0].gh;
    let gw = maps[0].gw;
    let np = gh * gw;
    let mut out = vec![0.0f32; np];
    let mut img_mass = 0.0f32;
    let inv = 1.0f32 / heads.len() as f32;
    for &(slot, head) in heads {
        let m = maps
            .iter()
            .find(|m| m.slot == slot)
            .ok_or_else(|| anyhow::anyhow!("missing sparse attention slot {slot}"))?;
        ensure!(
            m.gh == gh && m.gw == gw,
            "mismatched patch grid at slot {slot}: {}x{} vs {gh}x{gw}",
            m.gh,
            m.gw
        );
        let per_head = m
            .mqa_per_head
            .get(query_idx)
            .ok_or_else(|| anyhow::anyhow!("query_idx {query_idx} out of range"))?;
        let h_map = per_head
            .get(head)
            .ok_or_else(|| anyhow::anyhow!("mqa head {head} out of range"))?;
        for i in 0..np {
            out[i] += h_map[i] * inv;
        }
        img_mass += m.mqa_head_img_mass[query_idx][head] * inv;
    }
    Ok((out, img_mass))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_decode_matches_fp8_e4m3fn_reference_values() {
        assert_eq!(decode_e4m3_f32(0x00), 0.0);
        assert_eq!(decode_e4m3_f32(0x80), -0.0);
        // 1.0 = exp 7 (0111), mant 0 (000) -> 0x38
        assert!((decode_e4m3_f32(0x38) - 1.0).abs() < 1e-7);
        assert!((decode_e4m3_f32(0xB8) + 1.0).abs() < 1e-7);
        // 1.5 = exp 7, mant 4 -> 0x3C
        assert!((decode_e4m3_f32(0x3C) - 1.5).abs() < 1e-7);
        // Max normal = exp 15, mant 6 -> 0x7E = 1.75 * 2^8 = 448.0
        assert!((decode_e4m3_f32(0x7E) - 448.0).abs() < 1e-5);
        // Smallest subnormal = 0x01 = 2^-9
        assert!((decode_e4m3_f32(0x01) - (1.0 / 512.0)).abs() < 1e-9);
        // NaN (0x7F / 0xFF) decodes safely to 0.0
        assert_eq!(decode_e4m3_f32(0x7F), 0.0);
        assert_eq!(decode_e4m3_f32(0xFF), 0.0);
    }

    #[test]
    fn causal_lag_and_centroid_readouts_behave_cleanly() {
        let mut grid = vec![0.0f32; 12]; // 3x4
        grid[5] = 0.8; // row 1, col 1
        grid[6] = 0.4; // row 1, col 2
        let (u, v) = argmax_uv(&grid, 3, 4);
        assert!((u - 0.375).abs() < 1e-6 && (v - 0.5).abs() < 1e-6);
        let (cu, cv) = centroid3x3_uv(&grid, 3, 4);
        assert!(cu > u && (cv - 0.5).abs() < 1e-6);
        let shifted = shift_causal_lag_1(&grid);
        assert_eq!(shifted[4], 0.8);
        assert_eq!(shifted[5], 0.4);
        assert!((box3x3_mass(&grid, 3, 4) - 1.2).abs() < 1e-6);
        assert!((top_k_mass(&grid, 9) - 1.2).abs() < 1e-6);
        assert!((top_k_mass(&grid, 1) - 0.8).abs() < 1e-6);
        assert_eq!(top_k_mass(&grid, 0), 0.0);
        // Corner target: box3x3 clips to 4 cells while top_k_mass(9) keeps all 9
        let mut mc = vec![0.0f32; 4 * 5];
        for i in 0..9 {
            mc[i] = 0.05;
        }
        mc[0] = 0.20;
        assert!((box3x3_mass(&mc, 4, 5) - (0.20 + 3.0 * 0.05)).abs() < 1e-6);
        assert!((top_k_mass(&mc, 9) - (0.20 + 8.0 * 0.05)).abs() < 1e-6);
    }

    #[test]
    fn mean_head_cluster_preserves_unnormalized_image_mass() {
        let m30 = NanoSparseAttentionMap {
            slot: 30,
            gh: 2,
            gw: 2,
            mqa_per_head: vec![vec![
                vec![0.10, 0.20, 0.05, 0.05], // sum = 0.40
                vec![0.02, 0.50, 0.04, 0.04], // sum = 0.60
            ]],
            mqa_head_img_mass: vec![vec![0.40, 0.60]],
            mqa_head_full_sum: vec![vec![1.0, 1.0]],
            indexer_softmax: vec![vec![0.25; 4]],
            indexer_raw: vec![vec![0.0; 4]],
        };
        let (avg, mass) = mean_head_cluster(&[m30], &[(30, 0), (30, 1)], 0).unwrap();
        assert!((mass - 0.50).abs() < 1e-6);
        assert!((avg[1] - 0.35).abs() < 1e-6);
        assert!((box3x3_mass(&avg, 2, 2) - 0.50).abs() < 1e-6);
    }
}
