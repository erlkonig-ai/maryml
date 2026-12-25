//! Reusable open-world learned-binding, recurrent-pass geometry, strict
//! source-disjoint nested-OOF calibration, and tie-safe conformal evaluation
//! primitives for Inkling 2 Mini + Avalanche graph patterns (`Goal 56a947a3`,
//! Knowledge `d9f750a6`).
//!
//! Pure Rust, zero GPU/Burn dependency: pairs directly with
//! `MiniModel::core_passes_tap` (`inkling2-session`) or any pre-extracted
//! candidate hidden states and 0-GPU TribleSpace graph features.
//!
//! Four reusable building blocks distilled from Stages B through C4:
//! 1. **Pass-depth geometry & zero-label selector** ([`measure_pass_geometry`],
//!    [`recommend_pass_depth`]): exact Gram-matrix Participation Ratio
//!    `PR = (tr(G))^2 / ||G||_F^2`, `within_prompt_cos`, and the Stage C4 `5/5`
//!    zero-label rule (`dw > -0.15 && PR(P2)/PR(P1) > 0.72 => P2 else P1`).
//! 2. **Joint `(m+1)`-way open-world softmax binding head** ([`JointBindingHead`]):
//!    scores `m` candidate bindings plus an explicit `ABSENT` class in one joint
//!    softmax (pure neural, pure graph, or fused), with exact analytical AdamW
//!    gradients, L2 weight decay, and `BND1` binary serialization for pile blobs.
//! 3. **Strict source-disjoint `K >= 3`-way nested OOF** ([`nested_oof_predict`]):
//!    prevents 2-way calibration leakage (Stage C2 `5461e901`) by construction.
//! 4. **Tie-safe (`score > tau`) finite-sample conformal calibration & open-world
//!    evaluation** ([`conformal_threshold_tie_safe`], [`evaluate_binding_predictions`],
//!    [`paired_mcnemar_exact`]).

use anyhow::{Result, bail, ensure};
use std::collections::BTreeMap;

const WIRE_MAGIC: [u8; 4] = *b"BND1";

/// Recurrent loop pass index in Inkling 2 Mini's 3-pass core (`P0`, `P1`, `P2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoopPass {
    P0 = 0,
    P1 = 1,
    P2 = 2,
}

/// Parameter-free geometric summary of one recurrent pass over a prompt batch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassGeometry {
    /// Total candidate vectors examined.
    pub vectors: usize,
    /// Feature dimension.
    pub dim: usize,
    /// Exact Participation Ratio `PR = (tr(C))^2 / tr(C^2)` of the centered
    /// candidate representations (effective dimensionality).
    pub effective_rank: f64,
    /// Mean pairwise cosine similarity among candidates within the same prompt.
    pub within_prompt_cos: f64,
}

/// Output of the Stage C4 zero-label standalone pass-depth selector (`5/5`
/// across `PROSE_LONG`, `PROSE_SHORT`, `CODE_SHORT`, `CODE_LONG`, `GOALS_351`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassRecommendation {
    pub recommended: LoopPass,
    pub p1: PassGeometry,
    pub p2: PassGeometry,
    /// `p2.effective_rank / p1.effective_rank`.
    pub pr_ratio: f64,
    /// `p2.within_prompt_cos - p1.within_prompt_cos`.
    pub delta_within_prompt_cos: f64,
    /// Mean cosine similarity between matched `P1` and `P2` vectors.
    pub cross_pass_cos: f64,
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Compute exact Participation Ratio (`effective_rank`) and mean
/// `within_prompt_cos` for one pass's candidate embeddings grouped by prompt.
///
/// Uses the `N x N` centered Gram matrix `G = X_c X_c^T` so `tr(G)^2 / ||G||_F^2`
/// equals the exact covariance Participation Ratio without allocating `d x d`.
pub fn measure_pass_geometry(prompts: &[Vec<Vec<f32>>]) -> Result<PassGeometry> {
    let mut flat: Vec<&[f32]> = Vec::new();
    let mut dim_opt: Option<usize> = None;
    let mut wcos_sum = 0.0f64;
    let mut wcos_pairs = 0usize;

    for (p_idx, cands) in prompts.iter().enumerate() {
        for (c_idx, v) in cands.iter().enumerate() {
            ensure!(!v.is_empty(), "prompt {p_idx} cand {c_idx} is empty");
            ensure!(
                v.iter().all(|x| x.is_finite()),
                "prompt {p_idx} cand {c_idx} contains non-finite value"
            );
            if let Some(d) = dim_opt {
                ensure!(
                    v.len() == d,
                    "prompt {p_idx} cand {c_idx} dim {} != {d}",
                    v.len()
                );
            } else {
                dim_opt = Some(v.len());
            }
            flat.push(v.as_slice());
        }
        for i in 0..cands.len() {
            for j in (i + 1)..cands.len() {
                wcos_sum += cosine_f32(&cands[i], &cands[j]);
                wcos_pairs += 1;
            }
        }
    }

    let n = flat.len();
    let dim = dim_opt.ok_or_else(|| anyhow::anyhow!("measure_pass_geometry requires >= 1 vector"))?;
    ensure!(n >= 2, "measure_pass_geometry requires >= 2 vectors");

    let mut mean = vec![0.0f64; dim];
    for v in &flat {
        for d in 0..dim {
            mean[d] += f64::from(v[d]);
        }
    }
    let inv_n = 1.0 / (n as f64);
    for m in &mut mean {
        *m *= inv_n;
    }

    let centered: Vec<Vec<f64>> = flat
        .iter()
        .map(|v| (0..dim).map(|d| f64::from(v[d]) - mean[d]).collect())
        .collect();

    let mut tr = 0.0f64;
    let mut frob_sq = 0.0f64;
    for i in 0..n {
        let diag: f64 = centered[i].iter().map(|&x| x * x).sum();
        tr += diag;
        frob_sq += diag * diag;
        for j in (i + 1)..n {
            let g_ij: f64 = centered[i]
                .iter()
                .zip(&centered[j])
                .map(|(&a, &b)| a * b)
                .sum();
            frob_sq += 2.0 * g_ij * g_ij;
        }
    }

    let effective_rank = if frob_sq > 1e-24 {
        (tr * tr) / frob_sq
    } else {
        0.0
    };
    let within_prompt_cos = if wcos_pairs > 0 {
        wcos_sum / (wcos_pairs as f64)
    } else {
        0.0
    };

    Ok(PassGeometry {
        vectors: n,
        dim,
        effective_rank,
        within_prompt_cos,
    })
}

/// Apply the Stage C4 zero-label geometric rule (`dw > -0.15 && PR(P2)/PR(P1) > 0.72 => P2 else P1`)
/// to matched `P1` and `P2` candidate representations.
pub fn recommend_pass_depth(
    p1_prompts: &[Vec<Vec<f32>>],
    p2_prompts: &[Vec<Vec<f32>>],
) -> Result<PassRecommendation> {
    ensure!(
        p1_prompts.len() == p2_prompts.len(),
        "P1/P2 prompt counts differ: {} vs {}",
        p1_prompts.len(),
        p2_prompts.len()
    );
    let p1 = measure_pass_geometry(p1_prompts)?;
    let p2 = measure_pass_geometry(p2_prompts)?;
    ensure!(
        p1.vectors == p2.vectors && p1.dim == p2.dim,
        "P1/P2 shapes differ: ({}, {}) vs ({}, {})",
        p1.vectors,
        p1.dim,
        p2.vectors,
        p2.dim
    );

    let mut xcos_sum = 0.0f64;
    let mut xcos_n = 0usize;
    for (c1, c2) in p1_prompts.iter().zip(p2_prompts) {
        ensure!(c1.len() == c2.len(), "mismatched candidate count within prompt");
        for (v1, v2) in c1.iter().zip(c2) {
            xcos_sum += cosine_f32(v1, v2);
            xcos_n += 1;
        }
    }
    let cross_pass_cos = if xcos_n > 0 {
        xcos_sum / (xcos_n as f64)
    } else {
        0.0
    };
    let pr_ratio = if p1.effective_rank > 1e-12 {
        p2.effective_rank / p1.effective_rank
    } else {
        0.0
    };
    let delta_within_prompt_cos = p2.within_prompt_cos - p1.within_prompt_cos;
    let recommended = if delta_within_prompt_cos > -0.15 && pr_ratio > 0.72 {
        LoopPass::P2
    } else {
        LoopPass::P1
    };

    Ok(PassRecommendation {
        recommended,
        p1,
        p2,
        pr_ratio,
        delta_within_prompt_cos,
        cross_pass_cos,
    })
}

/// One candidate binding in a prompt, carrying optional neural hidden state `neural`
/// and optional 0-GPU TribleSpace graph features `graph`.
#[derive(Clone, Debug)]
pub struct BindingCandidate {
    pub neural: Vec<f32>,
    pub graph: Vec<f32>,
}

/// One open-world binding example belonging to `source_group` (e.g. file or
/// document ID, kept strictly disjoint across train/calibration/test folds).
#[derive(Clone, Debug)]
pub struct BindingExample {
    pub source_group: u64,
    pub candidates: Vec<BindingCandidate>,
    /// `Some(i)` when candidate `i` is the true target; `None` when the true
    /// target is `ABSENT` from the shortlist / catalog.
    pub target: Option<usize>,
}

/// Hyperparameters for training [`JointBindingHead`] via deterministic AdamW.
#[derive(Clone, Copy, Debug)]
pub struct BindingTrainConfig {
    pub lr: f64,
    pub weight_decay: f64,
    pub epochs: usize,
    pub seed: u64,
}

impl Default for BindingTrainConfig {
    fn default() -> Self {
        Self {
            lr: 5e-2,
            weight_decay: 0.25,
            epochs: 120,
            seed: 0x56A9_47A3,
        }
    }
}

/// Prediction emitted by [`JointBindingHead::predict`] for one open-world prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct BindingPrediction {
    /// Candidate probabilities (`len == candidates.len()`).
    pub candidate_probs: Vec<f64>,
    /// Probability assigned to the explicit open-world `ABSENT` class.
    pub absent_prob: f64,
    /// Argmax candidate index (ignoring `ABSENT`), if `candidates` is non-empty.
    pub best_candidate: Option<usize>,
    /// Probability `candidate_probs[best_candidate]` (or `0.0` if empty).
    pub best_prob: f64,
    /// `best_prob - second_best_candidate_prob` (or `best_prob` if only 1 candidate).
    pub candidate_margin: f64,
}

/// Single `(m+1)`-way open-world joint softmax head fusing frozen neural candidate
/// vectors (`neural_dim`) with 0-GPU TribleSpace graph features (`graph_dim`) and
/// an explicit `ABSENT` logit (`w_abs^T mean(cand) + b_abs`).
#[derive(Clone, Debug, PartialEq)]
pub struct JointBindingHead {
    neural_dim: usize,
    graph_dim: usize,
    /// Candidate scoring weights `[neural_dim + graph_dim]`.
    w_cand: Vec<f32>,
    b_cand: f32,
    /// Open-world `ABSENT` scoring weights over prompt-pooled features `[neural_dim + graph_dim]`.
    w_abs: Vec<f32>,
    b_abs: f32,
}

impl JointBindingHead {
    pub fn neural_dim(&self) -> usize {
        self.neural_dim
    }

    pub fn graph_dim(&self) -> usize {
        self.graph_dim
    }

    fn feat_dim(&self) -> usize {
        self.neural_dim + self.graph_dim
    }

    fn validate_example_dims(
        neural_dim: usize,
        graph_dim: usize,
        ex: &BindingExample,
    ) -> Result<()> {
        ensure!(
            !ex.candidates.is_empty(),
            "binding example must have at least 1 candidate"
        );
        if let Some(t) = ex.target {
            ensure!(
                t < ex.candidates.len(),
                "target index {t} out of range 0..{}",
                ex.candidates.len()
            );
        }
        for (i, c) in ex.candidates.iter().enumerate() {
            ensure!(
                c.neural.len() == neural_dim && c.graph.len() == graph_dim,
                "candidate {i} dims ({}, {}) != expected ({neural_dim}, {graph_dim})",
                c.neural.len(),
                c.graph.len()
            );
            ensure!(
                c.neural.iter().all(|v| v.is_finite()) && c.graph.iter().all(|v| v.is_finite()),
                "candidate {i} contains non-finite feature"
            );
        }
        Ok(())
    }

    /// Train a joint `(m+1)`-way open-world softmax head on `examples` with
    /// exact analytical full-batch AdamW updates and decoupled L2 weight decay.
    pub fn fit(
        neural_dim: usize,
        graph_dim: usize,
        examples: &[BindingExample],
        cfg: BindingTrainConfig,
    ) -> Result<Self> {
        let fdim = neural_dim + graph_dim;
        ensure!(fdim > 0, "neural_dim + graph_dim must be > 0");
        ensure!(!examples.is_empty(), "fit requires >= 1 training example");
        ensure!(
            cfg.lr.is_finite() && cfg.lr > 0.0 && cfg.weight_decay.is_finite() && cfg.weight_decay >= 0.0,
            "invalid learning rate or weight decay"
        );
        for ex in examples {
            Self::validate_example_dims(neural_dim, graph_dim, ex)?;
        }

        // Pre-pack concatenated candidate features & pooled prompt mean per example.
        let mut packed_cands: Vec<Vec<Vec<f64>>> = Vec::with_capacity(examples.len());
        let mut pooled: Vec<Vec<f64>> = Vec::with_capacity(examples.len());
        for ex in examples {
            let mut ex_feats = Vec::with_capacity(ex.candidates.len());
            let mut mean = vec![0.0f64; fdim];
            for c in &ex.candidates {
                let mut v = Vec::with_capacity(fdim);
                for &x in &c.neural {
                    v.push(f64::from(x));
                }
                for &x in &c.graph {
                    v.push(f64::from(x));
                }
                for d in 0..fdim {
                    mean[d] += v[d];
                }
                ex_feats.push(v);
            }
            let inv_m = 1.0 / (ex.candidates.len() as f64);
            for m in &mut mean {
                *m *= inv_m;
            }
            packed_cands.push(ex_feats);
            pooled.push(mean);
        }

        // Parameters: [w_cand (fdim), b_cand (1), w_abs (fdim), b_abs (1)]
        let n_params = 2 * fdim + 2;
        let mut theta = vec![0.0f64; n_params];
        let mut m1 = vec![0.0f64; n_params];
        let mut m2 = vec![0.0f64; n_params];
        let beta1 = 0.9f64;
        let beta2 = 0.999f64;
        let eps = 1e-8f64;
        let inv_n = 1.0 / (examples.len() as f64);

        let mut grad = vec![0.0f64; n_params];
        for step in 1..=cfg.epochs.max(1) {
            grad.fill(0.0);
            for (ex_i, ex) in examples.iter().enumerate() {
                let m = ex.candidates.len();
                let mut logits = Vec::with_capacity(m + 1);
                let mut max_l = f64::NEG_INFINITY;
                for c_feat in &packed_cands[ex_i] {
                    let mut l = theta[fdim];
                    for d in 0..fdim {
                        l += theta[d] * c_feat[d];
                    }
                    max_l = max_l.max(l);
                    logits.push(l);
                }
                let mut l_abs = theta[2 * fdim + 1];
                for d in 0..fdim {
                    l_abs += theta[fdim + 1 + d] * pooled[ex_i][d];
                }
                max_l = max_l.max(l_abs);
                logits.push(l_abs);

                let mut sum_exp = 0.0f64;
                for l in &mut logits {
                    *l = (*l - max_l).exp();
                    sum_exp += *l;
                }
                let target_cls = ex.target.unwrap_or(m);
                for (c_i, &p_raw) in logits[..m].iter().enumerate() {
                    let p = p_raw / sum_exp;
                    let dl = (p - if c_i == target_cls { 1.0 } else { 0.0 }) * inv_n;
                    grad[fdim] += dl;
                    let c_feat = &packed_cands[ex_i][c_i];
                    for d in 0..fdim {
                        grad[d] += dl * c_feat[d];
                    }
                }
                let p_abs = logits[m] / sum_exp;
                let dl_abs = (p_abs - if target_cls == m { 1.0 } else { 0.0 }) * inv_n;
                grad[2 * fdim + 1] += dl_abs;
                for d in 0..fdim {
                    grad[fdim + 1 + d] += dl_abs * pooled[ex_i][d];
                }
            }

            // L2 penalty on weights only (never on biases).
            for d in 0..fdim {
                grad[d] += cfg.weight_decay * theta[d];
                grad[fdim + 1 + d] += cfg.weight_decay * theta[fdim + 1 + d];
            }

            let bc1 = 1.0 - beta1.powi(step as i32);
            let bc2 = 1.0 - beta2.powi(step as i32);
            for p in 0..n_params {
                m1[p] = beta1 * m1[p] + (1.0 - beta1) * grad[p];
                m2[p] = beta2 * m2[p] + (1.0 - beta2) * grad[p] * grad[p];
                let mh = m1[p] / bc1;
                let vh = m2[p] / bc2;
                theta[p] -= cfg.lr * mh / (vh.sqrt() + eps);
            }
        }

        let _ = cfg.seed; // deterministic full-batch optimization
        Ok(Self {
            neural_dim,
            graph_dim,
            w_cand: theta[0..fdim].iter().map(|&v| v as f32).collect(),
            b_cand: theta[fdim] as f32,
            w_abs: theta[fdim + 1..2 * fdim + 1].iter().map(|&v| v as f32).collect(),
            b_abs: theta[2 * fdim + 1] as f32,
        })
    }

    /// Score one open-world prompt into normalized candidate + `ABSENT` probabilities.
    pub fn predict(&self, candidates: &[BindingCandidate]) -> Result<BindingPrediction> {
        ensure!(!candidates.is_empty(), "predict requires >= 1 candidate");
        let fdim = self.feat_dim();
        let mut mean = vec![0.0f64; fdim];
        let mut logits = Vec::with_capacity(candidates.len() + 1);
        let mut max_l = f64::NEG_INFINITY;

        for (i, c) in candidates.iter().enumerate() {
            ensure!(
                c.neural.len() == self.neural_dim && c.graph.len() == self.graph_dim,
                "candidate {i} dims ({}, {}) != ({}, {})",
                c.neural.len(),
                c.graph.len(),
                self.neural_dim,
                self.graph_dim
            );
            let mut l = f64::from(self.b_cand);
            for d in 0..self.neural_dim {
                let x = f64::from(c.neural[d]);
                ensure!(x.is_finite(), "non-finite neural feature");
                l += f64::from(self.w_cand[d]) * x;
                mean[d] += x;
            }
            for d in 0..self.graph_dim {
                let x = f64::from(c.graph[d]);
                ensure!(x.is_finite(), "non-finite graph feature");
                l += f64::from(self.w_cand[self.neural_dim + d]) * x;
                mean[self.neural_dim + d] += x;
            }
            max_l = max_l.max(l);
            logits.push(l);
        }

        let inv_m = 1.0 / (candidates.len() as f64);
        let mut l_abs = f64::from(self.b_abs);
        for d in 0..fdim {
            l_abs += f64::from(self.w_abs[d]) * (mean[d] * inv_m);
        }
        max_l = max_l.max(l_abs);
        logits.push(l_abs);

        let mut sum_exp = 0.0f64;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            sum_exp += *l;
        }
        let m = candidates.len();
        let candidate_probs: Vec<f64> = logits[..m].iter().map(|&v| v / sum_exp).collect();
        let absent_prob = logits[m] / sum_exp;

        let mut best_i = 0usize;
        let mut best_p = -1.0f64;
        let mut second_p = 0.0f64;
        for (i, &p) in candidate_probs.iter().enumerate() {
            if p > best_p {
                second_p = best_p.max(0.0);
                best_p = p;
                best_i = i;
            } else if p > second_p {
                second_p = p;
            }
        }
        Ok(BindingPrediction {
            candidate_probs,
            absent_prob,
            best_candidate: Some(best_i),
            best_prob: best_p,
            candidate_margin: if m > 1 { best_p - second_p } else { best_p },
        })
    }

    /// Serialize this head into a self-describing `BND1` little-endian binary payload.
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let fdim = self.feat_dim();
        let mut out = Vec::with_capacity(12 + (2 * fdim + 2) * 4);
        out.extend_from_slice(&WIRE_MAGIC);
        out.extend_from_slice(&(self.neural_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.graph_dim as u32).to_le_bytes());
        for &v in &self.w_cand {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.b_cand.to_le_bytes());
        for &v in &self.w_abs {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.b_abs.to_le_bytes());
        out
    }

    /// Deserialize and validate a `BND1` binary payload.
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() >= 12 && bytes[0..4] == WIRE_MAGIC, "invalid BND1 header");
        let neural_dim = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let graph_dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let fdim = neural_dim
            .checked_add(graph_dim)
            .ok_or_else(|| anyhow::anyhow!("dim overflow"))?;
        ensure!(fdim > 0, "BND1 neural_dim + graph_dim must be > 0");
        let expected = 12usize
            .checked_add((2 * fdim + 2).checked_mul(4).ok_or_else(|| anyhow::anyhow!("size overflow"))?)
            .ok_or_else(|| anyhow::anyhow!("size overflow"))?;
        ensure!(
            bytes.len() == expected,
            "BND1 payload len {} != expected {expected}",
            bytes.len()
        );
        let mut floats = Vec::with_capacity(2 * fdim + 2);
        for ch in bytes[12..].chunks_exact(4) {
            let v = f32::from_le_bytes(ch.try_into().unwrap());
            ensure!(v.is_finite(), "BND1 contains non-finite weight");
            floats.push(v);
        }
        Ok(Self {
            neural_dim,
            graph_dim,
            w_cand: floats[0..fdim].to_vec(),
            b_cand: floats[fdim],
            w_abs: floats[fdim + 1..2 * fdim + 1].to_vec(),
            b_abs: floats[2 * fdim + 1],
        })
    }
}

/// Produce strictly source-disjoint out-of-fold predictions across `k_folds >= 3`
/// folds (Stage C2 `5461e901`: eliminates 2-way calibration leakage by construction).
///
/// Every `source_group` is assigned deterministically to one fold; each fold's
/// predictions come solely from a [`JointBindingHead`] trained on the remaining
/// `k_folds - 1` folds.
pub fn nested_oof_predict(
    neural_dim: usize,
    graph_dim: usize,
    examples: &[BindingExample],
    k_folds: usize,
    cfg: BindingTrainConfig,
) -> Result<Vec<BindingPrediction>> {
    ensure!(
        k_folds >= 3,
        "strict nested OOF requires k_folds >= 3 (got {k_folds}) to avoid 2-way calibration leakage"
    );
    let mut unique_groups: Vec<u64> = Vec::new();
    let mut seen_groups: BTreeMap<u64, usize> = BTreeMap::new();
    for ex in examples {
        if !seen_groups.contains_key(&ex.source_group) {
            seen_groups.insert(ex.source_group, 0);
            unique_groups.push(ex.source_group);
        }
    }
    ensure!(
        unique_groups.len() >= k_folds,
        "need at least {k_folds} distinct source_groups, got {}",
        unique_groups.len()
    );
    // Deterministically permute unique source groups by SplitMix64 hash before
    // round-robin fold assignment so periodic group IDs never alias with `k_folds`
    // while every fold stays balanced and strictly source-group-disjoint.
    let mix64 = |mut x: u64| -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    };
    unique_groups.sort_by_key(|&g| (mix64(g), g));
    for (rank, g) in unique_groups.into_iter().enumerate() {
        seen_groups.insert(g, rank % k_folds);
    }

    let mut preds: Vec<Option<BindingPrediction>> = vec![None; examples.len()];
    for fold in 0..k_folds {
        let mut tr = Vec::new();
        let mut va_indices = Vec::new();
        for (idx, ex) in examples.iter().enumerate() {
            let g_fold = seen_groups[&ex.source_group];
            if g_fold == fold {
                va_indices.push(idx);
            } else {
                tr.push(ex.clone());
            }
        }
        ensure!(!tr.is_empty() && !va_indices.is_empty(), "empty fold {fold}");
        let model = JointBindingHead::fit(neural_dim, graph_dim, &tr, cfg)?;
        for idx in va_indices {
            preds[idx] = Some(model.predict(&examples[idx].candidates)?);
        }
    }
    Ok(preds.into_iter().map(|p| p.unwrap()).collect())
}

/// Tie-safe finite-sample split-conformal acceptance threshold (`score > tau`).
///
/// Given calibration negative scores `calib_neg_scores` (non-empty, finite) and
/// target false-positive bound `alpha in (0, 1)`, returns `tau` such that
/// accepting strictly when `score > tau` satisfies the finite-sample guarantee
/// `P(score_new > tau) <= alpha` under exchangeability even when scores contain
/// ties.
pub fn conformal_threshold_tie_safe(calib_neg_scores: &[f64], alpha: f64) -> Result<f64> {
    ensure!(
        !calib_neg_scores.is_empty(),
        "conformal calibration requires >= 1 negative score"
    );
    ensure!(
        alpha.is_finite() && alpha > 0.0 && alpha < 1.0,
        "alpha must be finite in (0, 1), got {alpha}"
    );
    let mut sorted = Vec::with_capacity(calib_neg_scores.len());
    for &s in calib_neg_scores {
        ensure!(s.is_finite(), "non-finite calibration score");
        sorted.push(s);
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let k = (((n + 1) as f64) * (1.0 - alpha)).ceil() as usize;
    if k > n {
        // Impossible to guarantee alpha with this few negatives -> reject all (`+inf`).
        Ok(f64::INFINITY)
    } else {
        Ok(sorted[k.saturating_sub(1)])
    }
}

/// Open-world selective binding evaluation summary (matching Stage C2/C4 tables).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BindingEvalReport {
    pub count: usize,
    pub present_count: usize,
    /// Top-1 accuracy among present examples (`target.is_some()`).
    pub loc_top1: f64,
    /// End-to-end exact accuracy at `100%` coverage (emit best candidate when `best_prob > absent_prob`, else `ABSENT`).
    pub e2e_100: f64,
    /// Selective accuracy among the top `75%` most confident predictions.
    pub e2e_75: f64,
    /// Selective accuracy among the top `50%` most confident predictions.
    pub e2e_50: f64,
    /// Mean negative log-likelihood across all `(m+1)`-way ground-truth classes.
    pub nll: f64,
    /// 10-bin Expected Calibration Error of the predicted top class probability.
    pub ece: f64,
}

/// Evaluate open-world `(m+1)`-way predictions against ground-truth examples.
pub fn evaluate_binding_predictions(
    examples: &[BindingExample],
    preds: &[BindingPrediction],
) -> Result<BindingEvalReport> {
    ensure!(
        examples.len() == preds.len() && !examples.is_empty(),
        "examples and preds must be non-empty and equal length"
    );

    let mut present_n = 0usize;
    let mut loc_ok = 0usize;
    let mut nll_sum = 0.0f64;
    let mut scored: Vec<(f64, bool)> = Vec::with_capacity(examples.len());

    for (ex, pr) in examples.iter().zip(preds) {
        let m = ex.candidates.len();
        ensure!(pr.candidate_probs.len() == m, "candidate prob len mismatch");
        if let Some(t) = ex.target {
            present_n += 1;
            if pr.best_candidate == Some(t) {
                loc_ok += 1;
            }
        }
        let true_p = match ex.target {
            Some(t) => pr.candidate_probs[t],
            None => pr.absent_prob,
        };
        nll_sum += -(true_p.max(1e-12)).ln();

        // Joint (m+1)-way decision: predict best candidate iff best_prob > absent_prob, else ABSENT.
        let (pred_conf, correct) = if pr.best_prob > pr.absent_prob {
            (pr.best_prob, ex.target == pr.best_candidate)
        } else {
            (pr.absent_prob, ex.target.is_none())
        };
        scored.push((pred_conf, correct));
    }

    // 10-bin ECE
    let mut bin_conf = [0.0f64; 10];
    let mut bin_acc = [0.0f64; 10];
    let mut bin_n = [0usize; 10];
    for &(conf, ok) in &scored {
        let b = ((conf * 10.0).floor() as usize).min(9);
        bin_conf[b] += conf;
        bin_acc[b] += if ok { 1.0 } else { 0.0 };
        bin_n[b] += 1;
    }
    let n_f = examples.len() as f64;
    let mut ece = 0.0f64;
    for b in 0..10 {
        if bin_n[b] > 0 {
            let bn = bin_n[b] as f64;
            ece += (bn / n_f) * ((bin_acc[b] / bn) - (bin_conf[b] / bn)).abs();
        }
    }

    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let prefix_acc = |frac: f64| -> f64 {
        let k = ((n_f * frac).round() as usize).clamp(1, scored.len());
        let ok = scored[..k].iter().filter(|&&(_, c)| c).count();
        (ok as f64) / (k as f64)
    };

    Ok(BindingEvalReport {
        count: examples.len(),
        present_count: present_n,
        loc_top1: if present_n > 0 {
            (loc_ok as f64) / (present_n as f64)
        } else {
            0.0
        },
        e2e_100: prefix_acc(1.0),
        e2e_75: prefix_acc(0.75),
        e2e_50: prefix_acc(0.50),
        nll: nll_sum / n_f,
        ece,
    })
}

/// Exact two-sided binomial McNemar p-value for paired discordant wins `a_only`
/// vs `b_only` (`n = a_only + b_only`).
pub fn paired_mcnemar_exact(a_only: usize, b_only: usize) -> f64 {
    let n = a_only + b_only;
    if n == 0 {
        return 1.0;
    }
    let k = a_only.min(b_only);
    // Exact log-space binomial tail: 2 * sum_{i=0..=k} C(n, i) * 2^{-n}.
    let log_half = -(2.0f64.ln());
    let mut log_c = 0.0f64;
    let mut tail = 0.0f64;
    for i in 0..=k {
        if i > 0 {
            log_c += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        tail += (log_c + (n as f64) * log_half).exp();
    }
    (2.0 * tail).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_geometry_and_zero_label_selector_separate_code_and_prose_collapse() {
        // Construct 6 prompts x 3 candidates in 8D:
        // P1: high rank across 4 orthogonal axes, high within-prompt similarity.
        // P2_prose: collapses onto 1 axis (rank drop > 40%, sharp within-prompt decorrelation) -> recommends P1.
        // P2_code: preserves rank (> 80%) and within-prompt structure -> recommends P2.
        let mut p1 = Vec::new();
        let mut p2_prose = Vec::new();
        let mut p2_code = Vec::new();
        for p in 0..6 {
            let mut c1 = Vec::new();
            let mut c2p = Vec::new();
            let mut c2c = Vec::new();
            for j in 0..3 {
                let mut v1 = vec![0.0f32; 8];
                v1[p % 4] = 2.0;
                v1[(p + 1) % 4] = 1.0;
                v1[4 + (j % 4)] = 0.35;
                c1.push(v1.clone());

                let mut vp = vec![0.0f32; 8];
                vp[0] = (j as f32 - 1.0) * 3.0 + (p as f32) * 0.1;
                vp[1] = 0.15 * (p as f32);
                c2p.push(vp);

                let mut vc = v1;
                vc.rotate_left(4); // orthogonal rotation preserving rank & within-prompt structure!
                c2c.push(vc);
            }
            p1.push(c1);
            p2_prose.push(c2p);
            p2_code.push(c2c);
        }

        let rec_prose = recommend_pass_depth(&p1, &p2_prose).unwrap();
        assert_eq!(rec_prose.recommended, LoopPass::P1, "prose collapse must pick P1: {rec_prose:?}");
        assert!(rec_prose.pr_ratio < 0.72);

        let rec_code = recommend_pass_depth(&p1, &p2_code).unwrap();
        assert_eq!(rec_code.recommended, LoopPass::P2, "code rank-preserving rotation must pick P2: {rec_code:?}");
        assert!(rec_code.pr_ratio > 0.95);
    }

    #[test]
    fn joint_binding_head_trains_serializes_nested_oof_and_conformal_tie_safe() {
        // 30 source-disjoint open-world examples (20 present, 10 ABSENT), 3 candidates each.
        let mut examples = Vec::new();
        for g in 0..30u64 {
            let absent = g % 3 == 2;
            let true_i = (g as usize) % 3;
            let mut cands = Vec::new();
            for i in 0..3 {
                let is_pos = !absent && i == true_i;
                let neural = if is_pos {
                    vec![1.4, -0.8, 0.3, 0.1]
                } else if absent {
                    vec![-1.2, 0.9, -0.4, 0.2]
                } else {
                    vec![-0.6, 0.5, -0.2, 0.0]
                };
                let graph = if is_pos { vec![1.0, 0.8] } else { vec![0.0, 0.1] };
                cands.push(BindingCandidate { neural, graph });
            }
            examples.push(BindingExample {
                source_group: g,
                candidates: cands,
                target: (!absent).then_some(true_i),
            });
        }

        // 1. Strict 3-way nested OOF refuses k_folds < 3 and succeeds at k_folds = 3.
        let test_cfg = BindingTrainConfig {
            weight_decay: 0.01,
            ..BindingTrainConfig::default()
        };
        assert!(nested_oof_predict(4, 2, &examples, 2, test_cfg).is_err());
        let oof = nested_oof_predict(4, 2, &examples, 3, test_cfg).unwrap();
        let eval = evaluate_binding_predictions(&examples, &oof).unwrap();
        assert!(eval.loc_top1 > 0.95 && eval.e2e_100 > 0.95, "unexpected eval: {eval:?}");
        assert!(eval.e2e_50 >= eval.e2e_100 - 1e-9);
        assert!(eval.nll < 0.25 && eval.ece < 0.15);

        // 2. BND1 serialization round-trips bit-exact.
        let head = JointBindingHead::fit(4, 2, &examples, BindingTrainConfig::default()).unwrap();
        let bytes = head.to_le_bytes();
        let reloaded = JointBindingHead::from_le_bytes(&bytes).unwrap();
        assert_eq!(head, reloaded);

        // 3. Tie-safe conformal threshold: all tied at 0.50 -> tau = 0.50, strict `score > tau` gives 0% FPR!
        let tied_negs = vec![0.50; 20];
        let tau = conformal_threshold_tie_safe(&tied_negs, 0.10).unwrap();
        assert_eq!(tau, 0.50);
        let fp = tied_negs.iter().filter(|&&s| s > tau).count();
        assert_eq!(fp, 0, "strict > tau must keep tied negatives at 0% FPR");

        // 4. Exact paired McNemar sanity check.
        assert!((paired_mcnemar_exact(10, 10) - 1.0).abs() < 1e-12);
        assert!(paired_mcnemar_exact(20, 2) < 0.001);
    }
}
