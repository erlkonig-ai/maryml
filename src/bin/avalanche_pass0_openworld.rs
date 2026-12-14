//! Horizon `56a947a3` Stage B v3: Unified `(m+1)`-Way Cross-Encoder `[EXTERNAL]` Open-World
//! Binder & Calibrated Abstainer over Frozen Inkling 2 Mini Pass-0 (`open_pass0_only`).
//!
//! Directly tests the open hypothesis from Wiki `60e0e999`:
//! Stage B v2 showed candidate-free `h_call` abstention scores `0.453-0.478` AUROC (inverted sign
//! across crates because e.g. `Pile::close()` is in-crate in `triblespace-core` and external in
//! `faculties`). Putting an explicit `EXTERNAL` slot at the end of the shuffled Top-6 candidate
//! shortlist inside ONE non-sampling Pass-0 prompt makes abstention crate-relative: the `EXTERNAL`
//! token attends to BOTH the verbatim Rust call window AND THIS crate's actual impl candidates.
//!
//! Strictly non-sampling (`MiniModel::open_pass0_only`, `18/48` visits, zero `lm_head`, zero
//! generated tokens), 100% verbatim `naturally_unmentioned == true` windows (`0` `<TYPE>` masks),
//! exact 1:1 method-name-matched `(in_crate, ext)` pairs (`A0 = 0.500` AUROC by construction),
//! strict 3-fold Leave-One-Crate-Out × 3 seeds (`42, 1337, 2026`).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use burn::backend::Autodiff;
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::TensorData;
use burn::tensor::activation::log_softmax;
use mary::model_collection::parse_collection_handle;
use mary::models::inkling::seam::Bk as Inner;
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession};
use serde::Deserialize;
use triblespace::prelude::Id;

type B = Autodiff<Inner>;

const HIDDEN: usize = 2304;
const SHORTLIST_M: usize = 6;
const SLOTS_MAX: usize = SHORTLIST_M + 1; // up to 6 in-crate candidates + 1 EXTERNAL slot
const N_GRAPH_ABS_FEATS: usize = 7;
const SEEDS: [u64; 3] = [42, 1337, 2026];

#[derive(Clone, Debug, Deserialize)]
struct BenchCandidate {
    type_name: String,
    trait_name: Option<String>,
    #[allow(dead_code)]
    arg_arity: usize,
    module_path: String,
    #[allow(dead_code)]
    file_rel: String,
    #[allow(dead_code)]
    line: usize,
    signature: String,
    #[allow(dead_code)]
    is_test_only: bool,
    b_arity_ok: bool,
    b_mod_prox: f64,
    b_coref: usize,
    b_stem_match: f64,
    b_combined: f64,
}

#[derive(Clone, Debug, Deserialize)]
struct BenchItem {
    crate_name: String,
    #[allow(dead_code)]
    category: String,
    #[allow(dead_code)]
    file_rel: String,
    module_path: String,
    #[allow(dead_code)]
    line: usize,
    method_name: String,
    arg_arity: usize,
    recv_text: String,
    #[allow(dead_code)]
    recv_stem: String,
    is_self_recv: bool,
    #[allow(dead_code)]
    is_call_in_test: bool,
    #[allow(dead_code)]
    provenance: String,
    is_external: bool,
    naturally_unmentioned: bool,
    external_recv_type: Option<String>,
    true_type_name: Option<String>,
    true_cand_idx: Option<usize>,
    code_window_raw: String,
    #[allow(dead_code)]
    code_window_masked: String,
    candidates: Vec<BenchCandidate>,
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn next_normal(&mut self, std: f32) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let z0 = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        z0 * std
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn contains_ident_exact(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() || bytes.len() < nb.len() {
        return false;
    }
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0;
    while i + nb.len() <= bytes.len() {
        if &bytes[i..i + nb.len()] == nb {
            let left_ok = i == 0 || !is_id(bytes[i - 1]);
            let right_ok = i + nb.len() == bytes.len() || !is_id(bytes[i + nb.len()]);
            if left_ok && right_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-8);
    v.iter().map(|&x| x / norm).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn compute_auroc(pairs: &[(f64, bool)]) -> f64 {
    let mut pos = 0usize;
    let mut neg = 0usize;
    for &(_, y) in pairs {
        if y {
            pos += 1;
        } else {
            neg += 1;
        }
    }
    if pos == 0 || neg == 0 {
        return 0.5;
    }
    let mut sorted = pairs.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut rank_sum_pos = 0.0f64;
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i + 1;
        while j < sorted.len() && (sorted[j].0 - sorted[i].0).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for k in i..j {
            if sorted[k].1 {
                rank_sum_pos += avg_rank;
            }
        }
        i = j;
    }
    let u = rank_sum_pos - (pos as f64) * ((pos + 1) as f64) / 2.0;
    u / ((pos * neg) as f64)
}

fn recall_at_max_fpr(pairs: &[(f64, bool)], max_fpr: f64) -> f64 {
    let n_pos = pairs.iter().filter(|&&(_, y)| y).count();
    let n_neg = pairs.iter().filter(|&&(_, y)| !y).count();
    if n_pos == 0 || n_neg == 0 {
        return 0.0;
    }
    let mut sorted = pairs.to_vec();
    sorted.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut best_recall = 0.0f64;
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i + 1;
        while j < sorted.len() && (sorted[j].0 - sorted[i].0).abs() <= 1e-12 {
            j += 1;
        }
        for k in i..j {
            if sorted[k].1 {
                tp += 1;
            } else {
                fp += 1;
            }
        }
        let fpr = (fp as f64) / (n_neg as f64);
        if fpr <= max_fpr + 1e-12 {
            best_recall = best_recall.max((tp as f64) / (n_pos as f64));
        }
        i = j;
    }
    best_recall
}

fn graph_abs_features(item: &BenchItem) -> [f32; N_GRAPH_ABS_FEATS] {
    let mut best_i = 0usize;
    let mut best_s = f64::NEG_INFINITY;
    let mut second_s = f64::NEG_INFINITY;
    for (i, c) in item.candidates.iter().enumerate() {
        if c.b_combined > best_s {
            second_s = best_s;
            best_s = c.b_combined;
            best_i = i;
        } else if c.b_combined > second_s {
            second_s = c.b_combined;
        }
    }
    let c = &item.candidates[best_i];
    let margin = if item.candidates.len() >= 2 {
        (best_s - second_s) as f32
    } else {
        0.0
    };
    [
        if c.b_arity_ok { 1.0 } else { 0.0 },
        c.b_mod_prox as f32,
        ((1 + c.b_coref) as f32).ln(),
        c.b_stem_match as f32,
        (best_s as f32) / 10.0,
        margin / 5.0,
        ((item.candidates.len()) as f32).ln(),
    ]
}

fn stratified_matched_pairs(
    items: &[BenchItem],
    crate_name: &str,
    max_pairs: usize,
    seed: u64,
) -> Vec<(usize, usize)> {
    let mut in_by_m: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let mut ex_by_m: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (idx, it) in items.iter().enumerate() {
        if it.crate_name != crate_name || !it.naturally_unmentioned || it.is_self_recv {
            continue;
        }
        if it.candidates.is_empty() {
            continue;
        }
        if it.is_external {
            ex_by_m.entry(it.method_name.as_str()).or_default().push(idx);
        } else if it.true_cand_idx.is_some() {
            in_by_m.entry(it.method_name.as_str()).or_default().push(idx);
        }
    }
    let mut rng = Rng::new(seed);
    let mut shared: Vec<&str> = Vec::new();
    for (&m, iv) in &mut in_by_m {
        if let Some(ev) = ex_by_m.get_mut(m) {
            if !iv.is_empty() && !ev.is_empty() {
                rng.shuffle(iv);
                rng.shuffle(ev);
                shared.push(m);
            }
        }
    }
    let mut pos: HashMap<&str, usize> = shared.iter().map(|&k| (k, 0)).collect();
    let mut out = Vec::with_capacity(max_pairs);
    loop {
        let mut added = false;
        for &m in &shared {
            if out.len() >= max_pairs {
                break;
            }
            let p = pos[m];
            let iv = &in_by_m[m];
            let ev = &ex_by_m[m];
            if p < iv.len() && p < ev.len() {
                out.push((iv[p], ev[p]));
                pos.insert(m, p + 1);
                added = true;
            }
        }
        if !added || out.len() >= max_pairs {
            break;
        }
    }
    out
}

fn build_shuffled_shortlist(item: &BenchItem, item_seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..item.candidates.len()).collect();
    order.sort_by(|&a, &b| {
        item.candidates[b]
            .b_combined
            .partial_cmp(&item.candidates[a].b_combined)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.truncate(SHORTLIST_M);
    let mut rng = Rng::new(item_seed);
    rng.shuffle(&mut order);
    order
}

fn format_cross_prefix(item: &BenchItem) -> String {
    format!(
        "[RUST METHOD CALL]\nmodule: {}\ncall: {}.{}({} args)\n{}\n[CANDIDATE IMPLS]",
        item.module_path, item.recv_text, item.method_name, item.arg_arity, item.code_window_raw
    )
}

fn format_cross_cand_line(c: &BenchCandidate) -> String {
    let tr = match &c.trait_name {
        Some(t) => format!(", impl {t}"),
        None => String::new(),
    };
    format!(
        "\n- {} ({}{}): {} [END]",
        c.type_name, c.module_path, tr, c.signature
    )
}

const EXTERNAL_LINE: &str =
    "\n- EXTERNAL (receiver type is from std or an external crate, not one of the impls listed above) [END]";

struct AdamState {
    m: Tensor<Inner, 2>,
    v: Tensor<Inner, 2>,
}

struct AdamW {
    states: HashMap<String, AdamState>,
    step: usize,
    b1: f32,
    b2: f32,
    eps: f32,
    wd: f32,
}

impl AdamW {
    fn new(wd: f32) -> Self {
        Self {
            states: HashMap::new(),
            step: 0,
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
            wd,
        }
    }

    fn step_param(
        &mut self,
        name: &str,
        lr: f32,
        p: Tensor<Inner, 2>,
        g: Tensor<Inner, 2>,
    ) -> Tensor<Inner, 2> {
        let dims = p.dims();
        let dev = p.device();
        let s = self.states.entry(name.to_owned()).or_insert_with(|| AdamState {
            m: Tensor::zeros(dims, &dev),
            v: Tensor::zeros(dims, &dev),
        });
        s.m = s.m.clone() * self.b1 + g.clone() * (1.0 - self.b1);
        s.v = s.v.clone() * self.b2 + g.clone() * g * (1.0 - self.b2);
        let t = self.step as f32 + 1.0;
        let mh = s.m.clone() / (1.0 - self.b1.powf(t));
        let vh = s.v.clone() / (1.0 - self.b2.powf(t));
        let update = mh / (vh.sqrt() + self.eps);
        p.clone() * (1.0 - lr * self.wd) - update * lr
    }

    fn advance(&mut self) {
        self.step += 1;
    }
}

fn rand_tensor_2d(rows: usize, cols: usize, std: f32, rng: &mut Rng, dev: &CudaDevice) -> Tensor<Inner, 2> {
    let mut data = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        data.push(rng.next_normal(std));
    }
    Tensor::<Inner, 2>::from_data(TensorData::new(data, [rows, cols]), dev)
}

#[derive(Clone)]
struct OpenWorldItem {
    is_external: bool,
    /// `Some(slot < m)` for in-crate target inside Top-6 shortlist; `Some(m)` for external; `None` if in-crate missed Top-6.
    target_slot: Option<usize>,
    /// True iff `B3`'s top-1 candidate is the true in-crate candidate (for in-crate items).
    b3_top1_ok: bool,
    /// Max B3 score across all candidates.
    max_b3: f64,
    /// 7 graph abstention features.
    graph_abs: [f32; N_GRAPH_ABS_FEATS],
    /// Candidate `[END]` Pass-0 embeddings (`len = m <= 6`).
    cand_embs: Vec<Vec<f32>>,
    /// Trailing `EXTERNAL [END]` Pass-0 embedding (`[2304]`).
    ext_emb: Vec<f32>,
}

/// Unified `(m+1)`-way open-world Cross-Encoder weights:
///   - In-crate candidate `c < m` logit = `dot(w_cand, cand_embs[c])`
///   - `EXTERNAL` slot `m` logit        = `dot(w_ext, ext_emb) + b_ext`
struct UnifiedWeights {
    w_cand: Vec<f32>,
    w_ext: Vec<f32>,
    b_ext: f32,
}

fn train_unified_openworld_gpu(
    items: &[OpenWorldItem],
    seed: u64,
    epochs: usize,
    lr_init: f32,
    wd: f32,
    dev: &CudaDevice,
) -> UnifiedWeights {
    let valid: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(i, it)| it.target_slot.map(|_| i))
        .collect();
    let mut rng = Rng::new(seed);
    let std = (1.0 / HIDDEN as f32).sqrt() * 0.1;
    let mut w_cand = rand_tensor_2d(HIDDEN, 1, std, &mut rng, dev);
    let mut w_ext = rand_tensor_2d(HIDDEN, 1, std, &mut rng, dev);
    let mut b_ext = Tensor::<Inner, 2>::zeros([1, 1], dev);
    let mut opt = AdamW::new(wd);
    let batch_size = 64usize;
    let mut order = valid;

    for ep in 0..epochs {
        rng.shuffle(&mut order);
        let progress = (ep as f32) / (epochs.max(1) as f32);
        let lr = lr_init * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));
        for chunk in order.chunks(batch_size) {
            let bsz = chunk.len();
            let mut bx_cand = vec![0.0f32; bsz * SHORTLIST_M * HIDDEN];
            let mut bx_ext = vec![0.0f32; bsz * HIDDEN];
            let mut bmask = vec![-1e4f32; bsz * SLOTS_MAX];
            let mut btarg = vec![0.0f32; bsz * SLOTS_MAX];

            for (bi, &idx) in chunk.iter().enumerate() {
                let it = &items[idx];
                let m = it.cand_embs.len();
                for ci in 0..m {
                    bmask[bi * SLOTS_MAX + ci] = 0.0;
                    let off = (bi * SHORTLIST_M + ci) * HIDDEN;
                    bx_cand[off..off + HIDDEN].copy_from_slice(&it.cand_embs[ci]);
                }
                // External slot is placed at fixed column `SHORTLIST_M` (index 6)
                bmask[bi * SLOTS_MAX + SHORTLIST_M] = 0.0;
                bx_ext[bi * HIDDEN..(bi + 1) * HIDDEN].copy_from_slice(&it.ext_emb);
                let ts = it.target_slot.unwrap();
                let col = if ts == m { SHORTLIST_M } else { ts };
                btarg[bi * SLOTS_MAX + col] = 1.0;
            }

            let t_cand = Tensor::<B, 2>::from_inner(Tensor::<Inner, 2>::from_data(
                TensorData::new(bx_cand, [bsz * SHORTLIST_M, HIDDEN]),
                dev,
            ));
            let t_ext = Tensor::<B, 2>::from_inner(Tensor::<Inner, 2>::from_data(
                TensorData::new(bx_ext, [bsz, HIDDEN]),
                dev,
            ));
            let t_mask = Tensor::<B, 2>::from_inner(Tensor::<Inner, 2>::from_data(
                TensorData::new(bmask, [bsz, SLOTS_MAX]),
                dev,
            ));
            let t_targ = Tensor::<B, 2>::from_inner(Tensor::<Inner, 2>::from_data(
                TensorData::new(btarg, [bsz, SLOTS_MAX]),
                dev,
            ));

            let wc_ad = Tensor::<B, 2>::from_inner(w_cand.clone()).require_grad();
            let we_ad = Tensor::<B, 2>::from_inner(w_ext.clone()).require_grad();
            let be_ad = Tensor::<B, 2>::from_inner(b_ext.clone()).require_grad();

            let s_cand = t_cand.matmul(wc_ad.clone()).reshape([bsz, SHORTLIST_M]);
            let s_ext = t_ext.matmul(we_ad.clone()) + be_ad.clone(); // [bsz, 1]
            let logits = Tensor::cat(vec![s_cand, s_ext], 1) + t_mask;
            let lp = log_softmax(logits, 1);
            let loss = (lp * t_targ).sum_dim(1).neg().mean();
            let grads = loss.backward();
            if let Some(g) = wc_ad.grad(&grads) {
                w_cand = opt.step_param("wc", lr, w_cand, g);
            }
            if let Some(g) = we_ad.grad(&grads) {
                w_ext = opt.step_param("we", lr, w_ext, g);
            }
            if let Some(g) = be_ad.grad(&grads) {
                b_ext = opt.step_param("be", lr, b_ext, g);
            }
            opt.advance();
        }
    }

    UnifiedWeights {
        w_cand: w_cand.into_data().convert::<f32>().to_vec().unwrap(),
        w_ext: w_ext.into_data().convert::<f32>().to_vec().unwrap(),
        b_ext: b_ext.into_data().convert::<f32>().to_vec().unwrap()[0],
    }
}

/// Returns `(log_odds_ext = s_ext - logsumexp(s_cand), best_cand_slot, s_ext - max_cand_score)` per item.
fn score_unified_openworld(w: &UnifiedWeights, items: &[OpenWorldItem]) -> Vec<(f64, usize, f64)> {
    items
        .iter()
        .map(|it| {
            let mut best_ci = 0usize;
            let mut max_c = f64::NEG_INFINITY;
            let mut cs = Vec::with_capacity(it.cand_embs.len());
            for (ci, ce) in it.cand_embs.iter().enumerate() {
                let s = dot(&w.w_cand, ce) as f64;
                if s > max_c {
                    max_c = s;
                    best_ci = ci;
                }
                cs.push(s);
            }
            let lse_c = max_c
                + cs.iter()
                    .map(|&s| (s - max_c).exp())
                    .sum::<f64>()
                    .ln();
            let s_ext = dot(&w.w_ext, &it.ext_emb) as f64 + w.b_ext as f64;
            (s_ext - lse_c, best_ci, s_ext - max_c)
        })
        .collect()
}

fn train_binary_linear_gpu(
    x_train: &[Vec<f32>],
    y_ext: &[bool],
    seed: u64,
    epochs: usize,
    lr_init: f32,
    wd: f32,
    dev: &CudaDevice,
) -> (Vec<f32>, Vec<f32>) {
    let din = x_train[0].len();
    let mut rng = Rng::new(seed);
    let mut w = rand_tensor_2d(din, 2, (1.0 / din as f32).sqrt() * 0.1, &mut rng, dev);
    let mut b = Tensor::<Inner, 2>::zeros([1, 2], dev);
    let mut opt = AdamW::new(wd);
    let mut order: Vec<usize> = (0..x_train.len()).collect();
    let batch_size = 64usize;

    for ep in 0..epochs {
        rng.shuffle(&mut order);
        let progress = (ep as f32) / (epochs.max(1) as f32);
        let lr = lr_init * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));
        for chunk in order.chunks(batch_size) {
            let bsz = chunk.len();
            let mut bx = Vec::with_capacity(bsz * din);
            let mut by = vec![0.0f32; bsz * 2];
            for (bi, &idx) in chunk.iter().enumerate() {
                bx.extend_from_slice(&x_train[idx]);
                by[bi * 2 + if y_ext[idx] { 1 } else { 0 }] = 1.0;
            }
            let tx = Tensor::<B, 2>::from_inner(Tensor::<Inner, 2>::from_data(
                TensorData::new(bx, [bsz, din]),
                dev,
            ));
            let ty = Tensor::<B, 2>::from_inner(Tensor::<Inner, 2>::from_data(
                TensorData::new(by, [bsz, 2]),
                dev,
            ));
            let w_ad = Tensor::<B, 2>::from_inner(w.clone()).require_grad();
            let b_ad = Tensor::<B, 2>::from_inner(b.clone()).require_grad();
            let logits = tx.matmul(w_ad.clone()) + b_ad.clone();
            let lp = log_softmax(logits, 1);
            let loss = (lp * ty).sum_dim(1).neg().mean();
            let grads = loss.backward();
            if let Some(g) = w_ad.grad(&grads) {
                w = opt.step_param("w", lr, w, g);
            }
            if let Some(g) = b_ad.grad(&grads) {
                b = opt.step_param("b", lr, b, g);
            }
            opt.advance();
        }
    }
    (
        w.into_data().convert::<f32>().to_vec().unwrap(),
        b.into_data().convert::<f32>().to_vec().unwrap(),
    )
}

fn score_binary_linear(w: &[f32], b: &[f32], xs: &[Vec<f32>]) -> Vec<f64> {
    let din = xs[0].len();
    xs.iter()
        .map(|x| {
            let mut l0 = b[0] as f64;
            let mut l1 = b[1] as f64;
            for j in 0..din {
                l0 += (x[j] * w[j * 2 + 0]) as f64;
                l1 += (x[j] * w[j * 2 + 1]) as f64;
            }
            l1 - l0 // log-odds of EXTERNAL
        })
        .collect()
}

/// Evaluate binary abstention + end-to-end open-world binding + risk-coverage curve (`@50%, @75%, @100%`).
#[derive(Clone, Copy, Debug)]
struct OpenMetrics {
    auroc: f64,
    bin_acc: f64,
    ext_r5: f64,
    ext_r10: f64,
    e2e_100: f64,
    e2e_75: f64,
    e2e_50: f64,
}

fn eval_openworld(
    ext_logodds: &[f64],
    y_ext: &[bool],
    in_rank_ok: &[bool],
) -> OpenMetrics {
    let n = ext_logodds.len();
    let pairs: Vec<(f64, bool)> = ext_logodds.iter().copied().zip(y_ext.iter().copied()).collect();
    let mut bin_hits = 0usize;
    let mut e2e_hits = 0usize;
    let mut conf_and_ok: Vec<(f64, bool)> = Vec::with_capacity(n);

    for i in 0..n {
        let lo = ext_logodds[i];
        let pred_ext = lo >= 0.0;
        if pred_ext == y_ext[i] {
            bin_hits += 1;
        }
        let ok = if y_ext[i] {
            pred_ext
        } else {
            !pred_ext && in_rank_ok[i]
        };
        if ok {
            e2e_hits += 1;
        }
        conf_and_ok.push((lo.abs(), ok));
    }
    conf_and_ok.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let cov_acc = |frac: f64| -> f64 {
        let k = ((n as f64 * frac).round() as usize).clamp(1, n);
        let hits = conf_and_ok[..k].iter().filter(|&&(_, ok)| ok).count();
        100.0 * hits as f64 / k as f64
    };
    OpenMetrics {
        auroc: compute_auroc(&pairs),
        bin_acc: 100.0 * bin_hits as f64 / n.max(1) as f64,
        ext_r5: 100.0 * recall_at_max_fpr(&pairs, 0.05),
        ext_r10: 100.0 * recall_at_max_fpr(&pairs, 0.10),
        e2e_100: 100.0 * e2e_hits as f64 / n.max(1) as f64,
        e2e_75: cov_acc(0.75),
        e2e_50: cov_acc(0.50),
    }
}

fn mean_std(xs: &[f64]) -> (f64, f64) {
    let m = xs.iter().sum::<f64>() / (xs.len().max(1) as f64);
    let var = xs.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / (xs.len().max(1) as f64);
    (m, var.sqrt())
}

fn main() -> Result<()> {
    let mut bench_path = PathBuf::from(
        "/home/liora/lanes/avalanche-method-bind-20261214/receipts/method_bind_bench_v2.jsonl",
    );
    let mut mini_pile = PathBuf::from("/home/liora/.local/share/triblespace/custody/self.pile");
    let mut mini_col_str =
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".to_string();
    let mut mini_root_hex = "ED50262FB66F0FE619F791BCD176F6DB".to_string();
    let mut max_pairs_per_crate = 200usize;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bench" => {
                i += 1;
                bench_path = PathBuf::from(&args[i]);
            }
            "--mini-pile" => {
                i += 1;
                mini_pile = PathBuf::from(&args[i]);
            }
            "--mini-collection" => {
                i += 1;
                mini_col_str = args[i].clone();
            }
            "--mini-root" => {
                i += 1;
                mini_root_hex = args[i].clone();
            }
            "--max-pairs" => {
                i += 1;
                max_pairs_per_crate = args[i].parse()?;
            }
            other => bail!("unknown arg: {other}"),
        }
        i += 1;
    }

    let t_total = Instant::now();
    println!("=== Horizon 56a947a3 Stage B v3: Unified (m+1)-Way Cross-Encoder [EXTERNAL] Open-World Binder ===");

    let f = File::open(&bench_path).with_context(|| format!("open {}", bench_path.display()))?;
    let mut all_items: Vec<BenchItem> = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        all_items.push(serde_json::from_str(&line)?);
    }

    let crates = [
        "faculties@4792e0f5",
        "triblespace-core@a20d992c",
        "triblespace-net@a20d992c",
    ];

    let mut pairs_by_crate: BTreeMap<&str, Vec<(usize, usize)>> = BTreeMap::new();
    for &cr in &crates {
        let pairs = stratified_matched_pairs(&all_items, cr, max_pairs_per_crate, 20261215);
        for &(i_in, i_ex) in &pairs {
            let it_in = &all_items[i_in];
            let it_ex = &all_items[i_ex];
            ensure!(it_in.method_name == it_ex.method_name);
            ensure!(!contains_ident_exact(&it_in.code_window_raw, it_in.true_type_name.as_deref().unwrap()));
            ensure!(!contains_ident_exact(&it_ex.code_window_raw, it_ex.external_recv_type.as_deref().unwrap()));
        }
        pairs_by_crate.insert(cr, pairs);
    }

    // Open frozen Inkling 2 Mini Pass-0-only
    let dev = CudaDevice::default();
    let t_open = Instant::now();
    let col = parse_collection_handle(&mini_col_str)?;
    let root = Id::from_hex(&mini_root_hex).context("parse mini root id")?;
    let model = Arc::new(MiniModel::open_pass0_only(&mini_pile, col, root)?);
    ensure!(model.config().hidden_size == HIDDEN && !model.has_head());
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    println!(
        "MiniModel::open_pass0_only bound in {:.2}s (18/48 visits, zero lm_head, zero sampling)",
        t_open.elapsed().as_secs_f64()
    );
    std::io::stdout().flush().ok();

    // Extract single-pass Cross-Encoder + [EXTERNAL] span taps for all 1,200 matched calls
    let t_ext = Instant::now();
    let mut ow_by_crate: BTreeMap<&str, Vec<OpenWorldItem>> = BTreeMap::new();
    let mut total_toks = 0usize;
    let mut done = 0usize;
    let total_calls: usize = crates.iter().map(|c| pairs_by_crate[c].len() * 2).sum();

    for &cr in &crates {
        let mut vec_out = Vec::with_capacity(pairs_by_crate[cr].len() * 2);
        let mut in_sl_cnt = 0usize;
        for (pi, &(i_in, i_ex)) in pairs_by_crate[cr].iter().enumerate() {
            for (side, orig_idx) in [i_in, i_ex].into_iter().enumerate() {
                let it = &all_items[orig_idx];
                let shortlist = build_shuffled_shortlist(
                    it,
                    (orig_idx as u64).wrapping_mul(2654435761) ^ ((pi * 2 + side) as u64),
                );
                let prefix_str = format_cross_prefix(it);
                let mut ids = model
                    .content_tokenizer()
                    .encode(prefix_str.as_str(), false)
                    .map_err(|e| anyhow::anyhow!("encode prefix: {e}"))?
                    .get_ids()
                    .to_vec();
                if ids.len() > 360 {
                    ids = ids[ids.len() - 360..].to_vec();
                }
                let mut cand_taps = Vec::with_capacity(shortlist.len());
                for &ci in &shortlist {
                    let cline = format_cross_cand_line(&it.candidates[ci]);
                    let cids = model
                        .content_tokenizer()
                        .encode(cline.as_str(), false)
                        .map_err(|e| anyhow::anyhow!("encode cand: {e}"))?
                        .get_ids()
                        .to_vec();
                    ids.extend_from_slice(&cids);
                    cand_taps.push(ids.len() - 1);
                }
                let eids = model
                    .content_tokenizer()
                    .encode(EXTERNAL_LINE, false)
                    .map_err(|e| anyhow::anyhow!("encode ext: {e}"))?
                    .get_ids()
                    .to_vec();
                ids.extend_from_slice(&eids);
                let ext_tap = ids.len() - 1;
                total_toks += ids.len();

                let h = session.pass0_tap_images(&ids, &[])?;
                let data: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
                let cand_embs: Vec<Vec<f32>> = cand_taps
                    .iter()
                    .map(|&pos| l2_normalize(&data[pos * HIDDEN..(pos + 1) * HIDDEN]))
                    .collect();
                let ext_emb = l2_normalize(&data[ext_tap * HIDDEN..(ext_tap + 1) * HIDDEN]);

                let best_b3_i = it
                    .candidates
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.b_combined.partial_cmp(&b.1.b_combined).unwrap())
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let max_b3 = it.candidates[best_b3_i].b_combined;
                let target_slot = if it.is_external {
                    Some(shortlist.len())
                } else {
                    let sl = it
                        .true_cand_idx
                        .and_then(|ti| shortlist.iter().position(|&ci| ci == ti));
                    if sl.is_some() {
                        in_sl_cnt += 1;
                    }
                    sl
                };
                vec_out.push(OpenWorldItem {
                    is_external: it.is_external,
                    target_slot,
                    b3_top1_ok: !it.is_external && Some(best_b3_i) == it.true_cand_idx,
                    max_b3,
                    graph_abs: graph_abs_features(it),
                    cand_embs,
                    ext_emb,
                });
                done += 1;
                if done % 300 == 0 || done == total_calls {
                    println!(
                        "  Embedded {done}/{total_calls} open-world prompts ({total_toks} tok, {:.0} tok/s)",
                        total_toks as f64 / t_ext.elapsed().as_secs_f64().max(1e-6)
                    );
                    std::io::stdout().flush().ok();
                }
            }
        }
        println!(
            "  {cr}: in-crate Top-6 shortlist recall on matched pairs = {in_sl_cnt}/{} ({:.1}%)",
            pairs_by_crate[cr].len(),
            100.0 * in_sl_cnt as f64 / pairs_by_crate[cr].len() as f64
        );
        ow_by_crate.insert(cr, vec_out);
    }

    drop(session);
    drop(model);

    println!("\n==================================================================================");
    println!("STAGE B v3: CRATE-RELATIVE CROSS-ENCODER [EXTERNAL] OPEN-WORLD ABSTENTION (3 seeds)");
    println!("==================================================================================");

    for &held_crate in &crates {
        let test_items = &ow_by_crate[held_crate];
        let train_crates: Vec<&str> = crates.iter().copied().filter(|&c| c != held_crate).collect();
        let mut train_items: Vec<OpenWorldItem> = Vec::new();
        for &tc in &train_crates {
            train_items.extend(ow_by_crate[tc].iter().cloned());
        }
        let n_tc0 = ow_by_crate[train_crates[0]].len();

        let tr_y: Vec<bool> = train_items.iter().map(|it| it.is_external).collect();
        let te_y: Vec<bool> = test_items.iter().map(|it| it.is_external).collect();
        let te_b3_ok: Vec<bool> = test_items.iter().map(|it| it.b3_top1_ok).collect();
        let tr_g: Vec<Vec<f32>> = train_items.iter().map(|it| it.graph_abs.to_vec()).collect();
        let te_g: Vec<Vec<f32>> = test_items.iter().map(|it| it.graph_abs.to_vec()).collect();
        let tr_ext_h: Vec<Vec<f32>> = train_items.iter().map(|it| it.ext_emb.clone()).collect();
        let te_ext_h: Vec<Vec<f32>> = test_items.iter().map(|it| it.ext_emb.clone()).collect();

        // A1 zero-learning baseline
        let a1_pairs: Vec<(f64, bool)> = test_items.iter().map(|it| (-it.max_b3, it.is_external)).collect();

        let mut a2_ms = Vec::new();
        let mut m3_tap_ms = Vec::new();
        let mut m3_uni_ms = Vec::new();
        let mut m4_fus_ms = Vec::new();

        for &seed in &SEEDS {
            // A2: 7-param Graph logistic
            let (wg, bg) = train_binary_linear_gpu(&tr_g, &tr_y, seed, 60, 5e-2, 1e-2, &dev);
            let s_a2 = score_binary_linear(&wg, &bg, &te_g);
            a2_ms.push(eval_openworld(&s_a2, &te_y, &te_b3_ok));

            // M3_ext_tap: Pass-0 EXTERNAL-slot token probe ONLY (zero graph features!)
            let (we, be) = train_binary_linear_gpu(&tr_ext_h, &tr_y, seed, 50, 1e-2, 0.30, &dev);
            let s_tap = score_binary_linear(&we, &be, &te_ext_h);
            m3_tap_ms.push(eval_openworld(&s_tap, &te_y, &te_b3_ok));

            // M3_unified: Unified (m+1)-way Cross-Encoder {c_0..c_{m-1}, EXTERNAL} ONLY (zero graph features!)
            let w_uni = train_unified_openworld_gpu(&train_items, seed, 50, 1e-2, 0.25, &dev);
            let uni_te = score_unified_openworld(&w_uni, test_items);
            let s_uni: Vec<f64> = uni_te.iter().map(|x| x.0).collect();
            let uni_rank_ok: Vec<bool> = test_items
                .iter()
                .zip(&uni_te)
                .map(|(it, &(_, best_c, _))| !it.is_external && it.target_slot == Some(best_c))
                .collect();
            m3_uni_ms.push(eval_openworld(&s_uni, &te_y, &uni_rank_ok));

            // Strict 2-crate OOF neural logits for 10-param M4 fusion
            let (we0, be0) = train_binary_linear_gpu(&tr_ext_h[n_tc0..], &tr_y[n_tc0..], seed, 50, 1e-2, 0.30, &dev);
            let (we1, be1) = train_binary_linear_gpu(&tr_ext_h[..n_tc0], &tr_y[..n_tc0], seed, 50, 1e-2, 0.30, &dev);
            let mut oof_tap = score_binary_linear(&we0, &be0, &tr_ext_h[..n_tc0]);
            oof_tap.extend(score_binary_linear(&we1, &be1, &tr_ext_h[n_tc0..]));

            let wu0 = train_unified_openworld_gpu(&train_items[n_tc0..], seed, 50, 1e-2, 0.25, &dev);
            let wu1 = train_unified_openworld_gpu(&train_items[..n_tc0], seed, 50, 1e-2, 0.25, &dev);
            let mut oof_uni = score_unified_openworld(&wu0, &train_items[..n_tc0]);
            oof_uni.extend(score_unified_openworld(&wu1, &train_items[n_tc0..]));

            let tr_fus: Vec<Vec<f32>> = (0..train_items.len())
                .map(|i| {
                    let mut v = tr_g[i].clone();
                    v.push(oof_tap[i] as f32);
                    v.push(oof_uni[i].0 as f32);
                    v.push(oof_uni[i].2 as f32);
                    v
                })
                .collect();
            let te_fus: Vec<Vec<f32>> = (0..test_items.len())
                .map(|i| {
                    let mut v = te_g[i].clone();
                    v.push(s_tap[i] as f32);
                    v.push(uni_te[i].0 as f32);
                    v.push(uni_te[i].2 as f32);
                    v
                })
                .collect();
            let (wf, bf) = train_binary_linear_gpu(&tr_fus, &tr_y, seed, 60, 5e-2, 1e-2, &dev);
            let s_fus = score_binary_linear(&wf, &bf, &te_fus);
            m4_fus_ms.push(eval_openworld(&s_fus, &te_y, &te_b3_ok));
        }

        let fmt = |label: &str, ms: &[OpenMetrics]| {
            let (au, aus) = mean_std(&ms.iter().map(|x| x.auroc).collect::<Vec<_>>());
            let (ba, _) = mean_std(&ms.iter().map(|x| x.bin_acc).collect::<Vec<_>>());
            let (r5, _) = mean_std(&ms.iter().map(|x| x.ext_r5).collect::<Vec<_>>());
            let (r10, _) = mean_std(&ms.iter().map(|x| x.ext_r10).collect::<Vec<_>>());
            let (e100, _) = mean_std(&ms.iter().map(|x| x.e2e_100).collect::<Vec<_>>());
            let (e75, _) = mean_std(&ms.iter().map(|x| x.e2e_75).collect::<Vec<_>>());
            let (e50, _) = mean_std(&ms.iter().map(|x| x.e2e_50).collect::<Vec<_>>());
            println!(
                "  {:<30}: AUROC {:.3} ± {:.3} | BinAcc {:5.1}% | ExtR@5% {:5.1}% | ExtR@10% {:5.1}% | E2E@100/75/50%: {:5.1}% / {:5.1}% / {:5.1}%",
                label, au, aus, ba, r5, r10, e100, e75, e50
            );
        };

        println!("\nHeld-Out Crate: {} ({} calls = {} matched pairs)", held_crate, test_items.len(), test_items.len() / 2);
        println!("  A0 Method-Name Prior          : AUROC 0.500 (exact 1:1 matched)");
        println!(
            "  A1 B3 Max-Score (zero-learn)  : AUROC {:.3} | ExtR@5% {:5.1}% | ExtR@10% {:5.1}%",
            compute_auroc(&a1_pairs),
            100.0 * recall_at_max_fpr(&a1_pairs, 0.05),
            100.0 * recall_at_max_fpr(&a1_pairs, 0.10),
        );
        fmt("A2 Graph 7-param (LOCO)", &a2_ms);
        fmt("M3_ext_tap Cross-Enc [EXT] ONLY", &m3_tap_ms);
        fmt("M3_unified (m+1)-way CE ONLY", &m3_uni_ms);
        fmt("M4_unified 10-param OOF Fusion", &m4_fus_ms);
        std::io::stdout().flush().ok();
    }

    println!("\n=== STAGE_B_V3_COMPLETE in {:.1}s ===", t_total.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openworld_risk_coverage_monotonic_on_clean_scores() {
        let lo = vec![3.0, -3.0, 0.1, -0.1];
        let y = vec![true, false, false, true]; // confident ones right, uncertain ones wrong
        let ok = vec![false, true, true, false];
        let m = eval_openworld(&lo, &y, &ok);
        assert!((m.e2e_100 - 50.0).abs() < 1e-9);
        assert!((m.e2e_50 - 100.0).abs() < 1e-9);
    }
}
