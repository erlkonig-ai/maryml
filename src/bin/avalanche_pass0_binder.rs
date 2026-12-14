//! Horizon `56a947a3` Stage B v2: Cross-Encoder Frozen Inkling 2 Mini Pass-0 Method Binder
//! & Two-Stage `Calib-JP-IDK` Open-World Abstainer on Real Rust Code.
//!
//! Strictly non-sampling:
//! - Zero sampled or generated tokens (`MiniModel::open_pass0_only`, `18/48` visits, zero `lm_head`).
//! - Public repository Rust source code only (never any resident's archived turns or KV cache).
//! - Zero synthetic `<TYPE>` masking: strictly `naturally_unmentioned == true` verbatim Rust windows.
//! - Zero method-name shortcut on abstention: exact 1:1 method-name-matched `(in_crate, ext)` pairs
//!   (`A0` method-name prior = `0.500` AUROC by construction).
//! - Strict 3-fold Leave-One-Crate-Out (LOCO) across 3 seeds (`42, 1337, 2026`).
//! - Fixes both Run 1 pathologies cleanly:
//!   1. Replaces Bi-Encoder (37.8-43.1%) with Cross-Encoder span tapping over shuffled Top-6
//!      candidates (`2,304`-param linear head) + 6-param out-of-fold Graph+Neural fusion.
//!   2. Replaces single-stage `alpha=0.70` IDK top-saddle collapse with Two-Stage `Calib-JP-IDK`:
//!      Stage 1 standard CE (`alpha=0.0`) + Stage 2 exact 1-param global-opt scalar `b_idk`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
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
const N_GRAPH_RANK_FEATS: usize = 5;
const N_GRAPH_ABS_FEATS: usize = 7;
const CALIB_ALPHA: f64 = 0.70;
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
    category: String,
    file_rel: String,
    module_path: String,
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

fn graph_rank_features(c: &BenchCandidate) -> [f32; N_GRAPH_RANK_FEATS] {
    [
        if c.b_arity_ok { 1.0 } else { 0.0 },
        c.b_mod_prox as f32,
        ((1 + c.b_coref) as f32).ln(),
        c.b_stem_match as f32,
        if c.is_test_only { 1.0 } else { 0.0 },
    ]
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

fn stratified_sample_indices(
    items: &[BenchItem],
    candidates: &[usize],
    limit: usize,
    seed: u64,
) -> Vec<usize> {
    let mut by_method: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for &idx in candidates {
        by_method
            .entry(items[idx].method_name.as_str())
            .or_default()
            .push(idx);
    }
    let mut rng = Rng::new(seed);
    for v in by_method.values_mut() {
        rng.shuffle(v);
    }
    let keys: Vec<&str> = by_method.keys().copied().collect();
    let mut pos: HashMap<&str, usize> = keys.iter().map(|&k| (k, 0)).collect();
    let mut out = Vec::with_capacity(limit.min(candidates.len()));
    loop {
        let mut added = false;
        for &k in &keys {
            if out.len() >= limit {
                break;
            }
            let p = pos[k];
            let bucket = &by_method[k];
            if p < bucket.len() {
                out.push(bucket[p]);
                pos.insert(k, p + 1);
                added = true;
            }
        }
        if !added || out.len() >= limit {
            break;
        }
    }
    out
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

/// Top-M B3 shortlist indices in SHUFFLED prompt order (so slot index carries 0 signal!).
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

fn format_call_only_prompt(item: &BenchItem) -> String {
    format!(
        "[RUST METHOD CALL]\nmodule: {}\ncall: {}.{}({} args)\n{}\n[IN_CRATE OR EXTERNAL?]",
        item.module_path, item.recv_text, item.method_name, item.arg_arity, item.code_window_raw
    )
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

// =========================================================================
// Lightweight GPU AdamW
// =========================================================================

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

// =========================================================================
// Task 1: Cross-Encoder Linear Span-Tap Scorer (2,304 params!) + OOF 6-param Fusion
// =========================================================================

#[derive(Clone)]
struct CrossItem {
    crate_name: String,
    /// Original candidate indices in shuffled prompt order (`len <= SHORTLIST_M`).
    shortlist: Vec<usize>,
    /// L2-normalized Pass-0 hidden state at each candidate's `[END]` token (`len == shortlist.len()`).
    span_embs: Vec<Vec<f32>>,
    /// Graph features `[5]` for each shortlist candidate.
    graph_feats: Vec<[f32; N_GRAPH_RANK_FEATS]>,
    /// Index inside `shortlist` of the true candidate (`None` if true candidate fell outside Top-6!).
    true_slot: Option<usize>,
}

/// Train a single linear vector `w ∈ R^{D}` (`D = HIDDEN` for Cross-Encoder or `D = 5/6` for Graph/Fusion)
/// over shortlist candidates using listwise softmax CE on GPU!
fn train_listwise_linear_gpu(
    feats_per_item: &[Vec<Vec<f32>>],
    targets: &[Option<usize>],
    seed: u64,
    epochs: usize,
    lr_init: f32,
    wd: f32,
    dev: &CudaDevice,
) -> Vec<f32> {
    let valid: Vec<usize> = targets
        .iter()
        .enumerate()
        .filter_map(|(i, t)| t.map(|_| i))
        .collect();
    let din = feats_per_item[valid[0]][0].len();
    let max_m = SHORTLIST_M;

    let mut rng = Rng::new(seed);
    let mut w = rand_tensor_2d(din, 1, (1.0 / din as f32).sqrt() * 0.1, &mut rng, dev);
    let mut opt = AdamW::new(wd);
    let batch_size = 64usize;
    let mut order = valid;

    for ep in 0..epochs {
        rng.shuffle(&mut order);
        let progress = (ep as f32) / (epochs.max(1) as f32);
        let lr = lr_init * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));

        for chunk in order.chunks(batch_size) {
            let bsz = chunk.len();
            let mut bx = vec![0.0f32; bsz * max_m * din];
            let mut bmask = vec![-1e4f32; bsz * max_m];
            let mut btarg = vec![0.0f32; bsz * max_m];

            for (bi, &idx) in chunk.iter().enumerate() {
                let m = feats_per_item[idx].len();
                let t_slot = targets[idx].unwrap();
                btarg[bi * max_m + t_slot] = 1.0;
                for ci in 0..m {
                    bmask[bi * max_m + ci] = 0.0;
                    let off = (bi * max_m + ci) * din;
                    bx[off..off + din].copy_from_slice(&feats_per_item[idx][ci]);
                }
            }

            let tx = Tensor::<B, 2>::from_inner(Tensor::<Inner, 2>::from_data(
                TensorData::new(bx, [bsz * max_m, din]),
                dev,
            ));
            let tmask = Tensor::<B, 2>::from_inner(Tensor::<Inner, 2>::from_data(
                TensorData::new(bmask, [bsz, max_m]),
                dev,
            ));
            let ttarg = Tensor::<B, 2>::from_inner(Tensor::<Inner, 2>::from_data(
                TensorData::new(btarg, [bsz, max_m]),
                dev,
            ));
            let w_ad = Tensor::<B, 2>::from_inner(w.clone()).require_grad();
            let logits = tx.matmul(w_ad.clone()).reshape([bsz, max_m]) + tmask;
            let lp = log_softmax(logits, 1);
            let loss = (lp * ttarg).sum_dim(1).neg().mean();
            let grads = loss.backward();
            if let Some(g) = w_ad.grad(&grads) {
                w = opt.step_param("w", lr, w, g);
            }
            opt.advance();
        }
    }
    w.into_data().convert::<f32>().to_vec().unwrap()
}

fn score_linear(w: &[f32], feats_per_item: &[Vec<Vec<f32>>]) -> Vec<Vec<f32>> {
    feats_per_item
        .iter()
        .map(|cands| cands.iter().map(|f| dot(w, f)).collect())
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct ShortlistMetrics {
    global_top1: f64,
    global_top3: f64,
    global_mrr: f64,
    in_shortlist_top1: f64,
    shortlist_recall: f64,
}

fn eval_shortlist(items: &[CrossItem], scores: &[Vec<f32>]) -> ShortlistMetrics {
    let mut g_t1 = 0usize;
    let mut g_t3 = 0usize;
    let mut g_mrr = 0.0f64;
    let mut in_sl = 0usize;
    let n = items.len();
    for (it, sc) in items.iter().zip(scores) {
        if let Some(ti) = it.true_slot {
            in_sl += 1;
            let mut ord: Vec<usize> = (0..sc.len()).collect();
            ord.sort_by(|&a, &b| sc[b].partial_cmp(&sc[a]).unwrap_or(std::cmp::Ordering::Equal));
            let rank = ord.iter().position(|&x| x == ti).unwrap() + 1;
            if rank == 1 {
                g_t1 += 1;
            }
            if rank <= 3 {
                g_t3 += 1;
            }
            g_mrr += 1.0 / (rank as f64);
        }
    }
    ShortlistMetrics {
        global_top1: 100.0 * g_t1 as f64 / n.max(1) as f64,
        global_top3: 100.0 * g_t3 as f64 / n.max(1) as f64,
        global_mrr: g_mrr / n.max(1) as f64,
        in_shortlist_top1: 100.0 * g_t1 as f64 / in_sl.max(1) as f64,
        shortlist_recall: 100.0 * in_sl as f64 / n.max(1) as f64,
    }
}

// =========================================================================
// Task 2: Two-Stage `Calib-JP-IDK` Open-World Abstainer (ZERO collapse!)
//   Stage 1: Binary CE (`alpha = 0.0`) on `[IN_CRATE, EXTERNAL]` (linear probe, GPU)
//   Stage 2: Exact 1D global opt of scalar `b_idk` under `Calib-JP-IDK(alpha=0.70)`
//            evaluated strictly on out-of-fold validation logits!
// =========================================================================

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
    let wv = w.into_data().convert::<f32>().to_vec().unwrap();
    let bv = b.into_data().convert::<f32>().to_vec().unwrap();
    (wv, bv)
}

fn score_binary_linear(w: &[f32], b: &[f32], xs: &[Vec<f32>]) -> Vec<[f64; 2]> {
    let din = xs[0].len();
    xs.iter()
        .map(|x| {
            let mut l0 = b[0] as f64;
            let mut l1 = b[1] as f64;
            for j in 0..din {
                l0 += (x[j] * w[j * 2 + 0]) as f64;
                l1 += (x[j] * w[j * 2 + 1]) as f64;
            }
            [l0, l1]
        })
        .collect()
}

/// Exact 1D global optimization of temperature `T` + scalar `b_idk` on out-of-fold validation
/// logits under Bayes-proper `Calib-JP-IDK`: `-mean log(p_y + alpha * p_idk)`.
fn calibrate_scalar_idk(oof_logits: &[[f64; 2]], oof_y_ext: &[bool], alpha: f64) -> (f64, f64) {
    // First fit temperature T in [0.25..4.0] via binary NLL so OOF probabilities are calibrated
    let mut best_t = 1.0f64;
    let mut best_nll = f64::INFINITY;
    for ti in 5..=80 {
        let t = (ti as f64) * 0.05;
        let mut nll = 0.0f64;
        for (&[l0, l1], &ye) in oof_logits.iter().zip(oof_y_ext) {
            let z0 = l0 / t;
            let z1 = l1 / t;
            let m = z0.max(z1);
            let logz = m + ((z0 - m).exp() + (z1 - m).exp()).ln();
            let ly = if ye { z1 } else { z0 } - logz;
            nll -= ly;
        }
        if nll < best_nll {
            best_nll = nll;
            best_t = t;
        }
    }
    // Second fit exact scalar b_idk in [-8.0..+8.0] minimizing exact Calib-JP-IDK loss
    let mut best_b = 0.0f64;
    let mut best_loss = f64::INFINITY;
    for bi in -160..=160 {
        let b_idk = (bi as f64) * 0.05;
        let mut loss = 0.0f64;
        for (&[l0, l1], &ye) in oof_logits.iter().zip(oof_y_ext) {
            let z0 = l0 / best_t;
            let z1 = l1 / best_t;
            let z2 = b_idk;
            let m = z0.max(z1).max(z2);
            let e0 = (z0 - m).exp();
            let e1 = (z1 - m).exp();
            let e2 = (z2 - m).exp();
            let sum = e0 + e1 + e2;
            let py = if ye { e1 / sum } else { e0 / sum };
            let pidk = e2 / sum;
            loss -= (py + alpha * pidk + 1e-12).ln();
        }
        if loss < best_loss {
            best_loss = loss;
            best_b = b_idk;
        }
    }
    (best_t, best_b)
}

#[derive(Clone, Copy, Debug)]
struct AbsMetrics {
    auroc: f64,
    bin_acc: f64,
    ext_r5: f64,
    ext_r10: f64,
    cov: f64,
    sel_bin_acc: f64,
    full_e2e_acc: f64,
    sel_e2e_acc: f64,
}

fn eval_calibrated_abs(
    test_logits: &[[f64; 2]],
    test_y_ext: &[bool],
    test_rank_ok: &[bool],
    temp: f64,
    b_idk: f64,
) -> AbsMetrics {
    let n = test_logits.len();
    let mut pairs = Vec::with_capacity(n);
    let mut bin_hits = 0usize;
    let mut full_e2e = 0usize;
    let mut sel_tot = 0usize;
    let mut sel_bin = 0usize;
    let mut sel_e2e = 0usize;

    for i in 0..n {
        let z0 = test_logits[i][0] / temp;
        let z1 = test_logits[i][1] / temp;
        let z2 = b_idk;
        let m = z0.max(z1).max(z2);
        let e0 = (z0 - m).exp();
        let e1 = (z1 - m).exp();
        let e2 = (z2 - m).exp();
        let sum = e0 + e1 + e2;
        let p_in = e0 / sum;
        let p_ex = e1 / sum;
        let p_idk = e2 / sum;

        let ext_score = p_ex / (p_in + p_ex + 1e-12);
        pairs.push((ext_score, test_y_ext[i]));

        let pred_ext = p_ex >= p_in;
        let b_ok = pred_ext == test_y_ext[i];
        let e_ok = if test_y_ext[i] {
            pred_ext
        } else {
            !pred_ext && test_rank_ok[i]
        };
        if b_ok {
            bin_hits += 1;
        }
        if e_ok {
            full_e2e += 1;
        }
        let is_idk = p_idk >= p_in && p_idk >= p_ex;
        if !is_idk {
            sel_tot += 1;
            if b_ok {
                sel_bin += 1;
            }
            if e_ok {
                sel_e2e += 1;
            }
        }
    }

    AbsMetrics {
        auroc: compute_auroc(&pairs),
        bin_acc: 100.0 * bin_hits as f64 / n.max(1) as f64,
        ext_r5: 100.0 * recall_at_max_fpr(&pairs, 0.05),
        ext_r10: 100.0 * recall_at_max_fpr(&pairs, 0.10),
        cov: 100.0 * sel_tot as f64 / n.max(1) as f64,
        sel_bin_acc: if sel_tot == 0 {
            0.0
        } else {
            100.0 * sel_bin as f64 / sel_tot as f64
        },
        full_e2e_acc: 100.0 * full_e2e as f64 / n.max(1) as f64,
        sel_e2e_acc: if sel_tot == 0 {
            0.0
        } else {
            100.0 * sel_e2e as f64 / sel_tot as f64
        },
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
    let mut max_rank_per_crate = 400usize;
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
            "--max-rank" => {
                i += 1;
                max_rank_per_crate = args[i].parse()?;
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
    println!("=== Horizon 56a947a3 Stage B v2: Cross-Encoder Pass-0 Binder & Two-Stage Calib-JP-IDK ===");
    println!("Bench: {}", bench_path.display());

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

    let mut rank_idx_by_crate: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let mut abs_pairs_by_crate: BTreeMap<&str, Vec<(usize, usize)>> = BTreeMap::new();
    for &cr in &crates {
        let dom_cands: Vec<usize> = all_items
            .iter()
            .enumerate()
            .filter(|(_, it)| {
                it.crate_name == cr
                    && it.category == "dom_in_crate"
                    && it.naturally_unmentioned
                    && !it.is_self_recv
                    && it.candidates.len() >= 2
                    && it.true_cand_idx.is_some()
            })
            .map(|(idx, _)| idx)
            .collect();
        rank_idx_by_crate.insert(
            cr,
            stratified_sample_indices(&all_items, &dom_cands, max_rank_per_crate, 20261214),
        );
        abs_pairs_by_crate.insert(
            cr,
            stratified_matched_pairs(&all_items, cr, max_pairs_per_crate, 20261215),
        );
    }

    // Anti-shortcut audit
    println!("\n=== ANTI-SHORTCUT & ZERO-LEAKAGE AUDIT ===");
    let mut abs_unique_idxs: BTreeSet<usize> = BTreeSet::new();
    for &cr in &crates {
        for &idx in &rank_idx_by_crate[cr] {
            let it = &all_items[idx];
            let true_ty = it.true_type_name.as_deref().unwrap();
            ensure!(!contains_ident_exact(&it.code_window_raw, true_ty), "LEAK in rank item");
            ensure!(!it.code_window_raw.contains("<TYPE>"), "Synthetic <TYPE> found");
        }
        let mut in_m: HashMap<&str, usize> = HashMap::new();
        let mut ex_m: HashMap<&str, usize> = HashMap::new();
        for &(i_in, i_ex) in &abs_pairs_by_crate[cr] {
            let it_in = &all_items[i_in];
            let it_ex = &all_items[i_ex];
            ensure!(it_in.method_name == it_ex.method_name);
            ensure!(!contains_ident_exact(&it_in.code_window_raw, it_in.true_type_name.as_deref().unwrap()));
            ensure!(!contains_ident_exact(&it_ex.code_window_raw, it_ex.external_recv_type.as_deref().unwrap()));
            *in_m.entry(it_in.method_name.as_str()).or_insert(0) += 1;
            *ex_m.entry(it_ex.method_name.as_str()).or_insert(0) += 1;
            abs_unique_idxs.insert(i_in);
            abs_unique_idxs.insert(i_ex);
        }
        ensure!(in_m == ex_m);
        println!(
            "  {:<26} rank_n={} | matched_abs={} pairs ({} shared methods, A0=0.500) | 0 leaks",
            cr,
            rank_idx_by_crate[cr].len(),
            abs_pairs_by_crate[cr].len(),
            in_m.len()
        );
    }
    std::io::stdout().flush().ok();

    // Open frozen Inkling 2 Mini Pass-0-only
    let dev = CudaDevice::default();
    let t_open = Instant::now();
    let col = parse_collection_handle(&mini_col_str)?;
    let root = Id::from_hex(&mini_root_hex).context("parse mini root id")?;
    let model = Arc::new(MiniModel::open_pass0_only(&mini_pile, col, root)?);
    ensure!(model.config().hidden_size == HIDDEN);
    ensure!(!model.has_head());
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    println!(
        "\n=== MiniModel::open_pass0_only bound in {:.2}s (18/48 visits, zero lm_head, zero sampling) ===",
        t_open.elapsed().as_secs_f64()
    );
    std::io::stdout().flush().ok();

    // 1. Extract Cross-Encoder Pass-0 span taps for all 1,200 ranking items (shuffled Top-6 shortlist!)
    let t_ce = Instant::now();
    let mut cross_by_crate: BTreeMap<&str, Vec<CrossItem>> = BTreeMap::new();
    let mut ce_tokens = 0usize;
    let mut ce_done = 0usize;
    let ce_total: usize = crates.iter().map(|c| rank_idx_by_crate[c].len()).sum();

    for &cr in &crates {
        let mut vec_out = Vec::with_capacity(rank_idx_by_crate[cr].len());
        for (pos, &orig_idx) in rank_idx_by_crate[cr].iter().enumerate() {
            let it = &all_items[orig_idx];
            let shortlist = build_shuffled_shortlist(it, (orig_idx as u64).wrapping_mul(2654435761) ^ (pos as u64));
            let prefix_str = format_cross_prefix(it);
            let mut ids = model
                .content_tokenizer()
                .encode(prefix_str.as_str(), false)
                .map_err(|e| anyhow::anyhow!("encode prefix: {e}"))?
                .get_ids()
                .to_vec();
            if ids.len() > 384 {
                ids = ids[ids.len() - 384..].to_vec();
            }
            let mut tap_positions = Vec::with_capacity(shortlist.len());
            for &ci in &shortlist {
                let cline = format_cross_cand_line(&it.candidates[ci]);
                let cids = model
                    .content_tokenizer()
                    .encode(cline.as_str(), false)
                    .map_err(|e| anyhow::anyhow!("encode cand line: {e}"))?
                    .get_ids()
                    .to_vec();
                ids.extend_from_slice(&cids);
                tap_positions.push(ids.len() - 1);
            }
            ce_tokens += ids.len();
            let h = session.pass0_tap_images(&ids, &[])?;
            let data: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
            let mut span_embs = Vec::with_capacity(shortlist.len());
            let mut gfeats = Vec::with_capacity(shortlist.len());
            for (&tpos, &ci) in tap_positions.iter().zip(&shortlist) {
                span_embs.push(l2_normalize(&data[tpos * HIDDEN..(tpos + 1) * HIDDEN]));
                gfeats.push(graph_rank_features(&it.candidates[ci]));
            }
            let true_slot = it
                .true_cand_idx
                .and_then(|ti| shortlist.iter().position(|&ci| ci == ti));
            vec_out.push(CrossItem {
                crate_name: it.crate_name.clone(),
                shortlist,
                span_embs,
                graph_feats: gfeats,
                true_slot,
            });
            ce_done += 1;
            if ce_done % 300 == 0 || ce_done == ce_total {
                println!(
                    "  Cross-Encoder Pass-0 embedded {ce_done}/{ce_total} ({ce_tokens} tok, {:.0} tok/s)",
                    ce_tokens as f64 / t_ce.elapsed().as_secs_f64().max(1e-6)
                );
                std::io::stdout().flush().ok();
            }
        }
        cross_by_crate.insert(cr, vec_out);
    }

    // 2. Extract single-prompt `h_call` Pass-0 embeddings for all 1,200 matched abstention calls!
    let t_ab = Instant::now();
    let mut abs_call_emb: HashMap<usize, Vec<f32>> = HashMap::new();
    let mut ab_tokens = 0usize;
    for (ci, &orig_idx) in abs_unique_idxs.iter().enumerate() {
        let prompt = format_call_only_prompt(&all_items[orig_idx]);
        let mut ids = model
            .content_tokenizer()
            .encode(prompt.as_str(), false)
            .map_err(|e| anyhow::anyhow!("encode abs call: {e}"))?
            .get_ids()
            .to_vec();
        if ids.len() > 512 {
            ids = ids[ids.len() - 512..].to_vec();
        }
        let lp = ids.len();
        ab_tokens += lp;
        let h = session.pass0_tap_images(&ids, &[])?;
        let data: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
        abs_call_emb.insert(orig_idx, l2_normalize(&data[(lp - 1) * HIDDEN..lp * HIDDEN]));
        if (ci + 1) % 300 == 0 || ci + 1 == abs_unique_idxs.len() {
            println!(
                "  Abstention h_call Pass-0 embedded {}/{} ({ab_tokens} tok, {:.0} tok/s)",
                ci + 1,
                abs_unique_idxs.len(),
                ab_tokens as f64 / t_ab.elapsed().as_secs_f64().max(1e-6)
            );
            std::io::stdout().flush().ok();
        }
    }

    // Free GPU weights before head training
    drop(session);
    drop(model);
    println!(
        "Pass-0 extraction finished in {:.1}s total.",
        t_ce.elapsed().as_secs_f64()
    );
    std::io::stdout().flush().ok();

    // =========================================================================
    // TASK 1: Strict LOCO Cross-Encoder Pass-0 Ranking + 6-param OOF Fusion
    // =========================================================================
    println!("\n==================================================================================");
    println!("TASK 1: LOCO CROSS-ENCODER PASS-0 SPAN-TAP RANKER (Top-6 Shuffled Shortlist, 3 seeds)");
    println!("==================================================================================");

    for &held_crate in &crates {
        let test_items = &cross_by_crate[held_crate];
        let train_crates: Vec<&str> = crates.iter().copied().filter(|&c| c != held_crate).collect();
        let mut train_items: Vec<CrossItem> = Vec::new();
        for &tc in &train_crates {
            train_items.extend(cross_by_crate[tc].iter().cloned());
        }

        // B3 & Position-0 sanity control on exact same shortlist
        let b3_scores: Vec<Vec<f32>> = test_items
            .iter()
            .zip(&rank_idx_by_crate[held_crate])
            .map(|(ci, &orig_idx)| {
                ci.shortlist
                    .iter()
                    .map(|&idx| all_items[orig_idx].candidates[idx].b_combined as f32)
                    .collect()
            })
            .collect();
        let pos0_scores: Vec<Vec<f32>> = test_items
            .iter()
            .map(|ci| {
                (0..ci.shortlist.len())
                    .map(|s| -(s as f32))
                    .collect()
            })
            .collect();
        let m_b3 = eval_shortlist(test_items, &b3_scores);
        let m_pos0 = eval_shortlist(test_items, &pos0_scores);

        // Prepare feature views
        let train_g: Vec<Vec<Vec<f32>>> = train_items
            .iter()
            .map(|it| it.graph_feats.iter().map(|g| g.to_vec()).collect())
            .collect();
        let test_g: Vec<Vec<Vec<f32>>> = test_items
            .iter()
            .map(|it| it.graph_feats.iter().map(|g| g.to_vec()).collect())
            .collect();
        let train_n: Vec<Vec<Vec<f32>>> = train_items
            .iter()
            .map(|it| it.span_embs.clone())
            .collect();
        let test_n: Vec<Vec<Vec<f32>>> = test_items
            .iter()
            .map(|it| it.span_embs.clone())
            .collect();
        let train_t: Vec<Option<usize>> = train_items.iter().map(|it| it.true_slot).collect();

        // Compute strict OOF Cross-Encoder scores across the 2 training crates (train on crate A -> score crate B, and vice versa!)
        // so the 6-param fusion layer NEVER sees in-sample overfit neural scores!
        let n_tc0 = cross_by_crate[train_crates[0]].len();
        let mut b4_gt1 = Vec::new();
        let mut b4_mrr = Vec::new();
        let mut ce_gt1 = Vec::new();
        let mut ce_sl1 = Vec::new();
        let mut ce_mrr = Vec::new();
        let mut ce_shuf_gt1 = Vec::new();
        let mut fus_gt1 = Vec::new();
        let mut fus_sl1 = Vec::new();
        let mut fus_mrr = Vec::new();

        for &seed in &SEEDS {
            // B4: 5-param Graph Logistic (on exact same shortlist!)
            let w_b4 = train_listwise_linear_gpu(&train_g, &train_t, seed, 60, 5e-2, 1e-2, &dev);
            let s_b4 = score_linear(&w_b4, &test_g);
            let r_b4 = eval_shortlist(test_items, &s_b4);
            b4_gt1.push(r_b4.global_top1);
            b4_mrr.push(r_b4.global_mrr);

            // M1_cross: 2,304-param Cross-Encoder Pass-0 Span-Tap ONLY (zero graph features!)
            let w_ce = train_listwise_linear_gpu(&train_n, &train_t, seed, 50, 1e-2, 0.25, &dev);
            let s_ce = score_linear(&w_ce, &test_n);
            let r_ce = eval_shortlist(test_items, &s_ce);
            ce_gt1.push(r_ce.global_top1);
            ce_sl1.push(r_ce.in_shortlist_top1);
            ce_mrr.push(r_ce.global_mrr);

            // Runtime-red shuffled-span control
            let mut rng_sh = Rng::new(seed + 777);
            let mut s_ce_shuf = s_ce.clone();
            for row in &mut s_ce_shuf {
                rng_sh.shuffle(row);
            }
            ce_shuf_gt1.push(eval_shortlist(test_items, &s_ce_shuf).global_top1);

            // Strict OOF Cross-Encoder scores on train_crates[0] and train_crates[1]
            let w_ce_0 = train_listwise_linear_gpu(&train_n[n_tc0..], &train_t[n_tc0..], seed, 50, 1e-2, 0.25, &dev);
            let w_ce_1 = train_listwise_linear_gpu(&train_n[..n_tc0], &train_t[..n_tc0], seed, 50, 1e-2, 0.25, &dev);
            let oof_0 = score_linear(&w_ce_0, &train_n[..n_tc0]);
            let oof_1 = score_linear(&w_ce_1, &train_n[n_tc0..]);
            let mut train_fus_feats: Vec<Vec<Vec<f32>>> = Vec::with_capacity(train_items.len());
            for (idx, g_cands) in train_g.iter().enumerate() {
                let n_sc = if idx < n_tc0 { &oof_0[idx] } else { &oof_1[idx - n_tc0] };
                // Zero-mean per item so scalar neural logit is scale-clean
                let mean_n = n_sc.iter().sum::<f32>() / (n_sc.len().max(1) as f32);
                let row: Vec<Vec<f32>> = g_cands
                    .iter()
                    .zip(n_sc)
                    .map(|(gf, &ns)| {
                        let mut v = gf.clone();
                        v.push(ns - mean_n);
                        v
                    })
                    .collect();
                train_fus_feats.push(row);
            }
            let test_fus_feats: Vec<Vec<Vec<f32>>> = test_g
                .iter()
                .zip(&s_ce)
                .map(|(g_cands, n_sc)| {
                    let mean_n = n_sc.iter().sum::<f32>() / (n_sc.len().max(1) as f32);
                    g_cands
                        .iter()
                        .zip(n_sc)
                        .map(|(gf, &ns)| {
                            let mut v = gf.clone();
                            v.push(ns - mean_n);
                            v
                        })
                        .collect()
                })
                .collect();

            // M2_cross_fusion: 6-param OOF Graph + Cross-Encoder Fusion!
            let w_fus = train_listwise_linear_gpu(&train_fus_feats, &train_t, seed, 60, 5e-2, 1e-2, &dev);
            let s_fus = score_linear(&w_fus, &test_fus_feats);
            let r_fus = eval_shortlist(test_items, &s_fus);
            fus_gt1.push(r_fus.global_top1);
            fus_sl1.push(r_fus.in_shortlist_top1);
            fus_mrr.push(r_fus.global_mrr);
        }

        let (b4_m, b4_s) = mean_std(&b4_gt1);
        let (ce_m, ce_s) = mean_std(&ce_gt1);
        let (fus_m, fus_s) = mean_std(&fus_gt1);

        println!(
            "\nHeld-Out Crate: {} (n={}, Top-6 Shortlist Recall={:.1}%)",
            held_crate,
            test_items.len(),
            m_b3.shortlist_recall
        );
        println!("  Position-0 Sanity (shuffled): Global Top-1 {:5.1}% (Shortlist {:5.1}%)", m_pos0.global_top1, m_pos0.in_shortlist_top1);
        println!("  B3 Graph + RecvStem         : Global Top-1 {:5.1}% (Shortlist {:5.1}%) | Top-3 {:5.1}% | MRR {:.3}", m_b3.global_top1, m_b3.in_shortlist_top1, m_b3.global_top3, m_b3.global_mrr);
        println!("  B4 5-param Graph Logistic   : Global Top-1 {:5.1}% ± {:4.1} | MRR {:.3}", b4_m, b4_s, mean_std(&b4_mrr).0);
        println!("  M1_cross Pass-0 Span ONLY   : Global Top-1 {:5.1}% ± {:4.1} (Shortlist {:5.1}%) | MRR {:.3} (Shuffled: {:5.1}%)", ce_m, ce_s, mean_std(&ce_sl1).0, mean_std(&ce_mrr).0, mean_std(&ce_shuf_gt1).0);
        println!("  M2_cross 6-param OOF Fusion : Global Top-1 {:5.1}% ± {:4.1} (Shortlist {:5.1}%) | MRR {:.3} (delta vs B4: {:+5.1} pts, vs B3: {:+5.1} pts)", fus_m, fus_s, mean_std(&fus_sl1).0, mean_std(&fus_mrr).0, fus_m - b4_m, fus_m - m_b3.global_top1);
        std::io::stdout().flush().ok();
    }

    // =========================================================================
    // TASK 2: Fixed Two-Stage Calib-JP-IDK on Exact 1:1 Method-Name-Matched Pairs
    // =========================================================================
    println!("\n==================================================================================");
    println!("TASK 2: TWO-STAGE CALIB-JP-IDK OPEN-WORLD ABSTENTION (1:1 Matched Method Names, alpha={CALIB_ALPHA})");
    println!("==================================================================================");

    for &held_crate in &crates {
        let train_crates: Vec<&str> = crates.iter().copied().filter(|&c| c != held_crate).collect();
        let collect_split = |crs: &[&str]| -> (Vec<usize>, Vec<bool>, Vec<bool>) {
            let mut idxs = Vec::new();
            let mut y_ext = Vec::new();
            let mut rank_ok = Vec::new();
            for &cr in crs {
                for &(i_in, i_ex) in &abs_pairs_by_crate[cr] {
                    for orig_idx in [i_in, i_ex] {
                        let it = &all_items[orig_idx];
                        let best_b3 = it
                            .candidates
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.b_combined.partial_cmp(&b.1.b_combined).unwrap())
                            .map(|(i, _)| i)
                            .unwrap_or(0);
                        idxs.push(orig_idx);
                        y_ext.push(it.is_external);
                        rank_ok.push(!it.is_external && Some(best_b3) == it.true_cand_idx);
                    }
                }
            }
            (idxs, y_ext, rank_ok)
        };

        let (tr_idxs, tr_y, _) = collect_split(&train_crates);
        let (te_idxs, te_y, te_rok) = collect_split(&[held_crate]);
        let n_tr0 = abs_pairs_by_crate[train_crates[0]].len() * 2;

        // A1 zero-learning baseline
        let a1_pairs: Vec<(f64, bool)> = te_idxs
            .iter()
            .zip(&te_y)
            .map(|(&idx, &ye)| {
                let max_b3 = all_items[idx]
                    .candidates
                    .iter()
                    .map(|c| c.b_combined)
                    .fold(f64::NEG_INFINITY, f64::max);
                (-max_b3, ye)
            })
            .collect();

        let tr_g: Vec<Vec<f32>> = tr_idxs.iter().map(|&idx| graph_abs_features(&all_items[idx]).to_vec()).collect();
        let te_g: Vec<Vec<f32>> = te_idxs.iter().map(|&idx| graph_abs_features(&all_items[idx]).to_vec()).collect();
        let tr_h: Vec<Vec<f32>> = tr_idxs.iter().map(|&idx| abs_call_emb[&idx].clone()).collect();
        let te_h: Vec<Vec<f32>> = te_idxs.iter().map(|&idx| abs_call_emb[&idx].clone()).collect();

        // Helper: 2-stage LOCO training + strict 2-crate OOF calibration of (temp, b_idk)
        let eval_arm = |tr_x: &[Vec<f32>], te_x: &[Vec<f32>], lr: f32, wd: f32, epochs: usize| -> (Vec<AbsMetrics>, Vec<f64>, Vec<f64>) {
            let mut ms = Vec::new();
            let mut oof_diff_seed0 = Vec::new();
            let mut test_diff_seed0 = Vec::new();
            for &seed in &SEEDS {
                // OOF logits for Stage-2 calibration (train crate 1 -> val crate 0, and vice versa!)
                let (w0, b0) = train_binary_linear_gpu(&tr_x[n_tr0..], &tr_y[n_tr0..], seed, epochs, lr, wd, &dev);
                let (w1, b1) = train_binary_linear_gpu(&tr_x[..n_tr0], &tr_y[..n_tr0], seed, epochs, lr, wd, &dev);
                let mut oof_logits = score_binary_linear(&w0, &b0, &tr_x[..n_tr0]);
                oof_logits.extend(score_binary_linear(&w1, &b1, &tr_x[n_tr0..]));
                let (temp, b_idk) = calibrate_scalar_idk(&oof_logits, &tr_y, CALIB_ALPHA);

                // Full Stage-1 model trained on both training crates -> evaluated on held-out crate
                let (wf, bf) = train_binary_linear_gpu(tr_x, &tr_y, seed, epochs, lr, wd, &dev);
                let test_logits = score_binary_linear(&wf, &bf, te_x);
                ms.push(eval_calibrated_abs(&test_logits, &te_y, &te_rok, temp, b_idk));

                if seed == SEEDS[0] {
                    oof_diff_seed0 = oof_logits.iter().map(|&[l0, l1]| (l1 - l0) / temp).collect();
                    test_diff_seed0 = test_logits.iter().map(|&[l0, l1]| (l1 - l0) / temp).collect();
                }
            }
            (ms, oof_diff_seed0, test_diff_seed0)
        };

        let (m_a2, _, _) = eval_arm(&tr_g, &te_g, 5e-2, 1e-2, 60);
        let (m_m3, oof_h_logit, te_h_logit) = eval_arm(&tr_h, &te_h, 1e-2, 0.30, 50);

        // M4_fusion: 8-param OOF fusion (`[calibrated_pass0_ext_logit, 7 graph_abs_features]`)!
        let tr_f: Vec<Vec<f32>> = tr_g
            .iter()
            .zip(&oof_h_logit)
            .map(|(g, &nl)| {
                let mut v = g.clone();
                v.push(nl as f32);
                v
            })
            .collect();
        let te_f: Vec<Vec<f32>> = te_g
            .iter()
            .zip(&te_h_logit)
            .map(|(g, &nl)| {
                let mut v = g.clone();
                v.push(nl as f32);
                v
            })
            .collect();
        let (m_m4, _, _) = eval_arm(&tr_f, &te_f, 5e-2, 1e-2, 60);

        let fmt_arm = |label: &str, ms: &[AbsMetrics]| {
            let (au, aus) = mean_std(&ms.iter().map(|x| x.auroc).collect::<Vec<_>>());
            let (ba, _) = mean_std(&ms.iter().map(|x| x.bin_acc).collect::<Vec<_>>());
            let (r5, _) = mean_std(&ms.iter().map(|x| x.ext_r5).collect::<Vec<_>>());
            let (r10, _) = mean_std(&ms.iter().map(|x| x.ext_r10).collect::<Vec<_>>());
            let (cov, _) = mean_std(&ms.iter().map(|x| x.cov).collect::<Vec<_>>());
            let (sba, _) = mean_std(&ms.iter().map(|x| x.sel_bin_acc).collect::<Vec<_>>());
            let (fe, _) = mean_std(&ms.iter().map(|x| x.full_e2e_acc).collect::<Vec<_>>());
            let (se, _) = mean_std(&ms.iter().map(|x| x.sel_e2e_acc).collect::<Vec<_>>());
            println!(
                "  {:<28}: AUROC {:.3} ± {:.3} | BinAcc {:5.1}% | ExtR@5% {:5.1}% | ExtR@10% {:5.1}% | Cov {:5.1}% -> SelBin {:5.1}% | E2E {:5.1}% -> {:5.1}%",
                label, au, aus, ba, r5, r10, cov, sba, fe, se
            );
        };

        println!(
            "\nHeld-Out Crate: {} ({} matched pairs = {} calls, train={} calls)",
            held_crate,
            abs_pairs_by_crate[held_crate].len(),
            te_idxs.len(),
            tr_idxs.len()
        );
        println!("  A0 Method-Name Prior        : AUROC 0.500 (exact 1:1 matched)");
        println!(
            "  A1 B3 Max-Score (zero-learn): AUROC {:.3} | ExtR@5% {:5.1}% | ExtR@10% {:5.1}%",
            compute_auroc(&a1_pairs),
            100.0 * recall_at_max_fpr(&a1_pairs, 0.05),
            100.0 * recall_at_max_fpr(&a1_pairs, 0.10),
        );
        fmt_arm("A2 Graph 2-Stage Calib-IDK", &m_a2);
        fmt_arm("M3 Pass-0 h_call ONLY (2-St)", &m_m3);
        fmt_arm("M4 Pass-0 + Graph OOF Fusion", &m_m4);
        std::io::stdout().flush().ok();
    }

    println!("\n=== STAGE_B_V2_COMPLETE in {:.1}s ===", t_total.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auroc_and_calib_idk_sanity() {
        let perfect = vec![(0.9, true), (0.8, true), (0.2, false), (0.1, false)];
        assert!((compute_auroc(&perfect) - 1.0).abs() < 1e-12);
        assert!((recall_at_max_fpr(&perfect, 0.05) - 1.0).abs() < 1e-12);
        // Calibrated high-confidence logits should NOT collapse to 100% IDK
        let oof = vec![[3.0, -3.0], [-3.0, 3.0], [2.5, -2.5], [-2.5, 2.5]];
        let y = vec![false, true, false, true];
        let (t, b) = calibrate_scalar_idk(&oof, &y, 0.70);
        let m = eval_calibrated_abs(&oof, &y, &[true, false, true, false], t, b);
        assert!(m.cov > 90.0, "expected non-collapsed coverage, got {}", m.cov);
        assert!((m.auroc - 1.0).abs() < 1e-12);
    }

    #[test]
    fn ident_exact_boundary() {
        assert!(contains_ident_exact("let x: Fragment = f();", "Fragment"));
        assert!(!contains_ident_exact("let x: FragmentMap = f();", "Fragment"));
        assert!(!contains_ident_exact("let fragment = f();", "Fragment"));
    }
}
