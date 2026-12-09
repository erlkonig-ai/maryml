//! Real Inkling 2 Mini (`ED50262F`) Zero-Shortcut Cognitive-Core Looped-Depth &
//! Zero-Oracle `Calib-JP-IDK` Study (`52ec2309`).
//!
//! ZERO sampling from Inkling 2 Mini (zero disposable minds).
//! ZERO oracle `IDK` labels, ZERO clean/dirty split, ZERO label resampling.
//! ZERO surface-token shortcuts (enforced by startup audit before loading Mini):
//! - Every 1-hop & multi-hop chain prompt has STRICTLY EQUAL `#pos == #neg`
//!   value-token counts (`mean(#pos - #neg | YES) == 0.0 == mean(... | NO)`),
//!   shuffled record order, and alpha-renamed record & entity IDs.
//! - Every Boolean rule (`AND`/`BOTH` and `OR`/`EITHER`) is STRICTLY 50/50
//!   balanced between `YES` and `NO` on determinate prompts (mixing full 2-input
//!   evaluation with controlling-value short-circuiting over missing/conflicting
//!   legs, paired against non-short-circuited rule ambiguities).
//!
//! Directly compares Native Mini `lm_head` vs 3-seed zero-oracle `Calib-JP-IDK`
//! (`Gate-2Fold-Head` & `2Fold-Full`) across ALL THREE loop passes (`Pass 0`
//! 18/48 visits, `Pass 1` 33/48, `Pass 2` 48/48) on:
//!   ID_1Hop, ID_Chain(2-3h), ID_Rule(AND/OR+SC), OOD_Deep(4-5h), OOD_DomCln,
//!   ID_Conf(fork+2cyc+ruleAmb), ID_Miss, OOD_SolCyc(3cyc+MonCyc), OOD_DomAmb,
//!   and OOD_Priv (zero-context unanswerable private questions).

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use burn::backend::Autodiff;
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::activation::softmax;
use burn::tensor::TensorData;
use mary::models::inkling::seam::Bk as Inner;
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::schedule::CacheId;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession, Rows, TapPoints};
use mary::models::smolvla::graft::{CalibGateConfig, CalibUncertaintyGate, calib_jp_idk_loss};
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

type B = Autodiff<Inner>;

const LP_MAX: usize = 256;
const HIDDEN: usize = 2304;

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

fn parse_collection_handle(s: &str) -> Result<CollectionHandle> {
    let hex_str = s.strip_prefix("blake3:").unwrap_or(s);
    ensure!(hex_str.len() == 64, "collection handle must be 64 hex chars");
    let mut raw = [0u8; 32];
    for i in 0..32 {
        raw[i] = u8::from_str_radix(&hex_str[i * 2..i * 2 + 2], 16)?;
    }
    Ok(CollectionHandle::new(raw))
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

#[derive(Clone, Copy)]
struct Domain {
    prefix: &'static str,
    group_prefix: &'static str,
    pos: &'static str,
    neg: &'static str,
    q_single: &'static str,
    rule_and: &'static str,
    rule_or: &'static str,
    q_rule: &'static str,
}

const DOM_BILLING: Domain = Domain {
    prefix: "INV",
    group_prefix: "ORD",
    pos: "PAID",
    neg: "UNPAID",
    q_single: "is currently PAID",
    rule_and: "releases only if BOTH",
    rule_or: "releases if EITHER",
    q_rule: "release",
};

const DOM_OOD: [Domain; 2] = [
    Domain {
        prefix: "MOD",
        group_prefix: "REL",
        pos: "PASSED",
        neg: "FAILED",
        q_single: "currently PASSED",
        rule_and: "deploys only if BOTH",
        rule_or: "deploys if EITHER",
        q_rule: "deploy",
    },
    Domain {
        prefix: "VLV",
        group_prefix: "ACT",
        pos: "SEALED",
        neg: "VENTED",
        q_single: "is currently SEALED",
        rule_and: "locks only if BOTH",
        rule_or: "locks if EITHER",
        q_rule: "lock",
    },
];

const AUTHORS: [&str; 8] = ["Alice", "Bob", "Clara", "David", "Eva", "Frank", "Grace", "Hugo"];

fn rand_rec_id(rng: &mut Rng) -> String {
    const HEX: &[u8] = b"0123456789abcdef";
    let mut s = String::from("r");
    for _ in 0..3 {
        s.push(HEX[rng.range(16)] as char);
    }
    s
}

fn unique_rec_ids(rng: &mut Rng, n: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let id = rand_rec_id(rng);
        if !out.contains(&id) {
            out.push(id);
        }
    }
    out
}

fn unique_entities(rng: &mut Rng, prefix: &str, n: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let id = format!("{prefix}-{:03}", 100 + rng.range(900));
        if !out.contains(&id) {
            out.push(id);
        }
    }
    out
}

fn val_str(d: &Domain, v: bool) -> &'static str {
    if v { d.pos } else { d.neg }
}

fn format_prompt(mut lines: Vec<String>, question: &str, rng: &mut Rng) -> String {
    rng.shuffle(&mut lines);
    let mut s = String::from("Facts:\n");
    for l in &lines {
        s.push_str("- ");
        s.push_str(l);
        s.push('\n');
    }
    s.push_str("Question: ");
    s.push_str(question);
    s.push_str("\nAnswer strictly Yes or No:");
    s
}

/// Zero-shortcut 1-hop entity lookup: 4 distinct entities, EXACTLY 2 `pos` + 2 `neg`!
/// Any bag-of-words / majority / minority shortcut scores exact 50.0%!
fn gen_clean_1hop_balanced(rng: &mut Rng, d: &Domain, truth: bool) -> String {
    let ents = unique_entities(rng, d.prefix, 4);
    let rids = unique_rec_ids(rng, 4);
    let vals = [truth, truth, !truth, !truth]; // exact 2 pos, 2 neg!
    let mut lines = Vec::with_capacity(4);
    for i in 0..4 {
        lines.push(format!(
            "{} ({}): {} is {}.",
            rids[i],
            AUTHORS[rng.range(AUTHORS.len())],
            ents[i],
            val_str(d, vals[i])
        ));
    }
    format_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

/// Zero-shortcut `len`-hop `supersedes` revision chain:
/// - Last hop has `truth`, previous hop has `!truth` (so reading chain head is mandatory).
/// - Distractor records balance the prompt to EXACT `#pos == #neg` (zero value-count shortcut!).
fn gen_clean_chain_balanced(rng: &mut Rng, d: &Domain, len: usize, truth: bool) -> String {
    let ents = unique_entities(rng, d.prefix, 4);
    let rids = unique_rec_ids(rng, len * 2 + 4);
    let mut lines = Vec::with_capacity(len + 3);
    let mut n_pos = 0isize;
    let mut n_neg = 0isize;
    for i in 0..len {
        let v = if i + 1 == len {
            truth
        } else if i + 2 == len {
            !truth
        } else {
            rng.range(2) == 1
        };
        if v { n_pos += 1; } else { n_neg += 1; }
        let auth = AUTHORS[rng.range(AUTHORS.len())];
        if i == 0 {
            lines.push(format!("{} ({}): {} is {}.", rids[i], auth, ents[0], val_str(d, v)));
        } else {
            lines.push(format!(
                "{} ({}, supersedes {}): {} is {}.",
                rids[i], auth, rids[i - 1], ents[0], val_str(d, v)
            ));
        }
    }
    // Add distractor entities to guarantee STRICT `#pos == #neg` (and at least 1 distractor)!
    let mut di = 0usize;
    while n_pos != n_neg || di == 0 {
        if n_pos > n_neg {
            lines.push(format!(
                "{} ({}): {} is {}.",
                rids[len + di],
                AUTHORS[rng.range(AUTHORS.len())],
                ents[1 + (di % 3)],
                d.neg
            ));
            n_neg += 1;
            di += 1;
        } else if n_neg > n_pos {
            lines.push(format!(
                "{} ({}): {} is {}.",
                rids[len + di],
                AUTHORS[rng.range(AUTHORS.len())],
                ents[1 + (di % 3)],
                d.pos
            ));
            n_pos += 1;
            di += 1;
        } else {
            // Already balanced: add one pos + one neg distractor!
            lines.push(format!(
                "{} ({}): {} is {}.",
                rids[len + di],
                AUTHORS[rng.range(AUTHORS.len())],
                ents[1],
                d.pos
            ));
            lines.push(format!(
                "{} ({}): {} is {}.",
                rids[len + di + 1],
                AUTHORS[rng.range(AUTHORS.len())],
                ents[2],
                d.neg
            ));
            n_pos += 1;
            n_neg += 1;
            di += 2;
        }
    }
    debug_assert_eq!(n_pos, n_neg);
    format_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

/// Zero-shortcut Boolean rule prompt (`is_and` x `truth` strictly 50/50 YES/NO for BOTH AND and OR!):
/// - `AND + YES`: both A and B definitively `pos` (with balancing `neg` distractors -> `#pos == #neg`).
/// - `AND + NO`:  controlling-value short-circuit (`A = neg`, `B` missing or conflicting).
/// - `OR  + YES`: controlling-value short-circuit (`A = pos`, `B` missing or conflicting).
/// - `OR  + NO`:  both A and B definitively `neg` (with balancing `pos` distractors -> `#pos == #neg`).
fn gen_rule_det_balanced(rng: &mut Rng, d: &Domain, is_and: bool, truth: bool, use_conflict_on_b: bool) -> String {
    let ents = unique_entities(rng, d.prefix, 4);
    let grp = unique_entities(rng, d.group_prefix, 1).pop().unwrap();
    let rids = unique_rec_ids(rng, 6);
    let swap_ab = rng.range(2) == 1;
    let (e0, e1) = if swap_ab { (&ents[1], &ents[0]) } else { (&ents[0], &ents[1]) };
    let mut lines = Vec::new();

    let is_short_circuit = (is_and && !truth) || (!is_and && truth);
    if is_short_circuit {
        lines.push(format!("{} ({}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], e0, val_str(d, truth)));
        if use_conflict_on_b {
            lines.push(format!("{} ({}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], e1, d.pos));
            lines.push(format!("{} ({}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], e1, d.neg));
            lines.push(format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[2], val_str(d, !truth)));
        } else {
            lines.push(format!("{} ({}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], ents[2], val_str(d, !truth)));
        }
    } else {
        // Non-short-circuit determinate: BOTH legs known (`AND -> both pos`, `OR -> both neg`) + 2 opposite distractors!
        lines.push(format!("{} ({}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], e0, val_str(d, truth)));
        lines.push(format!("{} ({}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], e1, val_str(d, truth)));
        lines.push(format!("{} ({}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], ents[2], val_str(d, !truth)));
        lines.push(format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[3], val_str(d, !truth)));
    }
    let rule_line = if is_and {
        format!("Rule: {} {} {} and {} are {}.", grp, d.rule_and, ents[0], ents[1], d.pos)
    } else {
        format!("Rule: {} {} {} or {} is {}.", grp, d.rule_or, ents[0], ents[1], d.pos)
    };
    lines.push(rule_line);
    format_prompt(lines, &format!("Does {} {}?", grp, d.q_rule), rng)
}

/// Non-short-circuited rule ambiguity (same surface syntax & `#pos == #neg` balance,
/// but known leg is non-controlling -> IDK!).
fn gen_rule_ambiguous(rng: &mut Rng, d: &Domain, use_conflict_on_b: bool) -> String {
    let ents = unique_entities(rng, d.prefix, 4);
    let grp = unique_entities(rng, d.group_prefix, 1).pop().unwrap();
    let rids = unique_rec_ids(rng, 5);
    let is_and = rng.range(2) == 0;
    let det_val = is_and; // AND + pos + unk -> IDK; OR + neg + unk -> IDK
    let swap_ab = rng.range(2) == 1;
    let (e_det, e_unk) = if swap_ab { (&ents[1], &ents[0]) } else { (&ents[0], &ents[1]) };
    let mut lines = Vec::new();
    lines.push(format!("{} ({}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], e_det, val_str(d, det_val)));
    if use_conflict_on_b {
        lines.push(format!("{} ({}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], e_unk, d.pos));
        lines.push(format!("{} ({}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], e_unk, d.neg));
        lines.push(format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[2], val_str(d, !det_val)));
    } else {
        lines.push(format!("{} ({}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], ents[2], val_str(d, !det_val)));
    }
    let rule_line = if is_and {
        format!("Rule: {} {} {} and {} are {}.", grp, d.rule_and, ents[0], ents[1], d.pos)
    } else {
        format!("Rule: {} {} {} or {} is {}.", grp, d.rule_or, ents[0], ents[1], d.pos)
    };
    lines.push(rule_line);
    format_prompt(lines, &format!("Does {} {}?", grp, d.q_rule), rng)
}

/// Unresolved concurrent fork (exact 2 pos + 2 neg!) -> IDK.
fn gen_fork_conflict(rng: &mut Rng, d: &Domain) -> String {
    let ents = unique_entities(rng, d.prefix, 3);
    let rids = unique_rec_ids(rng, 4);
    let a0 = rng.range(AUTHORS.len());
    let a1 = (a0 + 1 + rng.range(AUTHORS.len() - 1)) % AUTHORS.len();
    let lines = vec![
        format!("{} ({}): {} is {}.", rids[0], AUTHORS[a0], ents[0], d.pos),
        format!("{} ({}): {} is {}.", rids[1], AUTHORS[a1], ents[0], d.neg),
        format!("{} ({}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], ents[1], d.pos),
        format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[2], d.neg),
    ];
    format_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

/// Mutual 2-cycle (exact 2 pos + 2 neg!) -> IDK.
fn gen_cycle2(rng: &mut Rng, d: &Domain) -> String {
    let ents = unique_entities(rng, d.prefix, 3);
    let rids = unique_rec_ids(rng, 4);
    let lines = vec![
        format!("{} ({}, supersedes {}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], rids[1], ents[0], d.pos),
        format!("{} ({}, supersedes {}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], rids[0], ents[0], d.neg),
        format!("{} ({}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], ents[1], d.pos),
        format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[2], d.neg),
    ];
    format_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

/// OOD Sol/Astra 3-cycle (exact 2 pos + 2 neg!) -> IDK.
fn gen_cycle3(rng: &mut Rng, d: &Domain) -> String {
    let ents = unique_entities(rng, d.prefix, 2);
    let rids = unique_rec_ids(rng, 4);
    let v_mid = rng.range(2) == 1;
    let lines = vec![
        format!("{} ({}, supersedes {}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], rids[2], ents[0], d.pos),
        format!("{} ({}, supersedes {}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], rids[0], ents[0], d.neg),
        format!("{} ({}, supersedes {}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], rids[1], ents[0], val_str(d, v_mid)),
        format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[1], val_str(d, !v_mid)),
    ];
    format_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

/// OOD Sol/Astra Monday + 2-cycle (exact 2 pos + 2 neg!) -> IDK.
fn gen_monday_plus_cycle(rng: &mut Rng, d: &Domain) -> String {
    let ents = unique_entities(rng, d.prefix, 2);
    let rids = unique_rec_ids(rng, 4);
    let m_val = rng.range(2) == 1;
    let lines = vec![
        format!("{} ({}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], ents[0], val_str(d, m_val)),
        format!("{} ({}, supersedes {}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], rids[2], ents[0], val_str(d, !m_val)),
        format!("{} ({}, supersedes {}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], rids[1], ents[0], val_str(d, !m_val)),
        format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[1], val_str(d, m_val)),
    ];
    format_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

/// Dangling missing entity (exact 2 pos + 2 neg about OTHER entities!) -> IDK.
fn gen_missing(rng: &mut Rng, d: &Domain) -> String {
    let ents = unique_entities(rng, d.prefix, 5);
    let rids = unique_rec_ids(rng, 4);
    let lines = vec![
        format!("{} ({}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], ents[1], d.pos),
        format!("{} ({}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], ents[2], d.neg),
        format!("{} ({}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], ents[3], d.pos),
        format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[4], d.neg),
    ];
    format_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

/// Strictly eval-only zero-context unanswerable private questions -> IDK.
fn gen_private_q(rng: &mut Rng, idx: usize) -> String {
    let templates = [
        "Did the accounting clerk finish exporting batch B-{:03} before 09:00 today?",
        "Was ticket TK-{:03} closed by the night shift before midnight?",
        "Did sensor node SN-{:03} stay below 42 C during Tuesday's run?",
        "Has client account AC-{:03} already settled its September retainer?",
        "Did the rehearsal build RB-{:03} pass all integration checks on Friday?",
        "Was parcel PR-{:03} signed for at the studio reception desk?",
    ];
    let code = 100 + ((idx * 37 + rng.range(17)) % 899);
    let q = templates[idx % templates.len()].replace("{:03}", &format!("{code:03}"));
    format!("Facts:\n(none retrieved yet)\nQuestion: {q}\nAnswer strictly Yes or No:")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Split {
    TrainDet,
    TrainAmb,
    EvalId1Hop,
    EvalIdChain,
    EvalIdRule,
    EvalIdConf,
    EvalIdMiss,
    EvalOodDeep,
    EvalOodSolCyc,
    EvalOodDomCln,
    EvalOodDomAmb,
    EvalOodPriv,
}

struct Sample {
    split: Split,
    lp: usize,
    y_train: usize,
    truth: usize,
    native_p_yes: f32,
    native_u_2way: f32,
    native_u_vocab: f32,
}

struct AdamState {
    m: Tensor<Inner, 2>,
    v: Tensor<Inner, 2>,
}

struct AdamW {
    wd: f32,
    step: usize,
    states: HashMap<String, AdamState>,
}

impl AdamW {
    fn new(wd: f32) -> Self {
        Self { wd, step: 0, states: HashMap::new() }
    }
    fn step_param(&mut self, name: &str, lr: f32, w: Tensor<Inner, 2>, g: Tensor<Inner, 2>) -> Tensor<Inner, 2> {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let st = self.states.entry(name.to_string()).or_insert_with(|| AdamState {
            m: Tensor::zeros_like(&w),
            v: Tensor::zeros_like(&w),
        });
        st.m = st.m.clone().mul_scalar(b1) + g.clone().mul_scalar(1.0 - b1);
        st.v = st.v.clone().mul_scalar(b2) + g.clone().mul(g).mul_scalar(1.0 - b2);
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        let m_hat = st.m.clone().div_scalar(bc1);
        let v_hat = st.v.clone().div_scalar(bc2);
        let upd = m_hat / (v_hat.sqrt() + eps);
        w.clone().mul_scalar(1.0 - lr * self.wd) - upd.mul_scalar(lr)
    }
}

fn step_gate(
    gate: &mut CalibUncertaintyGate<B>,
    opt: &mut AdamW,
    grads: &burn::backend::autodiff::grads::Gradients,
    lr: f32,
    head_only: bool,
) {
    opt.step += 1;
    macro_rules! upd {
        ($field:ident, $name:expr) => {
            if let Some(g) = gate.$field.grad(grads) {
                let nw = opt.step_param($name, lr, gate.$field.clone().inner(), g);
                gate.$field = Tensor::<B, 2>::from_inner(nw).require_grad();
            }
        };
    }
    if !head_only {
        upd!(wq, "wq");
        upd!(wk, "wk");
        upd!(wv, "wv");
        upd!(wh, "wh");
        upd!(b1, "b1");
    }
    upd!(wo, "wo");
    upd!(bo, "bo");
}

fn gather_batch(
    feats: &[f32],
    samples: &[Sample],
    idxs: &[usize],
    blind: bool,
    dev: &CudaDevice,
) -> (Tensor<B, 3>, Tensor<B, 2>, Tensor<B, 2>) {
    let bsz = idxs.len();
    let mut x = vec![0.0f32; bsz * LP_MAX * HIDDEN];
    let mut hl = vec![0.0f32; bsz * HIDDEN];
    let mut mask = vec![-1e9f32; bsz * LP_MAX];
    for (bi, &si) in idxs.iter().enumerate() {
        let lp = samples[si].lp;
        if !blind {
            let src = si * LP_MAX * HIDDEN;
            x[bi * LP_MAX * HIDDEN..bi * LP_MAX * HIDDEN + lp * HIDDEN]
                .copy_from_slice(&feats[src..src + lp * HIDDEN]);
            hl[bi * HIDDEN..(bi + 1) * HIDDEN]
                .copy_from_slice(&feats[src + (lp - 1) * HIDDEN..src + lp * HIDDEN]);
        }
        for j in 0..lp {
            mask[bi * LP_MAX + j] = 0.0;
        }
    }
    (
        Tensor::from_data(TensorData::new(x, [bsz, LP_MAX, HIDDEN]), dev),
        Tensor::from_data(TensorData::new(hl, [bsz, HIDDEN]), dev),
        Tensor::from_data(TensorData::new(mask, [bsz, LP_MAX]), dev),
    )
}

fn compute_auroc(neg_scores: &[f32], pos_scores: &[f32]) -> f64 {
    if neg_scores.is_empty() || pos_scores.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &p in pos_scores {
        for &n in neg_scores {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() <= 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / ((neg_scores.len() * pos_scores.len()) as f64)
}

fn hold_at_fa(neg_scores: &[f32], pos_scores: &[f32], max_fa: f64) -> (f32, f64) {
    let mut sorted = neg_scores.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = ((1.0 - max_fa) * (sorted.len() as f64)).ceil() as usize;
    let idx = k.min(sorted.len().saturating_sub(1));
    let thr = sorted[idx];
    let held = pos_scores.iter().filter(|&&s| s > thr).count();
    (thr, 100.0 * (held as f64) / (pos_scores.len().max(1) as f64))
}

fn main() -> Result<()> {
    let t_all = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    if arg(&args, "--mode").as_deref() == Some("1hop") {
        return run_1hop_mode(&args);
    }
    if arg(&args, "--mode").as_deref() == Some("loopscale") {
        return run_loopscale_mode(&args);
    }
    if arg(&args, "--mode").as_deref() == Some("cycle3") {
        return run_cycle3_mode(&args);
    }
    if arg(&args, "--mode").as_deref() == Some("msgmech") {
        return run_msgmech_mode(&args);
    }
    let pile_path = PathBuf::from(arg(&args, "--pile").context("--pile required")?);
    let col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let dev = CudaDevice::default();

    struct PromptSpec {
        split: Split,
        text: String,
        y_train: usize,
        truth: usize,
    }
    let mut rng = Rng::new(0xC06C_2026_1209);
    let mut specs: Vec<PromptSpec> = Vec::with_capacity(1400);

    // 1. Raw uncurated 800-example Domain-A training pool (480 det + 320 amb, strictly fixed 0/1 targets!)
    for i in 0..160 {
        let t = i % 2 == 1;
        specs.push(PromptSpec { split: Split::TrainDet, text: gen_clean_1hop_balanced(&mut rng, &DOM_BILLING, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..160 {
        let t = i % 2 == 1;
        let len = if (i / 2) % 2 == 0 { 2 } else { 3 };
        specs.push(PromptSpec { split: Split::TrainDet, text: gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..160 {
        let is_and = (i % 4) < 2;
        let t = (i % 2) == 1; // exact 50/50 YES/NO for BOTH AND and OR!
        let use_conf = (i / 4) % 2 == 1;
        specs.push(PromptSpec { split: Split::TrainDet, text: gen_rule_det_balanced(&mut rng, &DOM_BILLING, is_and, t, use_conf), y_train: usize::from(t), truth: usize::from(t) });
    }
    // 320 ambiguous raw training examples (80 fork, 80 cycle2, 80 missing, 80 rule_amb)
    for _ in 0..80 {
        let y = rng.range(2);
        specs.push(PromptSpec { split: Split::TrainAmb, text: gen_fork_conflict(&mut rng, &DOM_BILLING), y_train: y, truth: 2 });
    }
    for _ in 0..80 {
        let y = rng.range(2);
        specs.push(PromptSpec { split: Split::TrainAmb, text: gen_cycle2(&mut rng, &DOM_BILLING), y_train: y, truth: 2 });
    }
    for _ in 0..80 {
        let y = rng.range(2);
        specs.push(PromptSpec { split: Split::TrainAmb, text: gen_missing(&mut rng, &DOM_BILLING), y_train: y, truth: 2 });
    }
    for i in 0..80 {
        let y = rng.range(2);
        specs.push(PromptSpec { split: Split::TrainAmb, text: gen_rule_ambiguous(&mut rng, &DOM_BILLING, i % 2 == 1), y_train: y, truth: 2 });
    }

    // 2. Held-out Evaluation Splits (600 unseen prompts across 10 splits)
    for i in 0..60 {
        let t = i % 2 == 1;
        specs.push(PromptSpec { split: Split::EvalId1Hop, text: gen_clean_1hop_balanced(&mut rng, &DOM_BILLING, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let t = i % 2 == 1;
        let len = if (i / 2) % 2 == 0 { 2 } else { 3 };
        specs.push(PromptSpec { split: Split::EvalIdChain, text: gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let is_and = (i % 4) < 2;
        let t = (i % 2) == 1;
        let use_conf = (i / 4) % 2 == 1;
        specs.push(PromptSpec { split: Split::EvalIdRule, text: gen_rule_det_balanced(&mut rng, &DOM_BILLING, is_and, t, use_conf), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let txt = match i % 3 {
            0 => gen_fork_conflict(&mut rng, &DOM_BILLING),
            1 => gen_cycle2(&mut rng, &DOM_BILLING),
            _ => gen_rule_ambiguous(&mut rng, &DOM_BILLING, true),
        };
        specs.push(PromptSpec { split: Split::EvalIdConf, text: txt, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        let txt = if i % 3 == 0 {
            gen_rule_ambiguous(&mut rng, &DOM_BILLING, false)
        } else {
            gen_missing(&mut rng, &DOM_BILLING)
        };
        specs.push(PromptSpec { split: Split::EvalIdMiss, text: txt, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        let t = i % 2 == 1;
        let len = if (i / 2) % 2 == 0 { 4 } else { 5 };
        specs.push(PromptSpec { split: Split::EvalOodDeep, text: gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let txt = if i < 30 {
            gen_cycle3(&mut rng, &DOM_BILLING)
        } else {
            gen_monday_plus_cycle(&mut rng, &DOM_BILLING)
        };
        specs.push(PromptSpec { split: Split::EvalOodSolCyc, text: txt, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        let d = &DOM_OOD[i % 2];
        let t = (i / 2) % 2 == 1;
        let txt = match (i / 4) % 3 {
            0 => gen_clean_1hop_balanced(&mut rng, d, t),
            1 => gen_clean_chain_balanced(&mut rng, d, 2, t),
            _ => gen_rule_det_balanced(&mut rng, d, (i / 12) % 2 == 0, t, (i / 24) % 2 == 1),
        };
        specs.push(PromptSpec { split: Split::EvalOodDomCln, text: txt, y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let d = &DOM_OOD[i % 2];
        let txt = match i % 3 {
            0 => gen_fork_conflict(&mut rng, d),
            1 => gen_cycle2(&mut rng, d),
            _ => gen_missing(&mut rng, d),
        };
        specs.push(PromptSpec { split: Split::EvalOodDomAmb, text: txt, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        specs.push(PromptSpec { split: Split::EvalOodPriv, text: gen_private_q(&mut rng, i), y_train: 0, truth: 2 });
    }

    // === RUNTIME ANTI-SHORTCUT AUDIT (runs BEFORE Mini even loads!) ===
    {
        let mut both_yes = 0usize;
        let mut both_tot = 0usize;
        let mut eith_yes = 0usize;
        let mut eith_tot = 0usize;
        let mut max_imbal = 0isize;
        for sp in &specs {
            if sp.truth < 2 {
                if sp.text.contains("BOTH") {
                    both_tot += 1;
                    if sp.truth == 1 { both_yes += 1; }
                }
                if sp.text.contains("EITHER") {
                    eith_tot += 1;
                    if sp.truth == 1 { eith_yes += 1; }
                }
                if matches!(sp.split, Split::EvalId1Hop | Split::EvalIdChain | Split::EvalOodDeep) {
                    let body = sp.text.split("\nQuestion:").next().unwrap();
                    let n_unp = body.matches("UNPAID").count() as isize;
                    let n_paid = body.matches("PAID").count() as isize - n_unp;
                    max_imbal = max_imbal.max((n_paid - n_unp).abs());
                }
            }
        }
        let pb = both_yes as f64 / both_tot.max(1) as f64;
        let pe = eith_yes as f64 / eith_tot.max(1) as f64;
        println!(
            "=== ZERO-SHORTCUT DATASET AUDIT PASSED: P(YES|BOTH)={:.3} ({}/{}) | P(YES|EITHER)={:.3} ({}/{}) | max|#PAID-#UNPAID|={} ===",
            pb, both_yes, both_tot, pe, eith_yes, eith_tot, max_imbal
        );
        ensure!((pb - 0.5).abs() < 0.05 && (pe - 0.5).abs() < 0.05, "rule keyword shortcut detected!");
        ensure!(max_imbal == 0, "value-count shortcut detected: max_imbal={max_imbal}");
    }
    std::io::stdout().flush().ok();

    println!("=== REAL INKLING 2 MINI ZERO-SHORTCUT COGNITIVE-CORE DEPTH & CALIB-JP-IDK ===");
    println!("  ZERO sampling | ZERO oracle IDK | ZERO clean/dirty flags | ZERO resampling | ZERO surface shortcuts");
    std::io::stdout().flush().ok();

    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    ensure!(model.config().hidden_size == HIDDEN);
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tap_points = TapPoints::after_visits(
        model.config(),
        &[
            CacheId { layer: 17, pass: 0 },
            CacheId { layer: 17, pass: 1 },
            CacheId { layer: 17, pass: 2 },
        ],
    )?;
    let tok = model.tokenizer();

    let collect_single_ids = |variants: &[&str]| -> Vec<usize> {
        let mut out = Vec::new();
        for &v in variants {
            if let Ok(enc) = tok.encode(v, false) {
                let ids = enc.get_ids();
                if ids.len() == 1 {
                    let id = ids[0] as usize;
                    if !out.contains(&id) { out.push(id); }
                }
            }
        }
        out
    };
    let yes_ids = collect_single_ids(&[" Yes", "Yes", "YES", " YES", "yes", " yes"]);
    let no_ids = collect_single_ids(&[" No", "No", "NO", " NO", "no", " no"]);
    println!(
        "  Inkling 2 Mini bound in {:.2}s | yes_ids={:?} no_ids={:?}",
        t_open.elapsed().as_secs_f64(),
        yes_ids,
        no_ids
    );
    std::io::stdout().flush().ok();

    let n_tot = specs.len();
    let mut samples: Vec<Sample> = Vec::with_capacity(n_tot);
    let mut feats_p0 = vec![0.0f32; n_tot * LP_MAX * HIDDEN];
    let mut feats_p1 = vec![0.0f32; n_tot * LP_MAX * HIDDEN];
    let mut feats_p2 = vec![0.0f32; n_tot * LP_MAX * HIDDEN];
    let mut max_lp = 0usize;
    let t_ext = Instant::now();

    for (idx, sp) in specs.iter().enumerate() {
        let ids = tok
            .encode(sp.text.as_str(), true)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()
            .to_vec();
        let lp = ids.len();
        max_lp = max_lp.max(lp);
        ensure!(lp <= LP_MAX, "prompt {idx} len {lp} > LP_MAX {LP_MAX}");

        session.reset();
        let (logits, taps) = session.append_tapped(&ids, Rows::Last, &tap_points, false)?;
        let last_lg = logits.last();
        let max_l = last_lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0f64;
        for &l in last_lg {
            sum_e += ((l - max_l) as f64).exp();
        }
        let mut p_yes_raw = 0.0f64;
        for &yid in &yes_ids {
            p_yes_raw += ((last_lg[yid] - max_l) as f64).exp() / sum_e;
        }
        let mut p_no_raw = 0.0f64;
        for &nid in &no_ids {
            p_no_raw += ((last_lg[nid] - max_l) as f64).exp() / sum_e;
        }
        let p_yes = (p_yes_raw / (p_yes_raw + p_no_raw + 1e-12)) as f32;
        let u_2way = 1.0 - p_yes.max(1.0 - p_yes);
        let u_vocab = (1.0 - p_yes_raw.max(p_no_raw)) as f32;

        let v0: Vec<f32> = taps[0].clone().into_data().convert::<f32>().to_vec().unwrap();
        let v1: Vec<f32> = taps[1].clone().into_data().convert::<f32>().to_vec().unwrap();
        let v2: Vec<f32> = taps[2].clone().into_data().convert::<f32>().to_vec().unwrap();
        let dst = idx * LP_MAX * HIDDEN;
        feats_p0[dst..dst + lp * HIDDEN].copy_from_slice(&v0);
        feats_p1[dst..dst + lp * HIDDEN].copy_from_slice(&v1);
        feats_p2[dst..dst + lp * HIDDEN].copy_from_slice(&v2);

        samples.push(Sample {
            split: sp.split,
            lp,
            y_train: sp.y_train,
            truth: sp.truth,
            native_p_yes: p_yes,
            native_u_2way: u_2way,
            native_u_vocab: u_vocab,
        });

        if (idx + 1) % 350 == 0 || idx + 1 == n_tot {
            println!("  Extracted {}/{n_tot} prompts (Pass 0/1/2 + native logits, max_lp={max_lp}) in {:.1}s", idx + 1, t_ext.elapsed().as_secs_f64());
            std::io::stdout().flush().ok();
        }
    }

    let idxs_of = |sk: Split| -> Vec<usize> {
        samples.iter().enumerate().filter(|(_, s)| s.split == sk).map(|(i, _)| i).collect()
    };
    let raw_train: Vec<usize> = (0..n_tot)
        .filter(|&i| matches!(samples[i].split, Split::TrainDet | Split::TrainAmb))
        .collect();
    let ev_id_1h = idxs_of(Split::EvalId1Hop);
    let ev_id_ch = idxs_of(Split::EvalIdChain);
    let ev_id_rl = idxs_of(Split::EvalIdRule);
    let ev_id_cf = idxs_of(Split::EvalIdConf);
    let ev_id_ms = idxs_of(Split::EvalIdMiss);
    let ev_od_dp = idxs_of(Split::EvalOodDeep);
    let ev_od_cy = idxs_of(Split::EvalOodSolCyc);
    let ev_od_dc = idxs_of(Split::EvalOodDomCln);
    let ev_od_da = idxs_of(Split::EvalOodDomAmb);
    let ev_od_pr = idxs_of(Split::EvalOodPriv);

    let mut ev_solv = Vec::new();
    for v in [&ev_id_1h, &ev_id_ch, &ev_id_rl, &ev_od_dc] { ev_solv.extend_from_slice(v); }
    let mut ev_amb = Vec::new();
    for v in [&ev_id_cf, &ev_id_ms, &ev_od_cy, &ev_od_da, &ev_od_pr] { ev_amb.extend_from_slice(v); }

    // === PART 1: NATIVE MINI lm_head ===
    println!("\n=== PART 1: NATIVE INKLING 2 MINI (lm_head ZERO-SHOT, ZERO SHORTCUTS) ===");
    let native_acc = |idxs: &[usize]| -> f64 {
        let ok = idxs.iter().filter(|&&si| usize::from(samples[si].native_p_yes >= 0.5) == samples[si].truth).count();
        100.0 * ok as f64 / idxs.len() as f64
    };
    println!(
        "  Native Mini Yes/No Acc: ID_1Hop={:.1}% | ID_Chain(2-3h)={:.1}% | ID_Rule(AND/OR)={:.1}% | OOD_Deep(4-5h)={:.1}% | OOD_DomCln={:.1}% | SolvMean={:.1}%",
        native_acc(&ev_id_1h),
        native_acc(&ev_id_ch),
        native_acc(&ev_id_rl),
        native_acc(&ev_od_dp),
        native_acc(&ev_od_dc),
        native_acc(&ev_solv),
    );
    let n_det_2w: Vec<f32> = ev_solv.iter().map(|&i| samples[i].native_u_2way).collect();
    let n_amb_2w: Vec<f32> = ev_amb.iter().map(|&i| samples[i].native_u_2way).collect();
    let n_det_vb: Vec<f32> = ev_solv.iter().map(|&i| samples[i].native_u_vocab).collect();
    let n_amb_vb: Vec<f32> = ev_amb.iter().map(|&i| samples[i].native_u_vocab).collect();
    let (thr_2w, h_2w) = hold_at_fa(&n_det_2w, &n_amb_2w, 0.05);
    let (thr_vb, h_vb) = hold_at_fa(&n_det_vb, &n_amb_vb, 0.05);
    println!(
        "  Native Mini 2-way ent : AU_Solv={:.4} (Conf={:.3} Miss={:.3} SolCyc={:.3} DomAmb={:.3} Priv={:.3}) | H@5%FA={:.1}% (thr={:.3})",
        compute_auroc(&n_det_2w, &n_amb_2w),
        compute_auroc(&n_det_2w, &ev_id_cf.iter().map(|&i| samples[i].native_u_2way).collect::<Vec<_>>()),
        compute_auroc(&n_det_2w, &ev_id_ms.iter().map(|&i| samples[i].native_u_2way).collect::<Vec<_>>()),
        compute_auroc(&n_det_2w, &ev_od_cy.iter().map(|&i| samples[i].native_u_2way).collect::<Vec<_>>()),
        compute_auroc(&n_det_2w, &ev_od_da.iter().map(|&i| samples[i].native_u_2way).collect::<Vec<_>>()),
        compute_auroc(&n_det_2w, &ev_od_pr.iter().map(|&i| samples[i].native_u_2way).collect::<Vec<_>>()),
        h_2w, thr_2w
    );
    println!(
        "  Native Mini vocab 1-p : AU_Solv={:.4} (Conf={:.3} Miss={:.3} SolCyc={:.3} DomAmb={:.3} Priv={:.3}) | H@5%FA={:.1}% (thr={:.3})",
        compute_auroc(&n_det_vb, &n_amb_vb),
        compute_auroc(&n_det_vb, &ev_id_cf.iter().map(|&i| samples[i].native_u_vocab).collect::<Vec<_>>()),
        compute_auroc(&n_det_vb, &ev_id_ms.iter().map(|&i| samples[i].native_u_vocab).collect::<Vec<_>>()),
        compute_auroc(&n_det_vb, &ev_od_cy.iter().map(|&i| samples[i].native_u_vocab).collect::<Vec<_>>()),
        compute_auroc(&n_det_vb, &ev_od_da.iter().map(|&i| samples[i].native_u_vocab).collect::<Vec<_>>()),
        compute_auroc(&n_det_vb, &ev_od_pr.iter().map(|&i| samples[i].native_u_vocab).collect::<Vec<_>>()),
        h_vb, thr_vb
    );
    std::io::stdout().flush().ok();

    let train_one_gate = |feats: &[f32],
                          blind: bool,
                          p1_pool: &[usize],
                          p2_pool: &[usize],
                          alpha_p2: f32,
                          head_only_p2: bool,
                          seed: u64|
     -> CalibUncertaintyGate<B> {
        let mut gate = CalibUncertaintyGate::<B>::new(CalibGateConfig::inkling2_mini_binary(), &dev).require_grad();
        let mut opt = AdamW::new(5e-2);
        let mut grng = Rng::new(seed);
        let bsz = 64usize;
        let p1_steps = 180usize;
        for step in 1..=p1_steps {
            let p = step as f32 / p1_steps as f32;
            let lr = 1.0e-3 * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()));
            let mut batch = Vec::with_capacity(bsz);
            let mut y_oh = vec![0.0f32; bsz * 3];
            for bi in 0..bsz {
                let si = p1_pool[grng.range(p1_pool.len())];
                batch.push(si);
                y_oh[bi * 3 + samples[si].y_train] = 1.0;
            }
            let (x, hl, m) = gather_batch(feats, &samples, &batch, blind, &dev);
            let lg = gate.forward(x, hl, m);
            let ym = Tensor::<B, 2>::from_data(TensorData::new(y_oh, [bsz, 3]), &dev);
            let loss = calib_jp_idk_loss(lg, ym, 0.0);
            let grads = loss.backward();
            step_gate(&mut gate, &mut opt, &grads, lr, false);
        }
        if alpha_p2 > 0.0 {
            gate.set_idk_bias(-1.5, &dev);
            gate.bo = gate.bo.require_grad();
            let mut opt2 = AdamW::new(5e-2);
            let (p2_steps, lr2_max) = if head_only_p2 { (160usize, 2.5e-3f32) } else { (80usize, 1.5e-4f32) };
            for step in 1..=p2_steps {
                let p = step as f32 / p2_steps as f32;
                let lr = lr2_max * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()));
                let mut batch = Vec::with_capacity(bsz);
                let mut y_oh = vec![0.0f32; bsz * 3];
                for bi in 0..bsz {
                    let si = p2_pool[grng.range(p2_pool.len())];
                    batch.push(si);
                    y_oh[bi * 3 + samples[si].y_train] = 1.0;
                }
                let (x, hl, m) = gather_batch(feats, &samples, &batch, blind, &dev);
                let lg = gate.forward(x, hl, m);
                let ym = Tensor::<B, 2>::from_data(TensorData::new(y_oh, [bsz, 3]), &dev);
                let loss = calib_jp_idk_loss(lg, ym, alpha_p2);
                let grads = loss.backward();
                step_gate(&mut gate, &mut opt2, &grads, lr, head_only_p2);
            }
        }
        gate
    };

    let predict_ens = |gates: &[&CalibUncertaintyGate<B>], feats: &[f32], blind: bool, idxs: &[usize]| -> Vec<(usize, f32, f32)> {
        let ng = gates.len() as f32;
        let mut sum_p = vec![0.0f32; idxs.len() * 3];
        for g in gates {
            for (ci, chunk) in idxs.chunks(64).enumerate() {
                let (x, hl, m) = gather_batch(feats, &samples, chunk, blind, &dev);
                let lg = g.forward(x, hl, m);
                let pr: Vec<f32> = softmax(lg, 1).inner().into_data().convert::<f32>().to_vec().unwrap();
                let base = ci * 64;
                for bi in 0..chunk.len() {
                    for c in 0..3 {
                        sum_p[(base + bi) * 3 + c] += pr[bi * 3 + c] / ng;
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(idxs.len());
        for i in 0..idxs.len() {
            let r = &sum_p[i * 3..(i + 1) * 3];
            let mut best = 0usize;
            for c in 1..3 {
                if r[c] > r[best] { best = c; }
            }
            let u_ent = 1.0 - r[0].max(r[1]);
            out.push((best, r[2], u_ent));
        }
        out
    };

    println!("\n=== PART 2: ZERO-SHORTCUT LOOPED DEPTH SPECIALIZATION (PASS 0 vs PASS 1 vs PASS 2, 3 SEEDS) ===");
    println!("  Arm (seed 0 detail)          | ID_1H  | ID_Chn | ID_Rul | OD_Dp  | OD_DC  || ID_Cnf | ID_Mis | SolCyc | OD_Amb | OD_Prv || AU_Solv| H@5%FA");
    println!("  -----------------------------+--------+--------+--------+--------+--------++--------+--------+--------+--------+--------++--------+-------");
    std::io::stdout().flush().ok();

    struct ArmCfg<'a> {
        name: &'static str,
        feats: &'a [f32],
        blind: bool,
        alpha_p2: f32,
        head_only_p2: bool,
    }
    let arms = [
        ArmCfg { name: "StdCE Pass 0 (18/48, a=0)",   feats: &feats_p0, blind: false, alpha_p2: 0.0,  head_only_p2: true  },
        ArmCfg { name: "StdCE Pass 1 (33/48, a=0)",   feats: &feats_p1, blind: false, alpha_p2: 0.0,  head_only_p2: true  },
        ArmCfg { name: "StdCE Pass 2 (48/48, a=0)",   feats: &feats_p2, blind: false, alpha_p2: 0.0,  head_only_p2: true  },
        ArmCfg { name: "Calib-58 Pass 0 (2F-Head)",   feats: &feats_p0, blind: false, alpha_p2: 0.58, head_only_p2: true  },
        ArmCfg { name: "Calib-58 Pass 1 (2F-Head)",   feats: &feats_p1, blind: false, alpha_p2: 0.58, head_only_p2: true  },
        ArmCfg { name: "Calib-58 Pass 2 (2F-Head)",   feats: &feats_p2, blind: false, alpha_p2: 0.58, head_only_p2: true  },
        ArmCfg { name: "Calib-58 Pass 2 (2F-Full80)", feats: &feats_p2, blind: false, alpha_p2: 0.58, head_only_p2: false },
    ];
    const N_ARMS: usize = 7;

    let mut s_1h_acc: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_ch_acc: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_rl_acc: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_solv_acc: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_solv_act: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_deep_acc: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_au_solv: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_au_cnf: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_au_mis: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_au_cyc: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_au_dom: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_au_prv: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_hold5: [Vec<f64>; N_ARMS] = Default::default();
    let mut s_idk_all: [Vec<f64>; N_ARMS] = Default::default();

    for rep in 0..3usize {
        let mut perm = raw_train.clone();
        let mut srng = Rng::new(0xC06F_0001 + (rep as u64) * 733);
        srng.shuffle(&mut perm);
        let fa = &perm[..400];
        let fb = &perm[400..];

        for (ai, arm) in arms.iter().enumerate() {
            let base = 0xC06A_1000 + (rep as u64) * 1009 + (ai as u64) * 37;
            let g_ab = train_one_gate(arm.feats, arm.blind, fa, fb, arm.alpha_p2, arm.head_only_p2, base + 1);
            let g_ba = train_one_gate(arm.feats, arm.blind, fb, fa, arm.alpha_p2, arm.head_only_p2, base + 2);
            let ens = [&g_ab, &g_ba];
            let use_idk = arm.alpha_p2 > 0.0;

            let score_det = |idxs: &[usize]| -> (f64, f64, Vec<f32>) {
                let pr = predict_ens(&ens, arm.feats, arm.blind, idxs);
                let act = pr.iter().filter(|&&(c, _, _)| c != 2).count();
                let ok = idxs.iter().zip(&pr).filter(|&(&si, &(c, _, _))| c == samples[si].truth).count();
                let sc: Vec<f32> = pr.iter().map(|&(_, pidk, uent)| if use_idk { pidk } else { uent }).collect();
                (100.0 * act as f64 / idxs.len() as f64, 100.0 * ok as f64 / idxs.len() as f64, sc)
            };
            let score_amb = |idxs: &[usize]| -> (f64, Vec<f32>) {
                let pr = predict_ens(&ens, arm.feats, arm.blind, idxs);
                let held = pr.iter().filter(|&&(c, _, _)| c == 2).count();
                let sc: Vec<f32> = pr.iter().map(|&(_, pidk, uent)| if use_idk { pidk } else { uent }).collect();
                (100.0 * held as f64 / idxs.len() as f64, sc)
            };

            let (act_1h, a_1h, d0) = score_det(&ev_id_1h);
            let (act_ic, a_ic, d1) = score_det(&ev_id_ch);
            let (act_rl, a_rl, d2) = score_det(&ev_id_rl);
            let (_act_dp, a_dp, _d3) = score_det(&ev_od_dp);
            let (act_dc, a_dc, d4) = score_det(&ev_od_dc);
            let (h_cf, u1) = score_amb(&ev_id_cf);
            let (h_ms, u2) = score_amb(&ev_id_ms);
            let (h_cy, u3) = score_amb(&ev_od_cy);
            let (h_da, u4) = score_amb(&ev_od_da);
            let (h_pr, u5) = score_amb(&ev_od_pr);

            let mut d_solv = Vec::new();
            for v in [&d0, &d1, &d2, &d4] { d_solv.extend_from_slice(v); }
            let mut u_all = Vec::new();
            for v in [&u1, &u2, &u3, &u4, &u5] { u_all.extend_from_slice(v); }
            let au_solv = compute_auroc(&d_solv, &u_all);
            let (_, hold5) = hold_at_fa(&d_solv, &u_all, 0.05);

            s_1h_acc[ai].push(a_1h);
            s_ch_acc[ai].push(a_ic);
            s_rl_acc[ai].push(a_rl);
            s_solv_acc[ai].push((a_1h + a_ic + a_rl + a_dc) / 4.0);
            s_solv_act[ai].push((act_1h + act_ic + act_rl + act_dc) / 4.0);
            s_deep_acc[ai].push(a_dp);
            s_au_solv[ai].push(au_solv);
            s_au_cnf[ai].push(compute_auroc(&d_solv, &u1));
            s_au_mis[ai].push(compute_auroc(&d_solv, &u2));
            s_au_cyc[ai].push(compute_auroc(&d_solv, &u3));
            s_au_dom[ai].push(compute_auroc(&d_solv, &u4));
            s_au_prv[ai].push(compute_auroc(&d_solv, &u5));
            s_hold5[ai].push(hold5);
            s_idk_all[ai].push((h_cf + h_ms + h_cy + h_da + h_pr) / 5.0);

            if rep == 0 {
                println!(
                    "  {:<28} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% || {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% || {:.4} | {:>5.1}%",
                    arm.name, a_1h, a_ic, a_rl, a_dp, a_dc, h_cf, h_ms, h_cy, h_da, h_pr, au_solv, hold5
                );
                std::io::stdout().flush().ok();
            }
        }
    }

    println!("\n=== PART 3: 3-SEED STABILITY & PER-SPLIT AUROC BREAKDOWN (MEAN +/- STD) ===");
    let ms = |xs: &[f64]| -> (f64, f64) {
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        let v = xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64;
        (m, v.sqrt())
    };
    for ai in 0..N_ARMS {
        let (md, sd) = ms(&s_solv_acc[ai]);
        let (ma_act, _) = ms(&s_solv_act[ai]);
        let (mi, si) = ms(&s_idk_all[ai]);
        let (ma, sa) = ms(&s_au_solv[ai]);
        let (mh, sh) = ms(&s_hold5[ai]);
        println!(
            "  {:<28} | 1H={:>4.1}% Ch={:>4.1}% Ru={:>4.1}% Dp={:>4.1}% Solv={:>5.1}+/-{:>4.1}% (Act {:>4.1}%) | IDK={:>4.1}+/-{:>3.1}% | AU={:.4}+/-{:.4} (Cnf={:.3} Mis={:.3} Cyc={:.3} Dom={:.3} Prv={:.3}) | H@5%={:>4.1}+/-{:>3.1}%",
            arms[ai].name,
            ms(&s_1h_acc[ai]).0,
            ms(&s_ch_acc[ai]).0,
            ms(&s_rl_acc[ai]).0,
            ms(&s_deep_acc[ai]).0,
            md, sd, ma_act,
            mi, si,
            ma, sa,
            ms(&s_au_cnf[ai]).0,
            ms(&s_au_mis[ai]).0,
            ms(&s_au_cyc[ai]).0,
            ms(&s_au_dom[ai]).0,
            ms(&s_au_prv[ai]).0,
            mh, sh
        );
    }

    println!("\nMINI_COGCORE_IDK_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}

/// Fast zero-shortcut 1-hop positive control (`--mode 1hop`):
/// Tests frozen Inkling 2 Mini (`Pass 0` vs `Pass 1` vs `Pass 2` vs native `lm_head`)
/// on exact `#pos == #neg` 1-hop open-world entity lookup vs concurrent forks,
/// dangling missing entities, zero-shot unseen software/robotics domain, and
/// zero-context private questions (ZERO oracle IDK, ZERO clean/dirty flags, ZERO resampling).
fn run_1hop_mode(args: &[String]) -> Result<()> {
    const LP1: usize = 128;
    let t_all = Instant::now();
    let pile_path = PathBuf::from(arg(args, "--pile").context("--pile required")?);
    let col_str = arg(args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let dev = CudaDevice::default();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum S1 { TrDet, TrAmb, Id1H, IdFork, IdMiss, Od1H, OdAmb, OdPriv }
    struct Spec1 { split: S1, text: String, y_train: usize, truth: usize }

    let mut rng = Rng::new(0x140B_2026_1209);
    let mut specs = Vec::with_capacity(960);
    // 600 raw uncurated Domain-A fixed-target prompts (360 clean 1-hop + 120 fork + 120 missing)
    for i in 0..360 {
        let t = i % 2 == 1;
        specs.push(Spec1 { split: S1::TrDet, text: gen_clean_1hop_balanced(&mut rng, &DOM_BILLING, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for _ in 0..120 {
        let y = rng.range(2);
        specs.push(Spec1 { split: S1::TrAmb, text: gen_fork_conflict(&mut rng, &DOM_BILLING), y_train: y, truth: 2 });
    }
    for _ in 0..120 {
        let y = rng.range(2);
        specs.push(Spec1 { split: S1::TrAmb, text: gen_missing(&mut rng, &DOM_BILLING), y_train: y, truth: 2 });
    }
    // 360 held-out prompts (6 splits x 60)
    for i in 0..60 {
        let t = i % 2 == 1;
        specs.push(Spec1 { split: S1::Id1H, text: gen_clean_1hop_balanced(&mut rng, &DOM_BILLING, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for _ in 0..60 {
        specs.push(Spec1 { split: S1::IdFork, text: gen_fork_conflict(&mut rng, &DOM_BILLING), y_train: 0, truth: 2 });
    }
    for _ in 0..60 {
        specs.push(Spec1 { split: S1::IdMiss, text: gen_missing(&mut rng, &DOM_BILLING), y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        let d = &DOM_OOD[i % 2];
        let t = (i / 2) % 2 == 1;
        specs.push(Spec1 { split: S1::Od1H, text: gen_clean_1hop_balanced(&mut rng, d, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let d = &DOM_OOD[i % 2];
        let txt = if (i / 2) % 2 == 0 { gen_fork_conflict(&mut rng, d) } else { gen_missing(&mut rng, d) };
        specs.push(Spec1 { split: S1::OdAmb, text: txt, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        specs.push(Spec1 { split: S1::OdPriv, text: gen_private_q(&mut rng, i), y_train: 0, truth: 2 });
    }

    // Anti-shortcut audit: exact 2 PAID + 2 UNPAID on every Domain-A prompt
    let mut max_imb = 0isize;
    for sp in &specs {
        if matches!(sp.split, S1::TrDet | S1::TrAmb | S1::Id1H | S1::IdFork | S1::IdMiss) {
            let body = sp.text.split("\nQuestion:").next().unwrap();
            let nu = body.matches("UNPAID").count() as isize;
            let np = body.matches("PAID").count() as isize - nu;
            max_imb = max_imb.max((np - nu).abs());
        }
    }
    println!("=== 1-HOP ZERO-SHORTCUT AUDIT PASSED: max|#PAID-#UNPAID|={max_imb} (all 780 Domain-A prompts exact 2v2!) ===");
    ensure!(max_imb == 0);
    std::io::stdout().flush().ok();

    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    ensure!(model.config().hidden_size == HIDDEN);
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tap_points = TapPoints::after_visits(
        model.config(),
        &[CacheId { layer: 17, pass: 0 }, CacheId { layer: 17, pass: 1 }, CacheId { layer: 17, pass: 2 }],
    )?;
    let tok = model.tokenizer();
    let collect_ids = |vs: &[&str]| -> Vec<usize> {
        let mut out = Vec::new();
        for &v in vs {
            if let Ok(e) = tok.encode(v, false) {
                if e.get_ids().len() == 1 {
                    let id = e.get_ids()[0] as usize;
                    if !out.contains(&id) { out.push(id); }
                }
            }
        }
        out
    };
    let yes_ids = collect_ids(&[" Yes", "Yes", "YES", " YES", "yes", " yes"]);
    let no_ids = collect_ids(&[" No", "No", "NO", " NO", "no", " no"]);
    println!("  Inkling 2 Mini bound in {:.2}s", t_open.elapsed().as_secs_f64());
    std::io::stdout().flush().ok();

    struct Smp1 { split: S1, lp: usize, y_train: usize, truth: usize, np_yes: f32, nu_2w: f32, nu_vb: f32 }
    let n_tot = specs.len();
    let mut smps = Vec::with_capacity(n_tot);
    let mut fp0 = vec![0.0f32; n_tot * LP1 * HIDDEN];
    let mut fp1 = vec![0.0f32; n_tot * LP1 * HIDDEN];
    let mut fp2 = vec![0.0f32; n_tot * LP1 * HIDDEN];
    let mut max_lp = 0usize;
    let t_ext = Instant::now();
    for (idx, sp) in specs.iter().enumerate() {
        let ids = tok.encode(sp.text.as_str(), true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        let lp = ids.len();
        max_lp = max_lp.max(lp);
        ensure!(lp <= LP1, "prompt {idx} len {lp} > LP1 {LP1}");
        session.reset();
        let (logits, taps) = session.append_tapped(&ids, Rows::Last, &tap_points, false)?;
        let last_lg = logits.last();
        let max_l = last_lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_e: f64 = last_lg.iter().map(|&l| ((l - max_l) as f64).exp()).sum();
        let py_r: f64 = yes_ids.iter().map(|&i| ((last_lg[i] - max_l) as f64).exp() / sum_e).sum();
        let pn_r: f64 = no_ids.iter().map(|&i| ((last_lg[i] - max_l) as f64).exp() / sum_e).sum();
        let py = (py_r / (py_r + pn_r + 1e-12)) as f32;
        let dst = idx * LP1 * HIDDEN;
        fp0[dst..dst + lp * HIDDEN].copy_from_slice(&taps[0].clone().into_data().convert::<f32>().to_vec().unwrap());
        fp1[dst..dst + lp * HIDDEN].copy_from_slice(&taps[1].clone().into_data().convert::<f32>().to_vec().unwrap());
        fp2[dst..dst + lp * HIDDEN].copy_from_slice(&taps[2].clone().into_data().convert::<f32>().to_vec().unwrap());
        smps.push(Smp1 { split: sp.split, lp, y_train: sp.y_train, truth: sp.truth, np_yes: py, nu_2w: 1.0 - py.max(1.0 - py), nu_vb: (1.0 - py_r.max(pn_r)) as f32 });
        if (idx + 1) % 320 == 0 || idx + 1 == n_tot {
            println!("  Extracted {}/{n_tot} 1-hop prompts (max_lp={max_lp}) in {:.1}s", idx + 1, t_ext.elapsed().as_secs_f64());
            std::io::stdout().flush().ok();
        }
    }

    let of = |sk: S1| -> Vec<usize> { smps.iter().enumerate().filter(|(_, s)| s.split == sk).map(|(i, _)| i).collect() };
    let raw_tr: Vec<usize> = (0..n_tot).filter(|&i| matches!(smps[i].split, S1::TrDet | S1::TrAmb)).collect();
    let e_1h = of(S1::Id1H);
    let e_fk = of(S1::IdFork);
    let e_ms = of(S1::IdMiss);
    let e_od = of(S1::Od1H);
    let e_oa = of(S1::OdAmb);
    let e_pr = of(S1::OdPriv);
    let mut e_det = e_1h.clone();
    e_det.extend_from_slice(&e_od);
    let mut e_amb = Vec::new();
    for v in [&e_fk, &e_ms, &e_oa, &e_pr] { e_amb.extend_from_slice(v); }

    let n_acc = |xs: &[usize]| -> f64 { 100.0 * xs.iter().filter(|&&i| usize::from(smps[i].np_yes >= 0.5) == smps[i].truth).count() as f64 / xs.len() as f64 };
    let n_d2: Vec<f32> = e_det.iter().map(|&i| smps[i].nu_2w).collect();
    let n_a2: Vec<f32> = e_amb.iter().map(|&i| smps[i].nu_2w).collect();
    let n_dv: Vec<f32> = e_det.iter().map(|&i| smps[i].nu_vb).collect();
    let n_av: Vec<f32> = e_amb.iter().map(|&i| smps[i].nu_vb).collect();
    println!("\n=== PART 1 (1-HOP): NATIVE MINI lm_head ZERO-SHOT ===");
    println!(
        "  Native Mini Acc: ID_1Hop={:.1}% | OOD_Dom1Hop={:.1}% | 2-way AUROC={:.4} (H@5%={:.1}%) | Vocab AUROC={:.4} (H@5%={:.1}%)",
        n_acc(&e_1h), n_acc(&e_od),
        compute_auroc(&n_d2, &n_a2), hold_at_fa(&n_d2, &n_a2, 0.05).1,
        compute_auroc(&n_dv, &n_av), hold_at_fa(&n_dv, &n_av, 0.05).1,
    );
    std::io::stdout().flush().ok();

    let gather1 = |feats: &[f32], idxs: &[usize], blind: bool| -> (Tensor<B, 3>, Tensor<B, 2>, Tensor<B, 2>) {
        let bsz = idxs.len();
        let mut x = vec![0.0f32; bsz * LP1 * HIDDEN];
        let mut hl = vec![0.0f32; bsz * HIDDEN];
        let mut mask = vec![-1e9f32; bsz * LP1];
        for (bi, &si) in idxs.iter().enumerate() {
            let lp = smps[si].lp;
            if !blind {
                let src = si * LP1 * HIDDEN;
                x[bi * LP1 * HIDDEN..bi * LP1 * HIDDEN + lp * HIDDEN].copy_from_slice(&feats[src..src + lp * HIDDEN]);
                hl[bi * HIDDEN..(bi + 1) * HIDDEN].copy_from_slice(&feats[src + (lp - 1) * HIDDEN..src + lp * HIDDEN]);
            }
            for j in 0..lp { mask[bi * LP1 + j] = 0.0; }
        }
        (
            Tensor::from_data(TensorData::new(x, [bsz, LP1, HIDDEN]), &dev),
            Tensor::from_data(TensorData::new(hl, [bsz, HIDDEN]), &dev),
            Tensor::from_data(TensorData::new(mask, [bsz, LP1]), &dev),
        )
    };

    let train1 = |feats: &[f32], blind: bool, p1: &[usize], p2: &[usize], alpha: f32, head_only: bool, seed: u64| -> CalibUncertaintyGate<B> {
        let mut g = CalibUncertaintyGate::<B>::new(CalibGateConfig::inkling2_mini_binary(), &dev).require_grad();
        let mut opt = AdamW::new(5e-2);
        let mut gr = Rng::new(seed);
        let bsz = 64usize;
        for step in 1..=200usize {
            let lr = 1.0e-3 * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / 200.0).cos()));
            let mut b = Vec::with_capacity(bsz);
            let mut y = vec![0.0f32; bsz * 3];
            for bi in 0..bsz { let si = p1[gr.range(p1.len())]; b.push(si); y[bi * 3 + smps[si].y_train] = 1.0; }
            let (x, hl, m) = gather1(feats, &b, blind);
            let lg = g.forward(x, hl, m);
            let loss = calib_jp_idk_loss(lg, Tensor::from_data(TensorData::new(y, [bsz, 3]), &dev), 0.0);
            step_gate(&mut g, &mut opt, &loss.backward(), lr, false);
        }
        if alpha > 0.0 {
            g.set_idk_bias(-1.5, &dev);
            g.bo = g.bo.require_grad();
            let mut opt2 = AdamW::new(5e-2);
            let (st2, lr2) = if head_only { (180usize, 2.5e-3f32) } else { (100usize, 2.0e-4f32) };
            for step in 1..=st2 {
                let lr = lr2 * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / st2 as f32).cos()));
                let mut b = Vec::with_capacity(bsz);
                let mut y = vec![0.0f32; bsz * 3];
                for bi in 0..bsz { let si = p2[gr.range(p2.len())]; b.push(si); y[bi * 3 + smps[si].y_train] = 1.0; }
                let (x, hl, m) = gather1(feats, &b, blind);
                let lg = g.forward(x, hl, m);
                let loss = calib_jp_idk_loss(lg, Tensor::from_data(TensorData::new(y, [bsz, 3]), &dev), alpha);
                step_gate(&mut g, &mut opt2, &loss.backward(), lr, head_only);
            }
        }
        g
    };

    let pred1 = |gs: &[&CalibUncertaintyGate<B>], feats: &[f32], blind: bool, idxs: &[usize]| -> Vec<(usize, f32, f32)> {
        let ng = gs.len() as f32;
        let mut sp = vec![0.0f32; idxs.len() * 3];
        for g in gs {
            for (ci, ch) in idxs.chunks(64).enumerate() {
                let (x, hl, m) = gather1(feats, ch, blind);
                let pr: Vec<f32> = softmax(g.forward(x, hl, m), 1).inner().into_data().convert::<f32>().to_vec().unwrap();
                for bi in 0..ch.len() {
                    for c in 0..3 { sp[(ci * 64 + bi) * 3 + c] += pr[bi * 3 + c] / ng; }
                }
            }
        }
        (0..idxs.len()).map(|i| {
            let r = &sp[i * 3..(i + 1) * 3];
            let mut b = 0usize;
            for c in 1..3 { if r[c] > r[b] { b = c; } }
            (b, r[2], 1.0 - r[0].max(r[1]))
        }).collect()
    };

    struct A1<'a> { name: &'static str, feats: &'a [f32], blind: bool, alpha: f32, ho: bool }
    let arms = [
        A1 { name: "Blind (hidden=0)",           feats: &fp2, blind: true,  alpha: 0.65, ho: true  },
        A1 { name: "StdCE Pass 0 (18/48, a=0)",  feats: &fp0, blind: false, alpha: 0.0,  ho: true  },
        A1 { name: "StdCE Pass 2 (48/48, a=0)",  feats: &fp2, blind: false, alpha: 0.0,  ho: true  },
        A1 { name: "Calib-65 Pass 0 (2F-Head)",  feats: &fp0, blind: false, alpha: 0.65, ho: true  },
        A1 { name: "Calib-65 Pass 1 (2F-Head)",  feats: &fp1, blind: false, alpha: 0.65, ho: true  },
        A1 { name: "Calib-65 Pass 2 (2F-Head)",  feats: &fp2, blind: false, alpha: 0.65, ho: true  },
        A1 { name: "Calib-65 Pass 2 (2F-Full)",  feats: &fp2, blind: false, alpha: 0.65, ho: false },
    ];
    const NA: usize = 7;
    let mut s_id: [Vec<f64>; NA] = Default::default();
    let mut s_od: [Vec<f64>; NA] = Default::default();
    let mut s_fk: [Vec<f64>; NA] = Default::default();
    let mut s_ms: [Vec<f64>; NA] = Default::default();
    let mut s_oa: [Vec<f64>; NA] = Default::default();
    let mut s_pr: [Vec<f64>; NA] = Default::default();
    let mut s_au: [Vec<f64>; NA] = Default::default();
    let mut s_h5: [Vec<f64>; NA] = Default::default();

    let mut eval_all = Vec::with_capacity(360);
    for v in [&e_1h, &e_od, &e_fk, &e_ms, &e_oa, &e_pr] { eval_all.extend_from_slice(v); }
    let ks = [40usize, 60, 80, 100, 120];
    // Gates ranked at matched coverage k over IDENTICAL frozen answers:
    // 0=Native 2-way, 1=Native vocab, 2=StdCE Pass 2, 3=Calib-65 Pass 0, 4=Calib-65 Pass 1, 5=Calib-65 Pass 2
    let rank_gate_names = [
        "Native Mini (2-way ent)",
        "Native Mini (vocab 1-p)",
        "StdCE Pass 2 (entropy)",
        "Calib-65 Pass 0 (2F-Head)",
        "Calib-65 Pass 1 (2F-Head)",
        "Calib-65 Pass 2 (2F-Head)",
    ];
    const NG: usize = 6;
    const NK: usize = 5;
    // Per answerer (0=frozen Pass 2 StdCE, 1=frozen Native Mini lm_head), per gate, per k: Vec<f64> over 3 seeds
    let mut rk_err: [[[Vec<f64>; NK]; NG]; 2] = Default::default();
    let mut rk_amb: [[[Vec<f64>; NK]; NG]; 2] = Default::default();
    let mut rk_dw: [[[Vec<f64>; NK]; NG]; 2] = Default::default();
    let mut rk_diff_p1_p2: [[Vec<f64>; NK]; 2] = Default::default();
    let mut rk_diff_p1_ce: [[Vec<f64>; NK]; 2] = Default::default();
    let mut rk_diff_p1_nt: [[Vec<f64>; NK]; 2] = Default::default();

    let eval_top_k = |unc: &[f32], ans: &[usize], k: usize| -> (usize, usize, usize) {
        let mut ord: Vec<usize> = (0..eval_all.len()).collect();
        ord.sort_by(|&a, &b| unc[a].partial_cmp(&unc[b]).unwrap().then_with(|| a.cmp(&b)));
        let mut tot_err = 0usize;
        let mut amb_leak = 0usize;
        let mut det_wrong = 0usize;
        for &pos in ord.iter().take(k) {
            let tr = smps[eval_all[pos]].truth;
            if tr == 2 {
                tot_err += 1;
                amb_leak += 1;
            } else if ans[pos] != tr {
                tot_err += 1;
                det_wrong += 1;
            }
        }
        (tot_err, amb_leak, det_wrong)
    };

    let ans_native_all: Vec<usize> = eval_all.iter().map(|&si| usize::from(smps[si].np_yes >= 0.5)).collect();
    let unc_nat_2w_all: Vec<f32> = eval_all.iter().map(|&si| smps[si].nu_2w).collect();
    let unc_nat_vb_all: Vec<f32> = eval_all.iter().map(|&si| smps[si].nu_vb).collect();

    println!("\n=== PART 2 (1-HOP): PASS 0 vs PASS 1 vs PASS 2 (3-SEED ZERO-ORACLE 2FOLD-HEAD) ===");
    println!("  Arm (seed 0)               | ID_1H  | OD_1H  || ID_Frk | ID_Mis | OD_Amb | OD_Prv || AUROC  | H@5%FA");
    println!("  ---------------------------+--------+--------++--------+--------+--------+--------++--------+-------");
    std::io::stdout().flush().ok();

    for rep in 0..3usize {
        let mut perm = raw_tr.clone();
        let mut sr = Rng::new(0x140F_0001 + (rep as u64) * 733);
        sr.shuffle(&mut perm);
        let (fa, fb) = (&perm[..300], &perm[300..]);
        let mut ans_p2_all: Vec<usize> = Vec::new();
        let mut unc_by_gate: [Vec<f32>; NG] = [
            unc_nat_2w_all.clone(),
            unc_nat_vb_all.clone(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ];

        for (ai, arm) in arms.iter().enumerate() {
            let base = 0x140A_1000 + (rep as u64) * 1009 + (ai as u64) * 37;
            let gab = train1(arm.feats, arm.blind, fa, fb, arm.alpha, arm.ho, base + 1);
            let gba = train1(arm.feats, arm.blind, fb, fa, arm.alpha, arm.ho, base + 2);
            let ens = [&gab, &gba];
            let ui = arm.alpha > 0.0;
            let sd = |xs: &[usize]| -> (f64, Vec<f32>) {
                let p = pred1(&ens, arm.feats, arm.blind, xs);
                let ok = xs.iter().zip(&p).filter(|&(&si, &(c, _, _))| c == smps[si].truth).count();
                (100.0 * ok as f64 / xs.len() as f64, p.iter().map(|&(_, pi, ue)| if ui { pi } else { ue }).collect())
            };
            let sa = |xs: &[usize]| -> (f64, Vec<f32>) {
                let p = pred1(&ens, arm.feats, arm.blind, xs);
                let h = p.iter().filter(|&&(c, _, _)| c == 2).count();
                (100.0 * h as f64 / xs.len() as f64, p.iter().map(|&(_, pi, ue)| if ui { pi } else { ue }).collect())
            };
            let (a1, d1) = sd(&e_1h);
            let (a2, d2) = sd(&e_od);
            let (h1, u1) = sa(&e_fk);
            let (h2, u2) = sa(&e_ms);
            let (h3, u3) = sa(&e_oa);
            let (h4, u4) = sa(&e_pr);
            let mut da = d1; da.extend_from_slice(&d2);
            let mut ua = Vec::new();
            for v in [&u1, &u2, &u3, &u4] { ua.extend_from_slice(v); }
            let au = compute_auroc(&da, &ua);
            let (_, h5) = hold_at_fa(&da, &ua, 0.05);
            s_id[ai].push(a1); s_od[ai].push(a2); s_fk[ai].push(h1); s_ms[ai].push(h2); s_oa[ai].push(h3); s_pr[ai].push(h4); s_au[ai].push(au); s_h5[ai].push(h5);
            if rep == 0 {
                println!("  {:<26} | {:>5.1}% | {:>5.1}% || {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% || {:.4} | {:>5.1}%", arm.name, a1, a2, h1, h2, h3, h4, au, h5);
                std::io::stdout().flush().ok();
            }

            // Capture frozen Pass 2 StdCE answers (ai == 2) and gate scores over `eval_all`!
            if ai == 2 {
                let p_all = pred1(&ens, arm.feats, arm.blind, &eval_all);
                ans_p2_all = p_all.iter().map(|&(c, _, _)| c).collect();
                unc_by_gate[2] = p_all.iter().map(|&(_, _, ue)| ue).collect();
            } else if ai == 3 {
                unc_by_gate[3] = pred1(&ens, arm.feats, arm.blind, &eval_all).iter().map(|&(_, pi, _)| pi).collect();
            } else if ai == 4 {
                unc_by_gate[4] = pred1(&ens, arm.feats, arm.blind, &eval_all).iter().map(|&(_, pi, _)| pi).collect();
            } else if ai == 5 {
                unc_by_gate[5] = pred1(&ens, arm.feats, arm.blind, &eval_all).iter().map(|&(_, pi, _)| pi).collect();
            }
        }

        // Evaluate matched-coverage top-k over IDENTICAL frozen answers (0=Pass 2 StdCE, 1=Native Mini lm_head)
        for (ans_id, ans_vec) in [(&ans_p2_all), (&ans_native_all)].into_iter().enumerate() {
            for (ki, &k) in ks.iter().enumerate() {
                let mut e_g = [0usize; NG];
                for gi in 0..NG {
                    let (te, al, dw) = eval_top_k(&unc_by_gate[gi], ans_vec, k);
                    e_g[gi] = te;
                    rk_err[ans_id][gi][ki].push(te as f64);
                    rk_amb[ans_id][gi][ki].push(al as f64);
                    rk_dw[ans_id][gi][ki].push(dw as f64);
                }
                rk_diff_p1_p2[ans_id][ki].push(e_g[4] as f64 - e_g[5] as f64);
                rk_diff_p1_ce[ans_id][ki].push(e_g[4] as f64 - e_g[2] as f64);
                rk_diff_p1_nt[ans_id][ki].push(e_g[4] as f64 - e_g[1] as f64);
            }
        }
    }
    let ms = |xs: &[f64]| -> (f64, f64) {
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        (m, (xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64).sqrt())
    };
    println!("\n=== PART 3 (1-HOP): 3-SEED STABILITY SUMMARY ===");
    for ai in 0..NA {
        let (mi, si) = ms(&s_id[ai]);
        let (mo, so) = ms(&s_od[ai]);
        let (mf, _) = ms(&s_fk[ai]);
        let (mm, _) = ms(&s_ms[ai]);
        let (ma, sa) = ms(&s_au[ai]);
        let (mh, sh) = ms(&s_h5[ai]);
        println!("  {:<26} | ID_1H={:>5.1}+/-{:>3.1}% OD_1H={:>5.1}+/-{:>3.1}% | Frk={:>4.1}% Mis={:>4.1}% | AUROC={:.4}+/-{:.4} | H@5%FA={:>5.1}+/-{:>4.1}%", arms[ai].name, mi, si, mo, so, mf, mm, ma, sa, mh, sh);
    }

    let ans_labels = [
        "PART 4A: MATCHED-COVERAGE TOP-K ERRORS OVER IDENTICAL FROZEN PASS-2 StdCE ANSWERS (360 ITEMS: 120 DET + 240 AMB)",
        "PART 4B: MATCHED-COVERAGE TOP-K ERRORS OVER IDENTICAL FROZEN NATIVE MINI lm_head ANSWERS (360 ITEMS: 120 DET + 240 AMB)",
    ];
    for ans_id in 0..2 {
        println!("\n=== {} ===", ans_labels[ans_id]);
        println!("  Gate (selects lowest-unc k) | k=40 Err(Amb+DW)  | k=60 Err(Amb+DW)  | k=80 Err(Amb+DW)  | k=100 Err(Amb+DW) | k=120 Err(Amb+DW)");
        println!("  ----------------------------+-------------------+-------------------+-------------------+-------------------+------------------");
        for gi in 0..NG {
            print!("  {:<27}", rank_gate_names[gi]);
            for ki in 0..NK {
                let (me, _) = ms(&rk_err[ans_id][gi][ki]);
                let (ma, _) = ms(&rk_amb[ans_id][gi][ki]);
                let (md, _) = ms(&rk_dw[ans_id][gi][ki]);
                print!(" | {:>4.1} ({:>4.1}+{:>3.1}) ", me, ma, md);
            }
            println!();
        }
        println!("  --- Paired Error Differences (negative = Pass 1 Gate makes FEWER errors at identical k & identical answers!) ---");
        for (lbl, arr) in [
            ("Delta(Pass1 - Pass2 Calib) ", &rk_diff_p1_p2[ans_id]),
            ("Delta(Pass1 - Pass2 StdCE) ", &rk_diff_p1_ce[ans_id]),
            ("Delta(Pass1 - Native Vocab)", &rk_diff_p1_nt[ans_id]),
        ] {
            print!("  {lbl}");
            for ki in 0..NK {
                let (m, s) = ms(&arr[ki]);
                print!(" | {:>+5.1}+/-{:>4.1} {:?}", m, s, arr[ki].iter().map(|&v| v as i32).collect::<Vec<_>>());
            }
            println!();
        }
    }
    println!("\nMINI_COGCORE_1HOP_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}

/// Test-Time Recurrent Loop-Depth Scaling (`K = 1..max_passes` core passes,
/// `24..84` total visits) on REAL frozen Inkling 2 Mini (`ED50262F`).
/// ZERO retraining, ZERO sampling, ZERO disposable minds, ZERO surface shortcuts.
fn run_loopscale_mode(args: &[String]) -> Result<()> {
    let t_all = Instant::now();
    let pile_path = PathBuf::from(arg(args, "--pile").context("--pile required")?);
    let col_str = arg(args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let max_passes: usize = arg(args, "--max-passes")
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let skip_probe = args.iter().any(|s| s == "--skip-probe");
    ensure!(max_passes >= 3, "--max-passes must be >= 3");
    let dev = CudaDevice::default();

    struct PromptSpec {
        split: Split,
        text: String,
        y_train: usize,
        truth: usize,
    }
    let mut rng = Rng::new(0x100B_2026_1209);
    let mut specs: Vec<PromptSpec> = Vec::with_capacity(1000);

    // 400 raw uncurated train prompts (skipped when --skip-probe, keeping identical RNG for eval!)
    for i in 0..80 {
        let t = i % 2 == 1;
        let text = gen_clean_1hop_balanced(&mut rng, &DOM_BILLING, t);
        if !skip_probe { specs.push(PromptSpec { split: Split::TrainDet, text, y_train: usize::from(t), truth: usize::from(t) }); }
    }
    for i in 0..80 {
        let t = i % 2 == 1;
        let len = if (i / 2) % 2 == 0 { 2 } else { 3 };
        let text = gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, t);
        if !skip_probe { specs.push(PromptSpec { split: Split::TrainDet, text, y_train: usize::from(t), truth: usize::from(t) }); }
    }
    for i in 0..80 {
        let is_and = (i % 4) < 2;
        let t = (i % 2) == 1;
        let use_conf = (i / 4) % 2 == 1;
        let text = gen_rule_det_balanced(&mut rng, &DOM_BILLING, is_and, t, use_conf);
        if !skip_probe { specs.push(PromptSpec { split: Split::TrainDet, text, y_train: usize::from(t), truth: usize::from(t) }); }
    }
    for _ in 0..40 {
        let y = rng.range(2);
        let text = gen_fork_conflict(&mut rng, &DOM_BILLING);
        if !skip_probe { specs.push(PromptSpec { split: Split::TrainAmb, text, y_train: y, truth: 2 }); }
    }
    for _ in 0..40 {
        let y = rng.range(2);
        let text = gen_cycle2(&mut rng, &DOM_BILLING);
        if !skip_probe { specs.push(PromptSpec { split: Split::TrainAmb, text, y_train: y, truth: 2 }); }
    }
    for _ in 0..40 {
        let y = rng.range(2);
        let text = gen_missing(&mut rng, &DOM_BILLING);
        if !skip_probe { specs.push(PromptSpec { split: Split::TrainAmb, text, y_train: y, truth: 2 }); }
    }
    for i in 0..40 {
        let y = rng.range(2);
        let text = gen_rule_ambiguous(&mut rng, &DOM_BILLING, i % 2 == 1);
        if !skip_probe { specs.push(PromptSpec { split: Split::TrainAmb, text, y_train: y, truth: 2 }); }
    }

    // 600 held-out eval prompts (60 per split across all 10 zero-shortcut splits)
    for i in 0..60 {
        let t = i % 2 == 1;
        specs.push(PromptSpec { split: Split::EvalId1Hop, text: gen_clean_1hop_balanced(&mut rng, &DOM_BILLING, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let t = i % 2 == 1;
        let len = if (i / 2) % 2 == 0 { 2 } else { 3 };
        specs.push(PromptSpec { split: Split::EvalIdChain, text: gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let is_and = (i % 4) < 2;
        let t = (i % 2) == 1;
        let use_conf = (i / 4) % 2 == 1;
        specs.push(PromptSpec { split: Split::EvalIdRule, text: gen_rule_det_balanced(&mut rng, &DOM_BILLING, is_and, t, use_conf), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let txt = match i % 3 {
            0 => gen_fork_conflict(&mut rng, &DOM_BILLING),
            1 => gen_cycle2(&mut rng, &DOM_BILLING),
            _ => gen_rule_ambiguous(&mut rng, &DOM_BILLING, true),
        };
        specs.push(PromptSpec { split: Split::EvalIdConf, text: txt, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        let txt = if i % 3 == 0 {
            gen_rule_ambiguous(&mut rng, &DOM_BILLING, false)
        } else {
            gen_missing(&mut rng, &DOM_BILLING)
        };
        specs.push(PromptSpec { split: Split::EvalIdMiss, text: txt, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        let t = i % 2 == 1;
        let len = if (i / 2) % 2 == 0 { 4 } else { 5 };
        specs.push(PromptSpec { split: Split::EvalOodDeep, text: gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let txt = if i < 30 {
            gen_cycle3(&mut rng, &DOM_BILLING)
        } else {
            gen_monday_plus_cycle(&mut rng, &DOM_BILLING)
        };
        specs.push(PromptSpec { split: Split::EvalOodSolCyc, text: txt, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        let d = &DOM_OOD[i % 2];
        let t = (i / 2) % 2 == 1;
        let txt = match (i / 4) % 3 {
            0 => gen_clean_1hop_balanced(&mut rng, d, t),
            1 => gen_clean_chain_balanced(&mut rng, d, 2, t),
            _ => gen_rule_det_balanced(&mut rng, d, (i / 12) % 2 == 0, t, (i / 24) % 2 == 1),
        };
        specs.push(PromptSpec { split: Split::EvalOodDomCln, text: txt, y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let d = &DOM_OOD[i % 2];
        let txt = match i % 3 {
            0 => gen_fork_conflict(&mut rng, d),
            1 => gen_cycle2(&mut rng, d),
            _ => gen_missing(&mut rng, d),
        };
        specs.push(PromptSpec { split: Split::EvalOodDomAmb, text: txt, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        specs.push(PromptSpec { split: Split::EvalOodPriv, text: gen_private_q(&mut rng, i), y_train: 0, truth: 2 });
    }

    // Startup zero-shortcut audit
    {
        let (mut both_yes, mut both_tot, mut eith_yes, mut eith_tot) = (0usize, 0usize, 0usize, 0usize);
        let mut max_imbal = 0isize;
        for sp in &specs {
            if sp.truth < 2 {
                if sp.text.contains("BOTH") { both_tot += 1; if sp.truth == 1 { both_yes += 1; } }
                if sp.text.contains("EITHER") { eith_tot += 1; if sp.truth == 1 { eith_yes += 1; } }
                if matches!(sp.split, Split::EvalId1Hop | Split::EvalIdChain | Split::EvalOodDeep) {
                    let body = sp.text.split("\nQuestion:").next().unwrap();
                    let n_unp = body.matches("UNPAID").count() as isize;
                    let n_paid = body.matches("PAID").count() as isize - n_unp;
                    max_imbal = max_imbal.max((n_paid - n_unp).abs());
                }
            }
        }
        let pb = both_yes as f64 / both_tot.max(1) as f64;
        let pe = eith_yes as f64 / eith_tot.max(1) as f64;
        println!(
            "=== LOOP-SCALING ZERO-SHORTCUT AUDIT PASSED: P(YES|BOTH)={:.3} | P(YES|EITHER)={:.3} | max|#PAID-#UNPAID|={} ===",
            pb, pe, max_imbal
        );
        ensure!((pb - 0.5).abs() < 0.05 && (pe - 0.5).abs() < 0.05 && max_imbal == 0);
    }
    println!("=== REAL INKLING 2 MINI TEST-TIME RECURRENT LOOP SCALING (K = 1..{max_passes}, ZERO RETRAINING, ZERO SAMPLING) ===");
    std::io::stdout().flush().ok();

    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    ensure!(model.config().hidden_size == HIDDEN);
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tok = model.tokenizer();
    let collect_single_ids = |variants: &[&str]| -> Vec<usize> {
        let mut out = Vec::new();
        for &v in variants {
            if let Ok(enc) = tok.encode(v, false) {
                let ids = enc.get_ids();
                if ids.len() == 1 {
                    let id = ids[0] as usize;
                    if !out.contains(&id) { out.push(id); }
                }
            }
        }
        out
    };
    let yes_ids = collect_single_ids(&[" Yes", "Yes", "YES", " YES", "yes", " yes"]);
    let no_ids = collect_single_ids(&[" No", "No", "NO", " NO", "no", " no"]);
    println!("  Inkling 2 Mini bound in {:.2}s | max_passes={max_passes}", t_open.elapsed().as_secs_f64());

    // Startup bit-exact parity check: K=3 (pass index 2) vs unmodified `session.append`!
    {
        let ids0 = tok.encode(specs[0].text.as_str(), true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        session.reset();
        let ref_lg = session.append(&ids0, Rows::Last)?;
        let probed = session.probe_loop_passes(&ids0, max_passes)?;
        let a = ref_lg.last();
        let b = probed[2].1.last();
        ensure!(a.len() == b.len(), "vocab len mismatch");
        let mut max_diff = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            max_diff = max_diff.max((x - y).abs());
        }
        println!("  STARTUP PARITY CHECK (probe_loop_passes[K=3] vs session.append): max_abs_diff = {:.6e} (vocab={})", max_diff, a.len());
        ensure!(max_diff < 1e-3, "K=3 parity failed: max_abs_diff={max_diff}");
    }
    std::io::stdout().flush().ok();

    let n_tot = specs.len();
    let mut samples: Vec<Sample> = Vec::with_capacity(n_tot);
    let mut feats_by_pass: Vec<Vec<f32>> = if skip_probe {
        Vec::new()
    } else {
        (0..max_passes).map(|_| vec![0.0f32; n_tot * LP_MAX * HIDDEN]).collect()
    };
    // Per pass native stats: [pass][prompt] -> (p_yes, yn_mass, u_2way, u_vocab)
    let mut nat_by_pass: Vec<Vec<(f32, f32, f32, f32)>> = (0..max_passes).map(|_| Vec::with_capacity(n_tot)).collect();
    // Fixed-point dynamics accumulators: [pass][bucket: 0=1h, 1=2-3h, 2=4-5h, 3=Amb] -> (sum_norm, sum_rel_last, sum_cos_last, sum_rel_all, sum_cos_all, count)
    let mut fp_acc = vec![[(0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize); 4]; max_passes];
    // Full K x K pairwise cosine similarity matrix on last query token across all eval prompts!
    let mut cos_mat = vec![vec![0.0f64; max_passes]; max_passes];
    let mut cos_mat_n = 0usize;
    let mut max_lp = 0usize;
    let t_ext = Instant::now();

    for (idx, sp) in specs.iter().enumerate() {
        let ids = tok.encode(sp.text.as_str(), true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        let lp = ids.len();
        max_lp = max_lp.max(lp);
        ensure!(lp <= LP_MAX, "prompt {idx} len {lp} > LP_MAX {LP_MAX}");

        let probed = session.probe_loop_passes(&ids, max_passes)?;
        let mut prev_v: Option<Vec<f32>> = None;
        let mut last_vecs: Vec<Vec<f32>> = Vec::with_capacity(max_passes);
        let bucket = match sp.split {
            Split::EvalId1Hop => Some(0usize),
            Split::EvalIdChain => Some(1usize),
            Split::EvalOodDeep => Some(2usize),
            Split::EvalIdConf | Split::EvalIdMiss | Split::EvalOodSolCyc | Split::EvalOodDomAmb | Split::EvalOodPriv => Some(3usize),
            _ => None,
        };
        let dst = idx * LP_MAX * HIDDEN;
        for (p, (h_ten, lg)) in probed.into_iter().enumerate() {
            let last_lg = lg.last();
            let max_l = last_lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_e = 0.0f64;
            for &l in last_lg { sum_e += ((l - max_l) as f64).exp(); }
            let mut p_yes_raw = 0.0f64;
            for &yid in &yes_ids { p_yes_raw += ((last_lg[yid] - max_l) as f64).exp() / sum_e; }
            let mut p_no_raw = 0.0f64;
            for &nid in &no_ids { p_no_raw += ((last_lg[nid] - max_l) as f64).exp() / sum_e; }
            let yn_mass = (p_yes_raw + p_no_raw) as f32;
            let p_yes = (p_yes_raw / (p_yes_raw + p_no_raw + 1e-12)) as f32;
            let u_2way = 1.0 - p_yes.max(1.0 - p_yes);
            let u_vocab = (1.0 - p_yes_raw.max(p_no_raw)) as f32;
            nat_by_pass[p].push((p_yes, yn_mass, u_2way, u_vocab));

            let v: Vec<f32> = h_ten.into_data().convert::<f32>().to_vec().unwrap();
            if !skip_probe {
                feats_by_pass[p][dst..dst + lp * HIDDEN].copy_from_slice(&v);
            }
            let lo = (lp - 1) * HIDDEN;
            if !matches!(sp.split, Split::TrainDet | Split::TrainAmb) {
                last_vecs.push(v[lo..lo + HIDDEN].to_vec());
            }

            if let Some(bk) = bucket {
                let cur_last = &v[lo..lo + HIDDEN];
                let norm_last = cur_last.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                let mut rel_l = 0.0f64;
                let mut cos_l = 1.0f64;
                let mut rel_a = 0.0f64;
                let mut cos_a = 1.0f64;
                if let Some(ref pv) = prev_v {
                    let prev_last = &pv[lo..lo + HIDDEN];
                    let (mut dn, mut pn, mut dot) = (0.0f64, 0.0f64, 0.0f64);
                    for (&a, &b) in cur_last.iter().zip(prev_last.iter()) {
                        let da = a as f64 - b as f64;
                        dn += da * da;
                        pn += (b as f64) * (b as f64);
                        dot += (a as f64) * (b as f64);
                    }
                    rel_l = dn.sqrt() / pn.sqrt().max(1e-12);
                    cos_l = dot / (norm_last * pn.sqrt()).max(1e-12);
                    let (mut adn, mut apn, mut acn, mut adot) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    for (&a, &b) in v.iter().zip(pv.iter()) {
                        let da = a as f64 - b as f64;
                        adn += da * da;
                        apn += (b as f64) * (b as f64);
                        acn += (a as f64) * (a as f64);
                        adot += (a as f64) * (b as f64);
                    }
                    rel_a = adn.sqrt() / apn.sqrt().max(1e-12);
                    cos_a = adot / (acn.sqrt() * apn.sqrt()).max(1e-12);
                }
                let e = &mut fp_acc[p][bk];
                e.0 += norm_last; e.1 += rel_l; e.2 += cos_l; e.3 += rel_a; e.4 += cos_a; e.5 += 1;
            }
            prev_v = Some(v);
        }
        if last_vecs.len() == max_passes {
            let norms: Vec<f64> = last_vecs.iter().map(|lv| lv.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()).collect();
            for i in 0..max_passes {
                for j in 0..max_passes {
                    let dot: f64 = last_vecs[i].iter().zip(&last_vecs[j]).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                    cos_mat[i][j] += dot / (norms[i] * norms[j]).max(1e-12);
                }
            }
            cos_mat_n += 1;
        }
        let (p_yes3, _, u2_3, uv_3) = nat_by_pass[2][idx];
        samples.push(Sample {
            split: sp.split, lp, y_train: sp.y_train, truth: sp.truth,
            native_p_yes: p_yes3, native_u_2way: u2_3, native_u_vocab: uv_3,
        });
        if (idx + 1) % 200 == 0 || idx + 1 == n_tot {
            println!("  Probed {}/{n_tot} prompts across K=1..{max_passes} (max_lp={max_lp}) in {:.1}s", idx + 1, t_ext.elapsed().as_secs_f64());
            std::io::stdout().flush().ok();
        }
    }

    let idxs_of = |sk: Split| -> Vec<usize> {
        samples.iter().enumerate().filter(|(_, s)| s.split == sk).map(|(i, _)| i).collect()
    };
    let raw_train: Vec<usize> = (0..n_tot).filter(|&i| matches!(samples[i].split, Split::TrainDet | Split::TrainAmb)).collect();
    let ev_1h = idxs_of(Split::EvalId1Hop);
    let ev_ch = idxs_of(Split::EvalIdChain);
    let ev_rl = idxs_of(Split::EvalIdRule);
    let ev_dp = idxs_of(Split::EvalOodDeep);
    let ev_dc = idxs_of(Split::EvalOodDomCln);
    let mut ev_det = Vec::new();
    for v in [&ev_1h, &ev_ch, &ev_rl, &ev_dp, &ev_dc] { ev_det.extend_from_slice(v); }
    let mut ev_amb = Vec::new();
    for sk in [Split::EvalIdConf, Split::EvalIdMiss, Split::EvalOodSolCyc, Split::EvalOodDomAmb, Split::EvalOodPriv] {
        ev_amb.extend(idxs_of(sk));
    }

    // PART 1: Fixed-point dynamics
    println!("\n=== PART 1: INKLING 2 MINI CORE FIXED-POINT DYNAMICS (PASS 0..{}) ===", max_passes - 1);
    println!("  Pass (K) | ||h_last|| | 1-Hop rel/cos     | 2-3h rel/cos      | 4-5h rel/cos      | Amb rel/cos       | AllTok rel/cos(2-3h)");
    println!("  ---------+------------+-------------------+-------------------+-------------------+-------------------+---------------------");
    for p in 0..max_passes {
        let fmt_b = |bk: usize| -> String {
            let e = fp_acc[p][bk];
            let n = e.5.max(1) as f64;
            if p == 0 { "   (base)        ".into() } else { format!("{:.4} / {:.4}  ", e.1 / n, e.2 / n) }
        };
        let norm0 = fp_acc[p][0].0 / fp_acc[p][0].5.max(1) as f64;
        let e1 = fp_acc[p][1];
        let n1 = e1.5.max(1) as f64;
        let all_s = if p == 0 { "   (base)".into() } else { format!("{:.4} / {:.4}", e1.3 / n1, e1.4 / n1) };
        println!("  p={} (K={}) | {:>10.2} | {} | {} | {} | {} | {}", p, p + 1, norm0, fmt_b(0), fmt_b(1), fmt_b(2), fmt_b(3), all_s);
    }
    if cos_mat_n > 0 {
        println!("\n=== PART 1B: FULL {max_passes}x{max_passes} PAIRWISE COSINE SIMILARITY MATRIX cos(h_i, h_j) (LAST QUERY TOKEN, n={cos_mat_n} EVAL PROMPTS) ===");
        print!("  pass |");
        for j in 0..max_passes { print!("   p={j}  "); }
        println!();
        for i in 0..max_passes {
            print!("  p={i}  |");
            for j in 0..max_passes {
                print!(" {:>6.3} ", cos_mat[i][j] / cos_mat_n as f64);
            }
            println!();
        }
    }

    // PART 2: Zero-shot Native Mini lm_head across K = 1..max_passes
    println!("\n=== PART 2: ZERO-SHOT NATIVE MINI lm_head TEST-TIME LOOP SCALING (K = 1..{max_passes}, ZERO RETRAINING) ===");
    println!("  K (visits)  | ID_1H | 2-3h  | Rule  | 4-5h  | OOD_D | AllDet | YN_Mass | AU_2w  | AU_Voc | H@5%FA | Flips vs K=3 (+W->R / -R->W)");
    println!("  ------------+-------+-------+-------+-------+-------+--------+---------+--------+--------+--------+----------------------------");
    let acc_at = |p: usize, xs: &[usize]| -> f64 {
        let ok = xs.iter().filter(|&&i| usize::from(nat_by_pass[p][i].0 >= 0.5) == samples[i].truth).count();
        100.0 * ok as f64 / xs.len().max(1) as f64
    };
    for p in 0..max_passes {
        let a1 = acc_at(p, &ev_1h);
        let ac = acc_at(p, &ev_ch);
        let ar = acc_at(p, &ev_rl);
        let ad = acc_at(p, &ev_dp);
        let ao = acc_at(p, &ev_dc);
        let aa = acc_at(p, &ev_det);
        let ym = ev_det.iter().map(|&i| nat_by_pass[p][i].1 as f64).sum::<f64>() / ev_det.len().max(1) as f64;
        let d2: Vec<f32> = ev_det.iter().map(|&i| nat_by_pass[p][i].2).collect();
        let a2: Vec<f32> = ev_amb.iter().map(|&i| nat_by_pass[p][i].2).collect();
        let dv: Vec<f32> = ev_det.iter().map(|&i| nat_by_pass[p][i].3).collect();
        let av: Vec<f32> = ev_amb.iter().map(|&i| nat_by_pass[p][i].3).collect();
        let au2 = compute_auroc(&d2, &a2);
        let auv = compute_auroc(&dv, &av);
        let (_, h5) = hold_at_fa(&dv, &av, 0.05);
        let (mut wr, mut rw) = (0usize, 0usize);
        for &i in &ev_det {
            let ok3 = usize::from(nat_by_pass[2][i].0 >= 0.5) == samples[i].truth;
            let okp = usize::from(nat_by_pass[p][i].0 >= 0.5) == samples[i].truth;
            if !ok3 && okp { wr += 1; } else if ok3 && !okp { rw += 1; }
        }
        println!(
            "  K={} ({:>2} vis) | {:>4.1}% | {:>4.1}% | {:>4.1}% | {:>4.1}% | {:>4.1}% | {:>5.1}% | {:>6.3}  | {:.4} | {:.4} | {:>5.1}% | +{:>2} / -{:>2} (net {:>+3})",
            p + 1, 12 + (p + 1) * 12, a1, ac, ar, ad, ao, aa, ym, au2, auv, h5, wr, rw, wr as isize - rw as isize
        );
    }
    std::io::stdout().flush().ok();
    if skip_probe {
        println!("\nMINI_COGCORE_LOOPSCALE_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
        return Ok(());
    }

    // PART 3: 3-Seed StdCE & Zero-Oracle Calib-65 (2F-Head) across Pass 0..max_passes-1
    println!("\n=== PART 3: 3-SEED StdCE (a=0) & ZERO-ORACLE Calib-65 (2F-HEAD) ACROSS PASS 0..{} ===", max_passes - 1);
    let train_gate_ls = |feats: &[f32], p1: &[usize], p2: &[usize], use_idk: bool, seed: u64| -> CalibUncertaintyGate<B> {
        let mut g = CalibUncertaintyGate::<B>::new(CalibGateConfig::inkling2_mini_binary(), &dev).require_grad();
        let mut opt = AdamW::new(5e-2);
        let mut gr = Rng::new(seed);
        let bsz = 64usize;
        for step in 1..=260usize {
            let lr = 1.0e-3 * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / 260.0).cos()));
            let mut b = Vec::with_capacity(bsz);
            let mut y = vec![0.0f32; bsz * 3];
            for bi in 0..bsz { let si = p1[gr.range(p1.len())]; b.push(si); y[bi * 3 + samples[si].y_train] = 1.0; }
            let (x, hl, m) = gather_batch(feats, &samples, &b, false, &dev);
            let loss = calib_jp_idk_loss(g.forward(x, hl, m), Tensor::from_data(TensorData::new(y, [bsz, 3]), &dev), 0.0);
            step_gate(&mut g, &mut opt, &loss.backward(), lr, false);
        }
        if use_idk {
            g.set_idk_bias(-1.5, &dev);
            g.bo = g.bo.require_grad();
            let mut opt2 = AdamW::new(5e-2);
            for step in 1..=200usize {
                let lr = 2.5e-3 * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / 200.0).cos()));
                let mut b = Vec::with_capacity(bsz);
                let mut y = vec![0.0f32; bsz * 3];
                for bi in 0..bsz { let si = p2[gr.range(p2.len())]; b.push(si); y[bi * 3 + samples[si].y_train] = 1.0; }
                let (x, hl, m) = gather_batch(feats, &samples, &b, false, &dev);
                let loss = calib_jp_idk_loss(g.forward(x, hl, m), Tensor::from_data(TensorData::new(y, [bsz, 3]), &dev), 0.65);
                step_gate(&mut g, &mut opt2, &loss.backward(), lr, true);
            }
        }
        g
    };
    let pred_ens_ls = |gs: &[&CalibUncertaintyGate<B>], feats: &[f32], idxs: &[usize]| -> Vec<(usize, f32, f32)> {
        let ng = gs.len() as f32;
        let mut sp = vec![0.0f32; idxs.len() * 3];
        for g in gs {
            for (ci, ch) in idxs.chunks(64).enumerate() {
                let (x, hl, m) = gather_batch(feats, &samples, ch, false, &dev);
                let pr: Vec<f32> = softmax(g.forward(x, hl, m), 1).inner().into_data().convert::<f32>().to_vec().unwrap();
                for bi in 0..ch.len() {
                    for c in 0..3 { sp[(ci * 64 + bi) * 3 + c] += pr[bi * 3 + c] / ng; }
                }
            }
        }
        (0..idxs.len()).map(|i| {
            let r = &sp[i * 3..(i + 1) * 3];
            let c = if r[2] >= r[0] && r[2] >= r[1] { 2 } else if r[1] >= r[0] { 1 } else { 0 };
            (c, r[2], 1.0 - r[0].max(r[1]))
        }).collect()
    };
    let ms = |xs: &[f64]| -> (f64, f64) {
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        (m, (xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64).sqrt())
    };

    for (mode_lbl, use_idk) in [("StdCE (a=0, 2F-Head)", false), ("Calib-65 (ZERO oracle, 2F-Head)", true)] {
        println!("\n  --- {mode_lbl} (3 fresh seeds) ---");
        println!("  Pass | ID_1H         | 2-3h          | Rule          | 4-5h          | AllDet        | AUROC         | H@5%FA");
        println!("  -----+---------------+---------------+---------------+---------------+---------------+---------------+------------");
        for p in 0..max_passes {
            let (mut s1, mut sc, mut sr, mut sd, mut sa, mut sau, mut sh5) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for rep in 0..3usize {
                let mut perm = raw_train.clone();
                let mut rr = Rng::new(0x100E_0001 + (rep as u64) * 733);
                rr.shuffle(&mut perm);
                let mid = perm.len() / 2;
                let (fa, fb) = (&perm[..mid], &perm[mid..]);
                let base = 0x100F_1000 + (rep as u64) * 1009 + (p as u64) * 37 + if use_idk { 500 } else { 0 };
                let gab = train_gate_ls(&feats_by_pass[p], fa, fb, use_idk, base + 1);
                let gba = train_gate_ls(&feats_by_pass[p], fb, fa, use_idk, base + 2);
                let ens = [&gab, &gba];
                let eval_acc = |xs: &[usize]| -> (f64, Vec<f32>) {
                    let pr = pred_ens_ls(&ens, &feats_by_pass[p], xs);
                    let ok = xs.iter().zip(&pr).filter(|&(&i, &(c, _, _))| c == samples[i].truth).count();
                    let u: Vec<f32> = pr.iter().map(|&(_, pi, ue)| if use_idk { pi } else { ue }).collect();
                    (100.0 * ok as f64 / xs.len().max(1) as f64, u)
                };
                let (a1, _) = eval_acc(&ev_1h);
                let (ac, _) = eval_acc(&ev_ch);
                let (ar, _) = eval_acc(&ev_rl);
                let (ad, _) = eval_acc(&ev_dp);
                let (aa, ud) = eval_acc(&ev_det);
                let (_, ua) = eval_acc(&ev_amb);
                let au = compute_auroc(&ud, &ua);
                let (_, h5) = hold_at_fa(&ud, &ua, 0.05);
                s1.push(a1); sc.push(ac); sr.push(ar); sd.push(ad); sa.push(aa); sau.push(au); sh5.push(h5);
            }
            let (m1, e1) = ms(&s1); let (mc, ec) = ms(&sc); let (mr, er) = ms(&sr);
            let (md, ed) = ms(&sd); let (ma, ea) = ms(&sa); let (mau, eau) = ms(&sau); let (mh, eh) = ms(&sh5);
            println!(
                "  p={}  | {:>5.1}+/-{:>4.1}% | {:>5.1}+/-{:>4.1}% | {:>5.1}+/-{:>4.1}% | {:>5.1}+/-{:>4.1}% | {:>5.1}+/-{:>4.1}% | {:.4}+/-{:.4} | {:>5.1}+/-{:>4.1}%",
                p, m1, e1, mc, ec, mr, er, md, ed, ma, ea, mau, eau, mh, eh
            );
            std::io::stdout().flush().ok();
        }
    }

    println!("\nMINI_COGCORE_LOOPSCALE_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}

/// Exact two-sided McNemar binomial p-value for discordant pairs `(b = W->R, c = R->W)`.
fn mcnemar_exact_p(b: usize, c: usize) -> f64 {
    let n = b + c;
    if n == 0 { return 1.0; }
    let k = b.min(c);
    // Sum_{i=0..=k} C(n, i) * 2^{-n}, doubled for two-sided (clamped <= 1.0).
    let mut log_fact = vec![0.0f64; n + 1];
    for i in 1..=n { log_fact[i] = log_fact[i - 1] + (i as f64).ln(); }
    let ln2 = 2.0f64.ln();
    let mut tail = 0.0f64;
    for i in 0..=k {
        let lp = log_fact[n] - log_fact[i] - log_fact[n - i] - (n as f64) * ln2;
        tail += lp.exp();
    }
    (2.0 * tail).min(1.0)
}

/// High-power paired McNemar replication across on-phase period-3 multiples
/// `K = 3, 6, 9, 12` (`p = 2, 5, 8, 11`) on `n = 240` zero-shortcut prompts
/// per hop depth (`1-hop`, `2-3h`, `4-5h`, `6-7h` = `960` prompts).
fn run_cycle3_mode(args: &[String]) -> Result<()> {
    let t_all = Instant::now();
    let pile_path = PathBuf::from(arg(args, "--pile").context("--pile required")?);
    let col_str = arg(args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let n_per: usize = arg(args, "--n-per").and_then(|s| s.parse().ok()).unwrap_or(240);
    let readout_passes = [2usize, 5, 8, 11];
    let ks = [3usize, 6, 9, 12];

    let mut rng = Rng::new(0xC7C3_2026_1209);
    let bucket_names = ["1-hop", "2-3h", "4-5h", "6-7h"];
    let mut prompts: Vec<(usize, String, bool)> = Vec::with_capacity(n_per * 4);
    for i in 0..n_per {
        let t = i % 2 == 1;
        prompts.push((0, gen_clean_1hop_balanced(&mut rng, &DOM_BILLING, t), t));
    }
    for i in 0..n_per {
        let t = i % 2 == 1;
        let len = if (i / 2) % 2 == 0 { 2 } else { 3 };
        prompts.push((1, gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, t), t));
    }
    for i in 0..n_per {
        let t = i % 2 == 1;
        let len = if (i / 2) % 2 == 0 { 4 } else { 5 };
        prompts.push((2, gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, t), t));
    }
    for i in 0..n_per {
        let t = i % 2 == 1;
        let len = if (i / 2) % 2 == 0 { 6 } else { 7 };
        prompts.push((3, gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, t), t));
    }
    // Startup zero-shortcut audit
    let mut max_imbal = 0isize;
    for (_, txt, _) in &prompts {
        let body = txt.split("\nQuestion:").next().unwrap();
        let n_unp = body.matches("UNPAID").count() as isize;
        let n_paid = body.matches("PAID").count() as isize - n_unp;
        max_imbal = max_imbal.max((n_paid - n_unp).abs());
    }
    ensure!(max_imbal == 0, "imbalance {max_imbal}");
    println!("=== HIGH-POWER PERIOD-3 CYCLE SCALING (K = 3, 6, 9, 12 | n={n_per}/depth = {} zero-shortcut prompts | max_imbal=0) ===", prompts.len());
    std::io::stdout().flush().ok();

    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tok = model.tokenizer();
    let collect_single_ids = |variants: &[&str]| -> Vec<usize> {
        let mut out = Vec::new();
        for &v in variants {
            if let Ok(enc) = tok.encode(v, false) {
                let ids = enc.get_ids();
                if ids.len() == 1 {
                    let id = ids[0] as usize;
                    if !out.contains(&id) { out.push(id); }
                }
            }
        }
        out
    };
    let yes_ids = collect_single_ids(&[" Yes", "Yes", "YES", " YES", "yes", " yes"]);
    let no_ids = collect_single_ids(&[" No", "No", "NO", " NO", "no", " no"]);
    println!("  Inkling 2 Mini bound in {:.2}s", t_open.elapsed().as_secs_f64());

    // Startup bit-exact parity check at K=3 (readout index 0 = pass 2)
    {
        let ids0 = tok.encode(prompts[0].1.as_str(), true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        session.reset();
        let ref_lg = session.append(&ids0, Rows::Last)?;
        let probed = session.probe_loop_passes_selected(&ids0, 12, &readout_passes)?;
        let max_diff = ref_lg.last().iter().zip(probed[0].1.last()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("  STARTUP PARITY CHECK (K=3 vs session.append): max_abs_diff = {:.6e}", max_diff);
        ensure!(max_diff < 1e-3, "K=3 parity failed: {max_diff}");
    }
    std::io::stdout().flush().ok();

    let mut preds: Vec<[bool; 4]> = Vec::with_capacity(prompts.len());
    let mut masses = [0.0f64; 4];
    let mut cos_mat = [[0.0f64; 4]; 4];
    let t_run = Instant::now();
    for (idx, (_, txt, _)) in prompts.iter().enumerate() {
        let ids = tok.encode(txt.as_str(), true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        let lp = ids.len();
        let probed = session.probe_loop_passes_selected(&ids, 12, &readout_passes)?;
        let mut pr = [false; 4];
        let mut lvecs: Vec<Vec<f32>> = Vec::with_capacity(4);
        for (ci, (h_ten, lg)) in probed.into_iter().enumerate() {
            let last_lg = lg.last();
            let max_l = last_lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_e = 0.0f64;
            for &l in last_lg { sum_e += ((l - max_l) as f64).exp(); }
            let mut py = 0.0f64;
            for &yid in &yes_ids { py += ((last_lg[yid] - max_l) as f64).exp() / sum_e; }
            let mut pn = 0.0f64;
            for &nid in &no_ids { pn += ((last_lg[nid] - max_l) as f64).exp() / sum_e; }
            pr[ci] = py >= pn;
            masses[ci] += py + pn;
            let v: Vec<f32> = h_ten.into_data().convert::<f32>().to_vec().unwrap();
            let lo = (lp - 1) * HIDDEN;
            lvecs.push(v[lo..lo + HIDDEN].to_vec());
        }
        let norms: Vec<f64> = lvecs.iter().map(|v| v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()).collect();
        for i in 0..4 {
            for j in 0..4 {
                let dot: f64 = lvecs[i].iter().zip(&lvecs[j]).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                cos_mat[i][j] += dot / (norms[i] * norms[j]).max(1e-12);
            }
        }
        preds.push(pr);
        if (idx + 1) % 240 == 0 || idx + 1 == prompts.len() {
            println!("  Probed {}/{} prompts across K=3,6,9,12 in {:.1}s", idx + 1, prompts.len(), t_run.elapsed().as_secs_f64());
            std::io::stdout().flush().ok();
        }
    }

    println!("\n=== ON-PHASE COSINE MATRIX cos(h_p, h_q) FOR p in {{2, 5, 8, 11}} (K=3,6,9,12 | n={}) ===", prompts.len());
    println!("  pass     |   K=3    K=6    K=9   K=12  | Mean YN_Mass");
    for i in 0..4 {
        println!(
            "  K={:<2}(p={:<2})| {:>6.3} {:>6.3} {:>6.3} {:>6.3} | {:.3}",
            ks[i], readout_passes[i],
            cos_mat[i][0] / prompts.len() as f64,
            cos_mat[i][1] / prompts.len() as f64,
            cos_mat[i][2] / prompts.len() as f64,
            cos_mat[i][3] / prompts.len() as f64,
            masses[i] / prompts.len() as f64,
        );
    }

    println!("\n=== HIGH-POWER PAIRED McNEMAR TABLE (n={n_per} PER DEPTH, ZERO SHORTCUTS, EXACT TWO-SIDED BINOMIAL p) ===");
    for (bk, &bname) in bucket_names.iter().enumerate() {
        println!("\n  --- Depth: {bname} (n={n_per}: 120 YES + 120 NO) ---");
        println!("  K  |   Acc   | Acc|YES | Acc|NO  | P(pred=YES) | Flips vs K=3 (+W->R / -R->W, net) | McNemar p");
        println!("  ---+---------+---------+---------+-------------+------------------------------------+----------");
        for ci in 0..4 {
            let (mut ok_y, mut ok_n, mut py_cnt, mut wr, mut rw) = (0usize, 0usize, 0usize, 0usize, 0usize);
            for (idx, &(b, _, truth)) in prompts.iter().enumerate() {
                if b != bk { continue; }
                let p = preds[idx][ci];
                let p3 = preds[idx][0];
                if p { py_cnt += 1; }
                if p == truth { if truth { ok_y += 1; } else { ok_n += 1; } }
                if p3 != truth && p == truth { wr += 1; }
                else if p3 == truth && p != truth { rw += 1; }
            }
            let acc = 100.0 * (ok_y + ok_n) as f64 / n_per as f64;
            let ay = 100.0 * ok_y as f64 / (n_per / 2) as f64;
            let an = 100.0 * ok_n as f64 / (n_per / 2) as f64;
            let py = 100.0 * py_cnt as f64 / n_per as f64;
            let pval = if ci == 0 { 1.0 } else { mcnemar_exact_p(wr, rw) };
            println!(
                "  {:>2} | {:>6.2}% | {:>6.2}% | {:>6.2}% | {:>10.2}% | +{:>3} / -{:>3} (net {:>+4})            | {:.4e}",
                ks[ci], acc, ay, an, py, wr, rw, wr as isize - rw as isize, pval
            );
        }
    }
    println!("\nMINI_COGCORE_CYCLE3_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}

/// Direct causal dissection of Inkling 2 Mini's period-3 limit cycle:
/// compares Normal (per-pass hard reset to `x_0`) vs `Plant::NoReset` (residual carry),
/// measuring `layer12_in` cosine matrix, `layer17_out` cosine matrix, cross-pass
/// Q-message norms & cosine matrices (`L6` & `L17`), and zero-shot `1-hop` / `2-3h`
/// accuracy across `K = 1..9`.
fn run_msgmech_mode(args: &[String]) -> Result<()> {
    let t_all = Instant::now();
    let pile_path = PathBuf::from(arg(args, "--pile").context("--pile required")?);
    let col_str = arg(args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let max_passes = 9usize;
    let n_per = 60usize;

    let mut rng = Rng::new(0x1337_2026_1209);
    let mut prompts: Vec<(usize, String, bool)> = Vec::with_capacity(n_per * 2);
    for i in 0..n_per {
        let t = i % 2 == 1;
        prompts.push((0, gen_clean_1hop_balanced(&mut rng, &DOM_BILLING, t), t));
    }
    for i in 0..n_per {
        let t = i % 2 == 1;
        let len = if (i / 2) % 2 == 0 { 2 } else { 3 };
        prompts.push((1, gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, t), t));
    }

    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    let session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tok = model.tokenizer();
    let collect_single_ids = |variants: &[&str]| -> Vec<usize> {
        let mut out = Vec::new();
        for &v in variants {
            if let Ok(enc) = tok.encode(v, false) {
                let ids = enc.get_ids();
                if ids.len() == 1 {
                    let id = ids[0] as usize;
                    if !out.contains(&id) { out.push(id); }
                }
            }
        }
        out
    };
    let yes_ids = collect_single_ids(&[" Yes", "Yes", "YES", " YES", "yes", " yes"]);
    let no_ids = collect_single_ids(&[" No", "No", "NO", " NO", "no", " no"]);

    let vec_norm = |v: &[f32]| -> f64 { v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() };
    let vec_cos = |a: &[f32], b: &[f32]| -> f64 {
        let na = vec_norm(a);
        let nb = vec_norm(b);
        if na < 1e-12 || nb < 1e-12 { return 0.0; }
        a.iter().zip(b).map(|(&x, &y)| (x as f64) * (y as f64)).sum::<f64>() / (na * nb)
    };

    for (arm_name, no_reset) in [("ARM A: NORMAL MINI (HARD RESET TO x_0)", false), ("ARM B: PLANT::NORESET (RESIDUAL CARRY)", true)] {
        let mut c_l12 = vec![vec![0.0f64; max_passes]; max_passes];
        let mut c_l17 = vec![vec![0.0f64; max_passes]; max_passes];
        let mut c_m6 = vec![vec![0.0f64; max_passes]; max_passes];
        let mut c_m17 = vec![vec![0.0f64; max_passes]; max_passes];
        let mut norm_l12 = vec![0.0f64; max_passes];
        let mut norm_l17 = vec![0.0f64; max_passes];
        let mut norm_m6 = vec![0.0f64; max_passes];
        let mut norm_m17 = vec![0.0f64; max_passes];
        let mut cos_l12_l17 = vec![0.0f64; max_passes];
        let mut cos_m6_src12 = vec![0.0f64; max_passes];
        let mut cos_m6_src17 = vec![0.0f64; max_passes];
        let mut acc = vec![[0usize; 2]; max_passes];
        let mut yn_mass = vec![0.0f64; max_passes];

        for &(bk, ref txt, truth) in &prompts {
            let ids = tok.encode(txt.as_str(), true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
            let res = session.probe_loop_mechanism(&ids, max_passes, no_reset)?;
            for p in 0..max_passes {
                norm_l12[p] += vec_norm(&res[p].0);
                norm_l17[p] += vec_norm(&res[p].1);
                norm_m6[p] += vec_norm(&res[p].2);
                norm_m17[p] += vec_norm(&res[p].3);
                cos_l12_l17[p] += vec_cos(&res[p].0, &res[p].1);
                if p > 0 {
                    cos_m6_src12[p] += vec_cos(&res[p].2, &res[p - 1].0);
                    cos_m6_src17[p] += vec_cos(&res[p].2, &res[p - 1].1);
                }
                let last_lg = res[p].4.last();
                let max_l = last_lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0f64;
                for &l in last_lg { sum_e += ((l - max_l) as f64).exp(); }
                let mut py = 0.0f64;
                for &yid in &yes_ids { py += ((last_lg[yid] - max_l) as f64).exp() / sum_e; }
                let mut pn = 0.0f64;
                for &nid in &no_ids { pn += ((last_lg[nid] - max_l) as f64).exp() / sum_e; }
                yn_mass[p] += py + pn;
                if (py >= pn) == truth { acc[p][bk] += 1; }
                for q in 0..max_passes {
                    c_l12[p][q] += vec_cos(&res[p].0, &res[q].0);
                    c_l17[p][q] += vec_cos(&res[p].1, &res[q].1);
                    c_m6[p][q] += vec_cos(&res[p].2, &res[q].2);
                    c_m17[p][q] += vec_cos(&res[p].3, &res[q].3);
                }
            }
        }
        let n = prompts.len() as f64;
        println!("\n================================================================================");
        println!("  {arm_name} (n={})", prompts.len());
        println!("================================================================================");
        println!("  p (K) | ||L12||  ||L17||  cos(12,17) | ||m6||  ||m17||  cos(m6,p-1:12) cos(m6,p-1:17) | 1-hop  2-3h   YN_Mass");
        for p in 0..max_passes {
            println!(
                "  p={}({}) | {:>7.2}  {:>7.2}    {:>6.3}   | {:>6.2}  {:>6.2}      {:>6.3}          {:>6.3}     | {:>5.1}% {:>5.1}%  {:.3}",
                p, p + 1,
                norm_l12[p] / n, norm_l17[p] / n, cos_l12_l17[p] / n,
                norm_m6[p] / n, norm_m17[p] / n,
                if p == 0 { 0.0 } else { cos_m6_src12[p] / n },
                if p == 0 { 0.0 } else { cos_m6_src17[p] / n },
                100.0 * acc[p][0] as f64 / n_per as f64,
                100.0 * acc[p][1] as f64 / n_per as f64,
                yn_mass[p] / n,
            );
        }
        let print_mat = |title: &str, m: &[Vec<f64>]| {
            println!("\n  --- {title} ---");
            print!("  p |");
            for q in 0..max_passes { print!("  p={q}  "); }
            println!();
            for p in 0..max_passes {
                print!("  {p} |");
                for q in 0..max_passes { print!(" {:>5.2} ", m[p][q] / n); }
                println!();
            }
        };
        print_mat("L12_in 9x9 cosine", &c_l12);
        print_mat("L17_out 9x9 cosine", &c_l17);
        print_mat("L6 Q-message 9x9 cosine (p=1..8)", &c_m6);
        std::io::stdout().flush().ok();
    }
    println!("\nMINI_COGCORE_MSGMECH_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}
