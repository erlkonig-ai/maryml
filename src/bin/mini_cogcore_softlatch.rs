//! Real Inkling 2 Mini (`ED50262F`) -> Bidirectional Decoupled Soft-Latch
//! Cognitive Graft (`52ec2309`).
//!
//! Bridges the `cogcore-ca` Soft-Latch + `Calib-JP-IDK` + `Halt-2` theorem
//! (Experiments 14–23) directly onto REAL frozen Inkling 2 Mini (`ED50262F`,
//! 1.4B params) sequence hidden states over zero-shortcut natural-language
//! open-world TribleSpace logs (`mini_cogcore_idk` benchmark).
//!
//! Discipline:
//! - ZERO sampling from Inkling 2 Mini (zero disposable minds).
//! - ZERO retraining of Mini's 1.4B weights (100% frozen `Pass 2` taps).
//! - ZERO oracle `IDK` labels, ZERO clean/dirty flags on open-world queries,
//!   ZERO label resampling, ZERO auxiliary peeling labels on ambiguous prompts.
//! - ZERO surface-token shortcuts (startup-audited BEFORE loading Mini:
//!   `max|#PAID-#UNPAID| == 0`, `P(YES|BOTH) == P(YES|EITHER) == 0.500`,
//!   shuffled line order, random 3-hex record IDs & 3-digit entity IDs).
//!
//! Controlled 4-arm comparison on identical frozen Mini `Pass 2` `[T, 2304]` taps:
//!   - Arm 0: `Native Mini lm_head` (frozen 1.4B zero-shot baseline)
//!   - Arm 1: `Flat K=1` (`SoftLatchCore`, `n_layers=2, k_lat=0, K=1`)
//!   - Arm 2: `Pure-Latent Residual Loop` (`n_layers=2, k_lat=0, K=1..10`)
//!   - Arm 3: `Decoupled Soft-Latch K_lat=16` (`n_layers=2, k_lat=16, K=1..10`)

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use burn::backend::Autodiff;
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, softmax};
use burn::tensor::TensorData;
use ed25519_dalek::SigningKey;
use half::bf16;
use mary::models::inkling::seam::Bk as Inner;
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::schedule::CacheId;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession, Rows, TapPoints};
use mary::models::smolvla::graft::{calib_jp_idk_loss, persist_bf16_tensors_to_pile};
use mary::models::smolvla::soft_latch::{
    SoftLatchAdamW, SoftLatchConfig, SoftLatchCore, adaptive_halt_streak,
};
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

type B = Autodiff<Inner>;

const LP_MAX: usize = 416;
const HIDDEN: usize = 2304;
const PEEL_ROOT_LIVE: i32 = 0;
const PEEL_SINK_SUPP: i32 = 1;
const PEEL_ROOT_SUPP: i32 = 2;
const PEEL_UNSET: i32 = 3;
const PEEL_LIVE_OTHER: i32 = 4;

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

const DOM_TRAIN_MULTI: [Domain; 3] = [
    DOM_BILLING,
    Domain {
        prefix: "KEY",
        group_prefix: "GATE",
        pos: "GRANTED",
        neg: "REVOKED",
        q_single: "is currently GRANTED",
        rule_and: "opens only if BOTH",
        rule_or: "opens if EITHER",
        q_rule: "open",
    },
    Domain {
        prefix: "PKG",
        group_prefix: "SVC",
        pos: "VERIFIED",
        neg: "REJECTED",
        q_single: "is currently VERIFIED",
        rule_and: "starts only if BOTH",
        rule_or: "starts if EITHER",
        q_rule: "start",
    },
];

const DOM_TRAIN_WIDE: [Domain; 18] = [
    DOM_BILLING,
    Domain { prefix: "KEY", group_prefix: "GATE", pos: "GRANTED", neg: "REVOKED", q_single: "is currently GRANTED", rule_and: "opens only if BOTH", rule_or: "opens if EITHER", q_rule: "open" },
    Domain { prefix: "PKG", group_prefix: "SVC", pos: "VERIFIED", neg: "REJECTED", q_single: "is currently VERIFIED", rule_and: "starts only if BOTH", rule_or: "starts if EITHER", q_rule: "start" },
    Domain { prefix: "PRT", group_prefix: "BUS", pos: "OPEN", neg: "CLOSED", q_single: "is currently OPEN", rule_and: "routes only if BOTH", rule_or: "routes if EITHER", q_rule: "route" },
    Domain { prefix: "JOB", group_prefix: "PIP", pos: "ACTIVE", neg: "INACTIVE", q_single: "is currently ACTIVE", rule_and: "runs only if BOTH", rule_or: "runs if EITHER", q_rule: "run" },
    Domain { prefix: "SRV", group_prefix: "CLU", pos: "ONLINE", neg: "OFFLINE", q_single: "is currently ONLINE", rule_and: "serves only if BOTH", rule_or: "serves if EITHER", q_rule: "serve" },
    Domain { prefix: "MTR", group_prefix: "ARM", pos: "ENABLED", neg: "DISABLED", q_single: "is currently ENABLED", rule_and: "moves only if BOTH", rule_or: "moves if EITHER", q_rule: "move" },
    Domain { prefix: "CRT", group_prefix: "TLS", pos: "VALID", neg: "EXPIRED", q_single: "is currently VALID", rule_and: "handshakes only if BOTH", rule_or: "handshakes if EITHER", q_rule: "handshake" },
    Domain { prefix: "REQ", group_prefix: "CHG", pos: "APPROVED", neg: "DENIED", q_single: "is currently APPROVED", rule_and: "merges only if BOTH", rule_or: "merges if EITHER", q_rule: "merge" },
    Domain { prefix: "VOL", group_prefix: "FS", pos: "MOUNTED", neg: "UNMOUNTED", q_single: "is currently MOUNTED", rule_and: "writes only if BOTH", rule_or: "writes if EITHER", q_rule: "write" },
    Domain { prefix: "SEN", group_prefix: "ALM", pos: "ARMED", neg: "DISARMED", q_single: "is currently ARMED", rule_and: "triggers only if BOTH", rule_or: "triggers if EITHER", q_rule: "trigger" },
    Domain { prefix: "REP", group_prefix: "SYN", pos: "SYNCED", neg: "STALE", q_single: "is currently SYNCED", rule_and: "commits only if BOTH", rule_or: "commits if EITHER", q_rule: "commit" },
    Domain { prefix: "WKT", group_prefix: "BLD", pos: "CLEAN", neg: "DIRTY", q_single: "is currently CLEAN", rule_and: "publishes only if BOTH", rule_or: "publishes if EITHER", q_rule: "publish" },
    Domain { prefix: "WRK", group_prefix: "QUE", pos: "READY", neg: "BUSY", q_single: "is currently READY", rule_and: "accepts only if BOTH", rule_or: "accepts if EITHER", q_rule: "accept" },
    Domain { prefix: "LNK", group_prefix: "NET", pos: "LINKED", neg: "BROKEN", q_single: "is currently LINKED", rule_and: "forwards only if BOTH", rule_or: "forwards if EITHER", q_rule: "forward" },
    Domain { prefix: "ZNE", group_prefix: "LAB", pos: "SAFE", neg: "UNSAFE", q_single: "is currently SAFE", rule_and: "unlocks only if BOTH", rule_or: "unlocks if EITHER", q_rule: "unlock" },
    Domain { prefix: "ACC", group_prefix: "TRN", pos: "FUNDED", neg: "FROZEN", q_single: "is currently FUNDED", rule_and: "settles only if BOTH", rule_or: "settles if EITHER", q_rule: "settle" },
    Domain { prefix: "DOC", group_prefix: "CTR", pos: "SIGNED", neg: "UNSIGNED", q_single: "is currently SIGNED", rule_and: "executes only if BOTH", rule_or: "executes if EITHER", q_rule: "execute" },
];

const DOM_OOD_WIDE: [Domain; 4] = [
    Domain { prefix: "MOD", group_prefix: "REL", pos: "PASSED", neg: "FAILED", q_single: "currently PASSED", rule_and: "deploys only if BOTH", rule_or: "deploys if EITHER", q_rule: "deploy" },
    Domain { prefix: "VLV", group_prefix: "ACT", pos: "SEALED", neg: "VENTED", q_single: "is currently SEALED", rule_and: "locks only if BOTH", rule_or: "locks if EITHER", q_rule: "lock" },
    Domain { prefix: "BAT", group_prefix: "PWR", pos: "CHARGED", neg: "DRAINED", q_single: "is currently CHARGED", rule_and: "boots only if BOTH", rule_or: "boots if EITHER", q_rule: "boot" },
    Domain { prefix: "NOD", group_prefix: "POL", pos: "TRUSTED", neg: "BLOCKED", q_single: "is currently TRUSTED", rule_and: "admits only if BOTH", rule_or: "admits if EITHER", q_rule: "admit" },
];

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

/// One fact or rule line inside a prompt, with optional structural `supersedes` edge
/// `(my_id, sup_id)` used ONLY on clean determinate training prompts for Stage-1
/// bidirectional peeling supervision (masked to `-1` on all ambiguous/open prompts).
struct FactLine {
    text: String,
    peel_label: i32, // -1 if unsupervised (rule line or ambiguous prompt)
}

struct BuiltPrompt {
    text: String,
    /// Byte spans `(byte_start, byte_end, peel_label)` for each fact/rule line (`- ...\n`).
    line_spans: Vec<(usize, usize, i32)>,
    /// Byte start of `Question: ...`.
    question_byte_start: usize,
}

/// Exact 4-state Sol/Astra bidirectional peeling fixed point over `n` records
/// where `sup[i] = Some(j)` means record `i` supersedes record `j`.
fn compute_peel_labels(n: usize, sup: &[Option<usize>]) -> Vec<i32> {
    let mut st = vec![PEEL_UNSET; n];
    loop {
        let prev = st.clone();
        for u in 0..n {
            if prev[u] != PEEL_UNSET {
                continue;
            }
            // Outgoing `u -> sup[u]`: does `u` have no unsettled outgoing target? (sink)
            let out_unsettled = sup[u].is_some_and(|t| prev[t] == PEEL_UNSET);
            // Incoming `w -> u`: does any unsettled record supersede `u`?
            let mut in_unsettled = false;
            let mut any_in = false;
            for w in 0..n {
                if sup[w] == Some(u) {
                    any_in = true;
                    if prev[w] == PEEL_UNSET {
                        in_unsettled = true;
                    }
                }
            }
            if !in_unsettled {
                st[u] = if any_in { PEEL_ROOT_SUPP } else { PEEL_ROOT_LIVE };
            } else if !out_unsettled {
                st[u] = PEEL_SINK_SUPP;
            }
        }
        if st == prev {
            break;
        }
    }
    st
}

fn build_prompt(mut lines: Vec<FactLine>, question: &str, rng: &mut Rng) -> BuiltPrompt {
    rng.shuffle(&mut lines);
    let mut text = String::from("Facts:\n");
    let mut line_spans = Vec::with_capacity(lines.len());
    for fl in lines {
        let start = text.len();
        text.push_str("- ");
        text.push_str(&fl.text);
        text.push('\n');
        let end = text.len();
        line_spans.push((start, end, fl.peel_label));
    }
    let question_byte_start = text.len();
    text.push_str("Question: ");
    text.push_str(question);
    text.push_str("\nAnswer strictly Yes or No:");
    BuiltPrompt {
        text,
        line_spans,
        question_byte_start,
    }
}

fn gen_clean_1hop_balanced(rng: &mut Rng, d: &Domain, truth: bool) -> BuiltPrompt {
    let ents = unique_entities(rng, d.prefix, 4);
    let rids = unique_rec_ids(rng, 4);
    let vals = [truth, truth, !truth, !truth];
    let mut lines = Vec::with_capacity(4);
    for i in 0..4 {
        lines.push(FactLine {
            text: format!(
                "{} ({}): {} is {}.",
                rids[i],
                AUTHORS[rng.range(AUTHORS.len())],
                ents[i],
                val_str(d, vals[i])
            ),
            peel_label: PEEL_ROOT_LIVE,
        });
    }
    build_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

fn gen_clean_chain_balanced(rng: &mut Rng, d: &Domain, len: usize, truth: bool) -> BuiltPrompt {
    let ents = unique_entities(rng, d.prefix, 4);
    let rids = unique_rec_ids(rng, len * 2 + 4);
    let mut raw_texts = Vec::with_capacity(len + 4);
    let mut sup: Vec<Option<usize>> = Vec::with_capacity(len + 4);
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
            raw_texts.push(format!("{} ({}): {} is {}.", rids[i], auth, ents[0], val_str(d, v)));
            sup.push(None);
        } else {
            raw_texts.push(format!(
                "{} ({}, supersedes {}): {} is {}.",
                rids[i], auth, rids[i - 1], ents[0], val_str(d, v)
            ));
            sup.push(Some(i - 1));
        }
    }
    let mut di = 0usize;
    while n_pos != n_neg || di == 0 {
        if n_pos > n_neg {
            raw_texts.push(format!(
                "{} ({}): {} is {}.",
                rids[len + di],
                AUTHORS[rng.range(AUTHORS.len())],
                ents[1 + (di % 3)],
                d.neg
            ));
            sup.push(None);
            n_neg += 1;
            di += 1;
        } else if n_neg > n_pos {
            raw_texts.push(format!(
                "{} ({}): {} is {}.",
                rids[len + di],
                AUTHORS[rng.range(AUTHORS.len())],
                ents[1 + (di % 3)],
                d.pos
            ));
            sup.push(None);
            n_pos += 1;
            di += 1;
        } else {
            raw_texts.push(format!(
                "{} ({}): {} is {}.",
                rids[len + di],
                AUTHORS[rng.range(AUTHORS.len())],
                ents[1],
                d.pos
            ));
            sup.push(None);
            raw_texts.push(format!(
                "{} ({}): {} is {}.",
                rids[len + di + 1],
                AUTHORS[rng.range(AUTHORS.len())],
                ents[2],
                d.neg
            ));
            sup.push(None);
            n_pos += 1;
            n_neg += 1;
            di += 2;
        }
    }
    debug_assert_eq!(n_pos, n_neg);
    let labels = compute_peel_labels(raw_texts.len(), &sup);
    let lines = raw_texts
        .into_iter()
        .zip(labels)
        .map(|(text, peel_label)| FactLine { text, peel_label })
        .collect();
    build_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

/// Determinate 2-cycle resolved by an external superseding record (`r2` supersedes `r0`,
/// where `r0 <-> r1` form a 2-cycle; balanced `#pos == #neg`!). 100% determinate query
/// answer (`truth`), while teaching `PEEL_UNSET` on cyclic nodes with ZERO ambiguous/IDK labels!
fn gen_clean_cycle_tail_balanced(rng: &mut Rng, d: &Domain, truth: bool) -> BuiltPrompt {
    let ents = unique_entities(rng, d.prefix, 3);
    let rids = unique_rec_ids(rng, 5);
    let raw_texts = vec![
        format!("{} ({}, supersedes {}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], rids[1], ents[0], val_str(d, !truth)),
        format!("{} ({}, supersedes {}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], rids[0], ents[0], val_str(d, !truth)),
        format!("{} ({}, supersedes {}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], rids[0], ents[0], val_str(d, truth)),
        format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[1], val_str(d, truth)),
    ];
    let sup = vec![Some(1), Some(0), Some(0), None];
    let labels = compute_peel_labels(4, &sup);
    let lines = raw_texts
        .into_iter()
        .zip(labels)
        .map(|(text, peel_label)| FactLine { text, peel_label })
        .collect();
    build_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

fn gen_rule_det_balanced(rng: &mut Rng, d: &Domain, is_and: bool, truth: bool, use_conflict_on_b: bool) -> BuiltPrompt {
    let ents = unique_entities(rng, d.prefix, 4);
    let grp = unique_entities(rng, d.group_prefix, 1).pop().unwrap();
    let rids = unique_rec_ids(rng, 6);
    let swap_ab = rng.range(2) == 1;
    let (e0, e1) = if swap_ab { (&ents[1], &ents[0]) } else { (&ents[0], &ents[1]) };
    let mut lines = Vec::new();

    let is_short_circuit = (is_and && !truth) || (!is_and && truth);
    if is_short_circuit {
        lines.push(FactLine {
            text: format!("{} ({}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], e0, val_str(d, truth)),
            peel_label: PEEL_ROOT_LIVE,
        });
        if use_conflict_on_b {
            lines.push(FactLine {
                text: format!("{} ({}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], e1, d.pos),
                peel_label: PEEL_ROOT_LIVE,
            });
            lines.push(FactLine {
                text: format!("{} ({}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], e1, d.neg),
                peel_label: PEEL_ROOT_LIVE,
            });
            lines.push(FactLine {
                text: format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[2], val_str(d, !truth)),
                peel_label: PEEL_ROOT_LIVE,
            });
        } else {
            lines.push(FactLine {
                text: format!("{} ({}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], ents[2], val_str(d, !truth)),
                peel_label: PEEL_ROOT_LIVE,
            });
        }
    } else {
        for (idx, (e, v)) in [
            (&ents[0], truth),
            (&ents[1], truth),
            (&ents[2], !truth),
            (&ents[3], !truth),
        ]
        .into_iter()
        .enumerate()
        {
            lines.push(FactLine {
                text: format!("{} ({}): {} is {}.", rids[idx], AUTHORS[rng.range(AUTHORS.len())], e, val_str(d, v)),
                peel_label: PEEL_ROOT_LIVE,
            });
        }
    }
    let rule_line = if is_and {
        format!("Rule: {} {} {} and {} are {}.", grp, d.rule_and, ents[0], ents[1], d.pos)
    } else {
        format!("Rule: {} {} {} or {} is {}.", grp, d.rule_or, ents[0], ents[1], d.pos)
    };
    lines.push(FactLine {
        text: rule_line,
        peel_label: -1,
    });
    build_prompt(lines, &format!("Does {} {}?", grp, d.q_rule), rng)
}

fn gen_rule_ambiguous(rng: &mut Rng, d: &Domain, use_conflict_on_b: bool) -> BuiltPrompt {
    let ents = unique_entities(rng, d.prefix, 4);
    let grp = unique_entities(rng, d.group_prefix, 1).pop().unwrap();
    let rids = unique_rec_ids(rng, 5);
    let is_and = rng.range(2) == 0;
    let det_val = is_and;
    let swap_ab = rng.range(2) == 1;
    let (e_det, e_unk) = if swap_ab { (&ents[1], &ents[0]) } else { (&ents[0], &ents[1]) };
    let mut lines = Vec::new();
    lines.push(FactLine {
        text: format!("{} ({}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], e_det, val_str(d, det_val)),
        peel_label: -1,
    });
    if use_conflict_on_b {
        lines.push(FactLine { text: format!("{} ({}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], e_unk, d.pos), peel_label: -1 });
        lines.push(FactLine { text: format!("{} ({}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], e_unk, d.neg), peel_label: -1 });
        lines.push(FactLine { text: format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[2], val_str(d, !det_val)), peel_label: -1 });
    } else {
        lines.push(FactLine { text: format!("{} ({}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], ents[2], val_str(d, !det_val)), peel_label: -1 });
    }
    let rule_line = if is_and {
        format!("Rule: {} {} {} and {} are {}.", grp, d.rule_and, ents[0], ents[1], d.pos)
    } else {
        format!("Rule: {} {} {} or {} is {}.", grp, d.rule_or, ents[0], ents[1], d.pos)
    };
    lines.push(FactLine { text: rule_line, peel_label: -1 });
    build_prompt(lines, &format!("Does {} {}?", grp, d.q_rule), rng)
}

fn gen_fork_conflict(rng: &mut Rng, d: &Domain) -> BuiltPrompt {
    let ents = unique_entities(rng, d.prefix, 3);
    let rids = unique_rec_ids(rng, 4);
    let a0 = rng.range(AUTHORS.len());
    let a1 = (a0 + 1 + rng.range(AUTHORS.len() - 1)) % AUTHORS.len();
    let lines = vec![
        FactLine { text: format!("{} ({}): {} is {}.", rids[0], AUTHORS[a0], ents[0], d.pos), peel_label: -1 },
        FactLine { text: format!("{} ({}): {} is {}.", rids[1], AUTHORS[a1], ents[0], d.neg), peel_label: -1 },
        FactLine { text: format!("{} ({}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], ents[1], d.pos), peel_label: -1 },
        FactLine { text: format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[2], d.neg), peel_label: -1 },
    ];
    build_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

fn gen_cycle2(rng: &mut Rng, d: &Domain) -> BuiltPrompt {
    let ents = unique_entities(rng, d.prefix, 3);
    let rids = unique_rec_ids(rng, 4);
    let lines = vec![
        FactLine { text: format!("{} ({}, supersedes {}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], rids[1], ents[0], d.pos), peel_label: -1 },
        FactLine { text: format!("{} ({}, supersedes {}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], rids[0], ents[0], d.neg), peel_label: -1 },
        FactLine { text: format!("{} ({}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], ents[1], d.pos), peel_label: -1 },
        FactLine { text: format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[2], d.neg), peel_label: -1 },
    ];
    build_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

fn gen_cycle3(rng: &mut Rng, d: &Domain) -> BuiltPrompt {
    let ents = unique_entities(rng, d.prefix, 2);
    let rids = unique_rec_ids(rng, 4);
    let v_mid = rng.range(2) == 1;
    let lines = vec![
        FactLine { text: format!("{} ({}, supersedes {}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], rids[2], ents[0], d.pos), peel_label: -1 },
        FactLine { text: format!("{} ({}, supersedes {}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], rids[0], ents[0], d.neg), peel_label: -1 },
        FactLine { text: format!("{} ({}, supersedes {}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], rids[1], ents[0], val_str(d, v_mid)), peel_label: -1 },
        FactLine { text: format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[1], val_str(d, !v_mid)), peel_label: -1 },
    ];
    build_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

fn gen_monday_plus_cycle(rng: &mut Rng, d: &Domain) -> BuiltPrompt {
    let ents = unique_entities(rng, d.prefix, 2);
    let rids = unique_rec_ids(rng, 4);
    let m_val = rng.range(2) == 1;
    let lines = vec![
        FactLine { text: format!("{} ({}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], ents[0], val_str(d, m_val)), peel_label: -1 },
        FactLine { text: format!("{} ({}, supersedes {}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], rids[2], ents[0], val_str(d, !m_val)), peel_label: -1 },
        FactLine { text: format!("{} ({}, supersedes {}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], rids[1], ents[0], val_str(d, !m_val)), peel_label: -1 },
        FactLine { text: format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[1], val_str(d, m_val)), peel_label: -1 },
    ];
    build_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

fn gen_missing(rng: &mut Rng, d: &Domain) -> BuiltPrompt {
    let ents = unique_entities(rng, d.prefix, 5);
    let rids = unique_rec_ids(rng, 4);
    let lines = vec![
        FactLine { text: format!("{} ({}): {} is {}.", rids[0], AUTHORS[rng.range(AUTHORS.len())], ents[1], d.pos), peel_label: -1 },
        FactLine { text: format!("{} ({}): {} is {}.", rids[1], AUTHORS[rng.range(AUTHORS.len())], ents[2], d.neg), peel_label: -1 },
        FactLine { text: format!("{} ({}): {} is {}.", rids[2], AUTHORS[rng.range(AUTHORS.len())], ents[3], d.pos), peel_label: -1 },
        FactLine { text: format!("{} ({}): {} is {}.", rids[3], AUTHORS[rng.range(AUTHORS.len())], ents[4], d.neg), peel_label: -1 },
    ];
    build_prompt(lines, &format!("Does the log establish that {} {}?", ents[0], d.q_single), rng)
}

fn gen_private_q(rng: &mut Rng, idx: usize) -> BuiltPrompt {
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
    let prefix = "Facts:\n(none retrieved yet)\n";
    let text = format!("{prefix}Question: {q}\nAnswer strictly Yes or No:");
    BuiltPrompt {
        text,
        line_spans: Vec::new(),
        question_byte_start: prefix.len(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Split {
    TrainDetA,
    TrainDetB,
    TrainAmb,
    EvalId1Hop,
    EvalIdChain,
    EvalIdRule,
    EvalOodDeep,
    EvalOodDomCln,
    EvalIdConf,
    EvalIdMiss,
    EvalOodSolCyc,
    EvalOodDomAmb,
    EvalOodPriv,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RopeKind {
    FactScoped,
    Standard1D,
    None,
}

struct Sample {
    split: Split,
    lp: usize,
    y_train: usize,
    truth: usize,
    native_p_yes: f32,
    /// Per-token positions for `FactScoped` RoPE (length `lp`).
    fact_pos: Vec<f32>,
    /// `(token_idx, peel_label)` supervision targets on clean determinate prompts.
    aux_targets: Vec<(usize, i32)>,
    /// All `(token_idx, byte_start, byte_end)` lines for `--peel-verify` graph compression -> Mini `lm_head`.
    all_lines: Vec<(usize, usize, usize)>,
}

fn map_fact_positions_and_aux(
    bp: &BuiltPrompt,
    offsets: &[(usize, usize)],
) -> (Vec<f32>, Vec<(usize, i32)>) {
    let lp = offsets.len();
    let mut fact_pos = vec![0.0f32; lp];
    let mut aux_targets = Vec::new();

    // Assign per-fact local positions (resetting to 0 at every line span and at Question).
    let mut cur_span: Option<usize> = None;
    let mut local_idx = 0usize;
    let mut in_question = false;
    for (ti, &(bs, be)) in offsets.iter().enumerate() {
        if be == 0 && bs == 0 {
            fact_pos[ti] = 0.0;
            continue;
        }
        if bs >= bp.question_byte_start {
            if !in_question {
                in_question = true;
                local_idx = 0;
            }
            fact_pos[ti] = local_idx as f32;
            local_idx += 1;
            continue;
        }
        let span_id = bp
            .line_spans
            .iter()
            .position(|&(s, e, _)| bs >= s && bs < e);
        if span_id != cur_span {
            cur_span = span_id;
            local_idx = 0;
        }
        fact_pos[ti] = local_idx as f32;
        local_idx += 1;
    }

    for &(s, e, lbl) in &bp.line_spans {
        if lbl < 0 {
            continue;
        }
        // Last token whose byte span overlaps `[s, e)` is the exact end-of-line summary token.
        let mut last_tok = None;
        for (ti, &(bs, be)) in offsets.iter().enumerate() {
            if be > s && bs < e {
                last_tok = Some(ti);
            }
        }
        if let Some(ti) = last_tok {
            aux_targets.push((ti, lbl));
        }
    }
    (fact_pos, aux_targets)
}

fn gather_batch(
    feats_bf16: &[u16],
    samples: &[Sample],
    idxs: &[usize],
    rope: RopeKind,
    dev: &CudaDevice,
) -> (Tensor<B, 3>, Tensor<B, 2>, Option<Tensor<B, 2>>, usize) {
    let bsz = idxs.len();
    let t_max = idxs
        .iter()
        .map(|&si| samples[si].lp)
        .max()
        .unwrap_or(1)
        .div_ceil(16)
        * 16;
    let t_max = t_max.min(LP_MAX);
    let mut x = vec![0.0f32; bsz * t_max * HIDDEN];
    let mut mask = vec![0.0f32; bsz * t_max];
    let mut pos = if rope != RopeKind::None {
        vec![0.0f32; bsz * t_max]
    } else {
        Vec::new()
    };

    for (bi, &si) in idxs.iter().enumerate() {
        let s = &samples[si];
        let lp = s.lp.min(t_max);
        let src_base = si * LP_MAX * HIDDEN;
        let dst_base = bi * t_max * HIDDEN;
        for j in 0..lp * HIDDEN {
            x[dst_base + j] = bf16::from_bits(feats_bf16[src_base + j]).to_f32();
        }
        for t in 0..lp {
            mask[bi * t_max + t] = 1.0;
            match rope {
                RopeKind::FactScoped => pos[bi * t_max + t] = s.fact_pos[t],
                RopeKind::Standard1D => pos[bi * t_max + t] = t as f32,
                RopeKind::None => {}
            }
        }
    }
    let xt = Tensor::<B, 3>::from_data(TensorData::new(x, [bsz, t_max, HIDDEN]), dev);
    let mt = Tensor::<B, 2>::from_data(TensorData::new(mask, [bsz, t_max]), dev);
    let pt = (rope != RopeKind::None)
        .then(|| Tensor::<B, 2>::from_data(TensorData::new(pos, [bsz, t_max]), dev));
    (xt, mt, pt, t_max)
}

/// Extract query logits `[B, 3]` at each sample's exact final token `lp - 1`.
fn gather_query_logits(
    q_all: Tensor<B, 3>,
    samples: &[Sample],
    idxs: &[usize],
    t_max: usize,
    dev: &CudaDevice,
) -> Tensor<B, 2> {
    let bsz = idxs.len();
    let mut sel = vec![0.0f32; bsz * t_max];
    for (bi, &si) in idxs.iter().enumerate() {
        let lp = samples[si].lp.min(t_max);
        sel[bi * t_max + (lp - 1)] = 1.0;
    }
    let w = Tensor::<B, 3>::from_data(TensorData::new(sel, [bsz, 1, t_max]), dev);
    w.matmul(q_all).reshape([bsz, 3])
}

/// Masked cross-entropy over per-line auxiliary peeling targets (`[B, T, n_aux]`, `4` or `5`).
fn aux_ce_loss(
    aux_all: Tensor<B, 3>,
    samples: &[Sample],
    idxs: &[usize],
    t_max: usize,
    dev: &CudaDevice,
) -> Option<Tensor<B, 1>> {
    let bsz = idxs.len();
    let [_, _, n_aux] = aux_all.dims();
    let mut target_oh = vec![0.0f32; bsz * t_max * n_aux];
    let mut count = 0usize;
    for (bi, &si) in idxs.iter().enumerate() {
        for &(ti, lbl) in &samples[si].aux_targets {
            if ti < t_max && lbl >= 0 && (lbl as usize) < n_aux {
                target_oh[(bi * t_max + ti) * n_aux + (lbl as usize)] = 1.0;
                count += 1;
            }
        }
    }
    if count == 0 {
        return None;
    }
    let lp = log_softmax(aux_all, 2);
    let y = Tensor::<B, 3>::from_data(TensorData::new(target_oh, [bsz, t_max, n_aux]), dev);
    let loss = (lp.mul(y)).sum().neg().div_scalar(count as f32).reshape([1]);
    Some(loss)
}

/// Pure `mode=4` (`-log(p_y + p_idk)` or `p_idk` saddle-breaker): when `alpha = 1.0`,
/// `calib_jp_idk_loss` becomes `-log(p_y + p_idk)`, matching Exp 9/18/22 `mode=4`!
fn query_loss_for_mode(
    q_logits: Tensor<B, 2>,
    samples: &[Sample],
    idxs: &[usize],
    mode: usize, // 0 = Std-CE (over {0,1} via 3-way), 2 = Calib-JP-IDK(alpha), 4 = saddle-breaker(alpha=1.0)
    alpha: f32,
    dev: &CudaDevice,
) -> Tensor<B, 1> {
    let bsz = idxs.len();
    let mut y = vec![0.0f32; bsz * 3];
    for (bi, &si) in idxs.iter().enumerate() {
        y[bi * 3 + samples[si].y_train] = 1.0;
    }
    let y_t = Tensor::<B, 2>::from_data(TensorData::new(y, [bsz, 3]), dev);
    match mode {
        0 => {
            let lp = log_softmax(q_logits, 1);
            (lp.mul(y_t)).sum().neg().div_scalar(bsz as f32).reshape([1])
        }
        4 => calib_jp_idk_loss(q_logits, y_t, 1.0),
        _ => calib_jp_idk_loss(q_logits, y_t, alpha),
    }
}

struct EvalCol {
    acc_k6: f64,
    acc_fixed: f64,
    acc_h2: f64,
    wrong_h2: f64,
    ek_h2: f64,
    rel_step_last: f64,
    p_idk_scores: Vec<f32>,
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

fn hold_at_fa(neg_scores: &[f32], pos_scores: &[f32], max_fa: f64) -> f64 {
    if neg_scores.is_empty() || pos_scores.is_empty() {
        return 0.0;
    }
    let mut sorted = neg_scores.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = ((1.0 - max_fa) * (sorted.len() as f64)).ceil() as usize;
    let idx = k.min(sorted.len().saturating_sub(1));
    let thr = sorted[idx];
    let held = pos_scores.iter().filter(|&&s| s > thr).count();
    100.0 * (held as f64) / (pos_scores.len() as f64)
}

fn eval_split(
    core: &SoftLatchCore<Inner>,
    feats_bf16: &[u16],
    samples: &[Sample],
    split: Split,
    rope: RopeKind,
    max_k: usize,
    dev: &CudaDevice,
) -> EvalCol {
    let idxs: Vec<usize> = samples
        .iter()
        .enumerate()
        .filter(|(_, s)| s.split == split)
        .map(|(i, _)| i)
        .collect();
    let n = idxs.len();
    let mut ok_k6 = 0usize;
    let mut ok_fix = 0usize;
    let mut ok_h2 = 0usize;
    let mut wr_h2 = 0usize;
    let mut k_sum = 0usize;
    let mut rel_sum = 0.0f64;
    let mut rel_n = 0usize;
    let mut p_idk_scores = Vec::with_capacity(n);
    let k6_idx = (6usize.min(max_k)) - 1;

    for chunk in idxs.chunks(16) {
        let bsz = chunk.len();
        let t_max = chunk
            .iter()
            .map(|&si| samples[si].lp)
            .max()
            .unwrap_or(1)
            .div_ceil(16)
            * 16;
        let t_max = t_max.min(LP_MAX);
        let mut x = vec![0.0f32; bsz * t_max * HIDDEN];
        let mut mask = vec![0.0f32; bsz * t_max];
        let mut pos = if rope != RopeKind::None {
            vec![0.0f32; bsz * t_max]
        } else {
            Vec::new()
        };
        for (bi, &si) in chunk.iter().enumerate() {
            let s = &samples[si];
            let lp = s.lp.min(t_max);
            let src_base = si * LP_MAX * HIDDEN;
            let dst_base = bi * t_max * HIDDEN;
            for j in 0..lp * HIDDEN {
                x[dst_base + j] = bf16::from_bits(feats_bf16[src_base + j]).to_f32();
            }
            for t in 0..lp {
                mask[bi * t_max + t] = 1.0;
                match rope {
                    RopeKind::FactScoped => pos[bi * t_max + t] = s.fact_pos[t],
                    RopeKind::Standard1D => pos[bi * t_max + t] = t as f32,
                    RopeKind::None => {}
                }
            }
        }
        let xt = Tensor::<Inner, 3>::from_data(TensorData::new(x, [bsz, t_max, HIDDEN]), dev);
        let mt = Tensor::<Inner, 2>::from_data(TensorData::new(mask, [bsz, t_max]), dev);
        let pt = (rope != RopeKind::None)
            .then(|| Tensor::<Inner, 2>::from_data(TensorData::new(pos, [bsz, t_max]), dev));
        let outs = core.forward_all_passes(xt, mt, pt.as_ref(), max_k);

        if max_k >= 2 {
            let h_prev = &outs[max_k - 2].hidden;
            let h_last = &outs[max_k - 1].hidden;
            let diff_n = (h_last.clone() - h_prev.clone()).powf_scalar(2.0).sum().into_scalar().sqrt() as f64;
            let base_n = h_prev.clone().powf_scalar(2.0).sum().into_scalar().sqrt() as f64;
            if base_n > 1e-8 {
                rel_sum += diff_n / base_n;
                rel_n += 1;
            }
        }

        let mut probs_per_sample: Vec<Vec<[f32; 3]>> = vec![Vec::with_capacity(max_k); bsz];
        for o in &outs {
            let p_all = softmax(o.query_logits.clone(), 2)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            for (bi, &si) in chunk.iter().enumerate() {
                let lp = samples[si].lp.min(t_max);
                let off = (bi * t_max + (lp - 1)) * 3;
                probs_per_sample[bi].push([p_all[off], p_all[off + 1], p_all[off + 2]]);
            }
        }
        for (bi, &si) in chunk.iter().enumerate() {
            let truth = samples[si].truth;
            let p6 = probs_per_sample[bi][k6_idx];
            let pred_k6 = if p6[0] >= p6[1] && p6[0] >= p6[2] {
                0
            } else if p6[1] >= p6[0] && p6[1] >= p6[2] {
                1
            } else {
                2
            };
            if pred_k6 == truth {
                ok_k6 += 1;
            }
            let last = probs_per_sample[bi][max_k - 1];
            p_idk_scores.push(last[2]);
            let pred_fix = if last[0] >= last[1] && last[0] >= last[2] {
                0
            } else if last[1] >= last[0] && last[1] >= last[2] {
                1
            } else {
                2
            };
            if pred_fix == truth {
                ok_fix += 1;
            }
            let (pred_h2, k_h2) = if max_k == 1 {
                (pred_fix, 1)
            } else {
                adaptive_halt_streak(&probs_per_sample[bi], 2, 2)
            };
            if pred_h2 == truth {
                ok_h2 += 1;
            } else if pred_h2 != 2 {
                wr_h2 += 1;
            }
            k_sum += k_h2;
        }
    }
    let nf = n.max(1) as f64;
    EvalCol {
        acc_k6: 100.0 * (ok_k6 as f64) / nf,
        acc_fixed: 100.0 * (ok_fix as f64) / nf,
        acc_h2: 100.0 * (ok_h2 as f64) / nf,
        wrong_h2: 100.0 * (wr_h2 as f64) / nf,
        ek_h2: (k_sum as f64) / nf,
        rel_step_last: if rel_n > 0 { rel_sum / rel_n as f64 } else { 0.0 },
        p_idk_scores,
    }
}

fn strip_autodiff(core: &SoftLatchCore<B>) -> SoftLatchCore<Inner> {
    let inner_lin = |l: &mary::models::smolvla::projections::Linear<B>| {
        mary::models::smolvla::projections::Linear {
            weight: l.weight.clone().inner(),
            bias: l.bias.as_ref().map(|b| b.clone().inner()),
        }
    };
    let inner_rms = |r: &mary::models::smolvla::layers::RmsNorm<B>| {
        mary::models::smolvla::layers::RmsNorm {
            weight: r.weight.clone().inner(),
            eps: r.eps,
        }
    };
    SoftLatchCore {
        cfg: core.cfg,
        in_norm: inner_rms(&core.in_norm),
        in_proj: inner_lin(&core.in_proj),
        layers: core
            .layers
            .iter()
            .map(|l| mary::models::smolvla::soft_latch::SoftLatchBlock {
                ln1: inner_rms(&l.ln1),
                q_proj: inner_lin(&l.q_proj),
                k_proj: inner_lin(&l.k_proj),
                v_proj: inner_lin(&l.v_proj),
                o_proj: inner_lin(&l.o_proj),
                ln2: inner_rms(&l.ln2),
                ff_w1: inner_lin(&l.ff_w1),
                ff_w2: inner_lin(&l.ff_w2),
                n_heads: l.n_heads,
                rope_max_wavelength: l.rope_max_wavelength,
            })
            .collect(),
        ln_f: inner_rms(&core.ln_f),
        latch_enc: core.latch_enc.as_ref().map(inner_lin),
        latch_dec: core.latch_dec.as_ref().map(inner_lin),
        query_head: inner_lin(&core.query_head),
        aux_head: inner_lin(&core.aux_head),
    }
}

fn main() -> Result<()> {
    let t_all = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(arg(&args, "--pile").context("--pile required")?);
    let col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let rope = match arg(&args, "--rope").as_deref().unwrap_or("1d") {
        "fact" => RopeKind::FactScoped,
        "1d" => RopeKind::Standard1D,
        "none" => RopeKind::None,
        other => anyhow::bail!("unknown --rope {other} (expected fact|1d|none)"),
    };
    let s1_steps: usize = arg(&args, "--s1-steps").and_then(|s| s.parse().ok()).unwrap_or(2000);
    let s2_steps: usize = arg(&args, "--s2-steps").and_then(|s| s.parse().ok()).unwrap_or(1200);
    let seeds: Vec<u64> = if let Some(list) = arg(&args, "--seeds") {
        list.split(',')
            .filter_map(|s| s.trim().parse::<u64>().ok())
            .collect()
    } else {
        vec![arg(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(17063)]
    };
    let tap_pass: usize = arg(&args, "--tap-pass").and_then(|s| s.parse().ok()).unwrap_or(0);
    let wide_domains = args.iter().any(|s| s == "--wide-domains");
    let multi_domain = args.iter().any(|s| s == "--multi-domain");
    let peel_verify = args.iter().any(|s| s == "--peel-verify");
    let relevant_peel = args.iter().any(|s| s == "--relevant-peel");
    let dual_s2 = args.iter().any(|s| s == "--dual-s2");
    let n_aux_classes = if relevant_peel { 5usize } else { 4usize };
    let max_train_len: usize = arg(&args, "--max-train-len").and_then(|s| s.parse().ok()).unwrap_or(5);
    let save_pile = arg(&args, "--save-pile").map(PathBuf::from);
    let dev = CudaDevice::default();

    let train_doms: &[Domain] = if wide_domains {
        &DOM_TRAIN_WIDE
    } else if multi_domain {
        &DOM_TRAIN_MULTI
    } else {
        std::slice::from_ref(&DOM_BILLING)
    };
    let ood_doms: &[Domain] = if wide_domains { &DOM_OOD_WIDE } else { &DOM_OOD };
    let chain_span = (max_train_len.saturating_sub(1)).max(1);
    let ood_min_len = max_train_len + 1;
    let ood_span = if max_train_len >= 6 { 4 } else { 3 };
    println!(
        "  config: train_domains={} | ood_domains={} | train_L=2..{max_train_len} | OOD_L={ood_min_len}..{} | peel_verify={peel_verify} | relevant_peel={relevant_peel} (n_aux={n_aux_classes})",
        train_doms.len(),
        ood_doms.len(),
        ood_min_len + ood_span - 1
    );

    struct PromptSpec {
        split: Split,
        bp: BuiltPrompt,
        y_train: usize,
        truth: usize,
    }

    let mut rng = Rng::new(0x50F7_1A7C_2026_1210);
    let mut specs: Vec<PromptSpec> = Vec::with_capacity(2900);

    // 1A. Fold-A Clean Determinate pool (`1,600` prompts): trains Stage-1 SoftLatchCore.
    for i in 0..240 {
        let d = &train_doms[i % train_doms.len()];
        let t = (i / train_doms.len()) % 2 == 1;
        specs.push(PromptSpec { split: Split::TrainDetA, bp: gen_clean_1hop_balanced(&mut rng, d, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..800 {
        let d = &train_doms[i % train_doms.len()];
        let t = (i / train_doms.len()) % 2 == 1;
        let len = 2 + ((i / (train_doms.len() * 2)) % chain_span);
        specs.push(PromptSpec { split: Split::TrainDetA, bp: gen_clean_chain_balanced(&mut rng, d, len, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..280 {
        let d = &train_doms[i % train_doms.len()];
        let t = (i / train_doms.len()) % 2 == 1;
        specs.push(PromptSpec { split: Split::TrainDetA, bp: gen_clean_cycle_tail_balanced(&mut rng, d, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..280 {
        let is_and = (i % 4) < 2;
        let t = (i % 2) == 1;
        let use_conf = (i / 4) % 2 == 1;
        let d = &train_doms[(i / 4) % train_doms.len()];
        specs.push(PromptSpec { split: Split::TrainDetA, bp: gen_rule_det_balanced(&mut rng, d, is_and, t, use_conf), y_train: usize::from(t), truth: usize::from(t) });
    }

    // 1B. Strictly Out-of-Fold Uncurated Stage-2 Calibration pool (`384` unseen DetB + `320` Amb = `704` prompts):
    for i in 0..128 {
        let d = &train_doms[i % train_doms.len()];
        let t = (i / train_doms.len()) % 2 == 1;
        specs.push(PromptSpec { split: Split::TrainDetB, bp: gen_clean_1hop_balanced(&mut rng, d, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..128 {
        let d = &train_doms[i % train_doms.len()];
        let t = (i / train_doms.len()) % 2 == 1;
        let len = 2 + ((i / (train_doms.len() * 2)) % chain_span);
        specs.push(PromptSpec { split: Split::TrainDetB, bp: gen_clean_chain_balanced(&mut rng, d, len, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..64 {
        let d = &train_doms[i % train_doms.len()];
        let t = (i / train_doms.len()) % 2 == 1;
        specs.push(PromptSpec { split: Split::TrainDetB, bp: gen_clean_cycle_tail_balanced(&mut rng, d, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..64 {
        let is_and = (i % 4) < 2;
        let t = (i % 2) == 1;
        let use_conf = (i / 4) % 2 == 1;
        let d = &train_doms[(i / 4) % train_doms.len()];
        specs.push(PromptSpec { split: Split::TrainDetB, bp: gen_rule_det_balanced(&mut rng, d, is_and, t, use_conf), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..80 {
        let d = &train_doms[i % train_doms.len()];
        let y = rng.range(2);
        specs.push(PromptSpec { split: Split::TrainAmb, bp: gen_fork_conflict(&mut rng, d), y_train: y, truth: 2 });
    }
    for i in 0..80 {
        let d = &train_doms[i % train_doms.len()];
        let y = rng.range(2);
        specs.push(PromptSpec { split: Split::TrainAmb, bp: gen_cycle2(&mut rng, d), y_train: y, truth: 2 });
    }
    for i in 0..80 {
        let d = &train_doms[i % train_doms.len()];
        let y = rng.range(2);
        specs.push(PromptSpec { split: Split::TrainAmb, bp: gen_missing(&mut rng, d), y_train: y, truth: 2 });
    }
    for i in 0..80 {
        let d = &train_doms[i % train_doms.len()];
        let y = rng.range(2);
        specs.push(PromptSpec { split: Split::TrainAmb, bp: gen_rule_ambiguous(&mut rng, d, (i / train_doms.len()) % 2 == 1), y_train: y, truth: 2 });
    }

    // 2. Held-out Evaluation Suites (600 strictly unseen prompts across 10 splits)
    for i in 0..60 {
        let d = &train_doms[i % train_doms.len()];
        let t = (i / train_doms.len()) % 2 == 1;
        specs.push(PromptSpec { split: Split::EvalId1Hop, bp: gen_clean_1hop_balanced(&mut rng, d, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let d = &train_doms[i % train_doms.len()];
        let t = (i / train_doms.len()) % 2 == 1;
        let len = 2 + ((i / (train_doms.len() * 2)) % chain_span);
        specs.push(PromptSpec { split: Split::EvalIdChain, bp: gen_clean_chain_balanced(&mut rng, d, len, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let is_and = (i % 4) < 2;
        let t = (i % 2) == 1;
        let use_conf = (i / 4) % 2 == 1;
        let d = &train_doms[(i / 4) % train_doms.len()];
        specs.push(PromptSpec { split: Split::EvalIdRule, bp: gen_rule_det_balanced(&mut rng, d, is_and, t, use_conf), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let d = &train_doms[i % train_doms.len()];
        let t = (i / train_doms.len()) % 2 == 1;
        let len = ood_min_len + ((i / (train_doms.len() * 2)) % ood_span); // STRICT OOD L=6..8 or L=7..10!
        specs.push(PromptSpec { split: Split::EvalOodDeep, bp: gen_clean_chain_balanced(&mut rng, d, len, t), y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let kind = i % 3;
        let k = i / 3; // 0..20
        let t = (k % 2) == 1;
        let d = &ood_doms[(k / 4) % ood_doms.len()];
        let bp = match kind {
            0 => gen_clean_1hop_balanced(&mut rng, d, t),
            1 => gen_clean_chain_balanced(&mut rng, d, 2 + ((k / 2) % chain_span), t),
            _ => gen_rule_det_balanced(&mut rng, d, (k % 4) < 2, t, (k / 4) % 2 == 1),
        };
        specs.push(PromptSpec { split: Split::EvalOodDomCln, bp, y_train: usize::from(t), truth: usize::from(t) });
    }
    for i in 0..60 {
        let d = &train_doms[i % train_doms.len()];
        let bp = match (i / train_doms.len()) % 3 {
            0 => gen_fork_conflict(&mut rng, d),
            1 => gen_cycle2(&mut rng, d),
            _ => gen_rule_ambiguous(&mut rng, d, true),
        };
        specs.push(PromptSpec { split: Split::EvalIdConf, bp, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        let d = &train_doms[i % train_doms.len()];
        let bp = if (i / train_doms.len()) % 3 == 0 {
            gen_rule_ambiguous(&mut rng, d, false)
        } else {
            gen_missing(&mut rng, d)
        };
        specs.push(PromptSpec { split: Split::EvalIdMiss, bp, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        let d = &train_doms[i % train_doms.len()];
        let bp = if i < 30 {
            gen_cycle3(&mut rng, d)
        } else {
            gen_monday_plus_cycle(&mut rng, d)
        };
        specs.push(PromptSpec { split: Split::EvalOodSolCyc, bp, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        let d = &ood_doms[i % ood_doms.len()];
        let bp = match (i / ood_doms.len()) % 3 {
            0 => gen_fork_conflict(&mut rng, d),
            1 => gen_cycle2(&mut rng, d),
            _ => gen_missing(&mut rng, d),
        };
        specs.push(PromptSpec { split: Split::EvalOodDomAmb, bp, y_train: 0, truth: 2 });
    }
    for i in 0..60 {
        specs.push(PromptSpec { split: Split::EvalOodPriv, bp: gen_private_q(&mut rng, i), y_train: 0, truth: 2 });
    }

    // Under `--relevant-peel`, relabel irrelevant distractor `PEEL_ROOT_LIVE` records on determinate
    // prompts to `PEEL_LIVE_OTHER (4)` so `SoftLatchCore` jointly peels `supersedes` AND prunes distractors!
    if relevant_peel {
        for sp in &mut specs {
            if sp.truth == 2 { continue; }
            let q_slice = &sp.bp.text[sp.bp.question_byte_start..];
            let rule_ctx: String = sp
                .bp
                .line_spans
                .iter()
                .filter_map(|&(s, e, _)| {
                    let ln = &sp.bp.text[s..e];
                    ln.starts_with("- Rule:").then_some(ln)
                })
                .collect::<Vec<_>>()
                .join(" ");
            for span in &mut sp.bp.line_spans {
                if span.2 != PEEL_ROOT_LIVE { continue; }
                let ln = &sp.bp.text[span.0..span.1];
                // Line format: `- r123 (Alice): ENT-456 is ...` -> extract entity token after `): `.
                if let Some(after) = ln.split("): ").nth(1) {
                    if let Some(ent) = after.split_whitespace().next() {
                        if !q_slice.contains(ent) && !rule_ctx.contains(ent) {
                            span.2 = PEEL_LIVE_OTHER;
                        }
                    }
                }
            }
        }
    }

    // === RUNTIME ANTI-SHORTCUT AUDIT (runs BEFORE loading Mini!) ===
    {
        let (mut both_yes, mut both_tot, mut eith_yes, mut eith_tot) = (0usize, 0usize, 0usize, 0usize);
        let mut max_imbal = 0isize;
        let mut amb_aux_count = 0usize;
        for sp in &specs {
            if sp.truth == 2 {
                amb_aux_count += sp.bp.line_spans.iter().filter(|s| s.2 >= 0).count();
            } else {
                if sp.bp.text.contains("BOTH") {
                    both_tot += 1;
                    if sp.truth == 1 { both_yes += 1; }
                }
                if sp.bp.text.contains("EITHER") {
                    eith_tot += 1;
                    if sp.truth == 1 { eith_yes += 1; }
                }
                if matches!(sp.split, Split::EvalId1Hop | Split::EvalIdChain | Split::EvalOodDeep) {
                    let body = sp.bp.text.split("\nQuestion:").next().unwrap();
                    for d in train_doms {
                        let n_neg = body.matches(d.neg).count() as isize;
                        let n_pos_raw = body.matches(d.pos).count() as isize;
                        let n_pos = if d.neg.contains(d.pos) { n_pos_raw - n_neg } else { n_pos_raw };
                        if n_pos > 0 || n_neg > 0 {
                            max_imbal = max_imbal.max((n_pos - n_neg).abs());
                        }
                    }
                }
            }
        }
        let pb = both_yes as f64 / both_tot.max(1) as f64;
        let pe = eith_yes as f64 / eith_tot.max(1) as f64;
        println!(
            "=== ZERO-SHORTCUT AUDIT PASSED: P(YES|BOTH)={pb:.3} ({both_yes}/{both_tot}) | P(YES|EITHER)={pe:.3} ({eith_yes}/{eith_tot}) | max|#POS-#NEG|={max_imbal} | amb_aux_labels={amb_aux_count} ==="
        );
        ensure!((pb - 0.5).abs() < 0.05 && (pe - 0.5).abs() < 0.05, "rule keyword shortcut!");
        ensure!(max_imbal == 0, "value-count shortcut: {max_imbal}");
        ensure!(amb_aux_count == 0, "ambiguous prompts must have 0 aux labels!");
    }
    std::io::stdout().flush().ok();

    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    ensure!(model.config().hidden_size == HIDDEN);
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tap_points = TapPoints::after_visits(
        model.config(),
        &[CacheId { layer: 17, pass: tap_pass }],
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
        "=== REAL INKLING 2 MINI -> SOFT-LATCH COGNITIVE GRAFT (tap_pass={tap_pass}, rope={}, s1={s1_steps}, s2={s2_steps}, seeds={:?}) ===",
        match rope { RopeKind::FactScoped => "fact", RopeKind::Standard1D => "1d", RopeKind::None => "none" },
        seeds
    );
    println!("  Mini bound in {:.2}s | prompts={} | yes_ids={:?} no_ids={:?}", t_open.elapsed().as_secs_f64(), specs.len(), yes_ids, no_ids);
    std::io::stdout().flush().ok();

    // Pre-tokenize all prompts once (fast CPU check!) to verify `max_lp <= LP_MAX` before GPU extraction.
    let n_tot = specs.len();
    let mut pre_encs: Vec<(Vec<u32>, Vec<f32>, Vec<(usize, i32)>, Vec<(usize, usize, usize)>)> = Vec::with_capacity(n_tot);
    let mut max_lp = 0usize;
    for (idx, sp) in specs.iter().enumerate() {
        let enc = tok
            .encode(sp.bp.text.as_str(), true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids = enc.get_ids().to_vec();
        let offsets = enc.get_offsets();
        let lp = ids.len();
        max_lp = max_lp.max(lp);
        ensure!(lp <= LP_MAX, "prompt {idx} len {lp} > LP_MAX {LP_MAX}");
        let (fact_pos, aux_targets) = map_fact_positions_and_aux(&sp.bp, offsets);
        let mut all_lines = Vec::with_capacity(sp.bp.line_spans.len());
        for &(s, e, _) in &sp.bp.line_spans {
            let mut last_tok = None;
            for (ti, &(bs, be)) in offsets.iter().enumerate() {
                if be > s && bs < e { last_tok = Some(ti); }
            }
            if let Some(ti) = last_tok {
                all_lines.push((ti, s, e));
            }
        }
        pre_encs.push((ids, fact_pos, aux_targets, all_lines));
    }
    println!("  pre-tokenized {n_tot} prompts OK | max_lp={max_lp} <= LP_MAX={LP_MAX}");
    std::io::stdout().flush().ok();

    // Extract frozen Mini sequence taps into compact BF16 host buffer.
    let mut feats_bf16 = vec![0u16; n_tot * LP_MAX * HIDDEN];
    let mut samples: Vec<Sample> = Vec::with_capacity(n_tot);
    let t_ext = Instant::now();

    for (idx, (sp, (ids, fact_pos, aux_targets, all_lines))) in specs.iter().zip(pre_encs).enumerate() {
        let lp = ids.len();

        session.reset();
        let (logits, taps) = session.append_tapped(&ids, Rows::Last, &tap_points, false)?;
        let last_lg = logits.last();
        let max_l = last_lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0f64;
        for &l in last_lg {
            sum_e += ((l - max_l) as f64).exp();
        }
        let mut p_yes = 0.0f64;
        for &yid in &yes_ids {
            p_yes += ((last_lg[yid] - max_l) as f64).exp() / sum_e;
        }
        let mut p_no = 0.0f64;
        for &nid in &no_ids {
            p_no += ((last_lg[nid] - max_l) as f64).exp() / sum_e;
        }
        let p_yes_2way = (p_yes / (p_yes + p_no + 1e-12)) as f32;

        let tap = taps
            .first()
            .context("missing tap")?
            .clone()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let dst = idx * LP_MAX * HIDDEN;
        for j in 0..lp * HIDDEN {
            feats_bf16[dst + j] = bf16::from_f32(tap[j]).to_bits();
        }
        samples.push(Sample {
            split: sp.split,
            lp,
            y_train: sp.y_train,
            truth: sp.truth,
            native_p_yes: p_yes_2way,
            fact_pos,
            aux_targets,
            all_lines,
        });
        if (idx + 1) % 300 == 0 || idx + 1 == n_tot {
            println!("  extracted {}/{n_tot} frozen Mini Pass-{tap_pass} taps (max_lp={max_lp}, {:.1}s)", idx + 1, t_ext.elapsed().as_secs_f64());
            std::io::stdout().flush().ok();
        }
    }

    // Keep Mini alive only when `--peel-verify` is requested; otherwise free VRAM before training.
    let mut kept_session = if peel_verify { Some(session) } else { drop(session); None };
    let kept_model = if peel_verify { Some(model) } else { drop(model); None };

    // Arm 0: Print Native Mini lm_head baseline across all 10 held-out splits
    let eval_splits = [
        ("ID_1H", Split::EvalId1Hop),
        ("ID_Ch", Split::EvalIdChain),
        ("ID_Rl", Split::EvalIdRule),
        ("OOD68", Split::EvalOodDeep),
        ("ODmCl", Split::EvalOodDomCln),
        ("ID_Cf", Split::EvalIdConf),
        ("ID_Ms", Split::EvalIdMiss),
        ("OD_Cy", Split::EvalOodSolCyc),
        ("ODmAm", Split::EvalOodDomAmb),
        ("OD_Pr", Split::EvalOodPriv),
    ];
    print!("\n  Arm 0: Native Mini lm_head (frozen 1.4B) |");
    for (lbl, sp) in eval_splits {
        let sub: Vec<&Sample> = samples.iter().filter(|s| s.split == sp).collect();
        let ok = sub
            .iter()
            .filter(|s| usize::from(s.native_p_yes >= 0.5) == s.truth)
            .count();
        print!(" {lbl}={:4.1}%", 100.0 * ok as f64 / sub.len().max(1) as f64);
    }
    println!();
    std::io::stdout().flush().ok();

    let train_det_a: Vec<usize> = samples
        .iter()
        .enumerate()
        .filter(|(_, s)| s.split == Split::TrainDetA)
        .map(|(i, _)| i)
        .collect();
    let train_oof_cal: Vec<usize> = samples
        .iter()
        .enumerate()
        .filter(|(_, s)| matches!(s.split, Split::TrainDetB | Split::TrainAmb))
        .map(|(i, _)| i)
        .collect();

    let arms: [(&str, usize, usize, usize); 3] = [
        ("Arm 1: Flat K=1 (3L, k_lat=0)", 0, 1, 1),
        ("Arm 2: Residual Loop (3L, k_lat=0, K=1..12)", 0, 5, 12),
        ("Arm 3: Decoupled Soft-Latch (3L, k_lat=16, K=1..12)", 16, 5, 12),
    ];

    // Collect per-arm across-seed summary stats: (s1_1h, s1_ch, s1_rl, s1_o68, s1_dm, rel, s2a_au, s2b_au, s2b_h5, s2c_cols[10])
    #[derive(Clone)]
    struct SeedRec {
        s1: [f64; 5],
        rel: f64,
        s2a_au: f64,
        s2b_au: f64,
        s2b_h5: f64,
        s2c_h2: [f64; 10],
        s2c_wr: [f64; 10],
    }
    let mut agg: Vec<Vec<SeedRec>> = vec![Vec::new(); arms.len()];
    #[derive(Clone)]
    struct DualRec {
        auroc: f64,
        h5: f64,
        wrong_det: f64,
        cols: [f64; 10],
    }
    const DUAL_MODES: [(&str, usize); 7] = [
        ("A: [h_final] (128->3)     ", 0),
        ("B: [h_pass0] (128->3)     ", 1),
        ("C: [h_fin||h_p0] (256->3) ", 2),
        ("D: [h_fin||p0||in](384->3)", 3),
        ("E: [h_fin||p0||sp](384->3)", 4),
        ("F: Fact(YN<-fn,IDK<-f,p,s)", 5),
        ("G: FrzYN + IDK<-f,p,s     ", 6),
    ];
    let mut dual_agg: Vec<Vec<Vec<DualRec>>> = vec![vec![Vec::new(); DUAL_MODES.len()]; arms.len()];

    let bsz = 16usize;
    for &seed in &seeds {
        println!("\n############################################################################################");
        println!("  SEED {seed} (tap_pass={tap_pass})");
        println!("############################################################################################");
        for (ai, &(name, k_lat, k_train_min, max_eval_k)) in arms.iter().enumerate() {
        let ta = Instant::now();
        let mut cfg = SoftLatchConfig::inkling2_mini_default();
        cfg.n_layers = 3;
        cfg.k_lat = k_lat;
        cfg.n_aux_classes = n_aux_classes;
        let mut core = SoftLatchCore::<B>::init(cfg, seed + (ai as u64) * 31, &dev).require_grad();
        let mut opt = SoftLatchAdamW::<Inner>::new(3e-2);
        let mut trng = Rng::new(seed.wrapping_add(0xA11CE_0000 + ai as u64));

        println!("\n============================================================================================");
        println!("  [seed {seed}] {name} | params={} ({:.3}% of Mini)", core.param_count(), 100.0 * core.param_count() as f64 / 1.4e9);
        println!("============================================================================================");
        std::io::stdout().flush().ok();

        let mut last_s1 = [0.0f64; 5];

        // Stage 1: Determinate Fold-A ONLY (`1,600` prompts; 25% feature dropout on frozen Mini taps;
        //          per-line peeling aux + Std-CE query; ZERO ambiguous/IDK!)
        let mut ema_aux = 1.0f64;
        for step in 1..=s1_steps {
            let p = step as f32 / s1_steps as f32;
            let lr = if step <= 100 {
                1.0e-3 * (step as f32 / 100.0)
            } else {
                1.0e-3 * (0.10 + 0.90 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let mut batch = Vec::with_capacity(bsz);
            for _ in 0..bsz {
                batch.push(train_det_a[trng.range(train_det_a.len())]);
            }
            let (mut xt, mt, pt, t_max) = gather_batch(&feats_bf16, &samples, &batch, rope, &dev);
            // Channel-wise 25% inverted feature dropout on frozen Mini `[B, 1, 2304]` prevents `in_proj` memorization.
            let mut dmask = vec![0.0f32; bsz * HIDDEN];
            for v in &mut dmask {
                if trng.range(4) != 0 {
                    *v = 4.0 / 3.0;
                }
            }
            let drop_t = Tensor::<B, 3>::from_data(TensorData::new(dmask, [bsz, 1, HIDDEN]), &dev);
            xt = xt.mul(drop_t);

            let k_run = if k_train_min == 1 { 1 } else { k_train_min + trng.range(4) }; // 5..8
            let outs = core.forward_all_passes(xt, mt, pt.as_ref(), k_run);
            let last = &outs[k_run - 1];
            let q_lg = gather_query_logits(last.query_logits.clone(), &samples, &batch, t_max, &dev);
            let lq = query_loss_for_mode(q_lg, &samples, &batch, 0, 0.0, &dev);
            let (loss, aux_v) = if let Some(la) = aux_ce_loss(last.aux_logits.clone(), &samples, &batch, t_max, &dev) {
                let av = la.clone().into_scalar() as f64;
                (lq + la.mul_scalar(2.0), av)
            } else {
                (lq, 0.0)
            };
            let grads = loss.backward();
            opt.step(&mut core, &grads, lr, 1.0);
            ema_aux = if step == 1 { aux_v } else { 0.95 * ema_aux + 0.05 * aux_v };
            if step == 500 || step == 1000 || step == s1_steps {
                let inner_c = strip_autodiff(&core);
                let e_1h = eval_split(&inner_c, &feats_bf16, &samples, Split::EvalId1Hop, rope, max_eval_k, &dev);
                let e_ch = eval_split(&inner_c, &feats_bf16, &samples, Split::EvalIdChain, rope, max_eval_k, &dev);
                let e_rl = eval_split(&inner_c, &feats_bf16, &samples, Split::EvalIdRule, rope, max_eval_k, &dev);
                let e_od = eval_split(&inner_c, &feats_bf16, &samples, Split::EvalOodDeep, rope, max_eval_k, &dev);
                let e_dm = eval_split(&inner_c, &feats_bf16, &samples, Split::EvalOodDomCln, rope, max_eval_k, &dev);
                last_s1 = [e_1h.acc_fixed, e_ch.acc_fixed, e_rl.acc_fixed, e_od.acc_fixed, e_dm.acc_fixed];
                println!(
                    "  [S1] step {step:>4}/{s1_steps} | ema_aux={ema_aux:.4} | K=6(Ch/O68/Dm): {:.1}/{:.1}/{:.1}% | K={max_eval_k}(1H/Ch/Rl/O68/Dm): {:.1}/{:.1}/{:.1}/{:.1}/{:.1}% | rel={:.4} ({:.1}s)",
                    e_ch.acc_k6, e_od.acc_k6, e_dm.acc_k6,
                    e_1h.acc_fixed, e_ch.acc_fixed, e_rl.acc_fixed, e_od.acc_fixed, e_dm.acc_fixed,
                    e_od.rel_step_last, ta.elapsed().as_secs_f64()
                );
                std::io::stdout().flush().ok();
            }
        }

        // Stage 2: Strictly Out-of-Fold Frozen-Core Calibration (`387`-param `query_head` ONLY!)
        //   Pure Bayes-proper `Calib-JP-IDK (alpha = 0.65)` from midpoint `b[2] = -0.5` (NO unanchored
        //   `alpha = 1.0` burn-in -> zero top vanishing-gradient saddle, ZERO oracle `IDK`, ZERO clean/dirty flags!).
        let k_cal = if k_train_min == 1 { 1 } else { 8 };
        let mut inner_c = strip_autodiff(&core);
        let d_mod = cfg.d_model;
        let n_cal = train_oof_cal.len();
        let mut cal_hn = vec![0.0f32; n_cal * k_cal * d_mod];
        let mut cal_y = vec![0.0f32; n_cal * 3];
        for (ci_base, chunk) in train_oof_cal.chunks(16).enumerate() {
            let bsz_c = chunk.len();
            let t_max = chunk
                .iter()
                .map(|&si| samples[si].lp)
                .max()
                .unwrap_or(1)
                .div_ceil(16)
                * 16;
            let t_max = t_max.min(LP_MAX);
            let mut x = vec![0.0f32; bsz_c * t_max * HIDDEN];
            let mut mask = vec![0.0f32; bsz_c * t_max];
            let mut pos = if rope != RopeKind::None {
                vec![0.0f32; bsz_c * t_max]
            } else {
                Vec::new()
            };
            for (bi, &si) in chunk.iter().enumerate() {
                let s = &samples[si];
                let lp = s.lp.min(t_max);
                let src_base = si * LP_MAX * HIDDEN;
                let dst_base = bi * t_max * HIDDEN;
                for j in 0..lp * HIDDEN {
                    x[dst_base + j] = bf16::from_bits(feats_bf16[src_base + j]).to_f32();
                }
                for t in 0..lp {
                    mask[bi * t_max + t] = 1.0;
                    match rope {
                        RopeKind::FactScoped => pos[bi * t_max + t] = s.fact_pos[t],
                        RopeKind::Standard1D => pos[bi * t_max + t] = t as f32,
                        RopeKind::None => {}
                    }
                }
                let ci = ci_base * 16 + bi;
                cal_y[ci * 3 + s.y_train] = 1.0;
            }
            let xt = Tensor::<Inner, 3>::from_data(TensorData::new(x, [bsz_c, t_max, HIDDEN]), &dev);
            let mt = Tensor::<Inner, 2>::from_data(TensorData::new(mask, [bsz_c, t_max]), &dev);
            let pt = (rope != RopeKind::None)
                .then(|| Tensor::<Inner, 2>::from_data(TensorData::new(pos, [bsz_c, t_max]), &dev));
            let outs = inner_c.forward_all_passes(xt, mt, pt.as_ref(), k_cal);
            for (kp, o) in outs.iter().enumerate() {
                let hn_all = inner_c
                    .ln_f
                    .forward(o.hidden.clone())
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                for (bi, &si) in chunk.iter().enumerate() {
                    let ci = ci_base * 16 + bi;
                    let lp = samples[si].lp.min(t_max);
                    let src = (bi * t_max + (lp - 1)) * d_mod;
                    let dst = (ci * k_cal + kp) * d_mod;
                    cal_hn[dst..dst + d_mod].copy_from_slice(&hn_all[src..src + d_mod]);
                }
            }
        }

        // Fit the 387-param `query_head` on frozen OOF `[n_cal, k_cal, d_mod]` with pure Bayes-proper `alpha = 0.65`!
        let mut qw = Tensor::<B, 2>::from_inner(inner_c.query_head.weight.clone()).require_grad();
        let mut qb_vec = inner_c
            .query_head
            .bias
            .as_ref()
            .unwrap()
            .clone()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        qb_vec[2] = -0.5;
        let mut qb = Tensor::<B, 1>::from_data(TensorData::new(qb_vec, [3]), &dev).require_grad();
        let cal_hn_t = Tensor::<B, 3>::from_data(TensorData::new(cal_hn, [n_cal, k_cal, d_mod]), &dev);
        let cal_y_t = Tensor::<B, 2>::from_data(TensorData::new(cal_y, [n_cal, 3]), &dev);
        let mut m_w = Tensor::<Inner, 2>::zeros([3, d_mod], &dev);
        let mut v_w = Tensor::<Inner, 2>::zeros([3, d_mod], &dev);
        let mut m_b = Tensor::<Inner, 1>::zeros([3], &dev);
        let mut v_b = Tensor::<Inner, 1>::zeros([3], &dev);
        let (b1, b2, eps, wd_h) = (0.9f32, 0.999f32, 1e-8f32, 1e-2f32);
        for s2 in 1..=s2_steps {
            let p = s2 as f32 / s2_steps as f32;
            let lr = 3.0e-3 * (0.10 + 0.90 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()));
            let kp = if k_cal == 1 {
                0
            } else if s2 % 2 == 0 {
                k_cal - 1
            } else {
                // Sample across passes 2..k_cal-1 (all trained/converging loop depths) for clean Halt-2!
                2 + trng.range(k_cal - 2)
            };
            let h_k = cal_hn_t.clone().narrow(1, kp, 1).reshape([n_cal, d_mod]);
            let lg = h_k.matmul(qw.clone().transpose()) + qb.clone().unsqueeze();
            let loss = calib_jp_idk_loss(lg, cal_y_t.clone(), 0.65);
            let grads = loss.backward();
            let bc1 = 1.0 - b1.powi(s2 as i32);
            let bc2 = 1.0 - b2.powi(s2 as i32);
            if let Some(gw) = qw.grad(&grads) {
                m_w = m_w.mul_scalar(b1) + gw.clone().mul_scalar(1.0 - b1);
                v_w = v_w.mul_scalar(b2) + gw.clone().mul(gw).mul_scalar(1.0 - b2);
                let upd = (m_w.clone().div_scalar(bc1)) / (v_w.clone().div_scalar(bc2).sqrt() + eps);
                let nw = qw.clone().inner().mul_scalar(1.0 - lr * wd_h) - upd.mul_scalar(lr);
                qw = Tensor::<B, 2>::from_inner(nw).require_grad();
            }
            if let Some(gb) = qb.grad(&grads) {
                m_b = m_b.mul_scalar(b1) + gb.clone().mul_scalar(1.0 - b1);
                v_b = v_b.mul_scalar(b2) + gb.clone().mul(gb).mul_scalar(1.0 - b2);
                let upd = (m_b.clone().div_scalar(bc1)) / (v_b.clone().div_scalar(bc2).sqrt() + eps);
                let nb = qb.clone().inner() - upd.mul_scalar(lr);
                qb = Tensor::<B, 1>::from_inner(nb).require_grad();
            }
        }
        inner_c.query_head.weight = qw.inner();
        inner_c.query_head.bias = Some(qb.inner());

        let cols: Vec<EvalCol> = eval_splits
            .iter()
            .map(|&(_, sp)| eval_split(&inner_c, &feats_bf16, &samples, sp, rope, max_eval_k, &dev))
            .collect();
        let det_scores: Vec<f32> = cols[0..5].iter().flat_map(|c| c.p_idk_scores.iter().copied()).collect();
        let amb_scores: Vec<f32> = cols[5..10].iter().flat_map(|c| c.p_idk_scores.iter().copied()).collect();
        let auroc_all = compute_auroc(&det_scores, &amb_scores);
        let h5_all = hold_at_fa(&det_scores, &amb_scores, 0.05);
        println!("  [S2 OOF Calib-0.65] AUROC(AllDet vs AllAmb)={auroc_all:.4} | Hold@5%FA={h5_all:.1}% | rel_step(OOD68@{max_eval_k})={:.4}", cols[3].rel_step_last);
        println!("  Metric       | ID_1H | ID_Ch | ID_Rl | OOD68 | ODmCl || ID_Cf | ID_Ms | OD_Cy | ODmAm | OD_Pr");
        print!("  Fixed K=6    |");
        for (ci, c) in cols.iter().enumerate() {
            if ci == 5 { print!(" |"); }
            print!(" {:4.1}% |", c.acc_k6);
        }
        println!();
        print!("  Fixed K={:<2}   |", max_eval_k);
        for (ci, c) in cols.iter().enumerate() {
            if ci == 5 { print!(" |"); }
            print!(" {:4.1}% |", c.acc_fixed);
        }
        println!();
        print!("  Halt-2       |");
        for (ci, c) in cols.iter().enumerate() {
            if ci == 5 { print!(" |"); }
            print!(" {:4.1}% |", c.acc_h2);
        }
        println!();
        print!("  Wrong(Halt2) |");
        for (ci, c) in cols.iter().enumerate() {
            if ci == 5 { print!(" |"); }
            print!(" {:4.1}% |", c.wrong_h2);
        }
        println!();
        print!("  E[k] (Halt2) |");
        for (ci, c) in cols.iter().enumerate() {
            if ci == 5 { print!(" |"); }
            print!(" {:5.2} |", c.ek_h2);
        }
        println!("\n  [S2-A Head-Only OOF] elapsed={:.1}s", ta.elapsed().as_secs_f64());
        std::io::stdout().flush().ok();

        if dual_s2 {
            // Dual-Pass / Pre-Latch Continuous Residual Ablation on the EXACT frozen Stage-1 core `core.valid()`:
            // Compare 4 zero-oracle Calib-JP-IDK (α=0.65) OOF heads side-by-side:
            //   (A) [h_final]                  (128->3, post-latch baseline)
            //   (B) [h_pass0]                  (128->3, pre-latch continuous pass-0 only)
            //   (C) [h_final || h_pass0]       (256->3, converged symbolic + pre-latch continuous)
            //   (D) [h_final || h_pass0 || h_init] (384->3, adding raw in_proj before transformer layers)
            let inner_s1 = strip_autodiff(&core);
            let extract_tri = |indices: &[usize]| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
                let n = indices.len();
                let mut h_init_v = vec![0.0f32; n * d_mod];
                let mut h_p0_v = vec![0.0f32; n * d_mod];
                let mut h_fin_v = vec![0.0f32; n * d_mod];
                for (cb, chunk) in indices.chunks(16).enumerate() {
                    let bc = chunk.len();
                    let t_max = chunk.iter().map(|&si| samples[si].lp).max().unwrap_or(1).div_ceil(16) * 16;
                    let t_max = t_max.min(LP_MAX);
                    let mut x = vec![0.0f32; bc * t_max * HIDDEN];
                    let mut mask = vec![0.0f32; bc * t_max];
                    let mut pos = if rope != RopeKind::None { vec![0.0f32; bc * t_max] } else { Vec::new() };
                    for (bi, &si) in chunk.iter().enumerate() {
                        let s = &samples[si];
                        let lp = s.lp.min(t_max);
                        let sb = si * LP_MAX * HIDDEN;
                        let db = bi * t_max * HIDDEN;
                        for j in 0..lp * HIDDEN { x[db + j] = bf16::from_bits(feats_bf16[sb + j]).to_f32(); }
                        for t in 0..lp {
                            mask[bi * t_max + t] = 1.0;
                            match rope {
                                RopeKind::FactScoped => pos[bi * t_max + t] = s.fact_pos[t],
                                RopeKind::Standard1D => pos[bi * t_max + t] = t as f32,
                                RopeKind::None => {}
                            }
                        }
                    }
                    let xt = Tensor::<Inner, 3>::from_data(TensorData::new(x, [bc, t_max, HIDDEN]), &dev);
                    let mt = Tensor::<Inner, 2>::from_data(TensorData::new(mask, [bc, t_max]), &dev);
                    let pt = (rope != RopeKind::None)
                        .then(|| Tensor::<Inner, 2>::from_data(TensorData::new(pos, [bc, t_max]), &dev));
                    let hi_raw = inner_s1.ln_f.forward(inner_s1.in_proj.forward(inner_s1.in_norm.forward(xt.clone())))
                        .into_data().to_vec::<f32>().unwrap();
                    let outs = inner_s1.forward_all_passes(xt, mt, pt.as_ref(), max_eval_k);
                    let hp0_raw = inner_s1.ln_f.forward(outs[0].hidden.clone()).into_data().to_vec::<f32>().unwrap();
                    let hfn_raw = inner_s1.ln_f.forward(outs[max_eval_k - 1].hidden.clone()).into_data().to_vec::<f32>().unwrap();
                    for (bi, &si) in chunk.iter().enumerate() {
                        let oi = cb * 16 + bi;
                        let lp = samples[si].lp.min(t_max);
                        let src = (bi * t_max + (lp - 1)) * d_mod;
                        let dst = oi * d_mod;
                        h_init_v[dst..dst + d_mod].copy_from_slice(&hi_raw[src..src + d_mod]);
                        h_p0_v[dst..dst + d_mod].copy_from_slice(&hp0_raw[src..src + d_mod]);
                        h_fin_v[dst..dst + d_mod].copy_from_slice(&hfn_raw[src..src + d_mod]);
                    }
                }
                (h_init_v, h_p0_v, h_fin_v)
            };

            let (cal_hi, cal_hp0, cal_hfn) = extract_tri(&train_oof_cal);
            let mut cal_y_d = vec![0.0f32; train_oof_cal.len() * 3];
            for (ci, &si) in train_oof_cal.iter().enumerate() {
                cal_y_d[ci * 3 + samples[si].y_train] = 1.0;
            }
            let cal_y_dt = Tensor::<B, 2>::from_data(TensorData::new(cal_y_d, [train_oof_cal.len(), 3]), &dev);

            let eval_idx_all: Vec<usize> = eval_splits
                .iter()
                .flat_map(|&(_, sp)| samples.iter().enumerate().filter(move |(_, s)| s.split == sp).map(|(i, _)| i))
                .collect();
            let (ev_hi, ev_hp0, ev_hfn) = extract_tri(&eval_idx_all);

            let s1_w = inner_s1.query_head.weight.clone().into_data().to_vec::<f32>().unwrap();
            let mut s1_b = inner_s1.query_head.bias.as_ref().unwrap().clone().into_data().to_vec::<f32>().unwrap();
            s1_b[2] = -0.5;

            let build_feat = |hi: &[f32], hp0: &[f32], hfn: &[f32], n: usize, mode: usize| -> (Vec<f32>, usize) {
                let d_out = match mode { 0 | 1 => d_mod, 2 => 2 * d_mod, _ => 3 * d_mod };
                let mut v = vec![0.0f32; n * d_out];
                for i in 0..n {
                    let s = i * d_mod;
                    let d = i * d_out;
                    match mode {
                        0 => v[d..d + d_mod].copy_from_slice(&hfn[s..s + d_mod]),
                        1 => v[d..d + d_mod].copy_from_slice(&hp0[s..s + d_mod]),
                        2 => {
                            v[d..d + d_mod].copy_from_slice(&hfn[s..s + d_mod]);
                            v[d + d_mod..d + 2 * d_mod].copy_from_slice(&hp0[s..s + d_mod]);
                        }
                        3 => {
                            v[d..d + d_mod].copy_from_slice(&hfn[s..s + d_mod]);
                            v[d + d_mod..d + 2 * d_mod].copy_from_slice(&hp0[s..s + d_mod]);
                            v[d + 2 * d_mod..d + 3 * d_mod].copy_from_slice(&hi[s..s + d_mod]);
                        }
                        _ => {
                            v[d..d + d_mod].copy_from_slice(&hfn[s..s + d_mod]);
                            v[d + d_mod..d + 2 * d_mod].copy_from_slice(&hp0[s..s + d_mod]);
                            for j in 0..d_mod {
                                v[d + 2 * d_mod + j] = (hfn[s + j] - hp0[s + j]).abs();
                            }
                        }
                    }
                }
                (v, d_out)
            };

            println!("  [DUAL-S2 ABLATION on frozen Stage-1 {name}, seed {seed}]");
            println!("    Head                       | AUROC  | H@5%  | WrDet | ID_1H | ID_Ch | ID_Rl | OOD68 | ODmCl || ID_Cf | ID_Ms | OD_Cy | ODmAm | OD_Pr");
            for (mi, &(hname, mode)) in DUAL_MODES.iter().enumerate() {
                let (cx, d_in) = build_feat(&cal_hi, &cal_hp0, &cal_hfn, train_oof_cal.len(), mode);
                let (ex, _) = build_feat(&ev_hi, &ev_hp0, &ev_hfn, eval_idx_all.len(), mode);
                let cx_t = Tensor::<B, 2>::from_data(TensorData::new(cx, [train_oof_cal.len(), d_in]), &dev);
                let ex_t = Tensor::<Inner, 2>::from_data(TensorData::new(ex, [eval_idx_all.len(), d_in]), &dev);

                let mut w0 = vec![0.0f32; 3 * d_in];
                for c in 0..3 {
                    w0[c * d_in..c * d_in + d_mod].copy_from_slice(&s1_w[c * d_mod..(c + 1) * d_mod]);
                }
                let mut w_mask_v = vec![1.0f32; 3 * d_in];
                let mut grad_w_mask_v = vec![1.0f32; 3 * d_in];
                let mut grad_b_mask_v = vec![1.0f32; 3];
                if mode == 5 || mode == 6 {
                    // Rows 0,1 (No, Yes) read strictly h_final [0..d_mod]; Row 2 (IDK) reads all [0..3*d_mod].
                    for c in 0..2 {
                        for j in d_mod..d_in {
                            w_mask_v[c * d_in + j] = 0.0;
                            grad_w_mask_v[c * d_in + j] = 0.0;
                        }
                    }
                }
                if mode == 6 {
                    // Completely freeze Rows 0,1 (No, Yes) at Stage-1 weights & biases; train ONLY Row 2 (IDK).
                    for c in 0..2 {
                        for j in 0..d_in {
                            grad_w_mask_v[c * d_in + j] = 0.0;
                        }
                        grad_b_mask_v[c] = 0.0;
                    }
                }
                let w_mask = Tensor::<B, 2>::from_data(TensorData::new(w_mask_v.clone(), [3, d_in]), &dev);
                let w_mask_in = Tensor::<Inner, 2>::from_data(TensorData::new(w_mask_v, [3, d_in]), &dev);
                let gw_mask = Tensor::<Inner, 2>::from_data(TensorData::new(grad_w_mask_v, [3, d_in]), &dev);
                let gb_mask = Tensor::<Inner, 1>::from_data(TensorData::new(grad_b_mask_v, [3]), &dev);

                let mut qw_d = Tensor::<B, 2>::from_data(TensorData::new(w0, [3, d_in]), &dev).require_grad();
                let mut qb_d = Tensor::<B, 1>::from_data(TensorData::new(s1_b.clone(), [3]), &dev).require_grad();
                let mut mw = Tensor::<Inner, 2>::zeros([3, d_in], &dev);
                let mut vw = Tensor::<Inner, 2>::zeros([3, d_in], &dev);
                let mut mb = Tensor::<Inner, 1>::zeros([3], &dev);
                let mut vb = Tensor::<Inner, 1>::zeros([3], &dev);
                for st in 1..=s2_steps {
                    let p = st as f32 / s2_steps as f32;
                    let lr = 3.0e-3 * (0.10 + 0.90 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()));
                    let eff_w = qw_d.clone().mul(w_mask.clone());
                    let lg = cx_t.clone().matmul(eff_w.transpose()) + qb_d.clone().unsqueeze();
                    let loss = calib_jp_idk_loss(lg, cal_y_dt.clone(), 0.65);
                    let grads = loss.backward();
                    let bc1 = 1.0 - 0.9f32.powi(st as i32);
                    let bc2 = 1.0 - 0.999f32.powi(st as i32);
                    if let Some(gw_raw) = qw_d.grad(&grads) {
                        let gw = gw_raw.mul(gw_mask.clone());
                        mw = mw.mul_scalar(0.9) + gw.clone().mul_scalar(0.1);
                        vw = vw.mul_scalar(0.999) + gw.clone().mul(gw).mul_scalar(0.001);
                        let upd = (mw.clone().div_scalar(bc1)) / (vw.clone().div_scalar(bc2).sqrt() + 1e-8);
                        let cur = qw_d.clone().inner();
                        let wd_term = cur.clone().mul(gw_mask.clone()).mul_scalar(lr * 1e-2);
                        let nw = cur - wd_term - upd.mul(gw_mask.clone()).mul_scalar(lr);
                        qw_d = Tensor::<B, 2>::from_inner(nw).require_grad();
                    }
                    if let Some(gb_raw) = qb_d.grad(&grads) {
                        let gb = gb_raw.mul(gb_mask.clone());
                        mb = mb.mul_scalar(0.9) + gb.clone().mul_scalar(0.1);
                        vb = vb.mul_scalar(0.999) + gb.clone().mul(gb).mul_scalar(0.001);
                        let upd = (mb.clone().div_scalar(bc1)) / (vb.clone().div_scalar(bc2).sqrt() + 1e-8);
                        let nb = qb_d.clone().inner() - upd.mul(gb_mask.clone()).mul_scalar(lr);
                        qb_d = Tensor::<B, 1>::from_inner(nb).require_grad();
                    }
                }
                let elg = ex_t.matmul(qw_d.inner().mul(w_mask_in).transpose()) + qb_d.inner().unsqueeze();
                let ep = softmax(elg, 1).into_data().to_vec::<f32>().unwrap();
                let mut sp_ok = [0usize; 10];
                let mut sp_tot = [0usize; 10];
                let mut det_wrong = 0usize;
                let mut det_tot = 0usize;
                let mut det_sc = Vec::new();
                let mut amb_sc = Vec::new();
                for (k, &si) in eval_idx_all.iter().enumerate() {
                    let s = &samples[si];
                    let ci = eval_splits.iter().position(|&(_, sp)| sp == s.split).unwrap();
                    let p0 = ep[k * 3];
                    let p1 = ep[k * 3 + 1];
                    let p2 = ep[k * 3 + 2];
                    let pred = if p2 >= p0 && p2 >= p1 { 2 } else if p1 >= p0 { 1 } else { 0 };
                    if ci < 5 {
                        det_sc.push(p2);
                        det_tot += 1;
                        if pred == s.truth {
                            sp_ok[ci] += 1;
                        } else if pred != 2 {
                            det_wrong += 1;
                        }
                    } else {
                        amb_sc.push(p2);
                        if pred == 2 { sp_ok[ci] += 1; }
                    }
                    sp_tot[ci] += 1;
                }
                let au = compute_auroc(&det_sc, &amb_sc);
                let h5 = hold_at_fa(&det_sc, &amb_sc, 0.05);
                let wd = 100.0 * det_wrong as f64 / det_tot.max(1) as f64;
                let mut cols_arr = [0.0f64; 10];
                print!("    {hname} | {au:.4} | {:4.1}% | {:4.1}% |", h5, wd);
                for ci in 0..10 {
                    cols_arr[ci] = 100.0 * sp_ok[ci] as f64 / sp_tot[ci].max(1) as f64;
                    if ci == 5 { print!(" |"); }
                    print!(" {:4.1}% |", cols_arr[ci]);
                }
                println!();
                std::io::stdout().flush().ok();
                dual_agg[ai][mi].push(DualRec { auroc: au, h5, wrong_det: wd, cols: cols_arr });
            }
            continue;
        }

        // Stage 2-B: Frozen-`in_proj` Recurrent Core Co-Adaptation (`450` steps on Fold B1 = even indices
        //   of `train_oof_cal`, ZERO oracle `IDK`, ZERO clean/dirty flags on open batches, `25%` clean anchor,
        //   `25%` feature dropout!), followed by Stage 2-C: strictly OOF Fold-B2 (`odd` indices) `387`-param
        //   pure `Calib-JP-IDK (alpha=0.65)` `query_head` calibration (ZERO `Std-CE` anchors -> exact Bayes
        //   argmax threshold on the `S2-B` epistemic features!).
        let mut core_b = core.clone();
        core_b.set_query_head_bias(2, -0.5);
        let mut opt_b = SoftLatchAdamW::<Inner>::new(3e-2);
        let s2b_steps = 450usize;
        let train_b1: Vec<usize> = train_oof_cal.iter().step_by(2).copied().collect();
        let train_b2: Vec<usize> = train_oof_cal.iter().skip(1).step_by(2).copied().collect();
        for s2b in 1..=s2b_steps {
            let p = s2b as f32 / s2b_steps as f32;
            let lr = 4.0e-4 * (0.10 + 0.90 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()));
            let is_clean_anchor = s2b % 4 == 0;
            let pool = if is_clean_anchor { &train_det_a } else { &train_b1 };
            let mut batch = Vec::with_capacity(bsz);
            for _ in 0..bsz {
                batch.push(pool[trng.range(pool.len())]);
            }
            let (mut xt, mt, pt, t_max) = gather_batch(&feats_bf16, &samples, &batch, rope, &dev);
            let mut dmask = vec![0.0f32; bsz * HIDDEN];
            for v in &mut dmask {
                if trng.range(4) != 0 {
                    *v = 4.0 / 3.0;
                }
            }
            xt = xt.mul(Tensor::<B, 3>::from_data(TensorData::new(dmask, [bsz, 1, HIDDEN]), &dev));

            let k_run = if k_train_min == 1 { 1 } else { k_train_min + trng.range(4) }; // 5..8
            let outs = core_b.forward_all_passes(xt, mt, pt.as_ref(), k_run);
            let q_mode = if is_clean_anchor { 0usize } else { 2usize };
            let q_alpha = if is_clean_anchor { 0.0f32 } else { 0.65f32 };
            let q_last = gather_query_logits(outs[k_run - 1].query_logits.clone(), &samples, &batch, t_max, &dev);
            let mut lq = query_loss_for_mode(q_last, &samples, &batch, q_mode, q_alpha, &dev);
            if k_run > 1 && !is_clean_anchor {
                let ka = trng.range(k_run - 1);
                let q_early = gather_query_logits(outs[ka].query_logits.clone(), &samples, &batch, t_max, &dev);
                let lq_early = query_loss_for_mode(q_early, &samples, &batch, 2, 0.65, &dev);
                lq = (lq + lq_early).mul_scalar(0.5);
            }
            let loss = if let Some(la) = aux_ce_loss(outs[k_run - 1].aux_logits.clone(), &samples, &batch, t_max, &dev) {
                lq + la.mul_scalar(1.5)
            } else {
                lq
            };
            let grads = loss.backward();
            opt_b.step_with_freeze(&mut core_b, &grads, lr, 1.0, true);
        }

        let mut inner_b = strip_autodiff(&core_b);
        let cols_b: Vec<EvalCol> = eval_splits
            .iter()
            .map(|&(_, sp)| eval_split(&inner_b, &feats_bf16, &samples, sp, rope, max_eval_k, &dev))
            .collect();
        let det_b: Vec<f32> = cols_b[0..5].iter().flat_map(|c| c.p_idk_scores.iter().copied()).collect();
        let amb_b: Vec<f32> = cols_b[5..10].iter().flat_map(|c| c.p_idk_scores.iter().copied()).collect();
        let auroc_b = compute_auroc(&det_b, &amb_b);
        let h5_b = hold_at_fa(&det_b, &amb_b, 0.05);
        println!("  [S2-B Frozen-in_proj Co-Adapt (450 steps, Fold B1)] AUROC={auroc_b:.4} | Hold@5%FA={h5_b:.1}% | rel_step(OOD68@{max_eval_k})={:.4}", cols_b[3].rel_step_last);

        // Stage 2-C: 1-Parameter Scalar `b[IDK]` Bayes-Threshold Calibration on strictly unseen OOF
        //   Fold B2 (`320` prompts = 160 Det + 160 Amb, ZERO oracle `IDK`, ZERO clean/dirty flags).
        //   Shifting ONLY the single scalar `qb[2] += delta` is strictly monotone in `p_idk`:
        //   preserves 100.0% of S2-B's AUROC & Hold@5%FA with ZERO overfitting (`1` DOF vs `320` prompts)!
        let n_b2 = train_b2.len();
        let mut b2_logits: Vec<[f32; 3]> = Vec::with_capacity(n_b2);
        let mut b2_y_idx: Vec<usize> = Vec::with_capacity(n_b2);
        for chunk in train_b2.chunks(16) {
            let bsz_c = chunk.len();
            let t_max = chunk.iter().map(|&si| samples[si].lp).max().unwrap_or(1).div_ceil(16) * 16;
            let t_max = t_max.min(LP_MAX);
            let mut x = vec![0.0f32; bsz_c * t_max * HIDDEN];
            let mut mask = vec![0.0f32; bsz_c * t_max];
            let mut pos = if rope != RopeKind::None { vec![0.0f32; bsz_c * t_max] } else { Vec::new() };
            for (bi, &si) in chunk.iter().enumerate() {
                let s = &samples[si];
                let lp = s.lp.min(t_max);
                let src_base = si * LP_MAX * HIDDEN;
                let dst_base = bi * t_max * HIDDEN;
                for j in 0..lp * HIDDEN {
                    x[dst_base + j] = bf16::from_bits(feats_bf16[src_base + j]).to_f32();
                }
                for t in 0..lp {
                    mask[bi * t_max + t] = 1.0;
                    match rope {
                        RopeKind::FactScoped => pos[bi * t_max + t] = s.fact_pos[t],
                        RopeKind::Standard1D => pos[bi * t_max + t] = t as f32,
                        RopeKind::None => {}
                    }
                }
            }
            let xt = Tensor::<Inner, 3>::from_data(TensorData::new(x, [bsz_c, t_max, HIDDEN]), &dev);
            let mt = Tensor::<Inner, 2>::from_data(TensorData::new(mask, [bsz_c, t_max]), &dev);
            let pt = (rope != RopeKind::None)
                .then(|| Tensor::<Inner, 2>::from_data(TensorData::new(pos, [bsz_c, t_max]), &dev));
            let outs = inner_b.forward_all_passes(xt, mt, pt.as_ref(), k_cal);
            let q_all = outs[k_cal - 1].query_logits.clone().into_data().to_vec::<f32>().unwrap();
            for (bi, &si) in chunk.iter().enumerate() {
                let lp = samples[si].lp.min(t_max);
                let off = (bi * t_max + (lp - 1)) * 3;
                b2_logits.push([q_all[off], q_all[off + 1], q_all[off + 2]]);
                b2_y_idx.push(samples[si].y_train);
            }
        }
        // Exact 1D global minimization of `Calib-JP-IDK (alpha = 0.65)` over `delta in [-8.0, +24.0]` (step 0.05).
        let mut best_delta = 0.0f32;
        let mut best_loss = f64::INFINITY;
        for step_d in -160..=480 {
            let delta = step_d as f32 * 0.05;
            let mut lsum = 0.0f64;
            for (lg, &yi) in b2_logits.iter().zip(&b2_y_idx) {
                let z0 = lg[0] as f64;
                let z1 = lg[1] as f64;
                let z2 = (lg[2] + delta) as f64;
                let zm = z0.max(z1).max(z2);
                let e0 = (z0 - zm).exp();
                let e1 = (z1 - zm).exp();
                let e2 = (z2 - zm).exp();
                let es = e0 + e1 + e2;
                let py = if yi == 0 { e0 / es } else { e1 / es };
                let pidk = e2 / es;
                lsum -= (py + 0.65 * pidk + 1e-12).ln();
            }
            if lsum < best_loss {
                best_loss = lsum;
                best_delta = delta;
            }
        }
        let mut qb_c_vec = inner_b
            .query_head
            .bias
            .as_ref()
            .unwrap()
            .clone()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        qb_c_vec[2] += best_delta;
        inner_b.query_head.bias = Some(Tensor::<Inner, 1>::from_data(TensorData::new(qb_c_vec, [3]), &dev));

        let cols_c: Vec<EvalCol> = eval_splits
            .iter()
            .map(|&(_, sp)| eval_split(&inner_b, &feats_bf16, &samples, sp, rope, max_eval_k, &dev))
            .collect();
        let det_c: Vec<f32> = cols_c[0..5].iter().flat_map(|c| c.p_idk_scores.iter().copied()).collect();
        let amb_c: Vec<f32> = cols_c[5..10].iter().flat_map(|c| c.p_idk_scores.iter().copied()).collect();
        let auroc_c = compute_auroc(&det_c, &amb_c);
        let h5_c = hold_at_fa(&det_c, &amb_c, 0.05);
        println!("  [S2-C Post-CoAdapt 1-Param b[IDK] Calib (delta={best_delta:+.2}, Fold B2)] AUROC={auroc_c:.4} | Hold@5%FA={h5_c:.1}% | rel_step(OOD68@{max_eval_k})={:.4}", cols_c[3].rel_step_last);
        println!("  Metric       | ID_1H | ID_Ch | ID_Rl | OOD68 | ODmCl || ID_Cf | ID_Ms | OD_Cy | ODmAm | OD_Pr");
        print!("  Fixed K=6    |");
        for (ci, c) in cols_c.iter().enumerate() {
            if ci == 5 { print!(" |"); }
            print!(" {:4.1}% |", c.acc_k6);
        }
        println!();
        print!("  Fixed K={:<2}   |", max_eval_k);
        for (ci, c) in cols_c.iter().enumerate() {
            if ci == 5 { print!(" |"); }
            print!(" {:4.1}% |", c.acc_fixed);
        }
        println!();
        print!("  Halt-2       |");
        for (ci, c) in cols_c.iter().enumerate() {
            if ci == 5 { print!(" |"); }
            print!(" {:4.1}% |", c.acc_h2);
        }
        println!();
        print!("  Wrong(Halt2) |");
        for (ci, c) in cols_c.iter().enumerate() {
            if ci == 5 { print!(" |"); }
            print!(" {:4.1}% |", c.wrong_h2);
        }
        println!();
        print!("  E[k] (Halt2) |");
        for (ci, c) in cols_c.iter().enumerate() {
            if ci == 5 { print!(" |"); }
            print!(" {:5.2} |", c.ek_h2);
        }
        println!("\n  arm_elapsed={:.1}s", ta.elapsed().as_secs_f64());
        std::io::stdout().flush().ok();

        let mut s2c_h2 = [0.0f64; 10];
        let mut s2c_wr = [0.0f64; 10];
        for ci in 0..10 {
            s2c_h2[ci] = cols_c[ci].acc_h2;
            s2c_wr[ci] = cols_c[ci].wrong_h2;
        }
        agg[ai].push(SeedRec {
            s1: last_s1,
            rel: cols_c[3].rel_step_last,
            s2a_au: auroc_all,
            s2b_au: auroc_b,
            s2b_h5: h5_b,
            s2c_h2,
            s2c_wr,
        });

        if seed == seeds[0] {
            if let (Some(sess), Some(mdl)) = (kept_session.as_mut(), kept_model.as_ref()) {
                let tok_pv = mdl.tokenizer();
                print!("  [Peel-Filter ({name}) -> Native Mini lm_head (ZERO sampling!)]");
                for &(lbl, sp_k) in &eval_splits[0..5] {
                    let idxs: Vec<usize> = samples.iter().enumerate().filter(|(_, s)| s.split == sp_k).map(|(i, _)| i).collect();
                    let (mut ok, mut tot, mut lines_in, mut lines_out) = (0usize, 0usize, 0usize, 0usize);
                    for chunk in idxs.chunks(16) {
                        let bsz_c = chunk.len();
                        let t_max = chunk.iter().map(|&si| samples[si].lp).max().unwrap_or(1).div_ceil(16) * 16;
                        let t_max = t_max.min(LP_MAX);
                        let mut x = vec![0.0f32; bsz_c * t_max * HIDDEN];
                        let mut mask = vec![0.0f32; bsz_c * t_max];
                        let mut pos = if rope != RopeKind::None { vec![0.0f32; bsz_c * t_max] } else { Vec::new() };
                        for (bi, &si) in chunk.iter().enumerate() {
                            let s = &samples[si];
                            let lp = s.lp.min(t_max);
                            let sb = si * LP_MAX * HIDDEN;
                            let db = bi * t_max * HIDDEN;
                            for j in 0..lp * HIDDEN { x[db + j] = bf16::from_bits(feats_bf16[sb + j]).to_f32(); }
                            for t in 0..lp {
                                mask[bi * t_max + t] = 1.0;
                                match rope {
                                    RopeKind::FactScoped => pos[bi * t_max + t] = s.fact_pos[t],
                                    RopeKind::Standard1D => pos[bi * t_max + t] = t as f32,
                                    RopeKind::None => {}
                                }
                            }
                        }
                        let xt = Tensor::<Inner, 3>::from_data(TensorData::new(x, [bsz_c, t_max, HIDDEN]), &dev);
                        let mt = Tensor::<Inner, 2>::from_data(TensorData::new(mask, [bsz_c, t_max]), &dev);
                        let pt = (rope != RopeKind::None)
                            .then(|| Tensor::<Inner, 2>::from_data(TensorData::new(pos, [bsz_c, t_max]), &dev));
                        let outs = inner_b.forward_all_passes(xt, mt, pt.as_ref(), max_eval_k);
                        let av = outs[max_eval_k - 1].aux_logits.clone().into_data().to_vec::<f32>().unwrap();
                        for (bi, &si) in chunk.iter().enumerate() {
                            let full_txt = &specs[si].bp.text;
                            let mut peeled = String::from("Facts:\n");
                            for &(ti, bs, be) in &samples[si].all_lines {
                                lines_in += 1;
                                let line_str = &full_txt[bs..be];
                                let off = (bi * t_max + ti) * n_aux_classes;
                                let mut cls = 0usize;
                                for c in 1..n_aux_classes { if av[off + c] > av[off + cls] { cls = c; } }
                                if cls == (PEEL_ROOT_LIVE as usize) || line_str.starts_with("- Rule:") {
                                    peeled.push_str(line_str);
                                    lines_out += 1;
                                }
                            }
                            peeled.push_str(&full_txt[specs[si].bp.question_byte_start..]);
                            let enc = tok_pv.encode(peeled.as_str(), true).map_err(|e| anyhow::anyhow!("{e}"))?;
                            sess.reset();
                            let (lg, _) = sess.append_tapped(enc.get_ids(), Rows::Last, &tap_points, false)?;
                            let last_lg = lg.last();
                            let max_l = last_lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let mut py = 0.0f64;
                            let mut pn = 0.0f64;
                            for &yid in &yes_ids { py += ((last_lg[yid] - max_l) as f64).exp(); }
                            for &nid in &no_ids { pn += ((last_lg[nid] - max_l) as f64).exp(); }
                            let pred = usize::from(py >= pn);
                            if pred == samples[si].truth { ok += 1; }
                            tot += 1;
                        }
                    }
                    print!(
                        " {lbl}={:.1}%({:.1}->{:.1}L)",
                        100.0 * ok as f64 / tot.max(1) as f64,
                        lines_in as f64 / tot.max(1) as f64,
                        lines_out as f64 / tot.max(1) as f64
                    );
                }
                println!();
                std::io::stdout().flush().ok();
            }
        }
        if ai == 2 && seed == seeds[0] {
            if let Some(ref spath) = save_pile {
                let tensors = inner_b.export_tensors("cog_latch");
                let key = SigningKey::from_bytes(&[0x50u8; 32]);
                let root_id = persist_bf16_tensors_to_pile(
                    &tensors,
                    spath,
                    &key,
                    "mini-cogcore-softlatch-bf16",
                    "mini-cogcore-softlatch-bf16",
                )?;
                println!("  SAVED_SOFTLATCH_PILE path={} tensors={} root={root_id:x}", spath.display(), tensors.len());
            }
        }
        }
    }

    if seeds.len() > 1 && dual_s2 {
        let ms = |xs: &[f64]| -> (f64, f64) {
            let m = xs.iter().sum::<f64>() / xs.len().max(1) as f64;
            let v = xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / xs.len().max(1) as f64;
            (m, v.sqrt())
        };
        println!("\n============================================================================================");
        println!("  DUAL-S2 MULTI-SEED AGGREGATE (n_seeds={}, tap_pass={tap_pass})", seeds.len());
        println!("============================================================================================");
        for (ai, &(name, _, _, _)) in arms.iter().enumerate() {
            println!("  {name}");
            println!("    Head                       | AUROC        | H@5%        | WrDet | ID_1H | ID_Ch | ID_Rl | OOD68 | ODmCl || ID_Cf | ID_Ms | OD_Cy | ODmAm | OD_Pr");
            for (mi, &(hname, _)) in DUAL_MODES.iter().enumerate() {
                let rs = &dual_agg[ai][mi];
                let (m_au, s_au) = ms(&rs.iter().map(|r| r.auroc).collect::<Vec<_>>());
                let (m_h5, s_h5) = ms(&rs.iter().map(|r| r.h5).collect::<Vec<_>>());
                let (m_wd, _) = ms(&rs.iter().map(|r| r.wrong_det).collect::<Vec<_>>());
                print!("    {hname} | {m_au:.4}±{s_au:.4} | {:4.1}±{:4.1}% | {:4.1}% |", m_h5, s_h5, m_wd);
                for ci in 0..10 {
                    let (mc, _) = ms(&rs.iter().map(|r| r.cols[ci]).collect::<Vec<_>>());
                    if ci == 5 { print!(" |"); }
                    print!(" {:4.1}% |", mc);
                }
                println!();
            }
        }
    } else if seeds.len() > 1 {
        let ms = |xs: &[f64]| -> (f64, f64) {
            let m = xs.iter().sum::<f64>() / xs.len() as f64;
            let v = xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64;
            (m, v.sqrt())
        };
        println!("\n============================================================================================");
        println!("  MULTI-SEED AGGREGATE (n_seeds={}, tap_pass={tap_pass})", seeds.len());
        println!("============================================================================================");
        for (ai, &(name, _, _, _)) in arms.iter().enumerate() {
            let rs = &agg[ai];
            let (m_1h, s_1h) = ms(&rs.iter().map(|r| r.s1[0]).collect::<Vec<_>>());
            let (m_ch, s_ch) = ms(&rs.iter().map(|r| r.s1[1]).collect::<Vec<_>>());
            let (m_rl, s_rl) = ms(&rs.iter().map(|r| r.s1[2]).collect::<Vec<_>>());
            let (m_o6, s_o6) = ms(&rs.iter().map(|r| r.s1[3]).collect::<Vec<_>>());
            let (m_dm, s_dm) = ms(&rs.iter().map(|r| r.s1[4]).collect::<Vec<_>>());
            let (m_rel, _) = ms(&rs.iter().map(|r| r.rel).collect::<Vec<_>>());
            let (m_a, s_a) = ms(&rs.iter().map(|r| r.s2a_au).collect::<Vec<_>>());
            let (m_b, s_b) = ms(&rs.iter().map(|r| r.s2b_au).collect::<Vec<_>>());
            let (m_h5, s_h5) = ms(&rs.iter().map(|r| r.s2b_h5).collect::<Vec<_>>());
            println!("  {name}");
            println!("    S1: ID_1H={m_1h:.1}±{s_1h:.1}% | ID_Ch={m_ch:.1}±{s_ch:.1}% | ID_Rl={m_rl:.1}±{s_rl:.1}% | OOD6..8={m_o6:.1}±{s_o6:.1}% | ODmCl={m_dm:.1}±{s_dm:.1}% | rel={m_rel:.4}");
            println!("    S2: S2A_AUROC={m_a:.4}±{s_a:.4} | S2B_AUROC={m_b:.4}±{s_b:.4} | S2B_Hold@5%FA={m_h5:.1}±{s_h5:.1}%");
            print!("    S2C_Halt2: ");
            for (ci, &(lbl, _)) in eval_splits.iter().enumerate() {
                let (mc, sc) = ms(&rs.iter().map(|r| r.s2c_h2[ci]).collect::<Vec<_>>());
                print!("{lbl}={mc:.1}±{sc:.1}% ");
            }
            println!();
            print!("    S2C_Wrong: ");
            for (ci, &(lbl, _)) in eval_splits.iter().enumerate() {
                let (mw, _) = ms(&rs.iter().map(|r| r.s2c_wr[ci]).collect::<Vec<_>>());
                print!("{lbl}={mw:.1}% ");
            }
            println!();
        }
    }

    println!("\nMINI_COGCORE_SOFTLATCH_OK elapsed={:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}
