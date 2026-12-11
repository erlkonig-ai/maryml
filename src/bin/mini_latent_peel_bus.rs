//! Single-Pass Latent Cross-Pass Bus Gating (`52ec2309` x `c80f2980`).
//!
//! Tests whether our `699K` `Pass 0` `SoftLatchCore` (`Files 6e192824`, BF16 pile)
//! can modulate frozen 1.4B Inkling 2 Mini's `Pass 1 -> Pass 2` cross-pass
//! message bus (`P1:L17`, `P1:L11+L17`, and `Pass 2` `pre_h`/`pre_blocks`)
//! per token inside ONE single 48-visit forward pass — ZERO answer-bit leakage,
//! ZERO text deletion, ZERO second prefill, ZERO sampling (zero disposable minds),
//! ZERO retraining of Mini's 1.4B weights.
//!
//! Compares on identical balanced `50/50` Yes/No `supersedes` + `AND/OR` splits
//! (`ID_1H`, `ID_Ch 2..6h`, `ID_Rl`, `OOD L=7..10`, `ODmCl 4 unseen OOD domains`):
//!   - Arm 0: Unsteered Frozen Native Mini `lm_head` (`48v`)
//!   - Arm 1: 1D Last-Token Linear Steering `v_peel[P1:L17]` (vs `v_rand`)
//!   - Arm 2: Oracle Structural Peel Latent Bus Gate (`4` `BusGateMode`s x `gamma`)
//!   - Arm 3: Matched-Count Random-Line Attenuation Control
//!   - Arm 4: LIVE `Pass 0 SoftLatchCore` -> Single-Pass Latent Bus Gate -> Native Mini `lm_head`
//!   - Arm 5: 2x-Prefill Text-Pruning (`--peel-verify`) Reference

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::TensorData;
use mary::models::inkling::seam::Bk as Inner;
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::schedule::CacheId;
use mary::models::inkling2_loop::session::{BusGateMode, MiniModel, MiniSession, Rows, SteerSpec};
use mary::models::smolvla::soft_latch::{SoftLatchConfig, SoftLatchCore};
use mary::nn::weight_loader::WeightLoader;
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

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
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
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

const DOM_OOD_FOUR: [Domain; 4] = [
    Domain {
        prefix: "MOD",
        group_prefix: "TST",
        pos: "PASSED",
        neg: "FAILED",
        q_single: "currently PASSED",
        rule_and: "certifies only if BOTH",
        rule_or: "certifies if EITHER",
        q_rule: "certify",
    },
    Domain {
        prefix: "VLV",
        group_prefix: "PRG",
        pos: "SEALED",
        neg: "VENTED",
        q_single: "is currently SEALED",
        rule_and: "pressurizes only if BOTH",
        rule_or: "pressurizes if EITHER",
        q_rule: "pressurize",
    },
    Domain {
        prefix: "BAT",
        group_prefix: "PWR",
        pos: "CHARGED",
        neg: "DRAINED",
        q_single: "is currently CHARGED",
        rule_and: "boots only if BOTH",
        rule_or: "boots if EITHER",
        q_rule: "boot",
    },
    Domain {
        prefix: "NOD",
        group_prefix: "QRM",
        pos: "TRUSTED",
        neg: "BLOCKED",
        q_single: "is currently TRUSTED",
        rule_and: "syncs only if BOTH",
        rule_or: "syncs if EITHER",
        q_rule: "sync",
    },
];

const AUTHORS: [&str; 6] = ["Alice", "Bob", "Carol", "Dave", "Erin", "Frank"];

fn val_str(d: &Domain, v: bool) -> &'static str {
    if v { d.pos } else { d.neg }
}

fn unique_entities(rng: &mut Rng, prefix: &str, n: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let e = format!("{prefix}-{:03}", 100 + rng.range(900));
        if !out.contains(&e) {
            out.push(e);
        }
    }
    out
}

fn unique_rec_ids(rng: &mut Rng, n: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let r = format!("r{:03x}", 0x100 + rng.range(0xef0));
        if !out.contains(&r) {
            out.push(r);
        }
    }
    out
}

struct FactLine {
    text: String,
    peel_label: i32,
    is_rule: bool,
}

struct BuiltPrompt {
    text: String,
    line_spans: Vec<(usize, usize, i32, bool)>, // (byte_s, byte_e, peel_label, is_rule)
    question_byte_start: usize,
}

fn compute_peel_labels(n: usize, sup: &[Option<usize>]) -> Vec<i32> {
    let mut st = vec![PEEL_UNSET; n];
    loop {
        let prev = st.clone();
        for u in 0..n {
            if prev[u] != PEEL_UNSET { continue; }
            let out_unsettled = sup[u].is_some_and(|t| prev[t] == PEEL_UNSET);
            let mut in_unsettled = false;
            let mut any_in = false;
            for w in 0..n {
                if sup[w] == Some(u) {
                    any_in = true;
                    if prev[w] == PEEL_UNSET { in_unsettled = true; }
                }
            }
            if !in_unsettled {
                st[u] = if any_in { PEEL_ROOT_SUPP } else { PEEL_ROOT_LIVE };
            } else if !out_unsettled {
                st[u] = PEEL_SINK_SUPP;
            }
        }
        if st == prev { break; }
    }
    st
}

fn build_prompt(mut lines: Vec<FactLine>, question: &str, rng: &mut Rng) -> BuiltPrompt {
    rng.shuffle(&mut lines);
    let mut text = String::from("Facts:\n");
    let mut line_spans = Vec::with_capacity(lines.len());
    for fl in lines {
        let s = text.len();
        text.push_str("- ");
        text.push_str(&fl.text);
        text.push('\n');
        let e = text.len();
        line_spans.push((s, e, fl.peel_label, fl.is_rule));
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
            peel_label: if i == 0 { PEEL_ROOT_LIVE } else { PEEL_LIVE_OTHER },
            is_rule: false,
        });
    }
    build_prompt(
        lines,
        &format!("Does the log establish that {} {}?", ents[0], d.q_single),
        rng,
    )
}

fn gen_clean_chain_balanced(rng: &mut Rng, d: &Domain, len: usize, truth: bool) -> BuiltPrompt {
    let ents = unique_entities(rng, d.prefix, 4);
    let rids = unique_rec_ids(rng, len + 4);
    let mut raw_texts = Vec::with_capacity(len + 4);
    let mut sup: Vec<Option<usize>> = Vec::with_capacity(len + 4);
    let mut is_query_ent = Vec::with_capacity(len + 4);
    let mut n_pos = 0isize;
    let mut n_neg = 0isize;
    for k in 0..len {
        let v = if k == len - 1 {
            truth
        } else if k == len - 2 {
            !truth
        } else {
            rng.range(2) == 1
        };
        if v { n_pos += 1; } else { n_neg += 1; }
        let txt = if k == 0 {
            format!("{} ({}): {} is {}.", rids[k], AUTHORS[rng.range(AUTHORS.len())], ents[0], val_str(d, v))
        } else {
            format!(
                "{} ({}, supersedes {}): {} is {}.",
                rids[k], AUTHORS[rng.range(AUTHORS.len())], rids[k - 1], ents[0], val_str(d, v)
            )
        };
        raw_texts.push(txt);
        sup.push(if k == 0 { None } else { Some(k - 1) });
        is_query_ent.push(true);
    }
    for j in 0..3 {
        let v = if n_pos > n_neg { false } else if n_neg > n_pos { true } else { j % 2 == 0 };
        if v { n_pos += 1; } else { n_neg += 1; }
        let idx = len + j;
        raw_texts.push(format!(
            "{} ({}): {} is {}.",
            rids[idx], AUTHORS[rng.range(AUTHORS.len())], ents[1 + j], val_str(d, v)
        ));
        sup.push(None);
        is_query_ent.push(false);
    }
    let mut peel = compute_peel_labels(raw_texts.len(), &sup);
    for i in 0..peel.len() {
        if peel[i] == PEEL_ROOT_LIVE && !is_query_ent[i] {
            peel[i] = PEEL_LIVE_OTHER;
        }
    }
    let lines = raw_texts
        .into_iter()
        .zip(peel)
        .map(|(text, peel_label)| FactLine { text, peel_label, is_rule: false })
        .collect();
    build_prompt(
        lines,
        &format!("Does the log establish that {} {}?", ents[0], d.q_single),
        rng,
    )
}

fn gen_clean_rule_balanced(rng: &mut Rng, d: &Domain, is_and: bool, truth: bool) -> BuiltPrompt {
    let ents = unique_entities(rng, d.prefix, 4);
    let grp = format!("{}-{:02}", d.group_prefix, 10 + rng.range(90));
    let rids = unique_rec_ids(rng, 10);
    let (a, b) = match (is_and, truth) {
        (true, true) => (true, true),
        (true, false) => match rng.range(3) {
            0 => (true, false),
            1 => (false, true),
            _ => (false, false),
        },
        (false, false) => (false, false),
        (false, true) => match rng.range(3) {
            0 => (true, false),
            1 => (false, true),
            _ => (true, true),
        },
    };
    let mut raw_texts = Vec::new();
    let mut sup: Vec<Option<usize>> = Vec::new();
    let mut is_query_ent = Vec::new();
    let mut n_pos = 0isize;
    let mut n_neg = 0isize;
    let mut rid_i = 0usize;
    for (ei, &final_v) in [a, b].iter().enumerate() {
        let len = 2 + rng.range(2); // 2 or 3
        let base = raw_texts.len();
        for k in 0..len {
            let v = if k == len - 1 { final_v } else { !final_v };
            if v { n_pos += 1; } else { n_neg += 1; }
            let r = &rids[rid_i];
            let txt = if k == 0 {
                format!("{r} ({}): {} is {}.", AUTHORS[rng.range(AUTHORS.len())], ents[ei], val_str(d, v))
            } else {
                format!(
                    "{r} ({}, supersedes {}): {} is {}.",
                    AUTHORS[rng.range(AUTHORS.len())], rids[rid_i - 1], ents[ei], val_str(d, v)
                )
            };
            raw_texts.push(txt);
            sup.push(if k == 0 { None } else { Some(base + k - 1) });
            is_query_ent.push(true);
            rid_i += 1;
        }
    }
    for j in 0..2 {
        let v = if n_pos > n_neg { false } else if n_neg > n_pos { true } else { j % 2 == 0 };
        if v { n_pos += 1; } else { n_neg += 1; }
        raw_texts.push(format!(
            "{} ({}): {} is {}.",
            rids[rid_i], AUTHORS[rng.range(AUTHORS.len())], ents[2 + j], val_str(d, v)
        ));
        sup.push(None);
        is_query_ent.push(false);
        rid_i += 1;
    }
    let mut peel = compute_peel_labels(raw_texts.len(), &sup);
    for i in 0..peel.len() {
        if peel[i] == PEEL_ROOT_LIVE && !is_query_ent[i] {
            peel[i] = PEEL_LIVE_OTHER;
        }
    }
    let mut lines: Vec<FactLine> = raw_texts
        .into_iter()
        .zip(peel)
        .map(|(text, peel_label)| FactLine { text, peel_label, is_rule: false })
        .collect();
    let rule_txt = if is_and {
        format!("Rule: {grp} {} {} and {} are {}.", d.rule_and, ents[0], ents[1], d.pos)
    } else {
        format!("Rule: {grp} {} {} or {} is {}.", d.rule_or, ents[0], ents[1], d.pos)
    };
    lines.push(FactLine { text: rule_txt, peel_label: -1, is_rule: true });
    build_prompt(
        lines,
        &format!("Does the log establish that {grp} can {}?", d.q_rule),
        rng,
    )
}

struct EvalItem {
    split: usize, // 0=ID_1H, 1=ID_Ch, 2=ID_Rl, 3=OOD710, 4=ODmCl
    truth: bool,
    bp: BuiltPrompt,
    ids: Vec<u32>,
    /// Per line: `(tok_start, tok_end_excl, last_tok_idx, peel_label, is_rule, byte_s, byte_e)`
    lines_tok: Vec<(usize, usize, usize, i32, bool, usize, usize)>,
}

fn tokenize_item(
    tok: &tokenizers::Tokenizer,
    split: usize,
    truth: bool,
    bp: BuiltPrompt,
) -> Result<EvalItem> {
    let enc = tok
        .encode(bp.text.as_str(), true)
        .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
    let ids = enc.get_ids().to_vec();
    let offsets = enc.get_offsets();
    let mut lines_tok = Vec::with_capacity(bp.line_spans.len());
    for &(bs, be, pl, is_rule) in &bp.line_spans {
        let mut t_first: Option<usize> = None;
        let mut t_last: Option<usize> = None;
        for (ti, &(os, oe)) in offsets.iter().enumerate() {
            if oe > os && os >= bs && oe <= be {
                if t_first.is_none() { t_first = Some(ti); }
                t_last = Some(ti);
            }
        }
        if let (Some(tf), Some(tl)) = (t_first, t_last) {
            lines_tok.push((tf, tl + 1, tl, pl, is_rule, bs, be));
        }
    }
    Ok(EvalItem { split, truth, bp, ids, lines_tok })
}

fn collect_yes_no_ids(model: &MiniModel) -> Result<(Vec<usize>, Vec<usize>)> {
    let tok = model.tokenizer();
    let mut yes_ids = Vec::new();
    let mut no_ids = Vec::new();
    for s in ["Yes", " Yes", "yes", " yes", "YES", " YES"] {
        if let Ok(enc) = tok.encode(s, false) && enc.get_ids().len() == 1 {
            let id = enc.get_ids()[0] as usize;
            if !yes_ids.contains(&id) { yes_ids.push(id); }
        }
    }
    for s in ["No", " No", "no", " no", "NO", " NO"] {
        if let Ok(enc) = tok.encode(s, false) && enc.get_ids().len() == 1 {
            let id = enc.get_ids()[0] as usize;
            if !no_ids.contains(&id) { no_ids.push(id); }
        }
    }
    ensure!(!yes_ids.is_empty() && !no_ids.is_empty());
    Ok((yes_ids, no_ids))
}

fn yes_no_margin(logits: &[f32], yes_ids: &[usize], no_ids: &[usize]) -> f64 {
    let lse = |ids: &[usize]| -> f64 {
        let m = ids.iter().map(|&i| logits[i] as f64).fold(f64::NEG_INFINITY, f64::max);
        m + ids.iter().map(|&i| ((logits[i] as f64) - m).exp()).sum::<f64>().ln()
    };
    lse(yes_ids) - lse(no_ids)
}

fn normalize_f64(v: &[f64]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    v.iter().map(|x| (x / n) as f32).collect()
}

fn norm_f32(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

fn main() -> Result<()> {
    let t_all = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(arg(&args, "--pile").context("--pile required")?);
    let softlatch_pile = PathBuf::from(arg(&args, "--softlatch-pile").context("--softlatch-pile required")?);
    let col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let n_per_split: usize = arg(&args, "--n-per-split").and_then(|s| s.parse().ok()).unwrap_or(60);

    println!("=== SINGLE-PASS LATENT CROSS-PASS BUS GATING (52ec2309 x c80f2980, ZERO SAMPLING / ZERO ANSWER-BIT LEAKAGE) ===");
    println!("  softlatch_pile={} | n_per_split={n_per_split}", softlatch_pile.display());
    std::io::stdout().flush().ok();

    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    ensure!(model.config().hidden_size == HIDDEN);
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let (yes_ids, no_ids) = collect_yes_no_ids(&model)?;
    println!("  Mini bound in {:.2}s | yes_ids={:?} no_ids={:?}", t_open.elapsed().as_secs_f64(), yes_ids, no_ids);

    // Load our persisted 699K Pass-0 18-domain 5-class SoftLatchCore BF16 pile (Files 6e192824)
    let dev = CudaDevice::default();
    let mut sl_cfg = SoftLatchConfig::inkling2_mini_default();
    sl_cfg.n_layers = 3;
    sl_cfg.k_lat = 16;
    sl_cfg.n_aux_classes = 5;
    let loader = WeightLoader::from_pile(&softlatch_pile)
        .with_context(|| format!("load softlatch pile {}", softlatch_pile.display()))?;
    let soft_latch = SoftLatchCore::<Inner>::load(&loader, "cog_latch", sl_cfg, &dev);
    println!("  SoftLatchCore loaded cleanly from {} (3L, k_lat=16, n_aux=5)", softlatch_pile.display());

    // Build 5 balanced evaluation splits + 120-item train split for 1D v_peel extraction
    let tok = model.tokenizer();
    let mut rng = Rng::new(0xB05_6A7E_2026);
    let mut train_items: Vec<EvalItem> = Vec::with_capacity(120);
    for i in 0..120 {
        let truth = i % 2 == 0;
        let bp = if i < 80 {
            let len = 2 + (i / 2) % 5; // L=2..6
            gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, truth)
        } else {
            let is_and = ((i - 80) / 2) % 2 == 0;
            gen_clean_rule_balanced(&mut rng, &DOM_BILLING, is_and, truth)
        };
        train_items.push(tokenize_item(tok, 99, truth, bp)?);
    }

    let split_names = ["ID_1H ", "ID_Ch ", "ID_Rl ", "OOD710", "ODmCl "];
    let mut eval_items: Vec<EvalItem> = Vec::with_capacity(5 * n_per_split);
    for i in 0..n_per_split {
        let t = i % 2 == 0;
        eval_items.push(tokenize_item(tok, 0, t, gen_clean_1hop_balanced(&mut rng, &DOM_BILLING, t))?);
    }
    for i in 0..n_per_split {
        let t = i % 2 == 0;
        let len = 2 + (i / 2) % 5; // 2..6
        eval_items.push(tokenize_item(tok, 1, t, gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, t))?);
    }
    for i in 0..n_per_split {
        let t = i % 2 == 0;
        let is_and = (i / 2) % 2 == 0;
        eval_items.push(tokenize_item(tok, 2, t, gen_clean_rule_balanced(&mut rng, &DOM_BILLING, is_and, t))?);
    }
    for i in 0..n_per_split {
        let t = i % 2 == 0;
        let len = 7 + (i / 2) % 4; // 7..10
        eval_items.push(tokenize_item(tok, 3, t, gen_clean_chain_balanced(&mut rng, &DOM_BILLING, len, t))?);
    }
    for i in 0..n_per_split {
        let t = i % 2 == 0;
        let d = &DOM_OOD_FOUR[(i / 2) % 4];
        let bp = if (i / 8) % 2 == 0 {
            let len = 2 + (i / 2) % 5;
            gen_clean_chain_balanced(&mut rng, d, len, t)
        } else {
            let is_and = (i / 2) % 2 == 0;
            gen_clean_rule_balanced(&mut rng, d, is_and, t)
        };
        eval_items.push(tokenize_item(tok, 4, t, bp)?);
    }

    // CHECK 0: bit-exact parity of probe_pass0_gated_bus(None) vs MiniSession::append
    {
        let ids0 = &eval_items[0].ids;
        session.reset();
        let lg_ref = session.append(ids0, Rows::Last)?;
        let lg_gate = session.probe_pass0_gated_bus(ids0, BusGateMode::None, None, |_| vec![1.0; ids0.len()])?;
        let diff = lg_ref.last().iter().zip(lg_gate.last().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("  CHECK 0 (plumbing parity): max_abs_diff(bus_gate_None vs append) = {:.6e}", diff);
        ensure!(diff < 1e-4);
    }

    // Helper: run one arm across all 5 splits and print a crisp row
    let run_arm = |label: &str, mode: BusGateMode, steer: Option<&SteerSpec>, mut make_scales: Box<dyn FnMut(&EvalItem, &Tensor<Inner, 2>) -> Vec<f32>>| -> Result<[f64; 5]> {
        let ta = Instant::now();
        let mut ok = [0usize; 5];
        let mut tot = [0usize; 5];
        let mut msum = [0.0f64; 5];
        for item in &eval_items {
            let lg = session.probe_pass0_gated_bus(&item.ids, mode, steer, |h0| make_scales(item, h0))?;
            let m = yes_no_margin(lg.last(), &yes_ids, &no_ids);
            let sm = if item.truth { m } else { -m };
            if sm > 0.0 { ok[item.split] += 1; }
            tot[item.split] += 1;
            msum[item.split] += sm;
        }
        let mut accs = [0.0f64; 5];
        print!("  {:<40} |", label);
        for s in 0..5 {
            accs[s] = 100.0 * ok[s] as f64 / tot[s].max(1) as f64;
            print!(" {:5.1}%({:+.2}) |", accs[s], msum[s] / tot[s].max(1) as f64);
        }
        println!(" ({:.1}s)", ta.elapsed().as_secs_f64());
        std::io::stdout().flush().ok();
        Ok(accs)
    };

    println!("\n  {:<40} | {:^13} | {:^13} | {:^13} | {:^13} | {:^13} |", "Arm (Frozen Native Mini lm_head)", split_names[0], split_names[1], split_names[2], split_names[3], split_names[4]);

    // ARM 0: Unsteered Frozen Native Mini lm_head
    run_arm("Arm 0: Unsteered Native Mini (48v)", BusGateMode::None, None, Box::new(|it, _| vec![1.0; it.ids.len()]))?;

    // ARM 1: 1D Last-Token Linear Steering v_peel[P1:L17] (extracted from 120 Billing train items)
    {
        let tap_p1 = [CacheId { layer: 17, pass: 1 }];
        let mut mu_ok = vec![0.0f64; HIDDEN];
        let mut mu_bad = vec![0.0f64; HIDDEN];
        let (mut nok, mut nbad) = (0usize, 0usize);
        let mut rms = 0.0f64;
        for it in &train_items {
            let (ts, lg) = session.probe_visit_taps_and_steer(&it.ids, &tap_p1, None)?;
            let m = yes_no_margin(lg.last(), &yes_ids, &no_ids);
            let sm = if it.truth { m } else { -m };
            rms += norm_f32(&ts[0]);
            if sm > 0.0 {
                nok += 1;
                for j in 0..HIDDEN { mu_ok[j] += ts[0][j] as f64; }
            } else {
                nbad += 1;
                for j in 0..HIDDEN { mu_bad[j] += ts[0][j] as f64; }
            }
        }
        rms /= train_items.len() as f64;
        let diff: Vec<f64> = (0..HIDDEN).map(|j| mu_ok[j] / nok.max(1) as f64 - mu_bad[j] / nbad.max(1) as f64).collect();
        let v_peel = normalize_f64(&diff);
        let mut rv: Vec<f64> = (0..HIDDEN).map(|_| rng.next_normal()).collect();
        let d1: f64 = rv.iter().zip(v_peel.iter()).map(|(a, &b)| a * b as f64).sum();
        for j in 0..HIDDEN { rv[j] -= d1 * v_peel[j] as f64; }
        let v_rand = normalize_f64(&rv);
        println!("  [Arm 1 train split: correct={nok}, wrong={nbad}, ||h_P1||={rms:.2}]");

        for &alpha in &[0.35f64, 0.55f64] {
            let sc = (alpha * rms) as f32;
            let sp = SteerSpec { target: CacheId { layer: 17, pass: 1 }, delta: v_peel.iter().map(|&v| v * sc).collect(), last_token_only: true };
            run_arm(&format!("Arm 1: 1D v_peel @ P1:L17 (α={alpha:+.2})"), BusGateMode::None, Some(&sp), Box::new(|it, _| vec![1.0; it.ids.len()]))?;
        }
        let sc_r = (0.35 * rms) as f32;
        let sp_r = SteerSpec { target: CacheId { layer: 17, pass: 1 }, delta: v_rand.iter().map(|&v| v * sc_r).collect(), last_token_only: true };
        run_arm("Arm 1-ctrl: 1D v_rand @ P1:L17 (+0.35)", BusGateMode::None, Some(&sp_r), Box::new(|it, _| vec![1.0; it.ids.len()]))?;
    }

    // ARM 2: Oracle Structural Peel Latent Bus Gate (ZERO answer bits — ONLY LIVE_RELEVANT vs SUPP/IRRELEVANT!)
    let oracle_scales = |it: &EvalItem, gamma: f32| -> Vec<f32> {
        let mut sc = vec![1.0f32; it.ids.len()];
        for &(ts, te, _, pl, is_rule, _, _) in &it.lines_tok {
            if !is_rule && pl != PEEL_ROOT_LIVE {
                for t in ts..te { sc[t] = gamma; }
            }
        }
        sc
    };
    for &(label, mode, gamma) in &[
        ("Arm 2a: Oracle Pass1BusL17 (γ=0.0)", BusGateMode::Pass1BusL17, 0.0f32),
        ("Arm 2b: Oracle Pass1BusBoth (γ=0.0)", BusGateMode::Pass1BusBoth, 0.0f32),
        ("Arm 2c: Oracle Pass2PreOnly (γ=0.0)", BusGateMode::Pass2PreOnly, 0.0f32),
        ("Arm 2d: Oracle P1Bus+P2Pre (γ=0.0)", BusGateMode::Pass1BusAndPass2Pre, 0.0f32),
        ("Arm 2e: Oracle P1Bus+P2Pre (γ=0.2)", BusGateMode::Pass1BusAndPass2Pre, 0.2f32),
    ] {
        run_arm(label, mode, None, Box::new(move |it, _| oracle_scales(it, gamma)))?;
    }

    // ARM 3: Matched-Count Random-Line Attenuation Control on Pass1BusAndPass2Pre (γ=0.0)
    {
        let mut r_ctrl = Rng::new(0x3A3D_C7A1);
        run_arm(
            "Arm 3: Random-Line Ctrl P1Bus+P2Pre",
            BusGateMode::Pass1BusAndPass2Pre,
            None,
            Box::new(move |it, _| {
                let mut sc = vec![1.0f32; it.ids.len()];
                let non_rule: Vec<usize> = it
                    .lines_tok
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| !l.4)
                    .map(|(idx, _)| idx)
                    .collect();
                let n_drop = it
                    .lines_tok
                    .iter()
                    .filter(|l| !l.4 && l.3 != PEEL_ROOT_LIVE)
                    .count();
                let mut perm = non_rule;
                r_ctrl.shuffle(&mut perm);
                for &li in perm.iter().take(n_drop) {
                    let (ts, te, _, _, _, _, _) = it.lines_tok[li];
                    for t in ts..te { sc[t] = 0.0; }
                }
                sc
            }),
        )?;
    }

    // ARM 4: LIVE END-TO-END Pass 0 SoftLatchCore (Files 6e192824) -> Single-Pass Latent Bus Gate -> Native Mini lm_head!
    // Also measure SoftLatchCore's own aux line-peeling accuracy & query_head accuracy on these exact prompts.
    let mut sl_peel_ok = [0usize; 5];
    let mut sl_peel_tot = [0usize; 5];
    let mut sl_q_ok = [0usize; 5];
    let mut sl_q_tot = [0usize; 5];
    let mut sl_lines_in = [0usize; 5];
    let mut sl_lines_keep = [0usize; 5];
    let mut sl_keep_masks: Vec<Vec<bool>> = Vec::with_capacity(eval_items.len());
    let mut sl_time_s = 0.0f64;

    let mut run_live_softlatch_arm = |label: &str, mode: BusGateMode, gamma: f32, record_stats: bool| -> Result<()> {
        let ta = Instant::now();
        let mut ok = [0usize; 5];
        let mut tot = [0usize; 5];
        let mut msum = [0.0f64; 5];
        for item in &eval_items {
            let lg = session.probe_pass0_gated_bus(&item.ids, mode, None, |h0| {
                let t_sl = Instant::now();
                let lp = item.ids.len();
                let xt = h0.clone().unsqueeze::<3>(); // [1, lp, 2304] on GPU, ZERO copy!
                let mt = Tensor::<Inner, 2>::ones([1, lp], &dev);
                let pos: Vec<f32> = (0..lp).map(|t| t as f32).collect();
                let pt = Tensor::<Inner, 2>::from_data(TensorData::new(pos, [1, lp]), &dev);
                let outs = soft_latch.forward_all_passes(xt, mt, Some(&pt), 12);
                let last_out = &outs[11];
                let av = last_out.aux_logits.clone().into_data().to_vec::<f32>().unwrap();
                if record_stats {
                    let qv = last_out.query_logits.clone().into_data().to_vec::<f32>().unwrap();
                    let q_off = (lp - 1) * 3;
                    let pred_y = qv[q_off + 1] >= qv[q_off];
                    if pred_y == item.truth { sl_q_ok[item.split] += 1; }
                    sl_q_tot[item.split] += 1;
                    sl_time_s += t_sl.elapsed().as_secs_f64();
                }
                let mut sc = vec![1.0f32; lp];
                let mut keep_vec = Vec::with_capacity(item.lines_tok.len());
                for &(ts, te, tl, true_pl, is_rule, _, _) in &item.lines_tok {
                    let off = tl * 5;
                    let mut cls = 0usize;
                    for c in 1..5 {
                        if av[off + c] > av[off + cls] { cls = c; }
                    }
                    let keep = is_rule || cls == (PEEL_ROOT_LIVE as usize);
                    keep_vec.push(keep);
                    if record_stats {
                        sl_lines_in[item.split] += 1;
                        if keep { sl_lines_keep[item.split] += 1; }
                        if !is_rule {
                            sl_peel_tot[item.split] += 1;
                            if (cls == PEEL_ROOT_LIVE as usize) == (true_pl == PEEL_ROOT_LIVE) {
                                sl_peel_ok[item.split] += 1;
                            }
                        }
                    }
                    if !keep {
                        for t in ts..te { sc[t] = gamma; }
                    }
                }
                if record_stats {
                    sl_keep_masks.push(keep_vec);
                }
                sc
            })?;
            let m = yes_no_margin(lg.last(), &yes_ids, &no_ids);
            let sm = if item.truth { m } else { -m };
            if sm > 0.0 { ok[item.split] += 1; }
            tot[item.split] += 1;
            msum[item.split] += sm;
        }
        print!("  {:<40} |", label);
        for s in 0..5 {
            let acc = 100.0 * ok[s] as f64 / tot[s].max(1) as f64;
            print!(" {:5.1}%({:+.2}) |", acc, msum[s] / tot[s].max(1) as f64);
        }
        println!(" ({:.1}s)", ta.elapsed().as_secs_f64());
        std::io::stdout().flush().ok();
        Ok(())
    };

    run_live_softlatch_arm("Arm 4a: LIVE SL -> P1Bus+P2Pre (γ=0.0)", BusGateMode::Pass1BusAndPass2Pre, 0.0, true)?;
    run_live_softlatch_arm("Arm 4b: LIVE SL -> Pass1BusBoth (γ=0.0)", BusGateMode::Pass1BusBoth, 0.0, false)?;

    // Print SoftLatchCore's own diagnostic accuracy & latency
    print!("  [LIVE SoftLatchCore self-check]          |");
    for s in 0..5 {
        let qa = 100.0 * sl_q_ok[s] as f64 / sl_q_tot[s].max(1) as f64;
        let pa = 100.0 * sl_peel_ok[s] as f64 / sl_peel_tot[s].max(1) as f64;
        print!(" Q{:4.1}/P{:4.1}% |", qa, pa);
    }
    println!(" (SL_avg={:.2}ms/prompt)", 1000.0 * sl_time_s / eval_items.len() as f64);

    // ARM 5: 2x-Prefill Text-Pruning Reference (exact same SoftLatchCore keep masks!)
    {
        let ta = Instant::now();
        let mut ok = [0usize; 5];
        let mut tot = [0usize; 5];
        let mut msum = [0.0f64; 5];
        for (item, keep_vec) in eval_items.iter().zip(sl_keep_masks.iter()) {
            let mut peeled = String::from("Facts:\n");
            for (line_info, &keep) in item.lines_tok.iter().zip(keep_vec.iter()) {
                if keep {
                    peeled.push_str(&item.bp.text[line_info.5..line_info.6]);
                }
            }
            peeled.push_str(&item.bp.text[item.bp.question_byte_start..]);
            let ids_p = tok.encode(peeled.as_str(), true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
            let lg = session.probe_pass0_gated_bus(&ids_p, BusGateMode::None, None, |_| vec![1.0; ids_p.len()])?;
            let m = yes_no_margin(lg.last(), &yes_ids, &no_ids);
            let sm = if item.truth { m } else { -m };
            if sm > 0.0 { ok[item.split] += 1; }
            tot[item.split] += 1;
            msum[item.split] += sm;
        }
        print!("  {:<40} |", "Arm 5: 2x-Prefill Text-Prune (ref)");
        for s in 0..5 {
            let acc = 100.0 * ok[s] as f64 / tot[s].max(1) as f64;
            print!(" {:5.1}%({:+.2}) |", acc, msum[s] / tot[s].max(1) as f64);
        }
        println!(" ({:.1}s)", ta.elapsed().as_secs_f64());
        print!("  [Lines kept: in -> out]                  |");
        for s in 0..5 {
            print!(
                "  {:4.1}->{:3.1}L  |",
                sl_lines_in[s] as f64 / tot[s].max(1) as f64,
                sl_lines_keep[s] as f64 / tot[s].max(1) as f64
            );
        }
        println!();
    }

    println!(
        "\nMINI_LATENT_PEEL_BUS_OK elapsed={:.1}s",
        t_all.elapsed().as_secs_f64()
    );
    Ok(())
}
