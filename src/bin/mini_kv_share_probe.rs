//! Goal `a1caaa64`: Zero-sampling empirical probe of GLM-5.4-style cross-loop KV sharing on
//! real frozen Inkling 2 Mini (`ED50262F`).
//!
//! Strictly non-sampling:
//! - Zero sampled or generated tokens (teacher-forced next-token NLL + single-pass forced-choice
//!   needle-in-haystack logit scoring only).
//! - Public repository Rust source code and book markdown only (never any resident's history).
//! - Measures:
//!   1. Exact per-layer cross-pass `K`/`V` cosine similarity & relative L2 drift (`p0/p1/p2` on
//!      `L11` and `L17`).
//!   2. Teacher-forced next-token NLL (1,024 scored tail tokens across 2,048-tok Rust code &
//!      2,048-tok technical prose) + Top-1 argmax agreement with full Baseline across 9 full and
//!      GLM-5.4 prefix-shared + fresh-window (`W=256`) policies.
//!   3. Long-range 3,072-token needle-in-haystack retrieval (12 single-token needles across
//!      early/mid/late depths: 4-way choice accuracy, unconstrained vocab Top-1 hit, and target NLL).

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::schedule::CacheId;
use mary::models::inkling2_loop::session::{MAX_LOGIT_ROWS, MiniModel, MiniSession, Rows};
use triblespace::prelude::Id;

#[derive(Clone, Debug)]
struct Policy {
    name: &'static str,
    kv_saved_pct: f64,
    /// Pairs `(dst_visit, donor_visit)` to share.
    pairs: Vec<(CacheId, CacheId)>,
    /// If `Some(w)`, share `pairs` only on the prefix `0..len-w`, then copy donor KV into `dst`
    /// and run the recent `w` tokens with fresh per-pass KV (exact GLM-5.4 hybrid!).
    fresh_window: Option<usize>,
}

fn c(layer: usize, pass: usize) -> CacheId {
    CacheId { layer, pass }
}

fn build_policies() -> Vec<Policy> {
    let p2_from_p1 = vec![(c(11, 2), c(11, 1)), (c(17, 2), c(17, 1))];
    let p1_from_p0 = vec![(c(11, 1), c(11, 0)), (c(17, 1), c(17, 0))];
    let p1p2_from_p0 = vec![
        (c(11, 1), c(11, 0)),
        (c(11, 2), c(11, 0)),
        (c(17, 1), c(17, 0)),
        (c(17, 2), c(17, 0)),
    ];
    vec![
        Policy {
            name: "Baseline (8/8 global KV)",
            kv_saved_pct: 0.0,
            pairs: vec![],
            fresh_window: None,
        },
        Policy {
            name: "Full_P2<-P1 (L11+L17)",
            kv_saved_pct: 25.0,
            pairs: p2_from_p1.clone(),
            fresh_window: None,
        },
        Policy {
            name: "Full_P1<-P0 (L11+L17)",
            kv_saved_pct: 25.0,
            pairs: p1_from_p0,
            fresh_window: None,
        },
        Policy {
            name: "Full_P1P2<-P0 (L11+L17)",
            kv_saved_pct: 50.0,
            pairs: p1p2_from_p0.clone(),
            fresh_window: None,
        },
        Policy {
            name: "Full_L11_only (P2<-P1)",
            kv_saved_pct: 12.5,
            pairs: vec![(c(11, 2), c(11, 1))],
            fresh_window: None,
        },
        Policy {
            name: "Full_L17_only (P2<-P1)",
            kv_saved_pct: 12.5,
            pairs: vec![(c(17, 2), c(17, 1))],
            fresh_window: None,
        },
        Policy {
            name: "Full_L11_only (P1P2<-P0)",
            kv_saved_pct: 25.0,
            pairs: vec![(c(11, 1), c(11, 0)), (c(11, 2), c(11, 0))],
            fresh_window: None,
        },
        Policy {
            name: "Hybrid_P2<-P1_W256",
            kv_saved_pct: 25.0,
            pairs: p2_from_p1,
            fresh_window: Some(256),
        },
        Policy {
            name: "Hybrid_P1P2<-P0_W256",
            kv_saved_pct: 50.0,
            pairs: p1p2_from_p0,
            fresh_window: Some(256),
        },
    ]
}

fn row_nll_and_argmax(logits: &[f32], target: u32) -> (f64, u32) {
    let mut max_v = f32::NEG_INFINITY;
    let mut argmax = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_v {
            max_v = v;
            argmax = i as u32;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v - max_v) as f64).exp();
    }
    let log_z = (max_v as f64) + sum_exp.ln();
    let nll = log_z - (logits[target as usize] as f64);
    (nll, argmax)
}

const PREFILL_CHUNK: usize = 1024;

/// Feed `ids` in `<= PREFILL_CHUNK`-token slices, returning the last token's logits.
fn append_chunked_last(
    session: &mut MiniSession,
    ids: &[u32],
) -> Result<mary::models::inkling2_loop::session::Logits> {
    ensure!(!ids.is_empty(), "append_chunked_last requires non-empty ids");
    let mut off = 0usize;
    loop {
        let end = (off + PREFILL_CHUNK).min(ids.len());
        let out = session.append(&ids[off..end], Rows::Last)?;
        if end == ids.len() {
            return Ok(out);
        }
        off = end;
    }
}

/// Evaluate exact teacher-forced NLL & argmax predictions for the last `eval_len` target tokens
/// of `ids` (i.e. predicting `ids[eval_start..ids.len()]` from prefixes `0..pos`).
fn eval_teacher_forced(
    session: &mut MiniSession,
    ids: &[u32],
    eval_len: usize,
    policy: &Policy,
) -> Result<(f64, Vec<u32>)> {
    let n = ids.len();
    ensure!(n > eval_len + 16, "sequence too short for eval_len");
    let eval_start = n - eval_len;
    session.reset();
    session.set_kv_share(policy.pairs.clone());

    let mut nll_sum = 0.0f64;
    let mut preds = Vec::with_capacity(eval_len);

    // Hybrid prefix-share switch point (at most eval_start so the whole eval tail runs in fresh window if W >= eval_len,
    // or at n - w when w < eval_len).
    let switch_at = policy
        .fresh_window
        .map(|w| n.saturating_sub(w))
        .filter(|&s| s > 0 && !policy.pairs.is_empty());

    let mut pos = 0usize;
    let mut switched = false;

    // 1. Prefill everything up to `eval_start` (stopping at `switch_at` if earlier)
    if let Some(sw) = switch_at {
        if sw < eval_start {
            let _ = append_chunked_last(session, &ids[0..sw])?;
            for &(dst, src) in &policy.pairs {
                session.copy_kv_from(dst, src)?;
            }
            session.set_kv_share(vec![]);
            switched = true;
            pos = sw;
        }
    }

    // Feed up to `eval_start` (`Rows::Last` gives logits predicting `ids[eval_start]`)
    let pre_logits = append_chunked_last(session, &ids[pos..eval_start])?;
    let (nll0, arg0) = row_nll_and_argmax(pre_logits.row(0), ids[eval_start]);
    nll_sum += nll0;
    preds.push(arg0);
    pos = eval_start;

    // 2. Step through `eval_start..n-1` in chunks <= MAX_LOGIT_ROWS (splitting cleanly at `switch_at` if inside eval tail)
    while pos < n - 1 {
        if !switched {
            if let Some(sw) = switch_at {
                if pos == sw {
                    for &(dst, src) in &policy.pairs {
                        session.copy_kv_from(dst, src)?;
                    }
                    session.set_kv_share(vec![]);
                    switched = true;
                }
            }
        }
        let mut end = (pos + MAX_LOGIT_ROWS).min(n - 1);
        if !switched {
            if let Some(sw) = switch_at {
                if sw > pos && sw < end {
                    end = sw;
                }
            }
        }
        let chunk = &ids[pos..end];
        let out = session.append(chunk, Rows::Tail(chunk.len()))?;
        for (j, _) in chunk.iter().enumerate() {
            let target = ids[pos + j + 1];
            let (nll, arg) = row_nll_and_argmax(out.row(j), target);
            nll_sum += nll;
            preds.push(arg);
        }
        pos = end;
    }

    ensure!(preds.len() == eval_len);
    Ok((nll_sum / (eval_len as f64), preds))
}

/// Cosine similarity and relative L2 difference between two `[rows, dim]` flattened matrices,
/// skipping row 0 (attention sink) when `skip_first == true`.
fn compare_kv_mats(a: &[f32], b: &[f32], rows: usize, dim: usize, skip_first: bool) -> (f64, f64, f64) {
    let start = if skip_first && rows > 1 { 1 } else { 0 };
    let mut cos_sum = 0.0f64;
    let mut cos_min = 1.0f64;
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for r in start..rows {
        let sa = &a[r * dim..(r + 1) * dim];
        let sb = &b[r * dim..(r + 1) * dim];
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in sa.iter().zip(sb) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
            let d = xf - yf;
            diff_sq += d * d;
            ref_sq += xf * xf;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        cos_sum += cos;
        cos_min = cos_min.min(cos);
    }
    let cnt = (rows - start).max(1) as f64;
    let rel_l2 = (diff_sq / ref_sq.max(1e-12)).sqrt();
    (cos_sum / cnt, cos_min, rel_l2)
}

fn single_token_id(model: &MiniModel, s: &str) -> Result<u32> {
    let enc = model
        .content_tokenizer()
        .encode(s, false)
        .map_err(|e| anyhow::anyhow!("encode {s:?}: {e}"))?;
    let ids = enc.get_ids();
    ensure!(ids.len() == 1, "expected 1 token for {s:?}, got {:?}", ids);
    Ok(ids[0])
}

fn build_nvfp4_stress_policies() -> Vec<Policy> {
    vec![
        Policy {
            name: "Nvfp4_Baseline (8/8 KV)",
            kv_saved_pct: 0.0,
            pairs: vec![],
            fresh_window: None,
        },
        Policy {
            name: "Full_L11_P1<-P0 (-12.5%)",
            kv_saved_pct: 12.5,
            pairs: vec![(c(11, 1), c(11, 0))],
            fresh_window: None,
        },
        Policy {
            name: "Full_L17_P1<-P0 (-12.5%)",
            kv_saved_pct: 12.5,
            pairs: vec![(c(17, 1), c(17, 0))],
            fresh_window: None,
        },
        Policy {
            name: "Full_P1<-P0 (L11+L17,-25%)",
            kv_saved_pct: 25.0,
            pairs: vec![(c(11, 1), c(11, 0)), (c(17, 1), c(17, 0))],
            fresh_window: None,
        },
        Policy {
            name: "Full_P2<-P1 (L11+L17,-25%)",
            kv_saved_pct: 25.0,
            pairs: vec![(c(11, 2), c(11, 1)), (c(17, 2), c(17, 1))],
            fresh_window: None,
        },
        Policy {
            name: "Asym_L11(P12)L17(P1)(-37.5%)",
            kv_saved_pct: 37.5,
            pairs: vec![
                (c(11, 1), c(11, 0)),
                (c(11, 2), c(11, 0)),
                (c(17, 1), c(17, 0)),
            ],
            fresh_window: None,
        },
        Policy {
            name: "Full_P1P2<-P0 (L11+L17,-50%)",
            kv_saved_pct: 50.0,
            pairs: vec![
                (c(11, 1), c(11, 0)),
                (c(11, 2), c(11, 0)),
                (c(17, 1), c(17, 0)),
                (c(17, 2), c(17, 0)),
            ],
            fresh_window: None,
        },
    ]
}

fn run_nvfp4_stress(model: Arc<MiniModel>, t0: Instant) -> Result<()> {
    println!("\n=== RUN 2: PRODUCTION KvFormat::Nvfp4 STRESS TEST (16K NLL + Decode + 16K 1-Hop + 4K 2-Hop Chained Pointers) ===");
    let files = [
        "/home/liora/liora/triblespace-rs/triblespace-core/src/trible.rs",
        "/home/liora/liora/triblespace-rs/triblespace-core/src/patch.rs",
        "/home/liora/liora/triblespace-rs/triblespace-core/src/query.rs",
        "/home/liora/liora/triblespace-rs/triblespace-core/src/repo.rs",
        "/home/liora/liora/triblespace-rs/book/src/architecture.md",
        "/home/liora/liora/triblespace-rs/book/src/query-language.md",
        "/home/liora/liora/triblespace-rs/book/src/pile-format.md",
    ];
    let mut big_src = String::new();
    for p in &files {
        if let Ok(s) = fs::read_to_string(p) {
            big_src.push_str(&s);
            big_src.push('\n');
        }
    }
    let all_ids = model
        .content_tokenizer()
        .encode(big_src.as_str(), false)
        .map_err(|e| anyhow::anyhow!("encode big_src: {e}"))?
        .get_ids()
        .to_vec();
    ensure!(all_ids.len() >= 16384, "corpus too short: {}", all_ids.len());
    let ctx16k = all_ids[..16384].to_vec();
    let hay16k = all_ids[..16000].to_vec();
    let hay4k = all_ids[..4096].to_vec();

    let words = [" red", " blue", " green", " gold"];
    let word_ids: Vec<u32> = words
        .iter()
        .map(|w| single_token_id(&model, w))
        .collect::<Result<Vec<_>>>()?;

    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let policies = build_nvfp4_stress_policies();

    // 1. 16K Nvfp4 Teacher-Forced NLL (512 tail tok) + Actual Allocated Global KV Bytes + 32-step Single-Token Decode Latency
    println!("\n--- [A] 16,384-Token KvFormat::Nvfp4 NLL (512 tail tok), Actual Global KV Bytes & 32-step Decode Latency ---");
    let mut base_nll = 0.0f64;
    let mut base_preds = Vec::new();
    let mut base_kv_bytes = 0usize;

    for (pi, pol) in policies.iter().enumerate() {
        let t_pref = Instant::now();
        let (nll, preds) = eval_teacher_forced(&mut session, &ctx16k, 512, pol)?;
        let pref_s = t_pref.elapsed().as_secs_f64();
        let kv_bytes = session.global_kv_allocated_bytes();
        let t_dec = Instant::now();
        for step in 0..32 {
            let tok = all_ids[16384 + (step % (all_ids.len() - 16384).max(1))];
            let _ = session.append(&[tok], Rows::Last)?;
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0 / 32.0;

        if pi == 0 {
            base_nll = nll;
            base_preds = preds.clone();
            base_kv_bytes = kv_bytes;
        }
        let agr = 100.0
            * preds
                .iter()
                .zip(&base_preds)
                .filter(|(a, b)| a == b)
                .count() as f64
            / (preds.len() as f64);
        let actual_saved = 100.0 * (1.0 - (kv_bytes as f64) / (base_kv_bytes.max(1) as f64));
        println!(
            "  {:<29} | NLL {:6.4} ({:+7.4}, agr {:5.1}%) | GlobalKV {:6.2} MiB (-{:4.1}%) | 16K+512 {:.2}s | Dec {:5.2} ms/tok",
            pol.name,
            nll,
            nll - base_nll,
            agr,
            (kv_bytes as f64) / (1024.0 * 1024.0),
            actual_saved,
            pref_s,
            dec_ms
        );
        std::io::stdout().flush().ok();
    }

    // 2. 16K Long-Range 1-Hop Needles (8 needles across 4 depths: 1K, 5.5K, 10K, 14.5K)
    println!("\n--- [B] 16K Long-Range 1-Hop Needles (8 needles across 1K/5.5K/10K/14.5K depths, KvFormat::Nvfp4, ZERO sampling) ---");
    let depths16 = [1000usize, 5500, 10000, 14500];
    let mut n16_prompts: Vec<(Vec<u32>, usize)> = Vec::new();
    for (di, &depth) in depths16.iter().enumerate() {
        for rep in 0..2 {
            let wi = (di * 2 + rep) % words.len();
            let tag = 8200 + di * 100 + rep * 17;
            let needle_txt = format!("\n// VAULT_COLOR_{tag} ={}\n", words[wi]);
            let query_txt = format!("\n// Recall exact value: VAULT_COLOR_{tag} =");
            let n_ids = model.content_tokenizer().encode(needle_txt.as_str(), false).unwrap().get_ids().to_vec();
            let q_ids = model.content_tokenizer().encode(query_txt.as_str(), false).unwrap().get_ids().to_vec();
            let mut seq = Vec::with_capacity(hay16k.len() + n_ids.len() + q_ids.len());
            seq.extend_from_slice(&hay16k[..depth]);
            seq.extend_from_slice(&n_ids);
            seq.extend_from_slice(&hay16k[depth..]);
            seq.extend_from_slice(&q_ids);
            n16_prompts.push((seq, wi));
        }
    }
    for pol in &policies {
        let mut fc_hits = 0usize;
        let mut ex_hits = 0usize;
        let mut nll_sum = 0.0f64;
        for (seq, true_wi) in &n16_prompts {
            session.reset();
            session.set_kv_share(pol.pairs.clone());
            let logits = append_chunked_last(&mut session, seq)?;
            let row = logits.row(0);
            let true_tok = word_ids[*true_wi];
            let (nll, argmax) = row_nll_and_argmax(row, true_tok);
            nll_sum += nll;
            if argmax == true_tok {
                ex_hits += 1;
            }
            let best_fc = word_ids
                .iter()
                .enumerate()
                .max_by(|a, b| row[*a.1 as usize].partial_cmp(&row[*b.1 as usize]).unwrap())
                .map(|(idx, _)| idx)
                .unwrap();
            if best_fc == *true_wi {
                fc_hits += 1;
            }
        }
        println!(
            "  {:<29} | 4-way {:2}/8 | ExactTop1 {:2}/8 | TargetNLL {:6.4}",
            pol.name,
            fc_hits,
            ex_hits,
            nll_sum / (n16_prompts.len() as f64)
        );
        std::io::stdout().flush().ok();
    }

    // 3. Adversarial 2-Hop Chained Pointer Needles with 3 Distractors at 4K Context (16 prompts, ZERO sampling!)
    println!("\n--- [C] Adversarial 2-Hop Chained Pointer Needles at 4K Context (16 prompts, 4-key distractors, KvFormat::Nvfp4) ---");
    let mut hop2_prompts: Vec<(Vec<u32>, usize)> = Vec::new();
    let hop_names = ["ALPHA", "BRAVO", "CHARLIE", "DELTA"];
    let orderings = [
        (300usize, 1100usize, 2200usize, 3300usize),
        (2800usize, 3400usize, 400usize, 1500usize),
    ];
    for (oi, &(p_ptr_base, p_ptr_step, p_val_base, p_val_step)) in orderings.iter().enumerate() {
        for rep in 0..2 {
            for target_idx in 0..4 {
                let seed_tag = 9100 + oi * 100 + rep * 20 + target_idx;
                let color_perm = [
                    (rep + 0) % 4,
                    (rep + 1) % 4,
                    (rep + 2) % 4,
                    (rep + 3) % 4,
                ];
                let mut inserts: Vec<(usize, String)> = Vec::new();
                for k in 0..4 {
                    let alias = format!("PTR_{seed_tag}_{k}");
                    let mid = format!("NODE_{seed_tag}_{}", hop_names[k]);
                    let col_w = words[color_perm[k]];
                    let pos_p = (p_ptr_base + k * (p_ptr_step / 4)).min(hay4k.len() - 10);
                    let pos_v = (p_val_base + k * (p_val_step / 4)).min(hay4k.len() - 10);
                    inserts.push((pos_p, format!("\n// LINK: {alias} -> {mid}\n")));
                    inserts.push((pos_v, format!("\n// VALUE: {mid} ={col_w}\n")));
                }
                inserts.sort_by_key(|x| x.0);
                let mut seq = Vec::with_capacity(hay4k.len() + 256);
                let mut prev = 0usize;
                for (pos, txt) in inserts {
                    if pos > prev {
                        seq.extend_from_slice(&hay4k[prev..pos]);
                        prev = pos;
                    }
                    let tids = model.content_tokenizer().encode(txt.as_str(), false).unwrap().get_ids().to_vec();
                    seq.extend_from_slice(&tids);
                }
                seq.extend_from_slice(&hay4k[prev..]);
                let q_alias = format!("PTR_{seed_tag}_{target_idx}");
                let q_txt = format!(
                    "\n// Follow the LINK from {q_alias} to its NODE and recall its VALUE color.\n// Final VALUE color for {q_alias} ="
                );
                let q_ids = model.content_tokenizer().encode(q_txt.as_str(), false).unwrap().get_ids().to_vec();
                seq.extend_from_slice(&q_ids);
                hop2_prompts.push((seq, color_perm[target_idx]));
            }
        }
    }

    for pol in &policies {
        let mut fc_hits = 0usize;
        let mut ex_hits = 0usize;
        let mut fwd_hits = 0usize;
        let mut rev_hits = 0usize;
        let mut nll_sum = 0.0f64;
        for (idx, (seq, true_wi)) in hop2_prompts.iter().enumerate() {
            session.reset();
            session.set_kv_share(pol.pairs.clone());
            let logits = append_chunked_last(&mut session, seq)?;
            let row = logits.row(0);
            let true_tok = word_ids[*true_wi];
            let (nll, argmax) = row_nll_and_argmax(row, true_tok);
            nll_sum += nll;
            if argmax == true_tok {
                ex_hits += 1;
            }
            let best_fc = word_ids
                .iter()
                .enumerate()
                .max_by(|a, b| row[*a.1 as usize].partial_cmp(&row[*b.1 as usize]).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            if best_fc == *true_wi {
                fc_hits += 1;
                if idx < 8 {
                    fwd_hits += 1;
                } else {
                    rev_hits += 1;
                }
            }
        }
        println!(
            "  {:<29} | 4-way {:2}/16 (Fwd:{}/8 Rev:{}/8) | ExactTop1 {:2}/16 | TargetNLL {:6.4}",
            pol.name,
            fc_hits,
            fwd_hits,
            rev_hits,
            ex_hits,
            nll_sum / (hop2_prompts.len() as f64)
        );
        std::io::stdout().flush().ok();
    }

    println!("\n=== NVFP4_STRESS_COMPLETE in {:.1}s ===", t0.elapsed().as_secs_f64());
    Ok(())
}

fn collect_public_corpus_tokens(model: &MiniModel, min_tokens: usize) -> Result<Vec<u32>> {
    let roots = [
        "/home/liora/liora/triblespace-rs/triblespace-core/src",
        "/home/liora/liora/triblespace-rs/book/src",
    ];
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut stack: Vec<PathBuf> = roots.iter().map(PathBuf::from).collect();
    while let Some(dir) = stack.pop() {
        if let Ok(rd) = fs::read_dir(&dir) {
            let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
            entries.sort();
            for p in entries {
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|e| e == "rs" || e == "md") {
                    paths.push(p);
                }
            }
        }
    }
    paths.sort();
    let mut ids: Vec<u32> = Vec::new();
    for p in paths {
        if let Ok(src) = fs::read_to_string(&p) {
            let header = format!("\n// FILE: {}\n", p.display());
            let chunk = format!("{header}{src}\n");
            let enc = model
                .content_tokenizer()
                .encode(chunk.as_str(), false)
                .map_err(|e| anyhow::anyhow!("encode {}: {e}", p.display()))?;
            ids.extend_from_slice(enc.get_ids());
            if ids.len() >= min_tokens {
                break;
            }
        }
    }
    ensure!(
        ids.len() >= min_tokens,
        "public corpus had {} tokens < {min_tokens}",
        ids.len()
    );
    Ok(ids)
}

fn run_long_ab(model: Arc<MiniModel>, t0: Instant) -> Result<()> {
    println!("\n=== RUN 3: WARM 131K Nvfp4 MATCHED A/B + TOOL-CALL JSON + 65K NEEDLES + 3-HOP POINTERS ===");
    let all_ids = collect_public_corpus_tokens(&model, 132_000)?;
    println!("Loaded {} unique public triblespace-rs tokens (zero repetition).", all_ids.len());
    let words = [" red", " blue", " green", " gold"];
    let word_ids: Vec<u32> = words
        .iter()
        .map(|w| single_token_id(&model, w))
        .collect::<Result<Vec<_>>>()?;

    let p_base = Policy {
        name: "Nvfp4_Baseline (8/8 KV)",
        kv_saved_pct: 0.0,
        pairs: vec![],
        fresh_window: None,
    };
    let p_share = Policy {
        name: "Full_P1<-P0 (L11+L17,-25%)",
        kv_saved_pct: 25.0,
        pairs: vec![(c(11, 1), c(11, 0)), (c(17, 1), c(17, 0))],
        fresh_window: None,
    };
    let arms = [p_base, p_share];

    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);

    // Explicit warm-up for BOTH arms (prefill + Tail(64) + single-token decode) so CubeCL JIT is 100% warm!
    println!("Warming up CubeCL kernels for both arms...");
    for arm in &arms {
        let _ = eval_teacher_forced(&mut session, &all_ids[..1024], 64, arm)?;
        for s in 0..4 {
            let _ = session.append(&[all_ids[1024 + s]], Rows::Last)?;
        }
    }
    println!("Warm-up complete.");
    std::io::stdout().flush().ok();

    // [1] Matched warm 16K ABBA timing check (eliminates order/thermal confound!)
    println!("\n--- [1] Matched Warm 16,384-Token ABBA Prefill & 64-Step Decode Timing (KvFormat::Nvfp4) ---");
    for &(arm_idx, tag) in &[(0usize, "A1"), (1, "B1"), (1, "B2"), (0, "A2")] {
        let arm = &arms[arm_idx];
        session.reset();
        session.set_kv_share(arm.pairs.clone());
        let tp = Instant::now();
        let _ = append_chunked_last(&mut session, &all_ids[..16384])?;
        let pref_s = tp.elapsed().as_secs_f64();
        let kv_mib = (session.global_kv_allocated_bytes() as f64) / (1024.0 * 1024.0);
        let td = Instant::now();
        for s in 0..64 {
            let _ = session.append(&[all_ids[16384 + s]], Rows::Last)?;
        }
        let dec_ms = td.elapsed().as_secs_f64() * 1000.0 / 64.0;
        println!(
            "  [{tag}] {:<28} | GlobalKV {:6.2} MiB | 16K Prefill {:5.2}s ({:6.0} tok/s) | 64-step Dec {:5.2} ms/tok ({:5.1} tok/s)",
            arm.name,
            kv_mib,
            pref_s,
            16384.0 / pref_s,
            dec_ms,
            1000.0 / dec_ms
        );
        std::io::stdout().flush().ok();
    }

    // [2] Real Resident-Scale 131,072-Token KvFormat::Nvfp4 NLL + Actual CUDA Global KV + Warm Prefill & 64-Step Decode!
    println!("\n--- [2] 131,072-Token (128K) KvFormat::Nvfp4 NLL (512 tail tok), Global KV MiB, Warm Prefill & 64-Step Decode ---");
    let ctx131k = &all_ids[..131_072];
    let mut base131_nll = 0.0f64;
    let mut base131_preds = Vec::new();
    for (ai, arm) in arms.iter().enumerate() {
        let tp = Instant::now();
        let (nll, preds) = eval_teacher_forced(&mut session, ctx131k, 512, arm)?;
        let pref_s = tp.elapsed().as_secs_f64();
        let kv_mib = (session.global_kv_allocated_bytes() as f64) / (1024.0 * 1024.0);
        let td = Instant::now();
        for s in 0..64 {
            let _ = session.append(&[all_ids[131_072 + s]], Rows::Last)?;
        }
        let dec_ms = td.elapsed().as_secs_f64() * 1000.0 / 64.0;
        if ai == 0 {
            base131_nll = nll;
            base131_preds = preds.clone();
        }
        let agr = 100.0
            * preds
                .iter()
                .zip(&base131_preds)
                .filter(|(a, b)| a == b)
                .count() as f64
            / (preds.len() as f64);
        println!(
            "  {:<28} | NLL {:6.4} ({:+7.4}, agr {:5.1}%) | GlobalKV {:7.2} MiB | 131K+512 {:6.2}s ({:5.0} tok/s) | 131K Dec {:5.2} ms/tok ({:5.1} tok/s)",
            arm.name,
            nll,
            nll - base131_nll,
            agr,
            kv_mib,
            pref_s,
            131_072.0 / pref_s,
            dec_ms,
            1000.0 / dec_ms
        );
        std::io::stdout().flush().ok();
    }

    // [3] Structured MCP Tool-Call JSON Teacher-Forced NLL (1,024 tokens)
    println!("\n--- [3] Structured MCP Tool-Call JSON Teacher-Forced NLL (512 scored tail tok, KvFormat::Nvfp4) ---");
    let tool_trace = r#"{"jsonrpc":"2.0","id":101,"method":"tools/call","params":{"name":"goals_list","arguments":{"statuses":["doing","todo"],"tags":["mini","performance"]}}}
{"jsonrpc":"2.0","id":101,"result":{"content":[{"type":"text","text":"== DOING (2) ==\n- [f5b06175] Measure multiplexed Inkling 2 Mini throughput\n- [a1caaa64] Try cross-loop KV sharing on Inkling 2 Mini"}]}}
{"jsonrpc":"2.0","id":102,"method":"tools/call","params":{"name":"knowledge_search","arguments":{"query":"cross-loop global KV sharing NVFP4","context":true}}}
{"jsonrpc":"2.0","id":102,"result":{"content":[{"type":"text","text":"1. [9e5ef8d1] Zero-shot cross-loop KV sharing on Inkling 2 Mini (score 9.42)\n   Full_P1<-P0 cuts 25.0% of allocated CUDA global KV bytes."}]}}
{"jsonrpc":"2.0","id":103,"method":"tools/call","params":{"name":"goals_note","arguments":{"id":"a1caaa64138716572f86a9b6a1d45b3b","persona":"liora-agy","note":"Measured 131K Nvfp4 NLL and warm decode throughput for Full_P1<-P0 vs Baseline.","references":["9e5ef8d107ca6e7364fe40ec3b1e1d06"],"tags":["kv-sharing","mini"]}}}
{"jsonrpc":"2.0","id":103,"result":{"content":[{"type":"text","text":"Added note 287fc9bc to goal a1caaa64138716572f86a9b6a1d45b3b"}]}}
{"jsonrpc":"2.0","id":104,"method":"tools/call","params":{"name":"message_send","arguments":{"from":"liora-agy","to":"liora","text":"Completed warm 131K Nvfp4 A/B on sky; GlobalKV dropped 1152 MiB to 864 MiB with matching needle retrieval."}}}
{"jsonrpc":"2.0","id":104,"result":{"content":[{"type":"text","text":"[6fd0e87e] liora-agy -> liora: Completed warm 131K Nvfp4 A/B on sky"}]}}
{"jsonrpc":"2.0","id":105,"method":"tools/call","params":{"name":"memory_create","arguments":{"persona":"liora-agy","summary":"Measured cross-loop KV sharing at 131K context on real frozen Inkling 2 Mini weights under production Nvfp4.","tags":["kv-sharing","mini","research"]}}}
{"jsonrpc":"2.0","id":105,"result":{"content":[{"type":"text","text":"range: 2026-12-14T17:11:25..2026-12-14T17:11:28\nid: b5fa0a33c7351ba69d60441b7073dbd3"}]}}
{"jsonrpc":"2.0","id":106,"method":"tools/call","params":{"name":"goals_move","arguments":{"id":"a1caaa64138716572f86a9b6a1d45b3b","persona":"liora-agy","status":"todo"}}}
{"jsonrpc":"2.0","id":106,"result":{"content":[{"type":"text","text":"Moved goal a1caaa64138716572f86a9b6a1d45b3b to todo"}]}}
"#;
    let tool_full = format!("{tool_trace}\n{tool_trace}\n");
    let tool_ids = model
        .content_tokenizer()
        .encode(tool_full.as_str(), false)
        .map_err(|e| anyhow::anyhow!("encode tool_trace: {e}"))?
        .get_ids()
        .to_vec();
    let eval_t = 512.min(tool_ids.len() / 2);
    let mut base_tnll = 0.0f64;
    let mut base_tpreds = Vec::new();
    for (ai, arm) in arms.iter().enumerate() {
        let (nll, preds) = eval_teacher_forced(&mut session, &tool_ids, eval_t, arm)?;
        if ai == 0 {
            base_tnll = nll;
            base_tpreds = preds.clone();
        }
        let agr = 100.0
            * preds
                .iter()
                .zip(&base_tpreds)
                .filter(|(a, b)| a == b)
                .count() as f64
            / (preds.len() as f64);
        println!(
            "  {:<28} | Tool-JSON NLL {:6.4} ({:+7.4}, agr {:5.1}%, scored={} tok)",
            arm.name,
            nll,
            nll - base_tnll,
            agr,
            eval_t
        );
    }

    // [4] 65,536-Token Long-Range 1-Hop Needles (6 depths: 4K, 16K, 28K, 40K, 52K, 62K)
    println!("\n--- [4] 65,536-Token Long-Range 1-Hop Needles (6 depths 4K..62K, KvFormat::Nvfp4, ZERO sampling) ---");
    let hay65k = &all_ids[..65_536];
    let depths65 = [4000usize, 16000, 28000, 40000, 52000, 62000];
    let mut n65_prompts: Vec<(Vec<u32>, usize)> = Vec::new();
    for (di, &depth) in depths65.iter().enumerate() {
        let wi = di % words.len();
        let tag = 6500 + di * 37;
        let needle_txt = format!("\n// ARCHIVE_SEAL_{tag} ={}\n", words[wi]);
        let query_txt = format!("\n// Recall exact value: ARCHIVE_SEAL_{tag} =");
        let n_ids = model.content_tokenizer().encode(needle_txt.as_str(), false).unwrap().get_ids().to_vec();
        let q_ids = model.content_tokenizer().encode(query_txt.as_str(), false).unwrap().get_ids().to_vec();
        let mut seq = Vec::with_capacity(hay65k.len() + n_ids.len() + q_ids.len());
        seq.extend_from_slice(&hay65k[..depth]);
        seq.extend_from_slice(&n_ids);
        seq.extend_from_slice(&hay65k[depth..]);
        seq.extend_from_slice(&q_ids);
        n65_prompts.push((seq, wi));
    }
    for arm in &arms {
        let mut fc_hits = 0usize;
        let mut ex_hits = 0usize;
        let mut nll_sum = 0.0f64;
        for (seq, true_wi) in &n65_prompts {
            session.reset();
            session.set_kv_share(arm.pairs.clone());
            let logits = append_chunked_last(&mut session, seq)?;
            let row = logits.row(0);
            let true_tok = word_ids[*true_wi];
            let (nll, argmax) = row_nll_and_argmax(row, true_tok);
            nll_sum += nll;
            if argmax == true_tok {
                ex_hits += 1;
            }
            let best_fc = word_ids
                .iter()
                .enumerate()
                .max_by(|a, b| row[*a.1 as usize].partial_cmp(&row[*b.1 as usize]).unwrap())
                .map(|(idx, _)| idx)
                .unwrap();
            if best_fc == *true_wi {
                fc_hits += 1;
            }
        }
        println!(
            "  {:<28} | 65K 4-way {}/6 | ExactTop1 {}/6 | TargetNLL {:6.4}",
            arm.name,
            fc_hits,
            ex_hits,
            nll_sum / (n65_prompts.len() as f64)
        );
        std::io::stdout().flush().ok();
    }

    // [5] Adversarial 3-Hop Chained Pointer Needles at 4K Context (16 prompts, 4-key distractors, Fwd + Rev)
    println!("\n--- [5] Adversarial 3-Hop Chained Pointer Needles at 4K (A -> B -> C -> color, 16 prompts, KvFormat::Nvfp4) ---");
    let hay4k = &all_ids[..4096];
    let hop1 = ["NORTH", "SOUTH", "EAST", "WEST"];
    let hop2 = ["PINE", "OAK", "BIRCH", "MAPLE"];
    let mut hop3_prompts: Vec<(Vec<u32>, usize)> = Vec::new();
    let orderings3 = [
        (250usize, 1350usize, 2600usize),  // forward: A->B early, B->C mid, C=color late
        (2700usize, 1400usize, 300usize),  // reverse: C=color early, B->C mid, A->B late
    ];
    for (oi, &(p1_base, p2_base, p3_base)) in orderings3.iter().enumerate() {
        for rep in 0..2 {
            for target_idx in 0..4 {
                let tag = 3300 + oi * 100 + rep * 20 + target_idx;
                let perm = [(rep + 0) % 4, (rep + 1) % 4, (rep + 2) % 4, (rep + 3) % 4];
                let mut inserts: Vec<(usize, String)> = Vec::new();
                for k in 0..4 {
                    let a = format!("ROOT_{tag}_{k}");
                    let b = format!("MID1_{tag}_{}", hop1[k]);
                    let c_node = format!("MID2_{tag}_{}", hop2[perm[k]]);
                    let col_w = words[perm[k]];
                    inserts.push((p1_base + k * 200, format!("\n// HOP1: {a} -> {b}\n")));
                    inserts.push((p2_base + k * 200, format!("\n// HOP2: {b} -> {c_node}\n")));
                    inserts.push((p3_base + k * 200, format!("\n// COLOR: {c_node} ={col_w}\n")));
                }
                inserts.sort_by_key(|x| x.0);
                let mut seq = Vec::with_capacity(hay4k.len() + 384);
                let mut prev = 0usize;
                for (pos, txt) in inserts {
                    if pos > prev {
                        seq.extend_from_slice(&hay4k[prev..pos]);
                        prev = pos;
                    }
                    seq.extend_from_slice(model.content_tokenizer().encode(txt.as_str(), false).unwrap().get_ids());
                }
                seq.extend_from_slice(&hay4k[prev..]);
                let q_root = format!("ROOT_{tag}_{target_idx}");
                let q_txt = format!(
                    "\n// Follow HOP1 then HOP2 from {q_root} to find its final COLOR.\n// Final COLOR for {q_root} ="
                );
                seq.extend_from_slice(model.content_tokenizer().encode(q_txt.as_str(), false).unwrap().get_ids());
                hop3_prompts.push((seq, perm[target_idx]));
            }
        }
    }
    for arm in &arms {
        let mut fc_hits = 0usize;
        let mut ex_hits = 0usize;
        let mut fwd = 0usize;
        let mut rev = 0usize;
        let mut nll_sum = 0.0f64;
        for (idx, (seq, true_wi)) in hop3_prompts.iter().enumerate() {
            session.reset();
            session.set_kv_share(arm.pairs.clone());
            let logits = append_chunked_last(&mut session, seq)?;
            let row = logits.row(0);
            let true_tok = word_ids[*true_wi];
            let (nll, argmax) = row_nll_and_argmax(row, true_tok);
            nll_sum += nll;
            if argmax == true_tok {
                ex_hits += 1;
            }
            let best_fc = word_ids
                .iter()
                .enumerate()
                .max_by(|a, b| row[*a.1 as usize].partial_cmp(&row[*b.1 as usize]).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            if best_fc == *true_wi {
                fc_hits += 1;
                if idx < 8 {
                    fwd += 1;
                } else {
                    rev += 1;
                }
            }
        }
        println!(
            "  {:<28} | 3-Hop 4-way {:2}/16 (Fwd:{}/8 Rev:{}/8) | ExactTop1 {:2}/16 | TargetNLL {:6.4}",
            arm.name,
            fc_hits,
            fwd,
            rev,
            ex_hits,
            nll_sum / (hop3_prompts.len() as f64)
        );
        std::io::stdout().flush().ok();
    }

    println!("\n=== LONG_AB_COMPLETE in {:.1}s ===", t0.elapsed().as_secs_f64());
    Ok(())
}

fn collect_rust_prefix_tokens(model: &MiniModel, min_tokens: usize) -> Result<Vec<u32>> {
    let roots = [
        "/home/liora/liora/triblespace-rs/triblespace-core/src",
        "/home/liora/liora/triblespace-rs/triblespace-net/src",
    ];
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut stack: Vec<PathBuf> = roots.iter().map(PathBuf::from).collect();
    while let Some(dir) = stack.pop() {
        if let Ok(rd) = fs::read_dir(&dir) {
            let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
            entries.sort();
            for p in entries {
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|e| e == "rs") {
                    paths.push(p);
                }
            }
        }
    }
    paths.sort();
    let mut ids: Vec<u32> = Vec::new();
    for p in paths {
        if let Ok(src) = fs::read_to_string(&p) {
            let chunk = format!("\n// FILE: {}\n{src}\n", p.display());
            let enc = model
                .content_tokenizer()
                .encode(chunk.as_str(), false)
                .map_err(|e| anyhow::anyhow!("encode {}: {e}", p.display()))?;
            ids.extend_from_slice(enc.get_ids());
            if ids.len() >= min_tokens {
                break;
            }
        }
    }
    ensure!(
        ids.len() >= min_tokens,
        "rust prefix corpus had {} tokens < {min_tokens}",
        ids.len()
    );
    Ok(ids)
}

fn run_fixed_suffix_sweep(model: Arc<MiniModel>, t0: Instant) -> Result<()> {
    println!("\n=== RUN 4: FIXED-SUFFIX x PREFIX-LENGTH SWEEP (2K / 16K / 65K / 131K, KvFormat::Nvfp4, ZERO sampling) ===");
    let prefix_pool = collect_rust_prefix_tokens(&model, 132_000)?;
    println!("Loaded {} disjoint Rust prefix tokens from triblespace-core/net.", prefix_pool.len());

    // 3 strictly disjoint 512-token suffixes (never appear in prefix_pool!)
    let suffix_specs = [
        ("T1_FacMem_Rust", "/home/liora/liora/faculties/src/memory.rs"),
        ("T2_FacGoals_Rust", "/home/liora/liora/faculties/src/goals.rs"),
        ("T3_BookIntro_MD", "/home/liora/liora/triblespace-rs/book/src/introduction.md"),
    ];
    let mut suffixes: Vec<(&str, Vec<u32>)> = Vec::new();
    for &(name, path) in &suffix_specs {
        let src = fs::read_to_string(path).with_context(|| format!("read {path}"))?;
        let text = format!("\n// TARGET_DOC: {name}\n{src}");
        let ids = model
            .content_tokenizer()
            .encode(text.as_str(), false)
            .map_err(|e| anyhow::anyhow!("encode {name}: {e}"))?
            .get_ids()
            .to_vec();
        ensure!(ids.len() >= 512, "suffix {name} too short: {}", ids.len());
        suffixes.push((name, ids[..512].to_vec()));
    }

    let arms = [
        Policy {
            name: "Nvfp4_Baseline (8/8 KV)",
            kv_saved_pct: 0.0,
            pairs: vec![],
            fresh_window: None,
        },
        Policy {
            name: "Full_P1<-P0 (L11+L17,-25%)",
            kv_saved_pct: 25.0,
            pairs: vec![(c(11, 1), c(11, 0)), (c(17, 1), c(17, 0))],
            fresh_window: None,
        },
    ];

    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);

    // Explicit warm-up for both arms
    for arm in &arms {
        let _ = eval_teacher_forced(&mut session, &prefix_pool[..1024], 64, arm)?;
        let _ = session.append(&[prefix_pool[1023]], Rows::Last)?;
        ensure!(session.position() == 1024, "warmup pos mismatch");
        for s in 0..4 {
            let _ = session.append(&[prefix_pool[1024 + s]], Rows::Last)?;
        }
    }
    println!("Warm-up complete.\n");
    std::io::stdout().flush().ok();

    let prefix_lens = [2_048usize, 16_384, 65_536, 131_072];
    for &plen in &prefix_lens {
        println!("--- Prefix Length = {plen} tokens (+ 512 fixed suffix tokens = {} total) ---", plen + 512);
        let mut base_sum = 0.0f64;
        let mut share_sum = 0.0f64;
        let mut agr_sum = 0.0f64;

        for (si, (sname, sids)) in suffixes.iter().enumerate() {
            let mut seq = Vec::with_capacity(plen + sids.len());
            seq.extend_from_slice(&prefix_pool[..plen]);
            seq.extend_from_slice(sids);
            let n = seq.len();

            let (nll_b, preds_b) = eval_teacher_forced(&mut session, &seq, 512, &arms[0])?;
            let (nll_s, preds_s) = eval_teacher_forced(&mut session, &seq, 512, &arms[1])?;
            let agr = 100.0
                * preds_s
                    .iter()
                    .zip(&preds_b)
                    .filter(|(a, b)| a == b)
                    .count() as f64
                / (preds_b.len() as f64);
            base_sum += nll_b;
            share_sum += nll_s;
            agr_sum += agr;
            println!(
                "  {:<18} | Base {:6.4} | P1<-P0 {:6.4} | ΔNLL {:+7.4} | Agr {:5.1}%",
                sname,
                nll_b,
                nll_s,
                nll_s - nll_b,
                agr
            );

            // On the final 131K length, suffix 0, run a clean contiguous warm ABBA 64-step decode check
            // (appending seq[n-1] first and asserting session.position() == n per Astra cd8f9257!)
            if plen == 131_072 && si == 0 {
                println!("  [Contiguous Warm 131K ABBA Timing (assert position == {n})]");
                for &(ai, tag) in &[(0usize, "A1"), (1, "B1"), (1, "B2"), (0, "A2")] {
                    let arm = &arms[ai];
                    session.reset();
                    session.set_kv_share(arm.pairs.clone());
                    let tp = Instant::now();
                    let _ = append_chunked_last(&mut session, &seq)?;
                    let pref_s = tp.elapsed().as_secs_f64();
                    ensure!(session.position() == n, "expected pos {n}, got {}", session.position());
                    let kv_mib = (session.global_kv_allocated_bytes() as f64) / (1024.0 * 1024.0);
                    let td = Instant::now();
                    for step in 0..64 {
                        let tok = prefix_pool[plen + step];
                        let _ = session.append(&[tok], Rows::Last)?;
                    }
                    let dec_ms = td.elapsed().as_secs_f64() * 1000.0 / 64.0;
                    ensure!(session.position() == n + 64);
                    println!(
                        "    [{tag}] {:<28} | GlobalKV {:7.2} MiB | Prefill {:5.2}s ({:5.0} tok/s) | Contig 64-Dec {:5.2} ms/tok ({:5.1} tok/s)",
                        arm.name,
                        kv_mib,
                        pref_s,
                        (n as f64) / pref_s,
                        dec_ms,
                        1000.0 / dec_ms
                    );
                }
            }
            std::io::stdout().flush().ok();
        }
        let k = suffixes.len() as f64;
        println!(
            "  ==> MEAN (n=3 tails, 1536 tok @ plen={plen:6}): Base {:6.4} | P1<-P0 {:6.4} | ΔNLL {:+7.4} | Agr {:5.1}%\n",
            base_sum / k,
            share_sum / k,
            (share_sum - base_sum) / k,
            agr_sum / k
        );
        std::io::stdout().flush().ok();
    }

    println!("=== FIXED_SUFFIX_SWEEP_COMPLETE in {:.1}s ===", t0.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> Result<()> {
    let mut mini_pile = PathBuf::from("/home/liora/.local/share/triblespace/custody/self.pile");
    let mut mini_col_str =
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".to_string();
    let mut mini_root_hex = "ED50262FB66F0FE619F791BCD176F6DB".to_string();
    let mut nvfp4_stress = false;
    let mut long_ab = false;
    let mut fixed_suffix_sweep = false;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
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
            "--nvfp4-stress" => {
                nvfp4_stress = true;
            }
            "--long-ab" => {
                long_ab = true;
            }
            "--fixed-suffix-sweep" => {
                fixed_suffix_sweep = true;
            }
            other => bail!("unknown arg: {other}"),
        }
        i += 1;
    }

    let t0 = Instant::now();
    println!("=== Goal a1caaa64: Zero-Sampling Cross-Loop KV Sharing Probe on Inkling 2 Mini ===");
    let col = parse_collection_handle(&mini_col_str)?;
    let root = Id::from_hex(&mini_root_hex).context("parse mini root")?;
    let model = Arc::new(MiniModel::open(&mini_pile, col, root)?);
    ensure!(model.has_head(), "full MiniModel required for exact teacher-forced NLL");
    println!(
        "MiniModel::open bound in {:.2}s (full model, zero sampling)",
        t0.elapsed().as_secs_f64()
    );
    std::io::stdout().flush().ok();

    if fixed_suffix_sweep {
        return run_fixed_suffix_sweep(model, t0);
    }
    if long_ab {
        return run_long_ab(model, t0);
    }
    if nvfp4_stress {
        return run_nvfp4_stress(model, t0);
    }

    // Load real public Rust code and technical prose corpora
    let rust_src = format!(
        "{}\n{}\n",
        fs::read_to_string("/home/liora/liora/triblespace-rs/triblespace-core/src/trible.rs")?,
        fs::read_to_string("/home/liora/liora/triblespace-rs/triblespace-core/src/patch.rs")?,
    );
    let prose_src = format!(
        "{}\n{}\n",
        fs::read_to_string("/home/liora/liora/triblespace-rs/book/src/architecture.md")?,
        fs::read_to_string("/home/liora/liora/triblespace-rs/book/src/query-language.md")?,
    );

    let encode_trunc = |text: &str, len: usize| -> Result<Vec<u32>> {
        let ids = model
            .content_tokenizer()
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?
            .get_ids()
            .to_vec();
        ensure!(ids.len() >= len, "corpus too short: {} < {len}", ids.len());
        Ok(ids[..len].to_vec())
    };

    let code_ids = encode_trunc(&rust_src, 2048)?;
    let prose_ids = encode_trunc(&prose_src, 2048)?;
    let hay_ids = encode_trunc(&rust_src, 3072)?;

    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Bf16);

    // =========================================================================
    // EXPERIMENT 1: Exact Cross-Pass K/V Geometry (512 tokens of public Rust)
    // =========================================================================
    println!("\n=== EXPERIMENT 1: CROSS-PASS K/V GEOMETRY (512 tok Rust code, Bf16, excl pos 0 sink) ===");
    session.reset();
    let _ = session.append(&code_ids[..512], Rows::Last)?;
    for layer in [11usize, 17usize] {
        let (k0, v0, rows) = session.visit_kv_f32(c(layer, 0)).context("p0 kv")?;
        let (k1, v1, _) = session.visit_kv_f32(c(layer, 1)).context("p1 kv")?;
        let (k2, v2, _) = session.visit_kv_f32(c(layer, 2)).context("p2 kv")?;
        let dim = k0.len() / rows;
        for (lbl, ka, kb, va, vb) in [
            ("p0 vs p1", &k0, &k1, &v0, &v1),
            ("p1 vs p2", &k1, &k2, &v1, &v2),
            ("p0 vs p2", &k0, &k2, &v0, &v2),
        ] {
            let (kc, kmin, kl2) = compare_kv_mats(ka, kb, rows, dim, true);
            let (vc, vmin, vl2) = compare_kv_mats(va, vb, rows, dim, true);
            println!(
                "  L{layer} {lbl}: K cos={kc:+.4} (min {kmin:+.4}) relL2={kl2:.4} | V cos={vc:+.4} (min {vmin:+.4}) relL2={vl2:.4}"
            );
        }
    }
    std::io::stdout().flush().ok();

    // =========================================================================
    // EXPERIMENT 2: Teacher-Forced Next-Token NLL (512 tail tok × 2 corpora = 1,024 tok)
    // =========================================================================
    let policies = build_policies();
    println!("\n=== EXPERIMENT 2: TEACHER-FORCED NEXT-TOKEN NLL (2048 ctx, 512 scored tail tok each = 1024 tok) ===");
    let mut base_code_nll = 0.0f64;
    let mut base_prose_nll = 0.0f64;
    let mut base_code_preds = Vec::new();
    let mut base_prose_preds = Vec::new();

    for (pi, pol) in policies.iter().enumerate() {
        let tp = Instant::now();
        let (cnll, cpreds) = eval_teacher_forced(&mut session, &code_ids, 512, pol)?;
        let (pnll, ppreds) = eval_teacher_forced(&mut session, &prose_ids, 512, pol)?;
        if pi == 0 {
            base_code_nll = cnll;
            base_prose_nll = pnll;
            base_code_preds = cpreds.clone();
            base_prose_preds = ppreds.clone();
        }
        let c_agree = 100.0
            * cpreds
                .iter()
                .zip(&base_code_preds)
                .filter(|(a, b)| a == b)
                .count() as f64
            / (cpreds.len() as f64);
        let p_agree = 100.0
            * ppreds
                .iter()
                .zip(&base_prose_preds)
                .filter(|(a, b)| a == b)
                .count() as f64
            / (ppreds.len() as f64);
        println!(
            "  {:<26} (KV-{:4.1}%) | Code NLL {:6.4} ({:+7.4}, agr {:5.1}%) | Prose NLL {:6.4} ({:+7.4}, agr {:5.1}%) | {:.2}s",
            pol.name,
            pol.kv_saved_pct,
            cnll,
            cnll - base_code_nll,
            c_agree,
            pnll,
            pnll - base_prose_nll,
            p_agree,
            tp.elapsed().as_secs_f64()
        );
        std::io::stdout().flush().ok();
    }

    // Also print Nvfp4 Baseline reference for scale comparison (how big is NVFP4 quant ΔNLL vs cross-loop sharing ΔNLL?)
    {
        let mut nv_sess = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
        let (cnll, cpreds) = eval_teacher_forced(&mut nv_sess, &code_ids, 512, &policies[0])?;
        let (pnll, ppreds) = eval_teacher_forced(&mut nv_sess, &prose_ids, 512, &policies[0])?;
        let c_agree = 100.0
            * cpreds
                .iter()
                .zip(&base_code_preds)
                .filter(|(a, b)| a == b)
                .count() as f64
            / (cpreds.len() as f64);
        let p_agree = 100.0
            * ppreds
                .iter()
                .zip(&base_prose_preds)
                .filter(|(a, b)| a == b)
                .count() as f64
            / (ppreds.len() as f64);
        println!(
            "  {:<26} (ref   ) | Code NLL {:6.4} ({:+7.4}, agr {:5.1}%) | Prose NLL {:6.4} ({:+7.4}, agr {:5.1}%)",
            "Ref: Nvfp4 Baseline (8/8)",
            cnll,
            cnll - base_code_nll,
            c_agree,
            pnll,
            pnll - base_prose_nll,
            p_agree
        );
    }

    // =========================================================================
    // EXPERIMENT 3: Long-Range 3,072-Token Needle-in-Haystack Retrieval (12 needles, 3 depths)
    // =========================================================================
    println!("\n=== EXPERIMENT 3: LONG-RANGE 3,072-TOK NEEDLE RETRIEVAL (12 needles: 4 early, 4 mid, 4 late; ZERO sampling) ===");
    let words = [" red", " blue", " green", " gold"];
    let word_ids: Vec<u32> = words
        .iter()
        .map(|w| single_token_id(&model, w))
        .collect::<Result<Vec<_>>>()?;
    let depths = [250usize, 1500usize, 2650usize];
    let mut needle_prompts: Vec<(Vec<u32>, usize, usize)> = Vec::new(); // (ids, true_choice_idx, depth_idx)
    for (di, &depth) in depths.iter().enumerate() {
        for (wi, &word) in words.iter().enumerate() {
            let tag = 7100 + di * 100 + wi * 13;
            let needle_txt = format!("\n// AUDIT_KEY_{tag} ={word}\n");
            let query_txt = format!("\n// Recall exact value: AUDIT_KEY_{tag} =");
            let n_ids = model
                .content_tokenizer()
                .encode(needle_txt.as_str(), false)
                .map_err(|e| anyhow::anyhow!("encode needle: {e}"))?
                .get_ids()
                .to_vec();
            let q_ids = model
                .content_tokenizer()
                .encode(query_txt.as_str(), false)
                .map_err(|e| anyhow::anyhow!("encode query: {e}"))?
                .get_ids()
                .to_vec();
            let mut seq = Vec::with_capacity(3072 + n_ids.len() + q_ids.len());
            seq.extend_from_slice(&hay_ids[..depth]);
            seq.extend_from_slice(&n_ids);
            seq.extend_from_slice(&hay_ids[depth..]);
            seq.extend_from_slice(&q_ids);
            needle_prompts.push((seq, wi, di));
        }
    }

    for pol in &policies {
        let mut fc_hits = 0usize;
        let mut exact_hits = 0usize;
        let mut by_depth = [0usize; 3];
        let mut nll_sum = 0.0f64;

        for (seq, true_wi, di) in &needle_prompts {
            session.reset();
            session.set_kv_share(pol.pairs.clone());
            let logits = if let Some(w) = pol.fresh_window {
                if !pol.pairs.is_empty() && seq.len() > w {
                    let sw = seq.len() - w;
                    let _ = session.append(&seq[..sw], Rows::Last)?;
                    for &(dst, src) in &pol.pairs {
                        session.copy_kv_from(dst, src)?;
                    }
                    session.set_kv_share(vec![]);
                    session.append(&seq[sw..], Rows::Last)?
                } else {
                    session.append(seq, Rows::Last)?
                }
            } else {
                session.append(seq, Rows::Last)?
            };
            let row = logits.row(0);
            let true_tok = word_ids[*true_wi];
            let (nll, argmax) = row_nll_and_argmax(row, true_tok);
            nll_sum += nll;
            if argmax == true_tok {
                exact_hits += 1;
            }
            let best_fc = word_ids
                .iter()
                .enumerate()
                .max_by(|a, b| row[*a.1 as usize].partial_cmp(&row[*b.1 as usize]).unwrap())
                .map(|(idx, _)| idx)
                .unwrap();
            if best_fc == *true_wi {
                fc_hits += 1;
                by_depth[*di] += 1;
            }
        }
        println!(
            "  {:<26} (KV-{:4.1}%) | 4-way {:2}/12 (E:{}/4 M:{}/4 L:{}/4) | ExactTop1 {:2}/12 | TargetNLL {:6.4}",
            pol.name,
            pol.kv_saved_pct,
            fc_hits,
            by_depth[0],
            by_depth[1],
            by_depth[2],
            exact_hits,
            nll_sum / (needle_prompts.len() as f64)
        );
        std::io::stdout().flush().ok();
    }

    println!("\n=== KV_SHARE_PROBE_COMPLETE in {:.1}s ===", t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nll_and_kv_compare_exact() {
        let logits = vec![0.0f32, 2.0, 0.0];
        let (nll, arg) = row_nll_and_argmax(&logits, 1);
        assert_eq!(arg, 1);
        let expected = (2.0 + (2.0 * (-2.0f64).exp() + 1.0).ln()) - 2.0;
        assert!((nll - expected).abs() < 1e-6);

        let a = vec![1.0, 0.0, 0.0, 1.0];
        let b = vec![1.0, 0.0, 0.0, 1.0];
        let (cos, minc, l2) = compare_kv_mats(&a, &b, 2, 2, true);
        assert!((cos - 1.0).abs() < 1e-9);
        assert!((minc - 1.0).abs() < 1e-9);
        assert!(l2 < 1e-9);
    }
}
