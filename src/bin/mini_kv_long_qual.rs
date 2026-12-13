//! Isolated zero-sampling long-context qualification for Inkling 2 Mini quantized global KV
//! (`KvFormat::Nvfp4` = token-block-16 `V^T` NVFP4 SageAttention3) up to the full 1M context window.
//!
//! Strictly non-sampling (zero generated tokens, synthetic nobody's-text telemetry corpus):
//! - Measures full-process memory (`VmRSS`, `VmHWM`, `RssAnon`, `RssFile`, `VmSwap`, host `MemAvailable`)
//!   alongside `session.global_kv_bytes()` and `session.sliding_kv_bytes()`.
//! - Runs a 64K `KvFormat::Bf16` anchor first, drops it, then grows one `KvFormat::Nvfp4` session
//!   monotonically through `64K -> 128K -> 256K -> 512K -> 786,432 (3/4 wake) -> 1,048,064 (1M)`.
//! - At each checkpoint, scores ALL needles planted so far via revocable `append_tapped` + `retract(1)`
//!   (zero cross-checkpoint answer leakage; also exercises `retract` at every length), plus a neutral
//!   continuation perplexity check and 32 teacher-forced single-token `decode()` timing steps.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::KvFormat;
use mary::models::inkling2_loop::schedule::Schedule;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession, Rows, TapPoints};
use triblespace::prelude::Id;

struct MemSnap {
    vm_rss_kib: u64,
    vm_hwm_kib: u64,
    rss_anon_kib: u64,
    rss_file_kib: u64,
    vm_swap_kib: u64,
    mem_avail_kib: u64,
    mem_free_kib: u64,
}

fn parse_kib_field(text: &str, key: &str) -> u64 {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            if let Some(num) = rest.split_whitespace().next() {
                if let Ok(v) = num.parse::<u64>() {
                    return v;
                }
            }
        }
    }
    0
}

fn read_mem() -> MemSnap {
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    MemSnap {
        vm_rss_kib: parse_kib_field(&status, "VmRSS:"),
        vm_hwm_kib: parse_kib_field(&status, "VmHWM:"),
        rss_anon_kib: parse_kib_field(&status, "RssAnon:"),
        rss_file_kib: parse_kib_field(&status, "RssFile:"),
        vm_swap_kib: parse_kib_field(&status, "VmSwap:"),
        mem_avail_kib: parse_kib_field(&meminfo, "MemAvailable:"),
        mem_free_kib: parse_kib_field(&meminfo, "MemFree:"),
    }
}

fn print_mem(tag: &str, global_kv: usize, sliding_kv: usize) -> MemSnap {
    let m = read_mem();
    println!(
        "MEM tag={} rss_mib={:.1} hwm_mib={:.1} anon_mib={:.1} file_mib={:.1} swap_mib={:.1} avail_gib={:.2} free_gib={:.2} global_kv_mib={:.2} sliding_kv_mib={:.2}",
        tag,
        m.vm_rss_kib as f64 / 1024.0,
        m.vm_hwm_kib as f64 / 1024.0,
        m.rss_anon_kib as f64 / 1024.0,
        m.rss_file_kib as f64 / 1024.0,
        m.vm_swap_kib as f64 / 1024.0,
        m.mem_avail_kib as f64 / (1024.0 * 1024.0),
        m.mem_free_kib as f64 / (1024.0 * 1024.0),
        global_kv as f64 / (1024.0 * 1024.0),
        sliding_kv as f64 / (1024.0 * 1024.0),
    );
    let _ = std::io::stdout().flush();
    m
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = logits.iter().map(|&x| ((x - max_v) as f64).exp()).sum();
    let lse = max_v as f64 + sum_exp.ln();
    logits.iter().map(|&x| (x as f64 - lse) as f32).collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[derive(Clone)]
struct NeedleSpec {
    name: &'static str,
    target_pos: usize,
    fact_line: &'static str,
    query_prefix: &'static str,
    answer: &'static str,
}

const NEEDLES: &[NeedleSpec] = &[
    NeedleSpec {
        name: "N01_003K",
        target_pos: 3_200,
        fact_line: "Archive notice N01: sector north-four records calibration token KESTREL-4192 and valve setting 73.\n",
        query_prefix: "\nSummary check: Sector north-four calibration token is",
        answer: " KESTREL-4192",
    },
    NeedleSpec {
        name: "N02_019K",
        target_pos: 19_000,
        fact_line: "Archive notice N02: sector east-nine records calibration token OSPREY-8635 and valve setting 19.\n",
        query_prefix: "\nSummary check: Sector east-nine calibration token is",
        answer: " OSPREY-8635",
    },
    NeedleSpec {
        name: "N03_035K",
        target_pos: 35_000,
        fact_line: "Archive notice N03: sector south-two records calibration token FALCON-2074 and valve setting 58.\n",
        query_prefix: "\nSummary check: Sector south-two calibration token is",
        answer: " FALCON-2074",
    },
    NeedleSpec {
        name: "N04_051K",
        target_pos: 51_000,
        fact_line: "Archive notice N04: sector west-six records calibration token HARRIER-9518 and valve setting 42.\n",
        query_prefix: "\nSummary check: Sector west-six calibration token is",
        answer: " HARRIER-9518",
    },
    NeedleSpec {
        name: "N05_096K",
        target_pos: 96_000,
        fact_line: "Archive notice N05: sector amber-seven records calibration token MERLIN-6341 and valve setting 61.\n",
        query_prefix: "\nSummary check: Sector amber-seven calibration token is",
        answer: " MERLIN-6341",
    },
    NeedleSpec {
        name: "N06_192K",
        target_pos: 192_000,
        fact_line: "Archive notice N06: sector cobalt-three records calibration token SPARROW-1789 and valve setting 28.\n",
        query_prefix: "\nSummary check: Sector cobalt-three calibration token is",
        answer: " SPARROW-1789",
    },
    NeedleSpec {
        name: "N07_320K",
        target_pos: 320_000,
        fact_line: "Archive notice N07: sector cedar-eight records calibration token PEREGRINE-5026 and valve setting 84.\n",
        query_prefix: "\nSummary check: Sector cedar-eight calibration token is",
        answer: " PEREGRINE-5026",
    },
    NeedleSpec {
        name: "N08_448K",
        target_pos: 448_000,
        fact_line: "Archive notice N08: sector granite-five records calibration token GOSHAWK-7413 and valve setting 37.\n",
        query_prefix: "\nSummary check: Sector granite-five calibration token is",
        answer: " GOSHAWK-7413",
    },
    NeedleSpec {
        name: "N09_600K",
        target_pos: 600_000,
        fact_line: "Archive notice N09: sector harbor-one records calibration token BUZZARD-3890 and valve setting 95.\n",
        query_prefix: "\nSummary check: Sector harbor-one calibration token is",
        answer: " BUZZARD-3890",
    },
    NeedleSpec {
        name: "N10_740K",
        target_pos: 740_000,
        fact_line: "Archive notice N10: sector meadow-ten records calibration token CONDOR-8154 and valve setting 14.\n",
        query_prefix: "\nSummary check: Sector meadow-ten calibration token is",
        answer: " CONDOR-8154",
    },
    NeedleSpec {
        name: "N11_880K",
        target_pos: 880_000,
        fact_line: "Archive notice N11: sector ridge-twelve records calibration token VULTURE-2967 and valve setting 66.\n",
        query_prefix: "\nSummary check: Sector ridge-twelve calibration token is",
        answer: " VULTURE-2967",
    },
    NeedleSpec {
        name: "N12_1000K",
        target_pos: 1_000_000,
        fact_line: "Archive notice N12: sector valley-eleven records calibration token EAGLE-6405 and valve setting 51.\n",
        query_prefix: "\nSummary check: Sector valley-eleven calibration token is",
        answer: " EAGLE-6405",
    },
];

struct EncodedNeedle {
    name: &'static str,
    planted_pos: usize,
    query_prefix: &'static str,
    answer: &'static str,
    eval_ids: Vec<u32>,
    ans_start: usize,
    ans_end: usize,
}

fn encode_joined_eval(
    model: &MiniModel,
    query_prefix: &str,
    answer: &str,
) -> Result<(Vec<u32>, usize, usize)> {
    let prefix_ids = encode_str(model, query_prefix)?;
    let prefix_ans_ids = encode_str(model, &format!("{query_prefix}{answer}"))?;
    let full_ids = encode_str(model, &format!("{query_prefix}{answer}.\n"))?;
    ensure!(
        prefix_ans_ids.starts_with(&prefix_ids) && full_ids.starts_with(&prefix_ans_ids),
        "BPE boundary mismatch for prefix={query_prefix:?} answer={answer:?}"
    );
    let ans_start = prefix_ids.len();
    let ans_end = prefix_ans_ids.len();
    ensure!(
        ans_start >= 1 && ans_end > ans_start && full_ids.len() <= 64,
        "joined eval len {} (ans {}..{}) out of Rows::Tail(64) bounds",
        full_ids.len(),
        ans_start,
        ans_end
    );
    Ok((full_ids, ans_start, ans_end))
}

fn encode_str(model: &MiniModel, s: &str) -> Result<Vec<u32>> {
    let enc = model
        .content_tokenizer()
        .encode(s, false)
        .map_err(|e| anyhow::anyhow!("encode: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

struct LongCorpus {
    tokens: Vec<u32>,
    needles: Vec<EncodedNeedle>,
    neutral_eval_ids: Vec<u32>,
    decode_ids: Vec<u32>,
}

fn build_long_corpus(model: &MiniModel, max_len: usize) -> Result<LongCorpus> {
    let mut tokens = Vec::with_capacity(max_len + 256);
    tokens.extend(encode_str(
        model,
        "Technical telemetry log for synthetic numerical long-context verification.\n",
    )?);

    let mut planted = vec![false; NEEDLES.len()];
    let mut encoded_needles = Vec::new();
    let mut block_idx = 0usize;

    while tokens.len() < max_len {
        for (i, n) in NEEDLES.iter().enumerate() {
            if !planted[i] && tokens.len() >= n.target_pos && n.target_pos + 256 < max_len {
                let planted_pos = tokens.len();
                tokens.extend(encode_str(model, n.fact_line)?);
                planted[i] = true;

                let (eval_ids, ans_start, ans_end) =
                    encode_joined_eval(model, n.query_prefix, n.answer)?;
                encoded_needles.push(EncodedNeedle {
                    name: n.name,
                    planted_pos,
                    query_prefix: n.query_prefix,
                    answer: n.answer,
                    eval_ids,
                    ans_start,
                    ans_end,
                });
            }
        }
        let para = format!(
            "Entry {:06}: pump manifold {} measured flow {:.2} L/s, inlet pressure {} kPa, outlet temperature {:.1} C, nominal status confirmed.\n",
            block_idx,
            (block_idx % 17) + 1,
            12.35 + ((block_idx * 7) % 41) as f32 * 0.13,
            310 + ((block_idx * 13) % 97),
            21.4 + ((block_idx * 5) % 29) as f32 * 0.2,
        );
        tokens.extend(encode_str(model, &para)?);
        block_idx += 1;
    }
    tokens.truncate(max_len);

    // Neutral continuation check (<= 64 tokens, zero needle/sector words).
    let neutral_eval_ids = encode_str(
        model,
        "\nSubsequent maintenance checks inspect pressure transducers, confirm steady thermal balance across pump stations, and log baseline telemetry counts before standby.\n",
    )?;
    ensure!(
        neutral_eval_ids.len() >= 10 && neutral_eval_ids.len() <= 64,
        "neutral_eval_ids len {} out of bounds",
        neutral_eval_ids.len()
    );

    // 32 teacher-forced decode tokens (neutral, zero needle/sector words).
    let mut decode_ids = Vec::new();
    while decode_ids.len() < 32 {
        decode_ids.extend(encode_str(
            model,
            "Periodic verification heartbeat: manifold pressure and flow readings remain nominal.\n",
        )?);
    }
    decode_ids.truncate(32);

    Ok(LongCorpus {
        tokens,
        needles: encoded_needles,
        neutral_eval_ids,
        decode_ids,
    })
}

fn score_eval_sequence(
    session: &mut MiniSession,
    taps: &TapPoints,
    tag: &str,
    name: &str,
    eval_ids: &[u32],
    ans_start: usize,
    ans_end: usize,
) -> Result<(f64, usize, usize, bool, Vec<usize>)> {
    let p_before = session.position();
    let (logits, _t) = session.append_tapped(eval_ids, Rows::Tail(eval_ids.len()), taps, true)?;
    let mut n_sum = 0.0f64;
    let mut n_hits = 0usize;
    let mut first_hit = false;
    let mut missed = Vec::new();
    let n_cnt = ans_end - ans_start;
    for (rel_idx, k) in (ans_start..ans_end).enumerate() {
        let pred = logits.row(k - 1);
        let target = eval_ids[k] as usize;
        let lp = log_softmax(pred);
        n_sum += -(lp[target] as f64);
        if argmax(pred) == target {
            n_hits += 1;
            if rel_idx == 0 {
                first_hit = true;
            }
        } else {
            missed.push(rel_idx);
        }
    }
    session.retract(1)?;
    ensure!(
        session.position() == p_before + 1,
        "{tag}: {name} retract mismatch: got {}, expected {}",
        session.position(),
        p_before + 1
    );
    Ok((n_sum, n_hits, n_cnt, first_hit, missed))
}

fn evaluate_checkpoint(
    model: &MiniModel,
    session: &mut MiniSession,
    taps: &TapPoints,
    corpus: &LongCorpus,
    cursor_fed: usize,
    tag: &str,
    target_pos: usize,
    prefill_elapsed_s: f64,
    last_chunk_ms: f64,
) -> Result<()> {
    let pos_at_ckpt = session.position();
    print_mem(
        &format!("{tag}_pre_eval"),
        session.global_kv_bytes(),
        session.sliding_kv_bytes(),
    );

    // 1. Neutral continuation NLL via revocable append_tapped + retract(1).
    let pos0 = session.position();
    let (n_logits, _n_taps) = session.append_tapped(
        &corpus.neutral_eval_ids,
        Rows::Tail(corpus.neutral_eval_ids.len()),
        taps,
        true,
    )?;
    let mut eval_nll_sum = 0.0f64;
    let n_eval_scored = corpus.neutral_eval_ids.len() - 1;
    for k in 1..corpus.neutral_eval_ids.len() {
        let lp = log_softmax(n_logits.row(k - 1));
        eval_nll_sum += -(lp[corpus.neutral_eval_ids[k] as usize] as f64);
    }
    let neutral_nll = eval_nll_sum / n_eval_scored as f64;
    session.retract(1)?;
    ensure!(
        session.position() == pos0 + 1,
        "{tag}: neutral eval retract mismatch: got {}, expected {}",
        session.position(),
        pos0 + 1
    );

    // 2. Score every needle planted before this checkpoint via joined-BPE revocable append_tapped + retract(1),
    // plus a swapped-code contrastive control under the identical prefix.
    let active_needles: Vec<&EncodedNeedle> = corpus
        .needles
        .iter()
        .filter(|n| n.planted_pos + 64 < cursor_fed)
        .collect();
    let mut total_needle_nll = 0.0f64;
    let mut total_needle_hits = 0usize;
    let mut total_needle_toks = 0usize;
    let mut exact_ans_hits = 0usize;
    let mut first_tok_hits = 0usize;
    let mut contrast_wins = 0usize;
    let mut contrast_margin_sum = 0.0f64;
    let mut per_needle_parts = Vec::new();
    for (idx, needle) in active_needles.iter().enumerate() {
        let (n_sum, n_hits, n_cnt, first_hit, missed) = score_eval_sequence(
            session,
            taps,
            tag,
            needle.name,
            &needle.eval_ids,
            needle.ans_start,
            needle.ans_end,
        )?;
        let mean_correct = n_sum / n_cnt as f64;
        if n_hits == n_cnt {
            exact_ans_hits += 1;
        }
        if first_hit {
            first_tok_hits += 1;
        }
        total_needle_nll += n_sum;
        total_needle_hits += n_hits;
        total_needle_toks += n_cnt;

        let swapped = active_needles[(idx + 1) % active_needles.len()];
        let (swap_ids, swap_s, swap_e) =
            encode_joined_eval(model, needle.query_prefix, swapped.answer)?;
        // `retract(1)` from the correct-needle pass above retained `eval_ids[0]` (leading '\n').
        // Drop the matching leading token on `swap_ids` so both passes see the exact same prefix.
        ensure!(
            swap_s > 1 && swap_ids[0] == needle.eval_ids[0],
            "{tag}: swapped prefix leading token mismatch for {}",
            needle.name
        );
        let (s_sum, _s_hits, s_cnt, _sf, _sm) = score_eval_sequence(
            session,
            taps,
            tag,
            &format!("{}_swap", needle.name),
            &swap_ids[1..],
            swap_s - 1,
            swap_e - 1,
        )?;
        let mean_swap = s_sum / s_cnt as f64;
        let margin = mean_swap - mean_correct;
        if mean_correct < mean_swap {
            contrast_wins += 1;
        }
        contrast_margin_sum += margin;

        per_needle_parts.push(format!(
            "{}@{}:{}/{}(f={},miss={:?},nll={:.3},swap={:.3})",
            needle.name,
            needle.planted_pos,
            n_hits,
            n_cnt,
            if first_hit { 1 } else { 0 },
            missed,
            mean_correct,
            mean_swap,
        ));
    }
    let needle_mean_nll = total_needle_nll / total_needle_toks.max(1) as f64;
    let n_active = active_needles.len();
    let mean_contrast_margin = contrast_margin_sum / n_active.max(1) as f64;

    // 3. 32 teacher-forced single-token decode steps (neutral filler, zero needle words).
    let mut prev_logit = session
        .append(&corpus.decode_ids[..1], Rows::Last)?
        .last()
        .to_vec();
    let mut dec_nll_sum = 0.0f64;
    let t_dec = Instant::now();
    for &tid in &corpus.decode_ids[1..] {
        let lp = log_softmax(&prev_logit);
        dec_nll_sum += -(lp[tid as usize] as f64);
        let l = session.decode(tid)?;
        prev_logit = l.last().to_vec();
    }
    let dec_steps = corpus.decode_ids.len() - 1;
    let dec_total_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let dec_ms_tok = dec_total_ms / dec_steps as f64;
    let dec_tok_s = 1000.0 / dec_ms_tok;
    let dec_mean_nll = dec_nll_sum / dec_steps as f64;

    let mem = print_mem(
        &format!("{tag}_post_dec"),
        session.global_kv_bytes(),
        session.sliding_kv_bytes(),
    );
    println!(
        "CKPT tag={} fmt={:?} target_pos={} actual_pos={} prefill_cumul_s={:.2} avg_prefill_tok_s={:.1} last_chunk_ms={:.1} dec_ms_tok={:.2} dec_tok_s={:.2} dec_nll={:.4} neutral_nll={:.4} needle_nll={:.4} needle_top1={}/{} exact_ans={}/{} first_tok={}/{} contrast={}/{} margin={:+.3} global_kv_mib={:.2} rss_mib={:.1} anon_mib={:.1} avail_gib={:.2} needles=[{}]",
        tag,
        session.global_kv_format(),
        target_pos,
        pos_at_ckpt,
        prefill_elapsed_s,
        pos_at_ckpt as f64 / prefill_elapsed_s.max(1e-6),
        last_chunk_ms,
        dec_ms_tok,
        dec_tok_s,
        dec_mean_nll,
        neutral_nll,
        needle_mean_nll,
        total_needle_hits,
        total_needle_toks,
        exact_ans_hits,
        n_active,
        first_tok_hits,
        n_active,
        contrast_wins,
        n_active,
        mean_contrast_margin,
        session.global_kv_bytes() as f64 / (1024.0 * 1024.0),
        mem.vm_rss_kib as f64 / 1024.0,
        mem.rss_anon_kib as f64 / 1024.0,
        mem.mem_avail_kib as f64 / (1024.0 * 1024.0),
        per_needle_parts.join(", "),
    );
    let _ = std::io::stdout().flush();
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(
        args.len() >= 4,
        "usage: {} <pile> <collection> <root> [--checkpoints 65536,131072,262144,524288,786432,1048064] [--bf16-anchor 65536] [--chunk 4096] [--min-avail-gib 34]",
        args[0]
    );
    let pile = Path::new(&args[1]);
    let collection = parse_collection_handle(&args[2]).context("parse collection")?;
    let root = Id::from_hex(&args[3]).context("parse root")?;

    let mut checkpoints: Vec<usize> = vec![65_536, 131_072, 262_144, 524_288, 786_432, 1_048_064];
    let mut bf16_anchor: usize = 65_536;
    let mut chunk_size: usize = 4_096;
    let mut min_avail_gib: f64 = 34.0;

    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--checkpoints" => {
                i += 1;
                checkpoints = args[i]
                    .split(',')
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<std::result::Result<_, _>>()?;
            }
            "--bf16-anchor" => {
                i += 1;
                bf16_anchor = args[i].parse()?;
            }
            "--chunk" => {
                i += 1;
                chunk_size = args[i].parse()?;
            }
            "--min-avail-gib" => {
                i += 1;
                min_avail_gib = args[i].parse()?;
            }
            other => anyhow::bail!("unknown arg: {other}"),
        }
        i += 1;
    }
    checkpoints.sort_unstable();
    let max_ckpt = *checkpoints.last().context("empty checkpoints")?;

    print_mem("START", 0, 0);
    let t_open = Instant::now();
    let model = Arc::new(MiniModel::open(pile, collection, root)?);
    println!(
        "MODEL_OPENED ms={:.1} vocab={} hidden={} num_layers={} max_len={}",
        t_open.elapsed().as_secs_f64() * 1000.0,
        model.vocab(),
        model.config().hidden_size,
        model.config().num_hidden_layers,
        model.config().model_max_length,
    );
    print_mem("MODEL_OPENED", 0, 0);

    let n_visits = Schedule::of(model.config()).visits().len();
    let taps = TapPoints::new(model.config(), &[n_visits])?;

    let t_corp = Instant::now();
    let corpus = build_long_corpus(&model, max_ckpt.max(bf16_anchor))?;
    println!(
        "CORPUS_BUILT ms={:.1} tokens={} needles={} neutral_eval={} decode_ids={}",
        t_corp.elapsed().as_secs_f64() * 1000.0,
        corpus.tokens.len(),
        corpus.needles.len(),
        corpus.neutral_eval_ids.len(),
        corpus.decode_ids.len(),
    );

    // Short warmup so CUDA JIT/caches are warm before timing.
    for fmt in [KvFormat::Bf16, KvFormat::Nvfp4] {
        let mut ws = MiniSession::with_global_kv_format(Arc::clone(&model), fmt);
        ws.append(&corpus.tokens[..4096], Rows::Last)?;
        ws.decode(corpus.decode_ids[0])?;
    }
    print_mem("WARMUP_DONE", 0, 0);

    // Optional BF16 anchor at bf16_anchor (e.g. 64K), then dropped cleanly before NVFP4 long sweep.
    if bf16_anchor > 0 {
        let mut bf_sess = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Bf16);
        let t0 = Instant::now();
        let mut last_ms = 0.0;
        for chunk in corpus.tokens[..bf16_anchor].chunks(chunk_size) {
            let tc = Instant::now();
            bf_sess.append(chunk, Rows::Last)?;
            last_ms = tc.elapsed().as_secs_f64() * 1000.0;
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        evaluate_checkpoint(
            &model,
            &mut bf_sess,
            &taps,
            &corpus,
            bf16_anchor,
            &format!("bf16_{bf16_anchor}"),
            bf16_anchor,
            elapsed_s,
            last_ms,
        )?;
        drop(bf_sess);
        print_mem("BF16_DROPPED", 0, 0);
    }

    // Monotonic NVFP4 V^T sweep across all checkpoints.
    let mut sess = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let mut cursor = 0usize;
    let mut prefill_elapsed_s = 0.0f64;
    let mut last_chunk_ms = 0.0f64;
    let mut chunks_done = 0usize;

    for &ckpt in &checkpoints {
        while cursor < ckpt {
            let mem = read_mem();
            let avail_gib = mem.mem_avail_kib as f64 / (1024.0 * 1024.0);
            if avail_gib < min_avail_gib {
                println!(
                    "MEM_GUARD_STOP pos={} next_ckpt={} avail_gib={:.2} min_avail_gib={:.2}",
                    sess.position(),
                    ckpt,
                    avail_gib,
                    min_avail_gib
                );
                let _ = std::io::stdout().flush();
                return Ok(());
            }
            // Account for small token advances from prior checkpoint eval/decode (keep session.position() <= ckpt).
            let remaining_to_ckpt = ckpt.saturating_sub(sess.position());
            if remaining_to_ckpt == 0 {
                cursor = ckpt;
                break;
            }
            let take = chunk_size.min(remaining_to_ckpt).min(corpus.tokens.len() - cursor);
            if take == 0 {
                break;
            }
            let tc = Instant::now();
            sess.append(&corpus.tokens[cursor..cursor + take], Rows::Last)?;
            let dt_s = tc.elapsed().as_secs_f64();
            prefill_elapsed_s += dt_s;
            last_chunk_ms = dt_s * 1000.0;
            cursor += take;
            chunks_done += 1;

            if chunks_done % 16 == 0 {
                let m = read_mem();
                println!(
                    "PROGRESS pos={} cursor={} last_chunk_ms={:.1} prefill_cumul_s={:.1} global_kv_mib={:.1} rss_mib={:.1} avail_gib={:.2}",
                    sess.position(),
                    cursor,
                    last_chunk_ms,
                    prefill_elapsed_s,
                    sess.global_kv_bytes() as f64 / (1024.0 * 1024.0),
                    m.vm_rss_kib as f64 / 1024.0,
                    m.mem_avail_kib as f64 / (1024.0 * 1024.0),
                );
                let _ = std::io::stdout().flush();
            }
        }
        evaluate_checkpoint(
            &model,
            &mut sess,
            &taps,
            &corpus,
            cursor,
            &format!("nvfp4_{ckpt}"),
            ckpt,
            prefill_elapsed_s,
            last_chunk_ms,
        )?;
    }

    println!("LONG_CTX_QUAL_DONE");
    Ok(())
}
