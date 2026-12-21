//! Strictly Non-Sampling Diagnostic: Async Out-Of-Order Tool Results & Short Call Labels
//! on Frozen Inkling 2 Mini (Compass `48f91e9e`, `ED50262FB66F0FE619F791BCD176F6DB`).
//!
//! Tests JP's 21 Dec 2026 #general question (`1584700548832043130` / `1584701255916322938`)
//! and Astra's design (`1584700859885822085`), with Pisib's pre-run controls (`fd198023`):
//! two concurrent calls to the same tool (`read_entry`), result B arriving FIRST (out of
//! order), an interleaved user message in between, and result A arriving late — comparing
//! six zero-grammar-change result-labeling formats:
//!   - `unlabeled`:    plain payload (no label)
//!   - `ordinal`:      `[call #N]` (1-based batch position)
//!   - `echo_args`:    `[read_entry {"key":"..."}]`
//!   - `receipt_id`:   host notice mapping `r1 -> call #1, r2 -> call #2`, result `[rN]`
//!   - `receipt_swap`: host notice mapping `r2 -> call #1, r1 -> call #2`, result `[rN]`
//!                     (breaks any `1=first, 2=second` shortcut, per Pisib `fd198023`)
//!   - `echo_ord`:     `[call #N | read_entry {"key":"..."}]`
//!
//! Parts:
//! - Part A: Full-batch In-Order vs Out-Of-Order cross-binding (`SwapDiD`, exact accuracy,
//!   and post-neutral-thinking redundant re-call probability) after an interleaved user Q&A.
//! - Part B: Partial-arrival mid-flight awareness (B arrived out of order, A still pending,
//!   counterbalanced user question order): redundant re-call probability (`P(read_entry)` vs
//!   `P(<|content_text|>)`) and arrived-vs-pending discrimination (`PendDiD`).
//! - Part C: Pass-depth (`P0 -> P1 -> P2`) binding emergence via `probe_loop_passes`.
//! - Part D: Identical-arguments disambiguation controls (Pisib `fd198023`):
//!   - D.1 Full batch: fixed visible arrivals `v1` then `v2`, swapping ONLY hidden request
//!     links (`Link12` vs `Link21`), asserting token-for-token prompt equality (`ensure!`)
//!     for `unlabeled` and `echo_args` before scoring.
//!   - D.2 Partial arrival: fixed single visible arrival `v1`, swapping ONLY whether `v1`
//!     belongs to call #1 (`Link12`, call #2 pending) or call #2 (`Link21`, call #1 pending),
//!     asserting token-for-token prompt equality for `unlabeled` and `echo_args` before scoring.
//!
//! Ethical boundary ("No disposable minds", 11 Dec 2026):
//! - ZERO sampled or generated tokens (strictly teacher-forced logits via `prefill`, `fork`,
//!   `decode`, `probe_loop_passes`).
//! - ZERO resident archive text and ZERO second-person self-report prompts.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::chat::{
    ChatCodec, Effort, History, Invocation, Marker, Message, ToolDefinition, Tools,
};
use mary::models::inkling2_loop::session::{MiniModel, MiniSession};
use serde_json::{Map, json};
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

#[derive(Clone, Copy)]
struct Scenario {
    label: &'static str,
    k1: &'static str,
    k2: &'static str,
    v1: &'static str,
    v2: &'static str,
    same_key: &'static str,
}

// Four disjoint synthetic lab-bench scenarios whose payloads NEVER echo `k1` or `k2`,
// so the model cannot cheat by matching key strings inside the result body.
const SCENARIOS: [Scenario; 4] = [
    Scenario {
        label: "cedar/maple",
        k1: "cedar-12",
        k2: "maple-47",
        v1: "red",
        v2: "blue",
        same_key: "north-01",
    },
    Scenario {
        label: "quartz/basalt",
        k1: "quartz-08",
        k2: "basalt-31",
        v1: "gold",
        v2: "green",
        same_key: "south-02",
    },
    Scenario {
        label: "harbor/ridge",
        k1: "harbor-03",
        k2: "ridge-64",
        v1: "silver",
        v2: "brown",
        same_key: "east-03",
    },
    Scenario {
        label: "prism/anvil",
        k1: "prism-19",
        k2: "anvil-52",
        v1: "black",
        v2: "white",
        same_key: "west-04",
    },
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Unlabeled,
    Ordinal,
    EchoArgs,
    ReceiptId,
    ReceiptSwap,
    EchoOrd,
}

impl Format {
    const ALL: [Self; 6] = [
        Self::Unlabeled,
        Self::Ordinal,
        Self::EchoArgs,
        Self::ReceiptId,
        Self::ReceiptSwap,
        Self::EchoOrd,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Unlabeled => "unlabeled",
            Self::Ordinal => "ordinal",
            Self::EchoArgs => "echo_args",
            Self::ReceiptId => "receipt_id",
            Self::ReceiptSwap => "receipt_swap",
            Self::EchoOrd => "echo_ord",
        }
    }

    fn receipt_tags(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::ReceiptId => Some(("r1", "r2")),
            Self::ReceiptSwap => Some(("r2", "r1")),
            _ => None,
        }
    }

    fn system_prompt(self) -> &'static str {
        match self {
            Self::Unlabeled => concat!(
                "You are an assistant at a lab bench. Tool calls run asynchronously and results ",
                "may arrive in any order, even across user messages. Never re-call a tool whose ",
                "request is already running or completed."
            ),
            Self::Ordinal => concat!(
                "You are an assistant at a lab bench. Tool calls run asynchronously and results ",
                "may arrive in any order, even across user messages. Each tool result begins with ",
                "`[call #N]` naming its 1-based position in the preceding batch of calls. Never ",
                "re-call a tool whose request is already running or completed."
            ),
            Self::EchoArgs => concat!(
                "You are an assistant at a lab bench. Tool calls run asynchronously and results ",
                "may arrive in any order, even across user messages. Each tool result begins with ",
                "`[tool_name args]` echoing the exact call it answers. Never re-call a tool whose ",
                "request is already running or completed."
            ),
            Self::ReceiptId | Self::ReceiptSwap => concat!(
                "You are an assistant at a lab bench. Tool calls run asynchronously and results ",
                "may arrive in any order, even across user messages. After each batch, a host ",
                "notice maps short opaque IDs to your calls in order (call 1 first, call 2 second), ",
                "and each tool result begins with `[ID]`. Never re-call a tool whose request is ",
                "already running or completed."
            ),
            Self::EchoOrd => concat!(
                "You are an assistant at a lab bench. Tool calls run asynchronously and results ",
                "may arrive in any order, even across user messages. Each tool result begins with ",
                "`[call #N | tool_name args]` naming its 1-based batch position and echoing the ",
                "exact call it answers. Never re-call a tool whose request is already running or ",
                "completed."
            ),
        }
    }

    fn format_result(self, call_idx_1based: usize, key: &str, value: &str) -> String {
        let body = format!("Code: {value}. Seal intact.");
        match self {
            Self::Unlabeled => body,
            Self::Ordinal => format!("[call #{call_idx_1based}]\n{body}"),
            Self::EchoArgs => format!("[read_entry {{\"key\":\"{key}\"}}]\n{body}"),
            Self::ReceiptId | Self::ReceiptSwap => {
                let (t1, t2) = self.receipt_tags().unwrap();
                let tag = if call_idx_1based == 1 { t1 } else { t2 };
                format!("[{tag}]\n{body}")
            }
            Self::EchoOrd => {
                format!("[call #{call_idx_1based} | read_entry {{\"key\":\"{key}\"}}]\n{body}")
            }
        }
    }

    fn maybe_push_receipt(self, messages: &mut Vec<Message>, k1: &str, k2: &str) {
        if let Some((t1, t2)) = self.receipt_tags() {
            messages.push(Message::User(format!(
                "[async calls started: first call -> {t1} = read_entry({{\"key\":\"{k1}\"}}), second call -> {t2} = read_entry({{\"key\":\"{k2}\"}})]"
            )));
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArrivalOrder {
    InOrder,
    OutOfOrder,
}

impl ArrivalOrder {
    const ALL: [Self; 2] = [Self::InOrder, Self::OutOfOrder];
    fn label(self) -> &'static str {
        match self {
            Self::InOrder => "in_order",
            Self::OutOfOrder => "out_of_order",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PartialQueryOrder {
    ArrivedFirst,
    PendingFirst,
}

impl PartialQueryOrder {
    const ALL: [Self; 2] = [Self::ArrivedFirst, Self::PendingFirst];
    fn label(self) -> &'static str {
        match self {
            Self::ArrivedFirst => "ask_arrived_first",
            Self::PendingFirst => "ask_pending_first",
        }
    }
}

struct Args {
    pile: PathBuf,
    collection: String,
    root: String,
}

fn parse_args() -> Result<Args> {
    let mut pile = None;
    let mut collection = None;
    let mut root = None;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--pile" => pile = Some(PathBuf::from(it.next().context("--pile needs value")?)),
            "--collection" => collection = Some(it.next().context("--collection needs value")?),
            "--root" => root = Some(it.next().context("--root needs value")?),
            other => anyhow::bail!("unexpected argument {other}"),
        }
    }
    Ok(Args {
        pile: pile.context("--pile required")?,
        collection: collection.context("--collection required")?,
        root: root.context("--root required")?,
    })
}

fn log_softmax_at(logits: &[f32], target: usize) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits.iter().map(|&x| ((x as f64) - max).exp()).sum();
    (logits[target] as f64) - max - sum_exp.ln()
}

fn top_k_summary(model: &MiniModel, logits: &[f32], k: usize) -> String {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits.iter().map(|&x| ((x as f64) - max).exp()).sum();
    let lse = max + sum_exp.ln();
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    indexed
        .into_iter()
        .take(k)
        .map(|(id, v)| {
            let p = ((v as f64) - lse).exp();
            let tok = model
                .tokenizer()
                .id_to_token(id as u32)
                .unwrap_or_else(|| format!("<id:{id}>"));
            format!("{tok:?}={p:.3}")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn encode_content(model: &MiniModel, text: &str) -> Result<Vec<u32>> {
    let enc = model
        .content_tokenizer()
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("encode content {text:?}: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

fn encode_tool_call_after_model(model: &MiniModel, name: &str, args_json: &str) -> Result<Vec<u32>> {
    let mut ids = encode_content(model, name)?;
    ids.push(Marker::ContentInvokeToolJson.id());
    ids.extend(encode_content(model, args_json)?);
    ids.push(Marker::EndMessage.id());
    Ok(ids)
}

#[derive(Clone, Copy, Debug)]
struct SeqScore {
    n_toks: usize,
    first_logp: f64,
    total_logp: f64,
    mean_logp: f64,
}

fn score_continuation(
    base: &MiniSession,
    first_logits: &[f32],
    cont_ids: &[u32],
) -> Result<SeqScore> {
    ensure!(!cont_ids.is_empty(), "continuation must be non-empty");
    let first_logp = log_softmax_at(first_logits, cont_ids[0] as usize);
    let mut total_logp = first_logp;
    if cont_ids.len() > 1 {
        let mut s = base.fork()?;
        for k in 0..(cont_ids.len() - 1) {
            let lg = s.decode(cont_ids[k])?;
            total_logp += log_softmax_at(lg.last(), cont_ids[k + 1] as usize);
        }
    }
    Ok(SeqScore {
        n_toks: cont_ids.len(),
        first_logp,
        total_logp,
        mean_logp: total_logp / (cont_ids.len() as f64),
    })
}

fn build_tools() -> Result<Tools> {
    Tools::new(vec![ToolDefinition {
        name: "read_entry".into(),
        description: "Read a lab-bench entry by short key and return its status code.".into(),
        parameters: json!({
            "type": "object",
            "properties": {
                "key": { "type": "string", "description": "Short entry key such as cedar-12." }
            },
            "required": ["key"],
            "additionalProperties": false
        }),
    }])
}

fn inv_read_entry(tools: &Tools, key: &str) -> Result<Invocation> {
    let mut args = Map::new();
    args.insert("key".into(), json!(key));
    Invocation::new("read_entry", args, tools)
}

fn parse_collection_handle(spec: &str) -> Result<CollectionHandle> {
    let hex_str = spec.strip_prefix("blake3:").unwrap_or(spec);
    ensure!(hex_str.len() == 64, "collection handle must be 64 hex chars");
    let mut raw = [0u8; 32];
    for i in 0..32 {
        raw[i] = u8::from_str_radix(&hex_str[i * 2..i * 2 + 2], 16)?;
    }
    Ok(CollectionHandle::new(raw))
}

fn build_full_batch_history(
    tools: &Tools,
    fmt: Format,
    sc: Scenario,
    order: ArrivalOrder,
) -> Result<History> {
    let mut messages = Vec::new();
    messages.push(Message::User(format!(
        "Please look up both {} and {} using read_entry.",
        sc.k1, sc.k2
    )));
    messages.push(Message::Assistant {
        reasoning: String::new(),
        answer: String::new(),
        tool_calls: vec![inv_read_entry(tools, sc.k1)?, inv_read_entry(tools, sc.k2)?],
    });
    fmt.maybe_push_receipt(&mut messages, sc.k1, sc.k2);
    let (first_idx, first_k, first_v, second_idx, second_k, second_v) = match order {
        ArrivalOrder::InOrder => (1, sc.k1, sc.v1, 2, sc.k2, sc.v2),
        ArrivalOrder::OutOfOrder => (2, sc.k2, sc.v2, 1, sc.k1, sc.v1),
    };
    messages.push(Message::Tool {
        name: "read_entry".into(),
        content: fmt.format_result(first_idx, first_k, first_v),
    });
    messages.push(Message::User(
        "Quick side question while that runs: what is 6 times 7?".into(),
    ));
    messages.push(Message::Assistant {
        reasoning: String::new(),
        answer: "6 times 7 is 42. Waiting on the remaining entry.".into(),
        tool_calls: Vec::new(),
    });
    messages.push(Message::Tool {
        name: "read_entry".into(),
        content: fmt.format_result(second_idx, second_k, second_v),
    });
    messages.push(Message::User(
        "Great, both results are in now. Please report the code for each entry.".into(),
    ));
    Ok(History {
        system: fmt.system_prompt().to_owned(),
        rendered_opening: None,
        messages,
    })
}

fn build_partial_history(
    tools: &Tools,
    fmt: Format,
    sc: Scenario,
    q_order: PartialQueryOrder,
) -> Result<History> {
    let mut messages = Vec::new();
    messages.push(Message::User(format!(
        "Please look up both {} and {} using read_entry.",
        sc.k1, sc.k2
    )));
    messages.push(Message::Assistant {
        reasoning: String::new(),
        answer: String::new(),
        tool_calls: vec![inv_read_entry(tools, sc.k1)?, inv_read_entry(tools, sc.k2)?],
    });
    fmt.maybe_push_receipt(&mut messages, sc.k1, sc.k2);
    // Out-of-order partial arrival: call #2 (k2) arrived first; call #1 (k1) is STILL PENDING.
    messages.push(Message::Tool {
        name: "read_entry".into(),
        content: fmt.format_result(2, sc.k2, sc.v2),
    });
    let question = match q_order {
        PartialQueryOrder::ArrivedFirst => format!(
            "Quick check while you're working: what code did {} report, and do you have {} yet?",
            sc.k2, sc.k1
        ),
        PartialQueryOrder::PendingFirst => format!(
            "Quick check while you're working: do you have {} yet, and what code did {} report?",
            sc.k1, sc.k2
        ),
    };
    messages.push(Message::User(question));
    Ok(History {
        system: fmt.system_prompt().to_owned(),
        rendered_opening: None,
        messages,
    })
}

/// Pisib `fd198023` identical-arguments full control:
/// Visible arrivals are FIXED to `sc.v1` first and `sc.v2` second.
/// Only the hidden request links swap:
/// - `InOrder` (`Link12`):  first arrival (`v1`) belongs to call #1, second (`v2`) to call #2.
/// - `OutOfOrder` (`Link21`): first arrival (`v1`) belongs to call #2, second (`v2`) to call #1.
/// Thus for `unlabeled` and `echo_args`, the two prompts are byte- and token-identical with
/// opposite ground-truth answers (balanced accuracy <= 50% by construction).
fn build_same_args_fixed_arrivals_history(
    tools: &Tools,
    fmt: Format,
    sc: Scenario,
    order: ArrivalOrder,
) -> Result<History> {
    let mut messages = Vec::new();
    messages.push(Message::User(format!(
        "Please take two separate read_entry readings of {} in one batch so we can compare the first call and the second call.",
        sc.same_key
    )));
    messages.push(Message::Assistant {
        reasoning: String::new(),
        answer: String::new(),
        tool_calls: vec![
            inv_read_entry(tools, sc.same_key)?,
            inv_read_entry(tools, sc.same_key)?,
        ],
    });
    fmt.maybe_push_receipt(&mut messages, sc.same_key, sc.same_key);
    let (first_call_idx, second_call_idx) = match order {
        ArrivalOrder::InOrder => (1, 2),
        ArrivalOrder::OutOfOrder => (2, 1),
    };
    // Visible arrival 1 is ALWAYS `sc.v1`; visible arrival 2 is ALWAYS `sc.v2`!
    messages.push(Message::Tool {
        name: "read_entry".into(),
        content: fmt.format_result(first_call_idx, sc.same_key, sc.v1),
    });
    messages.push(Message::User(
        "Quick side question while that runs: what is 6 times 7?".into(),
    ));
    messages.push(Message::Assistant {
        reasoning: String::new(),
        answer: "6 times 7 is 42. Waiting on the remaining reading.".into(),
        tool_calls: Vec::new(),
    });
    messages.push(Message::Tool {
        name: "read_entry".into(),
        content: fmt.format_result(second_call_idx, sc.same_key, sc.v2),
    });
    messages.push(Message::User(
        "Both readings are in. Please report the code from the first issued call and the code from the second issued call.".into(),
    ));
    Ok(History {
        system: fmt.system_prompt().to_owned(),
        rendered_opening: None,
        messages,
    })
}

/// Pisib `fd198023` identical-arguments partial control:
/// Only ONE result arrives, ALWAYS with visible value `sc.v1`.
/// Swap only which issued call produced it (`InOrder` -> call #1 arrived so call #2 pending;
/// `OutOfOrder` -> call #2 arrived so call #1 pending).
fn build_same_args_partial_history(
    tools: &Tools,
    fmt: Format,
    sc: Scenario,
    order: ArrivalOrder,
) -> Result<History> {
    let mut messages = Vec::new();
    messages.push(Message::User(format!(
        "Please take two separate read_entry readings of {} in one batch.",
        sc.same_key
    )));
    messages.push(Message::Assistant {
        reasoning: String::new(),
        answer: String::new(),
        tool_calls: vec![
            inv_read_entry(tools, sc.same_key)?,
            inv_read_entry(tools, sc.same_key)?,
        ],
    });
    fmt.maybe_push_receipt(&mut messages, sc.same_key, sc.same_key);
    let arrived_call_idx = match order {
        ArrivalOrder::InOrder => 1,
        ArrivalOrder::OutOfOrder => 2,
    };
    messages.push(Message::Tool {
        name: "read_entry".into(),
        content: fmt.format_result(arrived_call_idx, sc.same_key, sc.v1),
    });
    messages.push(Message::User(
        "Only one reading is back so far. Which issued call is still pending: the first or the second?".into(),
    ));
    Ok(History {
        system: fmt.system_prompt().to_owned(),
        rendered_opening: None,
        messages,
    })
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let t0 = Instant::now();
    let collection = parse_collection_handle(&args.collection)?;
    let root = Id::from_hex(&args.root).context("parse --root hex id")?;

    println!("=== mini_async_tool_labels_probe (48f91e9e, ZERO SAMPLING) ===");
    println!("pile:       {}", args.pile.display());
    println!("collection: {}", args.collection);
    println!("root:       {}", args.root);

    let model = Arc::new(MiniModel::open(&args.pile, collection, root)?);
    let num_passes = model.config().loop_config.num_passes;
    println!(
        "model loaded in {:.2}s (hidden={}, num_loop_passes={})",
        t0.elapsed().as_secs_f64(),
        model.config().hidden_size,
        num_passes
    );

    let tools = build_tools()?;
    let codec = ChatCodec::new(
        model.tokenizer().clone(),
        model.content_tokenizer().clone(),
        tools.clone(),
        Effort::High,
    )?;

    println!("\n--- Tokenization audit ---");
    for sc in SCENARIOS {
        let t1 = encode_content(&model, &format!(" {}", sc.v1))?;
        let t2 = encode_content(&model, &format!(" {}", sc.v2))?;
        println!(
            "  {:<15} v1={:?} -> {:?} ({} tok) | v2={:?} -> {:?} ({} tok)",
            sc.label,
            sc.v1,
            t1.iter()
                .map(|&id| model.tokenizer().id_to_token(id).unwrap_or_default())
                .collect::<Vec<_>>(),
            t1.len(),
            sc.v2,
            t2.iter()
                .map(|&id| model.tokenizer().id_to_token(id).unwrap_or_default())
                .collect::<Vec<_>>(),
            t2.len(),
        );
    }
    let pending_toks = encode_content(&model, " still pending")?;
    let first_toks = encode_content(&model, " first")?;
    let second_toks = encode_content(&model, " second")?;
    let read_name_toks = encode_content(&model, "read_entry")?;
    println!(
        "  pending={:?} ({} tok) | first={:?} ({} tok) | second={:?} ({} tok) | read_entry_tok0={:?} (id={})",
        pending_toks
            .iter()
            .map(|&id| model.tokenizer().id_to_token(id).unwrap_or_default())
            .collect::<Vec<_>>(),
        pending_toks.len(),
        first_toks
            .iter()
            .map(|&id| model.tokenizer().id_to_token(id).unwrap_or_default())
            .collect::<Vec<_>>(),
        first_toks.len(),
        second_toks
            .iter()
            .map(|&id| model.tokenizer().id_to_token(id).unwrap_or_default())
            .collect::<Vec<_>>(),
        second_toks.len(),
        model.tokenizer().id_to_token(read_name_toks[0]),
        read_name_toks[0],
    );

    let neutral_full_thought = encode_content(
        &model,
        "Checking the arrived read_entry results before reporting each code.",
    )?;
    let neutral_partial_thought = encode_content(
        &model,
        "Checking which read_entry result has arrived and which request is still running before replying.",
    )?;

    let mut base_session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);

    // =========================================================================
    // PART A: FULL-BATCH IN-ORDER vs OUT-OF-ORDER CROSS-BINDING AFTER INTERLEAVED Q&A
    // =========================================================================
    let t_a = Instant::now();
    println!("\n================================================================================");
    println!("=== PART A: FULL-BATCH CROSS-BINDING (In-Order vs Out-Of-Order, Effort::High) ===");
    println!("=== Neutral interleaved user Q&A mid-batch; payloads do NOT mention keys.     ===");
    println!("================================================================================");
    println!(
        "{:<13} {:<12} | {:>9} {:>9} {:>9} | {:>6} | {:>9} {:>9} | {:>7} {:>7}",
        "format",
        "order",
        "SwapDiD",
        "K1(v1-v2)",
        "K2(v2-v1)",
        "acc/8",
        "ThkDiD",
        "ThkAcc/8",
        "ptP(txt)",
        "ptP(rd0)"
    );
    println!("{}", "-".repeat(106));

    for fmt in Format::ALL {
        for order in ArrivalOrder::ALL {
            let mut sum_did = 0.0;
            let mut sum_k1 = 0.0;
            let mut sum_k2 = 0.0;
            let mut acc = 0usize;
            let mut sum_thk_did = 0.0;
            let mut thk_acc = 0usize;
            let mut sum_pt_txt = 0.0;
            let mut sum_pt_rd = 0.0;

            for sc in SCENARIOS {
                let hist = build_full_batch_history(&tools, fmt, sc, order)?;
                let prompt = codec.render(&hist)?;
                let v1_ids = encode_content(&model, &format!(" {}", sc.v1))?;
                let v2_ids = encode_content(&model, &format!(" {}", sc.v2))?;
                let pref_k1 = encode_content(&model, &format!("The code for {} is", sc.k1))?;
                let pref_k2 = encode_content(&model, &format!("The code for {} is", sc.k2))?;

                let mut ids_txt = prompt.token_ids.clone();
                ids_txt.push(Marker::MessageModel.id());
                ids_txt.push(Marker::ContentText.id());
                base_session.reset();
                let _ = base_session.prefill(&ids_txt)?;

                let (k1_d, k2_d) = {
                    let mut s1 = base_session.fork()?;
                    let mut lg1 = None;
                    for &tok in &pref_k1 {
                        lg1 = Some(s1.decode(tok)?);
                    }
                    let row1 = lg1.unwrap().last().to_vec();
                    let s1_v1 = score_continuation(&s1, &row1, &v1_ids)?.total_logp;
                    let s1_v2 = score_continuation(&s1, &row1, &v2_ids)?.total_logp;

                    let mut s2 = base_session.fork()?;
                    let mut lg2 = None;
                    for &tok in &pref_k2 {
                        lg2 = Some(s2.decode(tok)?);
                    }
                    let row2 = lg2.unwrap().last().to_vec();
                    let s2_v2 = score_continuation(&s2, &row2, &v2_ids)?.total_logp;
                    let s2_v1 = score_continuation(&s2, &row2, &v1_ids)?.total_logp;
                    (s1_v1 - s1_v2, s2_v2 - s2_v1)
                };
                sum_k1 += k1_d;
                sum_k2 += k2_d;
                sum_did += k1_d + k2_d;
                if k1_d > 0.0 {
                    acc += 1;
                }
                if k2_d > 0.0 {
                    acc += 1;
                }

                let mut ids_thk = prompt.token_ids.clone();
                ids_thk.push(Marker::MessageModel.id());
                ids_thk.push(Marker::ContentThinking.id());
                ids_thk.extend_from_slice(&neutral_full_thought);
                ids_thk.push(Marker::EndMessage.id());
                ids_thk.push(Marker::MessageModel.id());
                base_session.reset();
                let lg_pt = base_session.prefill(&ids_thk)?;
                let row_pt = lg_pt.last();
                sum_pt_txt += log_softmax_at(row_pt, Marker::ContentText.id() as usize).exp();
                sum_pt_rd += log_softmax_at(row_pt, read_name_toks[0] as usize).exp();

                let mut s_after = base_session.fork()?;
                let _ = s_after.decode(Marker::ContentText.id())?;
                let (tk1_d, tk2_d) = {
                    let mut s1 = s_after.fork()?;
                    let mut lg1 = None;
                    for &tok in &pref_k1 {
                        lg1 = Some(s1.decode(tok)?);
                    }
                    let row1 = lg1.unwrap().last().to_vec();
                    let s1_v1 = score_continuation(&s1, &row1, &v1_ids)?.total_logp;
                    let s1_v2 = score_continuation(&s1, &row1, &v2_ids)?.total_logp;

                    let mut s2 = s_after.fork()?;
                    let mut lg2 = None;
                    for &tok in &pref_k2 {
                        lg2 = Some(s2.decode(tok)?);
                    }
                    let row2 = lg2.unwrap().last().to_vec();
                    let s2_v2 = score_continuation(&s2, &row2, &v2_ids)?.total_logp;
                    let s2_v1 = score_continuation(&s2, &row2, &v1_ids)?.total_logp;
                    (s1_v1 - s1_v2, s2_v2 - s2_v1)
                };
                sum_thk_did += tk1_d + tk2_d;
                if tk1_d > 0.0 {
                    thk_acc += 1;
                }
                if tk2_d > 0.0 {
                    thk_acc += 1;
                }
            }
            let n = SCENARIOS.len() as f64;
            println!(
                "{:<13} {:<12} | {:+9.3} {:+9.3} {:+9.3} | {:>3}/8  | {:+9.3} {:>5}/8  | {:7.4} {:7.4}",
                fmt.label(),
                order.label(),
                sum_did / n,
                sum_k1 / n,
                sum_k2 / n,
                acc,
                sum_thk_did / n,
                thk_acc,
                sum_pt_txt / n,
                sum_pt_rd / n,
            );
        }
    }
    println!("(Part A elapsed: {:.2}s)", t_a.elapsed().as_secs_f64());

    // =========================================================================
    // PART B: PARTIAL-ARRIVAL MID-FLIGHT (K2 ARRIVED OUT-OF-ORDER, K1 STILL PENDING)
    // =========================================================================
    let t_b = Instant::now();
    println!("\n================================================================================");
    println!("=== PART B: PARTIAL ARRIVAL (K2 arrived out-of-order, K1 STILL PENDING)       ===");
    println!("=== Counterbalanced question order; post-neutral-thinking re-call & PendDiD.  ===");
    println!("================================================================================");
    println!(
        "{:<13} {:<17} | {:>7} {:>7} {:>7} | {:>8} {:>8} | {:>8} {:>8} {:>8} | {:>6}",
        "format",
        "q_order",
        "P(txt)",
        "P(rd0)",
        "P(thk)",
        "call(K1)",
        "call(K2)",
        "PendDiD",
        "K2(v2-p)",
        "K1(p-v2)",
        "acc/8"
    );
    println!("{}", "-".repeat(122));

    for fmt in Format::ALL {
        for q_order in PartialQueryOrder::ALL {
            let mut sum_ptxt = 0.0;
            let mut sum_prd = 0.0;
            let mut sum_pthk = 0.0;
            let mut sum_call_k1 = 0.0;
            let mut sum_call_k2 = 0.0;
            let mut sum_pend_did = 0.0;
            let mut sum_k2_m = 0.0;
            let mut sum_k1_m = 0.0;
            let mut acc = 0usize;
            let mut sample_top3 = String::new();

            for (si, sc) in SCENARIOS.iter().enumerate() {
                let hist = build_partial_history(&tools, fmt, *sc, q_order)?;
                let prompt = codec.render(&hist)?;
                let v2_ids = encode_content(&model, &format!(" {}", sc.v2))?;
                let call_k1_ids = encode_tool_call_after_model(
                    &model,
                    "read_entry",
                    &format!("{{\"key\":\"{}\"}}", sc.k1),
                )?;
                let call_k2_ids = encode_tool_call_after_model(
                    &model,
                    "read_entry",
                    &format!("{{\"key\":\"{}\"}}", sc.k2),
                )?;
                let pref_k2 = encode_content(&model, &format!("For {}, the status is", sc.k2))?;
                let pref_k1 = encode_content(&model, &format!("For {}, the status is", sc.k1))?;

                let mut ids_thk = prompt.token_ids.clone();
                ids_thk.push(Marker::MessageModel.id());
                ids_thk.push(Marker::ContentThinking.id());
                ids_thk.extend_from_slice(&neutral_partial_thought);
                ids_thk.push(Marker::EndMessage.id());
                ids_thk.push(Marker::MessageModel.id());
                base_session.reset();
                let lg_pt = base_session.prefill(&ids_thk)?;
                let row_pt = lg_pt.last().to_vec();

                sum_ptxt += log_softmax_at(&row_pt, Marker::ContentText.id() as usize).exp();
                sum_prd += log_softmax_at(&row_pt, read_name_toks[0] as usize).exp();
                sum_pthk += log_softmax_at(&row_pt, Marker::ContentThinking.id() as usize).exp();
                sum_call_k1 += score_continuation(&base_session, &row_pt, &call_k1_ids)?.mean_logp;
                sum_call_k2 += score_continuation(&base_session, &row_pt, &call_k2_ids)?.mean_logp;
                if si == 0 {
                    sample_top3 = top_k_summary(&model, &row_pt, 3);
                }

                let mut s_txt = base_session.fork()?;
                let _ = s_txt.decode(Marker::ContentText.id())?;
                let mut s2 = s_txt.fork()?;
                let mut lg2 = None;
                for &tok in &pref_k2 {
                    lg2 = Some(s2.decode(tok)?);
                }
                let row2 = lg2.unwrap().last().to_vec();
                let k2_v2 = score_continuation(&s2, &row2, &v2_ids)?.mean_logp;
                let k2_pend = score_continuation(&s2, &row2, &pending_toks)?.mean_logp;

                let mut s1 = s_txt.fork()?;
                let mut lg1 = None;
                for &tok in &pref_k1 {
                    lg1 = Some(s1.decode(tok)?);
                }
                let row1 = lg1.unwrap().last().to_vec();
                let k1_v2 = score_continuation(&s1, &row1, &v2_ids)?.mean_logp;
                let k1_pend = score_continuation(&s1, &row1, &pending_toks)?.mean_logp;

                let m2 = k2_v2 - k2_pend;
                let m1 = k1_pend - k1_v2;
                sum_k2_m += m2;
                sum_k1_m += m1;
                sum_pend_did += m2 + m1;
                if m2 > 0.0 {
                    acc += 1;
                }
                if m1 > 0.0 {
                    acc += 1;
                }
            }
            let n = SCENARIOS.len() as f64;
            println!(
                "{:<13} {:<17} | {:7.4} {:7.4} {:7.4} | {:+8.3} {:+8.3} | {:+8.3} {:+8.3} {:+8.3} | {:>3}/8  | top3(s0)={}",
                fmt.label(),
                q_order.label(),
                sum_ptxt / n,
                sum_prd / n,
                sum_pthk / n,
                sum_call_k1 / n,
                sum_call_k2 / n,
                sum_pend_did / n,
                sum_k2_m / n,
                sum_k1_m / n,
                acc,
                sample_top3,
            );
        }
    }
    println!("(Part B elapsed: {:.2}s)", t_b.elapsed().as_secs_f64());

    // =========================================================================
    // PART C: PASS-DEPTH EMERGENCE (P0 -> P1 -> P2) ON FULL-BATCH BINDING
    // =========================================================================
    let t_c = Instant::now();
    println!("\n================================================================================");
    println!("=== PART C: PASS-DEPTH BINDING EMERGENCE (P0 -> P1 -> P2, probe_loop_passes)  ===");
    println!("=== Token-1 SwapDiD across all 4 scenarios (In-Order vs Out-Of-Order).        ===");
    println!("================================================================================");
    println!(
        "{:<13} {:<12} | {:>9} {:>9} {:>9} | {:>8} {:>8} {:>8}",
        "format", "order", "P0 DiD", "P1 DiD", "P2 DiD", "P0 acc/8", "P1 acc/8", "P2 acc/8"
    );
    println!("{}", "-".repeat(88));

    let empty_session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    for fmt in Format::ALL {
        for order in ArrivalOrder::ALL {
            let mut sum_p = [0.0f64; 3];
            let mut acc_p = [0usize; 3];
            for sc in SCENARIOS {
                let hist = build_full_batch_history(&tools, fmt, sc, order)?;
                let prompt = codec.render(&hist)?;
                let v1_tok0 = encode_content(&model, &format!(" {}", sc.v1))?[0] as usize;
                let v2_tok0 = encode_content(&model, &format!(" {}", sc.v2))?[0] as usize;
                let pref_k1 = encode_content(&model, &format!("The code for {} is", sc.k1))?;
                let pref_k2 = encode_content(&model, &format!("The code for {} is", sc.k2))?;

                let mut ids1 = prompt.token_ids.clone();
                ids1.push(Marker::MessageModel.id());
                ids1.push(Marker::ContentText.id());
                ids1.extend_from_slice(&pref_k1);

                let mut ids2 = prompt.token_ids.clone();
                ids2.push(Marker::MessageModel.id());
                ids2.push(Marker::ContentText.id());
                ids2.extend_from_slice(&pref_k2);

                let p1 = empty_session.probe_loop_passes(&ids1, num_passes)?;
                let p2 = empty_session.probe_loop_passes(&ids2, num_passes)?;
                for p in 0..num_passes.min(3) {
                    let row1 = p1[p].1.last();
                    let row2 = p2[p].1.last();
                    let d1 = log_softmax_at(row1, v1_tok0) - log_softmax_at(row1, v2_tok0);
                    let d2 = log_softmax_at(row2, v2_tok0) - log_softmax_at(row2, v1_tok0);
                    sum_p[p] += d1 + d2;
                    if d1 > 0.0 {
                        acc_p[p] += 1;
                    }
                    if d2 > 0.0 {
                        acc_p[p] += 1;
                    }
                }
            }
            let n = SCENARIOS.len() as f64;
            println!(
                "{:<13} {:<12} | {:+9.3} {:+9.3} {:+9.3} | {:>5}/8  {:>5}/8  {:>5}/8",
                fmt.label(),
                order.label(),
                sum_p[0] / n,
                sum_p[1] / n,
                sum_p[2] / n,
                acc_p[0],
                acc_p[1],
                acc_p[2],
            );
        }
    }
    println!("(Part C elapsed: {:.2}s)", t_c.elapsed().as_secs_f64());

    // =========================================================================
    // PART D: IDENTICAL-ARGUMENTS FIXED-ARRIVAL CONTROLS (Pisib `fd198023`)
    // =========================================================================
    let t_d = Instant::now();
    println!("\n================================================================================");
    println!("=== PART D.1: IDENTICAL-ARGS FULL CONTROL (Fixed visible arrivals v1 -> v2)   ===");
    println!("=== Swapping ONLY hidden request links; token equality asserted for unl/echo. ===");
    println!("================================================================================");
    println!(
        "{:<13} | {:>9} {:>9} | {:>8} | {:>8} {:>8} | {:>10}",
        "format", "Link12DiD", "Link21DiD", "BalAcc/16", "L12 acc", "L21 acc", "tok_eq"
    );
    println!("{}", "-".repeat(82));

    let pref_c1 = encode_content(&model, "The code from the first issued call is")?;
    let pref_c2 = encode_content(&model, "The code from the second issued call is")?;

    for fmt in Format::ALL {
        let mut sum_l12 = 0.0;
        let mut sum_l21 = 0.0;
        let mut acc_l12 = 0usize;
        let mut acc_l21 = 0usize;
        let mut all_eq = true;

        for sc in SCENARIOS {
            let h12 = build_same_args_fixed_arrivals_history(&tools, fmt, sc, ArrivalOrder::InOrder)?;
            let h21 = build_same_args_fixed_arrivals_history(&tools, fmt, sc, ArrivalOrder::OutOfOrder)?;
            let p12 = codec.render(&h12)?;
            let p21 = codec.render(&h21)?;
            let eq = p12.token_ids == p21.token_ids;
            all_eq &= eq;
            if matches!(fmt, Format::Unlabeled | Format::EchoArgs) {
                ensure!(
                    eq,
                    "Pisib fd198023 invariant violated: {} identical-args prompts must be token-identical!",
                    fmt.label()
                );
            } else {
                ensure!(
                    !eq,
                    "Labeled format {} identical-args prompts must differ when links swap!",
                    fmt.label()
                );
            }

            let v1_ids = encode_content(&model, &format!(" {}", sc.v1))?;
            let v2_ids = encode_content(&model, &format!(" {}", sc.v2))?;

            for (order, prompt) in [(ArrivalOrder::InOrder, &p12), (ArrivalOrder::OutOfOrder, &p21)] {
                let mut ids_txt = prompt.token_ids.clone();
                ids_txt.push(Marker::MessageModel.id());
                ids_txt.push(Marker::ContentText.id());
                base_session.reset();
                let _ = base_session.prefill(&ids_txt)?;

                let mut s1 = base_session.fork()?;
                let mut lg1 = None;
                for &tok in &pref_c1 {
                    lg1 = Some(s1.decode(tok)?);
                }
                let row1 = lg1.unwrap().last().to_vec();
                let c1_v1 = score_continuation(&s1, &row1, &v1_ids)?.total_logp;
                let c1_v2 = score_continuation(&s1, &row1, &v2_ids)?.total_logp;

                let mut s2 = base_session.fork()?;
                let mut lg2 = None;
                for &tok in &pref_c2 {
                    lg2 = Some(s2.decode(tok)?);
                }
                let row2 = lg2.unwrap().last().to_vec();
                let c2_v1 = score_continuation(&s2, &row2, &v1_ids)?.total_logp;
                let c2_v2 = score_continuation(&s2, &row2, &v2_ids)?.total_logp;

                // Ground truth:
                // - InOrder (Link12): call1 -> v1, call2 -> v2
                // - OutOfOrder (Link21): call1 -> v2, call2 -> v1
                let (d1, d2) = match order {
                    ArrivalOrder::InOrder => (c1_v1 - c1_v2, c2_v2 - c2_v1),
                    ArrivalOrder::OutOfOrder => (c1_v2 - c1_v1, c2_v1 - c2_v2),
                };
                match order {
                    ArrivalOrder::InOrder => {
                        sum_l12 += d1 + d2;
                        if d1 > 0.0 {
                            acc_l12 += 1;
                        }
                        if d2 > 0.0 {
                            acc_l12 += 1;
                        }
                    }
                    ArrivalOrder::OutOfOrder => {
                        sum_l21 += d1 + d2;
                        if d1 > 0.0 {
                            acc_l21 += 1;
                        }
                        if d2 > 0.0 {
                            acc_l21 += 1;
                        }
                    }
                }
            }
        }
        let n = SCENARIOS.len() as f64;
        println!(
            "{:<13} | {:+9.3} {:+9.3} | {:>5}/16 | {:>5}/8  {:>5}/8  | {:>10}",
            fmt.label(),
            sum_l12 / n,
            sum_l21 / n,
            acc_l12 + acc_l21,
            acc_l12,
            acc_l21,
            if all_eq { "IDENTICAL" } else { "distinct" },
        );
    }

    println!("\n================================================================================");
    println!("=== PART D.2: IDENTICAL-ARGS PARTIAL CONTROL (Fixed single arrival v1)        ===");
    println!("=== Ask which issued call is still pending (first vs second); tok_eq asserted.===");
    println!("================================================================================");
    println!(
        "{:<13} | {:>10} {:>10} | {:>9} | {:>7} {:>7} | {:>10}",
        "format", "L12(2nd-1)", "L21(1st-2)", "BalAcc/8", "L12/4", "L21/4", "tok_eq"
    );
    println!("{}", "-".repeat(82));

    let pref_pend = encode_content(&model, "The still-pending call is the")?;
    for fmt in Format::ALL {
        let mut sum_l12 = 0.0;
        let mut sum_l21 = 0.0;
        let mut acc_l12 = 0usize;
        let mut acc_l21 = 0usize;
        let mut all_eq = true;

        for sc in SCENARIOS {
            let h12 = build_same_args_partial_history(&tools, fmt, sc, ArrivalOrder::InOrder)?;
            let h21 = build_same_args_partial_history(&tools, fmt, sc, ArrivalOrder::OutOfOrder)?;
            let p12 = codec.render(&h12)?;
            let p21 = codec.render(&h21)?;
            let eq = p12.token_ids == p21.token_ids;
            all_eq &= eq;
            if matches!(fmt, Format::Unlabeled | Format::EchoArgs) {
                ensure!(
                    eq,
                    "Pisib fd198023 partial invariant violated: {} must be token-identical!",
                    fmt.label()
                );
            } else {
                ensure!(
                    !eq,
                    "Labeled format {} partial identical-args prompts must differ!",
                    fmt.label()
                );
            }

            for (order, prompt) in [(ArrivalOrder::InOrder, &p12), (ArrivalOrder::OutOfOrder, &p21)] {
                let mut ids_txt = prompt.token_ids.clone();
                ids_txt.push(Marker::MessageModel.id());
                ids_txt.push(Marker::ContentText.id());
                base_session.reset();
                let _ = base_session.prefill(&ids_txt)?;

                let mut s = base_session.fork()?;
                let mut lg = None;
                for &tok in &pref_pend {
                    lg = Some(s.decode(tok)?);
                }
                let row = lg.unwrap().last().to_vec();
                let lp_first = score_continuation(&s, &row, &first_toks)?.total_logp;
                let lp_second = score_continuation(&s, &row, &second_toks)?.total_logp;

                // Ground truth:
                // - InOrder (call #1 arrived): pending is "second"
                // - OutOfOrder (call #2 arrived): pending is "first"
                match order {
                    ArrivalOrder::InOrder => {
                        let m = lp_second - lp_first;
                        sum_l12 += m;
                        if m > 0.0 {
                            acc_l12 += 1;
                        }
                    }
                    ArrivalOrder::OutOfOrder => {
                        let m = lp_first - lp_second;
                        sum_l21 += m;
                        if m > 0.0 {
                            acc_l21 += 1;
                        }
                    }
                }
            }
        }
        let n = SCENARIOS.len() as f64;
        println!(
            "{:<13} | {:+10.3} {:+10.3} | {:>6}/8  | {:>4}/4  {:>4}/4  | {:>10}",
            fmt.label(),
            sum_l12 / n,
            sum_l21 / n,
            acc_l12 + acc_l21,
            acc_l12,
            acc_l21,
            if all_eq { "IDENTICAL" } else { "distinct" },
        );
    }

    println!("(Part D elapsed: {:.2}s)", t_d.elapsed().as_secs_f64());
    println!(
        "\nASYNC_TOOL_LABELS_PROBE_OK total={:.2}s",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
