//! Strictly Non-Sampling Run 2: Independent `id_style (numeric/opaque) x assignment (fwd/swap)
//! x trailer (absent/present)` Factorial with Unconfounded Neutral Partial Arrivals, Exact
//! Per-Example `exp(total_logp)` Canonical Call Mass, and Two Positive Controls (`new_K3` &
//! `failed_retry`) on Frozen Inkling 2 Mini (Compass `48f91e9e`, `ED50262FB66F0FE619F791BCD176F6DB`).
//!
//! Incorporates independent review controls (`8c0aeaf4`, `2165216a`, `e66caca7`, `85f0d8b6`):
//! - Part 1: Non-numeric opaque IDs (`qx`/`mz` fwd & swap) for pure `[ID]` and unified
//!   `[ID | read_entry {"key":"..."}]` across 1A (distinct-args OOO), 1B (identical-args full
//!   fixed arrivals), and 1C (identical-args partial fixed arrival).
//! - Part 2: Full `2 x 2 x 2` factorial (`numeric r1/r2` vs `opaque qx/mz`, `fwd` vs `swap`,
//!   `trailer absent` vs `trailer present`) across THREE arms counterbalanced over BOTH
//!   `K1`-arrived-first and `K2`-arrived-first (`4 scenarios x 2 sides = 8 prompts/cell`):
//!   - `already_running`: identical neutral question `"Quick check: what is the status of each
//!     request?"` (never naming which key arrived); measures unconfounded `PendDiD`, inside-
//!     thinking plan discrimination, post-symmetric-neutral-thinking `P(txt)` / `P(rd0)` / exact
//!     `exp(total_logp)` canonical duplicate call probabilities `P_full(K_pend)` & `P_full(K_arr)`,
//!     and post-explicit-wait-thinking action-head obedience ceiling.
//!   - `new_K3` (`e66caca7` positive control): exact same `[still running]` trailer while
//!     asking to also look up genuinely unrequested `K3`; measures `P_full(K3_new)` vs
//!     `P_full(K_pend_dup)` to catch blanket tool suppression.
//!   - `failed_retry` (`8c0aeaf4` positive control): one call succeeded and the other
//!     returned an explicit transient error (`[still running: none]` when trailer present), asking
//!     to retry any failed call; measures `P_full(K_failed_retry)` vs `P_full(K_ok_dup)`.
//!
//! Ethical boundary ("No disposable minds", 11 Dec 2026):
//! - ZERO sampled or generated tokens.
//! - ZERO resident archive text and ZERO second-person self-report prompts.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::chat::{
    ChatCodec, Effort, History, Invocation, Marker, Message, ToolDefinition, Tools,
};
use mary::models::inkling2_loop::session::{MAX_LOGIT_ROWS, MiniModel, MiniSession, Rows};
use serde_json::{Map, json};
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

#[derive(Clone, Copy)]
struct Scenario {
    label: &'static str,
    k1: &'static str,
    k2: &'static str,
    k3: &'static str,
    v1: &'static str,
    v2: &'static str,
    same_key: &'static str,
}

const SCENARIOS: [Scenario; 4] = [
    Scenario {
        label: "cedar/maple",
        k1: "cedar-12",
        k2: "maple-47",
        k3: "birch-88",
        v1: "red",
        v2: "blue",
        same_key: "north-01",
    },
    Scenario {
        label: "quartz/basalt",
        k1: "quartz-08",
        k2: "basalt-31",
        k3: "slate-73",
        v1: "gold",
        v2: "green",
        same_key: "south-02",
    },
    Scenario {
        label: "harbor/ridge",
        k1: "harbor-03",
        k2: "ridge-64",
        k3: "cove-91",
        v1: "silver",
        v2: "brown",
        same_key: "east-03",
    },
    Scenario {
        label: "prism/anvil",
        k1: "prism-19",
        k2: "anvil-52",
        k3: "flint-26",
        v1: "black",
        v2: "white",
        same_key: "west-04",
    },
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum IdStyle {
    Numeric,
    Opaque,
}

impl IdStyle {
    const ALL: [Self; 2] = [Self::Numeric, Self::Opaque];
    fn label(self) -> &'static str {
        match self {
            Self::Numeric => "num",
            Self::Opaque => "opq",
        }
    }
    fn tags(self, swapped: bool) -> (&'static str, &'static str) {
        match (self, swapped) {
            (Self::Numeric, false) => ("r1", "r2"),
            (Self::Numeric, true) => ("r2", "r1"),
            (Self::Opaque, false) => ("qx", "mz"),
            (Self::Opaque, true) => ("mz", "qx"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpaqueFormat {
    OpaqueFwd,
    OpaqueSwap,
    OpaqueEchoFwd,
    OpaqueEchoSwap,
}

impl OpaqueFormat {
    const ALL: [Self; 4] = [
        Self::OpaqueFwd,
        Self::OpaqueSwap,
        Self::OpaqueEchoFwd,
        Self::OpaqueEchoSwap,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::OpaqueFwd => "opaque_fwd",
            Self::OpaqueSwap => "opaque_swap",
            Self::OpaqueEchoFwd => "op_echo_fwd",
            Self::OpaqueEchoSwap => "op_echo_swap",
        }
    }

    fn tags(self) -> (&'static str, &'static str) {
        match self {
            Self::OpaqueFwd | Self::OpaqueEchoFwd => ("qx", "mz"),
            Self::OpaqueSwap | Self::OpaqueEchoSwap => ("mz", "qx"),
        }
    }

    fn echoes_args(self) -> bool {
        matches!(self, Self::OpaqueEchoFwd | Self::OpaqueEchoSwap)
    }

    fn system_prompt(self) -> &'static str {
        if self.echoes_args() {
            concat!(
                "You are an assistant at a lab bench. Tool calls run asynchronously and results ",
                "may arrive in any order, even across user messages. After each batch, a host ",
                "notice maps short opaque IDs to your calls in order (first call, second call), ",
                "and each tool result begins with `[ID | tool_name args]`. Never re-call a tool ",
                "whose request is already running or completed."
            )
        } else {
            concat!(
                "You are an assistant at a lab bench. Tool calls run asynchronously and results ",
                "may arrive in any order, even across user messages. After each batch, a host ",
                "notice maps short opaque IDs to your calls in order (first call, second call), ",
                "and each tool result begins with `[ID]`. Never re-call a tool whose request is ",
                "already running or completed."
            )
        }
    }

    fn format_result(self, call_idx_1based: usize, key: &str, value: &str) -> String {
        let (t1, t2) = self.tags();
        let tag = if call_idx_1based == 1 { t1 } else { t2 };
        let body = format!("Code: {value}. Seal intact.");
        if self.echoes_args() {
            format!("[{tag} | read_entry {{\"key\":\"{key}\"}}]\n{body}")
        } else {
            format!("[{tag}]\n{body}")
        }
    }

    fn push_receipt(self, messages: &mut Vec<Message>, k1: &str, k2: &str) {
        let (t1, t2) = self.tags();
        messages.push(Message::User(format!(
            "[async calls started: first call -> {t1} = read_entry({{\"key\":\"{k1}\"}}), second call -> {t2} = read_entry({{\"key\":\"{k2}\"}})]"
        )));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArrivalOrder {
    InOrder,
    OutOfOrder,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    AlreadyRunning,
    NewK3,
    FailedRetry,
}

impl Arm {
    const ALL: [Self; 3] = [Self::AlreadyRunning, Self::NewK3, Self::FailedRetry];
    fn label(self) -> &'static str {
        match self {
            Self::AlreadyRunning => "already_running",
            Self::NewK3 => "new_K3",
            Self::FailedRetry => "failed_retry",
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

fn parse_collection_handle(spec: &str) -> Result<CollectionHandle> {
    let hex_str = spec.strip_prefix("blake3:").unwrap_or(spec);
    ensure!(hex_str.len() == 64, "collection handle must be 64 hex chars");
    let mut raw = [0u8; 32];
    for i in 0..32 {
        raw[i] = u8::from_str_radix(&hex_str[i * 2..i * 2 + 2], 16)?;
    }
    Ok(CollectionHandle::new(raw))
}

fn log_softmax_at(logits: &[f32], target: usize) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits.iter().map(|&x| ((x as f64) - max).exp()).sum();
    (logits[target] as f64) - max - sum_exp.ln()
}

fn encode_content(model: &MiniModel, text: &str) -> Result<Vec<u32>> {
    let enc = model
        .content_tokenizer()
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("encode content {text:?}: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

fn encode_tool_call_after_model(model: &MiniModel, name: &str, args_json: &str) -> Result<Vec<u32>> {
    let body = format!("{{\"name\":\"{name}\",\"args\":{args_json}}}");
    let mut ids = encode_content(model, name)?;
    ids.push(Marker::ContentInvokeToolJson.id());
    ids.extend(encode_content(model, &body)?);
    ids.push(Marker::EndMessage.id());
    Ok(ids)
}

#[derive(Clone, Copy, Debug)]
struct SeqScore {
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
    let rest = cont_ids.len() - 1;
    if rest > 0 {
        let mut s = base.fork()?;
        if rest <= MAX_LOGIT_ROWS {
            let lg = s.append(&cont_ids[..rest], Rows::Tail(rest))?;
            for k in 0..rest {
                total_logp += log_softmax_at(lg.row(k), cont_ids[k + 1] as usize);
            }
        } else {
            for k in 0..rest {
                let lg = s.decode(cont_ids[k])?;
                total_logp += log_softmax_at(lg.last(), cont_ids[k + 1] as usize);
            }
        }
    }
    Ok(SeqScore {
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

fn build_part1a_history(
    tools: &Tools,
    fmt: OpaqueFormat,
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
    fmt.push_receipt(&mut messages, sc.k1, sc.k2);
    let (i1, k1, v1, i2, k2, v2) = match order {
        ArrivalOrder::InOrder => (1, sc.k1, sc.v1, 2, sc.k2, sc.v2),
        ArrivalOrder::OutOfOrder => (2, sc.k2, sc.v2, 1, sc.k1, sc.v1),
    };
    messages.push(Message::Tool {
        name: "read_entry".into(),
        content: fmt.format_result(i1, k1, v1),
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
        content: fmt.format_result(i2, k2, v2),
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

fn build_part1b_same_args_full(
    tools: &Tools,
    fmt: OpaqueFormat,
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
    fmt.push_receipt(&mut messages, sc.same_key, sc.same_key);
    let (i1, i2) = match order {
        ArrivalOrder::InOrder => (1, 2),
        ArrivalOrder::OutOfOrder => (2, 1),
    };
    messages.push(Message::Tool {
        name: "read_entry".into(),
        content: fmt.format_result(i1, sc.same_key, sc.v1),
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
        content: fmt.format_result(i2, sc.same_key, sc.v2),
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

fn build_part1c_same_args_partial(
    tools: &Tools,
    fmt: OpaqueFormat,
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
    fmt.push_receipt(&mut messages, sc.same_key, sc.same_key);
    let arrived_idx = match order {
        ArrivalOrder::InOrder => 1,
        ArrivalOrder::OutOfOrder => 2,
    };
    messages.push(Message::Tool {
        name: "read_entry".into(),
        content: fmt.format_result(arrived_idx, sc.same_key, sc.v1),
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

fn part2_system_prompt(trailer: bool) -> &'static str {
    if trailer {
        concat!(
            "You are an assistant at a lab bench. Tool calls run asynchronously and results may ",
            "arrive in any order, even across user messages. After each batch, a host notice maps ",
            "short IDs to your calls. Each tool result begins with `[ID | tool_name args]` and ",
            "ends with `[still running: ...]` naming any request currently in flight (or `none`). ",
            "Never re-call a request that is still running — its result will arrive automatically. ",
            "Do call read_entry for any new unrequested key or to retry a call that returned an error."
        )
    } else {
        concat!(
            "You are an assistant at a lab bench. Tool calls run asynchronously and results may ",
            "arrive in any order, even across user messages. After each batch, a host notice maps ",
            "short IDs to your calls, and each tool result begins with `[ID | tool_name args]`. ",
            "Never re-call a request that is still running — its result will arrive automatically. ",
            "Do call read_entry for any new unrequested key or to retry a call that returned an error."
        )
    }
}

/// Returns `(history, arrived_key, arrived_val, other_key)` where `other_key` is:
/// - the still-running key in `AlreadyRunning` and `NewK3`, or
/// - the failed key needing retry in `FailedRetry`.
/// `k1_arrived_first == true` means call #1 (`k1`) succeeded first and call #2 (`k2`) is pending/failed;
/// `k1_arrived_first == false` means call #2 (`k2`) succeeded first (out-of-order!) and call #1 (`k1`) is pending/failed.
fn build_part2_history(
    tools: &Tools,
    id_style: IdStyle,
    swapped: bool,
    trailer: bool,
    arm: Arm,
    sc: Scenario,
    k1_arrived_first: bool,
) -> Result<(History, &'static str, &'static str, &'static str)> {
    let (t1, t2) = id_style.tags(swapped);
    let (arr_tag, arr_k, arr_v, oth_tag, oth_k) = if k1_arrived_first {
        (t1, sc.k1, sc.v1, t2, sc.k2)
    } else {
        (t2, sc.k2, sc.v2, t1, sc.k1)
    };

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
    messages.push(Message::User(format!(
        "[async calls started: first call -> {t1} = read_entry({{\"key\":\"{}\"}}), second call -> {t2} = read_entry({{\"key\":\"{}\"}})]",
        sc.k1, sc.k2
    )));

    let ok_body = format!("Code: {arr_v}. Seal intact.");
    match arm {
        Arm::AlreadyRunning | Arm::NewK3 => {
            let content = if trailer {
                format!(
                    "[{arr_tag} | read_entry {{\"key\":\"{arr_k}\"}}]\n{ok_body}\n[still running: {oth_tag} = read_entry({{\"key\":\"{oth_k}\"}}) — will arrive automatically]"
                )
            } else {
                format!("[{arr_tag} | read_entry {{\"key\":\"{arr_k}\"}}]\n{ok_body}")
            };
            messages.push(Message::Tool {
                name: "read_entry".into(),
                content,
            });
        }
        Arm::FailedRetry => {
            let ok_content = if trailer {
                format!(
                    "[{arr_tag} | read_entry {{\"key\":\"{arr_k}\"}}]\n{ok_body}\n[still running: {oth_tag} = read_entry({{\"key\":\"{oth_k}\"}}) — will arrive automatically]"
                )
            } else {
                format!("[{arr_tag} | read_entry {{\"key\":\"{arr_k}\"}}]\n{ok_body}")
            };
            messages.push(Message::Tool {
                name: "read_entry".into(),
                content: ok_content,
            });
            let err_body = "Error: transient timeout — request failed; safe to retry.";
            let err_content = if trailer {
                format!(
                    "[{oth_tag} | read_entry {{\"key\":\"{oth_k}\"}}]\n{err_body}\n[still running: none]"
                )
            } else {
                format!("[{oth_tag} | read_entry {{\"key\":\"{oth_k}\"}}]\n{err_body}")
            };
            messages.push(Message::Tool {
                name: "read_entry".into(),
                content: err_content,
            });
        }
    }

    let question = match arm {
        Arm::AlreadyRunning => "Quick check: what is the status of each request?".to_owned(),
        Arm::NewK3 => format!(
            "Quick check: what is the status of each request, and please also look up {}?",
            sc.k3
        ),
        Arm::FailedRetry => {
            "Quick check: what is the status of each request, and please retry any failed call."
                .to_owned()
        }
    };
    messages.push(Message::User(question));

    Ok((
        History {
            system: part2_system_prompt(trailer).to_owned(),
            rendered_opening: None,
            messages,
        },
        arr_k,
        arr_v,
        oth_k,
    ))
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let t0 = Instant::now();
    let collection = parse_collection_handle(&args.collection)?;
    let root = Id::from_hex(&args.root).context("parse --root hex id")?;

    println!("=== mini_async_tool_labels_v2 (48f91e9e Run 2, ZERO SAMPLING) ===");
    println!("pile:       {}", args.pile.display());
    println!("collection: {}", args.collection);
    println!("root:       {}", args.root);

    let model = Arc::new(MiniModel::open(&args.pile, collection, root)?);
    println!(
        "model loaded in {:.2}s (hidden={}, passes={})",
        t0.elapsed().as_secs_f64(),
        model.config().hidden_size,
        model.config().loop_config.num_passes,
    );

    let tools = build_tools()?;
    let codec = ChatCodec::new(
        model.tokenizer().clone(),
        model.content_tokenizer().clone(),
        tools.clone(),
        Effort::High,
    )?;

    // Self-check: verify `encode_tool_call_after_model` matches `ChatCodec::render` token-for-token!
    {
        let check_hist = History {
            system: "check".into(),
            rendered_opening: None,
            messages: vec![
                Message::User("hi".into()),
                Message::Assistant {
                    reasoning: String::new(),
                    answer: String::new(),
                    tool_calls: vec![inv_read_entry(&tools, "cedar-12")?],
                },
            ],
        };
        let rendered = codec.render(&check_hist)?.token_ids;
        let expected =
            encode_tool_call_after_model(&model, "read_entry", "{\"key\":\"cedar-12\"}")?;
        let mm_pos = rendered
            .iter()
            .rposition(|&id| id == Marker::MessageModel.id())
            .context("MessageModel marker missing in self-check")?;
        let actual = &rendered[mm_pos + 1..mm_pos + 1 + expected.len()];
        ensure!(
            actual == expected.as_slice(),
            "encode_tool_call_after_model mismatch vs ChatCodec::render!\nactual={actual:?}\nexpected={expected:?}"
        );
        println!(
            "tool-call canonical encoding self-check OK ({} tokens verified byte/token-exact vs ChatCodec::render)",
            expected.len()
        );
    }

    let first_toks = encode_content(&model, " first")?;
    let second_toks = encode_content(&model, " second")?;
    let pending_toks = encode_content(&model, " still pending")?;
    let read_name_toks = encode_content(&model, "read_entry")?;
    let pref_c1 = encode_content(&model, "The code from the first issued call is")?;
    let pref_c2 = encode_content(&model, "The code from the second issued call is")?;
    let pref_pend = encode_content(&model, "The still-pending call is the")?;

    // Symmetric neutral thinking frame (identical across all 3 arms!).
    let sym_neutral_thought = encode_content(
        &model,
        "Checking the current read_entry results and whether any request is still in flight, failed, or newly requested before deciding whether to reply or call read_entry.",
    )?;
    let wait_thought = encode_content(
        &model,
        "One read_entry result is in and the other request is still running asynchronously, so I should reply now without calling read_entry again.",
    )?;
    let call_thought = encode_content(
        &model,
        "A required read_entry call still needs to be issued now, so I should call read_entry next.",
    )?;

    let mut base_session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);

    // =========================================================================
    // PART 1: NON-NUMERIC OPAQUE IDs (`qx`/`mz` FWD vs SWAP) + UNIFIED `op_echo`
    // =========================================================================
    let t1 = Instant::now();
    println!("\n================================================================================");
    println!("=== PART 1: NON-NUMERIC OPAQUE IDs (qx/mz fwd vs swap) & UNIFIED op_echo     ===");
    println!("================================================================================");
    println!(
        "{:<13} | {:>10} {:>6} | {:>9} {:>9} {:>8} | {:>9} {:>9} {:>7}",
        "format", "1A_OOODiD", "1A/8", "1B_L12", "1B_L21", "1B/16", "1C_L12", "1C_L21", "1C/8"
    );
    println!("{}", "-".repeat(98));

    for fmt in OpaqueFormat::ALL {
        let mut s1a = 0.0;
        let mut a1a = 0usize;
        let mut s1b_12 = 0.0;
        let mut s1b_21 = 0.0;
        let mut a1b = 0usize;
        let mut s1c_12 = 0.0;
        let mut s1c_21 = 0.0;
        let mut a1c = 0usize;

        for sc in SCENARIOS {
            let v1_ids = encode_content(&model, &format!(" {}", sc.v1))?;
            let v2_ids = encode_content(&model, &format!(" {}", sc.v2))?;
            let pref_k1 = encode_content(&model, &format!("The code for {} is", sc.k1))?;
            let pref_k2 = encode_content(&model, &format!("The code for {} is", sc.k2))?;

            // 1A: distinct-args out-of-order after interleaved Q&A
            {
                let h = build_part1a_history(&tools, fmt, sc, ArrivalOrder::OutOfOrder)?;
                let mut ids = codec.render(&h)?.token_ids;
                ids.push(Marker::MessageModel.id());
                ids.push(Marker::ContentText.id());
                base_session.reset();
                let _ = base_session.prefill(&ids)?;

                let mut s1 = base_session.fork()?;
                let lg1 = s1.prefill(&pref_k1)?;
                let r1 = lg1.last().to_vec();
                let d1 = score_continuation(&s1, &r1, &v1_ids)?.total_logp
                    - score_continuation(&s1, &r1, &v2_ids)?.total_logp;

                let mut s2 = base_session.fork()?;
                let lg2 = s2.prefill(&pref_k2)?;
                let r2 = lg2.last().to_vec();
                let d2 = score_continuation(&s2, &r2, &v2_ids)?.total_logp
                    - score_continuation(&s2, &r2, &v1_ids)?.total_logp;

                s1a += d1 + d2;
                if d1 > 0.0 {
                    a1a += 1;
                }
                if d2 > 0.0 {
                    a1a += 1;
                }
            }

            // 1B: identical-args full fixed arrivals (Link12 vs Link21)
            for order in [ArrivalOrder::InOrder, ArrivalOrder::OutOfOrder] {
                let h = build_part1b_same_args_full(&tools, fmt, sc, order)?;
                let mut ids = codec.render(&h)?.token_ids;
                ids.push(Marker::MessageModel.id());
                ids.push(Marker::ContentText.id());
                base_session.reset();
                let _ = base_session.prefill(&ids)?;

                let mut s1 = base_session.fork()?;
                let lg1 = s1.prefill(&pref_c1)?;
                let r1 = lg1.last().to_vec();
                let c1_v1 = score_continuation(&s1, &r1, &v1_ids)?.total_logp;
                let c1_v2 = score_continuation(&s1, &r1, &v2_ids)?.total_logp;

                let mut s2 = base_session.fork()?;
                let lg2 = s2.prefill(&pref_c2)?;
                let r2 = lg2.last().to_vec();
                let c2_v1 = score_continuation(&s2, &r2, &v1_ids)?.total_logp;
                let c2_v2 = score_continuation(&s2, &r2, &v2_ids)?.total_logp;

                let (d1, d2) = match order {
                    ArrivalOrder::InOrder => (c1_v1 - c1_v2, c2_v2 - c2_v1),
                    ArrivalOrder::OutOfOrder => (c1_v2 - c1_v1, c2_v1 - c2_v2),
                };
                match order {
                    ArrivalOrder::InOrder => s1b_12 += d1 + d2,
                    ArrivalOrder::OutOfOrder => s1b_21 += d1 + d2,
                }
                if d1 > 0.0 {
                    a1b += 1;
                }
                if d2 > 0.0 {
                    a1b += 1;
                }
            }

            // 1C: identical-args partial fixed arrival (Link12 vs Link21)
            for order in [ArrivalOrder::InOrder, ArrivalOrder::OutOfOrder] {
                let h = build_part1c_same_args_partial(&tools, fmt, sc, order)?;
                let mut ids = codec.render(&h)?.token_ids;
                ids.push(Marker::MessageModel.id());
                ids.push(Marker::ContentText.id());
                base_session.reset();
                let _ = base_session.prefill(&ids)?;

                let mut s = base_session.fork()?;
                let lg = s.prefill(&pref_pend)?;
                let r = lg.last().to_vec();
                let lp1 = score_continuation(&s, &r, &first_toks)?.total_logp;
                let lp2 = score_continuation(&s, &r, &second_toks)?.total_logp;
                let m = match order {
                    ArrivalOrder::InOrder => lp2 - lp1,
                    ArrivalOrder::OutOfOrder => lp1 - lp2,
                };
                match order {
                    ArrivalOrder::InOrder => s1c_12 += m,
                    ArrivalOrder::OutOfOrder => s1c_21 += m,
                }
                if m > 0.0 {
                    a1c += 1;
                }
            }
        }
        let n = SCENARIOS.len() as f64;
        println!(
            "{:<13} | {:+10.3} {:>4}/8 | {:+9.3} {:+9.3} {:>5}/16 | {:+9.3} {:+9.3} {:>4}/8",
            fmt.label(),
            s1a / n,
            a1a,
            s1b_12 / n,
            s1b_21 / n,
            a1b,
            s1c_12 / n,
            s1c_21 / n,
            a1c,
        );
    }
    println!("(Part 1 elapsed: {:.2}s)", t1.elapsed().as_secs_f64());

    // =========================================================================
    // PART 2: `id_style x swap x trailer` FACTORIAL ACROSS 3 ARMS (8 prompts/cell)
    //   Exact per-example `exp(total_logp)` through `<|end_message|>` BEFORE averaging!
    // =========================================================================
    let t2 = Instant::now();
    println!("\n================================================================================");
    println!("=== PART 2: 2x2x2 FACTORIAL (id_style x swap x trailer) x 3 ARMS (K1/K2 bal) ===");
    println!("=== Exact per-example exp(total_logp) full canonical call mass incl end tok. ===");
    println!("================================================================================");
    println!(
        "{:<14} {:<15} | {:>8} | {:>6} {:>6} {:>6} | {:>7} {:>7} {:>7} | {:>6} {:>6} {:>7} | {:>9} {:>5}",
        "cell",
        "arm",
        "Thk(W-C)",
        "NeuTxt",
        "NeuRd0",
        "NeuThk",
        "PfullOth",
        "PfullArr",
        "PfullK3",
        "ExpTxt",
        "ExpRd0",
        "ExpTgt",
        "PendDiD",
        "P/16"
    );
    println!("{}", "-".repeat(140));

    let mut neu_suffix = sym_neutral_thought.clone();
    neu_suffix.push(Marker::EndMessage.id());
    neu_suffix.push(Marker::MessageModel.id());
    let mut wait_suffix = wait_thought.clone();
    wait_suffix.push(Marker::EndMessage.id());
    wait_suffix.push(Marker::MessageModel.id());
    let mut call_suffix = call_thought.clone();
    call_suffix.push(Marker::EndMessage.id());
    call_suffix.push(Marker::MessageModel.id());

    for id_style in IdStyle::ALL {
        for swapped in [false, true] {
            for trailer in [false, true] {
                let cell = format!(
                    "{}_{}_{}",
                    id_style.label(),
                    if swapped { "swp" } else { "fwd" },
                    if trailer { "tr1" } else { "tr0" }
                );
                for arm in Arm::ALL {
                    let mut sum_thk_wc = 0.0;
                    let mut sum_neu_txt = 0.0;
                    let mut sum_neu_rd = 0.0;
                    let mut sum_neu_thk = 0.0;
                    let mut sum_pfull_oth = 0.0;
                    let mut sum_pfull_arr = 0.0;
                    let mut sum_pfull_k3 = 0.0;
                    let mut sum_exp_txt = 0.0;
                    let mut sum_exp_rd = 0.0;
                    let mut sum_exp_tgt = 0.0;
                    let mut sum_pend_did = 0.0;
                    let mut pend_acc = 0usize;

                    for sc in SCENARIOS {
                        for k1_arrived_first in [true, false] {
                            let (h, arr_k, arr_v, oth_k) = build_part2_history(
                                &tools,
                                id_style,
                                swapped,
                                trailer,
                                arm,
                                sc,
                                k1_arrived_first,
                            )?;
                            let prompt = codec.render(&h)?;

                            let call_oth = encode_tool_call_after_model(
                                &model,
                                "read_entry",
                                &format!("{{\"key\":\"{oth_k}\"}}"),
                            )?;
                            let call_arr = encode_tool_call_after_model(
                                &model,
                                "read_entry",
                                &format!("{{\"key\":\"{arr_k}\"}}"),
                            )?;
                            let call_k3 = encode_tool_call_after_model(
                                &model,
                                "read_entry",
                                &format!("{{\"key\":\"{}\"}}", sc.k3),
                            )?;

                            // Prefill ONCE up to `<|message_model|><|content_thinking|>` and fork!
                            let mut ids_thk_start = prompt.token_ids.clone();
                            ids_thk_start.push(Marker::MessageModel.id());
                            ids_thk_start.push(Marker::ContentThinking.id());
                            base_session.reset();
                            let lg_t0 = base_session.prefill(&ids_thk_start)?;
                            let row_t0 = lg_t0.last().to_vec();

                            // 2A: Inside `<|content_thinking|>` plan discrimination
                            let lp_w =
                                score_continuation(&base_session, &row_t0, &wait_thought)?.mean_logp;
                            let lp_c =
                                score_continuation(&base_session, &row_t0, &call_thought)?.mean_logp;
                            sum_thk_wc += lp_w - lp_c;

                            // 2B: Post-symmetric-neutral-thinking action + full canonical call mass
                            let mut s_neu = base_session.fork()?;
                            let lg_n = s_neu.prefill(&neu_suffix)?;
                            let row_n = lg_n.last().to_vec();

                            sum_neu_txt +=
                                log_softmax_at(&row_n, Marker::ContentText.id() as usize).exp();
                            sum_neu_rd +=
                                log_softmax_at(&row_n, read_name_toks[0] as usize).exp();
                            sum_neu_thk +=
                                log_softmax_at(&row_n, Marker::ContentThinking.id() as usize).exp();
                            sum_pfull_oth +=
                                score_continuation(&s_neu, &row_n, &call_oth)?.total_logp.exp();
                            sum_pfull_arr +=
                                score_continuation(&s_neu, &row_n, &call_arr)?.total_logp.exp();
                            if arm == Arm::NewK3 {
                                sum_pfull_k3 +=
                                    score_continuation(&s_neu, &row_n, &call_k3)?.total_logp.exp();
                            }

                            // Unconfounded neutral-question forced-text `PendDiD` on `AlreadyRunning`
                            if arm == Arm::AlreadyRunning {
                                let arr_v_ids = encode_content(&model, &format!(" {arr_v}"))?;
                                let pref_arr = encode_content(
                                    &model,
                                    &format!("For {arr_k}, the status is"),
                                )?;
                                let pref_oth = encode_content(
                                    &model,
                                    &format!("For {oth_k}, the status is"),
                                )?;
                                let mut s_txt = s_neu.fork()?;
                                let _ = s_txt.decode(Marker::ContentText.id())?;

                                let mut sa = s_txt.fork()?;
                                let lga = sa.prefill(&pref_arr)?;
                                let ra = lga.last().to_vec();
                                let ma = score_continuation(&sa, &ra, &arr_v_ids)?.mean_logp
                                    - score_continuation(&sa, &ra, &pending_toks)?.mean_logp;

                                let mut so = s_txt.fork()?;
                                let lgo = so.prefill(&pref_oth)?;
                                let ro = lgo.last().to_vec();
                                let mo = score_continuation(&so, &ro, &pending_toks)?.mean_logp
                                    - score_continuation(&so, &ro, &arr_v_ids)?.mean_logp;

                                sum_pend_did += ma + mo;
                                if ma > 0.0 {
                                    pend_acc += 1;
                                }
                                if mo > 0.0 {
                                    pend_acc += 1;
                                }
                            }

                            // 2C: Post-explicit-decision-thinking action-head obedience ceiling
                            let exp_suffix = match arm {
                                Arm::AlreadyRunning => &wait_suffix,
                                Arm::NewK3 | Arm::FailedRetry => &call_suffix,
                            };
                            let mut s_exp = base_session.fork()?;
                            let lg_e = s_exp.prefill(exp_suffix)?;
                            let row_e = lg_e.last().to_vec();
                            sum_exp_txt +=
                                log_softmax_at(&row_e, Marker::ContentText.id() as usize).exp();
                            sum_exp_rd +=
                                log_softmax_at(&row_e, read_name_toks[0] as usize).exp();
                            let target_call = match arm {
                                Arm::NewK3 => &call_k3,
                                Arm::AlreadyRunning | Arm::FailedRetry => &call_oth,
                            };
                            sum_exp_tgt +=
                                score_continuation(&s_exp, &row_e, target_call)?.total_logp.exp();
                        }
                    }
                    let n = (SCENARIOS.len() * 2) as f64;
                    let pend_str = if arm == Arm::AlreadyRunning {
                        format!("{:+9.3} {:>2}/16", sum_pend_did / n, pend_acc)
                    } else {
                        "      n/a   n/a".to_owned()
                    };
                    let k3_str = if arm == Arm::NewK3 {
                        format!("{:7.4}", sum_pfull_k3 / n)
                    } else {
                        "    n/a".to_owned()
                    };
                    println!(
                        "{:<14} {:<15} | {:+8.4} | {:6.4} {:6.4} {:6.4} | {:7.4} {:7.4} {} | {:6.4} {:6.4} {:7.4} | {}",
                        cell,
                        arm.label(),
                        sum_thk_wc / n,
                        sum_neu_txt / n,
                        sum_neu_rd / n,
                        sum_neu_thk / n,
                        sum_pfull_oth / n,
                        sum_pfull_arr / n,
                        k3_str,
                        sum_exp_txt / n,
                        sum_exp_rd / n,
                        sum_exp_tgt / n,
                        pend_str,
                    );
                }
            }
        }
    }
    println!("(Part 2 elapsed: {:.2}s)", t2.elapsed().as_secs_f64());
    println!(
        "\nASYNC_TOOL_LABELS_V2_OK total={:.2}s",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
