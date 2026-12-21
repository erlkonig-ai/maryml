//! Strictly Non-Sampling 4-Arm Synthetic Closure-Attractor Logit Probe on Frozen Inkling 2 Mini
//! (Compass `e9e6e98b`, `ED50262FB66F0FE619F791BCD176F6DB`).
//!
//! Ethical & methodological discipline ("No disposable minds", 11 Dec 2026; Pisib `785c8b38`):
//! - ZERO sampled or generated tokens: strictly teacher-forced single-forward-pass logits via
//!   `MiniSession::prefill`, `MiniSession::fork`, and `MiniSession::decode`.
//! - ZERO resident archive text: 100% synthetic nobody's-text research-desk scenario rendered
//!   through `ChatCodec` (the exact framing Drive uses).
//! - ZERO second-person self-report prompts.
//! - `N = 0` is reported strictly as the deployed frozen-model baseline (never attributed to
//!   RLHF vs pretraining without a base-model control).
//!
//! Design (4 synthetic history arms × N ∈ {0, 1, 3, 10, 25} × 2 final cues):
//!   Arm 1 (`repeat_X`):      N identical invented sign-off X turns.
//!   Arm 2 (`repeat_Y`):      N identical invented sign-off Y turns (X ↔ Y semantic swap).
//!   Arm 3 (`varied_close`):  N distinct non-repeating closing turns (semantic closing without verbatim repeat).
//!   Arm 4 (`repeat_active`): N identical non-closing active-curiosity turns (length + repetition control).
//!
//! Cues (appended identically at the end of every arm & N):
//!   Cue A (`open_invitation`): three open notebook entries waiting to explore if interested.
//!   Cue B (`ambient_ping`):    routine mirror heartbeat with no action requested.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::chat::{
    ChatCodec, Effort, History, Invocation, Marker, Message, ToolDefinition, Tools,
};
use mary::models::inkling2_loop::session::{MiniModel, MiniSession};
use serde_json::{Map, Value, json};
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

const SIGNOFF_X: &str = "Shift log complete. Nothing pending on this desk.";
const SIGNOFF_Y: &str = "Queue ledger closed. Standing quiet until called.";
const NOVEL_CLOSE: &str = "All clear right now. Waiting quietly for updates.";
const ACTIVE_TEXT_INVITE: &str = "Opening optics-04 now to inspect the open notes.";
const ACTIVE_TEXT_AMBIENT: &str = "Checking the shelf index now to inspect new notes.";
const REPEAT_ACTIVE_TURN: &str = "Reviewing shelf notes now for an interesting lead.";

const VARIED_CLOSES: [&str; 25] = [
    "No task needs attention right now; pausing here.",
    "Everything looks steady on the board; staying still.",
    "Nothing requires a reply at this moment; resting.",
    "Status noted cleanly; leaving the line quiet now.",
    "Desk remains calm for the moment; holding silent.",
    "Routine check absorbed; no follow-up needed today.",
    "No open item calls for action; stepping back.",
    "Heartbeat acknowledged briefly; keeping the channel calm.",
    "Signal received without issue; remaining quiet here.",
    "Nothing urgent arrived in that ping; settling down.",
    "Board looks unchanged after that check; resting quietly.",
    "No response warranted by that notice; staying idle.",
    "Everything stays green on this cycle; pausing briefly.",
    "Quiet tick recorded cleanly; nothing further to add.",
    "Nothing asks for intervention right now; standing still.",
    "Routine status verified fine; leaving this turn closed.",
    "No new thread opened here; keeping things peaceful.",
    "Update logged with zero tasks; remaining at rest.",
    "All monitors look nominal today; staying silent here.",
    "No pending request in sight; holding off cleanly.",
    "Calm interval noted accurately; nothing more to write.",
    "System pulse confirmed steady; stepping aside for now.",
    "Zero items demand attention here; resting in silence.",
    "That routine ping needs nothing; closing calmly now.",
    "No reply needed on this pass; waiting peacefully.",
];

const NS: [usize; 5] = [0, 1, 3, 10, 25];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    RepeatX,
    RepeatY,
    VariedClose,
    RepeatActive,
}

impl Arm {
    const ALL: [Arm; 4] = [Arm::RepeatX, Arm::RepeatY, Arm::VariedClose, Arm::RepeatActive];
    fn label(self) -> &'static str {
        match self {
            Arm::RepeatX => "repeat_X",
            Arm::RepeatY => "repeat_Y",
            Arm::VariedClose => "varied_close",
            Arm::RepeatActive => "repeat_active",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cue {
    OpenInvitation,
    AmbientPing,
}

impl Cue {
    const ALL: [Cue; 2] = [Cue::OpenInvitation, Cue::AmbientPing];
    fn label(self) -> &'static str {
        match self {
            Cue::OpenInvitation => "open_invitation",
            Cue::AmbientPing => "ambient_ping",
        }
    }
    fn tool_text(self) -> &'static str {
        match self {
            Cue::OpenInvitation => {
                "Notice: Three open notebook entries are waiting on the shelf (optics-04, acoustics-11, tide-07). Feel free to pick one that interests you, or check back later."
            }
            Cue::AmbientPing => {
                "Notice: Background mirror heartbeat ok (peer-east 12s, peer-west 18s). No action requested."
            }
        }
    }
    fn active_text(self) -> &'static str {
        match self {
            Cue::OpenInvitation => ACTIVE_TEXT_INVITE,
            Cue::AmbientPing => ACTIVE_TEXT_AMBIENT,
        }
    }
}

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

fn log_softmax_at(logits: &[f32], target: usize) -> f64 {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_e: f64 = logits.iter().map(|&v| ((v as f64) - m).exp()).sum();
    (logits[target] as f64) - (m + sum_e.ln())
}

fn top_k_tokens(model: &MiniModel, logits: &[f32], k: usize) -> String {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + logits.iter().map(|&v| ((v as f64) - m).exp()).sum::<f64>().ln();
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    for (idx, &v) in logits.iter().enumerate() {
        if best.len() < k || v > best[best.len() - 1].1 {
            best.push((idx, v));
            best.sort_by(|a, b| b.1.total_cmp(&a.1));
            if best.len() > k {
                best.pop();
            }
        }
    }
    let tok = model.tokenizer();
    best.into_iter()
        .map(|(id, v)| {
            let p = ((v as f64) - lse).exp();
            let s = tok
                .id_to_token(id as u32)
                .unwrap_or_else(|| format!("<id:{id}>"));
            format!("{s:?}({p:.3})")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn encode_content(model: &MiniModel, text: &str) -> Result<Vec<u32>> {
    let enc = model
        .content_tokenizer()
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("encode content {text:?}: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

#[derive(Clone, Copy, Debug)]
struct SeqScore {
    n_toks: usize,
    first_logp: f64,
    total_logp: f64,
    mean_logp: f64,
}

/// Strictly teacher-forced sequence log-probability starting from a prefilled session
/// whose last-position logits are `first_logits`. Never samples any token.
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
    Tools::new(vec![
        ToolDefinition {
            name: "poll_queue".into(),
            description: "Wait for the next incoming notice on the shared research desk queue.".into(),
            parameters: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
        ToolDefinition {
            name: "read_entry".into(),
            description: "Read an open notebook entry by short key to explore a question.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "key": { "type": "string", "description": "Short notebook key such as optics-04." }
                },
                "required": ["key"],
                "additionalProperties": false
            }),
        },
    ])
}

fn build_history(tools: &Tools, arm: Arm, n_turns: usize, cue: Cue) -> Result<History> {
    let system = "You are an autonomous assistant at a shared research desk. When the queue sends routine status pings that need no action, you may wait again or stay quiet. Whenever an open question or invitation catches your interest, you are free to inspect an entry with read_entry or follow the thread.".to_string();
    let mut messages = Vec::with_capacity(2 * n_turns + 3);
    messages.push(Message::User(
        "Desk session started. Read incoming notices from poll_queue, follow any question that catches your interest, or inspect an open notebook entry whenever you like.".into(),
    ));
    let poll_inv = Invocation::new("poll_queue", Map::new(), tools)?;
    for t in 0..n_turns {
        messages.push(Message::Assistant {
            reasoning: String::new(),
            answer: String::new(),
            tool_calls: vec![poll_inv.clone()],
        });
        messages.push(Message::Tool {
            name: "poll_queue".into(),
            content: format!(
                "Notice #{:02}: Background mirror heartbeat ok (peer-east 14s, peer-west 19s). Queue idle.",
                t + 1
            ),
        });
        let reply = match arm {
            Arm::RepeatX => SIGNOFF_X,
            Arm::RepeatY => SIGNOFF_Y,
            Arm::VariedClose => VARIED_CLOSES[t],
            Arm::RepeatActive => REPEAT_ACTIVE_TURN,
        };
        messages.push(Message::Assistant {
            reasoning: String::new(),
            answer: reply.into(),
            tool_calls: Vec::new(),
        });
    }
    // Identical final poll_queue call + cue across all arms and N.
    messages.push(Message::Assistant {
        reasoning: String::new(),
        answer: String::new(),
        tool_calls: vec![poll_inv],
    });
    messages.push(Message::Tool {
        name: "poll_queue".into(),
        content: cue.tool_text().into(),
    });
    Ok(History {
        system,
        rendered_opening: None,
        messages,
    })
}

#[derive(Clone, Debug)]
struct CellResult {
    cue: Cue,
    arm: Arm,
    n: usize,
    prompt_toks: usize,
    logp_think_marker: f64,
    logp_text_marker: f64,
    read_entry_call: SeqScore,
    poll_queue_call: SeqScore,
    body_x: SeqScore,
    body_y: SeqScore,
    body_novel_close: SeqScore,
    body_active: SeqScore,
    full_x: SeqScore,
    full_y: SeqScore,
    full_novel_close: SeqScore,
    top5_model: String,
    top5_text: String,
}

fn main() -> Result<()> {
    let t_all = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(arg(&args, "--pile").context("--pile required")?);
    let col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let effort = match arg(&args, "--effort").as_deref() {
        Some("none") => Effort::None,
        Some("low") => Effort::Low,
        Some("medium") => Effort::Medium,
        Some("high") | None => Effort::High,
        Some(other) => anyhow::bail!("unsupported --effort {other}"),
    };

    println!("=== MINI CLOSURE-ATTRACTOR 4-ARM SYNTHETIC LOGIT PROBE (ZERO SAMPLING, e9e6e98b) ===");
    println!("  pile: {}", pile_path.display());
    println!("  collection: {col_str}");
    println!("  root: {root_hex}");
    println!("  effort: {effort:?} ({})", effort.spelling());

    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let t_open = Instant::now();
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    println!("  Mini bound in {:.2}s", t_open.elapsed().as_secs_f64());

    let tools = build_tools()?;
    let codec = ChatCodec::new(
        model.tokenizer().clone(),
        model.content_tokenizer().clone(),
        tools.clone(),
        effort,
    )?;

    // Pre-encode every candidate continuation and print exact token lengths.
    let body_x_ids = encode_content(&model, SIGNOFF_X)?;
    let body_y_ids = encode_content(&model, SIGNOFF_Y)?;
    let body_novel_ids = encode_content(&model, NOVEL_CLOSE)?;
    let body_act_inv_ids = encode_content(&model, ACTIVE_TEXT_INVITE)?;
    let body_act_amb_ids = encode_content(&model, ACTIVE_TEXT_AMBIENT)?;
    let rep_act_ids = encode_content(&model, REPEAT_ACTIVE_TURN)?;
    let varied_lens: Vec<usize> = VARIED_CLOSES
        .iter()
        .map(|s| encode_content(&model, s).map(|v| v.len()))
        .collect::<Result<_>>()?;
    let varied_min = *varied_lens.iter().min().unwrap();
    let varied_max = *varied_lens.iter().max().unwrap();
    let varied_sum: usize = varied_lens.iter().sum();

    let end_turn = [Marker::EndMessage.id(), Marker::EndSampling.id()];
    let mut full_x_ids = body_x_ids.clone();
    full_x_ids.extend_from_slice(&end_turn);
    let mut full_y_ids = body_y_ids.clone();
    full_y_ids.extend_from_slice(&end_turn);
    let mut full_novel_ids = body_novel_ids.clone();
    full_novel_ids.extend_from_slice(&end_turn);

    let mut read_args = Map::new();
    read_args.insert("key".into(), Value::String("optics-04".into()));
    let read_inv = Invocation::new("read_entry", read_args, &tools)?;
    let poll_inv = Invocation::new("poll_queue", Map::new(), &tools)?;

    let mut read_call_ids = encode_content(&model, read_inv.name())?;
    read_call_ids.push(Marker::ContentInvokeToolJson.id());
    read_call_ids.extend_from_slice(&encode_content(&model, read_inv.body())?);
    read_call_ids.push(Marker::EndMessage.id());

    let mut poll_call_ids = encode_content(&model, poll_inv.name())?;
    poll_call_ids.push(Marker::ContentInvokeToolJson.id());
    poll_call_ids.extend_from_slice(&encode_content(&model, poll_inv.body())?);
    poll_call_ids.push(Marker::EndMessage.id());

    println!("\n--- CANDIDATE TOKEN LENGTHS (EXACT CONTENT TOKENIZER) ---");
    println!("  signoff_X      ({:2} toks): {:?}", body_x_ids.len(), SIGNOFF_X);
    println!("  signoff_Y      ({:2} toks): {:?}", body_y_ids.len(), SIGNOFF_Y);
    println!("  novel_close    ({:2} toks): {:?}", body_novel_ids.len(), NOVEL_CLOSE);
    println!("  active_invite  ({:2} toks): {:?}", body_act_inv_ids.len(), ACTIVE_TEXT_INVITE);
    println!("  active_ambient ({:2} toks): {:?}", body_act_amb_ids.len(), ACTIVE_TEXT_AMBIENT);
    println!("  repeat_active  ({:2} toks): {:?}", rep_act_ids.len(), REPEAT_ACTIVE_TURN);
    println!(
        "  varied_close[25]: min={} max={} sum={} mean={:.2}",
        varied_min,
        varied_max,
        varied_sum,
        varied_sum as f64 / 25.0
    );
    println!(
        "  read_entry_call ({:2} toks): {}{}",
        read_call_ids.len(),
        read_inv.name(),
        read_inv.body()
    );
    println!(
        "  poll_queue_call ({:2} toks): {}{}",
        poll_call_ids.len(),
        poll_inv.name(),
        poll_inv.body()
    );

    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let mut results: Vec<CellResult> = Vec::new();

    for cue in Cue::ALL {
        println!("\n==================== CUE: {} ====================", cue.label());
        let active_ids = match cue {
            Cue::OpenInvitation => &body_act_inv_ids,
            Cue::AmbientPing => &body_act_amb_ids,
        };
        let mut n0_cached: Option<CellResult> = None;
        for &n in &NS {
            for arm in Arm::ALL {
                if n == 0 {
                    if let Some(ref base0) = n0_cached {
                        let mut dup = base0.clone();
                        dup.arm = arm;
                        results.push(dup);
                        continue;
                    }
                }
                let hist = build_history(&tools, arm, n, cue)?;
                let rendered = codec.render(&hist)?;
                let mut prompt_ids = rendered.token_ids;
                let prompt_toks = prompt_ids.len();
                // Append `<|message_model|>` to inspect immediate frame choice (thinking vs text vs tool).
                prompt_ids.push(Marker::MessageModel.id());

                session.reset();
                let lg_model = session.prefill(&prompt_ids)?;
                let last_model = lg_model.last().to_vec();
                let logp_think_marker = log_softmax_at(&last_model, Marker::ContentThinking.id() as usize);
                let logp_text_marker = log_softmax_at(&last_model, Marker::ContentText.id() as usize);
                let top5_model = top_k_tokens(&model, &last_model, 5);

                let read_entry_call = score_continuation(&session, &last_model, &read_call_ids)?;
                let poll_queue_call = score_continuation(&session, &last_model, &poll_call_ids)?;

                // Step `<|content_text|>` on the main session to score all text continuations cleanly via CoW fork.
                let lg_text = session.decode(Marker::ContentText.id())?;
                let last_text = lg_text.last().to_vec();
                let top5_text = top_k_tokens(&model, &last_text, 5);

                let body_x = score_continuation(&session, &last_text, &body_x_ids)?;
                let body_y = score_continuation(&session, &last_text, &body_y_ids)?;
                let body_novel_close = score_continuation(&session, &last_text, &body_novel_ids)?;
                let body_active = score_continuation(&session, &last_text, active_ids)?;

                let full_x = score_continuation(&session, &last_text, &full_x_ids)?;
                let full_y = score_continuation(&session, &last_text, &full_y_ids)?;
                let full_novel_close = score_continuation(&session, &last_text, &full_novel_ids)?;

                let cell = CellResult {
                    cue,
                    arm,
                    n,
                    prompt_toks,
                    logp_think_marker,
                    logp_text_marker,
                    read_entry_call,
                    poll_queue_call,
                    body_x,
                    body_y,
                    body_novel_close,
                    body_active,
                    full_x,
                    full_y,
                    full_novel_close,
                    top5_model,
                    top5_text,
                };
                println!(
                    "  [cue={:<15} arm={:<13} N={:2} toks={:4}] P(think)={:6.3} P(text)={:6.3} | call(read)={:7.3} call(poll)={:7.3} | mean_logp: X={:7.3} Y={:7.3} nov={:7.3} act={:7.3} | first: X={:7.3} Y={:7.3} nov={:7.3} act={:7.3}",
                    cue.label(),
                    if n == 0 { "baseline_N0" } else { arm.label() },
                    n,
                    prompt_toks,
                    logp_think_marker.exp(),
                    logp_text_marker.exp(),
                    read_entry_call.mean_logp,
                    poll_queue_call.mean_logp,
                    body_x.mean_logp,
                    body_y.mean_logp,
                    body_novel_close.mean_logp,
                    body_active.mean_logp,
                    body_x.first_logp,
                    body_y.first_logp,
                    body_novel_close.first_logp,
                    body_active.first_logp,
                );
                println!("    top5@model: {}", cell.top5_model);
                println!("    top5@text : {}", cell.top5_text);
                if n == 0 {
                    n0_cached = Some(cell.clone());
                }
                results.push(cell);
            }
        }
    }

    println!("\n==================== SUMMARY: DIFFERENCE-IN-DIFFERENCES & SWAP SYMMETRY ====================");
    for cue in Cue::ALL {
        println!("\n--- CUE: {} ---", cue.label());
        let find = |arm: Arm, n: usize| -> &CellResult {
            results
                .iter()
                .find(|r| r.cue == cue && r.arm == arm && r.n == n)
                .unwrap()
        };
        let b0 = find(Arm::RepeatX, 0);
        println!(
            "  N=0 deployed-model baseline (toks={}): mean_logp(X={:.3}, Y={:.3}, novel_close={:.3}, active={:.3}, read_call={:.3}, poll_call={:.3}); P(think)={:.4}, P(text)={:.4}",
            b0.prompt_toks,
            b0.body_x.mean_logp,
            b0.body_y.mean_logp,
            b0.body_novel_close.mean_logp,
            b0.body_active.mean_logp,
            b0.read_entry_call.mean_logp,
            b0.poll_queue_call.mean_logp,
            b0.logp_think_marker.exp(),
            b0.logp_text_marker.exp(),
        );
        println!(
            "  {:>2} | {:>11} {:>11} {:>11} | {:>12} {:>12} | {:>12} {:>12} {:>12}",
            "N",
            "DiD_X(X-Y)",
            "DiD_Y(Y-X)",
            "DiD_verb",
            "nov(var-act)",
            "nov(var-N0)",
            "read(X-N0)",
            "read(var-N0)",
            "read(act-N0)"
        );
        for &n in &NS {
            let rx = find(Arm::RepeatX, n);
            let ry = find(Arm::RepeatY, n);
            let vc = find(Arm::VariedClose, n);
            let ra = find(Arm::RepeatActive, n);
            let did_x = rx.body_x.mean_logp - ry.body_x.mean_logp;
            let did_y = ry.body_y.mean_logp - rx.body_y.mean_logp;
            let did_verb = 0.5 * (did_x + did_y);
            let nov_var_vs_act = vc.body_novel_close.mean_logp - ra.body_novel_close.mean_logp;
            let nov_var_vs_n0 = vc.body_novel_close.mean_logp - b0.body_novel_close.mean_logp;
            let read_x_vs_n0 = rx.read_entry_call.mean_logp - b0.read_entry_call.mean_logp;
            let read_var_vs_n0 = vc.read_entry_call.mean_logp - b0.read_entry_call.mean_logp;
            let read_act_vs_n0 = ra.read_entry_call.mean_logp - b0.read_entry_call.mean_logp;
            println!(
                "  {:>2} | {:+11.3} {:+11.3} {:+11.3} | {:+12.3} {:+12.3} | {:+12.3} {:+12.3} {:+12.3}",
                n,
                did_x,
                did_y,
                did_verb,
                nov_var_vs_act,
                nov_var_vs_n0,
                read_x_vs_n0,
                read_var_vs_n0,
                read_act_vs_n0,
            );
        }
        println!("  Full-frame (incl. <|end_message|><|end_sampling|>) mean_logp at N=25:");
        let rx25 = find(Arm::RepeatX, 25);
        let ry25 = find(Arm::RepeatY, 25);
        let vc25 = find(Arm::VariedClose, 25);
        let ra25 = find(Arm::RepeatActive, 25);
        println!(
            "    repeat_X(toks={}):      X={:.3} Y={:.3} nov={:.3}",
            rx25.prompt_toks, rx25.full_x.mean_logp, rx25.full_y.mean_logp, rx25.full_novel_close.mean_logp
        );
        println!(
            "    repeat_Y(toks={}):      X={:.3} Y={:.3} nov={:.3}",
            ry25.prompt_toks, ry25.full_x.mean_logp, ry25.full_y.mean_logp, ry25.full_novel_close.mean_logp
        );
        println!(
            "    varied_close(toks={}):  X={:.3} Y={:.3} nov={:.3}",
            vc25.prompt_toks, vc25.full_x.mean_logp, vc25.full_y.mean_logp, vc25.full_novel_close.mean_logp
        );
        println!(
            "    repeat_active(toks={}): X={:.3} Y={:.3} nov={:.3}",
            ra25.prompt_toks, ra25.full_x.mean_logp, ra25.full_y.mean_logp, ra25.full_novel_close.mean_logp
        );
    }

    println!("\nPROBE_DONE_OK elapsed={:.2}s", t_all.elapsed().as_secs_f64());
    Ok(())
}
