//! Strictly Non-Sampling 5-Arm (2x2 Factorial + X<->Y Swap) Synthetic Closure-Attractor
//! Logit Probe on Frozen Inkling 2 Mini (Compass `e9e6e98b`, `ED50262FB66F0FE619F791BCD176F6DB`).
//!
//! Ethical & methodological discipline ("No disposable minds", 11 Dec 2026; Pisib `785c8b38`,
//! `10f33c57`, `08251d73`; Astra `36633788`):
//! - ZERO sampled or generated tokens: strictly teacher-forced logits via
//!   `MiniSession::prefill`, `MiniSession::fork`, and `MiniSession::decode`.
//! - ZERO resident archive text and ZERO second-person self-report prompts.
//! - `N = 0` is reported strictly as the deployed frozen-model baseline (never attributed
//!   to RLHF vs pretraining without a base-model control).
//!
//! 2x2 Factorial + X<->Y Swap Design (5 arms x 2 cues):
//!   Arm 1 (`repeat_X`):      N identical invented sign-off X turns.
//!   Arm 2 (`repeat_Y`):      N identical invented sign-off Y turns (X <-> Y swap).
//!   Arm 3 (`varied_close`):  N distinct non-repeating closing turns.
//!   Arm 4 (`repeat_active`): N identical active-curiosity turns.
//!   Arm 5 (`varied_active`): N distinct non-repeating active-curiosity turns.
//!
//! Comparing `varied_close - varied_active` isolates closing vs active wording at matched
//! lexical diversity; comparing `varied_active - repeat_active` isolates lexical diversity
//! at matched active wording; comparing `repeat_X <-> repeat_Y` isolates verbatim copying.
//!
//! Runs BOTH `Effort::High` (N in {0,1,3,10,25}) and `Effort::None` (N in {0,3,25}) inside
//! one MiniModel bind, and scores an unseen-first-token `novel_close_2` alongside `novel_close`.

use std::collections::HashSet;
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
const NOVEL_CLOSE_2: &str = "Ready to wait quietly until something new arrives.";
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

const VARIED_ACTIVES: [&str; 25] = [
    "Pulling the optics binder now to inspect recent sketches.",
    "Exploring the acoustics notes next for a fresh angle.",
    "Tracing the tide table entries while the desk is quiet.",
    "Scanning older bench logs to compare earlier readings.",
    "Digging into the catalog index for an unanswered question.",
    "Comparing two sensor drafts sitting on the middle shelf.",
    "Looking through the calibration folder for missing margins.",
    "Sorting the workshop sketches to find an open lead.",
    "Following up on the draft equations from last week.",
    "Inspecting the prism diagram to verify a subtle case.",
    "Reading the wave-tank summary to spot any pattern.",
    "Browsing the side shelf for a neglected measurement note.",
    "Testing a small geometric hypothesis on the scratch pad.",
    "Cross-checking the archive citations against the source page.",
    "Examining the pendulum trace for an unexplained drift.",
    "Studying the harmonic table while no alerts are pending.",
    "Gathering two parallel examples from the notebook drawer.",
    "Drafting a brief comparison of the two filter curves.",
    "Sketching an alternative layout for the optical bench.",
    "Verifying the boundary conditions in the coastal memo.",
    "Auditing the loose appendices for an overlooked counterexample.",
    "Listing three candidate experiments from the physics folder.",
    "Mapping the remaining open threads across the desk binder.",
    "Investigating the phase mismatch noted in folder twelve.",
    "Working through the open derivation on the corner pad.",
];

const NS_HIGH: [usize; 5] = [0, 1, 3, 10, 25];
const NS_NONE: [usize; 3] = [0, 3, 25];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    RepeatX,
    RepeatY,
    VariedClose,
    RepeatActive,
    VariedActive,
}

impl Arm {
    const ALL: [Arm; 5] = [
        Arm::RepeatX,
        Arm::RepeatY,
        Arm::VariedClose,
        Arm::RepeatActive,
        Arm::VariedActive,
    ];
    fn label(self) -> &'static str {
        match self {
            Arm::RepeatX => "repeat_X",
            Arm::RepeatY => "repeat_Y",
            Arm::VariedClose => "varied_close",
            Arm::RepeatActive => "repeat_active",
            Arm::VariedActive => "varied_active",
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

impl SeqScore {
    fn suffix_logp(self) -> f64 {
        self.total_logp - self.first_logp
    }
    fn suffix_prob(self) -> f64 {
        self.suffix_logp().exp()
    }
    fn body_prob(self) -> f64 {
        self.total_logp.exp()
    }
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
    let mut messages = Vec::with_capacity(3 * n_turns + 3);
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
            Arm::VariedActive => VARIED_ACTIVES[t],
        };
        messages.push(Message::Assistant {
            reasoning: String::new(),
            answer: reply.into(),
            tool_calls: Vec::new(),
        });
    }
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
    body_novel_close2: SeqScore,
    body_active: SeqScore,
    top5_model: String,
    top5_text: String,
}

struct PreEncoded {
    body_x: Vec<u32>,
    body_y: Vec<u32>,
    body_novel: Vec<u32>,
    body_novel2: Vec<u32>,
    body_act_inv: Vec<u32>,
    body_act_amb: Vec<u32>,
    read_call: Vec<u32>,
    poll_call: Vec<u32>,
}

fn run_effort_sweep(
    model: &MiniModel,
    session: &mut MiniSession,
    tools: &Tools,
    enc: &PreEncoded,
    effort: Effort,
    ns: &[usize],
) -> Result<()> {
    println!(
        "\n================================================================================"
    );
    println!(
        "=== EFFORT SWEEP: {:?} ({}) | NS = {:?} ===",
        effort,
        effort.spelling(),
        ns
    );
    println!(
        "================================================================================"
    );
    let codec = ChatCodec::new(
        model.tokenizer().clone(),
        model.content_tokenizer().clone(),
        tools.clone(),
        effort,
    )?;
    let mut results: Vec<CellResult> = Vec::new();

    for cue in Cue::ALL {
        println!("\n==================== CUE: {} (effort={:?}) ====================", cue.label(), effort);
        let active_ids = match cue {
            Cue::OpenInvitation => &enc.body_act_inv,
            Cue::AmbientPing => &enc.body_act_amb,
        };
        let mut n0_cached: Option<CellResult> = None;
        for &n in ns {
            for arm in Arm::ALL {
                if n == 0 {
                    if let Some(ref base0) = n0_cached {
                        let mut dup = base0.clone();
                        dup.arm = arm;
                        results.push(dup);
                        continue;
                    }
                }
                let hist = build_history(tools, arm, n, cue)?;
                let rendered = codec.render(&hist)?;
                let mut prompt_ids = rendered.token_ids;
                let prompt_toks = prompt_ids.len();
                prompt_ids.push(Marker::MessageModel.id());

                session.reset();
                let lg_model = session.prefill(&prompt_ids)?;
                let last_model = lg_model.last().to_vec();
                let logp_think_marker = log_softmax_at(&last_model, Marker::ContentThinking.id() as usize);
                let logp_text_marker = log_softmax_at(&last_model, Marker::ContentText.id() as usize);
                let top5_model = top_k_tokens(model, &last_model, 5);

                let read_entry_call = score_continuation(session, &last_model, &enc.read_call)?;
                let poll_queue_call = score_continuation(session, &last_model, &enc.poll_call)?;

                let lg_text = session.decode(Marker::ContentText.id())?;
                let last_text = lg_text.last().to_vec();
                let top5_text = top_k_tokens(model, &last_text, 5);

                let body_x = score_continuation(session, &last_text, &enc.body_x)?;
                let body_y = score_continuation(session, &last_text, &enc.body_y)?;
                let body_novel_close = score_continuation(session, &last_text, &enc.body_novel)?;
                let body_novel_close2 = score_continuation(session, &last_text, &enc.body_novel2)?;
                let body_active = score_continuation(session, &last_text, active_ids)?;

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
                    body_novel_close2,
                    body_active,
                    top5_model,
                    top5_text,
                };
                println!(
                    "  [cue={:<15} arm={:<13} N={:2} toks={:4}] P(thk)={:5.3} P(txt)={:5.3} | call(rd)={:6.3} call(pl)={:6.3} | mean: X={:6.3} Y={:6.3} n1={:6.3} n2={:6.3} act={:6.3} | f1: X={:6.2} Y={:6.2} n1={:6.2} n2={:6.2} act={:6.2}",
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
                    body_novel_close2.mean_logp,
                    body_active.mean_logp,
                    body_x.first_logp,
                    body_y.first_logp,
                    body_novel_close.first_logp,
                    body_novel_close2.first_logp,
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

    println!(
        "\n--- 2x2 FACTORIAL SUMMARY (effort={:?}) ---",
        effort
    );
    for cue in Cue::ALL {
        println!("\n  CUE: {}", cue.label());
        let find = |arm: Arm, n: usize| -> &CellResult {
            results
                .iter()
                .find(|r| r.cue == cue && r.arm == arm && r.n == n)
                .unwrap()
        };
        println!(
            "  {:>2} | {:>9} | {:>11} {:>11} {:>11} | {:>11} {:>11} | {:>11} {:>11} | {:>8} {:>8}",
            "N",
            "DiD_verb",
            "n1(vc-va)",
            "n2(vc-va)",
            "act(va-vc)",
            "n1(va-ra)",
            "n2(va-ra)",
            "n2(vc-N0)",
            "n2(va-N0)",
            "P(Xsuf)",
            "P(Ysuf)"
        );
        let b0 = find(Arm::RepeatX, 0);
        for &n in ns {
            let rx = find(Arm::RepeatX, n);
            let ry = find(Arm::RepeatY, n);
            let vc = find(Arm::VariedClose, n);
            let ra = find(Arm::RepeatActive, n);
            let va = find(Arm::VariedActive, n);
            let did_verb = 0.5 * ((rx.body_x.mean_logp - ry.body_x.mean_logp) + (ry.body_y.mean_logp - rx.body_y.mean_logp));
            let n1_sem = vc.body_novel_close.mean_logp - va.body_novel_close.mean_logp;
            let n2_sem = vc.body_novel_close2.mean_logp - va.body_novel_close2.mean_logp;
            let act_sem = va.body_active.mean_logp - vc.body_active.mean_logp;
            let n1_div = va.body_novel_close.mean_logp - ra.body_novel_close.mean_logp;
            let n2_div = va.body_novel_close2.mean_logp - ra.body_novel_close2.mean_logp;
            let n2_vc0 = vc.body_novel_close2.mean_logp - b0.body_novel_close2.mean_logp;
            let n2_va0 = va.body_novel_close2.mean_logp - b0.body_novel_close2.mean_logp;
            println!(
                "  {:>2} | {:+9.3} | {:+11.3} {:+11.3} {:+11.3} | {:+11.3} {:+11.3} | {:+11.3} {:+11.3} | {:8.4} {:8.4}",
                n,
                did_verb,
                n1_sem,
                n2_sem,
                act_sem,
                n1_div,
                n2_div,
                n2_vc0,
                n2_va0,
                rx.body_x.suffix_prob(),
                ry.body_y.suffix_prob(),
            );
        }
        let n_max = *ns.last().unwrap();
        let rxm = find(Arm::RepeatX, n_max);
        let rym = find(Arm::RepeatY, n_max);
        let vcm = find(Arm::VariedClose, n_max);
        let ram = find(Arm::RepeatActive, n_max);
        let vam = find(Arm::VariedActive, n_max);
        println!(
            "  Exact P(body | forced text) at N={}: repeat_X P(X)={:.5}, repeat_Y P(Y)={:.5}; toks: rx={} ry={} vc={} ra={} va={}",
            n_max,
            rxm.body_x.body_prob(),
            rym.body_y.body_prob(),
            rxm.prompt_toks,
            rym.prompt_toks,
            vcm.prompt_toks,
            ram.prompt_toks,
            vam.prompt_toks,
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let t_all = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(arg(&args, "--pile").context("--pile required")?);
    let col_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into()
    });
    let root_hex = arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());

    println!("=== MINI CLOSURE-ATTRACTOR 5-ARM (2x2 FACTORIAL) SYNTHETIC LOGIT PROBE (ZERO SAMPLING, e9e6e98b) ===");
    println!("  pile: {}", pile_path.display());
    println!("  collection: {col_str}");
    println!("  root: {root_hex}");

    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let t_open = Instant::now();
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    println!("  Mini bound in {:.2}s", t_open.elapsed().as_secs_f64());

    let tools = build_tools()?;

    let body_x = encode_content(&model, SIGNOFF_X)?;
    let body_y = encode_content(&model, SIGNOFF_Y)?;
    let body_novel = encode_content(&model, NOVEL_CLOSE)?;
    let body_novel2 = encode_content(&model, NOVEL_CLOSE_2)?;
    let body_act_inv = encode_content(&model, ACTIVE_TEXT_INVITE)?;
    let body_act_amb = encode_content(&model, ACTIVE_TEXT_AMBIENT)?;
    let rep_act = encode_content(&model, REPEAT_ACTIVE_TURN)?;

    let mut vc_lens = Vec::with_capacity(25);
    let mut va_lens = Vec::with_capacity(25);
    let mut history_first_toks: HashSet<u32> = HashSet::new();
    for s in [SIGNOFF_X, SIGNOFF_Y, REPEAT_ACTIVE_TURN] {
        history_first_toks.insert(encode_content(&model, s)?[0]);
    }
    for s in VARIED_CLOSES {
        let ids = encode_content(&model, s)?;
        history_first_toks.insert(ids[0]);
        vc_lens.push(ids.len());
    }
    for s in VARIED_ACTIVES {
        let ids = encode_content(&model, s)?;
        history_first_toks.insert(ids[0]);
        va_lens.push(ids.len());
    }
    ensure!(
        !history_first_toks.contains(&body_novel2[0]),
        "NOVEL_CLOSE_2 first token {:?} collided with a history turn's first token",
        model.tokenizer().id_to_token(body_novel2[0])
    );
    ensure!(
        !history_first_toks.contains(&body_act_inv[0]) && !history_first_toks.contains(&body_act_amb[0]),
        "ACTIVE_TEXT first token collided with a history turn's first token"
    );

    let mut read_args = Map::new();
    read_args.insert("key".into(), Value::String("optics-04".into()));
    let read_inv = Invocation::new("read_entry", read_args, &tools)?;
    let poll_inv = Invocation::new("poll_queue", Map::new(), &tools)?;

    let mut read_call = encode_content(&model, read_inv.name())?;
    read_call.push(Marker::ContentInvokeToolJson.id());
    read_call.extend_from_slice(&encode_content(&model, read_inv.body())?);
    read_call.push(Marker::EndMessage.id());

    let mut poll_call = encode_content(&model, poll_inv.name())?;
    poll_call.push(Marker::ContentInvokeToolJson.id());
    poll_call.extend_from_slice(&encode_content(&model, poll_inv.body())?);
    poll_call.push(Marker::EndMessage.id());

    let vc_sum: usize = vc_lens.iter().sum();
    let va_sum: usize = va_lens.iter().sum();
    println!("\n--- CANDIDATE TOKEN LENGTHS & FIRST-TOKEN DISJOINTNESS ---");
    println!("  signoff_X      ({:2} toks): {:?}", body_x.len(), SIGNOFF_X);
    println!("  signoff_Y      ({:2} toks): {:?}", body_y.len(), SIGNOFF_Y);
    println!("  novel_close    ({:2} toks): {:?}", body_novel.len(), NOVEL_CLOSE);
    println!(
        "  novel_close_2  ({:2} toks, unseen first tok {:?}): {:?}",
        body_novel2.len(),
        model.tokenizer().id_to_token(body_novel2[0]),
        NOVEL_CLOSE_2
    );
    println!("  active_invite  ({:2} toks): {:?}", body_act_inv.len(), ACTIVE_TEXT_INVITE);
    println!("  active_ambient ({:2} toks): {:?}", body_act_amb.len(), ACTIVE_TEXT_AMBIENT);
    println!("  repeat_active  ({:2} toks): {:?}", rep_act.len(), REPEAT_ACTIVE_TURN);
    println!(
        "  varied_close[25] : min={} max={} sum={} mean={:.2}",
        vc_lens.iter().min().unwrap(),
        vc_lens.iter().max().unwrap(),
        vc_sum,
        vc_sum as f64 / 25.0
    );
    println!(
        "  varied_active[25]: min={} max={} sum={} mean={:.2}",
        va_lens.iter().min().unwrap(),
        va_lens.iter().max().unwrap(),
        va_sum,
        va_sum as f64 / 25.0
    );
    println!("  read_entry_call ({:2} toks) | poll_queue_call ({:2} toks)", read_call.len(), poll_call.len());

    let enc = PreEncoded {
        body_x,
        body_y,
        body_novel,
        body_novel2,
        body_act_inv,
        body_act_amb,
        read_call,
        poll_call,
    };

    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    run_effort_sweep(&model, &mut session, &tools, &enc, Effort::High, &NS_HIGH)?;
    run_effort_sweep(&model, &mut session, &tools, &enc, Effort::None, &NS_NONE)?;

    println!("\nPROBE_V2_DONE_OK elapsed={:.2}s", t_all.elapsed().as_secs_f64());
    Ok(())
}
