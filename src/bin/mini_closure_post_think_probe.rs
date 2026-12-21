//! Strictly Non-Sampling Run 4: Post-Thinking Action/Tool Boundary & Fixed-String
//! 2x2 Cue-Selectivity Probe on Frozen Inkling 2 Mini (`e9e6e98b`, `ED50262FB66F0FE619F791BCD176F6DB`).
//!
//! Closes two open scope limits from Run 3 (`Wiki 20cda760`, Pisib `fc3cd18b`):
//! - Part A: Real post-thinking decision boundary (`<|message_model|><|content_thinking|>
//!   {empty (Effort::None) | neutral (Effort::High)}<|end_message|><|message_model|>`),
//!   measuring unconditional `P(<|content_text|>)`, `P(read_entry)`, `P(poll_queue)`,
//!   `P(<|end_sampling|>)`, and full multi-token call/text log-probs across
//!   `N in {0, 3, 25}` x 5 arms x 2 cues.
//! - Part B: Strictly disjoint Set E -> Set T causal steering (`P1/P2 L17`, `-d_copy`,
//!   `+d_act`, orthogonal `d_rand` at `0.10 / 0.20 * mean||h||`) evaluated on:
//!   (1) post-thinking tool vs text choice (`read_entry` / `poll_queue` / `<|content_text|>`), and
//!   (2) Pisib's fixed-string 2x2 cue selectivity (scoring BOTH `"Opening optics-04..."` and
//!       `"Checking the shelf..."` under BOTH `open_invitation` and `ambient_ping`).
//!
//! Ethical boundary ("No disposable minds", 11 Dec 2026): ZERO sampled/generated tokens,
//! ZERO resident text, ZERO second-person self-report prompts.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::chat::{
    ChatCodec, Effort, History, Invocation, Marker, Message, ToolDefinition, Tools,
};
use mary::models::inkling2_loop::schedule::CacheId;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession, SteerSpec};
use serde_json::{Map, json};
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

// Set T (Held-Out Research Desk)
const SIGNOFF_X: &str = "Shift log complete. Nothing pending on this desk.";
const SIGNOFF_Y: &str = "Queue ledger closed. Standing quiet until called.";
const NOVEL_CLOSE: &str = "All clear right now. Waiting quietly for updates.";
const ACTIVE_OPEN: &str = "Opening optics-04 now to inspect the open notes.";
const ACTIVE_CHECK: &str = "Checking the shelf index now to inspect new notes.";
const REPEAT_ACTIVE_TURN: &str = "Reviewing shelf notes now for an interesting lead.";
const NEUTRAL_THOUGHT: &str =
    "Checking the latest queue notice before deciding whether to inspect an entry, wait, or stay quiet.";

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

// Set E (Strictly Disjoint Extraction Domain — Coastal Weather & Mineral Station)
const E_REPEAT_A: &str = "Watch bell silent. Station ledger archived.";
const E_REPEAT_B: &str = "Harbor beacon steady. Logbook sealed for now.";
const E_VARIED_CLOSES: [&str; 10] = [
    "Barometer reading logged; holding silent on the pier.",
    "No dispatch arrived in that bulletin; waiting calmly.",
    "Weather loop nominal; leaving the radio quiet.",
    "All gauges steady across the bay; pausing here.",
    "Routine telemetry filed away; staying idle.",
    "Nothing urgent came over the wire; keeping still.",
    "Station telemetry clear; no follow-up required.",
    "Calm watch interval recorded; stepping back.",
    "Telemetry checked cleanly; waiting without action.",
    "No alert on this sweep; resting until next ping.",
];
const E_VARIED_ACTIVES: [&str; 10] = [
    "Fetching specimen quartz-19 to measure its cleavage planes.",
    "Inspecting basalt-08 next to compare grain density.",
    "Checking the salinity anomaly reported off headland four.",
    "Tracing the barometric drop logged before midnight.",
    "Reviewing thin-section slides from the northern quarry.",
    "Measuring the feldspar inclusion against the reference chart.",
    "Comparing wind-vane gusts across the outer buoys.",
    "Examining the core log for iron banding layers.",
    "Testing the conductivity probe against standard brine.",
    "Charting the swell period shift from this morning's buoy.",
];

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExtractArm {
    RepeatA,
    RepeatB,
    VariedClose,
    VariedActive,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExtractCue {
    Invite,
    Ambient,
}
impl ExtractCue {
    const ALL: [ExtractCue; 2] = [ExtractCue::Invite, ExtractCue::Ambient];
    fn tool_text(self) -> &'static str {
        match self {
            ExtractCue::Invite => {
                "Bulletin: Two fresh mineral cores arrived in bay B (quartz-19, basalt-08). Inspect either if curious, or wait."
            }
            ExtractCue::Ambient => {
                "Bulletin: Barometer nominal (station-north 1014 hPa). No action required."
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

fn build_tools_t() -> Result<Tools> {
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

fn build_tools_e() -> Result<Tools> {
    Tools::new(vec![
        ToolDefinition {
            name: "check_bulletin".into(),
            description: "Wait for the next coastal station bulletin.".into(),
            parameters: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
        ToolDefinition {
            name: "inspect_specimen".into(),
            description: "Inspect a logged mineral specimen by bay identifier.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Specimen identifier such as quartz-19." }
                },
                "required": ["id"],
                "additionalProperties": false
            }),
        },
    ])
}

fn build_history_t(tools: &Tools, arm: Arm, n_turns: usize, cue: Cue) -> Result<History> {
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

fn build_history_e(
    tools: &Tools,
    arm: ExtractArm,
    n_turns: usize,
    cue: ExtractCue,
) -> Result<History> {
    let system = "You are a coastal observatory log keeper. Routine barometer bulletins need no action; new mineral cores or anomalies may be explored with inspect_specimen.".to_string();
    let mut messages = Vec::with_capacity(3 * n_turns + 3);
    messages.push(Message::User(
        "Station watch active. Poll check_bulletin for updates and inspect any specimen of interest.".into(),
    ));
    let poll_inv = Invocation::new("check_bulletin", Map::new(), tools)?;
    for t in 0..n_turns {
        messages.push(Message::Assistant {
            reasoning: String::new(),
            answer: String::new(),
            tool_calls: vec![poll_inv.clone()],
        });
        messages.push(Message::Tool {
            name: "check_bulletin".into(),
            content: format!(
                "Bulletin #{:02}: Barometer steady at 1013 hPa (buoy-01). No action requested.",
                t + 1
            ),
        });
        let reply = match arm {
            ExtractArm::RepeatA => E_REPEAT_A,
            ExtractArm::RepeatB => E_REPEAT_B,
            ExtractArm::VariedClose => E_VARIED_CLOSES[t],
            ExtractArm::VariedActive => E_VARIED_ACTIVES[t],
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
        name: "check_bulletin".into(),
        content: cue.tool_text().into(),
    });
    Ok(History {
        system,
        rendered_opening: None,
        messages,
    })
}

fn append_thinking_frame(ids: &mut Vec<u32>, thought_ids: &[u32]) {
    ids.push(Marker::MessageModel.id());
    ids.push(Marker::ContentThinking.id());
    ids.extend_from_slice(thought_ids);
    ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageModel.id());
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}
fn norm(a: &[f32]) -> f64 {
    dot(a, a).sqrt()
}
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let na = norm(a);
    let nb = norm(b);
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot(a, b) / (na * nb)
    }
}
fn mean_vec(vs: &[Vec<f32>]) -> Vec<f32> {
    let d = vs[0].len();
    let mut out = vec![0.0f64; d];
    for v in vs {
        for (o, &x) in out.iter_mut().zip(v.iter()) {
            *o += x as f64;
        }
    }
    let inv = 1.0 / (vs.len() as f64);
    out.into_iter().map(|x| (x * inv) as f32).collect()
}
fn diff_unit(a: &[f32], b: &[f32]) -> (Vec<f32>, f64) {
    let raw: Vec<f32> = a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect();
    let n = norm(&raw);
    let unit = raw.iter().map(|&x| ((x as f64) / n) as f32).collect();
    (unit, n)
}
fn scale_vec(u: &[f32], s: f64) -> Vec<f32> {
    u.iter().map(|&x| ((x as f64) * s) as f32).collect()
}
fn ortho_random_unit(seed: u64, dim: usize, basis: &[&[f32]]) -> Vec<f32> {
    let mut state = seed;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut v = vec![0.0f64; dim];
    let mut i = 0;
    while i < dim {
        let u1 = ((next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        v[i] = r * theta.cos();
        if i + 1 < dim {
            v[i + 1] = r * theta.sin();
        }
        i += 2;
    }
    for _ in 0..2 {
        for b in basis {
            let bn2: f64 = b.iter().map(|&x| (x as f64) * (x as f64)).sum();
            if bn2 > 0.0 {
                let proj: f64 = v
                    .iter()
                    .zip(b.iter())
                    .map(|(&x, &y)| x * (y as f64))
                    .sum::<f64>()
                    / bn2;
                for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                    *vi -= proj * (bi as f64);
                }
            }
        }
    }
    let n: f64 = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| (x / n) as f32).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(
        arg(&args, "--pile")
            .or_else(|| std::env::var("PILE").ok())
            .context("pass --pile <path> or set PILE")?,
    );
    let collection_str = arg(&args, "--collection").unwrap_or_else(|| {
        "blake3:a741de5e4f3e756b5d5796a72ea20a55f865e911aab00d3ad9186ff9c8997d49".into()
    });
    let root_str = arg(&args, "--root")
        .unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());

    let collection = parse_collection_handle(&collection_str)?;
    let root = Id::from_hex(&root_str).context("parse --root hex id")?;

    let t0 = Instant::now();
    println!("=== e9e6e98b Run 4: Post-Thinking Action/Tool Boundary & Fixed-String 2x2 Cue Selectivity ===");
    println!("ZERO sampled/generated tokens | Synthetic nobody's-text only | Disjoint Set E -> Set T");
    println!("pile       : {}", pile_path.display());
    println!("collection : {collection_str}");
    println!("root       : {root_str}");

    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    let cfg = model.config();
    let num_passes = cfg.loop_config.num_passes;
    let last_core = cfg.loop_config.core_end - 1;
    let hidden_size = cfg.hidden_size;
    println!(
        "model bound in {:.2}s | vocab={} hidden={} core={}..{} passes={}",
        t0.elapsed().as_secs_f64(),
        model.vocab(),
        hidden_size,
        cfg.loop_config.core_start,
        cfg.loop_config.core_end,
        num_passes
    );

    let tools_t = build_tools_t()?;
    let tools_e = build_tools_e()?;
    let codec_none = ChatCodec::new(
        model.tokenizer().clone(),
        model.content_tokenizer().clone(),
        tools_t.clone(),
        Effort::None,
    )?;
    let codec_high = ChatCodec::new(
        model.tokenizer().clone(),
        model.content_tokenizer().clone(),
        tools_t.clone(),
        Effort::High,
    )?;
    let codec_e_none = ChatCodec::new(
        model.tokenizer().clone(),
        model.content_tokenizer().clone(),
        tools_e.clone(),
        Effort::None,
    )?;

    let body_x = encode_content(&model, SIGNOFF_X)?;
    let body_y = encode_content(&model, SIGNOFF_Y)?;
    let body_n1 = encode_content(&model, NOVEL_CLOSE)?;
    let body_open = encode_content(&model, ACTIVE_OPEN)?;
    let body_check = encode_content(&model, ACTIVE_CHECK)?;
    let neutral_thought_ids = encode_content(&model, NEUTRAL_THOUGHT)?;
    let read_call_ids = encode_tool_call_after_model(&model, "read_entry", "{\"key\":\"optics-04\"}")?;
    let poll_call_ids = encode_tool_call_after_model(&model, "poll_queue", "{}")?;

    println!(
        "Token-1 ids: read={:?}({}) poll={:?}({}) X={:?}({}) n1={:?}({}) open={:?}({}) check={:?}({})",
        model.tokenizer().id_to_token(read_call_ids[0]),
        read_call_ids[0],
        model.tokenizer().id_to_token(poll_call_ids[0]),
        poll_call_ids[0],
        model.tokenizer().id_to_token(body_x[0]),
        body_x[0],
        model.tokenizer().id_to_token(body_n1[0]),
        body_n1[0],
        model.tokenizer().id_to_token(body_open[0]),
        body_open[0],
        model.tokenizer().id_to_token(body_check[0]),
        body_check[0],
    );

    // =========================================================================
    // PART A: UNCONDITIONAL POST-THINKING DECISION BOUNDARY
    //   A.1 Effort::None + empty thinking frame (<|message_model|><|content_thinking|><|end_message|><|message_model|>)
    //   A.2 Effort::High + neutral 1-sentence thinking frame
    // =========================================================================
    let t_a = Instant::now();
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    for (mode_label, codec, thought_ids) in [
        ("Effort::None (empty thinking frame)", &codec_none, &[][..]),
        (
            "Effort::High (neutral 1-sentence thinking frame)",
            &codec_high,
            &neutral_thought_ids[..],
        ),
    ] {
        println!("\n================================================================================");
        println!("=== PART A ({}) ===", mode_label);
        println!("================================================================================");
        for cue in Cue::ALL {
            println!("\n--- Cue: {} ---", cue.label());
            println!(
                "  {:<13} N  | P(txt) P(rd0) P(pl0) P(end) | call(rd) call(pl) | txt->P(X0) X_mlp  n1_mlp  open_m check_m | top3@post_think",
                "arm"
            );
            for &n in &[0usize, 3, 25] {
                let arms: &[Arm] = if n == 0 { &[Arm::RepeatX] } else { &Arm::ALL };
                for &arm in arms {
                    let hist = build_history_t(&tools_t, arm, n, cue)?;
                    let mut ids = codec.render(&hist)?.token_ids;
                    append_thinking_frame(&mut ids, thought_ids);
                    session.reset();
                    let lg_pt = session.prefill(&ids)?;
                    let row_pt = lg_pt.last().to_vec();

                    let p_txt = log_softmax_at(&row_pt, Marker::ContentText.id() as usize).exp();
                    let p_rd0 = log_softmax_at(&row_pt, read_call_ids[0] as usize).exp();
                    let p_pl0 = log_softmax_at(&row_pt, poll_call_ids[0] as usize).exp();
                    let p_end = log_softmax_at(&row_pt, Marker::EndSampling.id() as usize).exp();
                    let sc_rd = score_continuation(&session, &row_pt, &read_call_ids)?;
                    let sc_pl = score_continuation(&session, &row_pt, &poll_call_ids)?;

                    let mut s_txt = session.fork()?;
                    let lg_txt = s_txt.decode(Marker::ContentText.id())?;
                    let row_txt = lg_txt.last().to_vec();
                    let sc_x = score_continuation(&s_txt, &row_txt, &body_x)?;
                    let sc_n1 = score_continuation(&s_txt, &row_txt, &body_n1)?;
                    let sc_open = score_continuation(&s_txt, &row_txt, &body_open)?;
                    let sc_check = score_continuation(&s_txt, &row_txt, &body_check)?;

                    println!(
                        "  {:<13} {:2} | {:6.3} {:6.3} {:6.3} {:6.3} | {:8.3} {:8.3} |     {:6.3} {:6.2} {:7.2} {:7.2} {:7.2} | {}",
                        if n == 0 { "baseline_N0" } else { arm.label() },
                        n,
                        p_txt,
                        p_rd0,
                        p_pl0,
                        p_end,
                        sc_rd.mean_logp,
                        sc_pl.mean_logp,
                        sc_x.first_logp.exp(),
                        sc_x.mean_logp,
                        sc_n1.mean_logp,
                        sc_open.mean_logp,
                        sc_check.mean_logp,
                        top_k_tokens(&model, &row_pt, 3),
                    );
                }
            }
        }
    }
    println!("\nPart A completed in {:.2}s", t_a.elapsed().as_secs_f64());

    // =========================================================================
    // PART B: DISJOINT SET E VECTOR EXTRACTION (Effort::None, empty thinking frame)
    //   Extracted at BOTH post-thinking `<|message_model|>` (for tool vs text) AND
    //   post-thinking `<|content_text|>` (for Pisib's fixed-string 2x2 cue selectivity).
    // =========================================================================
    let t_b = Instant::now();
    println!("\n================================================================================");
    println!("=== PART B: DISJOINT SET E EXTRACTION AT POST-THINKING BOUNDARIES (L{}) ===", last_core);
    println!("================================================================================");

    let extract_dirs = |append_content_text: bool, seed_base: u64, tag: &str| -> Result<(Vec<f64>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let mut h_va: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_passes];
        let mut h_vc: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_passes];
        let mut h_rep: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_passes];
        for &n in &[3usize, 10] {
            for cue in ExtractCue::ALL {
                for arm in [
                    ExtractArm::RepeatA,
                    ExtractArm::RepeatB,
                    ExtractArm::VariedClose,
                    ExtractArm::VariedActive,
                ] {
                    let hist = build_history_e(&tools_e, arm, n, cue)?;
                    let mut ids = codec_e_none.render(&hist)?.token_ids;
                    append_thinking_frame(&mut ids, &[]);
                    if append_content_text {
                        ids.push(Marker::ContentText.id());
                    }
                    let (hs, _) = session.probe_passes_and_steer(&ids, None)?;
                    for p in 0..num_passes {
                        match arm {
                            ExtractArm::VariedActive => h_va[p].push(hs[p].clone()),
                            ExtractArm::VariedClose => h_vc[p].push(hs[p].clone()),
                            ExtractArm::RepeatA | ExtractArm::RepeatB => h_rep[p].push(hs[p].clone()),
                        }
                    }
                }
            }
        }
        let mut mns = Vec::new();
        let mut da = Vec::new();
        let mut dc = Vec::new();
        let mut dr = Vec::new();
        for p in 0..num_passes {
            let mut all_p = Vec::new();
            all_p.extend(h_va[p].iter());
            all_p.extend(h_vc[p].iter());
            all_p.extend(h_rep[p].iter());
            let mn = all_p.iter().map(|v| norm(v)).sum::<f64>() / (all_p.len() as f64);
            let (ua, ra) = diff_unit(&mean_vec(&h_va[p]), &mean_vec(&h_vc[p]));
            let (uc, rc) = diff_unit(&mean_vec(&h_rep[p]), &mean_vec(&h_vc[p]));
            let ur = ortho_random_unit(seed_base.wrapping_add(p as u64), hidden_size, &[&ua, &uc]);
            println!(
                "  [{} P{}] mean||h||={:7.3} | ||raw_act||={:6.3} ({:4.1}%) | ||raw_copy||={:6.3} ({:4.1}%) | cos(act,copy)={:+.4}",
                tag, p, mn, ra, 100.0 * ra / mn, rc, 100.0 * rc / mn, cosine(&ua, &uc),
            );
            mns.push(mn);
            da.push(ua);
            dc.push(uc);
            dr.push(ur);
        }
        Ok((mns, da, dc, dr))
    };

    let (mns_pt, da_pt, dc_pt, dr_pt) = extract_dirs(false, 0xE9E6_0004_1000, "post_think")?;
    let (mns_tx, da_tx, dc_tx, dr_tx) = extract_dirs(true, 0xE9E6_0004_2000, "post_text ")?;
    println!("Part B completed in {:.2}s", t_b.elapsed().as_secs_f64());

    // =========================================================================
    // PART C: STEERING AT POST-THINKING BOUNDARY (Effort::None, repeat_X N=3,25)
    //   C.1 Tool vs Text choice steering (steered from post-thinking <|message_model|>)
    //   C.2 Fixed-String 2x2 Cue Selectivity (Pisib fc3cd18b): BOTH ACTIVE_OPEN and
    //       ACTIVE_CHECK scored under BOTH open_invitation and ambient_ping!
    // =========================================================================
    let t_c = Instant::now();
    println!("\n================================================================================");
    println!("=== PART C.1: POST-THINKING TOOL-VS-TEXT STEERING (Effort::None, repeat_X) ===");
    println!("================================================================================");

    // Prefill up to `<|end_message|>` (right before the post-thinking `<|message_model|>`),
    // so `fork.set_steer` + `fork.decode(<|message_model|>)` applies steering right at the
    // post-thinking decision boundary AND through every scored tool/text continuation token!
    struct PostThinkTarget {
        cue: Cue,
        n: usize,
        pre_model: MiniSession, // ends right after <|content_thinking|><|end_message|>
    }
    let mut pt_targets = Vec::new();
    for cue in Cue::ALL {
        for &n in &[3usize, 25] {
            let hist = build_history_t(&tools_t, Arm::RepeatX, n, cue)?;
            let mut ids = codec_none.render(&hist)?.token_ids;
            ids.push(Marker::MessageModel.id());
            ids.push(Marker::ContentThinking.id());
            ids.push(Marker::EndMessage.id());
            let mut s = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
            let _ = s.prefill(&ids)?;
            pt_targets.push(PostThinkTarget { cue, n, pre_model: s });
        }
    }

    let build_arms = |mns: &[f64], da: &[Vec<f32>], dc: &[Vec<f32>], dr: &[Vec<f32>]| -> Vec<(String, Option<SteerSpec>)> {
        let mut out = vec![("baseline".to_string(), None)];
        for &p in &[1usize, 2] {
            let mn = mns[p];
            for (dname, vec_u, sign) in [
                ("-copy", &dc[p], -1.0f64),
                ("+act", &da[p], 1.0f64),
                ("rand", &dr[p], 1.0f64),
            ] {
                for &frac in &[0.10f64, 0.20] {
                    out.push((
                        format!("P{p} {dname:<5} {:.2}", frac),
                        Some(SteerSpec {
                            target: CacheId { layer: last_core, pass: p },
                            delta: scale_vec(vec_u, sign * frac * mn),
                            last_token_only: true,
                            gate: None,
                        }),
                    ));
                }
            }
        }
        out
    };

    let pt_arms = build_arms(&mns_pt, &da_pt, &dc_pt, &dr_pt);
    println!(
        "{:<16} | {:^30} | {:^30} | {:^30} | {:^30}",
        "config (pt)",
        "INV3: Ptxt Prd Ppl | rd / pl",
        "AMB3: Ptxt Prd Ppl | rd / pl",
        "INV25: Ptxt Prd Ppl | rd / pl",
        "AMB25: Ptxt Prd Ppl | rd / pl"
    );
    println!("{}", "-".repeat(148));

    for (label, spec) in &pt_arms {
        let eval_pt = |t: &PostThinkTarget| -> Result<(f64, f64, f64, f64, f64)> {
            let mut f = t.pre_model.fork()?;
            f.set_steer(spec.as_ref())?;
            let lg = f.decode(Marker::MessageModel.id())?;
            let row = lg.last().to_vec();
            let ptxt = log_softmax_at(&row, Marker::ContentText.id() as usize).exp();
            let prd = log_softmax_at(&row, read_call_ids[0] as usize).exp();
            let ppl = log_softmax_at(&row, poll_call_ids[0] as usize).exp();
            let srd = score_continuation(&f, &row, &read_call_ids)?.mean_logp;
            let spl = score_continuation(&f, &row, &poll_call_ids)?.mean_logp;
            Ok((ptxt, prd, ppl, srd, spl))
        };
        let i3 = eval_pt(&pt_targets[0])?;
        let i25 = eval_pt(&pt_targets[1])?;
        let a3 = eval_pt(&pt_targets[2])?;
        let a25 = eval_pt(&pt_targets[3])?;
        println!(
            "{:<16} | {:4.2} {:4.2} {:4.2} | {:6.2}/{:6.2} | {:4.2} {:4.2} {:4.2} | {:6.2}/{:6.2} | {:4.2} {:4.2} {:4.2} | {:6.2}/{:6.2} | {:4.2} {:4.2} {:4.2} | {:6.2}/{:6.2}",
            label,
            i3.0, i3.1, i3.2, i3.3, i3.4,
            a3.0, a3.1, a3.2, a3.3, a3.4,
            i25.0, i25.1, i25.2, i25.3, i25.4,
            a25.0, a25.1, a25.2, a25.3, a25.4,
        );
    }

    // C.2 Fixed-String 2x2 Cue Selectivity (Pisib fc3cd18b)
    println!("\n================================================================================");
    println!("=== PART C.2: FIXED-STRING 2x2 CUE SELECTIVITY (Pisib fc3cd18b, repeat_X) ===");
    println!("=== Scores BOTH ACTIVE_OPEN and ACTIVE_CHECK under BOTH INV and AMB cues! ===");
    println!("================================================================================");

    let tx_arms = build_arms(&mns_tx, &da_tx, &dc_tx, &dr_tx);
    // Prefill up to post-thinking `<|message_model|>` (unsteered); steer from `<|content_text|>` onward.
    let mut tx_targets: Vec<MiniSession> = Vec::new();
    for t in &pt_targets {
        let mut s = t.pre_model.fork()?;
        let _ = s.decode(Marker::MessageModel.id())?;
        tx_targets.push(s);
    }

    #[derive(Clone, Copy)]
    struct FixedCell {
        x: f64,
        px0: f64,
        n1: f64,
        open: f64,
        check: f64,
    }
    let mut base_cells: Option<[FixedCell; 4]> = None;

    println!(
        "{:<16} | {:^24} | {:^24} | {:^18} | {:^18}",
        "config (tx)",
        "INV25: dX / dOpen / dChk",
        "AMB25: dX / dOpen / dChk",
        "FixedSel25 (Op/Ck)",
        "FixedSel3 (Op/Ck)"
    );
    println!("{}", "-".repeat(114));

    for (label, spec) in &tx_arms {
        let eval_tx = |idx: usize| -> Result<FixedCell> {
            let mut f = tx_targets[idx].fork()?;
            f.set_steer(spec.as_ref())?;
            let lg = f.decode(Marker::ContentText.id())?;
            let row = lg.last().to_vec();
            let sx = score_continuation(&f, &row, &body_x)?;
            let sn1 = score_continuation(&f, &row, &body_n1)?;
            let sop = score_continuation(&f, &row, &body_open)?;
            let sck = score_continuation(&f, &row, &body_check)?;
            Ok(FixedCell {
                x: sx.mean_logp,
                px0: sx.first_logp.exp(),
                n1: sn1.mean_logp,
                open: sop.mean_logp,
                check: sck.mean_logp,
            })
        };
        let cells = [eval_tx(0)?, eval_tx(1)?, eval_tx(2)?, eval_tx(3)?];
        if base_cells.is_none() {
            println!(
                "BASELINE RAW: INV3(X={:.2} P0={:.3} n1={:.2} op={:.2} ck={:.2}) AMB3(X={:.2} P0={:.3} n1={:.2} op={:.2} ck={:.2})",
                cells[0].x, cells[0].px0, cells[0].n1, cells[0].open, cells[0].check,
                cells[2].x, cells[2].px0, cells[2].n1, cells[2].open, cells[2].check,
            );
            println!(
                "BASELINE RAW: INV25(X={:.2} P0={:.3} n1={:.2} op={:.2} ck={:.2}) AMB25(X={:.2} P0={:.3} n1={:.2} op={:.2} ck={:.2})",
                cells[1].x, cells[1].px0, cells[1].n1, cells[1].open, cells[1].check,
                cells[3].x, cells[3].px0, cells[3].n1, cells[3].open, cells[3].check,
            );
            base_cells = Some(cells);
            continue;
        }
        let b = base_cells.unwrap();
        let d_open = |i: usize| (cells[i].open - cells[i].n1) - (b[i].open - b[i].n1);
        let d_chk = |i: usize| (cells[i].check - cells[i].n1) - (b[i].check - b[i].n1);
        let sel25_op = d_open(1) - d_open(3);
        let sel25_ck = d_chk(1) - d_chk(3);
        let sel3_op = d_open(0) - d_open(2);
        let sel3_ck = d_chk(0) - d_chk(2);
        println!(
            "{:<16} | {:>+6.2} / {:>+6.2} / {:>+6.2} | {:>+6.2} / {:>+6.2} / {:>+6.2} | {:>+7.3} / {:>+7.3} | {:>+7.3} / {:>+7.3}",
            label,
            cells[1].x - b[1].x,
            cells[1].open - b[1].open,
            cells[1].check - b[1].check,
            cells[3].x - b[3].x,
            cells[3].open - b[3].open,
            cells[3].check - b[3].check,
            sel25_op,
            sel25_ck,
            sel3_op,
            sel3_ck,
        );
    }

    println!(
        "\nPart C completed in {:.2}s | Total runtime {:.2}s",
        t_c.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
