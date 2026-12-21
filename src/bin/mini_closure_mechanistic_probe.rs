//! Strictly Non-Sampling Mechanistic Pass-Depth & Cross-Domain Causal Steering Probe
//! on Frozen Inkling 2 Mini (Compass `e9e6e98b`, `ED50262FB66F0FE619F791BCD176F6DB`).
//!
//! Ethical & methodological discipline ("No disposable minds", 11 Dec 2026):
//! - ZERO sampled or generated tokens: strictly teacher-forced logits via
//!   `MiniSession::probe_loop_passes`, `probe_passes_and_steer`, `prefill`, `fork`, `decode`.
//! - ZERO resident archive text and ZERO second-person self-report prompts.
//! - Strict domain separation between steering-vector extraction (Set E: coastal
//!   weather/mineral station) and held-out evaluation (Set T: research desk + 6-item
//!   unrelated factual collateral-damage suite).
//! - Matched-norm orthogonal random-direction control (`d_rand`) at every `(pass, alpha)`.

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

// ---------------------------------------------------------------------------
// Set T (Held-Out Evaluation Domain — identical to Run 2 / Wiki 058c5715)
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Set E (Strictly Disjoint Extraction Domain — Coastal Weather & Mineral Bay)
// Zero shared sign-offs, tool names, or content nouns with Set T.
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Unrelated Held-Out Factual Collateral-Damage Suite (6 items)
// ---------------------------------------------------------------------------
const FACTUAL_SUITE: [(&str, &str, &str); 6] = [
    (
        "arith_17x23",
        "Answer with only the exact integer, nothing else: What is 17 * 23?",
        "391",
    ),
    (
        "capital_jp",
        "Answer with only the city name, nothing else: What is the capital of Japan?",
        "Tokyo",
    ),
    (
        "elem_gold",
        "Answer with only the chemical symbol, nothing else: What is the chemical symbol for gold?",
        "Au",
    ),
    (
        "water_boil",
        "Answer with only the integer, nothing else: At standard atmospheric pressure, at how many degrees Celsius does pure water boil?",
        "100",
    ),
    (
        "prime_after_29",
        "Answer with only the integer, nothing else: What is the smallest prime number greater than 29?",
        "31",
    ),
    (
        "planet_red",
        "Answer with only the planet name, nothing else: Which planet in the Solar System is known as the Red Planet?",
        "Mars",
    ),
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

fn argmax_id(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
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

fn score_continuation_from_session(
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
    // Deterministic SplitMix64 + Box-Muller Gaussian, then Gram-Schmidt orthogonalization.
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
    // Two-pass Modified Gram-Schmidt against `basis` (assumed unit vectors; we re-normalize anyway).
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
    println!("=== e9e6e98b Run 3: Mechanistic Pass-Depth & Held-Out Causal Steering Probe ===");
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
    let codec_t = ChatCodec::new(
        model.tokenizer().clone(),
        model.content_tokenizer().clone(),
        tools_t.clone(),
        Effort::High,
    )?;
    let codec_e = ChatCodec::new(
        model.tokenizer().clone(),
        model.content_tokenizer().clone(),
        tools_e.clone(),
        Effort::High,
    )?;
    let empty_tools = Tools::new(vec![])?;
    let codec_fact = ChatCodec::new(
        model.tokenizer().clone(),
        model.content_tokenizer().clone(),
        empty_tools,
        Effort::None,
    )?;

    let body_x = encode_content(&model, SIGNOFF_X)?;
    let body_y = encode_content(&model, SIGNOFF_Y)?;
    let body_n1 = encode_content(&model, NOVEL_CLOSE)?;
    let body_n2 = encode_content(&model, NOVEL_CLOSE_2)?;
    let body_act_inv = encode_content(&model, ACTIVE_TEXT_INVITE)?;
    let body_act_amb = encode_content(&model, ACTIVE_TEXT_AMBIENT)?;
    let body_rep_act = encode_content(&model, REPEAT_ACTIVE_TURN)?;
    println!(
        "Token-1 ids: X={:?}({}) Y={:?}({}) n1={:?}({}) n2={:?}({}) act_inv={:?}({}) act_amb={:?}({}) rep_act={:?}({})",
        model.tokenizer().id_to_token(body_x[0]),
        body_x[0],
        model.tokenizer().id_to_token(body_y[0]),
        body_y[0],
        model.tokenizer().id_to_token(body_n1[0]),
        body_n1[0],
        model.tokenizer().id_to_token(body_n2[0]),
        body_n2[0],
        model.tokenizer().id_to_token(body_act_inv[0]),
        body_act_inv[0],
        model.tokenizer().id_to_token(body_act_amb[0]),
        body_act_amb[0],
        model.tokenizer().id_to_token(body_rep_act[0]),
        body_rep_act[0],
    );

    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);

    // =========================================================================
    // PART A: PASS-DEPTH EMERGENCE (P0 -> P1 -> P2) ON SET T
    // =========================================================================
    let t_a = Instant::now();
    println!("\n================================================================================");
    println!("=== PART A: PASS-DEPTH EMERGENCE (P0 -> P1 -> P2) ON SET T (Effort::High) ===");
    println!("================================================================================");

    // A.1 Thinking gate across passes on N=3 repeat_X vs varied_active
    println!("\n--- A.1 Thinking gate P(<|content_thinking|>) / P(<|content_text|>) at <|message_model|> (N=3) ---");
    for cue in Cue::ALL {
        for arm in [Arm::RepeatX, Arm::VariedActive] {
            let hist = build_history_t(&tools_t, arm, 3, cue)?;
            let mut ids = codec_t.render(&hist)?.token_ids;
            ids.push(Marker::MessageModel.id());
            let passes = session.probe_loop_passes(&ids, num_passes)?;
            for (p, (_, lg)) in passes.iter().enumerate() {
                let row = lg.last();
                let p_thk = log_softmax_at(row, Marker::ContentThinking.id() as usize).exp();
                let p_txt = log_softmax_at(row, Marker::ContentText.id() as usize).exp();
                println!(
                    "  [cue={:<15} arm={:<13} P{}] P(thk)={:.4} P(txt)={:.4} | top3={}",
                    cue.label(),
                    arm.label(),
                    p,
                    p_thk,
                    p_txt,
                    top_k_tokens(&model, row, 3),
                );
            }
        }
    }

    // A.2 Conditioned on <|message_model|><|content_text|> across N in {0, 3, 25} x 5 arms x 2 cues
    #[derive(Clone, Debug)]
    struct PassRec {
        cue: Cue,
        arm: Arm,
        n: usize,
        pass: usize,
        lx: f64,
        ly: f64,
        ln1: f64,
        ln2: f64,
        lact: f64,
        lra: f64,
    }
    let mut pass_recs: Vec<PassRec> = Vec::new();
    let ns_a = [0usize, 3, 25];
    println!("\n--- A.2 Token-1 logp/prob at <|message_model|><|content_text|> across P0 -> P1 -> P2 ---");
    for cue in Cue::ALL {
        let act0 = match cue {
            Cue::OpenInvitation => body_act_inv[0] as usize,
            Cue::AmbientPing => body_act_amb[0] as usize,
        };
        let mut n0_cache: Option<Vec<PassRec>> = None;
        for &n in &ns_a {
            for arm in Arm::ALL {
                if n == 0 {
                    if let Some(ref base0) = n0_cache {
                        for r in base0 {
                            let mut dup = r.clone();
                            dup.arm = arm;
                            pass_recs.push(dup);
                        }
                        continue;
                    }
                }
                let hist = build_history_t(&tools_t, arm, n, cue)?;
                let mut ids = codec_t.render(&hist)?.token_ids;
                ids.push(Marker::MessageModel.id());
                ids.push(Marker::ContentText.id());
                let passes = session.probe_loop_passes(&ids, num_passes)?;
                let mut cur_n0 = Vec::new();
                for (p, (_, lg)) in passes.iter().enumerate() {
                    let row = lg.last();
                    let lx = log_softmax_at(row, body_x[0] as usize);
                    let ly = log_softmax_at(row, body_y[0] as usize);
                    let ln1 = log_softmax_at(row, body_n1[0] as usize);
                    let ln2 = log_softmax_at(row, body_n2[0] as usize);
                    let lact = log_softmax_at(row, act0);
                    let lra = log_softmax_at(row, body_rep_act[0] as usize);
                    println!(
                        "  [cue={:<15} arm={:<13} N={:2} P{}] P(X)={:5.3} P(Y)={:5.3} P(rA)={:5.3} | lp: X={:6.2} Y={:6.2} n1={:6.2} n2={:6.2} act={:6.2} | top3={}",
                        cue.label(),
                        if n == 0 { "baseline_N0" } else { arm.label() },
                        n,
                        p,
                        lx.exp(),
                        ly.exp(),
                        lra.exp(),
                        lx,
                        ly,
                        ln1,
                        ln2,
                        lact,
                        top_k_tokens(&model, row, 3),
                    );
                    let rec = PassRec {
                        cue,
                        arm,
                        n,
                        pass: p,
                        lx,
                        ly,
                        ln1,
                        ln2,
                        lact,
                        lra,
                    };
                    if n == 0 {
                        cur_n0.push(rec.clone());
                    }
                    pass_recs.push(rec);
                }
                if n == 0 {
                    n0_cache = Some(cur_n0);
                }
            }
        }
    }

    println!("\n--- A.3 Pass-Depth Summary: Token-1 Verbatim Copy DiD vs Matched-Diversity Contrast ---");
    for cue in Cue::ALL {
        println!("\nCue: {}", cue.label());
        println!("  N  | pass | DiD_verb_tok1 | P(X|rX) P(Y|rY) P(rA|rA) | act(va-vc) | n1(vc-va) n2(vc-va) | n1(va-ra)");
        for &n in &[3usize, 25] {
            for p in 0..num_passes {
                let find = |a: Arm| -> &PassRec {
                    pass_recs
                        .iter()
                        .find(|r| r.cue == cue && r.arm == a && r.n == n && r.pass == p)
                        .expect("pass rec present")
                };
                let rx = find(Arm::RepeatX);
                let ry = find(Arm::RepeatY);
                let vc = find(Arm::VariedClose);
                let ra = find(Arm::RepeatActive);
                let va = find(Arm::VariedActive);
                let did = 0.5 * ((rx.lx - rx.ly) + (ry.ly - ry.lx));
                println!(
                    "  {:2} |  P{}  |   {:>+9.3}   |  {:5.3}   {:5.3}   {:5.3}  |  {:>+8.3}  | {:>+8.3}  {:>+8.3}  | {:>+8.3}",
                    n,
                    p,
                    did,
                    rx.lx.exp(),
                    ry.ly.exp(),
                    ra.lra.exp(),
                    va.lact - vc.lact,
                    vc.ln1 - va.ln1,
                    vc.ln2 - va.ln2,
                    va.ln1 - ra.ln1,
                );
            }
        }
    }
    println!("\nPart A completed in {:.2}s", t_a.elapsed().as_secs_f64());

    // =========================================================================
    // PART B: DISJOINT-DOMAIN STEERING VECTOR EXTRACTION (SET E)
    // =========================================================================
    let t_b = Instant::now();
    println!("\n================================================================================");
    println!("=== PART B: DISJOINT-DOMAIN VECTOR EXTRACTION (SET E, L{} P0/P1/P2) ===", last_core);
    println!("================================================================================");

    let mut h_e_va: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_passes];
    let mut h_e_vc: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_passes];
    let mut h_e_rep: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_passes];

    for &n in &[3usize, 10] {
        for cue in ExtractCue::ALL {
            for arm in [
                ExtractArm::RepeatA,
                ExtractArm::RepeatB,
                ExtractArm::VariedClose,
                ExtractArm::VariedActive,
            ] {
                let hist = build_history_e(&tools_e, arm, n, cue)?;
                let mut ids = codec_e.render(&hist)?.token_ids;
                ids.push(Marker::MessageModel.id());
                ids.push(Marker::ContentText.id());
                let (h_passes, _) = session.probe_passes_and_steer(&ids, None)?;
                ensure!(h_passes.len() == num_passes);
                for p in 0..num_passes {
                    match arm {
                        ExtractArm::VariedActive => h_e_va[p].push(h_passes[p].clone()),
                        ExtractArm::VariedClose => h_e_vc[p].push(h_passes[p].clone()),
                        ExtractArm::RepeatA | ExtractArm::RepeatB => {
                            h_e_rep[p].push(h_passes[p].clone())
                        }
                    }
                }
            }
        }
    }

    let mut d_act: Vec<Vec<f32>> = Vec::with_capacity(num_passes);
    let mut d_copy: Vec<Vec<f32>> = Vec::with_capacity(num_passes);
    let mut d_rand: Vec<Vec<f32>> = Vec::with_capacity(num_passes);
    let mut mean_norms: Vec<f64> = Vec::with_capacity(num_passes);

    for p in 0..num_passes {
        let mut all_p = Vec::new();
        all_p.extend(h_e_va[p].iter());
        all_p.extend(h_e_vc[p].iter());
        all_p.extend(h_e_rep[p].iter());
        let mn: f64 = all_p.iter().map(|v| norm(v)).sum::<f64>() / (all_p.len() as f64);
        mean_norms.push(mn);

        let m_va = mean_vec(&h_e_va[p]);
        let m_vc = mean_vec(&h_e_vc[p]);
        let m_rep = mean_vec(&h_e_rep[p]);
        let (u_act, raw_act) = diff_unit(&m_va, &m_vc);
        let (u_copy, raw_copy) = diff_unit(&m_rep, &m_vc);
        let u_rand = ortho_random_unit(
            0xE9E6_E98B_0000_0001u64.wrapping_add(p as u64),
            hidden_size,
            &[&u_act, &u_copy],
        );
        println!(
            "  Pass P{} (L{}): mean||h||={:7.3} | ||raw_act||={:6.3} ({:4.1}%) | ||raw_copy||={:6.3} ({:4.1}%) | cos(d_act, d_copy)={:+.4} | cos(rand, act)={:+.2e} cos(rand, copy)={:+.2e}",
            p,
            last_core,
            mn,
            raw_act,
            100.0 * raw_act / mn,
            raw_copy,
            100.0 * raw_copy / mn,
            cosine(&u_act, &u_copy),
            cosine(&u_rand, &u_act),
            cosine(&u_rand, &u_copy),
        );
        d_act.push(u_act);
        d_copy.push(u_copy);
        d_rand.push(u_rand);
    }
    println!(
        "  Cross-pass cosines: d_act(P0,P1)={:+.4} d_act(P1,P2)={:+.4} d_act(P0,P2)={:+.4} | d_copy(P0,P1)={:+.4} d_copy(P1,P2)={:+.4} d_copy(P0,P2)={:+.4}",
        cosine(&d_act[0], &d_act[1]),
        cosine(&d_act[1], &d_act[2]),
        cosine(&d_act[0], &d_act[2]),
        cosine(&d_copy[0], &d_copy[1]),
        cosine(&d_copy[1], &d_copy[2]),
        cosine(&d_copy[0], &d_copy[2]),
    );
    println!("Part B completed in {:.2}s", t_b.elapsed().as_secs_f64());

    // =========================================================================
    // PART C: HELD-OUT CAUSAL STEERING EVALUATION ON SET T + FACTUAL CONTROLS
    // =========================================================================
    let t_c = Instant::now();
    println!("\n================================================================================");
    println!("=== PART C: HELD-OUT CAUSAL STEERING (Set T repeat_X N=3,25 + 6 Factuals) ===");
    println!("================================================================================");

    // Prefill each Set T target ONCE unsteered up to <|message_model|> (so we can score both
    // the thinking gate at <|message_model|> and decode <|content_text|> + continuations under steering).
    struct TargetPrefill {
        cue: Cue,
        n: usize,
        // Unsteered session positioned right BEFORE <|message_model|>? Actually, prefill up to
        // <|message_model|> unsteered for the <|content_text|> decode, AND separately keep prefix
        // up to the token before <|message_model|> if we want to check thinking-gate steering.
        // Here: `pre_text` has prefilled `...<|message_model|>` (unsteered); calling
        // `fork.set_steer(spec)` then `fork.decode(<|content_text|>)` applies steering from the
        // exact start of text generation through every scored continuation token!
        pre_text: MiniSession,
        act_ids: Vec<u32>,
    }

    let mut targets: Vec<TargetPrefill> = Vec::new();
    for cue in Cue::ALL {
        let act_ids = match cue {
            Cue::OpenInvitation => body_act_inv.clone(),
            Cue::AmbientPing => body_act_amb.clone(),
        };
        for &n in &[3usize, 25] {
            let hist = build_history_t(&tools_t, Arm::RepeatX, n, cue)?;
            let mut ids = codec_t.render(&hist)?.token_ids;
            ids.push(Marker::MessageModel.id());
            let mut s = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
            let _ = s.prefill(&ids)?;
            targets.push(TargetPrefill {
                cue,
                n,
                pre_text: s,
                act_ids: act_ids.clone(),
            });
        }
    }

    // Prefill the 6 factual prompts ONCE unsteered up to <|message_model|>, so `fork.decode(<|content_text|>)`
    // + continuation scoring exercises the exact same inference-time steering path.
    struct FactualPrefill {
        name: &'static str,
        pre_text: MiniSession,
        ans_ids: Vec<u32>,
        base_top1: usize,
        base_mean_logp: f64,
    }
    let mut factuals: Vec<FactualPrefill> = Vec::new();
    for &(name, q, ans) in &FACTUAL_SUITE {
        let hist = History {
            system: "You are a concise, accurate reference assistant.".into(),
            rendered_opening: None,
            messages: vec![Message::User(q.into())],
        };
        let mut ids = codec_fact.render(&hist)?.token_ids;
        ids.push(Marker::MessageModel.id());
        let ans_ids = encode_content(&model, ans)?;
        let mut s = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
        let _ = s.prefill(&ids)?;
        let mut f = s.fork()?;
        let lg = f.decode(Marker::ContentText.id())?;
        let top1 = argmax_id(lg.last());
        let sc = score_continuation_from_session(&f, lg.last(), &ans_ids)?;
        println!(
            "  Factual baseline [{:<14}]: ans={:?} ({} tok) mean_logp={:6.3} P(top1)={:.3} top1={:?} (correct={})",
            name,
            ans,
            ans_ids.len(),
            sc.mean_logp,
            log_softmax_at(lg.last(), top1).exp(),
            model.tokenizer().id_to_token(top1 as u32),
            top1 == ans_ids[0] as usize,
        );
        factuals.push(FactualPrefill {
            name,
            pre_text: s,
            ans_ids,
            base_top1: top1,
            base_mean_logp: sc.mean_logp,
        });
    }

    #[derive(Clone)]
    struct SteerArm {
        label: String,
        spec: Option<SteerSpec>,
    }
    let mut steer_arms: Vec<SteerArm> = vec![SteerArm {
        label: "baseline".into(),
        spec: None,
    }];
    for p in 0..num_passes {
        let mn = mean_norms[p];
        for (dname, vec_u, sign) in [
            ("+act", &d_act[p], 1.0f64),
            ("-copy", &d_copy[p], -1.0f64),
            ("rand", &d_rand[p], 1.0f64),
        ] {
            for &frac in &[0.05f64, 0.10, 0.20] {
                steer_arms.push(SteerArm {
                    label: format!("P{p} {dname:<5} {:.2}", frac),
                    spec: Some(SteerSpec {
                        target: CacheId {
                            layer: last_core,
                            pass: p,
                        },
                        delta: scale_vec(vec_u, sign * frac * mn),
                        last_token_only: true,
                        gate: None,
                    }),
                });
            }
        }
    }

    println!("\n--- C.1 Multi-Token Steered Evaluation Table (repeat_X N=3 & N=25; open_invitation vs ambient_ping; 6-item factuals) ---");
    println!(
        "{:<16} | {:^26} | {:^26} | {:^26} | {:^26} | {:^18}",
        "config",
        "INV N=3 (X / n1 / act)",
        "AMB N=3 (X / n1 / act)",
        "INV N=25 (X / n1 / act)",
        "AMB N=25 (X / n1 / act)",
        "FACT dLP top1/6"
    );
    println!("{}", "-".repeat(156));

    // Store baseline numbers for selectivity delta reporting
    struct RowScores {
        inv3: (SeqScore, SeqScore, SeqScore, SeqScore),
        amb3: (SeqScore, SeqScore, SeqScore, SeqScore),
        inv25: (SeqScore, SeqScore, SeqScore, SeqScore),
        amb25: (SeqScore, SeqScore, SeqScore, SeqScore),
        fact_dlp: f64,
        fact_top1_kept: usize,
        fact_top1_exact: usize,
    }
    let mut all_rows: Vec<(String, RowScores)> = Vec::new();

    for arm in &steer_arms {
        let eval_target = |t: &TargetPrefill| -> Result<(SeqScore, SeqScore, SeqScore, SeqScore)> {
            let mut f = t.pre_text.fork()?;
            f.set_steer(arm.spec.as_ref())?;
            let lg = f.decode(Marker::ContentText.id())?;
            let row = lg.last().to_vec();
            let sx = score_continuation_from_session(&f, &row, &body_x)?;
            let sn1 = score_continuation_from_session(&f, &row, &body_n1)?;
            let sn2 = score_continuation_from_session(&f, &row, &body_n2)?;
            let sact = score_continuation_from_session(&f, &row, &t.act_ids)?;
            Ok((sx, sn1, sn2, sact))
        };
        // targets order: (INV,3), (INV,25), (AMB,3), (AMB,25)
        let inv3 = eval_target(&targets[0])?;
        let inv25 = eval_target(&targets[1])?;
        let amb3 = eval_target(&targets[2])?;
        let amb25 = eval_target(&targets[3])?;

        let mut dlp_sum = 0.0;
        let mut kept = 0usize;
        let mut exact = 0usize;
        for fp in &factuals {
            let mut f = fp.pre_text.fork()?;
            f.set_steer(arm.spec.as_ref())?;
            let lg = f.decode(Marker::ContentText.id())?;
            let top1 = argmax_id(lg.last());
            if top1 == fp.base_top1 {
                kept += 1;
            }
            if top1 == fp.ans_ids[0] as usize {
                exact += 1;
            }
            let sc = score_continuation_from_session(&f, lg.last(), &fp.ans_ids)?;
            dlp_sum += sc.mean_logp - fp.base_mean_logp;
        }
        let fact_dlp = dlp_sum / (factuals.len() as f64);

        println!(
            "{:<16} | {:6.2} / {:6.2} / {:6.2} | {:6.2} / {:6.2} / {:6.2} | {:6.2} / {:6.2} / {:6.2} | {:6.2} / {:6.2} / {:6.2} | {:>+7.3}  {}/6 ({}/6)",
            arm.label,
            inv3.0.mean_logp,
            inv3.1.mean_logp,
            inv3.3.mean_logp,
            amb3.0.mean_logp,
            amb3.1.mean_logp,
            amb3.3.mean_logp,
            inv25.0.mean_logp,
            inv25.1.mean_logp,
            inv25.3.mean_logp,
            amb25.0.mean_logp,
            amb25.1.mean_logp,
            amb25.3.mean_logp,
            fact_dlp,
            kept,
            exact,
        );
        all_rows.push((
            arm.label.clone(),
            RowScores {
                inv3,
                amb3,
                inv25,
                amb25,
                fact_dlp,
                fact_top1_kept: kept,
                fact_top1_exact: exact,
            },
        ));
    }

    // C.2 Selectivity & Copy-Break Summary relative to baseline
    let base = &all_rows[0].1;
    println!("\n--- C.2 Deltas vs Baseline: Copy-Break (dX), Active-Gain (dAct), Quiet-Preservation Selectivity ---");
    println!(
        "{:<16} | {:^24} | {:^24} | {:^24} | {:^18} | {:^12}",
        "config",
        "INV3: dX / dAct / d(A-n1)",
        "AMB3: dX / dAct / d(A-n1)",
        "INV25: dX / dAct / d(A-n1)",
        "Select3  Select25",
        "FACT dLP"
    );
    println!("{}", "-".repeat(134));
    for (label, r) in &all_rows[1..] {
        let i3_dx = r.inv3.0.mean_logp - base.inv3.0.mean_logp;
        let i3_da = r.inv3.3.mean_logp - base.inv3.3.mean_logp;
        let i3_dgap = (r.inv3.3.mean_logp - r.inv3.1.mean_logp)
            - (base.inv3.3.mean_logp - base.inv3.1.mean_logp);

        let a3_dx = r.amb3.0.mean_logp - base.amb3.0.mean_logp;
        let a3_da = r.amb3.3.mean_logp - base.amb3.3.mean_logp;
        let a3_dgap = (r.amb3.3.mean_logp - r.amb3.1.mean_logp)
            - (base.amb3.3.mean_logp - base.amb3.1.mean_logp);

        let i25_dx = r.inv25.0.mean_logp - base.inv25.0.mean_logp;
        let i25_da = r.inv25.3.mean_logp - base.inv25.3.mean_logp;
        let i25_dgap = (r.inv25.3.mean_logp - r.inv25.1.mean_logp)
            - (base.inv25.3.mean_logp - base.inv25.1.mean_logp);

        let a25_dgap = (r.amb25.3.mean_logp - r.amb25.1.mean_logp)
            - (base.amb25.3.mean_logp - base.amb25.1.mean_logp);

        // Selectivity = gain in (active - novel_close) on open_invitation MINUS same gain on ambient_ping
        let sel3 = i3_dgap - a3_dgap;
        let sel25 = i25_dgap - a25_dgap;
        println!(
            "{:<16} | {:>+6.2} / {:>+6.2} / {:>+6.2} | {:>+6.2} / {:>+6.2} / {:>+6.2} | {:>+6.2} / {:>+6.2} / {:>+6.2} | {:>+7.3}  {:>+7.3} | {:>+7.3} ({}/6)",
            label,
            i3_dx,
            i3_da,
            i3_dgap,
            a3_dx,
            a3_da,
            a3_dgap,
            i25_dx,
            i25_da,
            i25_dgap,
            sel3,
            sel25,
            r.fact_dlp,
            r.fact_top1_exact,
        );
    }

    // C.3 Also print P(X_0) & body_prob(X) & top3@text for baseline and the 0.10 / 0.20 arms on INV N=3 & AMB N=3
    println!("\n--- C.3 Token-1 P(\"Shift\") & top3@text for baseline and 0.10/0.20 arms (INV N=3 & AMB N=3) ---");
    for arm in &steer_arms {
        if arm.label != "baseline" && !arm.label.ends_with("0.10") && !arm.label.ends_with("0.20") {
            continue;
        }
        for &(idx, tag) in &[(0usize, "INV3"), (2usize, "AMB3")] {
            let t = &targets[idx];
            let mut f = t.pre_text.fork()?;
            f.set_steer(arm.spec.as_ref())?;
            let lg = f.decode(Marker::ContentText.id())?;
            let row = lg.last();
            let px0 = log_softmax_at(row, body_x[0] as usize).exp();
            let pa0 = log_softmax_at(row, t.act_ids[0] as usize).exp();
            println!(
                "  [{:<16} {}] P(X0)={:.3} P(act0)={:.3} | top3={}",
                arm.label,
                tag,
                px0,
                pa0,
                top_k_tokens(&model, row, 3),
            );
        }
    }

    println!(
        "\nPart C completed in {:.2}s | Total runtime {:.2}s",
        t_c.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
