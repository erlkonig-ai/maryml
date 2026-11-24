//! Teacher-forced scoring of fixed conversations under an Inkling 2 Mini
//! session ([`MiniSession`]): the negative log-likelihood of each reply token
//! given everything before it. Nothing is sampled. Run the same binary twice,
//! once with `MINI_MOE=loop`, to compare the expert lanes on model quality and
//! speed rather than on a numerical bound.
//!
//! `render` reads conversations (a JSON list of `{messages: [{role, text}]}`,
//! the last message an assistant reply), renders each with the root's chat
//! codec, and writes per conversation `eNN.ids` (prompt then reply, comma
//! separated), `eNN.json` (prompt length, reply length, scored length, each
//! reply token's display piece) and two call plans for
//! `inkling2_attention_check run` (`eNN.plan_a`, `eNN.plan_b`), so another
//! build can be fed exactly the same calls. Only the tokenizer is read; no
//! weights are bound.
//!
//! `run` scores every rendered conversation in one process, in two shapes, each
//! from a fresh session and the same prompt state:
//!
//! * `a`: the prompt in calls of [`CHUNK`] tokens, then each reply token as its
//!   own call (the decode shape);
//! * `b`: the prompt the same way, then the reply in calls of up to
//!   [`MAX_LOGIT_ROWS`] tokens returning every row (the batched shape).
//!
//! Both shapes score the same targets: the first `cap` reply tokens, the first
//! predicted by the prompt's last row. Targets that are control tokens are
//! kept in the output but flagged, so a reader can leave them out of a mean.
//! Per call it records wall time (each call ends by downloading its logits, so
//! the time follows a device sync) and the device pool; per target the NLL,
//! the argmax and the target's rank-1 margin.
//!
//! `rows` scores `inkling2_attention_check run` output (its `.f32` rows and
//! positions) for one rendered conversation and plan, in the same format, so a
//! build that predates this binary can be scored on the same calls.
//!
//! usage:
//!   inkling2_score render <pile> <collection> <root> <conversations.json> <dir> [--cap N]
//!   inkling2_score run <pile> <collection> <root> <dir> <out.json> [--only eNN,eNN]
//!   inkling2_score rows <dir> <eNN> <a|b> <attention-check-out> <out.json>

use std::sync::Arc;
use std::time::Instant;

use burn::prelude::*;
use mary::model_collection::parse_collection_handle;
use mary::models::inkling::seam::{Bk, client_of, pool_reserved};
use mary::models::inkling2_loop::chat::{ChatCodec, Effort, History, Marker, Message, Tools};
use mary::models::inkling2_loop::pile::MiniRoot;
use mary::models::inkling2_loop::session::{MAX_LOGIT_ROWS, MiniModel, MiniSession, Rows};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use triblespace::prelude::Id;

/// The prompt's call length, as a session prefills.
const CHUNK: usize = 4096;
const SYSTEM: &str = "You are a helpful assistant.";

fn hexs(d: impl AsRef<[u8]>) -> String {
    d.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

fn gpu_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let me = std::process::id().to_string();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| {
            let mut f = l.split(',').map(str::trim);
            (f.next()? == me).then(|| f.next()?.parse().ok())?
        })
        .next()
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).map(|i| args[i + 1].as_str())
}

fn is_control(id: u32) -> bool {
    Marker::ALL.iter().any(|m| m.id() == id)
}

/// The prompt's calls: whole chunks, then the remainder.
fn prompt_calls(p: usize) -> Vec<usize> {
    let mut v = vec![CHUNK; p / CHUNK];
    if p % CHUNK != 0 {
        v.push(p % CHUNK);
    }
    v
}

/// The reply's calls in shape `b`: the first `cap - 1` reply tokens (each row
/// predicts the next target) in calls of up to `MAX_LOGIT_ROWS`.
fn reply_calls(cap: usize) -> Vec<usize> {
    let mut v = Vec::new();
    let mut left = cap - 1;
    while left > 0 {
        let n = left.min(MAX_LOGIT_ROWS);
        v.push(n);
        left -= n;
    }
    v
}

fn render(args: &[String]) {
    let (pile, collection, root, input, dir) = (&args[0], &args[1], &args[2], &args[3], &args[4]);
    let cap: usize = flag(args, "--cap").map(|c| c.parse().expect("cap")).unwrap_or(128);
    let collection = parse_collection_handle(collection).expect("collection");
    let root = Id::from_hex(root).expect("root must be a 32-hex id");
    let mini = MiniRoot::open(pile.as_ref(), collection, root).expect("open the root");
    let codec = ChatCodec::from_graph(mini.facts(), mini.store(), mini.tokenizer_root(), Tools::default(), Effort::default())
        .expect("chat codec");
    let bytes = std::fs::read(input).expect("read conversations");
    let convs: Vec<Value> = serde_json::from_slice(&bytes).expect("conversations json");
    std::fs::create_dir_all(dir).expect("out dir");
    let history = |msgs: &[Value]| History {
        system: SYSTEM.to_string(),
        rendered_opening: None,
        messages: msgs
            .iter()
            .map(|m| {
                let text = m["text"].as_str().expect("text").to_string();
                match m["role"].as_str().expect("role") {
                    "user" => Message::User(text),
                    "assistant" => Message::Assistant { reasoning: String::new(), answer: text, tool_calls: vec![] },
                    other => panic!("role {other}"),
                }
            })
            .collect(),
    };
    for (i, c) in convs.iter().enumerate() {
        let msgs = c["messages"].as_array().expect("messages");
        assert_eq!(msgs.last().unwrap()["role"], "assistant", "conversation {i} must end with a reply");
        let full = codec.render(&history(msgs)).expect("render").token_ids;
        let prompt = codec.render(&history(&msgs[..msgs.len() - 1])).expect("render prompt").token_ids;
        assert_eq!(&full[..prompt.len()], &prompt[..], "conversation {i}: the prompt is not a token prefix");
        let (p, reply) = (prompt.len(), full.len() - prompt.len());
        let scored = reply.min(cap);
        let ids = &full[..p + scored];
        let name = format!("e{i:02}");
        let text: Vec<String> = ids.iter().map(|x| x.to_string()).collect();
        std::fs::write(format!("{dir}/{name}.ids"), text.join(",")).expect("write ids");
        let pieces: Vec<String> = ids[p.saturating_sub(16)..].iter().map(|&x| codec.display(&[x])).collect();
        let plan = |tail: Vec<String>| {
            let mut v: Vec<String> = prompt_calls(p).iter().map(|n| n.to_string()).collect();
            v.extend(tail);
            v.join(",")
        };
        std::fs::write(format!("{dir}/{name}.plan_a"), plan(vec![format!("d{}", scored - 1)])).unwrap();
        std::fs::write(format!("{dir}/{name}.plan_b"), plan(reply_calls(scored).iter().map(|n| format!("{n}:{n}")).collect()))
            .unwrap();
        let meta = json!({"name": name, "prompt": p, "reply": reply, "scored": scored,
            "control_targets": ids[p..].iter().filter(|&&x| is_control(x)).count(),
            "pieces_from": p.saturating_sub(16), "pieces": pieces});
        std::fs::write(format!("{dir}/{name}.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
        println!("{name}: prompt {p} tokens, reply {reply}, scored {scored}");
    }
    println!("conversations sha256 {}", hexs(Sha256::digest(&bytes)));
}

/// What a row says about its target, in f64: NLL, argmax, and the target's
/// logit minus the best other logit (positive when the target is the argmax).
fn score_row(row: &[f32], target: u32) -> (f64, usize, f64) {
    let mut a = 0usize;
    for (i, &x) in row.iter().enumerate() {
        if x > row[a] {
            a = i;
        }
    }
    let m = row[a] as f64;
    let lse = m + row.iter().map(|&x| ((x as f64) - m).exp()).sum::<f64>().ln();
    let t = target as usize;
    let other = row.iter().enumerate().filter(|&(i, _)| i != t).map(|(_, &x)| x).fold(f32::NEG_INFINITY, f32::max);
    (lse - row[t] as f64, a, (row[t] - other) as f64)
}

struct Meta {
    ids: Vec<u32>,
    prompt: usize,
    scored: usize,
}

fn load_meta(dir: &str, name: &str) -> Meta {
    let s = std::fs::read_to_string(format!("{dir}/{name}.ids")).expect("ids");
    let ids = s.split(',').map(|t| t.parse().expect("id")).collect();
    let j: Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{name}.json")).expect("meta")).unwrap();
    Meta { ids, prompt: j["prompt"].as_u64().unwrap() as usize, scored: j["scored"].as_u64().unwrap() as usize }
}

fn targets_json(m: &Meta, rows: &[(usize, Vec<f32>)]) -> Value {
    // rows: (position of the row's last input token, logits); a row at
    // position q predicts ids[q + 1]
    let mut out = Vec::new();
    for (q, row) in rows {
        let ti = q + 1;
        if ti < m.prompt || ti >= m.prompt + m.scored {
            continue;
        }
        let target = m.ids[ti];
        let (nll, argmax, margin) = score_row(row, target);
        out.push(json!({"i": ti - m.prompt, "target": target, "nll": nll, "argmax": argmax,
                        "margin": margin, "control": is_control(target)}));
    }
    Value::Array(out)
}

fn run(args: &[String]) {
    let (pile, collection, root, dir, out) = (&args[0], &args[1], &args[2], &args[3], &args[4]);
    let only: Option<Vec<String>> = flag(args, "--only").map(|s| s.split(',').map(str::to_string).collect());
    let collection = parse_collection_handle(collection).expect("collection");
    let root = Id::from_hex(root).expect("root must be a 32-hex id");
    let lane = std::env::var("MINI_MOE").unwrap_or_else(|_| "grouped".into());
    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open(pile.as_ref(), collection, root).expect("open the model"));
    let bind_s = t0.elapsed().as_secs_f64();
    let client = client_of(&Tensor::<Bk, 1>::zeros([1], &Default::default()));
    let (gpu_bound, pool_bound) = (gpu_mib(), pool_reserved(&client));
    println!("lane {lane}; bound in {bind_s:.1} s; device {gpu_bound:?} MiB, pool {pool_bound}");
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("dir")
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|f| f.strip_suffix(".ids").map(str::to_string))
        .collect();
    names.sort();
    if let Some(o) = &only {
        names.retain(|n| o.contains(n));
    }
    let mut peak_gpu = gpu_bound.unwrap_or(0);
    let mut peak_pool = pool_bound;
    let mut convs = Vec::new();
    let mut s = MiniSession::new(Arc::clone(&model));
    for name in &names {
        let m = load_meta(dir, name);
        let p = m.prompt;
        let mut shapes = serde_json::Map::new();
        for shape in ["a", "b"] {
            s.reset();
            let mut calls = Vec::new();
            let mut rows: Vec<(usize, Vec<f32>)> = Vec::new();
            let mut at = 0usize;
            let plan: Vec<(usize, usize)> = prompt_calls(p)
                .into_iter()
                .map(|n| (n, 1))
                .chain(if shape == "a" {
                    vec![(1, 1); m.scored - 1]
                } else {
                    reply_calls(m.scored).into_iter().map(|n| (n, n)).collect()
                })
                .collect();
            for (k, &(n, r)) in plan.iter().enumerate() {
                let t = Instant::now();
                let logits = s.append(&m.ids[at..at + n], if r == 1 { Rows::Last } else { Rows::Tail(r) }).expect("append");
                let secs = t.elapsed().as_secs_f64();
                for i in 0..logits.rows {
                    rows.push((at + n - logits.rows + i, logits.row(i).to_vec()));
                }
                at += n;
                let pool = pool_reserved(&client);
                peak_pool = peak_pool.max(pool);
                // nvidia-smi costs tens of milliseconds: outside the timed call,
                // and on single-token calls only every 16th
                let gpu = if n > 1 || k % 16 == 0 { gpu_mib() } else { None };
                if let Some(g) = gpu {
                    peak_gpu = peak_gpu.max(g);
                }
                calls.push(json!({"first": at - n, "tokens": n, "rows": r, "secs": secs, "pool": pool, "gpu_mib": gpu}));
                // keep only the rows that score a target
                rows.retain(|(q, _)| q + 1 >= p);
            }
            let targets = targets_json(&m, &rows);
            println!("{name} shape {shape}: {} calls, {} targets", calls.len(), targets.as_array().unwrap().len());
            shapes.insert(shape.into(), json!({"calls": calls, "targets": targets}));
        }
        convs.push(json!({"name": name, "prompt": p, "scored": m.scored, "shapes": shapes}));
    }
    let report = json!({"lane": lane, "root": format!("{:X}", model.model_root()), "bind_secs": bind_s,
        "gpu_mib_bound": gpu_bound, "pool_bound": pool_bound, "peak_gpu_mib_sampled": peak_gpu,
        "peak_pool": peak_pool, "total_secs": t0.elapsed().as_secs_f64(), "conversations": convs});
    std::fs::write(out, serde_json::to_string_pretty(&report).unwrap()).expect("write report");
    println!("done in {:.1} s; peak device {peak_gpu} MiB (sampled), pool {peak_pool}", t0.elapsed().as_secs_f64());
}

fn rows(args: &[String]) {
    let (dir, name, shape, prefix, out) = (&args[0], &args[1], &args[2], &args[3], &args[4]);
    let m = load_meta(dir, name);
    let j: Value = serde_json::from_str(&std::fs::read_to_string(format!("{prefix}.json")).expect("report")).unwrap();
    let vocab = j["vocab"].as_u64().unwrap() as usize;
    let ids_used = std::fs::read_to_string(format!("{prefix}.ids")).expect("ids used");
    let mine: Vec<String> = m.ids.iter().map(|x| x.to_string()).collect();
    assert!(format!("{},", mine.join(",")).starts_with(&format!("{ids_used},")), "the run's ids are not a prefix of {name}'s");
    let b = std::fs::read(format!("{prefix}.f32")).expect("rows");
    let values: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let rows: Vec<(usize, Vec<f32>)> = j["positions"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, q)| (q.as_u64().unwrap() as usize, values[i * vocab..(i + 1) * vocab].to_vec()))
        .collect();
    let report = json!({"name": name, "shape": shape, "prompt": m.prompt, "scored": m.scored,
        "source": prefix, "calls": j["calls"], "targets": targets_json(&m, &rows)});
    std::fs::write(out, serde_json::to_string_pretty(&report).unwrap()).expect("write");
    println!("{name} shape {shape}: {} targets", report["targets"].as_array().unwrap().len());
}

fn main() {
    mary::models::inkling::pool::choose_memory_config();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("render") if args.len() >= 7 => render(&args[2..]),
        Some("run") if args.len() >= 7 => run(&args[2..]),
        Some("rows") if args.len() >= 7 => rows(&args[2..]),
        _ => {
            eprintln!(
                "usage: inkling2_score render <pile> <collection> <root> <conversations.json> <dir> [--cap N]\n       \
                 inkling2_score run <pile> <collection> <root> <dir> <out.json> [--only eNN,eNN]\n       \
                 inkling2_score rows <dir> <eNN> <a|b> <attention-check-out> <out.json>"
            );
            std::process::exit(2);
        }
    }
}
