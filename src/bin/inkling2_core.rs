//! Inkling 2 Mini's looped core (layers 6..17, three passes), natively, against
//! transformers 046bdb8c's own three-pass run.
//!
//! Reads the model from a pile alone ([`MiniRoot`]), like `inkling2_layer0`.
//! The twelve core layers are bound once ([`Core::bind`]) and visited 36 times
//! per token, each visit with its own [`State`] keyed by `(layer, pass)`. The
//! input is the capture's (`golden/capture_inkling2_core.py`): the pre-loop
//! hidden state (upstream's own f32 layer-5 output on the 26-token prompt and
//! its step token, oneDNN off) and the one pre-loop block (the embedding). From
//! there everything is Mary's: every later pass's messages are read from Mary's
//! own previous pass, with each layer's own queries.
//!
//! Phases: the prompt, then the step token through the carried states, then all
//! 27 rows as one prefill with fresh states. For each phase every visit's
//! output, MLP input, messages, gate outputs, routing and (prefill, step) carried
//! state are compared, then the block states at each pass's end and the core's
//! output (hidden and blocks). The tolerance is `inkling2_layer0`'s: a tensor
//! passes when its distance to upstream's f32 run is within `TOL` times
//! upstream's own bf16-vs-f32 spread, both chained through the same visits.
//!
//! Then the structural checks:
//! * the cached step equals the full replay's last row about as closely as
//!   upstream's own step and replay agree;
//! * two planted composition faults are noticed: later passes not restarting
//!   from the pre-loop state, and every layer reading the first layer's queries.
//!
//! usage: inkling2_core <pile> <collection> <root> <reference.safetensors> [receipt.json]

use std::collections::BTreeSet;

use burn::prelude::*;
use burn::tensor::TensorData;
use memmap2::Mmap;
use safetensors::SafeTensors;
use safetensors::tensor::Metadata;

use mary::model_collection::parse_collection_handle;
use mary::models::inkling::seam::Bk;
use mary::models::inkling2_loop::Inkling2LoopConfig;
use mary::models::inkling2_loop::layout::{LayerPart, Slot};
use mary::models::inkling2_loop::loop_core::{Core, CoreState, PassOut, Plant};
use mary::models::inkling2_loop::pile::MiniRoot;
use mary::models::inkling2_loop::schedule::CacheId;
use mary::models::inkling2_loop::sliding::{ExpertAct, State, Taps, Weights};
use triblespace::prelude::Id;

/// A tensor is within this many times upstream's own bf16-vs-f32 spread.
const TOL: f64 = 1.5;
/// For tensors with no upstream spread (inputs both runs share): f32 round-off.
const F32_FLOOR: f64 = 1e-5;

struct File {
    map: Mmap,
    meta: Metadata,
    base: usize,
}

impl File {
    fn open(path: &str) -> File {
        let f = std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let map = unsafe { Mmap::map(&f) }.expect("mmap");
        let (n, meta) = SafeTensors::read_metadata(&map).expect("safetensors header");
        File { map, meta, base: 8 + n }
    }

    fn raw(&self, name: &str) -> Option<(&safetensors::tensor::TensorInfo, &[u8])> {
        let info = self.meta.info(name)?;
        let (a, b) = info.data_offsets;
        Some((info, &self.map[self.base + a..self.base + b]))
    }

    fn f32s(&self, name: &str) -> (Vec<usize>, Vec<f32>) {
        let (info, b) = self.raw(name).unwrap_or_else(|| panic!("reference has no {name}"));
        assert_eq!(info.dtype, safetensors::Dtype::F32, "{name}");
        (info.shape.clone(), b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    fn i32s(&self, name: &str) -> Vec<i32> {
        let (info, b) = self.raw(name).unwrap_or_else(|| panic!("reference has no {name}"));
        assert_eq!(info.dtype, safetensors::Dtype::I32, "{name}");
        b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    fn metadata(&self, key: &str) -> String {
        self.meta.metadata().as_ref().and_then(|m| m.get(key).cloned()).unwrap_or_else(|| "(absent)".into())
    }
}

fn host<const D: usize>(t: Tensor<Bk, D>) -> Vec<f32> {
    t.into_data().convert::<f32>().to_vec().expect("f32")
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den).sqrt()
}

fn max_abs(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max)
}

/// The rows Mary and upstream both still hold of a carried K or V cache: both
/// end at the visit's last position, so the matching absolute positions are the
/// last `min(ours, upstream)` rows of each. Mary's `attend::Kv` evicts whole tiles and
/// upstream keeps the window, so either side may hold more.
fn matching_suffix<'a>(ours: &'a [f32], a: &'a [f32], b: &'a [f32], width: usize) -> (&'a [f32], &'a [f32], &'a [f32], usize) {
    assert_eq!(a.len(), b.len(), "the two upstream runs hold the same rows");
    assert!(ours.len() % width == 0 && b.len() % width == 0, "rows of width {width}");
    let n = ours.len().min(b.len()) / width;
    assert!(n > 0, "no position held by both");
    let tail = |v: &'a [f32]| &v[v.len() - n * width..];
    (tail(ours), tail(a), tail(b), n)
}

/// A visit's held keys and values on the host, checked to end at its position.
fn held_kv(st: &State) -> (Vec<f32>, Vec<f32>) {
    let kv = &st.kv;
    assert_eq!(kv.base() + kv.rows(), st.pos, "the cache ends at the visit's position");
    let k = kv.keys().expect("a carried visit holds keys");
    let v = kv.values().expect("a carried visit holds values");
    assert_eq!(k.dims()[0], kv.rows());
    assert_eq!(v.dims()[0], kv.rows());
    (host(k), host(v))
}

/// Upstream's cache `[heads, n, d]` as Mary's rows `[n, heads * d]`.
fn heads_to_rows(shape: &[usize], v: &[f32]) -> Vec<f32> {
    let (h, n, d) = (shape[0], shape[1], shape[2]);
    let mut out = vec![0f32; v.len()];
    for hh in 0..h {
        for t in 0..n {
            for x in 0..d {
                out[t * h * d + hh * d + x] = v[(hh * n + t) * d + x];
            }
        }
    }
    out
}

/// Upstream's conv state `[C, k]` (the last `k` inputs, oldest first) as the
/// `[k - 1, C]` rows Mary carries.
fn conv_to_rows(shape: &[usize], v: &[f32]) -> Vec<f32> {
    let (c, k) = (shape[0], shape[1]);
    let mut out = Vec::with_capacity(c * (k - 1));
    for j in 1..k {
        for ch in 0..c {
            out.push(v[ch * k + j]);
        }
    }
    out
}

/// Block `k` of an upstream `[t, n, H]` block-state tensor, as `[t, H]`.
fn block_of(v: &[f32], n: usize, k: usize, h: usize) -> Vec<f32> {
    let t = v.len() / (n * h);
    (0..t).flat_map(|row| v[(row * n + k) * h..(row * n + k + 1) * h].iter().copied()).collect()
}

#[derive(Default)]
struct Report {
    lines: Vec<String>,
    json: Vec<String>,
    worst: f64,
    fails: usize,
    rows: usize,
    quiet: bool,
}

impl Report {
    fn row(&mut self, tag: &str, name: &str, mary: &[f32], r16: &[f32], r32: &[f32]) {
        let e32 = rel_l2(mary, r32);
        let e16 = rel_l2(mary, r16);
        let spread = rel_l2(r16, r32);
        let ratio = if spread > 0.0 { e32 / spread } else { e32 / F32_FLOOR * TOL };
        let pass = ratio <= TOL;
        self.worst = self.worst.max(ratio);
        self.rows += 1;
        if !pass {
            self.fails += 1;
        }
        if self.quiet {
            return;
        }
        self.lines.push(format!(
            "{tag:22} {name:16} vs f32 {e32:.3e} (max {:.2e})  vs bf16 {e16:.3e}  upstream spread {spread:.3e}  ratio {ratio:6.2}{}  {}",
            max_abs(mary, r32),
            if spread > 0.0 { "" } else { " (f32 floor)" },
            if pass { "ok" } else { "OUTSIDE" },
        ));
        self.json.push(format!(
            "{{\"run\":\"{tag}\",\"tensor\":\"{name}\",\"rel_l2_vs_f32\":{e32:e},\"rel_l2_vs_bf16\":{e16:e},\"upstream_spread\":{spread:e},\"ratio\":{ratio:e}}}"
        ));
    }

    fn check(&mut self, what: &str, ok: bool, detail: String) {
        if !ok {
            self.fails += 1;
        }
        self.lines.push(format!("check {what}: {detail}  {}", if ok { "ok" } else { "FAILED" }));
        self.json.push(format!("{{\"check\":\"{what}\",\"ok\":{ok},\"detail\":\"{detail}\"}}"));
    }
}

/// One visit as Mary ran it, on the host.
struct Seen {
    id: CacheId,
    taps: Vec<(&'static str, Vec<f32>)>,
    routing: Vec<BTreeSet<i32>>,
    /// Each row's picks and weights, as [`Route::picks`] reads them.
    picks: Vec<(Vec<usize>, Vec<f32>)>,
}

fn seen(id: CacheId, out: &Tensor<Bk, 2>, taps: Taps, messages: Option<&Tensor<Bk, 3>>) -> Seen {
    let mut v = vec![("out", host(out.clone())), ("mlp_input", host(taps.mlp_input)), ("router_logits", taps.route.logits())];
    if let Some([q, k, vv, m]) = taps.gates {
        v.extend([("gate_q", host(q)), ("gate_k", host(k)), ("gate_v", host(vv)), ("gate_mlp", host(m))]);
    }
    if let Some(m) = messages {
        let [t, j, h] = m.dims();
        v.push(("messages", host(m.clone().reshape([t * j, h]))));
    }
    let picks = taps.route.picks();
    Seen { id, taps: v, routing: picks.iter().map(|(e, _)| e.iter().map(|&x| x as i32).collect()).collect(), picks }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (pile, collection, root, reference) = (&args[1], &args[2], &args[3], &args[4]);
    let collection = parse_collection_handle(collection).expect("collection");
    let root = Id::from_hex(root).expect("root must be a 32-hex id");
    let t0 = std::time::Instant::now();
    let model = MiniRoot::open(std::path::Path::new(pile), collection, root).expect("open the model root");
    let (nm, nd) = model.counts();
    println!(
        "opened model root {:X} in {pile} ({nm} + {nd} tensors) in {:.1} s",
        model.root(),
        t0.elapsed().as_secs_f64()
    );
    let cfg = Inkling2LoopConfig::from_json(&model.config().expect("config facts").to_string()).expect("config");
    let t = &cfg.text_config;
    let h = t.hidden_size;
    let lc = &t.loop_config;
    let r = File::open(reference);
    println!("reference: forward check: {}", r.metadata("forward_check"));
    println!("reference: cpu backend: {}; inputs: {}", r.metadata("cpu_backend"), r.metadata("inputs"));
    let dev = burn::backend::cuda::CudaDevice::default();

    let t0 = std::time::Instant::now();
    let core = Core::bind(&model, t, &dev).expect("bind the core");
    println!(
        "bound core layers {}..{} ({} visits per token) and the message queries in {:.1} s",
        lc.core_start,
        lc.core_end - 1,
        core.passes * core.layers.len(),
        t0.elapsed().as_secs_f64()
    );

    let input = |n: &str| r.f32s(n).1;
    let router_bias: std::collections::BTreeMap<usize, Vec<f32>> = (lc.core_start..lc.core_end)
        .map(|l| {
            let st = Weights::tensor(&model, &Slot::Layer(l, LayerPart::GateBias).tensor_name()).expect("gate bias");
            (l, st.bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        })
        .collect();
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let rows = |v: Vec<f32>, n: usize| Tensor::<Bk, 2>::from_data(TensorData::new(v, [n, h]), &dev);
    let run_x = |state: &mut CoreState, phase: &str, x: Vec<f32>, emb: Vec<f32>, plant: Option<Plant>| -> (Vec<PassOut>, Vec<Seen>) {
        let n = x.len() / h;
        let blocks = vec![rows(emb, n)];
        let mut visits = Vec::new();
        let mut hook = |id: CacheId, out: &Tensor<Bk, 2>, taps: Taps, m: Option<&Tensor<Bk, 3>>| visits.push(seen(id, out, taps, m));
        let t1 = std::time::Instant::now();
        let passes = core.forward(rows(x, n), &blocks, state, ExpertAct::Bf16, 0, plant, Some(&mut hook));
        println!("{phase}{}: {n} rows through 36 visits in {:.0} ms", plant.map(|p| format!(" planted {p:?}")).unwrap_or_default(), t1.elapsed().as_secs_f64() * 1e3);
        (passes, visits)
    };
    let run = |state: &mut CoreState, phase: &str, plant: Option<Plant>| {
        run_x(state, phase, input(&format!("x.{phase}")), input(&format!("emb.{phase}")), plant)
    };

    let compare = |rep: &mut Report, phase: &str, passes: &[PassOut], visits: &[Seen], state: Option<&CoreState>| {
        for s in visits {
            let tag = format!("p{}.l{}:{phase}", s.id.pass, s.id.layer);
            let up = |run: &str, n: &str| input(&format!("{run}.p{}.l{}.{phase}.{n}", s.id.pass, s.id.layer));
            for (name, v) in &s.taps {
                rep.row(&tag, name, v, &up("bf16", name), &up("f32", name));
            }
            if let Some(st) = state {
                let st = &st.visits[&s.id];
                let base = format!("{{run}}.p{}.l{}.{phase}", s.id.pass, s.id.layer);
                let (hk, hv) = held_kv(st);
                for (name, ours) in [("k", hk), ("v", hv)] {
                    let (shape, a) = r.f32s(&format!("{}.{name}", base.replace("{run}", "bf16")));
                    let a = heads_to_rows(&shape, &a);
                    let b = heads_to_rows(&shape, &r.f32s(&format!("{}.{name}", base.replace("{run}", "f32"))).1);
                    let width = shape[0] * shape[2];
                    let (ours, a, b, n) = matching_suffix(&ours, &a, &b, width);
                    rep.row(&tag, &format!("state {name} ({n}r)"), ours, a, b);
                }
                for i in 0..4 {
                    let f = |run: &str| {
                        let (shape, v) = r.f32s(&format!("{}.conv{i}", base.replace("{run}", run)));
                        conv_to_rows(&shape, &v)
                    };
                    rep.row(&tag, &format!("state conv{i}"), &host(st.conv[i].clone()), &f("bf16"), &f("f32"));
                }
            }
            let rset = |run: &str| -> Vec<BTreeSet<i32>> {
                r.i32s(&format!("{run}.p{}.l{}.{phase}.router_indices", s.id.pass, s.id.layer))
                    .chunks(t.num_experts_per_tok)
                    .map(|c| c.iter().copied().collect())
                    .collect()
            };
            let (r16, r32) = (rset("bf16"), rset("f32"));
            let overlap = |a: &[BTreeSet<i32>], b: &[BTreeSet<i32>]| -> usize {
                a.iter().zip(b).map(|(x, y)| x.intersection(y).count()).sum()
            };
            let total = s.routing.len() * t.num_experts_per_tok;
            if !rep.quiet {
                // where the error sits: rows whose routing differs from f32's, and the per-row ratio of the
                // visit's output (Mary vs f32 over upstream's own bf16-vs-f32, row by row)
                let differ = |a: &[BTreeSet<i32>]| -> Vec<usize> {
                    a.iter().zip(&r32).enumerate().filter(|(_, (x, y))| x != y).map(|(i, _)| i).collect()
                };
                let out = &s.taps[0].1;
                let (o16, o32) = (up("bf16", "out"), up("f32", "out"));
                let per_row: Vec<String> = (0..s.routing.len())
                    .map(|i| {
                        let sl = i * h..(i + 1) * h;
                        let sp = rel_l2(&o16[sl.clone()], &o32[sl.clone()]);
                        format!("{:.2}", rel_l2(&out[sl.clone()], &o32[sl]) / sp.max(1e-12))
                    })
                    .collect();
                // a flip is a near tie when upstream f32's own gap between its 8th and 9th selection score
                // (sigmoid(logit) + bias) is below Mary's largest selection-score error on that row
                let e = t.n_routed_experts;
                let bias = &router_bias[&s.id.layer];
                let l32 = up("f32", "router_logits");
                let ml = &s.taps.iter().find(|(n, _)| *n == "router_logits").unwrap().1;
                let ties: Vec<String> = differ(&s.routing)
                    .into_iter()
                    .map(|row| {
                        let key = |l: &[f32]| -> Vec<f32> { (0..e).map(|x| sig(l[row * e + x]) + bias[x]).collect() };
                        let (k32, km) = (key(&l32), key(ml));
                        let mut sorted = k32.clone();
                        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
                        let gap = sorted[t.num_experts_per_tok - 1] - sorted[t.num_experts_per_tok];
                        let err = k32.iter().zip(&km).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        format!("row {row}: gap {gap:.2e} vs Mary key err {err:.2e}{}", if gap <= 2.0 * err { " (tie)" } else { " (NOT a tie)" })
                    })
                    .collect();
                rep.lines.push(format!(
                    "{tag:22} where            routing differs from f32 at rows Mary {:?}, upstream bf16 {:?}; out per-row ratio [{}]; {}",
                    differ(&s.routing),
                    differ(&r16),
                    per_row.join(" "),
                    ties.join("; ")
                ));
                rep.lines.push(format!(
                    "{tag:22} routing          shared experts with f32 {}/{total}, with bf16 {}/{total}  (upstream bf16 vs f32 {}/{total})",
                    overlap(&s.routing, &r32),
                    overlap(&s.routing, &r16),
                    overlap(&r16, &r32),
                ));
                rep.json.push(format!(
                    "{{\"run\":\"{tag}\",\"routing_shared_f32\":{},\"routing_shared_bf16\":{},\"upstream_shared\":{},\"total\":{total}}}",
                    overlap(&s.routing, &r32),
                    overlap(&s.routing, &r16),
                    overlap(&r16, &r32)
                ));
            }
        }
        // the block states at each pass's end, then the core's output
        // upstream's [t, n, H]: n = the pre-loop block, the pass's first input and layer 12's input
        let nb = r.f32s(&format!("f32.p0.{phase}.blocks")).0[1];
        for (p, po) in passes.iter().enumerate() {
            let up = |run: &str| input(&format!("{run}.p{p}.{phase}.blocks"));
            let (u16, u32) = (up("bf16"), up("f32"));
            if po.blocks.len() != nb {
                rep.check(&format!("p{p}:{phase} block count"), false, format!("{} blocks, upstream {nb}", po.blocks.len()));
                continue;
            }
            for (k, b) in po.blocks.iter().enumerate() {
                rep.row(&format!("p{p}:{phase}"), &format!("end block {k}"), &host(b.clone()), &block_of(&u16, nb, k, h), &block_of(&u32, nb, k, h));
            }
        }
        let last = passes.last().unwrap();
        let up = |run: &str, n: &str| input(&format!("{run}.core.{phase}.{n}"));
        rep.row(&format!("core:{phase}"), "hidden", &host(last.hidden.clone()), &up("bf16", "hidden"), &up("f32", "hidden"));
        let (u16, u32) = (up("bf16", "blocks"), up("f32", "blocks"));
        for (k, b) in last.blocks.iter().enumerate().take(nb) {
            rep.row(&format!("core:{phase}"), &format!("block {k}"), &host(b.clone()), &block_of(&u16, nb, k, h), &block_of(&u32, nb, k, h));
        }
    };

    let mut rep = Report::default();
    // prompt, then the step token through the carried states
    let mut state = core.new_state(&dev);
    let (pp, vp) = run(&mut state, "prefill", None);
    compare(&mut rep, "prefill", &pp, &vp, Some(&state));
    let (ps, vs) = run(&mut state, "step", None);
    compare(&mut rep, "step", &ps, &vs, Some(&state));
    assert!(state.visits.values().all(|s| s.pos == 27), "every visit carried all 27 positions");
    assert_eq!(state.visits.len(), 36);
    // all rows at once with fresh states
    let mut fresh = core.new_state(&dev);
    let (pw, vw) = run(&mut fresh, "whole", None);
    compare(&mut rep, "whole", &pw, &vw, None);

    // the cached step against the replay's last row, as closely as upstream's own agree
    let last_row = |v: Vec<f32>| v[v.len() - h..].to_vec();
    let pass_checks = |rep: &mut Report, ps: &[PassOut], pw: &[PassOut]| {
        for (p, (s, w)) in ps.iter().zip(pw).enumerate() {
            let ours = rel_l2(&host(s.hidden.clone()), &last_row(host(w.hidden.clone())));
            let up = |run: &str, ph: &str| input(&format!("{run}.p{p}.l{}.{ph}.out", lc.core_end - 1));
            let u32 = rel_l2(&up("f32", "step"), &last_row(up("f32", "whole")));
            let u16 = rel_l2(&up("bf16", "step"), &last_row(up("bf16", "whole")));
            let spread = rel_l2(&up("bf16", "step"), &up("f32", "step"));
            let bound = TOL * u16.max(u32).max(spread);
            rep.check(
                &format!("pass {p} cached step vs replay"),
                ours <= bound,
                format!("Mary step vs whole[26] rel-L2 {ours:.3e}; upstream f32 {u32:.3e}, bf16 {u16:.3e}; bf16-f32 step spread {spread:.3e}; bound {bound:.3e}"),
            );
        }
    };
    pass_checks(&mut rep, &ps, &pw);
    let ours: Vec<f32> = vs.iter().map(|s| s.taps[0].1.clone()).flatten().collect();
    let replay: Vec<f32> = vw.iter().map(|s| last_row(s.taps[0].1.clone())).flatten().collect();
    rep.lines.push(format!("all 36 visit outputs, cached step vs replay row 26: rel-L2 {:.3e}", rel_l2(&ours, &replay)));

    // planted faults: each must be noticed by the same comparison
    for plant in [Plant::NoReset, Plant::SharedQuery] {
        let mut st = core.new_state(&dev);
        let (pp, vp) = run(&mut st, "prefill", Some(plant));
        let mut q = Report { quiet: true, ..Report::default() };
        compare(&mut q, "prefill", &pp, &vp, None);
        rep.check(
            &format!("planted {plant:?} noticed"),
            q.fails > 0,
            format!("{} of {} prefill comparisons outside, worst ratio {:.1}", q.fails, q.rows, q.worst),
        );
    }

    for l in &rep.lines {
        println!("{l}");
    }
    println!("tensors: {} compared, worst ratio {:.2} of TOL {TOL}; {} outside or failed", rep.rows, rep.worst, rep.fails);
    if let Some(p) = args.get(5) {
        std::fs::write(p, format!("[\n{}\n]\n", rep.json.join(",\n"))).expect("receipt");
    }
    if std::env::var("CORE_ROUTE_CONTROL").is_ok() {
        route_control(&Ctl { core: &core, dev: &dev, h, top_k: t.num_experts_per_tok, bias: &router_bias, input: &input, run: &run, run_x: &run_x, compare: &compare, pass_checks: &pass_checks }, &vp, &vs, &vw);
    }
    std::process::exit(if rep.fails == 0 { 0 } else { 1 });
}

type Run<'a> = &'a dyn Fn(&mut CoreState, &str, Option<Plant>) -> (Vec<PassOut>, Vec<Seen>);
type RunX<'a> = &'a dyn Fn(&mut CoreState, &str, Vec<f32>, Vec<f32>, Option<Plant>) -> (Vec<PassOut>, Vec<Seen>);
type Compare<'a> = &'a dyn Fn(&mut Report, &str, &[PassOut], &[Seen], Option<&CoreState>);
type PassChecks<'a> = &'a dyn Fn(&mut Report, &[PassOut], &[PassOut]);

/// What the routing control borrows from `main`.
struct Ctl<'a> {
    core: &'a Core,
    dev: &'a burn::backend::cuda::CudaDevice,
    h: usize,
    top_k: usize,
    bias: &'a std::collections::BTreeMap<usize, Vec<f32>>,
    input: &'a dyn Fn(&str) -> Vec<f32>,
    run: Run<'a>,
    run_x: RunX<'a>,
    compare: Compare<'a>,
    pass_checks: PassChecks<'a>,
}

fn sorted(v: &[usize]) -> Vec<usize> {
    let mut v = v.to_vec();
    v.sort();
    v
}

/// A visit's selection scores (sigmoid(logit) + bias) on `row`.
fn scores(s: &Seen, row: usize, bias: &[f32]) -> Vec<f32> {
    let e = bias.len();
    let l = &s.taps.iter().find(|(n, _)| *n == "router_logits").unwrap().1;
    (0..e).map(|x| 1.0 / (1.0 + (-l[row * e + x]).exp()) + bias[x]).collect()
}

/// `e:w` for a row's picks, ascending expert id.
fn fmt_picks(p: &(Vec<usize>, Vec<f32>)) -> String {
    let mut v: Vec<(usize, f32)> = p.0.iter().copied().zip(p.1.iter().copied()).collect();
    v.sort_by_key(|x| x.0);
    v.iter().map(|(e, w)| format!("{e}:{w:.6}")).collect::<Vec<_>>().join(",")
}

/// Visits whose step row 0 and replay row `rr` route to different sets.
fn disputes(step: &[Seen], replay: &[Seen], rr: usize) -> Vec<(CacheId, Vec<usize>, Vec<usize>)> {
    step.iter()
        .zip(replay)
        .filter_map(|(s, w)| {
            assert_eq!(s.id, w.id, "the step and the replay visit in the same order");
            let (a, b) = (sorted(&s.picks[0].0), sorted(&w.picks[rr].0));
            (a != b).then_some((s.id, a, b))
        })
        .collect()
}

fn bits_differ(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

/// The routing control (`CORE_ROUTE_CONTROL`, off by default): the natural
/// routes where the cached step and the replay disagree, then the same
/// prompt, step and replay with only those visits' sets forced to agree, on
/// the replay's set and on the step's, and (`CORE_ROUTE_INJECT`, e.g.
/// `p2.l9=1,2,..;p2.l10=..`) the step's row forced to given sets alone. Each
/// case reports the unchanged checks, the cached-vs-replay keys, values and
/// convolution tails, and a second decode step against a 28-row replay.
fn route_control(c: &Ctl, vp: &[Seen], vs: &[Seen], vw: &[Seen]) {
    use mary::models::inkling2_loop::moe::force;
    println!("control: lane {}", std::env::var("MINI_MOE").unwrap_or_else(|_| "grouped".into()));
    // the natural routes at every visit where step row 0 and replay row 26 disagree
    let nat = disputes(vs, vw, 26);
    for (id, a, b) in &nat {
        let (s, w) = (vs.iter().find(|v| v.id == *id).unwrap(), vw.iter().find(|v| v.id == *id).unwrap());
        let bias = &c.bias[&id.layer];
        let only_s: Vec<usize> = a.iter().filter(|x| !b.contains(x)).copied().collect();
        let only_w: Vec<usize> = b.iter().filter(|x| !a.contains(x)).copied().collect();
        let gap = |sc: &[f32]| {
            let mut v = sc.to_vec();
            v.sort_by(|x, y| y.total_cmp(x));
            v[c.top_k - 1] - v[c.top_k]
        };
        let (ss, sw) = (scores(s, 0, bias), scores(w, 26, bias));
        let d = |sc: &[f32]| -> Vec<String> { only_s.iter().zip(&only_w).map(|(x, y)| format!("{:.3e}", sc[*x] - sc[*y])).collect() };
        println!(
            "control natural p{}.l{}: step row 0 [{}] replay row 26 [{}]; step-only {:?} replay-only {:?}; score(step-only) - score(replay-only): in the step {:?}, in the replay {:?}; 8th-9th gap step {:.3e} replay {:.3e}; router logits step vs replay row 26 rel-L2 {:.3e}",
            id.pass, id.layer, fmt_picks(&s.picks[0]), fmt_picks(&w.picks[26]), only_s, only_w, d(&ss), d(&sw), gap(&ss), gap(&sw),
            rel_l2(&s.taps[2].1, &w.taps[2].1[26 * c.bias[&id.layer].len()..]),
        );
    }
    let inject: Vec<String> = nat.iter().map(|(id, a, _)| format!("p{}.l{}={}", id.pass, id.layer, a.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))).collect();
    println!("control inject {}", inject.join(";"));
    let table = |pick: &dyn Fn(&Vec<usize>, &Vec<usize>) -> Vec<usize>, row: usize| -> force::Table {
        nat.iter().map(|(id, a, b)| ((id.layer, id.pass), vec![(row, pick(a, b))])).collect()
    };
    let mut cases: Vec<(String, force::Table, force::Table)> = vec![
        ("rerun".into(), force::Table::new(), force::Table::new()),
        ("agree-on-replay".into(), table(&|_, b| b.clone(), 0), table(&|_, b| b.clone(), 26)),
        ("agree-on-step".into(), table(&|a, _| a.clone(), 0), table(&|a, _| a.clone(), 26)),
    ];
    if let Ok(spec) = std::env::var("CORE_ROUTE_INJECT") {
        let t: force::Table = spec
            .split(';')
            .filter(|x| !x.is_empty())
            .map(|kv| {
                let (k, v) = kv.split_once('=').expect("p<pass>.l<layer>=<ids>");
                let (p, l) = k.trim_start_matches('p').split_once(".l").expect("p<pass>.l<layer>");
                ((l.parse().unwrap(), p.parse().unwrap()), vec![(0, v.split(',').map(|x| x.parse().unwrap()).collect())])
            })
            .collect();
        cases.push(("inject-step".into(), t, force::Table::new()));
    }
    let (h, dev) = (c.h, c.dev);
    for (name, fstep, fwhole) in cases {
        let took = |t: &force::Table, seen: &[Seen]| -> usize {
            t.iter()
                .flat_map(|(&(l, p), rows)| rows.iter().map(move |r| (l, p, r)))
                .filter(|(l, p, (row, set))| {
                    let s = seen.iter().find(|v| v.id.layer == *l && v.id.pass == *p).unwrap();
                    sorted(&s.picks[*row].0) != sorted(set)
                })
                .count()
        };
        let mut rep = Report::default();
        let mut st = c.core.new_state(dev);
        let (pp, vp2) = (c.run)(&mut st, "prefill", None);
        (c.compare)(&mut rep, "prefill", &pp, &vp2, Some(&st));
        let pre_bits: usize = vp.iter().zip(&vp2).map(|(a, b)| bits_differ(&a.taps[0].1, &b.taps[0].1)).sum();
        force::install(fstep.clone());
        let (ps, vs2) = (c.run)(&mut st, "step", None);
        force::clear();
        (c.compare)(&mut rep, "step", &ps, &vs2, Some(&st));
        let mut fr = c.core.new_state(dev);
        force::install(fwhole.clone());
        let (pw, vw2) = (c.run)(&mut fr, "whole", None);
        force::clear();
        (c.compare)(&mut rep, "whole", &pw, &vw2, None);
        (c.pass_checks)(&mut rep, &ps, &pw);
        println!(
            "control {name}: forced step visits {:?} whole visits {:?}; forced rows that did not take their set {}; prefill visit outputs differing bits from the natural run {pre_bits}",
            fstep.keys().map(|(l, p)| format!("p{p}.l{l}")).collect::<Vec<_>>(),
            fwhole.iter().map(|((l, p), r)| format!("p{p}.l{l}.r{}", r[0].0)).collect::<Vec<_>>(),
            took(&fstep, &vs2) + took(&fwhole, &vw2),
        );
        // forcing a row's own natural set: its weights against the natural run's, by expert id
        let own = |t: &force::Table, nat: &[Seen], got: &[Seen]| -> (usize, usize, f32) {
            let (mut rows, mut not_bits, mut worst) = (0, 0, 0f32);
            for (&(l, p), forced) in t {
                let at = |v: &[Seen]| v.iter().position(|s| s.id.layer == l && s.id.pass == p).unwrap();
                let (n, g) = (&nat[at(nat)], &got[at(got)]);
                for (row, set) in forced {
                    if sorted(&n.picks[*row].0) != sorted(set) {
                        continue;
                    }
                    rows += 1;
                    let (np, gp) = (&n.picks[*row], &g.picks[*row]);
                    for (j, e) in gp.0.iter().enumerate() {
                        let k = np.0.iter().position(|x| x == e).unwrap();
                        not_bits += (gp.1[j].to_bits() != np.1[k].to_bits()) as usize;
                        worst = worst.max((gp.1[j] - np.1[k]).abs());
                    }
                }
            }
            (rows, not_bits, worst)
        };
        let (ws, wsb, wsd) = own(&fstep, vs, &vs2);
        let (ww, wwb, wwd) = own(&fwhole, vw, &vw2);
        let whole_bits: usize = vw.iter().zip(&vw2).map(|(a, b)| bits_differ(&a.taps[0].1, &b.taps[0].1)).sum();
        println!(
            "control {name}: rows forced to their own natural set: step {ws} (weights not bit-equal {wsb}, max |dw| {wsd:.3e}), replay {ww} (weights not bit-equal {wwb}, max |dw| {wwd:.3e}); replay visit outputs differing bits from the natural replay {whole_bits}"
        );
        for l in rep.lines.iter().filter(|l| l.starts_with("check") || l.ends_with("OUTSIDE")) {
            println!("control {name}: {l}");
        }
        println!("control {name}: tensors: {} compared, worst ratio {:.2} of TOL {TOL}; {} outside or failed", rep.rows, rep.worst, rep.fails);
        let left = disputes(&vs2, &vw2, 26);
        println!(
            "control {name}: step-vs-replay routing disagreements left: {:?}",
            left.iter().map(|(id, a, b)| format!("p{}.l{} {a:?} vs {b:?}", id.pass, id.layer)).collect::<Vec<_>>()
        );
        let outs = |v: &[Seen], last: bool| -> Vec<f32> {
            v.iter().flat_map(|s| if last { s.taps[0].1[s.taps[0].1.len() - h..].to_vec() } else { s.taps[0].1.clone() }).collect()
        };
        println!("control {name}: all 36 visit outputs, cached step vs replay row 26 rel-L2 {:.3e}", rel_l2(&outs(&vs2, false), &outs(&vw2, true)));
        // the carried state the next token reads: cached (prompt then step) against the replay's
        let mut worst: [(f64, String); 6] = std::array::from_fn(|_| (0f64, String::new()));
        let mut p2 = Vec::new();
        for (id, a) in &st.visits {
            let b = &fr.visits[id];
            let (ka, va) = held_kv(a);
            let (kb, vb) = held_kv(b);
            let mut e = vec![rel_l2(&ka, &kb), rel_l2(&va, &vb)];
            e.extend((0..4).map(|i| rel_l2(&host(a.conv[i].clone()), &host(b.conv[i].clone()))));
            for (j, x) in e.iter().enumerate() {
                if *x > worst[j].0 {
                    worst[j] = (*x, format!("p{}.l{}", id.pass, id.layer));
                }
            }
            if id.pass == 2 && (8..=12).contains(&id.layer) {
                p2.push(format!("p2.l{} {}", id.layer, e.iter().map(|x| format!("{x:.2e}")).collect::<Vec<_>>().join("/")));
            }
        }
        let names = ["k", "v", "conv0", "conv1", "conv2", "conv3"];
        println!(
            "control {name}: carried state cached vs replay, worst rel-L2 per tensor: {}; pass 2 layers 8-12 (k/v/conv0-3): {}",
            names.iter().zip(&worst).map(|(n, (x, at))| format!("{n} {x:.3e} at {at}")).collect::<Vec<_>>().join(", "),
            p2.join("; ")
        );
        // a second decode step (the step token again) against a 28-row replay, the forced rows forced again
        let (ps3, vs3) = (c.run_x)(&mut st, "step2", (c.input)("x.step"), (c.input)("emb.step"), None);
        let cat = |a: &str, b: &str| -> Vec<f32> { [(c.input)(a), (c.input)(b)].concat() };
        let mut fr28 = c.core.new_state(dev);
        force::install(fwhole.clone());
        let (pw3, vw3) = (c.run_x)(&mut fr28, "whole28", cat("x.whole", "x.step"), cat("emb.whole", "emb.step"), None);
        force::clear();
        let last = |t: &Tensor<Bk, 2>| {
            let v = host(t.clone());
            v[v.len() - h..].to_vec()
        };
        println!(
            "control {name}: second step vs replay row 27, per pass core output rel-L2 {}; all 36 visit outputs {:.3e}; routing disagreements {:?}",
            ps3.iter().zip(&pw3).map(|(a, b)| format!("{:.3e}", rel_l2(&host(a.hidden.clone()), &last(&b.hidden)))).collect::<Vec<_>>().join(" "),
            rel_l2(&outs(&vs3, false), &outs(&vw3, true)),
            disputes(&vs3, &vw3, 27).iter().map(|(id, a, b)| format!("p{}.l{} {a:?} vs {b:?}", id.pass, id.layer)).collect::<Vec<_>>()
        );
    }
}
