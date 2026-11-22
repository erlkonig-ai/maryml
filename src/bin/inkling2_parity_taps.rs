//! DIAGNOSTIC ONLY (scratch branch patun/mini-parity-localize-20261122, not
//! for main). Dumps every visit of the Mini session forward for fixed token IDs:
//! the chained run (`chain.*`, the session's own composition, plus all rows'
//! logits), and each visit alone fed an upstream run's per-visit inputs
//! (`alone.<run>.*`, for each run named). Outputs, router logits, selection
//! bias, chosen experts and their weights. Comparison is done elsewhere.
//!
//! With `--force <tag>=<file.json>` (a list of `[call, row, [experts]]`, the
//! call index counting routed visits in execution order), also records a
//! chained run with those rows' experts forced (`forced.<tag>.*`); with
//! `--force-alone <run>:<tag>=<file.json>`, an alone run on `<run>`'s inputs so
//! forced (`aloneforced.<run>.<tag>.*`). Weights always come from Mary's own
//! router logits by the same rule.
//!
//! usage: inkling2_parity_taps <pile> <collection> <root> <ids,comma> <reference.safetensors> <out.safetensors>
//!        [run ...] [--force tag=file.json ...] [--force-alone run:tag=file.json ...]

use std::collections::HashMap;
use std::time::Instant;

use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::session::diag::VisitRecord;
use mary::models::inkling2_loop::session::{MiniModel, MiniOptions};
use safetensors::tensor::{Dtype, TensorView};
use triblespace::prelude::Id;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn put(out: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>, prefix: &str, i: usize, r: &VisitRecord, t: usize, h: usize) {
    let p = format!("{prefix}.visit.{i:02}.l{}", r.id.layer);
    let e = r.bias.len();
    let k = r.routing[0].0.len();
    out.push((format!("{p}.out"), Dtype::F32, vec![t, h], f32_bytes(&r.out)));
    out.push((format!("{p}.router"), Dtype::F32, vec![t, e], f32_bytes(&r.router_logits)));
    out.push((format!("{p}.bias"), Dtype::F32, vec![e], f32_bytes(&r.bias)));
    let ex: Vec<u8> = r.routing.iter().flat_map(|(x, _)| x.iter().flat_map(|&v| (v as i32).to_le_bytes())).collect();
    let w: Vec<f32> = r.routing.iter().flat_map(|(_, w)| w.iter().copied()).collect();
    out.push((format!("{p}.experts"), Dtype::I32, vec![t, k], ex));
    out.push((format!("{p}.weights"), Dtype::F32, vec![t, k], f32_bytes(&w)));
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() >= 7, "usage: inkling2_parity_taps <pile> <collection> <root> <ids> <reference> <out> [run ...]");
    let coll = parse_collection_handle(&a[2]).map_err(|e| anyhow::anyhow!("{e}"))?;
    let root = Id::from_hex(&a[3]).ok_or_else(|| anyhow::anyhow!("root id"))?;
    let ids: Vec<u32> = a[4].split(',').map(|s| s.parse()).collect::<Result<_, _>>()?;
    let mut runs: Vec<String> = Vec::new();
    let mut forces: Vec<(String, String)> = Vec::new();
    let mut forces_alone: Vec<(String, String, String)> = Vec::new();
    let mut it = a[7..].iter();
    while let Some(x) = it.next() {
        match x.as_str() {
            "--force" => {
                let v = it.next().expect("--force tag=file");
                let (t, f) = v.split_once('=').expect("tag=file");
                forces.push((t.into(), f.into()));
            }
            "--force-alone" => {
                let v = it.next().expect("--force-alone run:tag=file");
                let (rt, f) = v.split_once('=').expect("run:tag=file");
                let (r, t) = rt.split_once(':').expect("run:tag");
                forces_alone.push((r.into(), t.into(), f.into()));
            }
            r => runs.push(r.into()),
        }
    }
    let read_force = |f: &str| -> anyhow::Result<HashMap<(usize, usize), Vec<usize>>> {
        let v: Vec<(usize, usize, Vec<usize>)> = serde_json::from_str(&std::fs::read_to_string(f)?)?;
        Ok(v.into_iter().map(|(c, r, e)| ((c, r), e)).collect())
    };
    let bytes = std::fs::read(&a[5])?;
    let st = safetensors::SafeTensors::deserialize(&bytes)?;
    let refids: Vec<i32> = st.tensor("ids")?.data().chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    anyhow::ensure!(refids.iter().map(|&v| v as u32).collect::<Vec<_>>() == ids, "reference ids differ");

    let t0 = Instant::now();
    let model = MiniModel::open(std::path::Path::new(&a[1]), coll, root, MiniOptions::default())?;
    eprintln!("bound in {:.1} s", t0.elapsed().as_secs_f64());
    let (t, h) = (ids.len(), model.config().hidden_size);
    let mut out: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();

    let t1 = Instant::now();
    let (recs, logits) = model.diag_chain(&ids);
    eprintln!("chain: {} visits, {:.1} s", recs.len(), t1.elapsed().as_secs_f64());
    for (i, r) in recs.iter().enumerate() {
        put(&mut out, "chain", i, r, t, h);
    }
    out.push(("chain.logits".into(), Dtype::F32, vec![logits.rows, logits.vocab], f32_bytes(&logits.values)));

    for (tag, f) in &forces {
        let m = read_force(f)?;
        let n = m.len();
        mary::models::inkling2_loop::sliding::diag_force::set(Some(m));
        let (recs, logits) = model.diag_chain(&ids);
        mary::models::inkling2_loop::sliding::diag_force::set(None);
        eprintln!("forced chain {tag}: {n} rows forced");
        for (i, r) in recs.iter().enumerate() {
            put(&mut out, &format!("forced.{tag}"), i, r, t, h);
        }
        out.push((format!("forced.{tag}.logits"), Dtype::F32, vec![logits.rows, logits.vocab], f32_bytes(&logits.values)));
    }
    let names: Vec<String> = st.names().into_iter().cloned().collect();
    let refvisits = |run: &str| -> anyhow::Result<Vec<Vec<f32>>> {
        let mut refv = Vec::with_capacity(48);
        for v in 0..48 {
            let pre = format!("{run}.visit.{v:02}.");
            let name = names.iter().find(|n| n.starts_with(&pre) && n.ends_with(".out")).ok_or_else(|| anyhow::anyhow!("no {pre}*"))?;
            let tv = st.tensor(name)?;
            anyhow::ensure!(tv.dtype() == safetensors::Dtype::F32 && tv.shape() == [t, h], "{name}");
            refv.push(tv.data().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>());
        }
        Ok(refv)
    };
    for (run, tag, f) in &forces_alone {
        let refv = refvisits(run)?;
        mary::models::inkling2_loop::sliding::diag_force::set(Some(read_force(f)?));
        let recs = model.diag_alone(&ids, &refv);
        mary::models::inkling2_loop::sliding::diag_force::set(None);
        eprintln!("forced alone on {run} {tag}");
        for (i, r) in recs.iter().enumerate() {
            put(&mut out, &format!("aloneforced.{run}.{tag}"), i, r, t, h);
        }
    }
    for run in &runs {
        let mut refv = Vec::with_capacity(48);
        for v in 0..48 {
            let pre = format!("{run}.visit.{v:02}.");
            let name = names.iter().find(|n| n.starts_with(&pre) && n.ends_with(".out")).ok_or_else(|| anyhow::anyhow!("no {pre}*"))?;
            let tv = st.tensor(name)?;
            anyhow::ensure!(tv.dtype() == safetensors::Dtype::F32 && tv.shape() == [t, h], "{name}");
            refv.push(tv.data().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>());
        }
        let t2 = Instant::now();
        let recs = model.diag_alone(&ids, &refv);
        eprintln!("alone on {run}: {} visits, {:.1} s", recs.len(), t2.elapsed().as_secs_f64());
        for (i, r) in recs.iter().enumerate() {
            put(&mut out, &format!("alone.{run}"), i, r, t, h);
        }
    }
    let views: Vec<(String, TensorView)> = out
        .iter()
        .map(|(n, d, s, b)| (n.clone(), TensorView::new(*d, s.clone(), b).expect("view")))
        .collect();
    let mut meta = HashMap::new();
    meta.insert("ids".to_string(), a[4].clone());
    meta.insert("reference".to_string(), a[5].clone());
    safetensors::tensor::serialize_to_file(views, &Some(meta), std::path::Path::new(&a[6]))?;
    eprintln!("wrote {}", a[6]);
    Ok(())
}
