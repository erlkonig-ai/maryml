//! Throwaway: operand arms on the 27-token record. usage: probe pile coll root ids prompt upstream arm=spec...
use std::sync::Arc;
use burn::prelude::*;
use mary::model_collection::parse_collection_handle;
use mary::models::inkling::seam::Bk;
use mary::models::inkling2_loop::probe;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession, Rows};
use triblespace::prelude::Id;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += ((*x - *y) as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n).sqrt()
}
fn top2(v: &[f32]) -> (usize, usize) {
    let mut a = (0, f32::MIN);
    let mut b = (0, f32::MIN);
    for (i, &x) in v.iter().enumerate() {
        if x > a.1 { b = a; a = (i, x) } else if x > b.1 { b = (i, x) }
    }
    (a.0, b.0)
}
fn tf32() {
    let dev = burn::backend::cuda::CudaDevice::default();
    // 1 + 2^-e: exact in f32; TF32 keeps 10 mantissa bits, BF16 7
    for (m, n) in [(24usize, 1024usize), (648, 1024), (24576, 1024), (576, 1024)] {
        for rep in 0..3 {
            let mut l = vec![0f32; m * 16];
            for i in 0..m { for j in 0..16 { l[i * 16 + j] = 1.0 + 2f32.powi(-(8 + (j as i32 % 8))) } }
            let mut r = vec![0f32; 16 * n];
            for j in 0..16 { r[j * n + j] = 1.0 }
            let a = Tensor::<Bk, 2>::from_data(TensorData::new(l.clone(), [m, 16]), &dev);
            let b = Tensor::<Bk, 2>::from_data(TensorData::new(r, [16, n]), &dev);
            let c: Vec<f32> = a.matmul(b).into_data().to_vec().unwrap();
            let keep: Vec<String> = (0..8).map(|j| format!("2^-{}:{:e}", 8 + j, c[j] as f64 - 1.0)).collect();
            let exact = (0..m).flat_map(|i| (0..16).map(move |j| (i, j))).filter(|&(i, j)| c[i * n + j] == l[i * 16 + j]).count();
            println!("TF32 [{m},16]x[16,{n}] rep {rep}: {exact}/{} exact; row 0 minus 1: {}", m * 16, keep.join(" "));
        }
    }
    for m in [27usize, 1024] {
        let mut l = vec![0f32; 8 * 3 * m * 128];
        for (i, x) in l.iter_mut().enumerate() { *x = 1.0 + 2f32.powi(-(8 + (i % 8) as i32)) }
        let mut r = vec![0f32; 8 * 128 * m];
        for g in 0..8 { for j in 0..m.min(128) { r[(g * 128 + j) * m + j] = 1.0 } }
        let a = Tensor::<Bk, 3>::from_data(TensorData::new(l.clone(), [8, 3 * m, 128]), &dev);
        let b = Tensor::<Bk, 3>::from_data(TensorData::new(r, [8, 128, m]), &dev);
        let c: Vec<f32> = a.matmul(b).into_data().to_vec().unwrap();
        println!("TF32 QK [8,{},128]x[8,128,{m}]: row 0 minus 1 {:?}", 3 * m, (0..8).map(|j| c[j] as f64 - 1.0).collect::<Vec<_>>());
    }
}
fn logp(row: &[f32], t: usize) -> f64 {
    let m = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
    row[t] as f64 - m - row.iter().map(|x| (*x as f64 - m).exp()).sum::<f64>().ln()
}
/// Cached against replay on many rows: a PROMPT-token call then STEPS single
/// tokens, against one call over all of them. Aggregates only.
fn many(model: &Arc<MiniModel>, dir: &str, arms: &[String]) {
    const PROMPT: usize = 512;
    const STEPS: usize = 24;
    let med = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    for arm in arms {
        let (name, spec) = arm.split_once('=').unwrap();
        probe::set(spec);
        let (mut all, mut conv, mut same, mut n, mut dn, mut first) = (vec![], vec![], 0, 0, vec![], vec![]);
        for e in 0..8 {
            let ids: Vec<u32> = std::fs::read_to_string(format!("{dir}/e{e:02}.ids")).unwrap().trim().split(',').map(|x| x.parse().unwrap()).collect();
            let ids = &ids[..PROMPT + STEPS + 1];
            let full = MiniSession::new(Arc::clone(model)).append(&ids[..PROMPT + STEPS], Rows::Tail(STEPS + 1)).unwrap();
            let mut s = MiniSession::new(Arc::clone(model));
            first.push(rel_l2(s.prefill(&ids[..PROMPT]).unwrap().last(), full.row(0)));
            let mut c = vec![];
            for k in 0..STEPS {
                let l = s.decode(ids[PROMPT + k]).unwrap();
                let (x, y) = (l.last(), full.row(k + 1));
                c.push(rel_l2(x, y));
                same += (top2(x).0 == top2(y).0) as usize;
                n += 1;
                let t = ids[PROMPT + k + 1] as usize;
                dn.push(logp(y, t) - logp(x, t));
            }
            all.extend(c.clone());
            conv.push(med(&mut c));
        }
        let mean = dn.iter().sum::<f64>() / n as f64;
        let sd = (dn.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
        let mx = all.iter().cloned().fold(0.0, f64::max);
        println!("MANY {name} {spec}: rows {n} rel_l2 median {:.3e} max {mx:.3e}; per conversation [{}]; first row (long calls only) median {:.2e}; argmax agrees {same}/{n}; NLL cached-replay mean {mean:+.4} se {:.4} sd {sd:.3}",
            med(&mut all), conv.iter().map(|x| format!("{x:.1e}")).collect::<Vec<_>>().join(" "), med(&mut first), sd / (n as f64).sqrt());
    }
}
fn main() {
    mary::models::inkling::pool::choose_memory_config();
    tf32();
    let a: Vec<String> = std::env::args().collect();
    let coll = parse_collection_handle(&a[2]).unwrap();
    let root = Id::from_hex(&a[3]).unwrap();
    let ids: Vec<u32> = a[4].split(',').map(|s| s.parse().unwrap()).collect();
    let prompt: usize = a[5].parse().unwrap();
    let bytes = std::fs::read(&a[6]).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let get = |n: &str| -> Vec<f32> { st.tensor(n).unwrap().data().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let (u32_, u16_) = (get("f32.logits"), get("bf16.logits"));
    let model = Arc::new(MiniModel::open(a[1].as_ref(), coll, root).unwrap());
    let (n, v) = (ids.len(), model.vocab());
    for arm in &a[7..] {
        if let Some(dir) = arm.strip_prefix("many:") {
            many(&model, dir, &a[8..]);
            return;
        }
        let (name, spec) = arm.split_once('=').unwrap();
        probe::set(spec);
        let full = MiniSession::new(Arc::clone(&model)).append(&ids, Rows::Tail(n)).unwrap();
        let mut s = MiniSession::new(Arc::clone(&model));
        let mut inc = vec![s.prefill(&ids[..prompt]).unwrap().last().to_vec()];
        for &id in &ids[prompt..] { inc.push(s.decode(id).unwrap().last().to_vec()) }
        let mut steps = Vec::new();
        let (mut same, mut worst) = (0, 0f64);
        for (k, row) in inc.iter().enumerate() {
            let f = full.row(prompt - 1 + k);
            let r = rel_l2(row, f);
            worst = worst.max(r);
            let (x, y) = (top2(row), top2(f));
            same += (x.0 == y.0) as usize;
            steps.push(format!("{r:.2e}"));
            if x.0 != y.0 {
                println!("  {name} cached row {}: cached {} (margin over replay's {} {:.3}), replay {} (margin over cached's {:.3})", prompt - 1 + k, x.0, y.0, row[x.0] - row[y.0], y.0, f[y.0] - f[x.0]);
            }
        }
        let (mut am32, mut am16) = (0, 0);
        let mut rl = Vec::new();
        for p in 0..n {
            let (mine, r32, r16) = (full.row(p), &u32_[p * v..(p + 1) * v], &u16_[p * v..(p + 1) * v]);
            rl.push(rel_l2(mine, r32));
            let (m, x, y) = (top2(mine), top2(r32), top2(r16));
            am32 += (m.0 == x.0) as usize;
            am16 += (m.0 == y.0) as usize;
            if m.0 != x.0 || m.0 != y.0 {
                println!("  {name} row {p}: ours {} over theirs {} by {:.3}; upstream f32 {} over ours by {:.3} (its top-two margin {:.3}), upstream bf16 {} over ours by {:.3}",
                    m.0, x.0, mine[m.0] - mine[x.0], x.0, r32[x.0] - r32[m.0], r32[x.0] - r32[x.1], y.0, r16[y.0] - r16[m.0]);
            }
        }
        rl.sort_by(f64::total_cmp);
        println!("ARM {name} {spec}: cached=replay {same}/{} worst {worst:.3e} steps [{}]; argmax f32 {am32}/{n} bf16 {am16}/{n}; rel_l2 to upstream f32 median {:.3e} max {:.3e}",
            inc.len(), steps.join(" "), rl[n / 2], rl[n - 1]);
        if name == "null-1" || name == "final" || name == "base" {
            // upstream's narrowest rows
            let mut m: Vec<(usize, f32)> = (0..n).map(|p| { let r = &u32_[p * v..(p + 1) * v]; let t = top2(r); (p, r[t.0] - r[t.1]) }).collect();
            m.sort_by(|a, b| a.1.total_cmp(&b.1));
            println!("  upstream f32 narrowest margins {:?}", &m[..6]);
        }
    }
}
