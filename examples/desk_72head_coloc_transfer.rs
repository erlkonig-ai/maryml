//! Horizon `4c2c4978` + `82065a08`: Zero-Shot Evaluation of Landed `4b9dd17` `coloc_top6_mass`
//! (`PASS0_PRESENCE_CLUSTER_HEADS`) and Full 72-Head Pass-0 Census (`h00..h23` x `L05/L11/L17`)
//! on 10 Unmodified Historical 8 Dec `KIND_GAZE` Reachy Desk Photos (`640x360`, mirror swap `n=20`
//! present + `40` absent indoor objects).
//!
//! Tests BOTH:
//!   - MODE 1: Single-Pass Raw (exact `frankenmodel_reflex` runtime, zero neutral pass, `gaze_default = 0.25`)
//!   - MODE 2: Neutral-Subtracted (`"Describe this room."`, `gaze_default = 0.25`)
//!
//! Strictly non-sampling (`MiniModel::open_pass0_from_store`, zero generated tokens, zero new weights).

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};
use anybytes::{Bytes, View};
use mary::model_collection::{open_model_collection, parse_collection_handle, snapshot_model_collection_for};
use mary::models::inkling2_loop::attention_pointer::{
    AttentionPointerConfig, PASS0_PRESENCE_CLUSTER_HEADS, centroid_3x3_local, coloc_3x3_max,
    coloc_cluster_mass, neutral_subtract_map, readout_pass0_visits, resize_rgb8_bilinear,
    shift_causal_lag_1,
};
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::{AttnVisitMass, MiniModel};
use mary::models::inkling2_loop::vision_input::{Pixels, Raster, preprocess};
use mary::persist::read_model_pile_snapshot_read_only;
use triblespace::core::metadata;
use triblespace::core::repo::BlobStoreGet;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
use triblespace::prelude::inlineencodings::{F64, GenId, Handle};
use triblespace::prelude::*;

const KIND_GAZE: Id = id_hex!("F8026BC298568981365790167D946E00");
const HFOV_DEG: f32 = 75.0;
const VFOV_DEG: f32 = 46.0;

fn pinned_foreign<S: triblespace::core::inline::InlineEncoding>(id: Id) -> Attribute<S> {
    Attribute::<S>::from_fragment_unchecked(triblespace::core::trible::Fragment::rooted(id, TribleSet::new()))
}
mod body_capture {
    use super::*;
    #[allow(non_upper_case_globals)]
    pub static frame: LazyLock<Attribute<Handle<RawBytes>>> =
        LazyLock::new(|| pinned_foreign(id_hex!("FC033C3E4E74105D83E8C44004AD8EB7")));
    #[allow(non_upper_case_globals)]
    pub static note: LazyLock<Attribute<Handle<UTF8String>>> =
        LazyLock::new(|| pinned_foreign(id_hex!("4E12AEBAB07830F8EEEF997957EA27D4")));
}
mod body_gaze {
    use super::*;
    #[allow(non_upper_case_globals)]
    pub static aimed_in: LazyLock<Attribute<GenId>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("35A2E6E4E5867735C9E325B50305FA91")));
    #[allow(non_upper_case_globals)]
    pub static u: LazyLock<Attribute<F64>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("4978742E89B52D0749B49B2C09C84DC7")));
    #[allow(non_upper_case_globals)]
    pub static v: LazyLock<Attribute<F64>> =
        LazyLock::new(|| Attribute::anchored(id_hex!("96EA6B952DC6B90BD9A403254FED1713")));
}

struct RealPhoto {
    #[allow(dead_code)]
    gaze_hex: String,
    #[allow(dead_code)]
    obj_key: &'static str,
    phrase: &'static str,
    w: usize,
    h: usize,
    rgb_full: Arc<Vec<u8>>,
    u_norm: f32,
    v_norm: f32,
}

fn normalize_desk_object(note: &str) -> Option<(&'static str, &'static str)> {
    let low = note.to_lowercase();
    if low.contains("lamp") || low.contains("globe") { return Some(("lamp", "hanging globe lamp")); }
    if low.contains("guitar") { return Some(("guitar", "acoustic guitar on the wall")); }
    if low.contains("piano") { return Some(("piano", "upright piano")); }
    if low.contains("monitor") || low.contains("screen") { return Some(("monitor", "computer monitor")); }
    if low.contains("headphone") { return Some(("headphones", "headphones")); }
    if low.contains("framed drawing") || low.contains("drawing") { return Some(("drawing", "framed drawing on the wall")); }
    if low.contains("bookshelf") || low.contains("shelf") { return Some(("bookshelf", "bookshelf")); }
    if low.contains("white mug") || low.contains("mug") { return Some(("mug", "white mug")); }
    if low.contains("white charger") || low.contains("charger") { return Some(("charger", "white charger on the desk")); }
    if low.contains("lite head") || low.contains("robot") || low.contains("reachy") { return Some(("robot", "white robot head")); }
    if low.contains("cushion") || low.contains("cat bed") { return Some(("cushion", "grey cushion")); }
    None
}

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

fn mirror_rgb_h(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let s = (y * w + (w - 1 - x)) * 3;
            let d = (y * w + x) * 3;
            out[d..d + 3].copy_from_slice(&src[s..s + 3]);
        }
    }
    out
}

fn project_rgb(model: &Arc<MiniModel>, rgb: &[u8], w: usize, h: usize) -> Result<(Vec<f32>, (usize, usize), usize)> {
    let geom = model.vision_geometry()?;
    let toks = preprocess(geom, Raster { width: w, height: h, pixels: Pixels::Rgb8(rgb) }).map_err(|e| anyhow!("{e}"))?;
    let grid = toks.grid;
    let mut projs = model.project_images(std::slice::from_ref(&toks))?;
    Ok((projs.pop().unwrap().values, grid, geom.tile()))
}

fn run_pass0_visits(model: &Arc<MiniModel>, feats: &[f32], n_tok: usize, prompt: &str) -> Result<Vec<AttnVisitMass>> {
    let tok = model.content_tokenizer();
    let sys_ids = tok.encode("Thinking effort level: 0", false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    let q_ids = tok.encode(prompt, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    let img_id = model.image_token_id();
    let mut ids = Vec::with_capacity(sys_ids.len() + n_tok + q_ids.len() + 12);
    ids.push(Marker::MessageSystem.id()); ids.push(Marker::ContentText.id()); ids.extend_from_slice(&sys_ids); ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id()); ids.push(Marker::ContentImage.id());
    let ks = ids.len(); ids.extend(std::iter::repeat_n(img_id, n_tok)); let ke = ids.len();
    ids.push(Marker::EndMessage.id()); ids.push(Marker::MessageUser.id()); ids.push(Marker::ContentText.id());
    let qs = ids.len(); ids.extend_from_slice(&q_ids); let qe = ids.len(); ids.push(Marker::EndMessage.id());
    model.probe_image_attention_pass0(&ids, feats, ks..ke, qs..qe)
}

fn extract_layer_means(visits: &[AttnVisitMass]) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let (mut l5, mut l11, mut l17) = (None, None, None);
    for v in visits {
        match v.layer {
            5 => l5 = Some(v.mean_head_mass.clone()),
            11 => l11 = Some(v.mean_head_mass.clone()),
            17 => l17 = Some(v.mean_head_mass.clone()),
            _ => {}
        }
    }
    Ok((l5.unwrap(), l11.unwrap(), l17.unwrap()))
}

fn extract_cluster6_raw<'a>(visits: &'a [AttnVisitMass]) -> Result<[&'a [f32]; 6]> {
    let mut slots: [Option<&'a [f32]>; 6] = [None; 6];
    for v in visits {
        for (i, &(cl, ch)) in PASS0_PRESENCE_CLUSTER_HEADS.iter().enumerate() {
            if v.layer == cl {
                slots[i] = Some(v.per_head_mass.get(ch).ok_or_else(|| anyhow!("missing L{cl}_h{ch:02}"))?.as_slice());
            }
        }
    }
    let mut vec_refs = Vec::with_capacity(6);
    for (i, s) in slots.into_iter().enumerate() {
        vec_refs.push(s.ok_or_else(|| anyhow!("missing cluster head {i}"))?);
    }
    Ok(vec_refs.try_into().unwrap())
}

fn extract_all_aligned(visits: &[AttnVisitMass], neut: Option<&[AttnVisitMass]>) -> Result<(Vec<(usize, usize)>, Vec<Vec<f32>>)> {
    let mut entries: Vec<(usize, usize, Vec<f32>)> = Vec::new();
    for (idx, v) in visits.iter().enumerate() {
        if !matches!(v.layer, 5 | 11 | 17) { continue; }
        let shift = v.layer < 17;
        for (h, raw) in v.per_head_mass.iter().enumerate() {
            let m = if let Some(ns) = neut {
                neutral_subtract_map(raw, &ns[idx].per_head_mass[h])?
            } else {
                raw.clone()
            };
            entries.push((v.layer, h, if shift { shift_causal_lag_1(&m) } else { m }));
        }
    }
    entries.sort_by_key(|(l, h, _)| (*l, *h));
    let meta = entries.iter().map(|(l, h, _)| (*l, *h)).collect();
    let maps = entries.into_iter().map(|(_, _, m)| m).collect();
    Ok((meta, maps))
}

fn median(mut xs: Vec<f32>) -> f32 {
    if xs.is_empty() { return 0.0; }
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    if n % 2 == 1 { xs[n / 2] } else { 0.5 * (xs[n / 2 - 1] + xs[n / 2]) }
}

fn auroc_and_fa90(pos: &[f32], neg: &[f32]) -> (f64, f64, usize) {
    if pos.is_empty() || neg.is_empty() { return (f64::NAN, f64::NAN, 0); }
    let mut wins = 0.0f64;
    for &p in pos { for &n in neg { if p > n { wins += 1.0; } else if p == n { wins += 0.5; } } }
    let auc = wins / ((pos.len() * neg.len()) as f64);
    let mut sp = pos.to_vec();
    sp.sort_by(|a, b| b.total_cmp(a));
    let k = ((pos.len() as f64 * 0.90).ceil() as usize).clamp(1, pos.len());
    let thr90 = sp[k - 1];
    let fa90 = 100.0 * neg.iter().filter(|&&x| x >= thr90).count() as f64 / neg.len() as f64;
    let max_n = neg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let zfa = pos.iter().filter(|&&p| p > max_n).count();
    (auc, fa90, zfa)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("MARY_PILE").ok()).ok_or_else(|| anyhow!("pass --pile or MARY_PILE"))?);
    let model_col = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let body_col = arg(&args, "--body-collection").unwrap_or_else(|| "blake3:7e4125dea3f76494d05dc3df7b99a8c060a1ed6bf46967272984059e585a6a80".into());
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

    let _cuda_warmup = burn::tensor::Tensor::<burn::backend::Cuda, 1>::zeros([1], &Default::default());
    let store = read_model_pile_snapshot_read_only(&pile)?;
    let b_opened = open_model_collection(&store, parse_collection_handle(&body_col)?)?;
    let b_snap = snapshot_model_collection_for(&store, b_opened)?;
    let facts = b_snap.facts();

    let mut frame_cache: HashMap<Id, (usize, usize, Arc<Vec<u8>>, String)> = HashMap::new();
    let mut decode_cap = |cap_id: Id| -> Option<(usize, usize, Arc<Vec<u8>>, String)> {
        if let Some(hit) = frame_cache.get(&cap_id) { return Some(hit.clone()); }
        let fh = find!((h: Inline<Handle<RawBytes>>), pattern!(facts, [{ cap_id @ body_capture::frame: ?h }])).next()?.0;
        let raw: Bytes = store.get::<Bytes, RawBytes>(fh).ok()?;
        let img = match image::load_from_memory(raw.as_ref()) {
            Ok(i) => i.to_rgb8(),
            Err(e) => {
                eprintln!("WARN decode_cap {:x} ({} bytes): {e}", cap_id, raw.len());
                return None;
            }
        };
        let (w, h) = (img.width() as usize, img.height() as usize);
        let rgb = Arc::new(img.into_raw());
        let note = find!((nh: Inline<Handle<UTF8String>>), pattern!(facts, [{ cap_id @ body_capture::note: ?nh }]))
            .next()
            .and_then(|(nh,)| store.get::<View<str>, UTF8String>(nh).ok())
            .map(|v| v.to_string())
            .unwrap_or_default();
        let e = (w, h, rgb, note);
        frame_cache.insert(cap_id, e.clone());
        Some(e)
    };
    let mut gaze_rows: Vec<(Id, Id, f64, f64)> = find!(
        (g: Id, aim: Id, u: f64, v: f64),
        pattern!(facts, [{ ?g @ metadata::tag: &KIND_GAZE, body_gaze::aimed_in: ?aim, body_gaze::u: ?u, body_gaze::v: ?v }])
    ).collect();
    gaze_rows.sort_by_key(|r| format!("{:x}", r.0));
    let mut real_photos = Vec::new();
    let mut seen = HashSet::new();
    for (g_id, aim_id, u, v) in &gaze_rows {
        if !seen.insert(*aim_id) { continue; }
        let Some((w, h, rgb, note)) = decode_cap(*aim_id) else { continue; };
        let Some((obj_key, phrase)) = normalize_desk_object(&note) else { continue; };
        real_photos.push(RealPhoto {
            gaze_hex: format!("{:x}", g_id)[..8].to_string(),
            obj_key, phrase, w, h, rgb_full: rgb,
            u_norm: (*u as f32 / w as f32).clamp(0.0, 1.0),
            v_norm: (*v as f32 / h as f32).clamp(0.0, 1.0),
        });
    }
    ensure!(real_photos.len() >= 6, "expected >=6 desk photos");
    drop(b_snap);
    drop(b_opened);

    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_from_store(store, parse_collection_handle(&model_col)?, root)?);
    println!("LOADED_PASS0_AND_DESK_PHOTOS n_desk={} ms={:.1}", real_photos.len(), t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    let (dw, dh) = (640usize, 360usize);
    let absent_cues = ["red fire extinguisher", "yellow banana", "bicycle helmet", "green watering can"];
    let cfg_gaze = AttentionPointerConfig::gaze_default();

    struct DeskEval {
        grid: (usize, usize),
        tile_px: usize,
        vo: Vec<AttnVisitMass>,
        vf: Vec<AttnVisitMass>,
        neut_o: Vec<AttnVisitMass>,
        neut_f: Vec<AttnVisitMass>,
        va_list: Vec<Vec<AttnVisitMass>>,
    }
    let mut evals = Vec::new();
    for rp in &real_photos {
        let rgb_o = resize_rgb8_bilinear(&rp.rgb_full, rp.w, rp.h, dw, dh)?;
        let rgb_f = mirror_rgb_h(&rgb_o, dw, dh);
        let (fo, grid, tile_px) = project_rgb(&model, &rgb_o, dw, dh)?;
        let (ff, _, _) = project_rgb(&model, &rgb_f, dw, dh)?;
        let n_tok = grid.0 * grid.1;
        let neut_o = run_pass0_visits(&model, &fo, n_tok, "Describe this room.")?;
        let neut_f = run_pass0_visits(&model, &ff, n_tok, "Describe this room.")?;
        let p_pos = format!("Locate the {} in this room.", rp.phrase);
        let vo = run_pass0_visits(&model, &fo, n_tok, &p_pos)?;
        let vf = run_pass0_visits(&model, &ff, n_tok, &p_pos)?;
        let mut va_list = Vec::new();
        for ac in &absent_cues {
            va_list.push(run_pass0_visits(&model, &fo, n_tok, &format!("Locate the {ac} in this room."))?);
        }
        evals.push(DeskEval { grid, tile_px, vo, vf, neut_o, neut_f, va_list });
    }

    let n_p = real_photos.len();
    let off_mask: Vec<bool> = real_photos.iter().map(|rp| (rp.u_norm - 0.5).abs() >= 0.08).collect();
    let n_off = off_mask.iter().filter(|&&b| b).count();
    let (head_meta, _) = extract_all_aligned(&evals[0].vo, None)?;
    let n_heads = head_meta.len();
    let hname = |h: usize| format!("L{:02}_h{:02}", head_meta[h].0, head_meta[h].1);
    println!("DISCOVERED_PASS0_HEADS count={n_heads} n_desk={n_p} n_off={n_off} n_abs={}", n_p * absent_cues.len());

    for (mode_name, use_neut) in [
        ("MODE 1: SINGLE-PASS RAW (exact frankenmodel_reflex runtime, 0 neutral pass, gaze_default=0.25)", false),
        ("MODE 2: NEUTRAL-SUBTRACTED ('Describe this room.', gaze_default=0.25)", true),
    ] {
        println!("\n==========================================================================================================");
        println!("{mode_name}");
        println!("==========================================================================================================");

        let mut p_peak_p0 = Vec::new(); let mut n_peak_p0 = Vec::new();
        let mut p_peak_l5 = Vec::new(); let mut n_peak_l5 = Vec::new();
        let mut p_coloc_t6 = Vec::new(); let mut n_coloc_t6 = Vec::new();
        let mut p_h01 = Vec::new(); let mut n_h01 = Vec::new();
        let mut lr_ok = 0usize; let mut qd_ok = 0usize; let mut mir2w = 0usize; let mut off2w = 0usize;
        let mut degs = Vec::new(); let mut degs_off = Vec::new();

        // Also collect all 72 heads (localization + global PA AUC + colocated@CP0 PA AUC)
        let mut h_lr = vec![0usize; n_heads];
        let mut h_off = vec![0usize; n_heads];
        let mut h_degs: Vec<Vec<f32>> = vec![Vec::new(); n_heads];
        let mut h_g_pos: Vec<Vec<f32>> = vec![Vec::new(); n_heads];
        let mut h_g_neg: Vec<Vec<f32>> = vec![Vec::new(); n_heads];
        let mut h_c_pos: Vec<Vec<f32>> = vec![Vec::new(); n_heads];
        let mut h_c_neg: Vec<Vec<f32>> = vec![Vec::new(); n_heads];

        for (idx, de) in evals.iter().enumerate() {
            let rp = &real_photos[idx];
            let (l5o, l11o, l17o) = extract_layer_means(&de.vo)?;
            let (l5f, l11f, l17f) = extract_layer_means(&de.vf)?;
            let (nl5o, nl11o, nl17o) = extract_layer_means(&de.neut_o)?;
            let (nl5f, nl11f, nl17f) = extract_layer_means(&de.neut_f)?;
            let no_ref = if use_neut { Some((nl5o.as_slice(), nl11o.as_slice(), nl17o.as_slice())) } else { None };
            let nf_ref = if use_neut { Some((nl5f.as_slice(), nl11f.as_slice(), nl17f.as_slice())) } else { None };

            let pto = readout_pass0_visits(&l5o, &l11o, &l17o, no_ref, de.grid, Some((dw, dh, de.tile_px)), cfg_gaze)?;
            let ptf = readout_pass0_visits(&l5f, &l11f, &l17f, nf_ref, de.grid, Some((dw, dh, de.tile_px)), cfg_gaze)?;

            let ok_o = (pto.u < 0.5) == (rp.u_norm < 0.5);
            let ok_f = (ptf.u < 0.5) == ((1.0 - rp.u_norm) < 0.5);
            if ok_o { lr_ok += 1; }
            if ok_f { lr_ok += 1; }
            if ok_o && ((pto.v < 0.5) == (rp.v_norm < 0.5)) { qd_ok += 1; }
            if ok_f && ((ptf.v < 0.5) == (rp.v_norm < 0.5)) { qd_ok += 1; }
            if ok_o && ok_f { mir2w += 1; if off_mask[idx] { off2w += 1; } }
            let do_deg = (((pto.u - rp.u_norm) * HFOV_DEG).powi(2) + ((pto.v - rp.v_norm) * VFOV_DEG).powi(2)).sqrt();
            let df_deg = (((ptf.u - (1.0 - rp.u_norm)) * HFOV_DEG).powi(2) + ((ptf.v - rp.v_norm) * VFOV_DEG).powi(2)).sqrt();
            degs.push(do_deg); degs.push(df_deg);
            if off_mask[idx] { degs_off.push(do_deg); degs_off.push(df_deg); }

            let c6_o = extract_cluster6_raw(&de.vo)?;
            let n6_o = extract_cluster6_raw(&de.neut_o)?;
            let coloc_t6_o = coloc_cluster_mass(&c6_o, if use_neut { Some(&n6_o) } else { None }, de.grid, pto.u, pto.v)?;
            p_peak_p0.push(pto.peak_p0_mass);
            p_peak_l5.push(pto.peak_l5_mass);
            p_coloc_t6.push(coloc_t6_o);

            let (_, all_o) = extract_all_aligned(&de.vo, if use_neut { Some(&de.neut_o) } else { None })?;
            let (_, all_f) = extract_all_aligned(&de.vf, if use_neut { Some(&de.neut_f) } else { None })?;
            let h01_idx = head_meta.iter().position(|&(l, h)| l == 11 && h == 1).unwrap();
            p_h01.push(all_o[h01_idx].iter().copied().fold(0.0f32, f32::max));

            for h in 0..n_heads {
                let (uo, vo, gmax, _) = centroid_3x3_local(&all_o[h], de.grid, Some((dw, dh, de.tile_px)), 0.25)?;
                let (uf, vf, _, _) = centroid_3x3_local(&all_f[h], de.grid, Some((dw, dh, de.tile_px)), 0.25)?;
                let ho = (uo < 0.5) == (rp.u_norm < 0.5);
                let hf = (uf < 0.5) == ((1.0 - rp.u_norm) < 0.5);
                if ho { h_lr[h] += 1; }
                if hf { h_lr[h] += 1; }
                if ho && hf && off_mask[idx] { h_off[h] += 1; }
                h_degs[h].push((((uo - rp.u_norm) * HFOV_DEG).powi(2) + ((vo - rp.v_norm) * VFOV_DEG).powi(2)).sqrt());
                h_degs[h].push((((uf - (1.0 - rp.u_norm)) * HFOV_DEG).powi(2) + ((vf - rp.v_norm) * VFOV_DEG).powi(2)).sqrt());
                h_g_pos[h].push(gmax);
                h_c_pos[h].push(coloc_3x3_max(&all_o[h], de.grid, pto.u, pto.v)?);
            }

            for va in &de.va_list {
                let (l5a, l11a, l17a) = extract_layer_means(va)?;
                let pta = readout_pass0_visits(&l5a, &l11a, &l17a, no_ref, de.grid, Some((dw, dh, de.tile_px)), cfg_gaze)?;
                let c6_a = extract_cluster6_raw(va)?;
                let coloc_t6_a = coloc_cluster_mass(&c6_a, if use_neut { Some(&n6_o) } else { None }, de.grid, pta.u, pta.v)?;
                n_peak_p0.push(pta.peak_p0_mass);
                n_peak_l5.push(pta.peak_l5_mass);
                n_coloc_t6.push(coloc_t6_a);
                let (_, all_a) = extract_all_aligned(va, if use_neut { Some(&de.neut_o) } else { None })?;
                n_h01.push(all_a[h01_idx].iter().copied().fold(0.0f32, f32::max));
                for h in 0..n_heads {
                    h_g_neg[h].push(all_a[h].iter().copied().fold(0.0f32, f32::max));
                    h_c_neg[h].push(coloc_3x3_max(&all_a[h], de.grid, pta.u, pta.v)?);
                }
            }
        }

        println!("  EXACT_LANDED readout_pass0 (4b9dd17): LR={lr_ok:2}/{} Qd={qd_ok:2}/{} Mir2W={mir2w:2}/{n_p} Off={off2w}/{n_off} | DegMd={:.1} OffMd={:.1}",
            n_p * 2, n_p * 2, median(degs), median(degs_off));
        for (label, ps, ns) in [
            ("peak_p0_mass (frankenmodel_reflex)", &p_peak_p0, &n_peak_p0),
            ("peak_l5_mass (L5 uniform 24h)", &p_peak_l5, &n_peak_l5),
            ("peak_l11_h01_mass (L11_h01)", &p_h01, &n_h01),
            ("coloc_top6_mass (4b9dd17 @ CP0!)", &p_coloc_t6, &n_coloc_t6),
        ] {
            let (auc, fa90, zfa) = auroc_and_fa90(ps, ns);
            println!("    {label:<36} | AbsAUC={auc:.4} | FA@90R={fa90:5.1}% | 0FA={zfa:2}/{n_p}");
        }

        let mut ranked: Vec<(usize, usize, usize, f32, f64, f64)> = (0..n_heads)
            .map(|h| {
                let (ga, _, _) = auroc_and_fa90(&h_g_pos[h], &h_g_neg[h]);
                let (ca, _, _) = auroc_and_fa90(&h_c_pos[h], &h_c_neg[h]);
                (h, h_lr[h], h_off[h], median(h_degs[h].clone()), ga, ca)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.3.total_cmp(&b.3)));
        println!("  Top-10 Single Heads on Real 3D Desk (out of ALL {n_heads} heads):");
        for &(h, lr, off, dmd, ga, ca) in ranked.iter().take(10) {
            let tag = if head_meta[h].1 >= 16 { " [NEW h16..23]" } else { "" };
            println!("    {:<8} | LR={lr:2}/{} Off={off}/{n_off} DegMd={dmd:4.1} | GlbAUC={ga:.4} ColocAUC@CP0={ca:.4}{tag}", hname(h), n_p * 2);
        }
        let mut by_ca = ranked.clone();
        by_ca.sort_by(|a, b| b.5.total_cmp(&a.5));
        println!("  Top-6 Single Heads by ColocAUC@CP0 on Real 3D Desk:");
        for &(h, lr, off, dmd, ga, ca) in by_ca.iter().take(6) {
            let tag = if head_meta[h].1 >= 16 { " [NEW h16..23]" } else { "" };
            println!("    {:<8} | ColocAUC@CP0={ca:.4} GlbAUC={ga:.4} | LR={lr:2}/{} Off={off}/{n_off} DegMd={dmd:4.1}{tag}", hname(h), n_p * 2);
        }
    }

    println!("\nDESK_72HEAD_COLOC_TRANSFER_OK");
    Ok(())
}
