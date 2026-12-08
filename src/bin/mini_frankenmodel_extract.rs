//! Extract real Inkling 2 Mini looped-core tapped features (`Pass 0`, `Pass 2`,
//! and `Final`) for all 85 Pollen `reachy-mini-emotions-library` clips (ZERO
//! sampling — strictly forward-pass feature extraction!) AND benchmark real
//! GB10 CUDA latency of `GraftActionHead<Bk>::rollout_with_layers` with real
//! `lerobot/smolvla_base` weights.
//!
//! Usage:
//!   mini_frankenmodel_extract \
//!     --pile <path/to/self.pile> \
//!     --collection <blake3:...> \
//!     --root <HEX_ID> \
//!     --emotions-dir <path/to/emotions-repo> \
//!     --smolvla <path/to/model.safetensors> \
//!     --out <path/to/mini_franken_dataset.bin>

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::Distribution;
use mary::models::inkling::seam::Bk;
use mary::models::inkling2_loop::attend::KvFormat;
use mary::models::inkling2_loop::schedule::CacheId;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession, Rows, TapPoints};
use mary::models::smolvla::graft::{GraftActionHead, GraftConfig, se3_matrix_to_xyz_rpy};
use mary::nn::weight_loader::{SingleFileLoader, WeightLoader};
use serde::Deserialize;
use triblespace::core::collection::CollectionHandle;
use triblespace::prelude::Id;

const LP_MAX: usize = 64;
const HIDDEN: usize = 2304;
const CHUNK: usize = 50;
const STRIDE: usize = 25;
const ADIM: usize = 9;
const MAGIC: &[u8; 8] = b"MFRK0001";

#[derive(Deserialize)]
struct EmotionClipJson {
    #[serde(default)]
    description: String,
    set_target_data: Vec<TargetFrame>,
}

#[derive(Deserialize)]
struct TargetFrame {
    head: [[f64; 4]; 4],
    antennas: [f64; 2],
    body_yaw: f64,
}

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

fn write_u32(w: &mut impl Write, v: u32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_f32_slice(w: &mut impl Write, xs: &[f32]) -> Result<()> {
    for &x in xs {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn parse_collection_handle(s: &str) -> Result<CollectionHandle> {
    let hex_str = s.strip_prefix("blake3:").unwrap_or(s);
    ensure!(hex_str.len() == 64, "collection handle must be 64 hex chars, got {}", hex_str.len());
    let mut raw = [0u8; 32];
    for i in 0..32 {
        raw[i] = u8::from_str_radix(&hex_str[i * 2..i * 2 + 2], 16)
            .with_context(|| format!("invalid hex byte at {i}"))?;
    }
    Ok(CollectionHandle::new(raw))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile_path = PathBuf::from(arg(&args, "--pile").context("--pile required")?);
    let col_str = arg(&args, "--collection")
        .unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let root_hex = arg(&args, "--root")
        .unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into());
    let emotions_dir = PathBuf::from(arg(&args, "--emotions-dir").context("--emotions-dir required")?);
    let smolvla_path = PathBuf::from(arg(&args, "--smolvla").context("--smolvla required")?);
    let out_path = PathBuf::from(arg(&args, "--out").context("--out required")?);

    // 1. Parse all 85 Pollen Reachy Mini emotion clips (pure Rust serde_json)
    let mut json_paths: Vec<PathBuf> = fs::read_dir(&emotions_dir)
        .with_context(|| format!("read {}", emotions_dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    json_paths.sort();
    ensure!(!json_paths.is_empty(), "no emotion json files in {}", emotions_dir.display());

    struct ClipData {
        name: String,
        prompt: String,
        is_held: bool,
        windows_a: Vec<[f32; CHUNK * ADIM]>,
        windows_s0: Vec<[f32; ADIM]>,
        windows_v0: Vec<[f32; ADIM]>,
    }

    let mut clips: Vec<ClipData> = Vec::with_capacity(json_paths.len());
    let mut total_windows = 0usize;
    let mut held_clips = 0usize;
    let mut held_windows = 0usize;

    for (ci, path) in json_paths.iter().enumerate() {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("clip")
            .to_string();
        let raw = fs::read_to_string(path)?;
        let parsed: EmotionClipJson = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", path.display()))?;
        let frames: Vec<[f32; ADIM]> = parsed
            .set_target_data
            .iter()
            .map(|f| {
                let hr = se3_matrix_to_xyz_rpy(&f.head);
                [
                    hr[0],
                    hr[1],
                    hr[2],
                    hr[3],
                    hr[4],
                    hr[5],
                    f.body_yaw as f32,
                    f.antennas[0] as f32,
                    f.antennas[1] as f32,
                ]
            })
            .collect();
        ensure!(frames.len() >= CHUNK, "clip {name} shorter than {CHUNK} frames");
        // Deterministic whole-clip 80/20 split (every 5th clip held out, zero leakage)
        let is_held = ci % 5 == 4;
        if is_held {
            held_clips += 1;
        }
        let mut windows_a = Vec::new();
        let mut windows_s0 = Vec::new();
        let mut windows_v0 = Vec::new();
        let mut start = 0usize;
        while start + CHUNK <= frames.len() {
            let mut a = [0.0f32; CHUNK * ADIM];
            for step in 0..CHUNK {
                a[step * ADIM..(step + 1) * ADIM].copy_from_slice(&frames[start + step]);
            }
            let s0 = frames[start];
            let mut v0 = [0.0f32; ADIM];
            if start > 0 {
                for d in 0..ADIM {
                    v0[d] = frames[start][d] - frames[start - 1][d];
                }
            }
            windows_a.push(a);
            windows_s0.push(s0);
            windows_v0.push(v0);
            start += STRIDE;
        }
        total_windows += windows_a.len();
        if is_held {
            held_windows += windows_a.len();
        }
        let prompt = format!(
            "Expressive Reachy Mini motion.\nEmotion: {name}\nDescription: {}",
            parsed.description.trim()
        );
        clips.push(ClipData {
            name,
            prompt,
            is_held,
            windows_a,
            windows_s0,
            windows_v0,
        });
    }
    println!(
        "Parsed {} clips ({} train, {} held) -> {} windows ({} train, {} held)",
        clips.len(),
        clips.len() - held_clips,
        held_clips,
        total_windows,
        total_windows - held_windows,
        held_windows
    );

    // 2. Open real Inkling 2 Mini and extract Pass-0, Pass-2, and Final tapped
    //    hidden states [Lp, 2304] for all 85 clips (ZERO sampling!).
    let t_open = Instant::now();
    let collection = parse_collection_handle(&col_str)?;
    let root = Id::from_hex(&root_hex).context("parse model root id")?;
    let model = Arc::new(MiniModel::open(&pile_path, collection, root)?);
    println!(
        "Inkling 2 Mini bound in {:.2}s (hidden={})",
        t_open.elapsed().as_secs_f64(),
        model.config().hidden_size
    );
    ensure!(model.config().hidden_size == HIDDEN, "unexpected hidden_size");

    let tap_points = TapPoints::after_visits(
        model.config(),
        &[
            CacheId { layer: 17, pass: 0 },
            CacheId { layer: 17, pass: 2 },
        ],
    )?;
    let mut session = MiniSession::with_global_kv_format(Arc::clone(&model), KvFormat::Nvfp4);
    let tok = model.tokenizer();

    let n_clips = clips.len();
    let mut valid_lens: Vec<u32> = Vec::with_capacity(n_clips);
    let mut feats_p0: Vec<f32> = vec![0.0; n_clips * LP_MAX * HIDDEN];
    let mut feats_p2: Vec<f32> = vec![0.0; n_clips * LP_MAX * HIDDEN];
    let mut feats_fin: Vec<f32> = vec![0.0; n_clips * LP_MAX * HIDDEN];

    let t_ext = Instant::now();
    let mut max_raw_toks = 0usize;
    for (ci, clip) in clips.iter().enumerate() {
        let enc = tok
            .encode(clip.prompt.as_str(), true)
            .map_err(|e| anyhow::anyhow!("tokenize {}: {e}", clip.name))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        max_raw_toks = max_raw_toks.max(ids.len());
        if ids.len() > LP_MAX {
            ids.truncate(LP_MAX);
        }
        let lp = ids.len();
        valid_lens.push(lp as u32);

        session.reset();
        let (_logits, taps) = session.append_tapped(&ids, Rows::Last, &tap_points, false)?;
        ensure!(taps.len() == 3, "expected 3 taps (p0, p2, final), got {}", taps.len());

        let dst_off = ci * LP_MAX * HIDDEN;
        for (ti, dst) in [&mut feats_p0, &mut feats_p2, &mut feats_fin].into_iter().enumerate() {
            let v: Vec<f32> = taps[ti].clone().into_data().convert::<f32>().to_vec().unwrap();
            ensure!(v.len() == lp * HIDDEN, "tap {ti} len mismatch");
            ensure!(v.iter().all(|x| x.is_finite()), "non-finite tap {ti} on clip {}", clip.name);
            dst[dst_off..dst_off + lp * HIDDEN].copy_from_slice(&v);
        }
        if ci == 0 || (ci + 1) % 20 == 0 || ci + 1 == n_clips {
            println!(
                "  extracted [{:>2}/{}] {:<16} lp={lp:2} ({:.2}s elapsed)",
                ci + 1,
                n_clips,
                clip.name,
                t_ext.elapsed().as_secs_f64()
            );
        }
    }
    println!(
        "Extracted all {} clips (max_raw_toks={max_raw_toks}, LP_MAX={LP_MAX}) in {:.2}s",
        n_clips,
        t_ext.elapsed().as_secs_f64()
    );

    // 3. Real GB10 CUDA latency benchmark of GraftActionHead<Bk> directly on
    //    real Inkling 2 Mini device-resident tapped features (zero host copy!).
    let dev = CudaDevice::default();
    let loader = WeightLoader::SingleFile(SingleFileLoader::new(&smolvla_path));
    let graft = GraftActionHead::<Bk>::load(&loader, GraftConfig::inkling2_mini(), &dev);
    let base_layers: Vec<_> = (0..graft.denoiser.n_layers())
        .map(|i| graft.denoiser.layer(i).clone())
        .collect();
    let projector = Tensor::<Bk, 2>::random(
        [graft.cfg.vlm.width, HIDDEN],
        Distribution::Normal(0.0, 0.02),
        &dev,
    );

    // Run one real Mini vision/text-length tap (Lp=48) and feed straight on-device into GraftActionHead
    session.reset();
    let probe_ids: Vec<u32> = tok
        .encode(clips[0].prompt.as_str(), true)
        .unwrap()
        .get_ids()
        .iter()
        .copied()
        .take(LP_MAX)
        .collect();
    let lp_probe = probe_ids.len();
    let (_, probe_taps) = session.append_tapped(&probe_ids, Rows::Last, &tap_points, false)?;
    let hidden_dev = probe_taps[1].clone().reshape([1, lp_probe, HIDDEN]); // Pass 2 on device!
    let state_dev = Tensor::<Bk, 3>::zeros([1, 1, graft.cfg.action_dim], &dev);
    let noise_dev = Tensor::<Bk, 3>::random(
        [1, graft.cfg.chunk_size, graft.cfg.action_dim],
        Distribution::Normal(0.0, 1.0),
        &dev,
    );

    // Warmup 2x, time 5x synchronized rollouts
    for _ in 0..2 {
        let out = graft.rollout_with_layers(
            &base_layers,
            &projector,
            hidden_dev.clone(),
            Some(state_dev.clone()),
            noise_dev.clone(),
            graft.cfg.num_steps,
            &dev,
        );
        let _ = out.sum().into_scalar();
    }
    let mut times_ms = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let out = graft.rollout_with_layers(
            &base_layers,
            &projector,
            hidden_dev.clone(),
            Some(state_dev.clone()),
            noise_dev.clone(),
            graft.cfg.num_steps,
            &dev,
        );
        let vals: Vec<f32> = out.into_data().convert::<f32>().to_vec().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        ensure!(vals.iter().all(|v| v.is_finite()), "non-finite rollout");
        times_ms.push(ms);
    }
    times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "GB10 CUDA GraftActionHead rollout (10 Euler steps, Lp={lp_probe}+1 state -> [1,50,32], real smolvla_base): median={:.2} ms (all: {:.2?})",
        times_ms[times_ms.len() / 2],
        times_ms
    );

    // 4. Write compact binary dataset+features cache
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut w = BufWriter::new(File::create(&out_path)?);
    w.write_all(MAGIC)?;
    write_u32(&mut w, n_clips as u32)?;
    write_u32(&mut w, total_windows as u32)?;
    write_u32(&mut w, LP_MAX as u32)?;
    write_u32(&mut w, HIDDEN as u32)?;
    write_u32(&mut w, CHUNK as u32)?;
    write_u32(&mut w, ADIM as u32)?;

    // Clip metadata: valid_len (u32), is_held (u32)
    for (ci, clip) in clips.iter().enumerate() {
        write_u32(&mut w, valid_lens[ci])?;
        write_u32(&mut w, u32::from(clip.is_held))?;
    }
    // Features: Pass 0, Pass 2, Final [n_clips * LP_MAX * HIDDEN] f32 each
    write_f32_slice(&mut w, &feats_p0)?;
    write_f32_slice(&mut w, &feats_p2)?;
    write_f32_slice(&mut w, &feats_fin)?;

    // Windows: clip_idx (u32), is_held (u32), s0 [9], v0 [9], actions [50*9]
    for (ci, clip) in clips.iter().enumerate() {
        for wi in 0..clip.windows_a.len() {
            write_u32(&mut w, ci as u32)?;
            write_u32(&mut w, u32::from(clip.is_held))?;
            write_f32_slice(&mut w, &clip.windows_s0[wi])?;
            write_f32_slice(&mut w, &clip.windows_v0[wi])?;
            write_f32_slice(&mut w, &clip.windows_a[wi])?;
        }
    }
    w.flush()?;
    let sz = fs::metadata(&out_path)?.len();
    println!(
        "MINI_FRANKEN_EXTRACT_OK out={} bytes={} ({:.2} MiB)",
        out_path.display(),
        sz,
        sz as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}
