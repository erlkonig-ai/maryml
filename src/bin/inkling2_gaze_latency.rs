//! Fixed-input latency only. No sampling, conversations, or gaze-accuracy claim.
//! `--preflight` validates every expected tensor without creating a CUDA device.
use anyhow::{Result, anyhow, ensure};
use burn::backend::cuda::CudaDevice as Dev;
use burn::tensor::{Tensor, TensorData, backend::Backend};
use image::{ImageEncoder, RgbImage, codecs::jpeg::JpegEncoder};
use mary::model_collection::parse_collection_handle;
use mary::models::inkling::seam::Bk;
use mary::models::inkling2_loop::pile::MiniRoot;
use mary::models::inkling2_loop::session::{MiniModel, MiniSession};
use mary::models::inkling2_loop::vision::VisionTower;
use mary::models::inkling2_loop::vision_input::{
    Geometry, ImageTokens, Pixels, Raster, preprocess,
};
use mary::models::inkling2_loop::{
    Inkling2LoopConfig,
    layout::{self, Precisions},
};
use std::{collections::BTreeMap, sync::Arc, time::Instant};
use triblespace::prelude::Id;

type Geo = (Tensor<Bk, 2>, Tensor<Bk, 3>, Tensor<Bk, 3>);
const LABEL: &str = "timing only, not gaze accuracy";
const REPS: usize = 5;
fn sync() {
    <Bk as Backend>::sync(&Dev::default()).expect("CUDA sync");
}
fn read(x: Tensor<Bk, 2>) -> Vec<f32> {
    x.into_data().convert::<f32>().to_vec().expect("f32")
}
fn finite(v: &[f32]) {
    assert!(
        !v.is_empty() && v.iter().all(|x| x.is_finite()),
        "non-finite/empty output"
    );
}
fn diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    finite(a);
    finite(b);
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max)
}
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    sync();
    let t = Instant::now();
    let x = f();
    sync();
    (x, ms(t))
}
fn emit(kind: &str, w: u32, h: u32, passes: usize, prior: usize, arm: &str, samples: &[f64]) {
    let mut v = samples.to_vec();
    v.sort_by(f64::total_cmp);
    let median = v[v.len() / 2];
    println!(
        "{}",
        serde_json::json!({"kind":kind,"width":w,"height":h,"passes":passes,"prior_tokens":prior,"arm":arm,"n":v.len(),"median_ms":median,"min_ms":v[0],"max_ms":v[v.len()-1],"budget_ms":100.,"fits_100ms":median<=100.,"margin_ms":100.-median,"samples_ms":samples,"label":LABEL})
    );
}
fn synthetic(w: u32, h: u32, flip: bool) -> RgbImage {
    RgbImage::from_fn(w, h, |x, y| {
        let bright = (x < w / 2) ^ flip;
        image::Rgb([
            if bright { 224 } else { 24 },
            (y % 181) as u8,
            ((x + y) % 113) as u8,
        ])
    })
}
fn prep(g: Geometry, rgb: &RgbImage) -> ImageTokens {
    preprocess(
        g,
        Raster {
            width: rgb.width() as usize,
            height: rgb.height() as usize,
            pixels: Pixels::Rgb8(rgb.as_raw()),
        },
    )
    .expect("preprocess")
}
fn crop(im: &RgbImage, w: u32, h: u32) -> RgbImage {
    image::imageops::crop_imm(im, (im.width() - w) / 2, (im.height() - h) / 2, w, h).to_image()
}
fn encoded(im: &RgbImage) -> Vec<u8> {
    let mut out = Vec::new();
    JpegEncoder::new_with_quality(&mut out, 90)
        .write_image(
            im.as_raw(),
            im.width(),
            im.height(),
            image::ExtendedColorType::Rgb8,
        )
        .unwrap();
    out
}
fn decode(jpeg: &[u8]) -> RgbImage {
    image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)
        .unwrap()
        .to_rgb8()
}
fn projected(tower: &VisionTower, image: &ImageTokens, cache: Option<&Geo>) -> Tensor<Bk, 2> {
    let seq = if let Some((p, c, s)) = cache {
        let x = tower.timing_patch(image, p.clone()).unwrap();
        tower.timing_layers(x, c, s)
    } else {
        tower.sequence(image, tower.dims().layers).unwrap()
    };
    tower.project(seq, image.tokens()).unwrap()
}
// Deliberately retain the current VisionTower::forward's host boundary, then
// the caller's H2D upload. No host matrix multiplication is introduced.
fn roundtrip(features: Tensor<Bk, 2>) -> (Tensor<Bk, 2>, Vec<f32>) {
    let shape = features.dims();
    let values = read(features);
    (
        Tensor::from_data(TensorData::new(values.clone(), shape), &Dev::default()),
        values,
    )
}
fn seed(model: &Arc<MiniModel>, prior: usize) -> Result<MiniSession> {
    let mut session = MiniSession::new(Arc::clone(model));
    // Fixed IDs, deliberately varied; chunking is only for the pre-existing context.
    let ids: Vec<u32> = (0..prior).map(|i| 42 + (i % 97) as u32).collect();
    for chunk in ids.chunks(64) {
        finite(&read(session.timing_append(chunk, None)?));
        session.timing_check_fault();
    }
    ensure!(session.position() == prior, "prior position");
    Ok(session)
}
struct Run {
    total: f64,
    vision: Vec<f32>,
    prefill: Vec<f32>,
    logits: Vec<f32>,
    decode: f64,
    crop: f64,
}
fn end_to_end(
    base: &MiniSession,
    tower: &VisionTower,
    g: Geometry,
    source: &RgbImage,
    jpeg: &[u8],
    w: u32,
    h: u32,
    from_jpeg: bool,
    cache: Option<&Geo>,
) -> Result<Run> {
    let mut session = base.fork()?;
    sync();
    let start = Instant::now();
    let t = Instant::now();
    let decoded = from_jpeg.then(|| decode(jpeg));
    let decode_ms = if from_jpeg { ms(t) } else { 0. };
    let source = decoded.as_ref().unwrap_or(source);
    let t = Instant::now();
    let cropped = (source.width() != w || source.height() != h).then(|| crop(source, w, h));
    let crop_ms = if cropped.is_some() { ms(t) } else { 0. };
    let image = prep(g, cropped.as_ref().unwrap_or(source));
    let features = projected(tower, &image, cache);
    let (device, vision) = roundtrip(features);
    let ids = vec![session.model().image_token_id(); image.tokens()];
    let prefill = session.timing_append(&ids, Some(device))?;
    let logits = session.timing_append(&[42], None)?;
    sync();
    let total = ms(start);
    // Checks and host logits transfer are OUTSIDE timing in both arms. Vision
    // readback is INSIDE. No added stage syncs in this end-to-end interval.
    let prefill = read(prefill);
    let logits = read(logits);
    finite(&vision);
    finite(&prefill);
    finite(&logits);
    session.timing_check_fault();
    Ok(Run {
        total,
        vision,
        prefill,
        logits,
        decode: decode_ms,
        crop: crop_ms,
    })
}
fn stages(
    base: &MiniSession,
    tower: &VisionTower,
    g: Geometry,
    jpeg: &[u8],
    w: u32,
    h: u32,
    cache: &Geo,
) -> Result<BTreeMap<&'static str, f64>> {
    let mut session = base.fork()?;
    let mut times = BTreeMap::new();
    sync();
    let start = Instant::now();
    let (im, t) = timed(|| decode(jpeg));
    times.insert("jpeg_decode_cpu", t);
    let (im, t) = timed(|| {
        if im.width() != w || im.height() != h {
            crop(&im, w, h)
        } else {
            im
        }
    });
    times.insert("crop_cpu", t);
    let (image, t) = timed(|| prep(g, &im));
    times.insert("vision_input_cpu", t);
    let (geometry, t) = timed(|| tower.timing_geometry(&image).unwrap());
    times.insert("posemb_rotary_cpu_and_h2d", t);
    let ((p, c, s), t) = timed(|| (cache.0.clone(), cache.1.clone(), cache.2.clone()));
    times.insert("cached_geometry_device_handles", t);
    drop((p, c, s));
    let (x, t) = timed(|| tower.timing_patch(&image, geometry.0).unwrap());
    times.insert("patch_h2d_embedding_prenorm", t);
    let (x, t) = timed(|| tower.timing_layers(x, &geometry.1, &geometry.2));
    times.insert("vit_23_layers_gpu", t);
    let (x, t) = timed(|| tower.project(x, image.tokens()).unwrap());
    times.insert("projector_gpu", t);
    let shape = x.dims();
    let (vision, t) = timed(|| read(x));
    times.insert("vision_host_readback", t);
    let (x, t) =
        timed(|| Tensor::from_data(TensorData::new(vision.clone(), shape), &Dev::default()));
    times.insert("vision_h2d_reupload", t);
    let ids = vec![session.model().image_token_id(); image.tokens()];
    let (prefill, t) = timed(|| session.timing_append(&ids, Some(x)).unwrap());
    times.insert("image_token_core_prefill", t);
    let (logits, t) = timed(|| session.timing_append(&[42], None).unwrap());
    times.insert("fixed_id_forward", t);
    sync();
    times.insert("synchronized_total", ms(start));
    finite(&vision);
    finite(&read(prefill));
    finite(&read(logits));
    session.timing_check_fault();
    Ok(times)
}
// Nsight capture ranges bracket exactly one synchronized core call. The
// CUDA driver is loaded only in this measurement mode, after ordinary warmup.
fn profiler(start: bool) {
    // CubeCL submits on a worker thread. The profiler API also needs that
    // primary CUDA context current on this calling thread.
    static CONTEXT: std::sync::OnceLock<Arc<cudarc::driver::CudaContext>> =
        std::sync::OnceLock::new();
    CONTEXT
        .get_or_init(|| cudarc::driver::CudaContext::new(0).expect("retain primary context"))
        .bind_to_thread()
        .expect("bind profiler context");
    if start {
        cudarc::driver::profiler_start().expect("profiler start");
    } else {
        cudarc::driver::profiler_stop().expect("profiler stop");
    }
}

fn profile_core(
    base: &MiniSession,
    tower: &VisionTower,
    g: Geometry,
    passes: usize,
    prior: usize,
) -> Result<()> {
    let image = prep(g, &synthetic(320, 200, false));
    let (features, _) = roundtrip(projected(tower, &image, None));
    let ids = vec![base.model().image_token_id(); image.tokens()];
    for rep in 0..3 {
        let mut session = base.fork()?;
        sync();
        if rep == 2 {
            println!(
                "CAPTURE p={passes} prior={prior} image_prefill rows={}",
                ids.len()
            );
            profiler(true);
        }
        let logits = session.timing_append(&ids, Some(features.clone()))?;
        sync();
        if rep == 2 {
            profiler(false);
        }
        finite(&read(logits));
        sync();
        if rep == 2 {
            println!("CAPTURE p={passes} prior={prior} fixed_token rows=1");
            profiler(true);
        }
        let logits = session.timing_append(&[42], None)?;
        sync();
        if rep == 2 {
            profiler(false);
        }
        finite(&read(logits));
        session.timing_check_fault();
    }
    Ok(())
}
fn preflight(root: &MiniRoot) -> Result<Inkling2LoopConfig> {
    let cfg = Inkling2LoopConfig::from_json(&root.config()?.to_string()).map_err(|e| anyhow!(e))?;
    let precisions = Precisions::from_hf_quant_config(&root.document("hf_quant_config.json")?)
        .map_err(|e| anyhow!(e))?;
    let expected = layout::expected(&cfg, &precisions).map_err(|e| anyhow!(e))?;
    let mut n = 0;
    for (slot, e) in expected {
        // Drafter is deliberately not needed for timing. Still validate every
        // expected available tensor, including all vision weights, through root.
        let name = slot.tensor_name();
        let (dtype, shape, bytes) = root.tensor(&name).map_err(|e| anyhow!(e))?;
        ensure!(dtype == e.dtype, "{name}: dtype");
        if let Some(want) = e.shape {
            ensure!(shape == want, "{name}: shape {shape:?} != {want:?}");
        }
        ensure!(!bytes.is_empty(), "{name}: empty");
        if matches!(slot, layout::Slot::Vision(_)) {
            n += 1;
        }
    }
    ensure!(n > 0, "no vision tensors checked");
    println!(
        "PREFLIGHT_OK root={:X} collection={:?} vision_named_tensors={} layers={} passes={} read_only=true zero_cuda=true",
        root.root(),
        root.collection(),
        n,
        cfg.vision_config.num_hidden_layers,
        cfg.text_config.loop_config.num_passes
    );
    Ok(cfg)
}
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(
        args.len() >= 4
            && args[4..].iter().all(|s| matches!(
                s.as_str(),
                "--preflight" | "--two-passes" | "--core-profile" | "--core-bench"
            )),
        "usage: inkling2_gaze_latency PILE COLLECTION ROOT [--preflight] [--two-passes] [--core-profile | --core-bench]"
    );
    ensure!(
        std::env::var_os("MINI_PROFILE").is_none(),
        "MINI_PROFILE must be unset"
    );
    let root = MiniRoot::open(
        args[1].as_ref(),
        parse_collection_handle(&args[2])?,
        Id::from_hex(&args[3]).ok_or_else(|| anyhow!("root hex"))?,
    )?;
    let cfg = preflight(&root)?;
    if args.iter().any(|s| s == "--preflight") {
        return Ok(());
    }
    println!(
        "FRAMING {LABEL}; Stars GB10; weights bound outside timing; cold=first call of each cell, shared JIT/pool may already be warm; warm=next five; prior=1000 fixed IDs prepared outside timing in 64-token chunks; image rows in one call; final fixed ID=42; no sampled IDs; no gaze localization. End-to-end has outer sync only plus inherent vision host readback; logits read/check outside timer. RGB starts at full decoded source (crop included); JPEG starts at encoded source (1280x720 for crop). CPU JPEG encoder outside timing. Geometry cached arm caches only per-resolution position/rotary; no content cached."
    );
    let g = Geometry::of(&cfg.vision_config).map_err(|e| anyhow!(e))?;
    let t = Instant::now();
    let mut model = MiniModel::from_root(root)?;
    let tower = model.timing_vision()?;
    sync();
    println!("BIND_MS {:.6}", ms(t));
    let mut previous: BTreeMap<(u32, u32, usize), Vec<f32>> = BTreeMap::new();
    // A bounded extension of the original matrix, using identical timers.
    let two_passes = args[4..].iter().any(|s| s == "--two-passes");
    let depths: &[usize] = if two_passes { &[2] } else { &[1, 3] };
    let sizes: &[(u32, u32)] = if two_passes {
        &[(320, 200)]
    } else {
        &[(320, 200), (448, 252), (640, 360), (1280, 720)]
    };
    for &passes in depths {
        model.timing_passes(passes);
        let shared = Arc::new(model);
        for prior in [0, 1000] {
            let base = seed(&shared, prior)?;
            if args.iter().any(|s| s == "--core-profile") {
                profile_core(&base, &tower, g, passes, prior)?;
                continue;
            }
            for &(w, h) in sizes {
                if args.iter().any(|s| s == "--core-bench") && w != 320 {
                    continue;
                }
                let source = if w == 448 {
                    synthetic(1280, 720, false)
                } else {
                    synthetic(w, h, false)
                };
                let jpeg = encoded(&source);
                let rgb = if w == 448 {
                    crop(&source, w, h)
                } else {
                    source.clone()
                };
                let image = prep(g, &rgb);
                println!(
                    "GEOMETRY {}",
                    serde_json::json!({"input":[w,h],"source":[source.width(),source.height()],"processed":[image.grid.1*g.tile(),image.grid.0*g.tile()],"native_patches":image.tokens()*g.merge*g.merge,"N_img_tok":image.tokens(),"passes":passes,"prior":prior,"label":LABEL})
                );
                // Run baseline first: its first call precedes geometry-cache construction.
                let mut first_rgb = None;
                for from_jpeg in [false, true] {
                    let arm = if from_jpeg {
                        "jpeg_baseline"
                    } else {
                        "rgb_baseline"
                    };
                    let mut values = Vec::new();
                    let mut decodes = Vec::new();
                    let mut crops = Vec::new();
                    for rep in 0..=REPS {
                        let run =
                            end_to_end(&base, &tower, g, &source, &jpeg, w, h, from_jpeg, None)?;
                        if rep == 0 {
                            emit("cold_first_call", w, h, passes, prior, arm, &[run.total]);
                        } else {
                            values.push(run.total);
                            decodes.push(run.decode);
                            crops.push(run.crop);
                        }
                        if !from_jpeg && rep == 0 {
                            first_rgb = Some(run);
                        }
                    }
                    emit("warm_e2e", w, h, passes, prior, arm, &values);
                    emit("warm_decode_inside_e2e", w, h, passes, prior, arm, &decodes);
                    emit("warm_crop_inside_e2e", w, h, passes, prior, arm, &crops);
                }
                let cache = tower.timing_geometry(&image).map_err(|e| anyhow!(e))?;
                sync();
                // Same shape and content: validate cached factoring against ordinary sequence.
                let baseline = first_rgb.unwrap();
                let cached =
                    end_to_end(&base, &tower, g, &source, &jpeg, w, h, false, Some(&cache))?;
                let vd = diff(&baseline.vision, &cached.vision);
                let ld = diff(&baseline.logits, &cached.logits);
                ensure!(
                    vd == 0. && ld == 0.,
                    "cached factoring changed results: vision={vd} logits={ld}"
                );
                println!(
                    "CACHE_PARITY {w}x{h} p={passes} prior={prior} vision_max_abs={vd} logits_max_abs={ld} {LABEL}"
                );
                for from_jpeg in [false, true] {
                    let mut values = Vec::new();
                    for _ in 0..REPS {
                        values.push(
                            end_to_end(
                                &base,
                                &tower,
                                g,
                                &source,
                                &jpeg,
                                w,
                                h,
                                from_jpeg,
                                Some(&cache),
                            )?
                            .total,
                        );
                    }
                    emit(
                        "warm_e2e",
                        w,
                        h,
                        passes,
                        prior,
                        if from_jpeg {
                            "jpeg_cached_geometry"
                        } else {
                            "rgb_cached_geometry"
                        },
                        &values,
                    );
                }
                let mut measurements: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
                for _ in 0..REPS {
                    for (name, t) in stages(&base, &tower, g, &jpeg, w, h, &cache)? {
                        measurements.entry(name).or_default().push(t);
                    }
                }
                for (name, ts) in measurements {
                    emit("warm_sync_stage", w, h, passes, prior, name, &ts);
                }
                let other = if w == 448 {
                    synthetic(1280, 720, true)
                } else {
                    synthetic(w, h, true)
                };
                let alt = end_to_end(
                    &base,
                    &tower,
                    g,
                    &other,
                    &encoded(&other),
                    w,
                    h,
                    false,
                    None,
                )?;
                let vd = diff(&baseline.vision, &alt.vision);
                let ld = diff(&baseline.logits, &alt.logits);
                let pd = diff(&baseline.prefill, &alt.prefill);
                ensure!(vd > 0. && ld > 0. && pd > 0., "image non-vacuity");
                println!(
                    "CONTROL_IMAGES {w}x{h} p={passes} prior={prior} vision_max_abs={vd} prefill_logits_max_abs={pd} fixed_logits_max_abs={ld} finite=true {LABEL}"
                );
                let key = (w, h, prior);
                if passes == 1 {
                    previous.insert(key, baseline.logits);
                } else if let Some(previous) = previous.get(&key) {
                    let d = diff(previous, &baseline.logits);
                    ensure!(d > 0., "depth non-vacuity");
                    println!(
                        "CONTROL_DEPTH {w}x{h} prior={prior} fixed_logits_max_abs={d} finite=true {LABEL}"
                    );
                }
            }
        }
        model = Arc::try_unwrap(shared).ok().expect("all sessions released");
    }
    println!("MEASUREMENT_COMPLETE zero_sampling=true all_outputs_finite=true {LABEL}");
    Ok(())
}
