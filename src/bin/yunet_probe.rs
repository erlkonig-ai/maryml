use anyhow::{Context, ensure};
use burn::prelude::*;
use clap::Parser;
use mary::models::yunet::{self, Face, YuNet};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};
type B = burn::backend::Cuda<f32, i32>;
#[derive(Parser)]
struct Args {
    #[arg(long)]
    pile: PathBuf,
    /// A JPEG path or http(s) Soma /camera/stream (not a motor endpoint).
    #[arg(long)]
    input: String,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    horizontal_fov: f32,
    #[arg(long, default_value_t = 0.6)]
    threshold: f32,
    #[arg(long, default_value_t = 0.3)]
    nms: f32,
    /// Warm iterations for each timing bracket, after 10 warmup frames.
    #[arg(long, default_value_t = 100)]
    iterations: usize,
    /// Prepare a resized JPEG outside timing, then benchmark its bytes.
    #[arg(long)]
    width: Option<u32>,
    #[arg(long, requires = "width")]
    height: Option<u32>,
}
fn sync(device: &burn::backend::cuda::CudaDevice) -> anyhow::Result<()> {
    B::sync(device).map_err(|e| anyhow::anyhow!("CUDA sync: {e:?}"))
}
fn host_faces(t: Tensor<B, 2>, a: &Args) -> anyhow::Result<Vec<Face>> {
    let data = t.into_data();
    let rows = data.as_slice::<f32>()?;
    Ok(yunet::suppress(rows, a.threshold, a.nms, 5000))
}
fn main() -> anyhow::Result<()> {
    let a = Args::parse();
    ensure!(
        a.horizontal_fov > 0.0 && a.horizontal_fov < 180.0,
        "FOV must be in (0,180)"
    );
    ensure!(a.iterations >= 100, "at least 100 timed frames required");
    ensure!(
        (0.0..=1.0).contains(&a.threshold) && (0.0..=1.0).contains(&a.nms),
        "thresholds must be in [0,1]"
    );
    let mut jpeg = if a.input.starts_with("http://") || a.input.starts_with("https://") {
        ensure!(
            a.input.ends_with("/camera/stream"),
            "URL must name Soma /camera/stream"
        );
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()?;
        let response = client.get(&a.input).send()?.error_for_status()?;
        let epoch = response
            .headers()
            .get(soma_client::camera::EPOCH_HEADER)
            .context("missing camera epoch")?
            .to_str()?
            .parse()?;
        let (record, continuity) =
            soma_client::camera::CameraDecoder::expecting_epoch(response, epoch)
                .next_record()?
                .context("empty camera stream")?;
        eprintln!(
            "capture epoch={} seq={} unix_ns={} mono_ns={} skipped={}",
            record.header.epoch,
            record.header.seq,
            record.header.capture_unix_ns,
            record.header.capture_mono_ns,
            continuity.skipped
        );
        record.jpeg
    } else {
        std::fs::read(&a.input)?
    };
    if let Some(w) = a.width {
        let h = a.height.context("--width requires --height")?;
        ensure!(w > 0 && h > 0, "empty image");
        let image = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg)?
            .resize_exact(w, h, image::imageops::FilterType::Triangle)
            .to_rgb8();
        jpeg.clear();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 95).encode_image(&image)?;
    }
    let image = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg)?.to_rgb8();
    let (width, height) = image.dimensions();
    ensure!(width > 0 && height > 0, "empty image");
    let device = Default::default();
    let model = YuNet::<B>::from_pile(
        &a.pile,
        mary::selection::ModelSelector::Source {
            source: yunet::SOURCE,
            quantization: "native",
        },
        &device,
    )?;
    let input = yunet::input::<B>(&image, &device);
    for _ in 0..10 {
        let _ = host_faces(yunet::decode(model.forward(input.clone())), &a)?;
    }
    sync(&device)?;
    let mut device_ms = Vec::new();
    let mut e2e_ms = Vec::new();
    for _ in 0..a.iterations {
        sync(&device)?;
        #[cfg(feature = "yunet-profile")]
        let range = nvtx::Range::new(nvtx::Str::from_str_lossy("yunet_device_frame"));
        let start = Instant::now();
        let decoded = yunet::decode(model.forward(input.clone()));
        sync(&device)?;
        device_ms.push(start.elapsed().as_secs_f64() * 1000.0);
        #[cfg(feature = "yunet-profile")]
        drop(range);
        std::hint::black_box(decoded);
    }
    let mut faces = Vec::new();
    for _ in 0..a.iterations {
        let start = Instant::now();
        let rgb = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg)?.to_rgb8();
        faces = host_faces(
            yunet::decode(model.forward(yunet::input::<B>(&rgb, &device))),
            &a,
        )?;
        e2e_ms.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    for face in &faces {
        println!(
            "{}",
            serde_json::json!({"face":face,"bearing_degrees":face.bearing_degrees(width,a.horizontal_fov)})
        );
    }
    println!(
        "{}",
        serde_json::json!({"width":width,"height":height,"padded_width":width.div_ceil(32)*32,"padded_height":height.div_ceil(32)*32,"frames_per_arm":a.iterations,"device_resident_forward_decode_ms":stats(device_ms),"jpeg_to_faces_ms":stats(e2e_ms),"faces":faces.len(),"host":std::env::var("HOSTNAME").unwrap_or_default()})
    );
    let mut overlay = image;
    for face in &faces {
        let [x, y, w, h] = face.bbox;
        let x0 = (x.round() as i64).clamp(0, width as i64 - 1) as u32;
        let y0 = (y.round() as i64).clamp(0, height as i64 - 1) as u32;
        let x1 = ((x + w).round() as i64).clamp(0, width as i64 - 1) as u32;
        let y1 = ((y + h).round() as i64).clamp(0, height as i64 - 1) as u32;
        for xx in x0..=x1 {
            for yy in [y0, y1] {
                overlay.put_pixel(xx, yy, image::Rgb([0, 255, 255]));
            }
        }
        for yy in y0..=y1 {
            for xx in [x0, x1] {
                overlay.put_pixel(xx, yy, image::Rgb([0, 255, 255]));
            }
        }
        for [x, y] in face.landmarks {
            for dx in -2..=2 {
                for dy in -2..=2 {
                    let xx = x.round() as i64 + dx;
                    let yy = y.round() as i64 + dy;
                    if xx >= 0 && yy >= 0 && xx < width as i64 && yy < height as i64 {
                        overlay.put_pixel(xx as u32, yy as u32, image::Rgb([255, 0, 0]));
                    }
                }
            }
        }
    }
    overlay.save(a.output)?;
    Ok(())
}
fn stats(mut xs: Vec<f64>) -> serde_json::Value {
    xs.sort_by(f64::total_cmp);
    let n = xs.len();
    serde_json::json!({"median":(xs[(n-1)/2]+xs[n/2])*0.5,"p95":xs[(95*n).div_ceil(100)-1]})
}
