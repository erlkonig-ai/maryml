//! Goal `1807582a` + Goal `c4460642`: Sentence-Disjoint Vocal Register Corpus Synthesizer.
//!
//! Uses native resident Breeze-TTS-2 (`nvfp4 w4a4`) from the exact historical `neutral-float.wav`
//! reference (`live-reference-20261006`) to render `20` ordinary English sentences (`12` Train +
//! `8` completely unseen Test sentences, zero overlap with `ref_voice_v2.txt`) across `4` registers:
//!   0: `everyday`       — "Clear, conversational and professional." (cfg=2.0)
//!   1: `intimate_hush`  — "Soft, hushed, breathy and intimate."     (cfg=2.0, matched CFG!)
//!   2: `undirected_hush`— no direction / clear_direction=true       (cfg=1.0, zero-shot transfer!)
//!   3: `warm_playful`   — "Warm, cheerful and playful."             (cfg=2.0, non-hushed control!)

#![recursion_limit = "256"]

use anybytes::Bytes;
use anyhow::{Context, Result, ensure};
use mary::{
    models::{
        breeze::{
            generator::GenerationOptions,
            resident::{BreezeResident, BreezeVoiceConfig},
        },
        inkling::dmel::resample,
    },
    nn::nvfp4_gemm::PromptLane,
    speech_options::SpeechOptions,
};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

const IN_RATE: usize = 24_000;
const OUT_RATE: usize = 16_000;

struct Sent {
    id: &'static str,
    split: &'static str,
    text: &'static str,
}

// 20 everyday sentences completely disjoint from `ref_voice_v2.txt` (12 train, 8 unseen test).
const SENTENCES: &[Sent] = &[
    // --- 12 train sentences ---
    Sent { id: "r01", split: "train", text: "The morning train arrived right on schedule at platform four." },
    Sent { id: "r02", split: "train", text: "I left the spare keys on the wooden shelf beside the door." },
    Sent { id: "r03", split: "train", text: "We should check the tire pressure before driving out to the coast." },
    Sent { id: "r04", split: "train", text: "The library closes early on Wednesdays during the winter season." },
    Sent { id: "r05", split: "train", text: "Can you pass me the blue folder from the top of the filing cabinet?" },
    Sent { id: "r06", split: "train", text: "The sourdough loaf needs another twenty minutes in the oven." },
    Sent { id: "r07", split: "train", text: "All three sensors reported steady temperatures throughout the night." },
    Sent { id: "r08", split: "train", text: "The local bakery starts selling warm pretzels around seven o'clock." },
    Sent { id: "r09", split: "train", text: "Please remember to water the rosemary plant on the sunny balcony." },
    Sent { id: "r10", split: "train", text: "The acoustic guitar sounds much brighter with a fresh set of strings." },
    Sent { id: "r11", split: "train", text: "We finished reviewing the quarterly budget before the lunch break." },
    Sent { id: "r12", split: "train", text: "The harbor ferry runs every half hour until late in the evening." },
    // --- 8 completely unseen test sentences ---
    Sent { id: "r13", split: "test",  text: "The bicycle lamp needs a quick recharge before tonight's ride home." },
    Sent { id: "r14", split: "test",  text: "Someone stacked all the ceramic mugs neatly next to the espresso machine." },
    Sent { id: "r15", split: "test",  text: "A light breeze came through the courtyard after the afternoon shower." },
    Sent { id: "r16", split: "test",  text: "The printer finished the small test coupon in under twenty minutes." },
    Sent { id: "r17", split: "test",  text: "Let's compare the two measurements side by side before changing the code." },
    Sent { id: "r18", split: "test",  text: "The tabby cat curled up on the grey cushion near the window." },
    Sent { id: "r19", split: "test",  text: "We booked two seats near the middle aisle for Saturday evening." },
    Sent { id: "r20", split: "test",  text: "Fresh coriander and toasted cumin make the lentil soup smell wonderful." },
];

fn write_wav_pcm16_mono(path: &Path, pcm: &[f32], sample_rate: u32) -> Result<()> {
    let data_bytes = (pcm.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, out)?;
    Ok(())
}

fn arg(args: &[String], k: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").unwrap_or_else(|| "/home/liora/.local/share/triblespace/custody/self.pile".into()));
    let collection = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let reference = PathBuf::from(arg(&args, "--reference").unwrap_or_else(|| "/home/liora/models/breeze-tts2/live-reference-20261006/neutral-float.wav".into()));
    let reference_text = PathBuf::from(arg(&args, "--reference-text").unwrap_or_else(|| "/home/liora/models/breeze-tts2/live-reference-20261006/ref_voice_v2.txt".into()));
    let out_dir = PathBuf::from(arg(&args, "--out-dir").context("pass --out-dir")?);
    let ref_cache = arg(&args, "--ref-cache").map(PathBuf::from);

    fs::create_dir_all(out_dir.join("wav16k"))?;
    let ref_wav = Bytes::from_source(fs::read(&reference)?);
    let ref_txt = fs::read_to_string(&reference_text)?.trim().to_owned();
    ensure!(!ref_txt.is_empty(), "empty reference text");

    let t0 = Instant::now();
    let store = mary::persist::read_model_pile_snapshot_read_only(&pile)?;
    let col = mary::model_collection::open_model_collection(
        &store,
        mary::model_collection::parse_collection_handle(&collection)?,
    )?;
    let models = mary::model_collection::snapshot_model_collection_for(&store, col)?;
    let cfg = BreezeVoiceConfig {
        quantization: "nvfp4".into(),
        lane: PromptLane::parse("w4a4")?,
        reference_wav: ref_wav,
        reference_text: ref_txt,
        reference_cache: ref_cache,
        direction: Some("Clear, conversational and professional.".into()),
        options: GenerationOptions {
            max_frames: 160,
            max_context: 1024,
            seed: 20261216,
            temperature: 0.75,
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.08,
            do_sample: true,
            cfg_scale: 2.0,
        },
    };
    let mut breeze = BreezeResident::load(&models, cfg)?;
    drop(models);
    drop(store);
    println!("BREEZE_LOADED s={:.1} dev_mib={:.1}", t0.elapsed().as_secs_f64(), breeze.load_report().device_weight_bytes as f64 / (1024.0 * 1024.0));
    let _ = std::io::stdout().flush();

    let registers: [(&str, Option<&str>, bool, f32); 4] = [
        ("everyday", Some("Clear, conversational and professional."), false, 2.0),
        ("intimate_hush", Some("Soft, hushed, breathy and intimate."), false, 2.0),
        ("undirected_hush", None, true, 1.0),
        ("warm_playful", Some("Warm, cheerful and playful."), false, 2.0),
    ];

    let mut manifest = fs::File::create(out_dir.join("manifest.tsv"))?;
    writeln!(manifest, "clip_id\tsent_id\tsplit\tregister\tcfg\twav_rel\tdur_s")?;

    let mut total = 0usize;
    for s in SENTENCES {
        for &(reg, dir, clear_dir, cfg_s) in &registers {
            let clip_id = format!("{}_{}", s.id, reg);
            let wav_rel = format!("wav16k/{clip_id}.wav");
            let wav_path = out_dir.join(&wav_rel);
            let mut pcm24 = Vec::new();
            let opts = SpeechOptions {
                direction: dir.map(str::to_owned),
                clear_direction: clear_dir,
                cfg_scale: Some(cfg_s),
            };
            breeze.synthesize_stream_with_options(s.text, &opts, |chunk: Vec<f32>| {
                pcm24.extend_from_slice(&chunk);
                Ok(())
            })?;
            let pcm16 = resample(pcm24, IN_RATE)?;
            let dur_s = pcm16.len() as f32 / OUT_RATE as f32;
            write_wav_pcm16_mono(&wav_path, &pcm16, OUT_RATE as u32)?;
            writeln!(manifest, "{clip_id}\t{}\t{}\t{reg}\t{cfg_s:.1}\t{wav_rel}\t{dur_s:.3}", s.id, s.split)?;
            total += 1;
        }
        println!("  synthesized {} ({}/80) elapsed_s={:.1}", s.id, total, t0.elapsed().as_secs_f64());
        let _ = std::io::stdout().flush();
    }
    println!("VOCAL_REGISTER_SYNTH_OK clips={total} total_s={:.1}", t0.elapsed().as_secs_f64());
    Ok(())
}
