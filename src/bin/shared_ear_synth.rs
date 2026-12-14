//! Stage 0/1 speech-corpus synthesizer for the Shared-Ear Frankenmodel study:
//! uses native resident Breeze-TTS-2 on CUDA to generate controlled prosody
//! minimal pairs (Question vs Statement with identical words, and Calm/Warm vs
//! Urgent/Tense with character-identical text), resamples cleanly
//! 24 kHz -> 16 kHz, writes 16 kHz mono PCM16 WAVs + `manifest.tsv`, and
//! immediately verifies acoustic F0 pitch-contour and RMS separation via DSP.
#![recursion_limit = "256"]

use anybytes::Bytes;
use anyhow::{Context, Result, ensure};
use clap::Parser;
use mary::{
    models::{
        breeze::{
            generator::GenerationOptions,
            resident::{BreezeResident, BreezeVoiceConfig},
        },
        f5::wav::write_pcm16_mono,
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

const OUT_RATE: usize = 16_000;
const IN_RATE: usize = 24_000;

#[derive(Parser)]
#[command(about = "Synthesize controlled prosody minimal-pair 16 kHz WAVs via BreezeResident")]
struct Args {
    #[arg(long)]
    pile: PathBuf,
    #[arg(long)]
    collection: String,
    #[arg(long, default_value = "nvfp4")]
    quantization: String,
    #[arg(long, default_value = "w4a4")]
    lane: String,
    #[arg(long)]
    reference: PathBuf,
    #[arg(long)]
    reference_text: PathBuf,
    #[arg(long)]
    ref_cache: Option<PathBuf>,
    #[arg(long)]
    out_dir: PathBuf,
    #[arg(long, default_value_t = 2.0)]
    cfg_scale: f32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    smoke: bool,
}

#[derive(Clone, Copy)]
struct SentenceSpec {
    id: &'static str,
    task: &'static str,   // "qs" or "cu"
    split: &'static str,  // "train" or "test"
    topic: &'static str,
    base: &'static str,   // punctuation-free sentence body
}

// 48 natural declarative-word-order sentences across 6 topics (30 train / 18 test).
// Every sentence works naturally as either a flat statement (".") or a rising
// echo/declarative question ("?").
const QS_SENTENCES: &[SentenceSpec] = &[
    // --- systems (5 train, 3 test) ---
    SentenceSpec { id: "qs01", task: "qs", split: "train", topic: "systems", base: "You finished the build" },
    SentenceSpec { id: "qs02", task: "qs", split: "train", topic: "systems", base: "The server is back online" },
    SentenceSpec { id: "qs03", task: "qs", split: "train", topic: "systems", base: "We should ship it tonight" },
    SentenceSpec { id: "qs04", task: "qs", split: "train", topic: "systems", base: "The backup already completed" },
    SentenceSpec { id: "qs05", task: "qs", split: "train", topic: "systems", base: "They merged the branch" },
    SentenceSpec { id: "qs06", task: "qs", split: "test",  topic: "systems", base: "The tests all passed" },
    SentenceSpec { id: "qs07", task: "qs", split: "test",  topic: "systems", base: "You restarted the daemon" },
    SentenceSpec { id: "qs08", task: "qs", split: "test",  topic: "systems", base: "The cache is still warm" },
    // --- kitchen (5 train, 3 test) ---
    SentenceSpec { id: "qs09", task: "qs", split: "train", topic: "kitchen", base: "The soup needs more salt" },
    SentenceSpec { id: "qs10", task: "qs", split: "train", topic: "kitchen", base: "You turned off the oven" },
    SentenceSpec { id: "qs11", task: "qs", split: "train", topic: "kitchen", base: "The coffee is still hot" },
    SentenceSpec { id: "qs12", task: "qs", split: "train", topic: "kitchen", base: "We have enough lemons" },
    SentenceSpec { id: "qs13", task: "qs", split: "train", topic: "kitchen", base: "The bread finished rising" },
    SentenceSpec { id: "qs14", task: "qs", split: "test",  topic: "kitchen", base: "You washed the fresh basil" },
    SentenceSpec { id: "qs15", task: "qs", split: "test",  topic: "kitchen", base: "The kettle already boiled" },
    SentenceSpec { id: "qs16", task: "qs", split: "test",  topic: "kitchen", base: "Dinner is almost ready" },
    // --- weather (5 train, 3 test) ---
    SentenceSpec { id: "qs17", task: "qs", split: "train", topic: "weather", base: "You brought the umbrella" },
    SentenceSpec { id: "qs18", task: "qs", split: "train", topic: "weather", base: "It stopped raining outside" },
    SentenceSpec { id: "qs19", task: "qs", split: "train", topic: "weather", base: "The wind is picking up" },
    SentenceSpec { id: "qs20", task: "qs", split: "train", topic: "weather", base: "The fog cleared by noon" },
    SentenceSpec { id: "qs21", task: "qs", split: "train", topic: "weather", base: "It gets cold after sunset" },
    SentenceSpec { id: "qs22", task: "qs", split: "test",  topic: "weather", base: "The snow is already melting" },
    SentenceSpec { id: "qs23", task: "qs", split: "test",  topic: "weather", base: "You left the window open" },
    SentenceSpec { id: "qs24", task: "qs", split: "test",  topic: "weather", base: "The sky looks clear tonight" },
    // --- travel (5 train, 3 test) ---
    SentenceSpec { id: "qs25", task: "qs", split: "train", topic: "travel",  base: "The train leaves at nine" },
    SentenceSpec { id: "qs26", task: "qs", split: "train", topic: "travel",  base: "You packed the charger" },
    SentenceSpec { id: "qs27", task: "qs", split: "train", topic: "travel",  base: "They moved the meeting to Friday" },
    SentenceSpec { id: "qs28", task: "qs", split: "train", topic: "travel",  base: "The ferry runs on Sunday" },
    SentenceSpec { id: "qs29", task: "qs", split: "train", topic: "travel",  base: "We booked the quiet car" },
    SentenceSpec { id: "qs30", task: "qs", split: "test",  topic: "travel",  base: "You confirmed the hotel room" },
    SentenceSpec { id: "qs31", task: "qs", split: "test",  topic: "travel",  base: "The road is open again" },
    SentenceSpec { id: "qs32", task: "qs", split: "test",  topic: "travel",  base: "She caught the early bus" },
    // --- arts (5 train, 3 test) ---
    SentenceSpec { id: "qs33", task: "qs", split: "train", topic: "arts",    base: "She already read the report" },
    SentenceSpec { id: "qs34", task: "qs", split: "train", topic: "arts",    base: "You tuned the wooden guitar" },
    SentenceSpec { id: "qs35", task: "qs", split: "train", topic: "arts",    base: "He finished the third chapter" },
    SentenceSpec { id: "qs36", task: "qs", split: "train", topic: "arts",    base: "They liked the new poster" },
    SentenceSpec { id: "qs37", task: "qs", split: "train", topic: "arts",    base: "The choir rehearsed on Tuesday" },
    SentenceSpec { id: "qs38", task: "qs", split: "test",  topic: "arts",    base: "You heard the piano piece" },
    SentenceSpec { id: "qs39", task: "qs", split: "test",  topic: "arts",    base: "The gallery stays open late" },
    SentenceSpec { id: "qs40", task: "qs", split: "test",  topic: "arts",    base: "She kept the original sketch" },
    // --- home (5 train, 3 test) ---
    SentenceSpec { id: "qs41", task: "qs", split: "train", topic: "home",    base: "He left the keys on the desk" },
    SentenceSpec { id: "qs42", task: "qs", split: "train", topic: "home",    base: "The cat is sleeping upstairs" },
    SentenceSpec { id: "qs43", task: "qs", split: "train", topic: "home",    base: "You watered the balcony plants" },
    SentenceSpec { id: "qs44", task: "qs", split: "train", topic: "home",    base: "The lamp bulb burned out" },
    SentenceSpec { id: "qs45", task: "qs", split: "train", topic: "home",    base: "The package arrived this morning" },
    SentenceSpec { id: "qs46", task: "qs", split: "test",  topic: "home",    base: "You locked the front door" },
    SentenceSpec { id: "qs47", task: "qs", split: "test",  topic: "home",    base: "The printer is out of paper" },
    SentenceSpec { id: "qs48", task: "qs", split: "test",  topic: "home",    base: "The heater came back on" },
];

// 30 character-identical sentences for Calm/Warm (0) vs Urgent/Tense (1).
// Identical text AND punctuation (".") in both deliveries -> zero text signal!
const CU_SENTENCES: &[SentenceSpec] = &[
    // --- systems (3 train, 2 test) ---
    SentenceSpec { id: "cu01", task: "cu", split: "train", topic: "systems", base: "The disk is almost full" },
    SentenceSpec { id: "cu02", task: "cu", split: "train", topic: "systems", base: "Look at the monitor right now" },
    SentenceSpec { id: "cu03", task: "cu", split: "train", topic: "systems", base: "The memory usage is climbing" },
    SentenceSpec { id: "cu04", task: "cu", split: "test",  topic: "systems", base: "The process stopped responding" },
    SentenceSpec { id: "cu05", task: "cu", split: "test",  topic: "systems", base: "We need to check the logs" },
    // --- kitchen (3 train, 2 test) ---
    SentenceSpec { id: "cu06", task: "cu", split: "train", topic: "kitchen", base: "The water is boiling over" },
    SentenceSpec { id: "cu07", task: "cu", split: "train", topic: "kitchen", base: "Turn down the stove heat" },
    SentenceSpec { id: "cu08", task: "cu", split: "train", topic: "kitchen", base: "The timer just went off" },
    SentenceSpec { id: "cu09", task: "cu", split: "test",  topic: "kitchen", base: "Check the pan in the oven" },
    SentenceSpec { id: "cu10", task: "cu", split: "test",  topic: "kitchen", base: "The sauce is starting to stick" },
    // --- weather (3 train, 2 test) ---
    SentenceSpec { id: "cu11", task: "cu", split: "train", topic: "weather", base: "The storm is moving fast" },
    SentenceSpec { id: "cu12", task: "cu", split: "train", topic: "weather", base: "Close the upstairs windows" },
    SentenceSpec { id: "cu13", task: "cu", split: "train", topic: "weather", base: "The street is flooding outside" },
    SentenceSpec { id: "cu14", task: "cu", split: "test",  topic: "weather", base: "Bring the chairs inside now" },
    SentenceSpec { id: "cu15", task: "cu", split: "test",  topic: "weather", base: "The wind just broke a branch" },
    // --- travel (3 train, 2 test) ---
    SentenceSpec { id: "cu16", task: "cu", split: "train", topic: "travel",  base: "The train leaves in three minutes" },
    SentenceSpec { id: "cu17", task: "cu", split: "train", topic: "travel",  base: "Grab your coat and bag" },
    SentenceSpec { id: "cu18", task: "cu", split: "train", topic: "travel",  base: "Our gate changed to twelve" },
    SentenceSpec { id: "cu19", task: "cu", split: "test",  topic: "travel",  base: "The cab is waiting downstairs" },
    SentenceSpec { id: "cu20", task: "cu", split: "test",  topic: "travel",  base: "We have to leave right now" },
    // --- arts (3 train, 2 test) ---
    SentenceSpec { id: "cu21", task: "cu", split: "train", topic: "arts",    base: "The lights are dimming now" },
    SentenceSpec { id: "cu22", task: "cu", split: "train", topic: "arts",    base: "We go on stage next" },
    SentenceSpec { id: "cu23", task: "cu", split: "train", topic: "arts",    base: "Hold the canvas by the frame" },
    SentenceSpec { id: "cu24", task: "cu", split: "test",  topic: "arts",    base: "The microphone just cut out" },
    SentenceSpec { id: "cu25", task: "cu", split: "test",  topic: "arts",    base: "Keep the wet paint level" },
    // --- home (3 train, 2 test) ---
    SentenceSpec { id: "cu26", task: "cu", split: "train", topic: "home",    base: "Someone is at the door" },
    SentenceSpec { id: "cu27", task: "cu", split: "train", topic: "home",    base: "The sink pipe is leaking" },
    SentenceSpec { id: "cu28", task: "cu", split: "train", topic: "home",    base: "Come take a look at this" },
    SentenceSpec { id: "cu29", task: "cu", split: "test",  topic: "home",    base: "The smoke alarm is chirping" },
    SentenceSpec { id: "cu30", task: "cu", split: "test",  topic: "home",    base: "Catch the glass on the edge" },
];

/// Exact 3:2 rational windowed-sinc resampler (24 kHz -> 16 kHz) with
/// cutoff at Nyquist of 16 kHz (8 kHz = 1/3 of 24 kHz) so zero high-frequency
/// energy aliases into the speech band.
fn resample_24k_to_16k(input: &[f32]) -> Vec<f32> {
    if input.is_empty() {
        return Vec::new();
    }
    let out_len = (input.len() * OUT_RATE) / IN_RATE;
    let mut out = Vec::with_capacity(out_len);
    let cutoff = (OUT_RATE as f64 / IN_RATE as f64) * 0.95; // ~0.6333 of 24k Nyquist
    let half_taps: isize = 16;
    let pi = std::f64::consts::PI;
    for i in 0..out_len {
        let pos = (i as f64) * (IN_RATE as f64) / (OUT_RATE as f64);
        let center = pos.floor() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in (center - half_taps)..=(center + half_taps) {
            if k < 0 || (k as usize) >= input.len() {
                continue;
            }
            let x = pos - (k as f64);
            let sinc = if x.abs() < 1e-9 {
                cutoff
            } else {
                (pi * cutoff * x).sin() / (pi * x)
            };
            // Hann window over [-half_taps, +half_taps]
            let u = x / (half_taps as f64);
            let win = if u.abs() <= 1.0 {
                0.5 * (1.0 + (pi * u).cos())
            } else {
                0.0
            };
            let w = sinc * win;
            acc += (input[k as usize] as f64) * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-12 { (acc / wsum) as f32 } else { 0.0 });
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct DspStats {
    dur_s: f32,
    voiced_ratio: f32,
    f0_body_st: f32,
    f0_tail_st: f32,
    f0_slope_st: f32,
    f0_std_st: f32,
    rms_db: f32,
    rms_tail_delta_db: f32,
}

fn median(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

/// Zero-GPU autocorrelation F0 & RMS prosody extractor on 16 kHz mono audio.
fn analyze_dsp_16k(samples: &[f32]) -> DspStats {
    let sr = OUT_RATE;
    let win = 400; // 25 ms
    let hop = 160; // 10 ms
    let lag_min = sr / 420; // ~38
    let lag_max = sr / 75;  // ~213
    let dur_s = samples.len() as f32 / sr as f32;
    if samples.len() < win + lag_max {
        return DspStats {
            dur_s,
            voiced_ratio: 0.0,
            f0_body_st: 0.0,
            f0_tail_st: 0.0,
            f0_slope_st: 0.0,
            f0_std_st: 0.0,
            rms_db: -80.0,
            rms_tail_delta_db: 0.0,
        };
    }

    let mut frame_rms = Vec::new();
    let mut frame_f0_st: Vec<Option<f32>> = Vec::new();
    let mut start = 0usize;
    while start + win <= samples.len() {
        let seg = &samples[start..start + win];
        let mean = seg.iter().copied().sum::<f32>() / win as f32;
        let energy: f32 = seg.iter().map(|&v| (v - mean) * (v - mean)).sum();
        let rms = (energy / win as f32).sqrt();
        frame_rms.push(rms);

        let f0 = if rms > 0.008 && energy > 1e-6 {
            let mut best_lag = 0usize;
            let mut best_corr = 0.0f32;
            for lag in lag_min..=lag_max.min(win - 1) {
                let mut num = 0.0f32;
                let mut e1 = 0.0f32;
                let mut e2 = 0.0f32;
                let len = win - lag;
                for i in 0..len {
                    let a = seg[i] - mean;
                    let b = seg[i + lag] - mean;
                    num += a * b;
                    e1 += a * a;
                    e2 += b * b;
                }
                let denom = (e1 * e2).sqrt();
                if denom > 1e-8 {
                    let c = num / denom;
                    if c > best_corr {
                        best_corr = c;
                        best_lag = lag;
                    }
                }
            }
            if best_corr > 0.45 && best_lag > 0 {
                let hz = sr as f32 / best_lag as f32;
                Some(12.0 * (hz / 100.0).log2())
            } else {
                None
            }
        } else {
            None
        };
        frame_f0_st.push(f0);
        start += hop;
    }

    let voiced_vals: Vec<f32> = frame_f0_st.iter().filter_map(|&v| v).collect();
    let voiced_ratio = if frame_f0_st.is_empty() {
        0.0
    } else {
        voiced_vals.len() as f32 / frame_f0_st.len() as f32
    };
    let (f0_body_st, f0_tail_st, f0_slope_st, f0_std_st) = if voiced_vals.len() >= 4 {
        let split_body = ((voiced_vals.len() as f32) * 0.65).round() as usize;
        let split_tail = ((voiced_vals.len() as f32) * 0.70).floor() as usize;
        let mut body = voiced_vals[..split_body.max(1)].to_vec();
        let mut tail = voiced_vals[split_tail.min(voiced_vals.len() - 1)..].to_vec();
        let bm = median(&mut body);
        let tm = median(&mut tail);
        let mean_all = voiced_vals.iter().copied().sum::<f32>() / voiced_vals.len() as f32;
        let var = voiced_vals
            .iter()
            .map(|&v| (v - mean_all) * (v - mean_all))
            .sum::<f32>()
            / voiced_vals.len() as f32;
        (bm, tm, tm - bm, var.sqrt())
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    let active_rms: Vec<f32> = frame_rms.iter().copied().filter(|&r| r > 0.005).collect();
    let (rms_db, rms_tail_delta_db) = if active_rms.len() >= 4 {
        let mean_rms = active_rms.iter().copied().sum::<f32>() / active_rms.len() as f32;
        let split = ((active_rms.len() as f32) * 0.70).floor() as usize;
        let body_rms = active_rms[..split.max(1)].iter().copied().sum::<f32>() / split.max(1) as f32;
        let tail_slice = &active_rms[split.min(active_rms.len() - 1)..];
        let tail_rms = tail_slice.iter().copied().sum::<f32>() / tail_slice.len().max(1) as f32;
        let db = 20.0 * mean_rms.max(1e-6).log10();
        let tail_delta = 20.0 * (tail_rms.max(1e-6) / body_rms.max(1e-6)).log10();
        (db, tail_delta)
    } else {
        (-80.0, 0.0)
    };

    DspStats {
        dur_s,
        voiced_ratio,
        f0_body_st,
        f0_tail_st,
        f0_slope_st,
        f0_std_st,
        rms_db,
        rms_tail_delta_db,
    }
}

fn read_text(path: &Path) -> Result<String> {
    let s = fs::read_to_string(path)
        .with_context(|| format!("read reference text {}", path.display()))?;
    let trimmed = s.trim().to_owned();
    ensure!(!trimmed.is_empty(), "reference text is empty");
    Ok(trimmed)
}

fn main() -> Result<()> {
    let args = Args::parse();
    fs::create_dir_all(&args.out_dir)?;
    let wav_dir = args.out_dir.join("wav16k");
    fs::create_dir_all(&wav_dir)?;

    let ref_wav = Bytes::from_source(
        fs::read(&args.reference)
            .with_context(|| format!("read reference wav {}", args.reference.display()))?,
    );
    let ref_text = read_text(&args.reference_text)?;
    let lane = PromptLane::parse(&args.lane)?;

    let started = Instant::now();
    let store = mary::persist::read_model_pile_snapshot_read_only(&args.pile)?;
    let collection = mary::model_collection::open_model_collection(
        &store,
        mary::model_collection::parse_collection_handle(&args.collection)?,
    )?;
    let models = mary::model_collection::snapshot_model_collection_for(&store, collection)?;

    let config = BreezeVoiceConfig {
        quantization: args.quantization.clone(),
        lane,
        reference_wav: ref_wav,
        reference_text: ref_text,
        reference_cache: args.ref_cache.clone(),
        direction: Some("Calm, matter-of-fact statement with clearly falling intonation at the end.".to_owned()),
        options: GenerationOptions {
            max_frames: 160,
            max_context: 1024,
            seed: args.seed,
            temperature: 0.75,
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.08,
            do_sample: true,
            cfg_scale: args.cfg_scale,
        },
    };

    let mut breeze = BreezeResident::load(&models, config)?;
    eprintln!(
        "[shared_ear_synth] Breeze loaded in {:.2}s (device weights {:.1} MiB)",
        started.elapsed().as_secs_f64(),
        breeze.load_report().device_weight_bytes as f64 / (1024.0 * 1024.0),
    );

    let mut specs: Vec<SentenceSpec> = Vec::new();
    if args.smoke {
        specs.extend_from_slice(&QS_SENTENCES[0..4]);
        specs.extend_from_slice(&CU_SENTENCES[0..2]);
    } else {
        specs.extend_from_slice(QS_SENTENCES);
        specs.extend_from_slice(CU_SENTENCES);
    }

    let manifest_path = args.out_dir.join("manifest.tsv");
    let mut manifest = fs::File::create(&manifest_path)?;
    writeln!(
        manifest,
        "clip_id\tsentence_id\ttask\tsplit\ttopic\tlabel\tlabel_name\tbase_text\tspoken_text\twav_rel\tdur_s\tvoiced_ratio\tf0_body_st\tf0_tail_st\tf0_slope_st\tf0_std_st\trms_db\trms_tail_delta_db"
    )?;

    let mut qs_deltas = Vec::new();
    let mut cu_dur_deltas = Vec::new();
    let mut cu_f0_deltas = Vec::new();
    let mut cu_rms_deltas = Vec::new();

    for spec in &specs {
        let variants: [(u8, &str, String, &str); 2] = if spec.task == "qs" {
            [
                (
                    0,
                    "statement",
                    format!("{}.", spec.base),
                    "Calm, flat, matter-of-fact statement with clearly falling pitch at the end.",
                ),
                (
                    1,
                    "question",
                    format!("{}?", spec.base),
                    "Curious, surprised question with clearly rising pitch on the final word.",
                ),
            ]
        } else {
            [
                (
                    0,
                    "calm",
                    format!("{}.", spec.base),
                    "Warm, slow, relaxed, gentle, reassuring voice.",
                ),
                (
                    1,
                    "urgent",
                    format!("{}.", spec.base),
                    "Urgent, tense, hurried, alarmed voice.",
                ),
            ]
        };

        let mut pair_stats = [None::<DspStats>; 2];
        for (idx, (label, label_name, spoken, direction)) in variants.iter().enumerate() {
            let clip_id = format!("{}_{}", spec.id, label_name);
            let wav_rel = format!("wav16k/{clip_id}.wav");
            let wav_path = args.out_dir.join(&wav_rel);
            let mut pcm24 = Vec::new();
            let opts = SpeechOptions {
                direction: Some((*direction).to_owned()),
                clear_direction: false,
                cfg_scale: Some(args.cfg_scale),
            };
            let t0 = Instant::now();
            let streamed = breeze.synthesize_stream_with_options(spoken, &opts, |chunk: Vec<f32>| {
                pcm24.extend_from_slice(&chunk);
                Ok(())
            })?;
            let pcm16 = resample_24k_to_16k(&pcm24);
            if wav_path.exists() {
                fs::remove_file(&wav_path)?;
            }
            write_pcm16_mono(&wav_path, &pcm16, OUT_RATE as u32);
            let dsp = analyze_dsp_16k(&pcm16);
            pair_stats[idx] = Some(dsp);
            writeln!(
                manifest,
                "{clip_id}\t{}\t{}\t{}\t{}\t{label}\t{label_name}\t{}\t{spoken}\t{wav_rel}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
                spec.id,
                spec.task,
                spec.split,
                spec.topic,
                spec.base,
                dsp.dur_s,
                dsp.voiced_ratio,
                dsp.f0_body_st,
                dsp.f0_tail_st,
                dsp.f0_slope_st,
                dsp.f0_std_st,
                dsp.rms_db,
                dsp.rms_tail_delta_db,
            )?;
            println!(
                "  {clip_id:18} ({:5}) frames={:3} dur={:.2}s f0_body={:+.2}st f0_tail={:+.2}st slope={:+.2}st rms={:+.1}dB ({:.2}s)",
                spec.split,
                streamed.frames.len(),
                dsp.dur_s,
                dsp.f0_body_st,
                dsp.f0_tail_st,
                dsp.f0_slope_st,
                dsp.rms_db,
                t0.elapsed().as_secs_f32(),
            );
        }
        if let (Some(a), Some(b)) = (pair_stats[0], pair_stats[1]) {
            if spec.task == "qs" {
                let dslope = b.f0_slope_st - a.f0_slope_st;
                qs_deltas.push(dslope);
                println!(
                    "    => PAIR {} Q-S: delta_f0_slope={:+.2}st (S={:+.2}, Q={:+.2}) | \"{}\"",
                    spec.id, dslope, a.f0_slope_st, b.f0_slope_st, spec.base
                );
            } else {
                let ddur = b.dur_s - a.dur_s;
                let df0 = b.f0_body_st - a.f0_body_st;
                let drms = b.rms_db - a.rms_db;
                cu_dur_deltas.push(ddur);
                cu_f0_deltas.push(df0);
                cu_rms_deltas.push(drms);
                println!(
                    "    => PAIR {} U-C: delta_dur={:+.2}s delta_f0={:+.2}st delta_rms={:+.2}dB | \"{}\"",
                    spec.id, ddur, df0, drms, spec.base
                );
            }
        }
    }

    if !qs_deltas.is_empty() {
        let pos = qs_deltas.iter().filter(|&&d| d > 0.0).count();
        let mean = qs_deltas.iter().copied().sum::<f32>() / qs_deltas.len() as f32;
        println!(
            "\n=== QS ACOUSTIC SUMMARY: {}/{} pairs have Q_slope > S_slope (mean delta = {:+.2} st) ===",
            pos,
            qs_deltas.len(),
            mean
        );
    }
    if !cu_dur_deltas.is_empty() {
        let faster = cu_dur_deltas.iter().filter(|&&d| d < 0.0).count();
        let higher = cu_f0_deltas.iter().filter(|&&d| d > 0.0).count();
        let louder = cu_rms_deltas.iter().filter(|&&d| d > 0.0).count();
        let mean_dur = cu_dur_deltas.iter().copied().sum::<f32>() / cu_dur_deltas.len() as f32;
        let mean_f0 = cu_f0_deltas.iter().copied().sum::<f32>() / cu_f0_deltas.len() as f32;
        let mean_rms = cu_rms_deltas.iter().copied().sum::<f32>() / cu_rms_deltas.len() as f32;
        println!(
            "=== CU ACOUSTIC SUMMARY: faster={}/{}, higher_f0={}/{}, louder={}/{} (mean ddur={:+.2}s, df0={:+.2}st, drms={:+.2}dB) ===",
            faster, cu_dur_deltas.len(),
            higher, cu_f0_deltas.len(),
            louder, cu_rms_deltas.len(),
            mean_dur, mean_f0, mean_rms
        );
    }
    println!("Wrote manifest: {}", manifest_path.display());
    Ok(())
}
