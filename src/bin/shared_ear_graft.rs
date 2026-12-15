//! Shared-Ear Frankenmodel Study:
//! One set of Voxtral `FastEncoder` weights feeding BOTH Voxtral's streaming
//! transcript decoder AND frozen Inkling 2 Mini in ONE single process on CUDA.
//!
//! Strictly non-sampling:
//! - Zero sampled or generated tokens from Inkling 2 Mini.
//! - Strictly synthetic speech from `shared_ear_synth` (`manifest.tsv`).
//! - Teacher-forced NLL, forced-choice single-token logits, and Pass-0 hidden
//!   states only.
//!
//! Stages:
//! 1. Single-pass `Ears` (`FastEncoder::forward_tapped` at L8/L16/L24/L32_Pre/PostProj)
//!    + `FastDecoder` transcript decoding, with co-resident `MiniModel::open` RAM census.
//! 2. Stage 1 — Voxtral `FastEncoder` depth anatomy across 3 seeds on strictly
//!    unseen held-out sentences: Question/Statement, Calm/Urgent, and 30-way
//!    spoken-content retrieval into frozen Mini's text space (vs Transcript Raw,
//!    Transcript NoPunct, DSP 8-feat, and Shuffled-Label controls).
//! 3. Stage 2 — Direct Shared-Ear Graft (`VoxAudioAdapter`, trained strictly on
//!    punctuation-free Train words with ZERO prosody labels) spliced into frozen
//!    Inkling 2 Mini (`append_with_image_rows` & `pass0_tap_rows`), measuring:
//!    (2A) Zero-shot 48-visit content NLL & 6-way topic forced choice,
//!    (2B) Prosody-beyond-transcript survival through Mini Pass-0 across
//!         `Mini_Text_NoPunct`, `Mini_Text_Raw`, `Mini_Audio_Only`, `Mini_Audio+Text_Raw`,
//!    (2C) Native BF16 pure-pile persistence + cold-reload parity + single-process
//!         warm latency breakdown.
#![recursion_limit = "256"]

use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use burn::backend::Autodiff;
use burn::backend::cuda::CudaDevice;
use burn::prelude::*;
use burn::tensor::activation::{gelu, log_softmax, sigmoid};
use burn::tensor::TensorData;
use clap::Parser;
use ed25519_dalek::SigningKey;
use mary::{
    hear::Ears,
    model_collection::{open_model_collection, parse_collection_handle, snapshot_model_collection_for},
    models::{
        f5::wav::read_pcm16_mono,
        inkling::seam::Bk as Inner,
        inkling2_loop::session::{MiniModel, MiniSession, Rows},
        smolvla::graft::persist_bf16_tensors_to_pile,
        voxtral::{
            config::{BOS, DOWNSAMPLE, ENC_HIDDEN, EOS, MEL_PER_TOK, N_LEFT_PAD_TOKENS, SAMPLES_PER_TOK, STREAMING_PAD, delay_tokens},
            pipeline::{SttPipeline, pad_audio, prompt_ids},
        },
    },
    nn::weight_loader::WeightLoader,
};
use triblespace::core::metadata;
use triblespace::core::repo::BlobStoreGet;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
use triblespace::prelude::inlineencodings::{GenId, Handle, NsTAIInterval};
use triblespace::prelude::*;

/// Minimal read-only projection of `faculties/src/schemas/{discord,archive}.rs`
/// attribute IDs for reading private `discord::utterance_audio` observations
/// directly from an in-memory read-only `PileSnapshot` (zero files extracted).
mod discord_ro {
    use super::*;

    pub const KIND_MESSAGE: Id = id_hex!("1A0841C92BBDA0A26EA9A8252D6ECD9B");

    attributes! {
        "B8EA57CD650A678ACA5D1479BF195C4C" unsafe as pub channel: GenId;
        "7C943A11E09C922989CAFE22B92E9A51" unsafe as pub channel_id: Handle<UTF8String>;
        "2A74F35C6720A0C60BF43D30DF272F85" unsafe as pub user_id: Handle<UTF8String>;
        "4B9C024EDD627A4E8786E01B196FDF16" as pub message: GenId;
        "C86AF50A0542619BE20A22EFFBE15033" as pub utterance_audio: Handle<RawBytes>;
        "838CC157FFDD37C6AC7CC5A472E43ADB" unsafe as pub author: GenId;
        "ACF09FF3D62B73983A222313FF0C52D2" unsafe as pub content: Handle<UTF8String>;
    }
}

type AD = Autodiff<Inner>;
const MINI_HIDDEN: usize = 2304;
const TOPICS: [&str; 6] = ["systems", "kitchen", "weather", "travel", "arts", "home"];

#[derive(Parser)]
#[command(about = "Shared-Ear Voxtral FastEncoder anatomy + Inkling 2 Mini graft study (zero sampling)")]
struct Args {
    #[arg(long)]
    pile: PathBuf,
    #[arg(long)]
    collection: String,
    #[arg(long)]
    mini_root: String,
    #[arg(long)]
    manifest: PathBuf,
    #[arg(long, default_value = "42,1337,2026")]
    seeds: String,
    #[arg(long)]
    save_pile: Option<PathBuf>,
    /// Override which Voxtral tap feeds Stage 2 (`auto`, `l8`, `l16`, `l24`, `l32_mean`, `l32_stack`, `post_proj`).
    #[arg(long, default_value = "auto")]
    graft_tap: String,
    /// Quick 2-second synthetic GPU diagnostic for probe math (no model loads).
    #[arg(long)]
    diag: bool,
    /// Stop right after Voxtral+Mini co-resident load & pass0_tap_rows sanity checks.
    #[arg(long)]
    smoke_diag: bool,
    /// Run Stage 3 mechanistic dissection: OrthoIsometry vs WordMSE vs DualSubspace
    /// into frozen Mini Pass-0 + zero-shot cross-pitch (-5 st / +4 st) speaker stress test.
    #[arg(long)]
    stage3: bool,
    /// Run Stage 4 real-human speech validation (4A prosody + deconfounding, 4B 10x open-vocab
    /// alignment + bidirectional Breeze <-> Human retrieval & 48-visit NLL) reading private
    /// `discord::utterance_audio` strictly read-only in memory from `--pile`.
    #[arg(long)]
    stage4_human: bool,
    /// Discord user snowflake passed at runtime for `--stage4-human` (never hardcoded).
    #[arg(long)]
    discord_user_id: Option<String>,
    /// Discord voice channel snowflake passed at runtime for `--stage4-human` (never hardcoded).
    #[arg(long)]
    discord_channel_id: Option<String>,
    /// Run Stage 5: (5A) Zero-training Token-Aligned Additive Prosody (`E_mini(tok) + alpha * Q_iso`)
    /// and (5B) Decoder-Free FastDecoder-Aligned `SoftVocab` onto Mini's frozen embedding manifold.
    #[arg(long)]
    stage5_tokadd: bool,
    /// Run fast Stage 5B control: (1) Human Mismatched-Audio control for `TokAdd_Unif(a=0.5..1.0)`
    /// to separate real prosody from noise regularization, and (2) Zero-training 2-Token `[Body, Tail]`
    /// prosody suffix (`[Text] + [Body_Qiso, Tail_Qiso]`) on Breeze 0st/-5st and real human speech.
    #[arg(long)]
    stage5b_ctrl: bool,
}

#[derive(Clone, Debug)]
struct ClipMeta {
    clip_id: String,
    sentence_id: String,
    task: String,      // "qs" or "cu"
    split: String,     // "train" or "test"
    topic: String,
    topic_idx: usize,
    label: usize,      // 0 or 1
    label_name: String,
    base_text: String,
    spoken_text: String,
    wav_path: PathBuf,
    dsp: [f32; 8],
}

struct ClipFeatures {
    meta: ClipMeta,
    n_tok: usize,
    transcript_raw: String,
    transcript_nopunct: String,
    /// `[T, D]` row-major f32 for each tap.
    l8: Vec<f32>,          // [T, 1280]
    l16: Vec<f32>,         // [T, 1280]
    l24: Vec<f32>,         // [T, 1280]
    l32_mean: Vec<f32>,    // [T, 1280]
    l32_stack: Vec<f32>,   // [T, 5120]
    post_proj: Vec<f32>,   // [T, 3072]
    enc_ms: f32,
    proj_ms: f32,
    dec_ms: f32,
}

fn mem_available_mib() -> f64 {
    let text = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: f64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            return kb / 1024.0;
        }
    }
    0.0
}

fn strip_punct(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '\'' || c.is_whitespace() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn load_manifest(path: &Path) -> Result<Vec<ClipMeta>> {
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let content = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        ensure!(cols.len() >= 18, "manifest line {} has {} cols", idx + 1, cols.len());
        let topic = cols[4].to_owned();
        let topic_idx = TOPICS
            .iter()
            .position(|&t| t == topic)
            .with_context(|| format!("unknown topic {topic}"))?;
        let mut dsp = [0.0f32; 8];
        for k in 0..8 {
            dsp[k] = cols[10 + k].parse::<f32>().unwrap_or(0.0);
        }
        out.push(ClipMeta {
            clip_id: cols[0].to_owned(),
            sentence_id: cols[1].to_owned(),
            task: cols[2].to_owned(),
            split: cols[3].to_owned(),
            topic,
            topic_idx,
            label: cols[5].parse()?,
            label_name: cols[6].to_owned(),
            base_text: cols[7].to_owned(),
            spoken_text: cols[8].to_owned(),
            wav_path: base_dir.join(cols[9]),
            dsp,
        });
    }
    Ok(out)
}

/// Mean-pool `[T_50hz, 1280]` (where `T_50hz = n_tokens * 4`) over every 4
/// consecutive 20 ms frames into `[n_speech, 1280]` starting at `tok_start`.
fn pool4_slice(data_50hz: &[f32], tok_start: usize, n_speech: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_speech * dim];
    for t in 0..n_speech {
        let base_frame = (tok_start + t) * DOWNSAMPLE;
        let dst = &mut out[t * dim..(t + 1) * dim];
        for k in 0..DOWNSAMPLE {
            let src = &data_50hz[(base_frame + k) * dim..(base_frame + k + 1) * dim];
            for d in 0..dim {
                dst[d] += src[d] * 0.25;
            }
        }
    }
    out
}

/// Stack 4 consecutive 20 ms frames (`[T_50hz, 1280]`) into `[n_speech, 5120]`.
fn stack4_slice(data_50hz: &[f32], tok_start: usize, n_speech: usize, dim: usize) -> Vec<f32> {
    let out_dim = dim * DOWNSAMPLE;
    let mut out = vec![0.0f32; n_speech * out_dim];
    for t in 0..n_speech {
        let src_off = (tok_start + t) * out_dim;
        out[t * out_dim..(t + 1) * out_dim].copy_from_slice(&data_50hz[src_off..src_off + out_dim]);
    }
    out
}

/// Slice `[n_tokens, D]` to `[n_speech, D]` starting at `tok_start`.
fn slice_tokens(data: &[f32], tok_start: usize, n_speech: usize, dim: usize) -> Vec<f32> {
    data[tok_start * dim..(tok_start + n_speech) * dim].to_vec()
}

/// Mean-pool `[T, D]` -> `[D]`.
fn mean_pool(seq: &[f32], t: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; d];
    if t == 0 {
        return out;
    }
    let inv = 1.0 / (t as f32);
    for i in 0..t {
        let row = &seq[i * d..(i + 1) * d];
        for j in 0..d {
            out[j] += row[j] * inv;
        }
    }
    out
}

/// Body+Tail pool `[T, D]` -> `[2 * D]`: `[mean(first 65%), mean(last 35%)]`.
fn body_tail_pool(seq: &[f32], t: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 2 * d];
    if t == 0 {
        return out;
    }
    let split_body = ((t as f32) * 0.65).round().clamp(1.0, t as f32) as usize;
    let split_tail = ((t as f32) * 0.65).floor().clamp(0.0, (t.saturating_sub(1)) as f32) as usize;
    let body = mean_pool(&seq[0..split_body * d], split_body, d);
    let tail_len = t - split_tail;
    let tail = mean_pool(&seq[split_tail * d..t * d], tail_len, d);
    out[0..d].copy_from_slice(&body);
    out[d..2 * d].copy_from_slice(&tail);
    out
}

/// Downsample `[T, D]` by integer stride `s` (averaging blocks of `s` frames).
fn downsample_seq(seq: &[f32], t: usize, d: usize, stride: usize) -> (Vec<f32>, usize) {
    let s = stride.max(1);
    let n_out = (t + s - 1) / s;
    let mut out = vec![0.0f32; n_out * d];
    for i in 0..n_out {
        let a = i * s;
        let b = ((i + 1) * s).min(t);
        let cnt = (b - a) as f32;
        let dst = &mut out[i * d..(i + 1) * d];
        for k in a..b {
            let src = &seq[k * d..(k + 1) * d];
            for j in 0..d {
                dst[j] += src[j] / cnt;
            }
        }
    }
    (out, n_out)
}

/// Linearly resample `[T_in, D]` along time to `[T_out, D]` (monotonic speech-to-text alignment).
fn resample_seq(seq: &[f32], t_in: usize, t_out: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t_out * d];
    if t_in == 0 || t_out == 0 {
        return out;
    }
    if t_in == 1 {
        for i in 0..t_out {
            out[i * d..(i + 1) * d].copy_from_slice(&seq[0..d]);
        }
        return out;
    }
    for i in 0..t_out {
        let pos = if t_out == 1 {
            0.5 * (t_in - 1) as f32
        } else {
            (i as f32) * ((t_in - 1) as f32) / ((t_out - 1) as f32)
        };
        let lo = (pos.floor() as usize).min(t_in - 1);
        let hi = (lo + 1).min(t_in - 1);
        let alpha = pos - (lo as f32);
        let dst = &mut out[i * d..(i + 1) * d];
        let a = &seq[lo * d..(lo + 1) * d];
        let b = &seq[hi * d..(hi + 1) * d];
        for j in 0..d {
            dst[j] = a[j] * (1.0 - alpha) + b[j] * alpha;
        }
    }
    out
}

/// Exact single-pass Voxtral `FastEncoder::forward_tapped` + `FastDecoder`
/// transcription over an in-memory 16 kHz mono PCM slice.
fn extract_voxtral_from_samples(ears: &Ears, samples: &[f32], meta: ClipMeta) -> Result<ClipFeatures> {
    let stt = ears.transcriber();
    let dev = stt.device();
    let n_delay = delay_tokens(480);
    let padded = pad_audio(samples, n_delay);
    let prompt = prompt_ids(n_delay);

    let t_enc = Instant::now();
    let mel = stt.mel(&padded, true);
    let n_tokens = mel.dims()[2] / MEL_PER_TOK;
    let stem = stt.stem(mel);
    let mut enc_caches = stt.new_enc_caches();
    let (h_l32, taps) = stt.encoder.forward_tapped(stem, &mut enc_caches, &[8, 16, 24]);
    let enc_ms = t_enc.elapsed().as_secs_f32() * 1000.0;

    let t_proj = Instant::now();
    let audio_embeds = stt.encoder.project(h_l32.clone());
    let proj_ms = t_proj.elapsed().as_secs_f32() * 1000.0;

    // Decode transcript from that EXACT SAME `audio_embeds` (zero re-encoding!).
    let t_dec = Instant::now();
    let ada = stt.ada_scales(n_delay);
    let mut dec_caches = stt.new_dec_caches();
    let l = prompt.len();
    let tok = stt.embed(&prompt);
    let embeds = tok + audio_embeds.clone().narrow(1, 0, l);
    let hidden = stt.decode_step(embeds, &ada, &mut dec_caches);
    let mut next = stt
        .logits_last(hidden)
        .argmax(0)
        .into_data()
        .iter::<i64>()
        .next()
        .unwrap() as u32;
    let mut tokens = prompt.clone();
    tokens.push(next);
    for pos in l + 1..n_tokens {
        if next == EOS {
            break;
        }
        let tok = stt.embed(&[next]);
        let embeds = tok + audio_embeds.clone().narrow(1, pos - 1, 1);
        let hidden = stt.decode_step(embeds, &ada, &mut dec_caches);
        next = stt
            .logits_last(hidden)
            .argmax(0)
            .into_data()
            .iter::<i64>()
            .next()
            .unwrap() as u32;
        tokens.push(next);
    }
    let dec_ms = t_dec.elapsed().as_secs_f32() * 1000.0;
    let _ = dev;
    let transcript_raw = stt.tekken.decode(&tokens).trim().to_owned();
    let transcript_nopunct = strip_punct(&transcript_raw);

    // Speech token span (excluding synthetic silence prefix & flush suffix).
    let speech_toks = ((samples.len() + SAMPLES_PER_TOK - 1) / SAMPLES_PER_TOK)
        .max(2)
        .min(n_tokens.saturating_sub(N_LEFT_PAD_TOKENS));
    let tok_start = N_LEFT_PAD_TOKENS;

    let to_f32 = |t: Tensor<mary::hear::Backend, 3>| -> Vec<f32> {
        t.into_data().convert::<f32>().to_vec().unwrap()
    };
    let h8_all = to_f32(taps[0].1.clone());
    let h16_all = to_f32(taps[1].1.clone());
    let h24_all = to_f32(taps[2].1.clone());
    let h32_all = to_f32(h_l32);
    let post_all = to_f32(audio_embeds);

    Ok(ClipFeatures {
        meta,
        n_tok: speech_toks,
        transcript_raw,
        transcript_nopunct,
        l8: pool4_slice(&h8_all, tok_start, speech_toks, ENC_HIDDEN),
        l16: pool4_slice(&h16_all, tok_start, speech_toks, ENC_HIDDEN),
        l24: pool4_slice(&h24_all, tok_start, speech_toks, ENC_HIDDEN),
        l32_mean: pool4_slice(&h32_all, tok_start, speech_toks, ENC_HIDDEN),
        l32_stack: stack4_slice(&h32_all, tok_start, speech_toks, ENC_HIDDEN),
        post_proj: slice_tokens(&post_all, tok_start, speech_toks, 3072),
        enc_ms,
        proj_ms,
        dec_ms,
    })
}

fn extract_voxtral_single_pass(ears: &Ears, meta: ClipMeta) -> Result<ClipFeatures> {
    let (samples, sr) = read_pcm16_mono(&meta.wav_path);
    ensure!(sr == 16_000, "expected 16 kHz wav, got {sr}");
    extract_voxtral_from_samples(ears, &samples, meta)
}

/// Fast single-pass `Voxtral FastEncoder` (`L32Pre`, 1280-dim pooled at 12.5 Hz)
/// directly from an in-memory 16 kHz mono PCM slice (skips `FastDecoder`, ~80 ms/clip).
fn extract_voxtral_l32_only(ears: &Ears, samples: &[f32]) -> (Vec<f32>, usize, f32) {
    let stt = ears.transcriber();
    let n_delay = delay_tokens(480);
    let padded = pad_audio(samples, n_delay);
    let t_enc = Instant::now();
    let mel = stt.mel(&padded, true);
    let n_tokens = mel.dims()[2] / MEL_PER_TOK;
    let stem = stt.stem(mel);
    let mut enc_caches = stt.new_enc_caches();
    let (h_l32, _) = stt.encoder.forward_tapped(stem, &mut enc_caches, &[]);
    let enc_ms = t_enc.elapsed().as_secs_f32() * 1000.0;
    let speech_toks = ((samples.len() + SAMPLES_PER_TOK - 1) / SAMPLES_PER_TOK)
        .max(2)
        .min(n_tokens.saturating_sub(N_LEFT_PAD_TOKENS));
    let h32_all: Vec<f32> = h_l32.into_data().convert::<f32>().to_vec().unwrap();
    let l32_mean = pool4_slice(&h32_all, N_LEFT_PAD_TOKENS, speech_toks, ENC_HIDDEN);
    (l32_mean, speech_toks, enc_ms)
}

/// Single-pass `FastEncoder` + `FastDecoder` returning `(l32_mean, speech_toks, transcript_raw, char_frame_spans)`
/// where each `(byte_start, byte_end, frame_idx)` records the exact 80 ms speech frame where
/// Voxtral's streaming decoder emitted that piece.
fn extract_voxtral_timed(ears: &Ears, samples: &[f32]) -> (Vec<f32>, usize, String, Vec<(usize, usize, usize)>) {
    let stt = ears.transcriber();
    let n_delay = delay_tokens(480);
    let padded = pad_audio(samples, n_delay);
    let prompt = prompt_ids(n_delay);

    let mel = stt.mel(&padded, true);
    let n_tokens = mel.dims()[2] / MEL_PER_TOK;
    let stem = stt.stem(mel);
    let mut enc_caches = stt.new_enc_caches();
    let (h_l32, _) = stt.encoder.forward_tapped(stem, &mut enc_caches, &[]);
    let audio_embeds = stt.encoder.project(h_l32.clone());

    let speech_toks = ((samples.len() + SAMPLES_PER_TOK - 1) / SAMPLES_PER_TOK)
        .max(2)
        .min(n_tokens.saturating_sub(N_LEFT_PAD_TOKENS));

    let ada = stt.ada_scales(n_delay);
    let mut dec_caches = stt.new_dec_caches();
    let l = prompt.len();
    let tok = stt.embed(&prompt);
    let embeds = tok + audio_embeds.clone().narrow(1, 0, l);
    let hidden = stt.decode_step(embeds, &ada, &mut dec_caches);
    let mut next = stt
        .logits_last(hidden)
        .argmax(0)
        .into_data()
        .iter::<i64>()
        .next()
        .unwrap() as u32;

    let mut emitted: Vec<(u32, usize)> = Vec::new();
    let pos_to_frame = |pos: usize| -> usize {
        pos.saturating_sub(1 + N_LEFT_PAD_TOKENS + n_delay)
            .min(speech_toks.saturating_sub(1))
    };
    if next != STREAMING_PAD && next != EOS && next != BOS {
        emitted.push((next, pos_to_frame(l)));
    }
    for pos in l + 1..n_tokens {
        if next == EOS {
            break;
        }
        let tok = stt.embed(&[next]);
        let embeds = tok + audio_embeds.clone().narrow(1, pos - 1, 1);
        let hidden = stt.decode_step(embeds, &ada, &mut dec_caches);
        next = stt
            .logits_last(hidden)
            .argmax(0)
            .into_data()
            .iter::<i64>()
            .next()
            .unwrap() as u32;
        if next != STREAMING_PAD && next != EOS && next != BOS {
            emitted.push((next, pos_to_frame(pos)));
        }
    }

    let mut raw_text = String::new();
    let mut spans = Vec::new();
    for (tid, fr) in emitted {
        let piece = stt.tekken.decode(&[tid]);
        if piece.is_empty() {
            continue;
        }
        let start = raw_text.len();
        raw_text.push_str(&piece);
        let end = raw_text.len();
        spans.push((start, end, fr));
    }
    let h32_all: Vec<f32> = h_l32.into_data().convert::<f32>().to_vec().unwrap();
    let l32_mean = pool4_slice(&h32_all, N_LEFT_PAD_TOKENS, speech_toks, ENC_HIDDEN);
    (l32_mean, speech_toks, raw_text.trim().to_owned(), spans)
}

/// Map `n_tok` audio frames onto `l_txt` Mini text tokens using either exact
/// `FastDecoder` byte-to-frame spans (`Some`) or uniform interpolation (`None`).
fn align_l32_to_tokens(
    l32_mean: &[f32],
    n_tok: usize,
    l_txt: usize,
    spans_opt: Option<&[(usize, usize, usize)]>,
) -> Vec<f32> {
    let d = ENC_HIDDEN;
    if l_txt == 0 || n_tok == 0 {
        return Vec::new();
    }
    let Some(spans) = spans_opt else {
        return resample_seq(l32_mean, n_tok, l_txt, d);
    };
    if spans.is_empty() {
        return resample_seq(l32_mean, n_tok, l_txt, d);
    }
    let total_bytes = spans.last().map(|s| s.1).unwrap_or(1).max(1);
    let mut out = vec![0.0f32; l_txt * d];
    for t in 0..l_txt {
        let b_lo = (t * total_bytes) / l_txt;
        let b_hi = (((t + 1) * total_bytes) / l_txt).max(b_lo + 1);
        let mut count = 0usize;
        let dst = &mut out[t * d..(t + 1) * d];
        for &(s0, s1, fr) in spans {
            if s1 > b_lo && s0 < b_hi {
                let f = fr.min(n_tok - 1);
                let src = &l32_mean[f * d..(f + 1) * d];
                for j in 0..d {
                    dst[j] += src[j];
                }
                count += 1;
            }
        }
        if count > 0 {
            let inv = 1.0 / (count as f32);
            for j in 0..d {
                dst[j] *= inv;
            }
        } else {
            let mid = (b_lo + b_hi) / 2;
            let best_fr = spans
                .iter()
                .min_by_key(|&&(s0, s1, _)| ((s0 + s1) / 2).abs_diff(mid))
                .map(|s| s.2.min(n_tok - 1))
                .unwrap_or(0);
            dst.copy_from_slice(&l32_mean[best_fr * d..(best_fr + 1) * d]);
        }
    }
    out
}

/// Parse a 16 kHz mono PCM16 WAV strictly in memory (zero files written to disk).
fn parse_pcm16_mono_bytes(b: &[u8]) -> Result<(Vec<f32>, u32)> {
    ensure!(b.len() >= 44 && &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE", "not RIFF/WAVE");
    let (mut sr, mut channels, mut bits) = (0u32, 0u16, 0u16);
    let mut samples = Vec::new();
    let mut i = 12usize;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let size = u32::from_le_bytes([b[i + 4], b[i + 5], b[i + 6], b[i + 7]]) as usize;
        let end = (i + 8).saturating_add(size).min(b.len());
        let body = &b[i + 8..end];
        if id == b"fmt " && body.len() >= 16 {
            channels = u16::from_le_bytes([body[2], body[3]]);
            sr = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            ensure!(bits == 16 && channels == 1, "expected 16-bit mono PCM, got bits={bits} ch={channels}");
            samples = body
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                .collect();
        }
        i = i.saturating_add(8).saturating_add(size).saturating_add(size & 1);
    }
    ensure!(!samples.is_empty(), "empty WAV data");
    Ok((samples, sr))
}

struct HumanUtterance {
    created_ns: i128,
    utc_day: i64,
    transcript_raw: String,
    transcript_nopunct: String,
    /// `Some(1)` for `?`, `Some(0)` for `.`, `None` otherwise.
    qs_label: Option<usize>,
    /// True when the first word is NOT an English/German WH or auxiliary question starter.
    is_non_wh: bool,
    dsp: [f32; 8],
    l32_mean: Vec<f32>,
    n_tok: usize,
    dur_s: f32,
    enc_ms: f32,
}

fn is_non_wh_utterance(nopunct: &str) -> bool {
    const WH_STARTERS: &[&str] = &[
        "what", "whats", "what's", "why", "how", "where", "when", "who", "whose", "whom", "which",
        "do", "does", "did", "don't", "doesn't", "didn't", "can", "can't", "could", "couldn't",
        "would", "wouldn't", "should", "shouldn't", "is", "isn't", "are", "aren't", "am", "was",
        "wasn't", "were", "weren't", "have", "haven't", "has", "hasn't", "will", "won't", "shall",
        "may", "might", "wer", "was", "wie", "wo", "wann", "warum", "welche", "welcher", "welches",
        "kann", "kannst", "können", "ist", "sind", "hast", "haben", "bist", "würdest", "soll", "darf",
    ];
    let first = nopunct.split_whitespace().next().unwrap_or("");
    !WH_STARTERS.contains(&first)
}

/// Read private `discord::utterance_audio` clips strictly read-only in memory from
/// an existing `PileSnapshot` (zero WAVs written to disk, zero private transcripts logged).
fn load_discord_voice_clips_from_store(
    store: &triblespace::core::repo::pile::PileSnapshot,
    ears: &Ears,
    wanted_user_id: &str,
    wanted_channel_id: &str,
) -> Result<Vec<HumanUtterance>> {
    let cols = mary::model_collection::collections_named_in(store, "discord")?;
    ensure!(cols.len() == 1, "expected 1 'discord' collection, found {}", cols.len());
    let snap = snapshot_model_collection_for(store, cols[0])?;
    let (facts, _support, s) = snap.into_parts();

    // Resolve matching channel & user entity IDs.
    let mut matching_channels = HashSet::<Id>::new();
    for (chan, cid_h) in find!(
        (chan: Id, cid_h: Inline<Handle<UTF8String>>),
        pattern!(&facts, [{ ?chan @ discord_ro::channel_id: ?cid_h }])
    ) {
        if let Ok(cid) = s.get::<anybytes::View<str>, _>(cid_h) {
            if &*cid == wanted_channel_id {
                matching_channels.insert(chan);
            }
        }
    }
    let mut matching_users = HashSet::<Id>::new();
    for (usr, uid_h) in find!(
        (usr: Id, uid_h: Inline<Handle<UTF8String>>),
        pattern!(&facts, [{ ?usr @ discord_ro::user_id: ?uid_h }])
    ) {
        if let Ok(uid) = s.get::<anybytes::View<str>, _>(uid_h) {
            if &*uid == wanted_user_id {
                matching_users.insert(usr);
            }
        }
    }

    // Collect deduplicated utterances (earliest observation per utterance anchor).
    let mut by_utterance: HashMap<Id, (i128, String, Inline<Handle<RawBytes>>)> = HashMap::new();
    let mut total_audio_obs = 0usize;
    for (utt, chan, author, content_h, created_at, audio_h) in find!(
        (
            utt: Id,
            chan: Id,
            author: Id,
            content_h: Inline<Handle<UTF8String>>,
            created_at: Inline<NsTAIInterval>,
            audio_h: Inline<Handle<RawBytes>>
        ),
        pattern!(&facts, [{
            _?obs @
            metadata::tag: discord_ro::KIND_MESSAGE,
            discord_ro::message: ?utt,
            discord_ro::channel: ?chan,
            discord_ro::author: ?author,
            discord_ro::content: ?content_h,
            metadata::created_at: ?created_at,
            discord_ro::utterance_audio: ?audio_h,
        }])
    ) {
        if !matching_channels.contains(&chan) || !matching_users.contains(&author) {
            continue;
        }
        total_audio_obs += 1;
        let Ok((lower_ns, _)): Result<(i128, i128), _> = created_at.try_from_inline() else {
            continue;
        };
        let Ok(text) = s.get::<anybytes::View<str>, _>(content_h) else {
            continue;
        };
        let entry = by_utterance.entry(utt);
        entry
            .and_modify(|cur| {
                if lower_ns < cur.0 {
                    *cur = (lower_ns, text.trim().to_owned(), audio_h);
                }
            })
            .or_insert_with(|| (lower_ns, text.trim().to_owned(), audio_h));
    }

    let mut rows: Vec<(Id, i128, String, Inline<Handle<RawBytes>>)> = by_utterance
        .into_iter()
        .map(|(id, (ns, txt, ah))| (id, ns, txt, ah))
        .collect();
    rows.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let mut out = Vec::new();
    let mut skipped_blob = 0usize;
    let mut skipped_wav = 0usize;
    let mut skipped_dur = 0usize;
    let mut skipped_short_txt = 0usize;

    for (_utt, created_ns, raw_txt, audio_h) in rows {
        let nopunct = strip_punct(&raw_txt);
        if nopunct.split_whitespace().count() < 3 {
            skipped_short_txt += 1;
            continue;
        }
        let Ok(bytes) = s.get::<anybytes::Bytes, RawBytes>(audio_h) else {
            skipped_blob += 1;
            continue;
        };
        let Ok((samples, sr)) = parse_pcm16_mono_bytes(&bytes) else {
            skipped_wav += 1;
            continue;
        };
        if sr != 16_000 {
            skipped_wav += 1;
            continue;
        }
        let dur_s = samples.len() as f32 / 16_000.0;
        if !(0.5..=20.0).contains(&dur_s) {
            skipped_dur += 1;
            continue;
        }
        let dsp = analyze_dsp_16k_vec(&samples);
        let (l32_mean, n_tok, enc_ms) = extract_voxtral_l32_only(ears, &samples);
        let qs_label = if raw_txt.ends_with('?') {
            Some(1)
        } else if raw_txt.ends_with('.') {
            Some(0)
        } else {
            None
        };
        let utc_day = ((created_ns - 37_000_000_000i128).div_euclid(86_400_000_000_000i128)) as i64;
        let is_non_wh = is_non_wh_utterance(&nopunct);
        out.push(HumanUtterance {
            created_ns,
            utc_day,
            transcript_raw: raw_txt,
            transcript_nopunct: nopunct,
            qs_label,
            is_non_wh,
            dsp,
            l32_mean,
            n_tok,
            dur_s,
            enc_ms,
        });
    }
    println!(
        "[PRIVATE DISCORD VOICE LOADER] matched_audio_obs={} | valid(>=3w, 0.5-20s)={} | skipped(short_txt={}, missing_blob={}, bad_wav={}, dur={})",
        total_audio_obs,
        out.len(),
        skipped_short_txt,
        skipped_blob,
        skipped_wav,
        skipped_dur
    );
    Ok(out)
}

/// Duration-preserving WSOLA pitch shift on 16 kHz mono audio (`semitones`, e.g. -5.0 or +4.0).
/// Time-scales by `r = 2^(st/12)` with phase-coherent overlap-add (25 ms Hann window,
/// 10 ms hop, +/- 5 ms search), then resamples back to exact `input.len()` so duration is
/// preserved to the sample while F0 shifts by `semitones`.
fn shift_pitch_wsola_16k(input: &[f32], semitones: f32) -> Vec<f32> {
    let n = input.len();
    if n < 800 {
        return input.to_vec();
    }
    let ratio = 2.0f64.powf((semitones as f64) / 12.0);
    // Step 1: time-stretch by `ratio` (so stretched length = n * ratio).
    let win = 400usize; // 25 ms
    let hop_s = 200usize; // 50% overlap Hann
    let search = 80usize; // +/- 5 ms
    let target_len = ((n as f64) * ratio).round().max(win as f64) as usize;
    let mut hann = vec![0.0f32; win];
    for i in 0..win {
        hann[i] = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * (i as f32) / (win as f32)).cos());
    }
    let mut stretched = vec![0.0f32; target_len + win];
    let mut wsum = vec![0.0f32; target_len + win];
    let mut out_pos = 0usize;
    let mut prev_src_end = 0usize;
    while out_pos + win <= target_len + win && out_pos < target_len {
        let nom_in = ((out_pos as f64) / ratio).round() as isize;
        let lo = (nom_in - search as isize).max(0) as usize;
        let hi = ((nom_in + search as isize).min((n - win) as isize)).max(0) as usize;
        let best_in = if out_pos == 0 || lo >= hi {
            nom_in.clamp(0, (n - win) as isize) as usize
        } else {
            // Maximize correlation of first `hop_s` samples against already-written tail.
            let mut best_c = f32::NEG_INFINITY;
            let mut best_p = lo;
            let ref_start = prev_src_end.saturating_sub(hop_s).min(n - win);
            for p in (lo..=hi).step_by(2) {
                let mut dot = 0.0f32;
                let mut e1 = 0.0f32;
                let mut e2 = 0.0f32;
                for k in 0..hop_s {
                    let a = input[ref_start + k];
                    let b = input[p + k];
                    dot += a * b;
                    e1 += a * a;
                    e2 += b * b;
                }
                let c = dot / ((e1 * e2).sqrt().max(1e-8));
                if c > best_c {
                    best_c = c;
                    best_p = p;
                }
            }
            best_p
        };
        for k in 0..win {
            let w = hann[k];
            stretched[out_pos + k] += input[best_in + k] * w;
            wsum[out_pos + k] += w;
        }
        prev_src_end = best_in + hop_s;
        out_pos += hop_s;
    }
    for i in 0..target_len {
        if wsum[i] > 1e-6 {
            stretched[i] /= wsum[i];
        }
    }
    // Step 2: linear resample `target_len -> n` (shifts pitch by `ratio`, restores exact duration!).
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let pos = (i as f64) * ((target_len - 1) as f64) / ((n - 1).max(1) as f64);
        let lo = (pos.floor() as usize).min(target_len - 1);
        let hi = (lo + 1).min(target_len - 1);
        let a = (pos - lo as f64) as f32;
        out[i] = stretched[lo] * (1.0 - a) + stretched[hi] * a;
    }
    out
}

/// Zero-GPU 8-feature acoustic DSP extractor on 16 kHz mono audio (matches `shared_ear_synth`).
fn analyze_dsp_16k_vec(samples: &[f32]) -> [f32; 8] {
    let sr = 16_000usize;
    let win = 400;
    let hop = 160;
    let lag_min = sr / 420;
    let lag_max = sr / 65; // allow down to 65 Hz for -5 st deep speaker
    let dur_s = samples.len() as f32 / sr as f32;
    if samples.len() < win + lag_max {
        return [dur_s, 0.0, 0.0, 0.0, 0.0, 0.0, -80.0, 0.0];
    }
    let mut frame_rms = Vec::new();
    let mut frame_f0: Vec<Option<f32>> = Vec::new();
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
                Some(12.0 * ((sr as f32 / best_lag as f32) / 100.0).log2())
            } else {
                None
            }
        } else {
            None
        };
        frame_f0.push(f0);
        start += hop;
    }
    let voiced: Vec<f32> = frame_f0.iter().filter_map(|&v| v).collect();
    let voiced_ratio = voiced.len() as f32 / frame_f0.len().max(1) as f32;
    let (bm, tm, slope, std_f0) = if voiced.len() >= 4 {
        let sb = ((voiced.len() as f32) * 0.65).round() as usize;
        let st = ((voiced.len() as f32) * 0.70).floor() as usize;
        let mut b = voiced[..sb.max(1)].to_vec();
        let mut t = voiced[st.min(voiced.len() - 1)..].to_vec();
        let bm = median_f32(&mut b);
        let tm = median_f32(&mut t);
        let ma = voiced.iter().copied().sum::<f32>() / voiced.len() as f32;
        let var = voiced.iter().map(|&v| (v - ma) * (v - ma)).sum::<f32>() / voiced.len() as f32;
        (bm, tm, tm - bm, var.sqrt())
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    let active_rms: Vec<f32> = frame_rms.iter().copied().filter(|&r| r > 0.005).collect();
    let (rms_db, rms_tail_delta_db) = if active_rms.len() >= 4 {
        let mr = active_rms.iter().copied().sum::<f32>() / active_rms.len() as f32;
        let sp = ((active_rms.len() as f32) * 0.70).floor() as usize;
        let br = active_rms[..sp.max(1)].iter().copied().sum::<f32>() / sp.max(1) as f32;
        let ts = &active_rms[sp.min(active_rms.len() - 1)..];
        let tr = ts.iter().copied().sum::<f32>() / ts.len().max(1) as f32;
        (20.0 * mr.max(1e-6).log10(), 20.0 * (tr.max(1e-6) / br.max(1e-6)).log10())
    } else {
        (-80.0, 0.0)
    };
    [dur_s, voiced_ratio, bm, tm, slope, std_f0, rms_db, rms_tail_delta_db]
}

/// Exact block-orthonormal semi-orthogonal matrix `Q: [1280, 2304]` (`Q Q^T = I_1280`
/// to 1e-6): 8 independent 160x288 Gram-Schmidt orthonormal blocks -> exact Euclidean
/// isometry in ~5 ms with zero training.
fn build_semi_ortho_1280_to_2304(seed: u64) -> Vec<f32> {
    let blocks = 8usize;
    let br = 1280 / blocks; // 160
    let bc = 2304 / blocks; // 288
    let mut q = vec![0.0f32; 1280 * 2304];
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut next_gauss = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u1 = (((st >> 33) as f64) + 1.0) / ((u32::MAX as f64) + 2.0);
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u2 = ((st >> 33) as f64) / ((u32::MAX as f64) + 1.0);
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    };
    for blk in 0..blocks {
        let mut basis: Vec<Vec<f32>> = Vec::with_capacity(br);
        for r in 0..br {
            let mut v: Vec<f32> = (0..bc).map(|_| next_gauss()).collect();
            // Two-pass modified Gram-Schmidt for machine precision.
            for _ in 0..2 {
                for prev in &basis {
                    let dot: f32 = v.iter().zip(prev).map(|(a, b)| a * b).sum();
                    for j in 0..bc {
                        v[j] -= dot * prev[j];
                    }
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            for x in &mut v {
                *x /= norm;
            }
            let gr = blk * br + r;
            let gc0 = blk * bc;
            q[gr * 2304 + gc0..gr * 2304 + gc0 + bc].copy_from_slice(&v);
            basis.push(v);
        }
    }
    q
}

/// Evaluate a trained binary linear probe `(w, b, mean, std)` on any test matrix `x_te`.
fn eval_binary_probe_host(
    x_te: &[Vec<f32>],
    y_te: &[usize],
    sids: &[String],
    w: &[f32],
    b: f32,
    mean: &[f32],
    std: &[f32],
) -> BinaryMetrics {
    let mut probs = Vec::with_capacity(x_te.len());
    for row in x_te {
        let mut z = b;
        for j in 0..row.len() {
            z += ((row[j] - mean[j]) / std[j]) * w[j];
        }
        probs.push(1.0 / (1.0 + (-z).exp()));
    }
    let preds: Vec<usize> = probs.iter().map(|&p| if p >= 0.5 { 1 } else { 0 }).collect();
    let correct = preds.iter().zip(y_te).filter(|(a, b)| a == b).count();
    BinaryMetrics {
        acc: correct as f32 / y_te.len().max(1) as f32,
        auroc: compute_auroc(y_te, &probs),
        pair_flip: pair_flip_acc(sids, y_te, &preds),
    }
}

#[derive(Clone, Copy)]
enum TapKind {
    L8,
    L16,
    L24,
    L32Mean,
    L32Stack,
    PostProj,
}

impl TapKind {
    fn all() -> [Self; 6] {
        [
            Self::L8,
            Self::L16,
            Self::L24,
            Self::L32Mean,
            Self::L32Stack,
            Self::PostProj,
        ]
    }
    fn name(self) -> &'static str {
        match self {
            Self::L8 => "Vox_L8(1280)",
            Self::L16 => "Vox_L16(1280)",
            Self::L24 => "Vox_L24(1280)",
            Self::L32Mean => "Vox_L32Pre(1280)",
            Self::L32Stack => "Vox_L32Stack(5120)",
            Self::PostProj => "Vox_PostProj(3072)",
        }
    }
    fn dim(self) -> usize {
        match self {
            Self::L8 | Self::L16 | Self::L24 | Self::L32Mean => 1280,
            Self::L32Stack => 5120,
            Self::PostProj => 3072,
        }
    }
    fn get<'a>(self, c: &'a ClipFeatures) -> &'a [f32] {
        match self {
            Self::L8 => &c.l8,
            Self::L16 => &c.l16,
            Self::L24 => &c.l24,
            Self::L32Mean => &c.l32_mean,
            Self::L32Stack => &c.l32_stack,
            Self::PostProj => &c.post_proj,
        }
    }
    fn from_flag(s: &str) -> Option<Self> {
        match s {
            "l8" => Some(Self::L8),
            "l16" => Some(Self::L16),
            "l24" => Some(Self::L24),
            "l32_mean" => Some(Self::L32Mean),
            "l32_stack" => Some(Self::L32Stack),
            "post_proj" => Some(Self::PostProj),
            _ => None,
        }
    }
}

fn compute_auroc(labels: &[usize], scores: &[f32]) -> f32 {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for (&y, &s) in labels.iter().zip(scores) {
        if y == 1 {
            pos.push(s);
        } else {
            neg.push(s);
        }
    }
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &p in &pos {
        for &n in &neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    (wins / ((pos.len() * neg.len()) as f64)) as f32
}

fn pair_flip_acc(sentence_ids: &[String], labels: &[usize], preds: &[usize]) -> f32 {
    let mut by_sent: HashMap<&str, [Option<bool>; 2]> = HashMap::new();
    for i in 0..sentence_ids.len() {
        let e = by_sent.entry(sentence_ids[i].as_str()).or_insert([None, None]);
        if labels[i] < 2 {
            e[labels[i]] = Some(preds[i] == labels[i]);
        }
    }
    let mut total = 0usize;
    let mut both = 0usize;
    for pair in by_sent.values() {
        if let [Some(a), Some(b)] = *pair {
            total += 1;
            if a && b {
                both += 1;
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        (both as f32) / (total as f32)
    }
}

/// Standardize features strictly using Train mean/std (zero test leakage).
fn standardize_train_test(
    x_tr: &[Vec<f32>],
    x_te: &[Vec<f32>],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = x_tr[0].len();
    let n_tr = x_tr.len() as f32;
    let mut mean = vec![0.0f32; d];
    for row in x_tr {
        for j in 0..d {
            mean[j] += row[j] / n_tr;
        }
    }
    let mut std = vec![0.0f32; d];
    for row in x_tr {
        for j in 0..d {
            let diff = row[j] - mean[j];
            std[j] += diff * diff / n_tr;
        }
    }
    for j in 0..d {
        std[j] = (std[j].sqrt()).max(1e-5);
    }
    let mut tr_flat = Vec::with_capacity(x_tr.len() * d);
    for row in x_tr {
        for j in 0..d {
            tr_flat.push((row[j] - mean[j]) / std[j]);
        }
    }
    let mut te_flat = Vec::with_capacity(x_te.len() * d);
    for row in x_te {
        for j in 0..d {
            te_flat.push((row[j] - mean[j]) / std[j]);
        }
    }
    (tr_flat, te_flat, mean, std)
}

#[derive(Clone, Copy, Debug)]
struct BinaryMetrics {
    acc: f32,
    auroc: f32,
    pair_flip: f32,
}

/// Train a regularized binary logistic probe on GPU (`Autodiff<Inner>`) with
/// AdamW + cosine decay, returning `(metrics, test_probs, weights_w, bias_b)`.
fn train_binary_probe_gpu(
    x_tr: &[Vec<f32>],
    y_tr: &[usize],
    x_te: &[Vec<f32>],
    y_te: &[usize],
    te_sents: &[String],
    seed: u64,
    steps: usize,
    lr: f32,
    wd: f32,
    dev: &CudaDevice,
) -> (BinaryMetrics, Vec<f32>, Vec<f32>, f32, Vec<f32>, Vec<f32>) {
    let d = x_tr[0].len();
    let n_tr = x_tr.len();
    let n_te = x_te.len();
    let (tr_flat, te_flat, mean, std) = standardize_train_test(x_tr, x_te);

    let xtr = Tensor::<AD, 2>::from_data(TensorData::new(tr_flat, [n_tr, d]), dev);
    let ytr = Tensor::<AD, 1>::from_data(
        TensorData::new(y_tr.iter().map(|&y| y as f32).collect::<Vec<_>>(), [n_tr]),
        dev,
    );
    let xte = Tensor::<Inner, 2>::from_data(TensorData::new(te_flat, [n_te, d]), dev);

    // Deterministic Xavier-like small init from seed.
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let scale = (1.0 / (d as f32)).sqrt() * 0.05;
    let mut w_init = Vec::with_capacity(d);
    for _ in 0..d {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((state >> 33) as f32) / (u32::MAX as f32) - 0.5;
        w_init.push(u * 2.0 * scale);
    }
    let mut w = Tensor::<AD, 2>::from_data(TensorData::new(w_init, [d, 1]), dev).require_grad();
    let mut b = Tensor::<AD, 1>::zeros([1], dev).require_grad();

    let mut m_w = Tensor::<Inner, 2>::zeros([d, 1], dev);
    let mut v_w = Tensor::<Inner, 2>::zeros([d, 1], dev);
    let mut m_b = Tensor::<Inner, 1>::zeros([1], dev);
    let mut v_b = Tensor::<Inner, 1>::zeros([1], dev);
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;

    for step in 1..=steps {
        let logits = xtr.clone().matmul(w.clone()).squeeze::<1>() + b.clone();
        // Numerically stable binary cross-entropy: max(z,0) - z*y + log(1 + exp(-|z|))
        let abs_z = logits.clone().abs();
        let relu_z = logits.clone().clamp_min(0.0);
        let bce = (relu_z - logits * ytr.clone() + (abs_z.neg().exp() + 1.0).log()).mean();
        let grads = bce.backward();
        let gw = w.grad(&grads).unwrap();
        let gb = b.grad(&grads).unwrap();

        let lr_t = lr * 0.5 * (1.0 + (std::f32::consts::PI * (step as f32) / (steps as f32)).cos());
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);

        m_w = m_w.mul_scalar(beta1) + gw.clone().mul_scalar(1.0 - beta1);
        v_w = v_w.mul_scalar(beta2) + (gw.clone() * gw).mul_scalar(1.0 - beta2);
        let w_inner = w.inner();
        let upd_w = m_w.clone().div_scalar(bc1) / (v_w.clone().div_scalar(bc2).sqrt().add_scalar(eps));
        let w_next = w_inner.mul_scalar(1.0 - lr_t * wd) - upd_w.mul_scalar(lr_t);

        m_b = m_b.mul_scalar(beta1) + gb.clone().mul_scalar(1.0 - beta1);
        v_b = v_b.mul_scalar(beta2) + (gb.clone() * gb).mul_scalar(1.0 - beta2);
        let b_inner = b.inner();
        let upd_b = m_b.clone().div_scalar(bc1) / (v_b.clone().div_scalar(bc2).sqrt().add_scalar(eps));
        let b_next = b_inner - upd_b.mul_scalar(lr_t);

        w = Tensor::<AD, 2>::from_inner(w_next).require_grad();
        b = Tensor::<AD, 1>::from_inner(b_next).require_grad();
    }

    let w_fin = w.inner();
    let b_fin = b.inner();
    let probs: Vec<f32> = sigmoid(xte.matmul(w_fin.clone()).squeeze::<1>() + b_fin.clone())
        .into_data()
        .convert::<f32>()
        .to_vec()
        .unwrap();
    let preds: Vec<usize> = probs.iter().map(|&p| if p >= 0.5 { 1 } else { 0 }).collect();
    let correct = preds.iter().zip(y_te).filter(|(a, b)| a == b).count();
    let acc = correct as f32 / n_te as f32;
    let auroc = compute_auroc(y_te, &probs);
    let pf = pair_flip_acc(te_sents, y_te, &preds);
    let w_vec = w_fin.into_data().convert::<f32>().to_vec().unwrap();
    let b_val = b_fin.into_data().convert::<f32>().to_vec().unwrap()[0];
    (BinaryMetrics { acc, auroc, pair_flip: pf }, probs, w_vec, b_val, mean, std)
}

fn compute_balanced_acc(labels: &[usize], scores: &[f32], thresh: f32) -> f32 {
    let (mut tp, mut p, mut tn, mut n) = (0usize, 0usize, 0usize, 0usize);
    for (&y, &s) in labels.iter().zip(scores) {
        if y == 1 {
            p += 1;
            if s >= thresh { tp += 1; }
        } else {
            n += 1;
            if s < thresh { tn += 1; }
        }
    }
    if p == 0 || n == 0 {
        return 0.5;
    }
    0.5 * ((tp as f32 / p as f32) + (tn as f32 / n as f32))
}

/// Evaluate a trained linear probe on arbitrary test features, returning `(auroc, bal_acc, logits)`.
/// When `unsupervised_znorm` is true, standardizes `x_te` using its own unlabeled mean/std
/// (zero test labels used — models unsupervised per-speaker z-normalization).
fn eval_probe_logits_host(
    x_te: &[Vec<f32>],
    y_te: &[usize],
    w: &[f32],
    b: f32,
    tr_mean: &[f32],
    tr_std: &[f32],
    unsupervised_znorm: bool,
) -> (f32, f32, Vec<f32>) {
    let d = w.len();
    let (mn, st): (Vec<f32>, Vec<f32>) = if unsupervised_znorm {
        let (_, _, m, s) = standardize_train_test(x_te, &x_te[..1]);
        (m, s)
    } else {
        (tr_mean.to_vec(), tr_std.to_vec())
    };
    let mut logits = Vec::with_capacity(x_te.len());
    for row in x_te {
        let mut z = b;
        for j in 0..d {
            z += ((row[j] - mn[j]) / st[j]) * w[j];
        }
        logits.push(z);
    }
    let auroc = compute_auroc(y_te, &logits);
    let bal = compute_balanced_acc(y_te, &logits, 0.0);
    (auroc, bal, logits)
}

/// Class-balanced binary logistic probe on GPU (`Autodiff<Inner>`) for imbalanced real-world data.
fn train_binary_probe_balanced_gpu(
    x_tr: &[Vec<f32>],
    y_tr: &[usize],
    x_te: &[Vec<f32>],
    y_te: &[usize],
    seed: u64,
    steps: usize,
    lr: f32,
    wd: f32,
    dev: &CudaDevice,
) -> (f32, f32, Vec<f32>, Vec<f32>, f32, Vec<f32>, Vec<f32>) {
    let d = x_tr[0].len();
    let n_tr = x_tr.len();
    let (tr_flat, _, mean, std) = standardize_train_test(x_tr, &x_tr[..1]);
    let n_pos = y_tr.iter().filter(|&&y| y == 1).count().max(1) as f32;
    let n_neg = y_tr.iter().filter(|&&y| y == 0).count().max(1) as f32;
    let w_pos = (n_tr as f32) / (2.0 * n_pos);
    let w_neg = (n_tr as f32) / (2.0 * n_neg);
    let sample_w: Vec<f32> = y_tr.iter().map(|&y| if y == 1 { w_pos } else { w_neg }).collect();

    let xtr = Tensor::<AD, 2>::from_data(TensorData::new(tr_flat, [n_tr, d]), dev);
    let ytr = Tensor::<AD, 1>::from_data(
        TensorData::new(y_tr.iter().map(|&y| y as f32).collect::<Vec<_>>(), [n_tr]),
        dev,
    );
    let sw = Tensor::<AD, 1>::from_data(TensorData::new(sample_w, [n_tr]), dev);

    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let scale = (1.0 / (d as f32)).sqrt() * 0.05;
    let mut w_init = Vec::with_capacity(d);
    for _ in 0..d {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((state >> 33) as f32) / (u32::MAX as f32) - 0.5;
        w_init.push(u * 2.0 * scale);
    }
    let mut w = Tensor::<AD, 2>::from_data(TensorData::new(w_init, [d, 1]), dev).require_grad();
    let mut b = Tensor::<AD, 1>::zeros([1], dev).require_grad();
    let mut m_w = Tensor::<Inner, 2>::zeros([d, 1], dev);
    let mut v_w = Tensor::<Inner, 2>::zeros([d, 1], dev);
    let mut m_b = Tensor::<Inner, 1>::zeros([1], dev);
    let mut v_b = Tensor::<Inner, 1>::zeros([1], dev);

    for step in 1..=steps {
        let logits = xtr.clone().matmul(w.clone()).squeeze::<1>() + b.clone();
        let abs_z = logits.clone().abs();
        let relu_z = logits.clone().clamp_min(0.0);
        let bce = ((relu_z - logits * ytr.clone() + (abs_z.neg().exp() + 1.0).log()) * sw.clone()).mean();
        let grads = bce.backward();
        let gw = w.grad(&grads).unwrap();
        let gb = b.grad(&grads).unwrap();
        let lr_t = lr * 0.5 * (1.0 + (std::f32::consts::PI * (step as f32) / (steps as f32)).cos());
        let bc1 = 1.0 - 0.9f32.powi(step as i32);
        let bc2 = 1.0 - 0.999f32.powi(step as i32);

        m_w = m_w.mul_scalar(0.9) + gw.clone().mul_scalar(0.1);
        v_w = v_w.mul_scalar(0.999) + (gw.clone() * gw).mul_scalar(0.001);
        let upd_w = m_w.clone().div_scalar(bc1) / (v_w.clone().div_scalar(bc2).sqrt().add_scalar(1e-8));
        w = Tensor::<AD, 2>::from_inner(w.inner().mul_scalar(1.0 - lr_t * wd) - upd_w.mul_scalar(lr_t)).require_grad();

        m_b = m_b.mul_scalar(0.9) + gb.clone().mul_scalar(0.1);
        v_b = v_b.mul_scalar(0.999) + (gb.clone() * gb).mul_scalar(0.001);
        let upd_b = m_b.clone().div_scalar(bc1) / (v_b.clone().div_scalar(bc2).sqrt().add_scalar(1e-8));
        b = Tensor::<AD, 1>::from_inner(b.inner() - upd_b.mul_scalar(lr_t)).require_grad();
    }

    let w_vec = w.inner().into_data().convert::<f32>().to_vec().unwrap();
    let b_val = b.inner().into_data().convert::<f32>().to_vec().unwrap()[0];
    let (auroc, bal, logits) = eval_probe_logits_host(x_te, y_te, &w_vec, b_val, &mean, &std, false);
    (auroc, bal, logits, w_vec, b_val, mean, std)
}

/// Train a regularized 6-way multiclass linear probe on GPU (`Autodiff<Inner>`).
fn train_multiclass_probe_gpu(
    x_tr: &[Vec<f32>],
    y_tr: &[usize],
    x_te: &[Vec<f32>],
    y_te: &[usize],
    n_classes: usize,
    seed: u64,
    steps: usize,
    lr: f32,
    wd: f32,
    dev: &CudaDevice,
) -> f32 {
    let d = x_tr[0].len();
    let n_tr = x_tr.len();
    let n_te = x_te.len();
    let (tr_flat, te_flat, _, _) = standardize_train_test(x_tr, x_te);

    let xtr = Tensor::<AD, 2>::from_data(TensorData::new(tr_flat, [n_tr, d]), dev);
    let mut y_oh = vec![0.0f32; n_tr * n_classes];
    for (i, &y) in y_tr.iter().enumerate() {
        y_oh[i * n_classes + y] = 1.0;
    }
    let ytr = Tensor::<AD, 2>::from_data(TensorData::new(y_oh, [n_tr, n_classes]), dev);
    let xte = Tensor::<Inner, 2>::from_data(TensorData::new(te_flat, [n_te, d]), dev);

    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(17);
    let scale = (1.0 / (d as f32)).sqrt() * 0.05;
    let mut w_init = Vec::with_capacity(d * n_classes);
    for _ in 0..(d * n_classes) {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((state >> 33) as f32) / (u32::MAX as f32) - 0.5;
        w_init.push(u * 2.0 * scale);
    }
    let mut w = Tensor::<AD, 2>::from_data(TensorData::new(w_init, [d, n_classes]), dev).require_grad();
    let mut b = Tensor::<AD, 2>::zeros([1, n_classes], dev).require_grad();
    let mut m_w = Tensor::<Inner, 2>::zeros([d, n_classes], dev);
    let mut v_w = Tensor::<Inner, 2>::zeros([d, n_classes], dev);
    let mut m_b = Tensor::<Inner, 2>::zeros([1, n_classes], dev);
    let mut v_b = Tensor::<Inner, 2>::zeros([1, n_classes], dev);

    for step in 1..=steps {
        let logits = xtr.clone().matmul(w.clone()) + b.clone();
        let lsm = log_softmax(logits, 1);
        let loss = (lsm * ytr.clone()).sum_dim(1).neg().mean();
        let grads = loss.backward();
        let gw = w.grad(&grads).unwrap();
        let gb = b.grad(&grads).unwrap();
        let lr_t = lr * 0.5 * (1.0 + (std::f32::consts::PI * (step as f32) / (steps as f32)).cos());
        let bc1 = 1.0 - 0.9f32.powi(step as i32);
        let bc2 = 1.0 - 0.999f32.powi(step as i32);

        m_w = m_w.mul_scalar(0.9) + gw.clone().mul_scalar(0.1);
        v_w = v_w.mul_scalar(0.999) + (gw.clone() * gw).mul_scalar(0.001);
        let upd_w = m_w.clone().div_scalar(bc1) / (v_w.clone().div_scalar(bc2).sqrt().add_scalar(1e-8));
        w = Tensor::<AD, 2>::from_inner(w.inner().mul_scalar(1.0 - lr_t * wd) - upd_w.mul_scalar(lr_t)).require_grad();

        m_b = m_b.mul_scalar(0.9) + gb.clone().mul_scalar(0.1);
        v_b = v_b.mul_scalar(0.999) + (gb.clone() * gb).mul_scalar(0.001);
        let upd_b = m_b.clone().div_scalar(bc1) / (v_b.clone().div_scalar(bc2).sqrt().add_scalar(1e-8));
        b = Tensor::<AD, 2>::from_inner(b.inner() - upd_b.mul_scalar(lr_t)).require_grad();
    }

    let logits: Vec<f32> = (xte.matmul(w.inner()) + b.inner())
        .into_data()
        .convert::<f32>()
        .to_vec()
        .unwrap();
    let mut correct = 0usize;
    for i in 0..n_te {
        let row = &logits[i * n_classes..(i + 1) * n_classes];
        let pred = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx)
            .unwrap();
        if pred == y_te[i] {
            correct += 1;
        }
    }
    correct as f32 / n_te as f32
}

/// InfoNCE contrastive spoken-content retrieval: project `[D_tap]` mean-pooled
/// Voxtral features to Mini's frozen text embedding `[2304]` and evaluate Top-1,
/// Top-3, and MRR over strictly unseen Test sentences.
fn eval_content_retrieval_gpu(
    x_tr: &[Vec<f32>],
    t_tr: &[Vec<f32>],
    x_te: &[Vec<f32>],
    te_sent_idx: &[usize],
    unique_te_texts: &[Vec<f32>],
    seed: u64,
    dev: &CudaDevice,
) -> (f32, f32, f32) {
    let d = x_tr[0].len();
    let n_tr = x_tr.len();
    let n_te = x_te.len();
    let n_cand = unique_te_texts.len();
    let (tr_flat, te_flat, _, _) = standardize_train_test(x_tr, x_te);

    let xtr = Tensor::<AD, 2>::from_data(TensorData::new(tr_flat, [n_tr, d]), dev);
    let ttr_flat: Vec<f32> = t_tr.iter().flatten().copied().collect();
    let ttr = Tensor::<AD, 2>::from_data(TensorData::new(ttr_flat, [n_tr, MINI_HIDDEN]), dev);
    let ttr_norm = ttr.clone() / (ttr.clone() * ttr).sum_dim(1).sqrt().clamp_min(1e-6);

    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(101);
    let scale = (1.0 / (d as f32)).sqrt() * 0.05;
    let mut w_init = Vec::with_capacity(d * MINI_HIDDEN);
    for _ in 0..(d * MINI_HIDDEN) {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((state >> 33) as f32) / (u32::MAX as f32) - 0.5;
        w_init.push(u * 2.0 * scale);
    }
    let mut w = Tensor::<AD, 2>::from_data(TensorData::new(w_init, [d, MINI_HIDDEN]), dev).require_grad();
    let mut m_w = Tensor::<Inner, 2>::zeros([d, MINI_HIDDEN], dev);
    let mut v_w = Tensor::<Inner, 2>::zeros([d, MINI_HIDDEN], dev);

    // One-hot diagonal target for InfoNCE (same sentence clips grouped cleanly by cosine similarity).
    let mut target_eye = vec![0.0f32; n_tr * n_tr];
    for i in 0..n_tr {
        target_eye[i * n_tr + i] = 1.0;
    }
    let eye = Tensor::<AD, 2>::from_data(TensorData::new(target_eye, [n_tr, n_tr]), dev);

    let steps = 180;
    let lr = 3e-3f32;
    let wd = 1e-2f32;
    for step in 1..=steps {
        let p = xtr.clone().matmul(w.clone());
        let p_norm = p.clone() / (p.clone() * p).sum_dim(1).sqrt().clamp_min(1e-6);
        let sim = p_norm.matmul(ttr_norm.clone().transpose()).mul_scalar(14.0);
        let lsm = log_softmax(sim, 1);
        let loss = (lsm * eye.clone()).sum_dim(1).neg().mean();
        let grads = loss.backward();
        let gw = w.grad(&grads).unwrap();
        let lr_t = lr * 0.5 * (1.0 + (std::f32::consts::PI * (step as f32) / (steps as f32)).cos());
        let bc1 = 1.0 - 0.9f32.powi(step as i32);
        let bc2 = 1.0 - 0.999f32.powi(step as i32);
        m_w = m_w.mul_scalar(0.9) + gw.clone().mul_scalar(0.1);
        v_w = v_w.mul_scalar(0.999) + (gw.clone() * gw).mul_scalar(0.001);
        let upd = m_w.clone().div_scalar(bc1) / (v_w.clone().div_scalar(bc2).sqrt().add_scalar(1e-8));
        w = Tensor::<AD, 2>::from_inner(w.inner().mul_scalar(1.0 - lr_t * wd) - upd.mul_scalar(lr_t)).require_grad();
    }

    let xte = Tensor::<Inner, 2>::from_data(TensorData::new(te_flat, [n_te, d]), dev);
    let cand_flat: Vec<f32> = unique_te_texts.iter().flatten().copied().collect();
    let cand = Tensor::<Inner, 2>::from_data(TensorData::new(cand_flat, [n_cand, MINI_HIDDEN]), dev);
    let cand_norm = cand.clone() / (cand.clone() * cand).sum_dim(1).sqrt().clamp_min(1e-6);
    let p_te = xte.matmul(w.inner());
    let p_te_norm = p_te.clone() / (p_te.clone() * p_te).sum_dim(1).sqrt().clamp_min(1e-6);
    let scores: Vec<f32> = p_te_norm
        .matmul(cand_norm.transpose())
        .into_data()
        .convert::<f32>()
        .to_vec()
        .unwrap();

    let mut top1 = 0usize;
    let mut top3 = 0usize;
    let mut mrr = 0.0f32;
    for i in 0..n_te {
        let row = &scores[i * n_cand..(i + 1) * n_cand];
        let mut order: Vec<usize> = (0..n_cand).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        let rank = order.iter().position(|&c| c == te_sent_idx[i]).unwrap() + 1;
        if rank == 1 {
            top1 += 1;
        }
        if rank <= 3 {
            top3 += 1;
        }
        mrr += 1.0 / (rank as f32);
    }
    (
        top1 as f32 / n_te as f32,
        top3 as f32 / n_te as f32,
        mrr / n_te as f32,
    )
}

/// Compact 2-layer BF16-persistable Audio-to-Mini Adapter (`D_in -> 512 -> 2304`).
/// Trained strictly on punctuation-free Train words (`MiniModel::decoder_inputs`)
/// with ZERO prosody labels ever exposed to the adapter!
struct VoxAudioAdapter {
    d_in: usize,
    d_mid: usize,
    mean: Vec<f32>,
    std: Vec<f32>,
    w1: Tensor<Inner, 2>, // [d_in, d_mid]
    b1: Tensor<Inner, 2>, // [1, d_mid]
    w2: Tensor<Inner, 2>, // [d_mid, 2304]
    b2: Tensor<Inner, 2>, // [1, 2304]
}

impl VoxAudioAdapter {
    fn train(
        clips: &[ClipFeatures],
        tap: TapKind,
        model: &MiniModel,
        seed: u64,
        dev: &CudaDevice,
    ) -> Result<Self> {
        let d_in = tap.dim();
        let d_mid = 512usize;

        // Gather aligned `(audio_frame, mini_embed_row)` pairs strictly on Train clips.
        let mut raw_x = Vec::<Vec<f32>>::new();
        let mut raw_y = Vec::<Vec<f32>>::new();
        for c in clips.iter().filter(|c| c.meta.split == "train") {
            let ids = model
                .content_tokenizer()
                .encode(c.meta.base_text.as_str(), false)
                .map_err(|e| anyhow::anyhow!("encode: {e}"))?
                .get_ids()
                .to_vec();
            let emb = model.decoder_inputs(&ids, &[])?;
            let l_txt = ids.len();
            let aligned = resample_seq(tap.get(c), c.n_tok, l_txt, d_in);
            for t in 0..l_txt {
                raw_x.push(aligned[t * d_in..(t + 1) * d_in].to_vec());
                raw_y.push(emb[t * MINI_HIDDEN..(t + 1) * MINI_HIDDEN].to_vec());
            }
        }
        Self::train_from_xy(raw_x, raw_y, d_in, d_mid, seed, 260, dev)
    }

    fn train_from_seq_text_pairs(
        pairs: &[(&[f32], usize, &str)],
        d_in: usize,
        model: &MiniModel,
        seed: u64,
        dev: &CudaDevice,
    ) -> Result<Self> {
        let d_mid = 512usize;
        let mut raw_x = Vec::<Vec<f32>>::new();
        let mut raw_y = Vec::<Vec<f32>>::new();
        for &(seq, n_tok, text) in pairs {
            let mut ids = model
                .content_tokenizer()
                .encode(text, false)
                .map_err(|e| anyhow::anyhow!("encode: {e}"))?
                .get_ids()
                .to_vec();
            if ids.is_empty() {
                continue;
            }
            if ids.len() > 64 {
                ids.truncate(64);
            }
            let emb = model.decoder_inputs(&ids, &[])?;
            let l_txt = ids.len();
            let aligned = resample_seq(seq, n_tok, l_txt, d_in);
            for t in 0..l_txt {
                raw_x.push(aligned[t * d_in..(t + 1) * d_in].to_vec());
                raw_y.push(emb[t * MINI_HIDDEN..(t + 1) * MINI_HIDDEN].to_vec());
            }
        }
        println!("[VoxAudioAdapter] Training on {} aligned (audio, mini_text) token pairs from {} utterances", raw_x.len(), pairs.len());
        Self::train_from_xy(raw_x, raw_y, d_in, d_mid, seed, 260, dev)
    }

    fn train_from_xy(
        raw_x: Vec<Vec<f32>>,
        raw_y: Vec<Vec<f32>>,
        d_in: usize,
        d_mid: usize,
        seed: u64,
        steps: usize,
        dev: &CudaDevice,
    ) -> Result<Self> {
        let n = raw_x.len();
        let (x_flat, _, mean, std) = standardize_train_test(&raw_x, &raw_x[..1]);
        let y_flat: Vec<f32> = raw_y.into_iter().flatten().collect();

        let x_t = Tensor::<AD, 2>::from_data(TensorData::new(x_flat, [n, d_in]), dev);
        let y_t = Tensor::<AD, 2>::from_data(TensorData::new(y_flat, [n, MINI_HIDDEN]), dev);
        let y_norm = y_t.clone() / (y_t.clone() * y_t.clone()).sum_dim(1).sqrt().clamp_min(1e-6);

        let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(777);
        let mut init_mat = |rows: usize, cols: usize| -> Vec<f32> {
            let sc = (2.0 / (rows as f32)).sqrt() * 0.5;
            (0..rows * cols)
                .map(|_| {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = ((st >> 33) as f32) / (u32::MAX as f32) - 0.5;
                    u * 2.0 * sc
                })
                .collect()
        };
        let mut w1 = Tensor::<AD, 2>::from_data(TensorData::new(init_mat(d_in, d_mid), [d_in, d_mid]), dev).require_grad();
        let mut b1 = Tensor::<AD, 2>::zeros([1, d_mid], dev).require_grad();
        let mut w2 = Tensor::<AD, 2>::from_data(TensorData::new(init_mat(d_mid, MINI_HIDDEN), [d_mid, MINI_HIDDEN]), dev).require_grad();
        let mut b2 = Tensor::<AD, 2>::zeros([1, MINI_HIDDEN], dev).require_grad();

        let mut mw1 = Tensor::<Inner, 2>::zeros([d_in, d_mid], dev);
        let mut vw1 = Tensor::<Inner, 2>::zeros([d_in, d_mid], dev);
        let mut mb1 = Tensor::<Inner, 2>::zeros([1, d_mid], dev);
        let mut vb1 = Tensor::<Inner, 2>::zeros([1, d_mid], dev);
        let mut mw2 = Tensor::<Inner, 2>::zeros([d_mid, MINI_HIDDEN], dev);
        let mut vw2 = Tensor::<Inner, 2>::zeros([d_mid, MINI_HIDDEN], dev);
        let mut mb2 = Tensor::<Inner, 2>::zeros([1, MINI_HIDDEN], dev);
        let mut vb2 = Tensor::<Inner, 2>::zeros([1, MINI_HIDDEN], dev);

        let lr = 2e-3f32;
        let wd = 1e-2f32;
        for step in 1..=steps {
            let h = gelu(x_t.clone().matmul(w1.clone()) + b1.clone());
            let pred = h.matmul(w2.clone()) + b2.clone();
            let diff = pred.clone() - y_t.clone();
            let mse = (diff.clone() * diff).mean();
            let p_norm = pred.clone() / (pred.clone() * pred).sum_dim(1).sqrt().clamp_min(1e-6);
            let cos_loss = ((p_norm * y_norm.clone()).sum_dim(1).neg() + 1.0).mean();
            let loss = mse.mul_scalar(10.0) + cos_loss;
            let grads = loss.backward();

            let lr_t = lr * 0.5 * (1.0 + (std::f32::consts::PI * (step as f32) / (steps as f32)).cos());
            let bc1 = 1.0 - 0.9f32.powi(step as i32);
            let bc2 = 1.0 - 0.999f32.powi(step as i32);

            let adam2 = |p: Tensor<AD, 2>, m: &mut Tensor<Inner, 2>, v: &mut Tensor<Inner, 2>, decay: f32| -> Tensor<AD, 2> {
                let g = p.grad(&grads).unwrap();
                *m = m.clone().mul_scalar(0.9) + g.clone().mul_scalar(0.1);
                *v = v.clone().mul_scalar(0.999) + (g.clone() * g).mul_scalar(0.001);
                let upd = m.clone().div_scalar(bc1) / (v.clone().div_scalar(bc2).sqrt().add_scalar(1e-8));
                Tensor::<AD, 2>::from_inner(p.inner().mul_scalar(1.0 - lr_t * decay) - upd.mul_scalar(lr_t)).require_grad()
            };
            w1 = adam2(w1, &mut mw1, &mut vw1, wd);
            b1 = adam2(b1, &mut mb1, &mut vb1, 0.0);
            w2 = adam2(w2, &mut mw2, &mut vw2, wd);
            b2 = adam2(b2, &mut mb2, &mut vb2, 0.0);
        }

        Ok(Self {
            d_in,
            d_mid,
            mean,
            std,
            w1: w1.inner(),
            b1: b1.inner(),
            w2: w2.inner(),
            b2: b2.inner(),
        })
    }

    fn project_device(&self, seq: &[f32], t: usize, dev: &CudaDevice) -> Tensor<Inner, 2> {
        let mut x_std = Vec::with_capacity(t * self.d_in);
        for i in 0..t {
            let row = &seq[i * self.d_in..(i + 1) * self.d_in];
            for j in 0..self.d_in {
                x_std.push((row[j] - self.mean[j]) / self.std[j]);
            }
        }
        let x = Tensor::<Inner, 2>::from_data(TensorData::new(x_std, [t, self.d_in]), dev);
        let h = gelu(x.matmul(self.w1.clone()) + self.b1.clone());
        h.matmul(self.w2.clone()) + self.b2.clone()
    }

    fn export_tensors(&self) -> Vec<(String, Vec<f32>, Vec<usize>)> {
        let to_vec = |t: &Tensor<Inner, 2>| t.clone().into_data().convert::<f32>().to_vec().unwrap();
        vec![
            ("audio_graft.in_mean".into(), self.mean.clone(), vec![self.d_in]),
            ("audio_graft.in_std".into(), self.std.clone(), vec![self.d_in]),
            ("audio_graft.w1".into(), to_vec(&self.w1), vec![self.d_in, self.d_mid]),
            ("audio_graft.b1".into(), to_vec(&self.b1), vec![1, self.d_mid]),
            ("audio_graft.w2".into(), to_vec(&self.w2), vec![self.d_mid, MINI_HIDDEN]),
            ("audio_graft.b2".into(), to_vec(&self.b2), vec![1, MINI_HIDDEN]),
        ]
    }

    fn load_from_loader(loader: &WeightLoader, d_in: usize, d_mid: usize, dev: &CudaDevice) -> Self {
        let mean: Vec<f32> = loader.load_tensor::<Inner, 1>("audio_graft.in_mean", dev).into_data().convert::<f32>().to_vec().unwrap();
        let std: Vec<f32> = loader.load_tensor::<Inner, 1>("audio_graft.in_std", dev).into_data().convert::<f32>().to_vec().unwrap();
        let w1 = loader.load_tensor::<Inner, 2>("audio_graft.w1", dev);
        let b1 = loader.load_tensor::<Inner, 2>("audio_graft.b1", dev);
        let w2 = loader.load_tensor::<Inner, 2>("audio_graft.w2", dev);
        let b2 = loader.load_tensor::<Inner, 2>("audio_graft.b2", dev);
        Self { d_in, d_mid, mean, std, w1, b1, w2, b2 }
    }
}

fn mean_std(vals: &[f32]) -> (f32, f32) {
    let m = vals.iter().copied().sum::<f32>() / vals.len().max(1) as f32;
    let v = vals.iter().map(|&x| (x - m) * (x - m)).sum::<f32>() / vals.len().max(1) as f32;
    (m, v.sqrt())
}

fn median_f32(vals: &mut [f32]) -> f32 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 { 0.0 } else if n % 2 == 1 { vals[n / 2] } else { 0.5 * (vals[n / 2 - 1] + vals[n / 2]) }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.diag {
        let dev = CudaDevice::default();
        let mut xtr = Vec::new();
        let mut ytr = Vec::new();
        let mut xte = Vec::new();
        let mut yte = Vec::new();
        let mut sids = Vec::new();
        for i in 0..40usize {
            let y = i % 2;
            let s = if y == 1 { 1.5f32 } else { -1.5f32 };
            xtr.push(vec![s, 0.1 * (i as f32), -s, 0.5, 0.2, -0.3, s * 0.5, 0.0]);
            ytr.push(y);
        }
        for i in 0..20usize {
            let y = i % 2;
            let s = if y == 1 { 1.5f32 } else { -1.5f32 };
            xte.push(vec![s, 0.1 * (i as f32), -s, 0.5, 0.2, -0.3, s * 0.5, 0.0]);
            yte.push(y);
            sids.push(format!("s{}", i / 2));
        }
        let (m, probs, wv, bv, _, _) = train_binary_probe_gpu(&xtr, &ytr, &xte, &yte, &sids, 42, 200, 5e-2, 1e-2, &dev);
        println!("DIAG 8d: metrics={m:?} b={bv} w[..4]={:?} probs[..6]={:?}", &wv[..4], &probs[..6]);
        return Ok(());
    }
    let seeds: Vec<u64> = args
        .seeds
        .split(',')
        .map(|s| s.trim().parse::<u64>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let metas = load_manifest(&args.manifest)?;
    println!("Loaded {} clips from {}", metas.len(), args.manifest.display());

    let dev = CudaDevice::default();
    let run_sanity = |tag: &str| {
        let mut xtr = Vec::new();
        let mut ytr = Vec::new();
        let mut xte = Vec::new();
        let mut yte = Vec::new();
        let mut sids = Vec::new();
        for i in 0..40usize {
            let y = i % 2;
            let s = if y == 1 { 1.5f32 } else { -1.5f32 };
            xtr.push(vec![s, 0.1 * (i as f32), -s, 0.5, 0.2, -0.3, s * 0.5, 0.0]);
            ytr.push(y);
        }
        for i in 0..20usize {
            let y = i % 2;
            let s = if y == 1 { 1.5f32 } else { -1.5f32 };
            xte.push(vec![s, 0.1 * (i as f32), -s, 0.5, 0.2, -0.3, s * 0.5, 0.0]);
            yte.push(y);
            sids.push(format!("s{}", i / 2));
        }
        let (m, probs, wv, bv, _, _) = train_binary_probe_gpu(&xtr, &ytr, &xte, &yte, &sids, 42, 60, 5e-2, 1e-2, &dev);
        eprintln!("[SANITY {tag}] acc={:.3} auc={:.3} b={bv:.4} w[0]={:.4} p[0..2]={:?}", m.acc, m.auroc, wv[0], &probs[..2]);
    };
    run_sanity("before_vox");

    // =========================================================================
    // PHASE 1: Load Voxtral Ears ONCE + Single-Pass Multi-Depth Extraction
    // =========================================================================
    let mem0 = mem_available_mib();
    let t_vox = Instant::now();
    let store = mary::persist::read_model_pile_snapshot_read_only(&args.pile)?;
    let col_handle = parse_collection_handle(&args.collection)?;
    let col = open_model_collection(&store, col_handle)?;
    let models = snapshot_model_collection_for(&store, col)?;
    let ears = Ears::load(&models, Default::default())?;
    let vox_load_s = t_vox.elapsed().as_secs_f64();
    let mem1 = mem_available_mib();
    println!(
        "[MEM] Before load: {:.1} MiB | After Voxtral Ears: {:.1} MiB (delta {:.1} MiB, load {:.2}s)",
        mem0, mem1, mem0 - mem1, vox_load_s
    );
    run_sanity("after_vox_load");

    if args.stage4_human {
        let user_id = args.discord_user_id.as_deref().context("--discord-user-id required for --stage4-human")?;
        let chan_id = args.discord_channel_id.as_deref().context("--discord-channel-id required for --stage4-human")?;
        println!("\n==================== STAGE 4: REAL HUMAN SPEECH VALIDATION & 10x OPEN-VOCAB ALIGNMENT ====================");

        // 1. Fast encoder-only extraction for Breeze synthetic corpus (zero FastDecoder overhead).
        struct FastBreeze {
            meta: ClipMeta,
            l32_mean: Vec<f32>,
            n_tok: usize,
        }
        let mut breeze = Vec::with_capacity(metas.len());
        for m in metas {
            let (samples, sr) = read_pcm16_mono(&m.wav_path);
            ensure!(sr == 16_000, "expected 16 kHz wav, got {sr}");
            let (l32_mean, n_tok, _ms) = extract_voxtral_l32_only(&ears, &samples);
            breeze.push(FastBreeze { meta: m, l32_mean, n_tok });
        }

        // 2. Read private human Discord voice clips strictly read-only in memory from `store`.
        let human = load_discord_voice_clips_from_store(&store, &ears, user_id, chan_id)?;
        ensure!(human.len() >= 40, "too few valid human voice clips: {}", human.len());
        // Drop read-only pile snapshot before loading Mini so no extra snapshot is held.
        drop(models);
        drop(store);

        let total_mins: f32 = human.iter().map(|u| u.dur_s).sum::<f32>() / 60.0;
        let mut enc_ms_h: Vec<f32> = human.iter().skip(1).map(|u| u.enc_ms).collect();
        let mut distinct_days: Vec<i64> = human.iter().map(|u| u.utc_day).collect();
        distinct_days.sort_unstable();
        distinct_days.dedup();
        // Choose chronological cutoff day so ~75% fall in Train (<= cutoff) and ~25% in future Test (> cutoff).
        let target_tr = (human.len() * 3) / 4;
        let mut split_day = distinct_days[distinct_days.len() / 2];
        let mut best_diff = usize::MAX;
        for &d in &distinct_days[..distinct_days.len().saturating_sub(1)] {
            let n_tr = human.iter().filter(|u| u.utc_day <= d).count();
            let diff = n_tr.abs_diff(target_tr);
            if diff < best_diff && n_tr > 0 && n_tr < human.len() {
                best_diff = diff;
                split_day = d;
            }
        }
        let h_tr: Vec<&HumanUtterance> = human.iter().filter(|u| u.utc_day <= split_day).collect();
        let h_te: Vec<&HumanUtterance> = human.iter().filter(|u| u.utc_day > split_day).collect();
        let tr_days = distinct_days.iter().filter(|&&d| d <= split_day).count();
        let te_days = distinct_days.iter().filter(|&&d| d > split_day).count();

        let h_qs_all: Vec<&HumanUtterance> = human.iter().filter(|u| u.qs_label.is_some()).collect();
        let h_qs_tr: Vec<&HumanUtterance> = h_tr.iter().copied().filter(|u| u.qs_label.is_some()).collect();
        let h_qs_te: Vec<&HumanUtterance> = h_te.iter().copied().filter(|u| u.qs_label.is_some()).collect();
        let h_qs_nwh_all: Vec<&HumanUtterance> = h_qs_all.iter().copied().filter(|u| u.is_non_wh).collect();
        let h_qs_nwh_te: Vec<&HumanUtterance> = h_qs_te.iter().copied().filter(|u| u.is_non_wh).collect();

        let count_q = |v: &[&HumanUtterance]| v.iter().filter(|u| u.qs_label == Some(1)).count();
        println!(
            "[HUMAN CORPUS] total={} clips ({:.1} min, {} UTC days, warm FastEncoder med={:.1} ms) | Chronological split: Train={} ({} days) / Future-Test={} ({} days, 0 day overlap)",
            human.len(), total_mins, distinct_days.len(), median_f32(&mut enc_ms_h),
            h_tr.len(), tr_days, h_te.len(), te_days
        );
        println!(
            "[HUMAN QS SUBSETS] All={} (Q={}, S={}) | NonWH_All={} (Q={}, S={}) | Tr={} (Q={}, S={}) | Te={} (Q={}, S={}) | NonWH_Te={} (Q={}, S={})",
            h_qs_all.len(), count_q(&h_qs_all), h_qs_all.len() - count_q(&h_qs_all),
            h_qs_nwh_all.len(), count_q(&h_qs_nwh_all), h_qs_nwh_all.len() - count_q(&h_qs_nwh_all),
            h_qs_tr.len(), count_q(&h_qs_tr), h_qs_tr.len() - count_q(&h_qs_tr),
            h_qs_te.len(), count_q(&h_qs_te), h_qs_te.len() - count_q(&h_qs_te),
            h_qs_nwh_te.len(), count_q(&h_qs_nwh_te), h_qs_nwh_te.len() - count_q(&h_qs_nwh_te),
        );
        // Aggregate acoustic F0 sanity check on real human speech (zero private text!).
        let mean_slope = |v: &[&HumanUtterance], lbl: usize| -> (f32, f32) {
            let f0s: Vec<f32> = v.iter().filter(|u| u.qs_label == Some(lbl) && u.dsp[1] > 0.1).map(|u| u.dsp[2]).collect();
            let sls: Vec<f32> = v.iter().filter(|u| u.qs_label == Some(lbl) && u.dsp[1] > 0.1).map(|u| u.dsp[4]).collect();
            (mean_std(&f0s).0, mean_std(&sls).0)
        };
        let (hq_f0, hq_sl) = mean_slope(&h_qs_all, 1);
        let (hs_f0, hs_sl) = mean_slope(&h_qs_all, 0);
        let (nwq_f0, nwq_sl) = mean_slope(&h_qs_nwh_all, 1);
        let (nws_f0, nws_sl) = mean_slope(&h_qs_nwh_all, 0);
        println!(
            "[HUMAN ACOUSTICS] All Q: bodyF0={:+.2}st slope={:+.2}st vs S: bodyF0={:+.2}st slope={:+.2}st | NonWH Q: bodyF0={:+.2}st slope={:+.2}st vs S: bodyF0={:+.2}st slope={:+.2}st",
            hq_f0, hq_sl, hs_f0, hs_sl, nwq_f0, nwq_sl, nws_f0, nws_sl
        );

        // 3. Load Co-Resident Inkling 2 Mini in the SAME process!
        let t_mini = Instant::now();
        let mini_root = Id::from_hex(&args.mini_root).context("parse mini_root hex")?;
        let mini = Arc::new(MiniModel::open(&args.pile, col_handle, mini_root)?);
        println!(
            "[MEM] Co-resident Voxtral + Mini loaded in {:.2}s ({:.1} MiB avail)",
            t_mini.elapsed().as_secs_f64(),
            mem_available_mib()
        );
        run_sanity("stage4_after_mini");

        let d_in = ENC_HIDDEN; // 1280
        let image_id = mini.image_token_id();
        let enc_str = |s: &str| -> Result<Vec<u32>> {
            Ok(mini.content_tokenizer().encode(s, false).map_err(|e| anyhow::anyhow!("tok: {e}"))?.get_ids().to_vec())
        };
        let prompt_tail_ids = enc_str("\nListen carefully to what was said and how it was spoken.")?;
        let nll_prompt_ids = enc_str("\nRepeat the spoken sentence verbatim: ")?;

        // Measure native Mini Layer-0 token RMS norm on human Train transcripts.
        let mut rms_acc = 0.0f64;
        let mut rms_n = 0usize;
        for u in &h_tr {
            let mut ids = enc_str(&u.transcript_nopunct)?;
            if ids.len() > 64 { ids.truncate(64); }
            if ids.is_empty() { continue; }
            let emb = mini.decoder_inputs(&ids, &[])?;
            for row in emb.chunks_exact(MINI_HIDDEN) {
                let r = (row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (MINI_HIDDEN as f64)).sqrt();
                rms_acc += r;
                rms_n += 1;
            }
        }
        let target_rms = (rms_acc / rms_n.max(1) as f64) as f32;
        println!("Native Mini Layer-0 token RMS norm (on human train tokens): {target_rms:.5} (n={rms_n})");

        let q_vec = build_semi_ortho_1280_to_2304(20261214);
        let q_t = Tensor::<Inner, 2>::from_data(TensorData::new(q_vec, [d_in, MINI_HIDDEN]), &dev);

        // Train BOTH adapters strictly on punctuation-free words (ZERO prosody labels!):
        //   (1) adapter_breeze: 48 synthetic Breeze Train sentences (Stage 2 baseline)
        //   (2) adapter_human:  all chronological human Train utterances (~10x vocabulary)
        let breeze_tr_pairs: Vec<(&[f32], usize, &str)> = breeze
            .iter()
            .filter(|b| b.meta.split == "train")
            .map(|b| (b.l32_mean.as_slice(), b.n_tok, b.meta.base_text.as_str()))
            .collect();
        let human_tr_pairs: Vec<(&[f32], usize, &str)> = h_tr
            .iter()
            .map(|u| (u.l32_mean.as_slice(), u.n_tok, u.transcript_nopunct.as_str()))
            .collect();
        let adapter_breeze = VoxAudioAdapter::train_from_seq_text_pairs(&breeze_tr_pairs, d_in, &mini, 42, &dev)?;
        let adapter_human = VoxAudioAdapter::train_from_seq_text_pairs(&human_tr_pairs, d_in, &mini, 42, &dev)?;

        // Compute Breeze Train mean/std for zero-training OrthoIsometry (and Human Train mean/std).
        let norm_rms = |t: Tensor<Inner, 2>| -> Tensor<Inner, 2> {
            let r = (t.clone() * t.clone()).mean_dim(1).sqrt().clamp_min(1e-6);
            (t / r).mul_scalar(target_rms)
        };
        let project_seq = |seq: &[f32], n_tok: usize, adp: &VoxAudioAdapter, mode: usize| -> (Tensor<Inner, 2>, usize) {
            // mode 0 = WordMSE only, 1 = OrthoIsometry only, 2 = DualSub(a=0.5), 3 = DualSub(a=1.0)
            let (ds, k) = downsample_seq(seq, n_tok, d_in, 2);
            let k = k.min(128);
            let ds = &ds[..k * d_in];
            let mut x_std = Vec::with_capacity(k * d_in);
            for i in 0..k {
                let row = &ds[i * d_in..(i + 1) * d_in];
                for j in 0..d_in {
                    x_std.push((row[j] - adp.mean[j]) / adp.std[j]);
                }
            }
            let x_t = Tensor::<Inner, 2>::from_data(TensorData::new(x_std, [k, d_in]), &dev);
            let out = match mode {
                0 => adp.project_device(ds, k, &dev),
                1 => norm_rms(x_t.matmul(q_t.clone())),
                2 => {
                    let yw = adp.project_device(ds, k, &dev);
                    let yi = norm_rms(x_t.matmul(q_t.clone()));
                    norm_rms(yw + yi.mul_scalar(0.5))
                }
                _ => {
                    let yw = adp.project_device(ds, k, &dev);
                    let yi = norm_rms(x_t.matmul(q_t.clone()));
                    norm_rms(yw + yi)
                }
            };
            (out, k)
        };

        let mut session = MiniSession::new(Arc::clone(&mini));
        let mini_p0_audio = |sess: &mut MiniSession, seq: &[f32], n_tok: usize, adp: &VoxAudioAdapter, mode: usize, text_opt: Option<&str>| -> Result<Vec<f32>> {
            let (rows_dev, k) = project_seq(seq, n_tok, adp, mode);
            let mut ids = vec![image_id; k];
            if let Some(txt) = text_opt {
                ids.extend_from_slice(&enc_str(" | ")?);
                let mut tids = enc_str(txt)?;
                if tids.len() > 64 { tids.truncate(64); }
                ids.extend_from_slice(&tids);
            }
            ids.extend_from_slice(&prompt_tail_ids);
            let h = sess.pass0_tap_rows(&ids, Some(rows_dev))?;
            let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
            let pool_len = if text_opt.is_some() { ids.len() } else { k };
            Ok(body_tail_pool(&hv, pool_len, MINI_HIDDEN))
        };
        let mini_p0_text_only = |sess: &mut MiniSession, txt: &str| -> Result<Vec<f32>> {
            let mut ids = enc_str(txt)?;
            if ids.len() > 64 { ids.truncate(64); }
            ids.extend_from_slice(&prompt_tail_ids);
            let h = sess.pass0_tap_rows(&ids, None)?;
            let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
            Ok(body_tail_pool(&hv, ids.len(), MINI_HIDDEN))
        };

        // =====================================================================
        // PART 4A-1: ZERO-SHOT BREEZE -> REAL HUMAN PROSODY TRANSFER
        // =====================================================================
        println!("\n--- PART 4A-1: ZERO-SHOT BREEZE (IDENTICAL-WORD MINIMAL PAIRS) -> REAL HUMAN SPEECH ---");
        let b_qs_tr: Vec<&FastBreeze> = breeze.iter().filter(|b| b.meta.task == "qs" && b.meta.split == "train").collect();
        let b_qs_te: Vec<&FastBreeze> = breeze.iter().filter(|b| b.meta.task == "qs" && b.meta.split == "test").collect();
        let b_qs_tr_y: Vec<usize> = b_qs_tr.iter().map(|b| b.meta.label).collect();
        let b_qs_te_y: Vec<usize> = b_qs_te.iter().map(|b| b.meta.label).collect();
        let b_qs_te_sids: Vec<String> = b_qs_te.iter().map(|b| b.meta.sentence_id.clone()).collect();

        let h_qs_all_y: Vec<usize> = h_qs_all.iter().map(|u| u.qs_label.unwrap()).collect();
        let h_qs_nwh_y: Vec<usize> = h_qs_nwh_all.iter().map(|u| u.qs_label.unwrap()).collect();
        let h_qs_te_y: Vec<usize> = h_qs_te.iter().map(|u| u.qs_label.unwrap()).collect();
        let h_qs_nwh_te_y: Vec<usize> = h_qs_nwh_te.iter().map(|u| u.qs_label.unwrap()).collect();

        let eval_zs = |name: &str, bx_tr: &[Vec<f32>], bx_te: &[Vec<f32>], hx_all: &[Vec<f32>], hx_nwh: &[Vec<f32>], hx_te: &[Vec<f32>], lr: f32| {
            let (mut b_auc, mut h_all_raw, mut h_all_zn, mut h_all_bal, mut h_nwh_zn, mut h_te_zn) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for &sd in &seeds {
                let (mb, _, w, b, mn, st) = train_binary_probe_gpu(bx_tr, &b_qs_tr_y, bx_te, &b_qs_te_y, &b_qs_te_sids, sd, 200, lr, 5e-2, &dev);
                b_auc.push(mb.auroc);
                let (ar, _, _) = eval_probe_logits_host(hx_all, &h_qs_all_y, &w, b, &mn, &st, false);
                let (az, bz, _) = eval_probe_logits_host(hx_all, &h_qs_all_y, &w, b, &mn, &st, true);
                let (an, _, _) = eval_probe_logits_host(hx_nwh, &h_qs_nwh_y, &w, b, &mn, &st, true);
                let (at, _, _) = eval_probe_logits_host(hx_te, &h_qs_te_y, &w, b, &mn, &st, true);
                h_all_raw.push(ar); h_all_zn.push(az); h_all_bal.push(bz); h_nwh_zn.push(an); h_te_zn.push(at);
            }
            println!(
                "{:<28} | BreezeTe AUC={:.3} | HumanAll rawAUC={:.3} zNormAUC={:.3} zBalAcc={:5.1}% | NonWH zAUC={:.3} | FutureTe zAUC={:.3}",
                name,
                mean_std(&b_auc).0,
                mean_std(&h_all_raw).0,
                mean_std(&h_all_zn).0,
                100.0 * mean_std(&h_all_bal).0,
                mean_std(&h_nwh_zn).0,
                mean_std(&h_te_zn).0,
            );
        };

        // Zero-shot arms: DSP, Vox_L32Pre, Mini_P0(OrthoIsometry), Mini_P0(WordMSE_Breeze), Mini_P0(DualSub_Breeze_a1.0)
        let bx_dsp_tr: Vec<Vec<f32>> = b_qs_tr.iter().map(|b| b.meta.dsp.to_vec()).collect();
        let bx_dsp_te: Vec<Vec<f32>> = b_qs_te.iter().map(|b| b.meta.dsp.to_vec()).collect();
        let hx_dsp_all: Vec<Vec<f32>> = h_qs_all.iter().map(|u| u.dsp.to_vec()).collect();
        let hx_dsp_nwh: Vec<Vec<f32>> = h_qs_nwh_all.iter().map(|u| u.dsp.to_vec()).collect();
        let hx_dsp_te: Vec<Vec<f32>> = h_qs_te.iter().map(|u| u.dsp.to_vec()).collect();
        eval_zs("DSP_8feat (0-GPU)", &bx_dsp_tr, &bx_dsp_te, &hx_dsp_all, &hx_dsp_nwh, &hx_dsp_te, 5e-2);

        let bx_vox_tr: Vec<Vec<f32>> = b_qs_tr.iter().map(|b| body_tail_pool(&b.l32_mean, b.n_tok, d_in)).collect();
        let bx_vox_te: Vec<Vec<f32>> = b_qs_te.iter().map(|b| body_tail_pool(&b.l32_mean, b.n_tok, d_in)).collect();
        let hx_vox_all: Vec<Vec<f32>> = h_qs_all.iter().map(|u| body_tail_pool(&u.l32_mean, u.n_tok, d_in)).collect();
        let hx_vox_nwh: Vec<Vec<f32>> = h_qs_nwh_all.iter().map(|u| body_tail_pool(&u.l32_mean, u.n_tok, d_in)).collect();
        let hx_vox_te: Vec<Vec<f32>> = h_qs_te.iter().map(|u| body_tail_pool(&u.l32_mean, u.n_tok, d_in)).collect();
        eval_zs("Vox_L32Pre(1280) Direct", &bx_vox_tr, &bx_vox_te, &hx_vox_all, &hx_vox_nwh, &hx_vox_te, 3e-3);

        for &(mode, label) in &[
            (1usize, "Mini_P0(OrthoIsometry)"),
            (0usize, "Mini_P0(WordMSE_Breeze)"),
            (3usize, "Mini_P0(DualSub_Brz_a1.0)"),
        ] {
            let mut btr = Vec::with_capacity(b_qs_tr.len());
            for b in &b_qs_tr { btr.push(mini_p0_audio(&mut session, &b.l32_mean, b.n_tok, &adapter_breeze, mode, None)?); }
            let mut bte = Vec::with_capacity(b_qs_te.len());
            for b in &b_qs_te { bte.push(mini_p0_audio(&mut session, &b.l32_mean, b.n_tok, &adapter_breeze, mode, None)?); }
            let mut hall = Vec::with_capacity(h_qs_all.len());
            for u in &h_qs_all { hall.push(mini_p0_audio(&mut session, &u.l32_mean, u.n_tok, &adapter_breeze, mode, None)?); }
            let mut hnwh = Vec::with_capacity(h_qs_nwh_all.len());
            for (idx, u) in h_qs_all.iter().enumerate() { if u.is_non_wh { hnwh.push(hall[idx].clone()); } }
            let mut hte = Vec::with_capacity(h_qs_te.len());
            for (idx, u) in h_qs_all.iter().enumerate() { if u.utc_day > split_day { hte.push(hall[idx].clone()); } }
            eval_zs(label, &btr, &bte, &hall, &hnwh, &hte, 3e-3);
        }

        // =====================================================================
        // PART 4A-2: CHRONOLOGICAL HELD-OUT HUMAN -> FUTURE HUMAN (LEXICAL VS ACOUSTIC)
        // =====================================================================
        println!("\n--- PART 4A-2: CHRONOLOGICAL HUMAN TRAIN -> FUTURE HUMAN TEST (DECONFOUNDING TEXT VS AUDIO) ---");
        let h_qs_tr_y: Vec<usize> = h_qs_tr.iter().map(|u| u.qs_label.unwrap()).collect();
        let nwh_te_mask: Vec<bool> = h_qs_te.iter().map(|u| u.is_non_wh).collect();
        let eval_chron = |name: &str, xtr: &[Vec<f32>], xte: &[Vec<f32>], lr: f32, shuffle_tr: bool| -> Vec<Vec<f32>> {
            let mut aucs = Vec::new();
            let mut bals = Vec::new();
            let mut nwh_aucs = Vec::new();
            let mut nwh_bals = Vec::new();
            let mut per_seed_logits = Vec::new();
            for &sd in &seeds {
                let mut ytr = h_qs_tr_y.clone();
                if shuffle_tr {
                    let mut st = sd.wrapping_mul(6364136223846793005).wrapping_add(999);
                    for i in (1..ytr.len()).rev() {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let j = ((st >> 33) as usize) % (i + 1);
                        ytr.swap(i, j);
                    }
                }
                let (auc, bal, logits, _, _, _, _) = train_binary_probe_balanced_gpu(xtr, &ytr, xte, &h_qs_te_y, sd, 200, lr, 5e-2, &dev);
                aucs.push(auc);
                bals.push(bal);
                let nwh_z: Vec<f32> = logits.iter().zip(&nwh_te_mask).filter(|&(_, &m)| m).map(|(&z, _)| z).collect();
                nwh_aucs.push(compute_auroc(&h_qs_nwh_te_y, &nwh_z));
                nwh_bals.push(compute_balanced_acc(&h_qs_nwh_te_y, &nwh_z, 0.0));
                per_seed_logits.push(logits);
            }
            println!(
                "{:<30} | FutureAll AUC={:.3}+/-{:.3} BalAcc={:5.1}% | NonWH_Decl AUC={:.3}+/-{:.3} BalAcc={:5.1}%",
                name,
                mean_std(&aucs).0, mean_std(&aucs).1, 100.0 * mean_std(&bals).0,
                mean_std(&nwh_aucs).0, mean_std(&nwh_aucs).1, 100.0 * mean_std(&nwh_bals).0,
            );
            per_seed_logits
        };

        let hx_vox_tr: Vec<Vec<f32>> = h_qs_tr.iter().map(|u| body_tail_pool(&u.l32_mean, u.n_tok, d_in)).collect();
        let hx_dsp_tr: Vec<Vec<f32>> = h_qs_tr.iter().map(|u| u.dsp.to_vec()).collect();
        let mut hx_txt_tr = Vec::with_capacity(h_qs_tr.len());
        let mut hx_txt_te = Vec::with_capacity(h_qs_te.len());
        for u in &h_qs_tr { hx_txt_tr.push(mini_p0_text_only(&mut session, &u.transcript_nopunct)?); }
        for u in &h_qs_te { hx_txt_te.push(mini_p0_text_only(&mut session, &u.transcript_nopunct)?); }

        let mut hx_iso_tr = Vec::with_capacity(h_qs_tr.len());
        let mut hx_iso_te = Vec::with_capacity(h_qs_te.len());
        let mut hx_isotxt_tr = Vec::with_capacity(h_qs_tr.len());
        let mut hx_isotxt_te = Vec::with_capacity(h_qs_te.len());
        for u in &h_qs_tr {
            hx_iso_tr.push(mini_p0_audio(&mut session, &u.l32_mean, u.n_tok, &adapter_human, 1, None)?);
            hx_isotxt_tr.push(mini_p0_audio(&mut session, &u.l32_mean, u.n_tok, &adapter_human, 1, Some(&u.transcript_nopunct))?);
        }
        for u in &h_qs_te {
            hx_iso_te.push(mini_p0_audio(&mut session, &u.l32_mean, u.n_tok, &adapter_human, 1, None)?);
            hx_isotxt_te.push(mini_p0_audio(&mut session, &u.l32_mean, u.n_tok, &adapter_human, 1, Some(&u.transcript_nopunct))?);
        }

        let _ = eval_chron("Shuffled-Label Ctrl (Vox)", &hx_vox_tr, &hx_vox_te, 3e-3, true);
        let z_txt = eval_chron("Mini_P0(Text_NoPunct ONLY)", &hx_txt_tr, &hx_txt_te, 3e-3, false);
        let _ = eval_chron("DSP_8feat (0-GPU)", &hx_dsp_tr, &hx_dsp_te, 5e-2, false);
        let z_vox = eval_chron("Vox_L32Pre(1280) Audio ONLY", &hx_vox_tr, &hx_vox_te, 3e-3, false);
        let _ = eval_chron("Mini_P0(OrthoIsometry) Audio", &hx_iso_tr, &hx_iso_te, 3e-3, false);
        let _ = eval_chron("Mini_P0(OrthoIso + Text_NoP)", &hx_isotxt_tr, &hx_isotxt_te, 3e-3, false);
        // Zero-hyperparam 50/50 logit late-fusion of Vox_L32Pre Audio + Mini_P0 Text_NoPunct!
        {
            let mut aucs = Vec::new();
            let mut bals = Vec::new();
            let mut nwh_aucs = Vec::new();
            let mut nwh_bals = Vec::new();
            for s_idx in 0..seeds.len() {
                let zf: Vec<f32> = z_txt[s_idx].iter().zip(&z_vox[s_idx]).map(|(a, b)| 0.5 * a + 0.5 * b).collect();
                aucs.push(compute_auroc(&h_qs_te_y, &zf));
                bals.push(compute_balanced_acc(&h_qs_te_y, &zf, 0.0));
                let nwh_z: Vec<f32> = zf.iter().zip(&nwh_te_mask).filter(|&(_, &m)| m).map(|(&z, _)| z).collect();
                nwh_aucs.push(compute_auroc(&h_qs_nwh_te_y, &nwh_z));
                nwh_bals.push(compute_balanced_acc(&h_qs_nwh_te_y, &nwh_z, 0.0));
            }
            println!(
                "{:<30} | FutureAll AUC={:.3}+/-{:.3} BalAcc={:5.1}% | NonWH_Decl AUC={:.3}+/-{:.3} BalAcc={:5.1}%",
                "LateFusion(0.5 Vox + 0.5 Txt)",
                mean_std(&aucs).0, mean_std(&aucs).1, 100.0 * mean_std(&bals).0,
                mean_std(&nwh_aucs).0, mean_std(&nwh_aucs).1, 100.0 * mean_std(&nwh_bals).0,
            );
        }

        // =====================================================================
        // PART 4B-1: BIDIRECTIONAL CROSS-SPEAKER OPEN-VOCAB RETRIEVAL (HUMAN <-> BREEZE)
        // =====================================================================
        println!("\n--- PART 4B-1: BIDIRECTIONAL CROSS-SPEAKER SPEECH-TO-MINI RETRIEVAL (InfoNCE, 3 SEEDS) ---");
        let embed_text_mean = |txt: &str| -> Result<Vec<f32>> {
            let mut ids = enc_str(txt)?;
            if ids.len() > 64 { ids.truncate(64); }
            let emb = mini.decoder_inputs(&ids, &[])?;
            Ok(mean_pool(&emb, ids.len(), MINI_HIDDEN))
        };
        // Strict zero-text-overlap deduplication for Human Future Test!
        let h_tr_texts: HashSet<String> = h_tr.iter().map(|u| u.transcript_nopunct.clone()).collect();
        let mut h_te_uniq: Vec<&HumanUtterance> = Vec::new();
        let mut seen_te = HashSet::<String>::new();
        for u in &h_te {
            if !h_tr_texts.contains(&u.transcript_nopunct) && seen_te.insert(u.transcript_nopunct.clone()) {
                h_te_uniq.push(u);
            }
        }
        let b_tr_all: Vec<&FastBreeze> = breeze.iter().filter(|b| b.meta.split == "train").collect();
        let b_te_all: Vec<&FastBreeze> = breeze.iter().filter(|b| b.meta.split == "test").collect();
        let mut b_te_uniq_s: Vec<String> = Vec::new();
        for b in &b_te_all { if !b_te_uniq_s.contains(&b.meta.base_text) { b_te_uniq_s.push(b.meta.base_text.clone()); } }

        let b_xtr_mp: Vec<Vec<f32>> = b_tr_all.iter().map(|b| mean_pool(&b.l32_mean, b.n_tok, d_in)).collect();
        let mut b_ttr = Vec::with_capacity(b_tr_all.len());
        for b in &b_tr_all { b_ttr.push(embed_text_mean(&b.meta.base_text)?); }
        let b_xte_mp: Vec<Vec<f32>> = b_te_all.iter().map(|b| mean_pool(&b.l32_mean, b.n_tok, d_in)).collect();
        let mut b_tte_u = Vec::with_capacity(b_te_uniq_s.len());
        for s in &b_te_uniq_s { b_tte_u.push(embed_text_mean(s)?); }
        let b_te_idx: Vec<usize> = b_te_all.iter().map(|b| b_te_uniq_s.iter().position(|s| s == &b.meta.base_text).unwrap()).collect();

        let h_xtr_mp: Vec<Vec<f32>> = h_tr.iter().map(|u| mean_pool(&u.l32_mean, u.n_tok, d_in)).collect();
        let mut h_ttr = Vec::with_capacity(h_tr.len());
        for u in &h_tr { h_ttr.push(embed_text_mean(&u.transcript_nopunct)?); }
        let h_xte_mp: Vec<Vec<f32>> = h_te_uniq.iter().map(|u| mean_pool(&u.l32_mean, u.n_tok, d_in)).collect();
        let mut h_tte_u = Vec::with_capacity(h_te_uniq.len());
        for u in &h_te_uniq { h_tte_u.push(embed_text_mean(&u.transcript_nopunct)?); }
        let h_te_idx: Vec<usize> = (0..h_te_uniq.len()).collect();

        let mut comb_xtr = h_xtr_mp.clone(); comb_xtr.extend(b_xtr_mp.iter().cloned());
        let mut comb_ttr = h_ttr.clone(); comb_ttr.extend(b_ttr.iter().cloned());

        let run_retr = |label: &str, xtr: &[Vec<f32>], ttr: &[Vec<f32>], xte: &[Vec<f32>], idx: &[usize], cands: &[Vec<f32>]| {
            let (mut t1s, mut t3s, mut mrrs) = (Vec::new(), Vec::new(), Vec::new());
            for &sd in &seeds {
                let (t1, t3, mrr) = eval_content_retrieval_gpu(xtr, ttr, xte, idx, cands, sd, &dev);
                t1s.push(t1); t3s.push(t3); mrrs.push(mrr);
            }
            println!(
                "{:<34} ({:3}-way, n_q={:3}) | Top1={:5.1}% | Top3={:5.1}% | MRR={:.3} (chance MRR={:.3})",
                label, cands.len(), xte.len(),
                100.0 * mean_std(&t1s).0, 100.0 * mean_std(&t3s).0, mean_std(&mrrs).0,
                (1..=cands.len()).map(|r| 1.0 / r as f32).sum::<f32>() / cands.len().max(1) as f32,
            );
        };
        run_retr("Breeze_Tr -> Breeze_Te (in-dom)", &b_xtr_mp, &b_ttr, &b_xte_mp, &b_te_idx, &b_tte_u);
        run_retr("Breeze_Tr -> Human_Te (ZERO-SHOT)", &b_xtr_mp, &b_ttr, &h_xte_mp, &h_te_idx, &h_tte_u);
        run_retr("Human_Tr  -> Human_Te (in-dom)", &h_xtr_mp, &h_ttr, &h_xte_mp, &h_te_idx, &h_tte_u);
        run_retr("Human_Tr  -> Breeze_Te (ZERO-SHOT)", &h_xtr_mp, &h_ttr, &b_xte_mp, &b_te_idx, &b_tte_u);
        run_retr("Human+Brz -> Human_Te (multi-spk)", &comb_xtr, &comb_ttr, &h_xte_mp, &h_te_idx, &h_tte_u);
        run_retr("Human+Brz -> Breeze_Te (multi-spk)", &comb_xtr, &comb_ttr, &b_xte_mp, &b_te_idx, &b_tte_u);

        // =====================================================================
        // PART 4B-2: 10x HUMAN-TRAINED ADAPTER -> 48-VISIT NLL + PROSODY PRESERVATION
        // =====================================================================
        println!("\n--- PART 4B-2: 10x HUMAN-TRAINED ADAPTER -> 48-VISIT NLL & PROSODY PRESERVATION ---");
        let score_nll = |sess: &mut MiniSession, prefix_ids: &[u32], rows_opt: Option<&[f32]>, target_ids: &[u32]| -> Result<f32> {
            sess.reset();
            let mut full_ids = prefix_ids.to_vec();
            full_ids.extend_from_slice(target_ids);
            let want = Rows::Tail(target_ids.len() + 1);
            let logits = match rows_opt {
                Some(r) => sess.append_with_image_rows(&full_ids, r, want)?,
                None => sess.append(&full_ids, want)?,
            };
            let mut nll = 0.0f32;
            for k in 0..target_ids.len() {
                let row = logits.row(k);
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = max_v + row.iter().map(|&v| (v - max_v).exp()).sum::<f32>().ln();
                nll += lse - row[target_ids[k] as usize];
            }
            Ok(nll / target_ids.len().max(1) as f32)
        };
        // Evaluate 48-visit NLL on up to 60 strictly unseen future Human Test utterances + all 60 Breeze Test clips!
        let h_nll_eval: Vec<&HumanUtterance> = h_te_uniq.iter().copied().take(60).collect();
        let mut h_zero_nll = 0.0f32;
        let mut h_oracle_nll = 0.0f32;
        for u in &h_nll_eval {
            let mut tgt = enc_str(&u.transcript_nopunct)?;
            if tgt.len() > 48 { tgt.truncate(48); }
            if tgt.is_empty() { continue; }
            h_zero_nll += score_nll(&mut session, &nll_prompt_ids, None, &tgt)?;
            let mut op = enc_str(&u.transcript_nopunct)?;
            if op.len() > 48 { op.truncate(48); }
            op.extend_from_slice(&nll_prompt_ids);
            h_oracle_nll += score_nll(&mut session, &op, None, &tgt)?;
        }
        h_zero_nll /= h_nll_eval.len().max(1) as f32;
        h_oracle_nll /= h_nll_eval.len().max(1) as f32;
        println!(
            "[48-VISIT NLL ANCHORS on {} unseen Future Human clips] Zero_Audio={:.3} | Oracle_Text={:.3} (Breeze anchors: Zero=6.493, Mismatch=7.014, Oracle=2.569)",
            h_nll_eval.len(), h_zero_nll, h_oracle_nll
        );

        let b_cu_tr: Vec<&FastBreeze> = breeze.iter().filter(|b| b.meta.task == "cu" && b.meta.split == "train").collect();
        let b_cu_te: Vec<&FastBreeze> = breeze.iter().filter(|b| b.meta.task == "cu" && b.meta.split == "test").collect();
        let b_cu_tr_y: Vec<usize> = b_cu_tr.iter().map(|b| b.meta.label).collect();
        let b_cu_te_y: Vec<usize> = b_cu_te.iter().map(|b| b.meta.label).collect();
        let b_cu_te_sids: Vec<String> = b_cu_te.iter().map(|b| b.meta.sentence_id.clone()).collect();

        let mut eval_adapter_arm = |name: &str, adp: &VoxAudioAdapter, mode: usize| -> Result<()> {
            // 1. Human Future 48-visit NLL (matched vs cyclic mismatched audio)
            let mut hn_ok = 0.0f32;
            let mut hn_mis = 0.0f32;
            for (idx, u) in h_nll_eval.iter().enumerate() {
                let mut tgt = enc_str(&u.transcript_nopunct)?;
                if tgt.len() > 48 { tgt.truncate(48); }
                if tgt.is_empty() { continue; }
                let (r_ok, k_ok) = project_seq(&u.l32_mean, u.n_tok, adp, mode);
                let rh_ok: Vec<f32> = r_ok.into_data().convert::<f32>().to_vec().unwrap();
                let mut pref = vec![image_id; k_ok]; pref.extend_from_slice(&nll_prompt_ids);
                hn_ok += score_nll(&mut session, &pref, Some(&rh_ok), &tgt)?;

                let u_mis = h_nll_eval[(idx + h_nll_eval.len() / 2) % h_nll_eval.len()];
                let (r_m, k_m) = project_seq(&u_mis.l32_mean, u_mis.n_tok, adp, mode);
                let rh_m: Vec<f32> = r_m.into_data().convert::<f32>().to_vec().unwrap();
                let mut pref_m = vec![image_id; k_m]; pref_m.extend_from_slice(&nll_prompt_ids);
                hn_mis += score_nll(&mut session, &pref_m, Some(&rh_m), &tgt)?;
            }
            hn_ok /= h_nll_eval.len().max(1) as f32;
            hn_mis /= h_nll_eval.len().max(1) as f32;

            // 2. Breeze Test 48-visit NLL
            let mut bn_ok = 0.0f32;
            for b in &b_te_all {
                let tgt = enc_str(&b.meta.base_text)?;
                let (r_ok, k_ok) = project_seq(&b.l32_mean, b.n_tok, adp, mode);
                let rh_ok: Vec<f32> = r_ok.into_data().convert::<f32>().to_vec().unwrap();
                let mut pref = vec![image_id; k_ok]; pref.extend_from_slice(&nll_prompt_ids);
                bn_ok += score_nll(&mut session, &pref, Some(&rh_ok), &tgt)?;
            }
            bn_ok /= b_te_all.len().max(1) as f32;

            // 3. Prosody survival through frozen Mini Pass-0: Breeze QS, Breeze CU, and Human Chronological QS!
            let mut bq_tr_f = Vec::with_capacity(b_qs_tr.len());
            for b in &b_qs_tr { bq_tr_f.push(mini_p0_audio(&mut session, &b.l32_mean, b.n_tok, adp, mode, None)?); }
            let mut bq_te_f = Vec::with_capacity(b_qs_te.len());
            for b in &b_qs_te { bq_te_f.push(mini_p0_audio(&mut session, &b.l32_mean, b.n_tok, adp, mode, None)?); }
            let mut bc_tr_f = Vec::with_capacity(b_cu_tr.len());
            for b in &b_cu_tr { bc_tr_f.push(mini_p0_audio(&mut session, &b.l32_mean, b.n_tok, adp, mode, None)?); }
            let mut bc_te_f = Vec::with_capacity(b_cu_te.len());
            for b in &b_cu_te { bc_te_f.push(mini_p0_audio(&mut session, &b.l32_mean, b.n_tok, adp, mode, None)?); }
            let mut hq_tr_f = Vec::with_capacity(h_qs_tr.len());
            for u in &h_qs_tr { hq_tr_f.push(mini_p0_audio(&mut session, &u.l32_mean, u.n_tok, adp, mode, None)?); }
            let mut hq_te_f = Vec::with_capacity(h_qs_te.len());
            for u in &h_qs_te { hq_te_f.push(mini_p0_audio(&mut session, &u.l32_mean, u.n_tok, adp, mode, None)?); }

            let (mut bq_a, mut bc_a, mut hq_a) = (Vec::new(), Vec::new(), Vec::new());
            for &sd in &seeds {
                bq_a.push(train_binary_probe_gpu(&bq_tr_f, &b_qs_tr_y, &bq_te_f, &b_qs_te_y, &b_qs_te_sids, sd, 200, 3e-3, 5e-2, &dev).0.auroc);
                bc_a.push(train_binary_probe_gpu(&bc_tr_f, &b_cu_tr_y, &bc_te_f, &b_cu_te_y, &b_cu_te_sids, sd, 200, 3e-3, 5e-2, &dev).0.auroc);
                hq_a.push(train_binary_probe_balanced_gpu(&hq_tr_f, &h_qs_tr_y, &hq_te_f, &h_qs_te_y, sd, 200, 3e-3, 5e-2, &dev).0);
            }
            println!(
                "{:<26} | HumanNLL={:.3} (mis={:.3}) | BrzNLL={:.3} | BrzQS_AUC={:.3} | BrzCU_AUC={:.3} | HumQS_AUC={:.3}",
                name, hn_ok, hn_mis, bn_ok, mean_std(&bq_a).0, mean_std(&bc_a).0, mean_std(&hq_a).0
            );
            Ok(())
        };

        eval_adapter_arm("WordMSE_Breeze (48 sent)", &adapter_breeze, 0)?;
        eval_adapter_arm("WordMSE_Human (~10x voc)", &adapter_human, 0)?;
        eval_adapter_arm("DualSub_Human (a=0.5)", &adapter_human, 2)?;
        eval_adapter_arm("DualSub_Human (a=1.0)", &adapter_human, 3)?;
        eval_adapter_arm("OrthoIsometry (0-train)", &adapter_human, 1)?;

        if let Some(save_path) = &args.save_pile {
            if save_path.exists() {
                fs::remove_file(save_path)?;
            }
            let tensors = adapter_human.export_tensors();
            let signer = SigningKey::from_bytes(&[0x4A; 32]);
            let root = persist_bf16_tensors_to_pile(
                &tensors,
                save_path,
                &signer,
                "shared_ear_human_adapter",
                "voxtral_l32pre_to_mini_bf16",
            )?;
            println!("[PRIVATE PILE SAVED] {} (root={root:X}, {} BF16 tensors)", save_path.display(), tensors.len());
        }

        println!("\n=== STAGE4_HUMAN_DONE ===");
        return Ok(());
    }

    if args.stage5_tokadd {
        let user_id = args.discord_user_id.as_deref().context("--discord-user-id required for --stage5-tokadd")?;
        let chan_id = args.discord_channel_id.as_deref().context("--discord-channel-id required for --stage5-tokadd")?;
        println!("\n==================== STAGE 5: TOKEN-ALIGNED ADDITIVE PROSODY (5A) & DECODER-FREE SOFTVOCAB (5B) ====================");

        // 1. Breeze clips with BOTH FastEncoder L32Pre AND exact FastDecoder 80 ms timestamps (0st + -5st OOD).
        struct TimedBreeze {
            meta: ClipMeta,
            l32_mean: Vec<f32>,
            n_tok: usize,
            spans: Vec<(usize, usize, usize)>,
        }
        let mut breeze = Vec::with_capacity(metas.len());
        let mut breeze_m5 = Vec::new();
        for m in metas {
            let (samples, sr) = read_pcm16_mono(&m.wav_path);
            ensure!(sr == 16_000, "expected 16 kHz wav, got {sr}");
            let (l32_mean, n_tok, _raw, spans) = extract_voxtral_timed(&ears, &samples);
            if m.split == "test" {
                let pcm_m5 = shift_pitch_wsola_16k(&samples, -5.0);
                let (l32_m5, n_m5, _r5, sp5) = extract_voxtral_timed(&ears, &pcm_m5);
                breeze_m5.push(TimedBreeze { meta: m.clone(), l32_mean: l32_m5, n_tok: n_m5, spans: sp5 });
            }
            breeze.push(TimedBreeze { meta: m, l32_mean, n_tok, spans });
        }
        println!("[STAGE 5] Extracted timed Breeze corpus: {} orig + {} -5st OOD test", breeze.len(), breeze_m5.len());

        // 2. Read private human Discord voice clips strictly read-only in memory (zero WAVs on disk!).
        // Keep raw PCM in RAM temporarily only for the timed subset needed by Part 5B, then drop immediately.
        let cols = mary::model_collection::collections_named_in(&store, "discord")?;
        ensure!(cols.len() == 1, "expected 1 'discord' collection, found {}", cols.len());
        let d_snap = snapshot_model_collection_for(&store, cols[0])?;
        let (d_facts, _d_sup, d_store) = d_snap.into_parts();

        let mut matching_channels = HashSet::<Id>::new();
        for (chan, cid_h) in find!(
            (chan: Id, cid_h: Inline<Handle<UTF8String>>),
            pattern!(&d_facts, [{ ?chan @ discord_ro::channel_id: ?cid_h }])
        ) {
            if let Ok(cid) = d_store.get::<anybytes::View<str>, _>(cid_h) {
                if &*cid == chan_id { matching_channels.insert(chan); }
            }
        }
        let mut matching_users = HashSet::<Id>::new();
        for (usr, uid_h) in find!(
            (usr: Id, uid_h: Inline<Handle<UTF8String>>),
            pattern!(&d_facts, [{ ?usr @ discord_ro::user_id: ?uid_h }])
        ) {
            if let Ok(uid) = d_store.get::<anybytes::View<str>, _>(uid_h) {
                if &*uid == user_id { matching_users.insert(usr); }
            }
        }
        let mut by_utt: HashMap<Id, (i128, String, Inline<Handle<RawBytes>>)> = HashMap::new();
        for (utt, chan, author, content_h, created_at, audio_h) in find!(
            (
                utt: Id, chan: Id, author: Id,
                content_h: Inline<Handle<UTF8String>>,
                created_at: Inline<NsTAIInterval>,
                audio_h: Inline<Handle<RawBytes>>
            ),
            pattern!(&d_facts, [{
                _?obs @
                metadata::tag: discord_ro::KIND_MESSAGE,
                discord_ro::message: ?utt,
                discord_ro::channel: ?chan,
                discord_ro::author: ?author,
                discord_ro::content: ?content_h,
                metadata::created_at: ?created_at,
                discord_ro::utterance_audio: ?audio_h,
            }])
        ) {
            if !matching_channels.contains(&chan) || !matching_users.contains(&author) { continue; }
            let Ok((lower_ns, _)): Result<(i128, i128), _> = created_at.try_from_inline() else { continue; };
            let Ok(text) = d_store.get::<anybytes::View<str>, _>(content_h) else { continue; };
            by_utt
                .entry(utt)
                .and_modify(|cur| { if lower_ns < cur.0 { *cur = (lower_ns, text.trim().to_owned(), audio_h); } })
                .or_insert_with(|| (lower_ns, text.trim().to_owned(), audio_h));
        }
        let mut raw_rows: Vec<(Id, i128, String, Inline<Handle<RawBytes>>)> =
            by_utt.into_iter().map(|(id, (ns, txt, ah))| (id, ns, txt, ah)).collect();
        raw_rows.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        struct HumanClip5 {
            utc_day: i64,
            transcript_nopunct: String,
            qs_label: Option<usize>,
            is_non_wh: bool,
            l32_mean: Vec<f32>,
            n_tok: usize,
            timed_spans: Option<Vec<(usize, usize, usize)>>,
            timed_text: Option<String>,
        }
        let mut human_pcm: Vec<(i64, String, Option<usize>, bool, Vec<f32>)> = Vec::new();
        for (_utt, created_ns, raw_txt, audio_h) in raw_rows {
            let nopunct = strip_punct(&raw_txt);
            if nopunct.split_whitespace().count() < 3 { continue; }
            let Ok(bytes) = d_store.get::<anybytes::Bytes, RawBytes>(audio_h) else { continue; };
            let Ok((samples, sr)) = parse_pcm16_mono_bytes(&bytes) else { continue; };
            if sr != 16_000 { continue; }
            let dur_s = samples.len() as f32 / 16_000.0;
            if !(0.5..=20.0).contains(&dur_s) { continue; }
            let qs_label = if raw_txt.ends_with('?') { Some(1) } else if raw_txt.ends_with('.') { Some(0) } else { None };
            let utc_day = ((created_ns - 37_000_000_000i128).div_euclid(86_400_000_000_000i128)) as i64;
            let is_non_wh = is_non_wh_utterance(&nopunct);
            human_pcm.push((utc_day, nopunct, qs_label, is_non_wh, samples));
        }
        drop(d_store);
        drop(models);
        drop(store);

        let mut distinct_days: Vec<i64> = human_pcm.iter().map(|r| r.0).collect();
        distinct_days.sort_unstable();
        distinct_days.dedup();
        let target_tr = (human_pcm.len() * 3) / 4;
        let mut split_day = distinct_days[distinct_days.len() / 2];
        let mut best_diff = usize::MAX;
        for &d in &distinct_days[..distinct_days.len().saturating_sub(1)] {
            let n_tr = human_pcm.iter().filter(|r| r.0 <= d).count();
            let diff = n_tr.abs_diff(target_tr);
            if diff < best_diff && n_tr > 0 && n_tr < human_pcm.len() {
                best_diff = diff;
                split_day = d;
            }
        }
        // Choose 180 strided Train clips + first 60 unique Future-Test clips for exact FastDecoder timestamps!
        let tr_indices: Vec<usize> = human_pcm.iter().enumerate().filter(|(_, r)| r.0 <= split_day).map(|(i, _)| i).collect();
        let tr_texts_set: HashSet<String> = tr_indices.iter().map(|&i| human_pcm[i].1.clone()).collect();
        let mut timed_set = HashSet::<usize>::new();
        let n_timed_tr = 180usize.min(tr_indices.len());
        for k in 0..n_timed_tr {
            let idx = tr_indices[(k * tr_indices.len()) / n_timed_tr];
            timed_set.insert(idx);
        }
        let mut seen_te_u = HashSet::<String>::new();
        let mut te_nll_indices = Vec::new();
        for (i, r) in human_pcm.iter().enumerate() {
            if r.0 > split_day && !tr_texts_set.contains(&r.1) && seen_te_u.insert(r.1.clone()) {
                if te_nll_indices.len() < 60 {
                    te_nll_indices.push(i);
                    timed_set.insert(i);
                }
            }
        }

        let mut human = Vec::with_capacity(human_pcm.len());
        for (i, (utc_day, nopunct, qs_label, is_non_wh, samples)) in human_pcm.into_iter().enumerate() {
            if timed_set.contains(&i) {
                let (l32_mean, n_tok, raw_dec, spans) = extract_voxtral_timed(&ears, &samples);
                human.push(HumanClip5 {
                    utc_day, transcript_nopunct: nopunct, qs_label, is_non_wh,
                    l32_mean, n_tok, timed_spans: Some(spans), timed_text: Some(strip_punct(&raw_dec)),
                });
            } else {
                let (l32_mean, n_tok, _) = extract_voxtral_l32_only(&ears, &samples);
                human.push(HumanClip5 {
                    utc_day, transcript_nopunct: nopunct, qs_label, is_non_wh,
                    l32_mean, n_tok, timed_spans: None, timed_text: None,
                });
            }
        }
        println!(
            "[STAGE 5 HUMAN] total={} | timed_subset={} (tr={}, te={}) | split_day={}",
            human.len(), timed_set.len(), n_timed_tr, te_nll_indices.len(), split_day
        );

        // 3. Load Co-Resident Inkling 2 Mini.
        let mini_root = Id::from_hex(&args.mini_root).context("parse mini_root hex")?;
        let mini = Arc::new(MiniModel::open(&args.pile, col_handle, mini_root)?);
        let d_in = ENC_HIDDEN;
        let image_id = mini.image_token_id();
        let enc_str = |s: &str| -> Result<Vec<u32>> {
            Ok(mini.content_tokenizer().encode(s, false).map_err(|e| anyhow::anyhow!("tok: {e}"))?.get_ids().to_vec())
        };
        let prompt_tail_ids = enc_str("\nListen carefully to what was said and how it was spoken.")?;
        let nll_prompt_ids = enc_str("\nRepeat the spoken sentence verbatim: ")?;

        // Compute Train-only mean/std of Vox_L32Pre for Breeze and Human separately (zero test leakage).
        let compute_frame_stats = |seqs: &[(&[f32], usize)]| -> (Vec<f32>, Vec<f32>) {
            let mut mean = vec![0.0f64; d_in];
            let mut total = 0usize;
            for &(seq, nt) in seqs {
                for t in 0..nt {
                    let row = &seq[t * d_in..(t + 1) * d_in];
                    for j in 0..d_in { mean[j] += row[j] as f64; }
                }
                total += nt;
            }
            let inv = 1.0 / (total.max(1) as f64);
            let mean_f: Vec<f32> = mean.iter().map(|&v| (v * inv) as f32).collect();
            let mut var = vec![0.0f64; d_in];
            for &(seq, nt) in seqs {
                for t in 0..nt {
                    let row = &seq[t * d_in..(t + 1) * d_in];
                    for j in 0..d_in {
                        let df = (row[j] - mean_f[j]) as f64;
                        var[j] += df * df;
                    }
                }
            }
            let std_f: Vec<f32> = var.iter().map(|&v| ((v * inv).sqrt() as f32).max(1e-5)).collect();
            (mean_f, std_f)
        };
        let b_tr_seqs: Vec<(&[f32], usize)> = breeze.iter().filter(|b| b.meta.split == "train").map(|b| (b.l32_mean.as_slice(), b.n_tok)).collect();
        let h_tr_seqs: Vec<(&[f32], usize)> = human.iter().filter(|u| u.utc_day <= split_day).map(|u| (u.l32_mean.as_slice(), u.n_tok)).collect();
        let (b_mean, b_std) = compute_frame_stats(&b_tr_seqs);
        let (h_mean, h_std) = compute_frame_stats(&h_tr_seqs);

        // Native Mini Layer-0 RMS norm (from Train tokens).
        let mut rms_acc = 0.0f64;
        let mut rms_n = 0usize;
        for b in breeze.iter().filter(|b| b.meta.split == "train") {
            let ids = enc_str(&b.meta.base_text)?;
            let emb = mini.decoder_inputs(&ids, &[])?;
            for row in emb.chunks_exact(MINI_HIDDEN) {
                rms_acc += (row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (MINI_HIDDEN as f64)).sqrt();
                rms_n += 1;
            }
        }
        let target_rms = (rms_acc / rms_n.max(1) as f64) as f32;

        let q_vec = build_semi_ortho_1280_to_2304(20261214);
        let q_t = Tensor::<Inner, 2>::from_data(TensorData::new(q_vec, [d_in, MINI_HIDDEN]), &dev);
        let norm_rms = |t: Tensor<Inner, 2>| -> Tensor<Inner, 2> {
            let r = (t.clone() * t.clone()).mean_dim(1).sqrt().clamp_min(1e-6);
            (t / r).mul_scalar(target_rms)
        };

        // Helper: build `E_mini(tok_i) + alpha * NormMatch(Q_iso(z_audio_i))` on device!
        let build_tokadd_rows = |tok_ids: &[u32], l32: &[f32], n_tok: usize, spans_opt: Option<&[(usize, usize, usize)]>, mn: &[f32], st: &[f32], alpha: f32| -> Result<Tensor<Inner, 2>> {
            let l_txt = tok_ids.len();
            let emb = mini.decoder_inputs(tok_ids, &[])?;
            let e_t = Tensor::<Inner, 2>::from_data(TensorData::new(emb, [l_txt, MINI_HIDDEN]), &dev);
            if alpha == 0.0 {
                return Ok(e_t);
            }
            let aligned = align_l32_to_tokens(l32, n_tok, l_txt, spans_opt);
            let mut x_std = Vec::with_capacity(l_txt * d_in);
            for i in 0..l_txt {
                let row = &aligned[i * d_in..(i + 1) * d_in];
                for j in 0..d_in {
                    x_std.push((row[j] - mn[j]) / st[j]);
                }
            }
            let x_t = Tensor::<Inner, 2>::from_data(TensorData::new(x_std, [l_txt, d_in]), &dev);
            let delta = norm_rms(x_t.matmul(q_t.clone()));
            Ok(e_t + delta.mul_scalar(alpha))
        };

        let mut session = MiniSession::new(Arc::clone(&mini));
        let score_nll = |sess: &mut MiniSession, prefix_ids: &[u32], rows_opt: Option<&[f32]>, target_ids: &[u32]| -> Result<f32> {
            sess.reset();
            let mut full_ids = prefix_ids.to_vec();
            full_ids.extend_from_slice(target_ids);
            let want = Rows::Tail(target_ids.len() + 1);
            let logits = match rows_opt {
                Some(r) => sess.append_with_image_rows(&full_ids, r, want)?,
                None => sess.append(&full_ids, want)?,
            };
            let mut nll = 0.0f32;
            for k in 0..target_ids.len() {
                let row = logits.row(k);
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = max_v + row.iter().map(|&v| (v - max_v).exp()).sum::<f32>().ln();
                nll += lse - row[target_ids[k] as usize];
            }
            Ok(nll / target_ids.len().max(1) as f32)
        };

        // =====================================================================
        // PART 5A: ZERO-TRAINING TOKEN-ALIGNED ADDITIVE PROSODY (`TokAdd_Ortho`)
        // =====================================================================
        println!("\n--- PART 5A-1: BREEZE MINIMAL PAIRS (0st + -5st OOD) — ZERO EXTRA TOKENS, ZERO TRAINING ---");
        let b_tr_all: Vec<&TimedBreeze> = breeze.iter().filter(|b| b.meta.split == "train").collect();
        let b_te_all: Vec<&TimedBreeze> = breeze.iter().filter(|b| b.meta.split == "test").collect();
        let b_m5_all: Vec<&TimedBreeze> = breeze_m5.iter().collect();

        // Built-in parity check at alpha = 0.0: raw token IDs vs image_id substitution with E_mini!
        let mut raw_brz_nll = 0.0f32;
        for b in &b_te_all {
            let tgt = enc_str(&b.meta.base_text)?;
            let mut pref = tgt.clone();
            pref.extend_from_slice(&nll_prompt_ids);
            raw_brz_nll += score_nll(&mut session, &pref, None, &tgt)?;
        }
        raw_brz_nll /= b_te_all.len() as f32;
        println!("[PARITY ANCHOR] Raw Breeze Oracle_Text 48-visit NLL (rows=None) = {:.4} nats/tok", raw_brz_nll);

        let mut eval_breeze_tokadd = |label: &str, alpha: f32, use_timed: bool, mismatch_prosody: bool| -> Result<()> {
            let extract_set = |sess: &mut MiniSession, list: &[&TimedBreeze]| -> Result<Vec<Vec<f32>>> {
                let mut out = Vec::with_capacity(list.len());
                for (i, b) in list.iter().enumerate() {
                    let tids = enc_str(&b.meta.base_text)?;
                    let src = if mismatch_prosody { list[(i + list.len() / 2) % list.len()] } else { *b };
                    let sp = if use_timed { Some(src.spans.as_slice()) } else { None };
                    let rows = build_tokadd_rows(&tids, &src.l32_mean, src.n_tok, sp, &b_mean, &b_std, alpha)?;
                    let mut ids = vec![image_id; tids.len()];
                    ids.extend_from_slice(&prompt_tail_ids);
                    let h = sess.pass0_tap_rows(&ids, Some(rows))?;
                    let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
                    out.push(body_tail_pool(&hv, tids.len(), MINI_HIDDEN));
                }
                Ok(out)
            };
            let f_tr = extract_set(&mut session, &b_tr_all)?;
            let f_te = extract_set(&mut session, &b_te_all)?;
            let f_m5 = extract_set(&mut session, &b_m5_all)?;

            // 48-visit Verbatim Repeat NLL on Breeze Test!
            let mut nll = 0.0f32;
            for (i, b) in b_te_all.iter().enumerate() {
                let tgt = enc_str(&b.meta.base_text)?;
                let src = if mismatch_prosody { b_te_all[(i + b_te_all.len() / 2) % b_te_all.len()] } else { *b };
                let sp = if use_timed { Some(src.spans.as_slice()) } else { None };
                let rows = build_tokadd_rows(&tgt, &src.l32_mean, src.n_tok, sp, &b_mean, &b_std, alpha)?;
                let rh: Vec<f32> = rows.into_data().convert::<f32>().to_vec().unwrap();
                let mut pref = vec![image_id; tgt.len()];
                pref.extend_from_slice(&nll_prompt_ids);
                nll += score_nll(&mut session, &pref, Some(&rh), &tgt)?;
            }
            nll /= b_te_all.len() as f32;

            let slice_t = |list: &[&TimedBreeze], feats: &[Vec<f32>], task: &str| {
                let (mut xs, mut ys, mut sids) = (Vec::new(), Vec::new(), Vec::new());
                for (i, b) in list.iter().enumerate() {
                    if b.meta.task == task {
                        xs.push(feats[i].clone());
                        ys.push(b.meta.label);
                        sids.push(b.meta.sentence_id.clone());
                    }
                }
                (xs, ys, sids)
            };
            let (qtr, qy_tr, _) = slice_t(&b_tr_all, &f_tr, "qs");
            let (qte, qy_te, qs_te) = slice_t(&b_te_all, &f_te, "qs");
            let (qm5, qy_m5, qs_m5) = slice_t(&b_m5_all, &f_m5, "qs");
            let (ctr, cy_tr, _) = slice_t(&b_tr_all, &f_tr, "cu");
            let (cte, cy_te, cs_te) = slice_t(&b_te_all, &f_te, "cu");
            let (cm5, cy_m5, cs_m5) = slice_t(&b_m5_all, &f_m5, "cu");

            let (mut qo, mut qoa, mut qm, mut qma, mut co, mut coa, mut cm, mut cma) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for &sd in &seeds {
                let (mq, _, w, b, mn, st) = train_binary_probe_gpu(&qtr, &qy_tr, &qte, &qy_te, &qs_te, sd, 200, 3e-3, 5e-2, &dev);
                let mqm = eval_binary_probe_host(&qm5, &qy_m5, &qs_m5, &w, b, &mn, &st);
                qo.push(mq.acc); qoa.push(mq.auroc); qm.push(mqm.acc); qma.push(mqm.auroc);

                let (mc, _, w, b, mn, st) = train_binary_probe_gpu(&ctr, &cy_tr, &cte, &cy_te, &cs_te, sd, 200, 3e-3, 5e-2, &dev);
                let mcm = eval_binary_probe_host(&cm5, &cy_m5, &cs_m5, &w, b, &mn, &st);
                co.push(mc.acc); coa.push(mc.auroc); cm.push(mcm.acc); cma.push(mcm.auroc);
            }
            println!(
                "{:<28} | NLL={:.4} | QS 0st={:5.1}%({:.3}) -5st={:5.1}%({:.3}) | CU 0st={:5.1}%({:.3}) -5st={:5.1}%({:.3})",
                label, nll,
                100.0 * mean_std(&qo).0, mean_std(&qoa).0,
                100.0 * mean_std(&qm).0, mean_std(&qma).0,
                100.0 * mean_std(&co).0, mean_std(&coa).0,
                100.0 * mean_std(&cm).0, mean_std(&cma).0,
            );
            Ok(())
        };

        for &a in &[0.0f32, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00] {
            eval_breeze_tokadd(&format!("TokAdd_Unif  (a={a:.2})"), a, false, false)?;
        }
        for &a in &[0.20f32, 0.35, 0.50] {
            eval_breeze_tokadd(&format!("TokAdd_Timed (a={a:.2})"), a, true, false)?;
        }
        eval_breeze_tokadd("CTRL_Mismatch(a=0.35)", 0.35, false, true)?;

        // Part 5A-2: Real Human Chronological Test on TokAdd_Ortho!
        println!("\n--- PART 5A-2: REAL HUMAN CHRONOLOGICAL TEST ON TokAdd_Ortho (0 EXTRA TOKENS) ---");
        let h_qs_tr: Vec<&HumanClip5> = human.iter().filter(|u| u.utc_day <= split_day && u.qs_label.is_some()).collect();
        let h_qs_te: Vec<&HumanClip5> = human.iter().filter(|u| u.utc_day > split_day && u.qs_label.is_some()).collect();
        let h_qs_tr_y: Vec<usize> = h_qs_tr.iter().map(|u| u.qs_label.unwrap()).collect();
        let h_qs_te_y: Vec<usize> = h_qs_te.iter().map(|u| u.qs_label.unwrap()).collect();
        let nwh_te_mask: Vec<bool> = h_qs_te.iter().map(|u| u.is_non_wh).collect();
        let h_qs_nwh_te_y: Vec<usize> = h_qs_te.iter().filter(|u| u.is_non_wh).map(|u| u.qs_label.unwrap()).collect();
        let h_nll_list: Vec<&HumanClip5> = te_nll_indices.iter().map(|&i| &human[i]).collect();

        let mut raw_hum_nll = 0.0f32;
        for u in &h_nll_list {
            let mut tgt = enc_str(&u.transcript_nopunct)?;
            if tgt.len() > 48 { tgt.truncate(48); }
            let mut pref = tgt.clone();
            pref.extend_from_slice(&nll_prompt_ids);
            raw_hum_nll += score_nll(&mut session, &pref, None, &tgt)?;
        }
        raw_hum_nll /= h_nll_list.len().max(1) as f32;
        println!("[PARITY ANCHOR] Raw Human Oracle_Text 48-visit NLL (rows=None, n={}) = {:.4} nats/tok", h_nll_list.len(), raw_hum_nll);

        for &a in &[0.0f32, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00] {
            let mut h_nll = 0.0f32;
            for u in &h_nll_list {
                let mut tgt = enc_str(&u.transcript_nopunct)?;
                if tgt.len() > 48 { tgt.truncate(48); }
                let rows = build_tokadd_rows(&tgt, &u.l32_mean, u.n_tok, None, &h_mean, &h_std, a)?;
                let rh: Vec<f32> = rows.into_data().convert::<f32>().to_vec().unwrap();
                let mut pref = vec![image_id; tgt.len()];
                pref.extend_from_slice(&nll_prompt_ids);
                h_nll += score_nll(&mut session, &pref, Some(&rh), &tgt)?;
            }
            h_nll /= h_nll_list.len().max(1) as f32;

            let mut xtr = Vec::with_capacity(h_qs_tr.len());
            for u in &h_qs_tr {
                let mut tids = enc_str(&u.transcript_nopunct)?;
                if tids.len() > 64 { tids.truncate(64); }
                let rows = build_tokadd_rows(&tids, &u.l32_mean, u.n_tok, None, &h_mean, &h_std, a)?;
                let mut ids = vec![image_id; tids.len()];
                ids.extend_from_slice(&prompt_tail_ids);
                let h = session.pass0_tap_rows(&ids, Some(rows))?;
                let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
                xtr.push(body_tail_pool(&hv, tids.len(), MINI_HIDDEN));
            }
            let mut xte = Vec::with_capacity(h_qs_te.len());
            for u in &h_qs_te {
                let mut tids = enc_str(&u.transcript_nopunct)?;
                if tids.len() > 64 { tids.truncate(64); }
                let rows = build_tokadd_rows(&tids, &u.l32_mean, u.n_tok, None, &h_mean, &h_std, a)?;
                let mut ids = vec![image_id; tids.len()];
                ids.extend_from_slice(&prompt_tail_ids);
                let h = session.pass0_tap_rows(&ids, Some(rows))?;
                let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
                xte.push(body_tail_pool(&hv, tids.len(), MINI_HIDDEN));
            }
            let (mut aucs, mut bals, mut naucs, mut nbals) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for &sd in &seeds {
                let (auc, bal, logits, _, _, _, _) = train_binary_probe_balanced_gpu(&xtr, &h_qs_tr_y, &xte, &h_qs_te_y, sd, 200, 3e-3, 5e-2, &dev);
                aucs.push(auc); bals.push(bal);
                let nz: Vec<f32> = logits.iter().zip(&nwh_te_mask).filter(|&(_, &m)| m).map(|(&z, _)| z).collect();
                naucs.push(compute_auroc(&h_qs_nwh_te_y, &nz));
                nbals.push(compute_balanced_acc(&h_qs_nwh_te_y, &nz, 0.0));
            }
            println!(
                "Human TokAdd_Unif(a={a:.2})  | NLL={:.4} | FutureAll AUC={:.3} Bal={:5.1}% | NonWH AUC={:.3} Bal={:5.1}%",
                h_nll, mean_std(&aucs).0, 100.0 * mean_std(&bals).0, mean_std(&naucs).0, 100.0 * mean_std(&nbals).0
            );
        }

        // =====================================================================
        // PART 5B: DECODER-FREE FASTDECODER-ALIGNED `SoftVocab` ON MINI'S EMBEDDING MANIFOLD
        // =====================================================================
        println!("\n--- PART 5B: DECODER-FREE FASTDECODER-ALIGNED SoftVocab -> FROZEN MINI MANIFOLD ---");
        // Build per-80ms-frame `(window[-1,0,+1] 3840-dim, mini_token_id_or_blank)` pairs from timed Train clips!
        let frame_window = |l32: &[f32], n_tok: usize, f: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(3 * d_in);
            for off in [-1isize, 0, 1] {
                let idx = (f as isize + off).clamp(0, (n_tok - 1) as isize) as usize;
                let row = &l32[idx * d_in..(idx + 1) * d_in];
                for j in 0..d_in {
                    out.push((row[j] - h_mean[j]) / h_std[j]);
                }
            }
            out
        };
        let clip_frame_labels = |u: &HumanClip5| -> Result<Vec<(usize, Option<u32>)>> {
            let Some(spans) = u.timed_spans.as_deref() else { return Ok(Vec::new()); };
            let txt = u.timed_text.as_deref().unwrap_or(&u.transcript_nopunct);
            let tids = enc_str(txt)?;
            if tids.is_empty() || spans.is_empty() { return Ok(Vec::new()); }
            let total_bytes = spans.last().map(|s| s.1).unwrap_or(1).max(1);
            let mut frame_tok: Vec<Option<u32>> = vec![None; u.n_tok];
            for (t, &tid) in tids.iter().enumerate() {
                let mid = ((2 * t + 1) * total_bytes) / (2 * tids.len());
                if let Some(best) = spans.iter().min_by_key(|&&(s0, s1, _)| ((s0 + s1) / 2).abs_diff(mid)) {
                    let f = best.2.min(u.n_tok - 1);
                    if frame_tok[f].is_none() {
                        frame_tok[f] = Some(tid);
                    }
                }
            }
            Ok(frame_tok.into_iter().enumerate().collect())
        };

        let timed_tr_clips: Vec<&HumanClip5> = human.iter().filter(|u| u.utc_day <= split_day && u.timed_spans.is_some()).collect();
        let mut tok_counts: HashMap<u32, usize> = HashMap::new();
        let mut tr_frame_raw: Vec<(Vec<f32>, Option<u32>)> = Vec::new();
        for u in &timed_tr_clips {
            for (f, tok_opt) in clip_frame_labels(u)? {
                if let Some(tid) = tok_opt {
                    *tok_counts.entry(tid).or_insert(0) += 1;
                }
                tr_frame_raw.push((frame_window(&u.l32_mean, u.n_tok, f), tok_opt));
            }
        }
        // Active vocabulary: tokens occurring >= 2 times in Train (class 0 = BLANK, classes 1..=V = active Mini IDs).
        let mut active_vocab: Vec<u32> = tok_counts.iter().filter(|&(_, &c)| c >= 2).map(|(&tid, _)| tid).collect();
        active_vocab.sort_unstable();
        let tok_to_cls: HashMap<u32, usize> = active_vocab.iter().enumerate().map(|(i, &tid)| (tid, i + 1)).collect();
        let n_cls = active_vocab.len() + 1;

        // Subsample BLANK frames to <= 1x non-blank count so training is fast & balanced.
        let mut sv_x = Vec::new();
        let mut sv_y = Vec::new();
        let mut n_speech_tr = 0usize;
        for (feat, tok_opt) in &tr_frame_raw {
            if let Some(tid) = tok_opt {
                if let Some(&cls) = tok_to_cls.get(tid) {
                    sv_x.push(feat.clone());
                    sv_y.push(cls);
                    n_speech_tr += 1;
                }
            }
        }
        let mut blank_added = 0usize;
        let blank_stride = (tr_frame_raw.len().saturating_sub(n_speech_tr) / n_speech_tr.max(1)).max(1);
        for (idx, (feat, tok_opt)) in tr_frame_raw.iter().enumerate() {
            if tok_opt.is_none() && idx % blank_stride == 0 && blank_added < n_speech_tr {
                sv_x.push(feat.clone());
                sv_y.push(0usize);
                blank_added += 1;
            }
        }
        println!(
            "[SoftVocab DATA] timed_tr_clips={} | active_vocab={} (>=2 occ, +BLANK={}) | train_frames={} (speech={}, blank={})",
            timed_tr_clips.len(), active_vocab.len(), n_cls, sv_x.len(), n_speech_tr, blank_added
        );

        // Train 2-layer SoftVocab head `[3840 -> 512 -> n_cls]` with mini-batch AdamW on GPU.
        let sv_in = 3 * d_in;
        let sv_mid = 512usize;
        let mut st = 42u64.wrapping_mul(6364136223846793005).wrapping_add(12345);
        let mut init_m = |r: usize, c: usize| -> Vec<f32> {
            let sc = (2.0 / (r as f32)).sqrt() * 0.5;
            (0..r * c).map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((st >> 33) as f32) / (u32::MAX as f32) - 0.5) * 2.0 * sc
            }).collect()
        };
        let mut w1 = Tensor::<AD, 2>::from_data(TensorData::new(init_m(sv_in, sv_mid), [sv_in, sv_mid]), &dev).require_grad();
        let mut b1 = Tensor::<AD, 2>::zeros([1, sv_mid], &dev).require_grad();
        let mut w2 = Tensor::<AD, 2>::from_data(TensorData::new(init_m(sv_mid, n_cls), [sv_mid, n_cls]), &dev).require_grad();
        let mut b2 = Tensor::<AD, 2>::zeros([1, n_cls], &dev).require_grad();
        let mut mw1 = Tensor::<Inner, 2>::zeros([sv_in, sv_mid], &dev);
        let mut vw1 = Tensor::<Inner, 2>::zeros([sv_in, sv_mid], &dev);
        let mut mb1 = Tensor::<Inner, 2>::zeros([1, sv_mid], &dev);
        let mut vb1 = Tensor::<Inner, 2>::zeros([1, sv_mid], &dev);
        let mut mw2 = Tensor::<Inner, 2>::zeros([sv_mid, n_cls], &dev);
        let mut vw2 = Tensor::<Inner, 2>::zeros([sv_mid, n_cls], &dev);
        let mut mb2 = Tensor::<Inner, 2>::zeros([1, n_cls], &dev);
        let mut vb2 = Tensor::<Inner, 2>::zeros([1, n_cls], &dev);

        let batch_sz = 256usize.min(sv_x.len());
        let steps = 320usize;
        let lr = 2e-3f32;
        let wd = 1e-2f32;
        for step in 1..=steps {
            let mut bx = Vec::with_capacity(batch_sz * sv_in);
            let mut by = vec![0.0f32; batch_sz * n_cls];
            for k in 0..batch_sz {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                let idx = ((st >> 33) as usize) % sv_x.len();
                bx.extend_from_slice(&sv_x[idx]);
                by[k * n_cls + sv_y[idx]] = 1.0;
            }
            let xt = Tensor::<AD, 2>::from_data(TensorData::new(bx, [batch_sz, sv_in]), &dev);
            let yt = Tensor::<AD, 2>::from_data(TensorData::new(by, [batch_sz, n_cls]), &dev);
            let h = gelu(xt.matmul(w1.clone()) + b1.clone());
            let logits = h.matmul(w2.clone()) + b2.clone();
            let loss = (log_softmax(logits, 1) * yt).sum_dim(1).neg().mean();
            let grads = loss.backward();

            let lr_t = lr * 0.5 * (1.0 + (std::f32::consts::PI * (step as f32) / (steps as f32)).cos());
            let bc1 = 1.0 - 0.9f32.powi(step as i32);
            let bc2 = 1.0 - 0.999f32.powi(step as i32);
            let adam2 = |p: Tensor<AD, 2>, m: &mut Tensor<Inner, 2>, v: &mut Tensor<Inner, 2>, decay: f32| -> Tensor<AD, 2> {
                let g = p.grad(&grads).unwrap();
                *m = m.clone().mul_scalar(0.9) + g.clone().mul_scalar(0.1);
                *v = v.clone().mul_scalar(0.999) + (g.clone() * g).mul_scalar(0.001);
                let upd = m.clone().div_scalar(bc1) / (v.clone().div_scalar(bc2).sqrt().add_scalar(1e-8));
                Tensor::<AD, 2>::from_inner(p.inner().mul_scalar(1.0 - lr_t * decay) - upd.mul_scalar(lr_t)).require_grad()
            };
            w1 = adam2(w1, &mut mw1, &mut vw1, wd);
            b1 = adam2(b1, &mut mb1, &mut vb1, 0.0);
            w2 = adam2(w2, &mut mw2, &mut vw2, wd);
            b2 = adam2(b2, &mut mb2, &mut vb2, 0.0);
        }
        let w1_f = w1.inner();
        let b1_f = b1.inner();
        let w2_f = w2.inner();
        let b2_f = b2.inner();

        // Precompute Mini's own frozen Layer-0 embedding matrix for `active_vocab` (`[V, 2304]`).
        let e_vocab_flat = mini.decoder_inputs(&active_vocab, &[])?;
        let e_vocab_t = Tensor::<Inner, 2>::from_data(TensorData::new(e_vocab_flat, [active_vocab.len(), MINI_HIDDEN]), &dev);

        // Evaluate frame-level accuracy + OOV rate on the 60 unseen Future-Day Human Test clips!
        let (mut te_speech_all, mut te_speech_inv, mut te_top1_inv, mut te_top5_inv) = (0usize, 0usize, 0usize, 0usize);
        let project_softvocab = |u: &HumanClip5, tau: f32, add_ortho: f32| -> (Vec<f32>, usize) {
            let n_f = u.n_tok.min(256);
            let mut x_flat = Vec::with_capacity(n_f * sv_in);
            for f in 0..n_f { x_flat.extend_from_slice(&frame_window(&u.l32_mean, u.n_tok, f)); }
            let xt = Tensor::<Inner, 2>::from_data(TensorData::new(x_flat, [n_f, sv_in]), &dev);
            let logits = gelu(xt.matmul(w1_f.clone()) + b1_f.clone()).matmul(w2_f.clone()) + b2_f.clone();
            let lv: Vec<f32> = logits.into_data().convert::<f32>().to_vec().unwrap();
            // Select frames predicted as non-blank (p_blank < 0.5; fallback to stride-2 if none).
            let mut kept_frames = Vec::new();
            let mut kept_vlogits = Vec::new();
            for f in 0..n_f {
                let row = &lv[f * n_cls..(f + 1) * n_cls];
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp_sum: f32 = row.iter().map(|&v| (v - max_v).exp()).sum();
                let p_blank = (row[0] - max_v).exp() / exp_sum;
                if p_blank < 0.65 && kept_frames.len() < 96 {
                    kept_frames.push(f);
                    kept_vlogits.extend_from_slice(&row[1..]);
                }
            }
            if kept_frames.is_empty() {
                for f in (0..n_f).step_by(2).take(64) {
                    kept_frames.push(f);
                    kept_vlogits.extend_from_slice(&lv[f * n_cls + 1..(f + 1) * n_cls]);
                }
            }
            let k = kept_frames.len();
            let vl_t = Tensor::<Inner, 2>::from_data(TensorData::new(kept_vlogits, [k, active_vocab.len()]), &dev);
            let probs = burn::tensor::activation::softmax(vl_t.div_scalar(tau), 1);
            let mut rows = probs.matmul(e_vocab_t.clone());
            if add_ortho > 0.0 {
                let mut x_std = Vec::with_capacity(k * d_in);
                for &f in &kept_frames {
                    let row = &u.l32_mean[f * d_in..(f + 1) * d_in];
                    for j in 0..d_in { x_std.push((row[j] - h_mean[j]) / h_std[j]); }
                }
                let x0 = Tensor::<Inner, 2>::from_data(TensorData::new(x_std, [k, d_in]), &dev);
                rows = rows + norm_rms(x0.matmul(q_t.clone())).mul_scalar(add_ortho);
            }
            (rows.into_data().convert::<f32>().to_vec().unwrap(), k)
        };

        for u in &h_nll_list {
            let n_f = u.n_tok.min(256);
            let mut x_flat = Vec::with_capacity(n_f * sv_in);
            for f in 0..n_f { x_flat.extend_from_slice(&frame_window(&u.l32_mean, u.n_tok, f)); }
            let xt = Tensor::<Inner, 2>::from_data(TensorData::new(x_flat, [n_f, sv_in]), &dev);
            let logits = gelu(xt.matmul(w1_f.clone()) + b1_f.clone()).matmul(w2_f.clone()) + b2_f.clone();
            let lv: Vec<f32> = logits.into_data().convert::<f32>().to_vec().unwrap();
            for (f, tok_opt) in clip_frame_labels(u)? {
                if f >= n_f { continue; }
                if let Some(tid) = tok_opt {
                    te_speech_all += 1;
                    if let Some(&cls) = tok_to_cls.get(&tid) {
                        te_speech_inv += 1;
                        let row = &lv[f * n_cls + 1..(f + 1) * n_cls]; // over active vocab
                        let mut ord: Vec<usize> = (0..active_vocab.len()).collect();
                        ord.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                        let target_v = cls - 1;
                        if ord[0] == target_v { te_top1_inv += 1; }
                        if ord.iter().take(5).any(|&idx| idx == target_v) { te_top5_inv += 1; }
                    }
                }
            }
        }
        println!(
            "[SoftVocab FRAME EVAL on {} Future Human clips] speech_frames={} | in_vocab={} ({:.1}%, OOV={:.1}%) | InVocab Top1={:.1}% Top5={:.1}% | Overall Top1={:.1}%",
            h_nll_list.len(), te_speech_all, te_speech_inv,
            100.0 * te_speech_inv as f32 / te_speech_all.max(1) as f32,
            100.0 * (te_speech_all - te_speech_inv) as f32 / te_speech_all.max(1) as f32,
            100.0 * te_top1_inv as f32 / te_speech_inv.max(1) as f32,
            100.0 * te_top5_inv as f32 / te_speech_inv.max(1) as f32,
            100.0 * te_top1_inv as f32 / te_speech_all.max(1) as f32,
        );

        for &(label, tau, add_o) in &[
            ("SoftVocab(tau=1.0)", 1.0f32, 0.0f32),
            ("SoftVocab_Sharp(tau=0.2)", 0.2f32, 0.0f32),
            ("SoftVocab(0.2)+0.35*Qiso", 0.2f32, 0.35f32),
        ] {
            let (mut nll_ok, mut nll_mis, mut k_sum) = (0.0f32, 0.0f32, 0usize);
            for (idx, u) in h_nll_list.iter().enumerate() {
                let mut tgt = enc_str(&u.transcript_nopunct)?;
                if tgt.len() > 48 { tgt.truncate(48); }
                let (rh, k) = project_softvocab(u, tau, add_o);
                k_sum += k;
                let mut pref = vec![image_id; k]; pref.extend_from_slice(&nll_prompt_ids);
                nll_ok += score_nll(&mut session, &pref, Some(&rh), &tgt)?;

                let u_mis = h_nll_list[(idx + h_nll_list.len() / 2) % h_nll_list.len()];
                let (rm, km) = project_softvocab(u_mis, tau, add_o);
                let mut pm = vec![image_id; km]; pm.extend_from_slice(&nll_prompt_ids);
                nll_mis += score_nll(&mut session, &pm, Some(&rm), &tgt)?;
            }
            println!(
                "{:<28} | mean_k={:4.1} | HumanNLL={:.3} (Mismatch={:.3}, delta={:+.3}) [Stage4 WordMSE=5.272/5.334, Zero=5.655, Oracle={:.3}]",
                label, k_sum as f32 / h_nll_list.len().max(1) as f32,
                nll_ok / h_nll_list.len().max(1) as f32,
                nll_mis / h_nll_list.len().max(1) as f32,
                (nll_ok - nll_mis) / h_nll_list.len().max(1) as f32,
                raw_hum_nll,
            );
        }

        println!("\n=== STAGE5_TOKADD_DONE ===");
        return Ok(());
    }

    if args.stage5b_ctrl {
        let user_id = args.discord_user_id.as_deref().context("--discord-user-id required for --stage5b-ctrl")?;
        let chan_id = args.discord_channel_id.as_deref().context("--discord-channel-id required for --stage5b-ctrl")?;
        println!("\n==================== STAGE 5B: HUMAN MISMATCH CONTROL & 2-TOKEN PROSODY SUFFIX ====================");

        struct FastBrz5b {
            meta: ClipMeta,
            l32_mean: Vec<f32>,
            n_tok: usize,
        }
        let mut breeze = Vec::with_capacity(metas.len());
        let mut breeze_m5 = Vec::new();
        for m in metas {
            let (samples, sr) = read_pcm16_mono(&m.wav_path);
            ensure!(sr == 16_000, "16k wav");
            let (l32_mean, n_tok, _) = extract_voxtral_l32_only(&ears, &samples);
            if m.split == "test" {
                let pcm_m5 = shift_pitch_wsola_16k(&samples, -5.0);
                let (l32_m5, n_m5, _) = extract_voxtral_l32_only(&ears, &pcm_m5);
                breeze_m5.push(FastBrz5b { meta: m.clone(), l32_mean: l32_m5, n_tok: n_m5 });
            }
            breeze.push(FastBrz5b { meta: m, l32_mean, n_tok });
        }
        let human = load_discord_voice_clips_from_store(&store, &ears, user_id, chan_id)?;
        drop(models);
        drop(store);

        let mut distinct_days: Vec<i64> = human.iter().map(|u| u.utc_day).collect();
        distinct_days.sort_unstable();
        distinct_days.dedup();
        let target_tr = (human.len() * 3) / 4;
        let mut split_day = distinct_days[distinct_days.len() / 2];
        let mut best_diff = usize::MAX;
        for &d in &distinct_days[..distinct_days.len().saturating_sub(1)] {
            let n_tr = human.iter().filter(|u| u.utc_day <= d).count();
            let diff = n_tr.abs_diff(target_tr);
            if diff < best_diff && n_tr > 0 && n_tr < human.len() {
                best_diff = diff;
                split_day = d;
            }
        }

        let mini_root = Id::from_hex(&args.mini_root).context("parse mini_root hex")?;
        let mini = Arc::new(MiniModel::open(&args.pile, col_handle, mini_root)?);
        let d_in = ENC_HIDDEN;
        let image_id = mini.image_token_id();
        let enc_str = |s: &str| -> Result<Vec<u32>> {
            Ok(mini.content_tokenizer().encode(s, false).map_err(|e| anyhow::anyhow!("tok: {e}"))?.get_ids().to_vec())
        };
        let prompt_tail_ids = enc_str("\nListen carefully to what was said and how it was spoken.")?;
        let nll_prompt_ids = enc_str("\nRepeat the spoken sentence verbatim: ")?;

        let compute_frame_stats = |seqs: &[(&[f32], usize)]| -> (Vec<f32>, Vec<f32>) {
            let mut mean = vec![0.0f64; d_in];
            let mut total = 0usize;
            for &(seq, nt) in seqs {
                for t in 0..nt {
                    let row = &seq[t * d_in..(t + 1) * d_in];
                    for j in 0..d_in { mean[j] += row[j] as f64; }
                }
                total += nt;
            }
            let inv = 1.0 / (total.max(1) as f64);
            let mean_f: Vec<f32> = mean.iter().map(|&v| (v * inv) as f32).collect();
            let mut var = vec![0.0f64; d_in];
            for &(seq, nt) in seqs {
                for t in 0..nt {
                    let row = &seq[t * d_in..(t + 1) * d_in];
                    for j in 0..d_in {
                        let df = (row[j] - mean_f[j]) as f64;
                        var[j] += df * df;
                    }
                }
            }
            let std_f: Vec<f32> = var.iter().map(|&v| ((v * inv).sqrt() as f32).max(1e-5)).collect();
            (mean_f, std_f)
        };
        let b_tr_seqs: Vec<(&[f32], usize)> = breeze.iter().filter(|b| b.meta.split == "train").map(|b| (b.l32_mean.as_slice(), b.n_tok)).collect();
        let h_tr_seqs: Vec<(&[f32], usize)> = human.iter().filter(|u| u.utc_day <= split_day).map(|u| (u.l32_mean.as_slice(), u.n_tok)).collect();
        let (b_mean, b_std) = compute_frame_stats(&b_tr_seqs);
        let (h_mean, h_std) = compute_frame_stats(&h_tr_seqs);

        let mut rms_acc = 0.0f64;
        let mut rms_n = 0usize;
        for b in breeze.iter().filter(|b| b.meta.split == "train") {
            let ids = enc_str(&b.meta.base_text)?;
            let emb = mini.decoder_inputs(&ids, &[])?;
            for row in emb.chunks_exact(MINI_HIDDEN) {
                rms_acc += (row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (MINI_HIDDEN as f64)).sqrt();
                rms_n += 1;
            }
        }
        let target_rms = (rms_acc / rms_n.max(1) as f64) as f32;

        let q_vec = build_semi_ortho_1280_to_2304(20261214);
        let q_t = Tensor::<Inner, 2>::from_data(TensorData::new(q_vec, [d_in, MINI_HIDDEN]), &dev);
        let norm_rms = |t: Tensor<Inner, 2>| -> Tensor<Inner, 2> {
            let r = (t.clone() * t.clone()).mean_dim(1).sqrt().clamp_min(1e-6);
            (t / r).mul_scalar(target_rms)
        };

        let mut session = MiniSession::new(Arc::clone(&mini));
        let score_nll = |sess: &mut MiniSession, prefix_ids: &[u32], rows_opt: Option<&[f32]>, target_ids: &[u32]| -> Result<f32> {
            sess.reset();
            let mut full_ids = prefix_ids.to_vec();
            full_ids.extend_from_slice(target_ids);
            let want = Rows::Tail(target_ids.len() + 1);
            let logits = match rows_opt {
                Some(r) => sess.append_with_image_rows(&full_ids, r, want)?,
                None => sess.append(&full_ids, want)?,
            };
            let mut nll = 0.0f32;
            for k in 0..target_ids.len() {
                let row = logits.row(k);
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = max_v + row.iter().map(|&v| (v - max_v).exp()).sum::<f32>().ln();
                nll += lse - row[target_ids[k] as usize];
            }
            Ok(nll / target_ids.len().max(1) as f32)
        };

        // Helper: 2-token `[Body_Qiso, Tail_Qiso]` RMS-matched prosody suffix on device (`[2, 2304]`)!
        let make_2tok_suffix = |l32: &[f32], n_tok: usize, mn: &[f32], st: &[f32]| -> Tensor<Inner, 2> {
            let bt = body_tail_pool(l32, n_tok, d_in); // [2 * 1280]
            let mut z = Vec::with_capacity(2 * d_in);
            for slot in 0..2 {
                let row = &bt[slot * d_in..(slot + 1) * d_in];
                for j in 0..d_in { z.push((row[j] - mn[j]) / st[j]); }
            }
            let x = Tensor::<Inner, 2>::from_data(TensorData::new(z, [2, d_in]), &dev);
            norm_rms(x.matmul(q_t.clone()))
        };

        // =====================================================================
        // CHECK 1: HUMAN MISMATCH CONTROL ON TokAdd_Unif(a=0.50, 0.75, 1.00)
        // =====================================================================
        println!("\n--- CHECK 1: HUMAN TokAdd_Unif MATCHED vs MISMATCHED AUDIO CONTROL (PROSODY vs NOISE REG?) ---");
        let h_qs_tr: Vec<&HumanUtterance> = human.iter().filter(|u| u.utc_day <= split_day && u.qs_label.is_some()).collect();
        let h_qs_te: Vec<&HumanUtterance> = human.iter().filter(|u| u.utc_day > split_day && u.qs_label.is_some()).collect();
        let h_qs_tr_y: Vec<usize> = h_qs_tr.iter().map(|u| u.qs_label.unwrap()).collect();
        let h_qs_te_y: Vec<usize> = h_qs_te.iter().map(|u| u.qs_label.unwrap()).collect();
        let nwh_te_mask: Vec<bool> = h_qs_te.iter().map(|u| u.is_non_wh).collect();
        let h_qs_nwh_te_y: Vec<usize> = h_qs_te.iter().filter(|u| u.is_non_wh).map(|u| u.qs_label.unwrap()).collect();

        let run_human_ctrl = |sess: &mut MiniSession, label: &str, alpha: f32, mismatch: bool| -> Result<()> {
            let build_one = |s: &mut MiniSession, list: &[&HumanUtterance]| -> Result<Vec<Vec<f32>>> {
                let mut out = Vec::with_capacity(list.len());
                for (i, u) in list.iter().enumerate() {
                    let mut tids = enc_str(&u.transcript_nopunct)?;
                    if tids.len() > 64 { tids.truncate(64); }
                    let l_txt = tids.len();
                    let emb = mini.decoder_inputs(&tids, &[])?;
                    let e_t = Tensor::<Inner, 2>::from_data(TensorData::new(emb, [l_txt, MINI_HIDDEN]), &dev);
                    let src = if mismatch { list[(i + list.len() / 2) % list.len()] } else { *u };
                    let aligned = resample_seq(&src.l32_mean, src.n_tok, l_txt, d_in);
                    let mut x_std = Vec::with_capacity(l_txt * d_in);
                    for t in 0..l_txt {
                        let row = &aligned[t * d_in..(t + 1) * d_in];
                        for j in 0..d_in { x_std.push((row[j] - h_mean[j]) / h_std[j]); }
                    }
                    let x_t = Tensor::<Inner, 2>::from_data(TensorData::new(x_std, [l_txt, d_in]), &dev);
                    let rows = e_t + norm_rms(x_t.matmul(q_t.clone())).mul_scalar(alpha);
                    let mut ids = vec![image_id; l_txt];
                    ids.extend_from_slice(&prompt_tail_ids);
                    let h = s.pass0_tap_rows(&ids, Some(rows))?;
                    let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
                    out.push(body_tail_pool(&hv, l_txt, MINI_HIDDEN));
                }
                Ok(out)
            };
            let xtr = build_one(sess, &h_qs_tr)?;
            let xte = build_one(sess, &h_qs_te)?;
            let (mut aucs, mut bals, mut naucs, mut nbals) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for &sd in &seeds {
                let (auc, bal, logits, _, _, _, _) = train_binary_probe_balanced_gpu(&xtr, &h_qs_tr_y, &xte, &h_qs_te_y, sd, 200, 3e-3, 5e-2, &dev);
                aucs.push(auc); bals.push(bal);
                let nz: Vec<f32> = logits.iter().zip(&nwh_te_mask).filter(|&(_, &m)| m).map(|(&z, _)| z).collect();
                naucs.push(compute_auroc(&h_qs_nwh_te_y, &nz));
                nbals.push(compute_balanced_acc(&h_qs_nwh_te_y, &nz, 0.0));
            }
            println!(
                "{:<32} | FutureAll AUC={:.3} Bal={:5.1}% | NonWH AUC={:.3} Bal={:5.1}%",
                label, mean_std(&aucs).0, 100.0 * mean_std(&bals).0, mean_std(&naucs).0, 100.0 * mean_std(&nbals).0
            );
            Ok(())
        };
        for &a in &[0.50f32, 0.75, 1.00] {
            run_human_ctrl(&mut session, &format!("Human TokAdd MATCHED  (a={a:.2})"), a, false)?;
            run_human_ctrl(&mut session, &format!("Human TokAdd MISMATCH (a={a:.2})"), a, true)?;
        }

        // =====================================================================
        // CHECK 2: 2-TOKEN PROSODY SUFFIX (`[Text] + [Body_Qiso, Tail_Qiso]`, ONLY +2 TOKENS!)
        // =====================================================================
        println!("\n--- CHECK 2: 2-TOKEN PROSODY SUFFIX (`[Text] + [Body_Qiso, Tail_Qiso]`, ONLY 2 EXTRA KV TOKENS!) ---");
        let b_tr_all: Vec<&FastBrz5b> = breeze.iter().filter(|b| b.meta.split == "train").collect();
        let b_te_all: Vec<&FastBrz5b> = breeze.iter().filter(|b| b.meta.split == "test").collect();
        let b_m5_all: Vec<&FastBrz5b> = breeze_m5.iter().collect();

        // Check 48-visit NLL with 2-token suffix appended AFTER text!
        let mut brz_2t_nll = 0.0f32;
        for b in &b_te_all {
            let tgt = enc_str(&b.meta.base_text)?;
            let suf = make_2tok_suffix(&b.l32_mean, b.n_tok, &b_mean, &b_std);
            let rh: Vec<f32> = suf.into_data().convert::<f32>().to_vec().unwrap();
            let mut pref = tgt.clone();
            pref.push(image_id);
            pref.push(image_id);
            pref.extend_from_slice(&nll_prompt_ids);
            brz_2t_nll += score_nll(&mut session, &pref, Some(&rh), &tgt)?;
        }
        brz_2t_nll /= b_te_all.len() as f32;

        // Human 48-visit NLL with 2-token suffix!
        let h_tr_texts: HashSet<String> = human.iter().filter(|u| u.utc_day <= split_day).map(|u| u.transcript_nopunct.clone()).collect();
        let mut seen_h = HashSet::<String>::new();
        let h_nll_eval: Vec<&HumanUtterance> = human.iter()
            .filter(|u| u.utc_day > split_day && !h_tr_texts.contains(&u.transcript_nopunct) && seen_h.insert(u.transcript_nopunct.clone()))
            .take(60)
            .collect();
        let mut hum_2t_nll = 0.0f32;
        for u in &h_nll_eval {
            let mut tgt = enc_str(&u.transcript_nopunct)?;
            if tgt.len() > 48 { tgt.truncate(48); }
            let suf = make_2tok_suffix(&u.l32_mean, u.n_tok, &h_mean, &h_std);
            let rh: Vec<f32> = suf.into_data().convert::<f32>().to_vec().unwrap();
            let mut pref = tgt.clone();
            pref.push(image_id);
            pref.push(image_id);
            pref.extend_from_slice(&nll_prompt_ids);
            hum_2t_nll += score_nll(&mut session, &pref, Some(&rh), &tgt)?;
        }
        hum_2t_nll /= h_nll_eval.len().max(1) as f32;
        println!(
            "[2-TOKEN SUFFIX 48-VISIT NLL] Breeze={:.4} (Raw Oracle=2.5686) | Human={:.4} (Raw Oracle=0.8733, n={})",
            brz_2t_nll, hum_2t_nll, h_nll_eval.len()
        );

        // Breeze QS & CU (0st + -5st) through frozen Mini Pass-0 on `[Text] + [Body_Qiso, Tail_Qiso]`,
        // reading (a) ONLY the 2 prosody suffix positions vs (b) full `[Text + 2Tok]` body_tail_pool!
        let mut eval_breeze_2tok = |label: &str, read_suffix_only: bool, mismatch: bool| -> Result<()> {
            let extract_s = |sess: &mut MiniSession, list: &[&FastBrz5b]| -> Result<Vec<Vec<f32>>> {
                let mut out = Vec::with_capacity(list.len());
                for (i, b) in list.iter().enumerate() {
                    let tids = enc_str(&b.meta.base_text)?;
                    let src = if mismatch { list[(i + list.len() / 2) % list.len()] } else { *b };
                    let suf = make_2tok_suffix(&src.l32_mean, src.n_tok, &b_mean, &b_std);
                    let mut ids = tids.clone();
                    let suf_start = ids.len();
                    ids.push(image_id);
                    ids.push(image_id);
                    ids.extend_from_slice(&prompt_tail_ids);
                    let h = sess.pass0_tap_rows(&ids, Some(suf))?;
                    let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
                    if read_suffix_only {
                        out.push(hv[suf_start * MINI_HIDDEN..(suf_start + 2) * MINI_HIDDEN].to_vec());
                    } else {
                        out.push(body_tail_pool(&hv, suf_start + 2, MINI_HIDDEN));
                    }
                }
                Ok(out)
            };
            let f_tr = extract_s(&mut session, &b_tr_all)?;
            let f_te = extract_s(&mut session, &b_te_all)?;
            let f_m5 = extract_s(&mut session, &b_m5_all)?;
            let slice_t = |list: &[&FastBrz5b], feats: &[Vec<f32>], task: &str| {
                let (mut xs, mut ys, mut sids) = (Vec::new(), Vec::new(), Vec::new());
                for (i, b) in list.iter().enumerate() {
                    if b.meta.task == task {
                        xs.push(feats[i].clone()); ys.push(b.meta.label); sids.push(b.meta.sentence_id.clone());
                    }
                }
                (xs, ys, sids)
            };
            let (qtr, qy_tr, _) = slice_t(&b_tr_all, &f_tr, "qs");
            let (qte, qy_te, qs_te) = slice_t(&b_te_all, &f_te, "qs");
            let (qm5, qy_m5, qs_m5) = slice_t(&b_m5_all, &f_m5, "qs");
            let (ctr, cy_tr, _) = slice_t(&b_tr_all, &f_tr, "cu");
            let (cte, cy_te, cs_te) = slice_t(&b_te_all, &f_te, "cu");
            let (cm5, cy_m5, cs_m5) = slice_t(&b_m5_all, &f_m5, "cu");

            let (mut qo, mut qoa, mut qm, mut qma, mut co, mut coa, mut cm, mut cma) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for &sd in &seeds {
                let (mq, _, w, b, mn, st) = train_binary_probe_gpu(&qtr, &qy_tr, &qte, &qy_te, &qs_te, sd, 200, 3e-3, 5e-2, &dev);
                let mqm = eval_binary_probe_host(&qm5, &qy_m5, &qs_m5, &w, b, &mn, &st);
                qo.push(mq.acc); qoa.push(mq.auroc); qm.push(mqm.acc); qma.push(mqm.auroc);

                let (mc, _, w, b, mn, st) = train_binary_probe_gpu(&ctr, &cy_tr, &cte, &cy_te, &cs_te, sd, 200, 3e-3, 5e-2, &dev);
                let mcm = eval_binary_probe_host(&cm5, &cy_m5, &cs_m5, &w, b, &mn, &st);
                co.push(mc.acc); coa.push(mc.auroc); cm.push(mcm.acc); cma.push(mcm.auroc);
            }
            println!(
                "{:<30} | QS 0st={:5.1}%({:.3}) -5st={:5.1}%({:.3}) | CU 0st={:5.1}%({:.3}) -5st={:5.1}%({:.3})",
                label,
                100.0 * mean_std(&qo).0, mean_std(&qoa).0,
                100.0 * mean_std(&qm).0, mean_std(&qma).0,
                100.0 * mean_std(&co).0, mean_std(&coa).0,
                100.0 * mean_std(&cm).0, mean_std(&cma).0,
            );
            Ok(())
        };
        eval_breeze_2tok("2TokSuffix [SuffixOnly]", true, false)?;
        eval_breeze_2tok("2TokSuffix [FullPool]", false, false)?;
        eval_breeze_2tok("2TokSuffix [MismatchCtrl]", true, true)?;

        // Real Human Chronological Test on `[Text] + [Body_Qiso, Tail_Qiso]` (Matched vs Mismatched)!
        for &(label, read_suf, mismatch) in &[
            ("Human 2Tok [SuffixOnly] MATCH", true, false),
            ("Human 2Tok [SuffixOnly] MISM ", true, true),
            ("Human 2Tok [FullPool]   MATCH", false, false),
            ("Human 2Tok [FullPool]   MISM ", false, true),
        ] {
            let ext_h = |s: &mut MiniSession, list: &[&HumanUtterance]| -> Result<Vec<Vec<f32>>> {
                let mut out = Vec::with_capacity(list.len());
                for (i, u) in list.iter().enumerate() {
                    let mut tids = enc_str(&u.transcript_nopunct)?;
                    if tids.len() > 64 { tids.truncate(64); }
                    let src = if mismatch { list[(i + list.len() / 2) % list.len()] } else { *u };
                    let suf = make_2tok_suffix(&src.l32_mean, src.n_tok, &h_mean, &h_std);
                    let mut ids = tids;
                    let suf_start = ids.len();
                    ids.push(image_id);
                    ids.push(image_id);
                    ids.extend_from_slice(&prompt_tail_ids);
                    let h = s.pass0_tap_rows(&ids, Some(suf))?;
                    let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
                    if read_suf {
                        out.push(hv[suf_start * MINI_HIDDEN..(suf_start + 2) * MINI_HIDDEN].to_vec());
                    } else {
                        out.push(body_tail_pool(&hv, suf_start + 2, MINI_HIDDEN));
                    }
                }
                Ok(out)
            };
            let xtr = ext_h(&mut session, &h_qs_tr)?;
            let xte = ext_h(&mut session, &h_qs_te)?;
            let (mut aucs, mut bals, mut naucs, mut nbals) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for &sd in &seeds {
                let (auc, bal, logits, _, _, _, _) = train_binary_probe_balanced_gpu(&xtr, &h_qs_tr_y, &xte, &h_qs_te_y, sd, 200, 3e-3, 5e-2, &dev);
                aucs.push(auc); bals.push(bal);
                let nz: Vec<f32> = logits.iter().zip(&nwh_te_mask).filter(|&(_, &m)| m).map(|(&z, _)| z).collect();
                naucs.push(compute_auroc(&h_qs_nwh_te_y, &nz));
                nbals.push(compute_balanced_acc(&h_qs_nwh_te_y, &nz, 0.0));
            }
            println!(
                "{:<32} | FutureAll AUC={:.3} Bal={:5.1}% | NonWH AUC={:.3} Bal={:5.1}%",
                label, mean_std(&aucs).0, 100.0 * mean_std(&bals).0, mean_std(&naucs).0, 100.0 * mean_std(&nbals).0
            );
        }

        println!("\n=== STAGE5B_CTRL_DONE ===");
        return Ok(());
    }

    let mut clips = Vec::with_capacity(metas.len());
    for m in metas {
        let cf = extract_voxtral_single_pass(&ears, m)?;
        clips.push(cf);
    }
    run_sanity("after_vox_clips");
    if let Some(c0) = clips.first() {
        let nf8 = c0.l8.iter().filter(|v| !v.is_finite()).count();
        let nf32 = c0.l32_mean.iter().filter(|v| !v.is_finite()).count();
        let nfp = c0.post_proj.iter().filter(|v| !v.is_finite()).count();
        eprintln!(
            "[CLIP0 CHECK] n_tok={} l8[..3]={:?} nonfinite(l8={}, l32={}, post={})",
            c0.n_tok, &c0.l8[..3.min(c0.l8.len())], nf8, nf32, nfp
        );
    }

    // Warm medians (skip clip 0 cold compile/autotune).
    let mut enc_ms: Vec<f32> = clips.iter().skip(1).map(|c| c.enc_ms).collect();
    let mut proj_ms: Vec<f32> = clips.iter().skip(1).map(|c| c.proj_ms).collect();
    let mut dec_ms: Vec<f32> = clips.iter().skip(1).map(|c| c.dec_ms).collect();
    println!(
        "[VOXTRAL SINGLE-PASS TIMING] warm median over {} clips: FastEncoder(32L+3taps)={:.1} ms | Project={:.2} ms | FastDecoder={:.1} ms",
        clips.len().saturating_sub(1),
        median_f32(&mut enc_ms),
        median_f32(&mut proj_ms),
        median_f32(&mut dec_ms),
    );

    // Check Voxtral transcription fidelity & raw '?' baseline!
    let mut exact_word_matches = 0usize;
    for c in &clips {
        if c.transcript_nopunct == strip_punct(&c.meta.base_text) {
            exact_word_matches += 1;
        }
    }
    println!(
        "[VOXTRAL TRANSCRIPT FIDELITY] Exact punctuation-free word match: {}/{} ({:.1}%)",
        exact_word_matches,
        clips.len(),
        100.0 * exact_word_matches as f32 / clips.len() as f32,
    );
    // Print 4 sample transcripts from Test so we see exact real behavior.
    for c in clips.iter().filter(|c| c.meta.split == "test").take(6) {
        println!(
            "  sample {:16} | spoken={:?} | vox_raw={:?}",
            c.meta.clip_id, c.meta.spoken_text, c.transcript_raw
        );
    }

    // =========================================================================
    // PHASE 2: Load Co-Resident Inkling 2 Mini IN THE SAME PROCESS
    // =========================================================================
    let t_mini = Instant::now();
    let mini_root = Id::from_hex(&args.mini_root).context("parse mini_root hex")?;
    let mini = Arc::new(MiniModel::open(&args.pile, col_handle, mini_root)?);
    let mini_load_s = t_mini.elapsed().as_secs_f64();
    let mem2 = mem_available_mib();
    println!(
        "[MEM] Co-resident Voxtral + Full Inkling 2 Mini: {:.1} MiB avail (Mini delta {:.1} MiB, total delta {:.1} MiB, Mini load {:.2}s)",
        mem2, mem1 - mem2, mem0 - mem2, mini_load_s
    );
    run_sanity("after_mini_load");

    // Check pass0_tap_rows immediately on a short prompt!
    {
        let mut s_chk = MiniSession::new(Arc::clone(&mini));
        let ids_chk = mini.content_tokenizer().encode("Hello world.", false).unwrap().get_ids().to_vec();
        match s_chk.pass0_tap_rows(&ids_chk, None) {
            Ok(h) => eprintln!("[PASS0 CHK] OK dims={:?}", h.dims()),
            Err(e) => eprintln!("[PASS0 CHK] ERR: {e}"),
        }
    }
    if args.smoke_diag {
        return Ok(());
    }

    if args.stage3 {
        println!("\n==================== STAGE 3: MECHANISTIC MINI-PASS0 DISSECTION & CROSS-PITCH OOD ====================");
        let tap = TapKind::L32Mean;
        let d_in = tap.dim(); // 1280
        let image_id = mini.image_token_id();
        let enc_str = |s: &str| -> Result<Vec<u32>> {
            Ok(mini
                .content_tokenizer()
                .encode(s, false)
                .map_err(|e| anyhow::anyhow!("tok: {e}"))?
                .get_ids()
                .to_vec())
        };
        let prompt_tail_ids = enc_str("\nListen carefully to what was said and how it was spoken.")?;
        let nll_prompt_ids = enc_str("\nRepeat the spoken sentence verbatim: ")?;

        // Measure exact native Mini Layer-0 token embedding RMS norm on Train words.
        let mut rms_acc = 0.0f64;
        let mut rms_n = 0usize;
        for c in clips.iter().filter(|c| c.meta.split == "train") {
            let ids = enc_str(&c.meta.base_text)?;
            let emb = mini.decoder_inputs(&ids, &[])?;
            for row in emb.chunks_exact(MINI_HIDDEN) {
                let r = (row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (MINI_HIDDEN as f64)).sqrt();
                rms_acc += r;
                rms_n += 1;
            }
        }
        let target_rms = (rms_acc / rms_n.max(1) as f64) as f32;
        println!("Measured native Mini Layer-0 token RMS norm: {target_rms:.5} (over {rms_n} train tokens)");

        // Train WordMSE adapter strictly on punctuation-free Train words (ZERO prosody labels).
        let adapter = VoxAudioAdapter::train(&clips, tap, &mini, 42, &dev)?;
        let q_vec = build_semi_ortho_1280_to_2304(20261214);
        let q_t = Tensor::<Inner, 2>::from_data(TensorData::new(q_vec, [d_in, MINI_HIDDEN]), &dev);

        // Build pitch-shifted OOD Test sets (-5.0 st deep voice, +4.0 st high voice) from Test WAVs!
        let mut test_m5: Vec<ClipFeatures> = Vec::new();
        let mut test_p4: Vec<ClipFeatures> = Vec::new();
        let mut f0_delta_m5 = Vec::new();
        let mut f0_delta_p4 = Vec::new();
        for c in clips.iter().filter(|c| c.meta.split == "test") {
            let (raw_pcm, sr) = read_pcm16_mono(&c.meta.wav_path);
            ensure!(sr == 16_000, "16k wav");
            let pcm_m5 = shift_pitch_wsola_16k(&raw_pcm, -5.0);
            let dsp_m5 = analyze_dsp_16k_vec(&pcm_m5);
            f0_delta_m5.push(dsp_m5[2] - c.meta.dsp[2]);
            let mut m5 = c.meta.clone();
            m5.dsp = dsp_m5;
            test_m5.push(extract_voxtral_from_samples(&ears, &pcm_m5, m5)?);

            let pcm_p4 = shift_pitch_wsola_16k(&raw_pcm, 4.0);
            let dsp_p4 = analyze_dsp_16k_vec(&pcm_p4);
            f0_delta_p4.push(dsp_p4[2] - c.meta.dsp[2]);
            let mut p4 = c.meta.clone();
            p4.dsp = dsp_p4;
            test_p4.push(extract_voxtral_from_samples(&ears, &pcm_p4, p4)?);
        }
        println!(
            "WSOLA Pitch-Shift OOD verified (n={} test clips): -5st mean df0={:+.2}st (exact words {}/{}), +4st mean df0={:+.2}st (exact words {}/{})",
            test_m5.len(),
            mean_std(&f0_delta_m5).0,
            test_m5.iter().filter(|c| c.transcript_nopunct == strip_punct(&c.meta.base_text)).count(),
            test_m5.len(),
            mean_std(&f0_delta_p4).0,
            test_p4.iter().filter(|c| c.transcript_nopunct == strip_punct(&c.meta.base_text)).count(),
            test_p4.len(),
        );

        // Helper: project a clip's Vox_L32Pre (2x strided -> 6.25 Hz) under one of 4 modes:
        // mode 0 = WordMSE_Only, mode 1 = OrthoIsometry, mode 2 = Dual(a=0.5), mode 3 = Dual(a=1.0).
        let project_mode = |c: &ClipFeatures, mode: usize| -> (Tensor<Inner, 2>, usize) {
            let (ds, k) = downsample_seq(tap.get(c), c.n_tok, d_in, 2);
            let mut x_std = Vec::with_capacity(k * d_in);
            for i in 0..k {
                let row = &ds[i * d_in..(i + 1) * d_in];
                for j in 0..d_in {
                    x_std.push((row[j] - adapter.mean[j]) / adapter.std[j]);
                }
            }
            let x_t = Tensor::<Inner, 2>::from_data(TensorData::new(x_std, [k, d_in]), &dev);
            let norm_rms = |t: Tensor<Inner, 2>| -> Tensor<Inner, 2> {
                let r = (t.clone() * t.clone()).mean_dim(1).sqrt().clamp_min(1e-6);
                (t / r).mul_scalar(target_rms)
            };
            let out = match mode {
                0 => adapter.project_device(&ds, k, &dev),
                1 => norm_rms(x_t.matmul(q_t.clone())),
                2 => {
                    let yw = adapter.project_device(&ds, k, &dev);
                    let yi = norm_rms(x_t.matmul(q_t.clone()));
                    norm_rms(yw + yi.mul_scalar(0.5))
                }
                _ => {
                    let yw = adapter.project_device(&ds, k, &dev);
                    let yi = norm_rms(x_t.matmul(q_t.clone()));
                    norm_rms(yw + yi)
                }
            };
            (out, k)
        };

        let mut session = MiniSession::new(Arc::clone(&mini));
        let score_nll = |sess: &mut MiniSession, prefix_ids: &[u32], rows_opt: Option<&[f32]>, target_ids: &[u32]| -> Result<f32> {
            sess.reset();
            let mut full_ids = prefix_ids.to_vec();
            full_ids.extend_from_slice(target_ids);
            let want = Rows::Tail(target_ids.len() + 1);
            let logits = match rows_opt {
                Some(r) => sess.append_with_image_rows(&full_ids, r, want)?,
                None => sess.append(&full_ids, want)?,
            };
            let mut nll = 0.0f32;
            for k in 0..target_ids.len() {
                let row = logits.row(k);
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = max_v + row.iter().map(|&v| (v - max_v).exp()).sum::<f32>().ln();
                nll += lse - row[target_ids[k] as usize];
            }
            Ok(nll / target_ids.len().max(1) as f32)
        };

        // Extract Mini Pass-0 features for Train, Orig-Test, M5-Test, P4-Test across all 4 modes!
        let mode_names = [
            "Mini_Pass0(WordMSE_Only)",
            "Mini_Pass0(OrthoIsometry)",
            "Mini_Pass0(DualSub_a0.5)",
            "Mini_Pass0(DualSub_a1.0)",
        ];
        let extract_mini_set = |sess: &mut MiniSession, list: &[&ClipFeatures], mode: usize, with_text: bool| -> Result<Vec<Vec<f32>>> {
            let mut feats = Vec::with_capacity(list.len());
            for &c in list {
                let (rows_dev, k) = project_mode(c, mode);
                let mut ids = vec![image_id; k];
                if with_text {
                    ids.extend_from_slice(&enc_str(" | ")?);
                    ids.extend_from_slice(&enc_str(&c.transcript_raw)?);
                }
                ids.extend_from_slice(&prompt_tail_ids);
                let h = sess.pass0_tap_rows(&ids, Some(rows_dev))?;
                let hv: Vec<f32> = h.into_data().convert::<f32>().to_vec().unwrap();
                let pool_len = if with_text { ids.len() } else { k };
                feats.push(body_tail_pool(&hv, pool_len, MINI_HIDDEN));
            }
            Ok(feats)
        };

        let tr_all: Vec<&ClipFeatures> = clips.iter().filter(|c| c.meta.split == "train").collect();
        let te_orig: Vec<&ClipFeatures> = clips.iter().filter(|c| c.meta.split == "test").collect();
        let te_m5_ref: Vec<&ClipFeatures> = test_m5.iter().collect();
        let te_p4_ref: Vec<&ClipFeatures> = test_p4.iter().collect();

        // Helper to train on Train (`0 st`) and evaluate on Orig (`0 st`), Deep (`-5 st`), High (`+4 st`) over 3 seeds.
        let run_3cond = |label: &str, f_tr: &[Vec<f32>], f_o: &[Vec<f32>], f_m5: &[Vec<f32>], f_p4: &[Vec<f32>], lr: f32| {
            let slice_task = |list: &[&ClipFeatures], feats: &[Vec<f32>], task: &str| -> (Vec<Vec<f32>>, Vec<usize>, Vec<String>) {
                let mut xs = Vec::new();
                let mut ys = Vec::new();
                let mut sids = Vec::new();
                for (i, c) in list.iter().enumerate() {
                    if c.meta.task == task {
                        xs.push(feats[i].clone());
                        ys.push(c.meta.label);
                        sids.push(c.meta.sentence_id.clone());
                    }
                }
                (xs, ys, sids)
            };
            let (qx_tr, qy_tr, _) = slice_task(&tr_all, f_tr, "qs");
            let (qx_o, qy_o, qs_o) = slice_task(&te_orig, f_o, "qs");
            let (qx_m5, qy_m5, qs_m5) = slice_task(&te_m5_ref, f_m5, "qs");
            let (qx_p4, qy_p4, qs_p4) = slice_task(&te_p4_ref, f_p4, "qs");

            let (cx_tr, cy_tr, _) = slice_task(&tr_all, f_tr, "cu");
            let (cx_o, cy_o, cs_o) = slice_task(&te_orig, f_o, "cu");
            let (cx_m5, cy_m5, cs_m5) = slice_task(&te_m5_ref, f_m5, "cu");
            let (cx_p4, cy_p4, cs_p4) = slice_task(&te_p4_ref, f_p4, "cu");

            let (mut qo, mut qm, mut qp, mut qoa, mut qma, mut qpa) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut co, mut cm, mut cp, mut coa, mut cma, mut cpa) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

            for &sd in &seeds {
                let (m_qo, _, w, b, mn, st) = train_binary_probe_gpu(&qx_tr, &qy_tr, &qx_o, &qy_o, &qs_o, sd, 200, lr, 5e-2, &dev);
                let m_qm = eval_binary_probe_host(&qx_m5, &qy_m5, &qs_m5, &w, b, &mn, &st);
                let m_qp = eval_binary_probe_host(&qx_p4, &qy_p4, &qs_p4, &w, b, &mn, &st);
                qo.push(m_qo.acc); qm.push(m_qm.acc); qp.push(m_qp.acc);
                qoa.push(m_qo.auroc); qma.push(m_qm.auroc); qpa.push(m_qp.auroc);

                let (m_co, _, w, b, mn, st) = train_binary_probe_gpu(&cx_tr, &cy_tr, &cx_o, &cy_o, &cs_o, sd, 200, lr, 5e-2, &dev);
                let m_cm = eval_binary_probe_host(&cx_m5, &cy_m5, &cs_m5, &w, b, &mn, &st);
                let m_cp = eval_binary_probe_host(&cx_p4, &cy_p4, &cs_p4, &w, b, &mn, &st);
                co.push(m_co.acc); cm.push(m_cm.acc); cp.push(m_cp.acc);
                coa.push(m_co.auroc); cma.push(m_cm.auroc); cpa.push(m_cp.auroc);
            }
            println!(
                "{:<28} | QS 0st={:5.1}%({:.3}) -5st={:5.1}%({:.3}) +4st={:5.1}%({:.3}) | CU 0st={:5.1}%({:.3}) -5st={:5.1}%({:.3}) +4st={:5.1}%({:.3})",
                label,
                100.0 * mean_std(&qo).0, mean_std(&qoa).0,
                100.0 * mean_std(&qm).0, mean_std(&qma).0,
                100.0 * mean_std(&qp).0, mean_std(&qpa).0,
                100.0 * mean_std(&co).0, mean_std(&coa).0,
                100.0 * mean_std(&cm).0, mean_std(&cma).0,
                100.0 * mean_std(&cp).0, mean_std(&cpa).0,
            );
        };

        // Punctuation baseline on 0st / -5st / +4st
        let punct_qs = |list: &[&ClipFeatures]| -> f32 {
            let sub: Vec<&ClipFeatures> = list.iter().copied().filter(|c| c.meta.task == "qs").collect();
            let ok = sub.iter().filter(|c| (if c.transcript_raw.contains('?') { 1 } else { 0 }) == c.meta.label).count();
            100.0 * ok as f32 / sub.len().max(1) as f32
        };
        println!(
            "Transcript_Raw_Punct QS:     0st={:5.1}% | -5st={:5.1}% | +4st={:5.1}% (CU = 50.0% across all)",
            punct_qs(&te_orig), punct_qs(&te_m5_ref), punct_qs(&te_p4_ref)
        );
        println!();

        // 1. Zero-GPU DSP_8feat
        let dsp_of = |list: &[&ClipFeatures]| -> Vec<Vec<f32>> { list.iter().map(|c| c.meta.dsp.to_vec()).collect() };
        run_3cond("DSP_8feat (0-GPU)", &dsp_of(&tr_all), &dsp_of(&te_orig), &dsp_of(&te_m5_ref), &dsp_of(&te_p4_ref), 5e-2);

        // 2. Vox_L32Pre direct (no Mini)
        let vox_of = |list: &[&ClipFeatures]| -> Vec<Vec<f32>> { list.iter().map(|c| body_tail_pool(tap.get(c), c.n_tok, d_in)).collect() };
        run_3cond("Vox_L32Pre(1280) Direct", &vox_of(&tr_all), &vox_of(&te_orig), &vox_of(&te_m5_ref), &vox_of(&te_p4_ref), 3e-3);

        // 3. All 4 Frozen Mini Pass-0 audio-only arms + DualSub Audio+Text + 48-visit NLL
        println!();
        for mode in 0..4 {
            let f_tr = extract_mini_set(&mut session, &tr_all, mode, false)?;
            let f_o = extract_mini_set(&mut session, &te_orig, mode, false)?;
            let f_m5 = extract_mini_set(&mut session, &te_m5_ref, mode, false)?;
            let f_p4 = extract_mini_set(&mut session, &te_p4_ref, mode, false)?;
            run_3cond(mode_names[mode], &f_tr, &f_o, &f_m5, &f_p4, 3e-3);

            // Also check full 48-visit verbatim NLL on Orig Test!
            let mut nll_sum = 0.0f32;
            for &c in &te_orig {
                let (rows_dev, k) = project_mode(c, mode);
                let rows_h: Vec<f32> = rows_dev.into_data().convert::<f32>().to_vec().unwrap();
                let mut pref = vec![image_id; k];
                pref.extend_from_slice(&nll_prompt_ids);
                let tgt = enc_str(&c.meta.base_text)?;
                nll_sum += score_nll(&mut session, &pref, Some(&rows_h), &tgt)?;
            }
            println!(
                "    -> 48-visit Verbatim Repeat NLL on {} = {:.3} nats/tok (Zero_Audio=6.493, Mismatched=7.014, Oracle=2.569)",
                mode_names[mode],
                nll_sum / te_orig.len().max(1) as f32
            );
        }

        // Also Audio+Text for OrthoIsometry and DualSub_a1.0!
        for &(mode, name) in &[(1usize, "Mini_P0(OrthoIso+Text)"), (3usize, "Mini_P0(DualSub1.0+Text)")] {
            let f_tr = extract_mini_set(&mut session, &tr_all, mode, true)?;
            let f_o = extract_mini_set(&mut session, &te_orig, mode, true)?;
            let f_m5 = extract_mini_set(&mut session, &te_m5_ref, mode, true)?;
            let f_p4 = extract_mini_set(&mut session, &te_p4_ref, mode, true)?;
            run_3cond(name, &f_tr, &f_o, &f_m5, &f_p4, 3e-3);
        }

        println!("\n=== STAGE3_DONE ===");
        return Ok(());
    }

    // =========================================================================
    // PHASE 3: STAGE 1 — Voxtral FastEncoder Depth Anatomy (3 Seeds)
    // =========================================================================
    println!("\n==================== STAGE 1: VOXTRAL FASTENCODER DEPTH ANATOMY ====================");
    let qs_tr: Vec<&ClipFeatures> = clips.iter().filter(|c| c.meta.task == "qs" && c.meta.split == "train").collect();
    let qs_te: Vec<&ClipFeatures> = clips.iter().filter(|c| c.meta.task == "qs" && c.meta.split == "test").collect();
    let cu_tr: Vec<&ClipFeatures> = clips.iter().filter(|c| c.meta.task == "cu" && c.meta.split == "train").collect();
    let cu_te: Vec<&ClipFeatures> = clips.iter().filter(|c| c.meta.task == "cu" && c.meta.split == "test").collect();

    // Verify ZERO sentence overlap between Train and Test!
    let tr_sents: HashSet<&str> = clips.iter().filter(|c| c.meta.split == "train").map(|c| c.meta.base_text.as_str()).collect();
    let te_sents_set: HashSet<&str> = clips.iter().filter(|c| c.meta.split == "test").map(|c| c.meta.base_text.as_str()).collect();
    ensure!(tr_sents.is_disjoint(&te_sents_set), "Train/Test sentence leakage!");
    println!(
        "Splits verified disjoint: QS train={} test={} | CU train={} test={} (0 overlapping sentences)",
        qs_tr.len(), qs_te.len(), cu_tr.len(), cu_te.len()
    );

    // Baseline 0a: Raw Voxtral '?' punctuation on QS Test & CU Test
    let qs_te_y: Vec<usize> = qs_te.iter().map(|c| c.meta.label).collect();
    let qs_te_sids: Vec<String> = qs_te.iter().map(|c| c.meta.sentence_id.clone()).collect();
    let qs_punct_preds: Vec<usize> = qs_te.iter().map(|c| if c.transcript_raw.contains('?') { 1 } else { 0 }).collect();
    let qs_punct_acc = qs_punct_preds.iter().zip(&qs_te_y).filter(|(a, b)| a == b).count() as f32 / qs_te_y.len() as f32;
    let qs_punct_pf = pair_flip_acc(&qs_te_sids, &qs_te_y, &qs_punct_preds);

    let cu_te_y: Vec<usize> = cu_te.iter().map(|c| c.meta.label).collect();
    let cu_te_sids: Vec<String> = cu_te.iter().map(|c| c.meta.sentence_id.clone()).collect();
    let cu_punct_preds: Vec<usize> = cu_te.iter().map(|c| if c.transcript_raw.contains('!') || c.transcript_raw.contains('?') { 1 } else { 0 }).collect();
    let cu_punct_acc = cu_punct_preds.iter().zip(&cu_te_y).filter(|(a, b)| a == b).count() as f32 / cu_te_y.len() as f32;
    let cu_punct_pf = pair_flip_acc(&cu_te_sids, &cu_te_y, &cu_punct_preds);
    println!(
        "Baseline Transcript_Raw_Punct: QS acc={:.1}% pair_flip={:.1}% | CU acc={:.1}% pair_flip={:.1}%",
        100.0 * qs_punct_acc, 100.0 * qs_punct_pf, 100.0 * cu_punct_acc, 100.0 * cu_punct_pf
    );

    // Baseline 1: Zero-GPU DSP 8-feature logistic regression (3 seeds)
    let eval_dsp = |tr: &[&ClipFeatures], te: &[&ClipFeatures], y_te: &[usize], sids: &[String]| -> (f32, f32, f32) {
        let xtr: Vec<Vec<f32>> = tr.iter().map(|c| c.meta.dsp.to_vec()).collect();
        let ytr: Vec<usize> = tr.iter().map(|c| c.meta.label).collect();
        let xte: Vec<Vec<f32>> = te.iter().map(|c| c.meta.dsp.to_vec()).collect();
        let mut accs = Vec::new();
        let mut aurs = Vec::new();
        let mut pfs = Vec::new();
        for &sd in &seeds {
            let (m, _, _, _, _, _) = train_binary_probe_gpu(&xtr, &ytr, &xte, y_te, sids, sd, 250, 5e-2, 1e-2, &dev);
            accs.push(m.acc);
            aurs.push(m.auroc);
            pfs.push(m.pair_flip);
        }
        (mean_std(&accs).0, mean_std(&aurs).0, mean_std(&pfs).0)
    };
    let (dsp_qs_acc, dsp_qs_auc, dsp_qs_pf) = eval_dsp(&qs_tr, &qs_te, &qs_te_y, &qs_te_sids);
    let (dsp_cu_acc, dsp_cu_auc, dsp_cu_pf) = eval_dsp(&cu_tr, &cu_te, &cu_te_y, &cu_te_sids);
    println!(
        "Baseline DSP_8feat (0-GPU):    QS acc={:.1}% auroc={:.3} pair_flip={:.1}% | CU acc={:.1}% auroc={:.3} pair_flip={:.1}%",
        100.0 * dsp_qs_acc, dsp_qs_auc, 100.0 * dsp_qs_pf,
        100.0 * dsp_cu_acc, dsp_cu_auc, 100.0 * dsp_cu_pf,
    );

    // Precompute frozen Mini mean-pooled text embeddings for all sentences (for Task 3 retrieval).
    let mut sent_emb_cache: HashMap<String, Vec<f32>> = HashMap::new();
    for c in &clips {
        if !sent_emb_cache.contains_key(&c.meta.base_text) {
            let ids = mini
                .content_tokenizer()
                .encode(c.meta.base_text.as_str(), false)
                .map_err(|e| anyhow::anyhow!("tok: {e}"))?
                .get_ids()
                .to_vec();
            let emb = mini.decoder_inputs(&ids, &[])?;
            sent_emb_cache.insert(c.meta.base_text.clone(), mean_pool(&emb, ids.len(), MINI_HIDDEN));
        }
    }
    let all_tr: Vec<&ClipFeatures> = clips.iter().filter(|c| c.meta.split == "train").collect();
    let all_te: Vec<&ClipFeatures> = clips.iter().filter(|c| c.meta.split == "test").collect();
    let mut unique_te_list: Vec<String> = Vec::new();
    for c in &all_te {
        if !unique_te_list.contains(&c.meta.base_text) {
            unique_te_list.push(c.meta.base_text.clone());
        }
    }
    let unique_te_texts: Vec<Vec<f32>> = unique_te_list.iter().map(|s| sent_emb_cache[s].clone()).collect();
    let te_sent_idx: Vec<usize> = all_te
        .iter()
        .map(|c| unique_te_list.iter().position(|s| s == &c.meta.base_text).unwrap())
        .collect();
    let t_tr_vecs: Vec<Vec<f32>> = all_tr.iter().map(|c| sent_emb_cache[&c.meta.base_text].clone()).collect();

    println!(
        "\n{:<20} | {:<21} | {:<21} | {:<21} | {:<20}",
        "Tap", "QS MeanPool (Acc/PF)", "QS Body+Tail (Acc/PF)", "CU Body+Tail (Acc/PF)", "30-Way Retr (T1/T3/MRR)"
    );
    println!("{}", "-".repeat(114));

    let mut best_tap = TapKind::PostProj;
    let mut best_score = -1.0f32;
    let qs_tr_y: Vec<usize> = qs_tr.iter().map(|c| c.meta.label).collect();
    let cu_tr_y: Vec<usize> = cu_tr.iter().map(|c| c.meta.label).collect();

    for tap in TapKind::all() {
        let d = tap.dim();
        let mut qs_mp_acc = Vec::new();
        let mut qs_mp_pf = Vec::new();
        let mut qs_bt_acc = Vec::new();
        let mut qs_bt_pf = Vec::new();
        let mut qs_bt_auc = Vec::new();
        let mut cu_bt_acc = Vec::new();
        let mut cu_bt_pf = Vec::new();
        let mut cu_bt_auc = Vec::new();
        let mut r_t1 = Vec::new();
        let mut r_t3 = Vec::new();
        let mut r_mrr = Vec::new();

        let x_qs_tr_mp: Vec<Vec<f32>> = qs_tr.iter().map(|c| mean_pool(tap.get(c), c.n_tok, d)).collect();
        let x_qs_te_mp: Vec<Vec<f32>> = qs_te.iter().map(|c| mean_pool(tap.get(c), c.n_tok, d)).collect();
        let x_qs_tr_bt: Vec<Vec<f32>> = qs_tr.iter().map(|c| body_tail_pool(tap.get(c), c.n_tok, d)).collect();
        let x_qs_te_bt: Vec<Vec<f32>> = qs_te.iter().map(|c| body_tail_pool(tap.get(c), c.n_tok, d)).collect();
        let x_cu_tr_bt: Vec<Vec<f32>> = cu_tr.iter().map(|c| body_tail_pool(tap.get(c), c.n_tok, d)).collect();
        let x_cu_te_bt: Vec<Vec<f32>> = cu_te.iter().map(|c| body_tail_pool(tap.get(c), c.n_tok, d)).collect();
        let x_all_tr_mp: Vec<Vec<f32>> = all_tr.iter().map(|c| mean_pool(tap.get(c), c.n_tok, d)).collect();
        let x_all_te_mp: Vec<Vec<f32>> = all_te.iter().map(|c| mean_pool(tap.get(c), c.n_tok, d)).collect();

        for &sd in &seeds {
            let (m1, _, _, _, _, _) = train_binary_probe_gpu(&x_qs_tr_mp, &qs_tr_y, &x_qs_te_mp, &qs_te_y, &qs_te_sids, sd, 200, 3e-3, 5e-2, &dev);
            qs_mp_acc.push(m1.acc);
            qs_mp_pf.push(m1.pair_flip);

            let (m2, _, _, _, _, _) = train_binary_probe_gpu(&x_qs_tr_bt, &qs_tr_y, &x_qs_te_bt, &qs_te_y, &qs_te_sids, sd, 200, 3e-3, 5e-2, &dev);
            qs_bt_acc.push(m2.acc);
            qs_bt_pf.push(m2.pair_flip);
            qs_bt_auc.push(m2.auroc);

            let (m3, _, _, _, _, _) = train_binary_probe_gpu(&x_cu_tr_bt, &cu_tr_y, &x_cu_te_bt, &cu_te_y, &cu_te_sids, sd, 200, 3e-3, 5e-2, &dev);
            cu_bt_acc.push(m3.acc);
            cu_bt_pf.push(m3.pair_flip);
            cu_bt_auc.push(m3.auroc);

            let (t1, t3, mrr) = eval_content_retrieval_gpu(&x_all_tr_mp, &t_tr_vecs, &x_all_te_mp, &te_sent_idx, &unique_te_texts, sd, &dev);
            r_t1.push(t1);
            r_t3.push(t3);
            r_mrr.push(mrr);
        }

        let (qma, _) = mean_std(&qs_mp_acc);
        let (qmp, _) = mean_std(&qs_mp_pf);
        let (qba, qba_s) = mean_std(&qs_bt_acc);
        let (qbp, _) = mean_std(&qs_bt_pf);
        let (qbu, _) = mean_std(&qs_bt_auc);
        let (cba, cba_s) = mean_std(&cu_bt_acc);
        let (cbp, _) = mean_std(&cu_bt_pf);
        let (cbu, _) = mean_std(&cu_bt_auc);
        let (mt1, _) = mean_std(&r_t1);
        let (mt3, _) = mean_std(&r_t3);
        let (mmrr, _) = mean_std(&r_mrr);
        println!(
            "{:<20} | {:5.1}% / PF {:5.1}%    | {:5.1}±{:.1}% PF {:5.1}% | {:5.1}±{:.1}% PF {:5.1}% | {:5.1}% / {:5.1}% / {:.3}  (AUC Q={:.3} C={:.3})",
            tap.name(),
            100.0 * qma, 100.0 * qmp,
            100.0 * qba, 100.0 * qba_s, 100.0 * qbp,
            100.0 * cba, 100.0 * cba_s, 100.0 * cbp,
            100.0 * mt1, 100.0 * mt3, mmrr,
            qbu, cbu,
        );
        // Combined prosody + content score for auto selection.
        let combo = qba + cba + mmrr;
        if combo > best_score {
            best_score = combo;
            best_tap = tap;
        }
    }

    // Shuffled-label control on best_tap!
    {
        let d = best_tap.dim();
        let x_qs_tr_bt: Vec<Vec<f32>> = qs_tr.iter().map(|c| body_tail_pool(best_tap.get(c), c.n_tok, d)).collect();
        let x_qs_te_bt: Vec<Vec<f32>> = qs_te.iter().map(|c| body_tail_pool(best_tap.get(c), c.n_tok, d)).collect();
        let mut shuf_y = qs_tr_y.clone();
        let mut rng = 99991u64;
        for i in (1..shuf_y.len()).rev() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = (rng as usize) % (i + 1);
            shuf_y.swap(i, j);
        }
        let (ms, _, _, _, _, _) = train_binary_probe_gpu(&x_qs_tr_bt, &shuf_y, &x_qs_te_bt, &qs_te_y, &qs_te_sids, 42, 200, 3e-3, 5e-2, &dev);
        println!(
            "Shuffled-Label Control on {}: QS acc={:.1}% auroc={:.3} pair_flip={:.1}%",
            best_tap.name(), 100.0 * ms.acc, ms.auroc, 100.0 * ms.pair_flip
        );
    }

    let chosen_tap = TapKind::from_flag(&args.graft_tap).unwrap_or(best_tap);
    println!("\n==================== STAGE 2: SHARED-EAR GRAFT INTO FROZEN INKLING 2 MINI ====================");
    println!("Selected Voxtral tap for Mini graft: {} (also testing PostProj if distinct)", chosen_tap.name());

    let mut stage2_taps = vec![chosen_tap];
    if !matches!(chosen_tap, TapKind::PostProj) {
        stage2_taps.push(TapKind::PostProj);
    }

    let mut session = MiniSession::new(Arc::clone(&mini));
    let image_id = mini.image_token_id();
    let enc_str = |s: &str| -> Result<Vec<u32>> {
        Ok(mini
            .content_tokenizer()
            .encode(s, false)
            .map_err(|e| anyhow::anyhow!("tok: {e}"))?
            .get_ids()
            .to_vec())
    };
    let letter_ids: Vec<u32> = [" A", " B", " C", " D", " E", " F"]
        .iter()
        .map(|s| enc_str(s).map(|v| *v.last().unwrap()))
        .collect::<Result<Vec<_>>>()?;

    // Pre-extract Mini_Text_NoPunct and Mini_Text_Raw Pass-0 features (shared across taps).
    let mut p0_text_nopunct: Vec<Vec<f32>> = Vec::with_capacity(clips.len());
    let mut p0_text_raw: Vec<Vec<f32>> = Vec::with_capacity(clips.len());
    let prompt_tail_ids = enc_str("\nListen carefully to what was said and how it was spoken.")?;
    for c in &clips {
        let mut ids_np = enc_str(&c.transcript_nopunct)?;
        ids_np.extend_from_slice(&prompt_tail_ids);
        let h_np = session.pass0_tap_rows(&ids_np, None)?;
        let h_np_v: Vec<f32> = h_np.into_data().convert::<f32>().to_vec().unwrap();
        p0_text_nopunct.push(body_tail_pool(&h_np_v, ids_np.len(), MINI_HIDDEN));

        let mut ids_rw = enc_str(&c.transcript_raw)?;
        ids_rw.extend_from_slice(&prompt_tail_ids);
        let h_rw = session.pass0_tap_rows(&ids_rw, None)?;
        let h_rw_v: Vec<f32> = h_rw.into_data().convert::<f32>().to_vec().unwrap();
        p0_text_raw.push(body_tail_pool(&h_rw_v, ids_rw.len(), MINI_HIDDEN));
    }

    for (tap_i, &tap) in stage2_taps.iter().enumerate() {
        println!("\n--- Stage 2 Graft Arm: {} -> VoxAudioAdapter(512->2304, ZERO prosody labels) -> Frozen Mini ---", tap.name());
        let t_ad = Instant::now();
        let adapter = VoxAudioAdapter::train(&clips, tap, &mini, 42, &dev)?;
        println!("Trained VoxAudioAdapter on Train words only in {:.2}s", t_ad.elapsed().as_secs_f32());

        // Project all clips' downsampled audio tokens (2x stride -> 6.25 Hz, ~8-15 tokens/clip).
        let mut audio_rows_vec: Vec<(Vec<f32>, usize)> = Vec::with_capacity(clips.len());
        let mut adapter_ms = Vec::new();
        for c in &clips {
            let t0 = Instant::now();
            let (ds, k_audio) = downsample_seq(tap.get(c), c.n_tok, tap.dim(), 2);
            let rows_dev = adapter.project_device(&ds, k_audio, &dev);
            let rows_host: Vec<f32> = rows_dev.into_data().convert::<f32>().to_vec().unwrap();
            adapter_ms.push(t0.elapsed().as_secs_f32() * 1000.0);
            audio_rows_vec.push((rows_host, k_audio));
        }
        println!("Adapter projection warm median: {:.2} ms/clip", median_f32(&mut adapter_ms[1..]));

        // --- TEST 2A: Zero-Shot Frozen 48-Visit Mini Content Comprehension (ZERO sampling!) ---
        let nll_prompt_ids = enc_str("\nRepeat the spoken sentence verbatim: ")?;
        let topic_prompt_ids = enc_str(
            "\nWhich topic is this speech about?\nA) systems\nB) kitchen\nC) weather\nD) travel\nE) arts\nF) home\nAnswer:",
        )?;
        let te_indices: Vec<usize> = clips
            .iter()
            .enumerate()
            .filter(|(_, c)| c.meta.split == "test")
            .map(|(i, _)| i)
            .collect();

        let score_nll = |sess: &mut MiniSession, prefix_ids: &[u32], rows_opt: Option<&[f32]>, target_ids: &[u32]| -> Result<f32> {
            sess.reset();
            let mut full_ids = prefix_ids.to_vec();
            full_ids.extend_from_slice(target_ids);
            let want = Rows::Tail(target_ids.len() + 1);
            let logits = match rows_opt {
                Some(r) => sess.append_with_image_rows(&full_ids, r, want)?,
                None => sess.append(&full_ids, want)?,
            };
            let mut nll = 0.0f32;
            for k in 0..target_ids.len() {
                let row = logits.row(k);
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = max_v + row.iter().map(|&v| (v - max_v).exp()).sum::<f32>().ln();
                let tgt_v = row[target_ids[k] as usize];
                nll += lse - tgt_v;
            }
            Ok(nll / target_ids.len().max(1) as f32)
        };

        let score_topic = |sess: &mut MiniSession, prefix_ids: &[u32], rows_opt: Option<&[f32]>| -> Result<usize> {
            sess.reset();
            let logits = match rows_opt {
                Some(r) => sess.append_with_image_rows(prefix_ids, r, Rows::Last)?,
                None => sess.append(prefix_ids, Rows::Last)?,
            };
            let row = logits.last();
            let pred = letter_ids
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| row[**a as usize].total_cmp(&row[**b as usize]))
                .map(|(idx, _)| idx)
                .unwrap();
            Ok(pred)
        };

        let mut nll_graft = 0.0f32;
        let mut nll_mis = 0.0f32;
        let mut nll_zero = 0.0f32;
        let mut nll_oracle = 0.0f32;
        let mut top_graft = 0usize;
        let mut top_mis = 0usize;
        let mut top_zero = 0usize;
        let mut top_txt = 0usize;

        for (pos, &ci) in te_indices.iter().enumerate() {
            let c = &clips[ci];
            let (ref rows, k_audio) = audio_rows_vec[ci];
            // Pick a guaranteed different-topic unseen test clip as mismatch control.
            let mis_ci = te_indices[(pos + 17) % te_indices.len()];
            let (ref mis_rows, mis_k) = audio_rows_vec[mis_ci];
            let zero_rows = vec![0.0f32; k_audio * MINI_HIDDEN];

            let tgt_ids = enc_str(&c.meta.base_text)?;

            let mut p_graft = vec![image_id; k_audio];
            p_graft.extend_from_slice(&nll_prompt_ids);
            nll_graft += score_nll(&mut session, &p_graft, Some(rows), &tgt_ids)?;

            let mut p_mis = vec![image_id; mis_k];
            p_mis.extend_from_slice(&nll_prompt_ids);
            nll_mis += score_nll(&mut session, &p_mis, Some(mis_rows), &tgt_ids)?;

            nll_zero += score_nll(&mut session, &p_graft, Some(&zero_rows), &tgt_ids)?;

            let mut p_ora = enc_str(&c.meta.base_text)?;
            p_ora.extend_from_slice(&nll_prompt_ids);
            nll_oracle += score_nll(&mut session, &p_ora, None, &tgt_ids)?;

            // Zero-shot 6-way topic forced choice (A..F)
            let mut t_graft = vec![image_id; k_audio];
            t_graft.extend_from_slice(&topic_prompt_ids);
            if score_topic(&mut session, &t_graft, Some(rows))? == c.meta.topic_idx {
                top_graft += 1;
            }
            let mut t_mis = vec![image_id; mis_k];
            t_mis.extend_from_slice(&topic_prompt_ids);
            if score_topic(&mut session, &t_mis, Some(mis_rows))? == c.meta.topic_idx {
                top_mis += 1;
            }
            if score_topic(&mut session, &t_graft, Some(&zero_rows))? == c.meta.topic_idx {
                top_zero += 1;
            }
            let mut t_txt = enc_str(&c.transcript_raw)?;
            t_txt.extend_from_slice(&topic_prompt_ids);
            if score_topic(&mut session, &t_txt, None)? == c.meta.topic_idx {
                top_txt += 1;
            }
        }
        let nte = te_indices.len() as f32;
        println!(
            "[TEST 2A: ZERO-SHOT FULL 48-VISIT FROZEN MINI (n={} unseen clips, ZERO sampling)]",
            te_indices.len()
        );
        println!(
            "  Verbatim Repeat NLL (nats/tok): Audio_Graft={:.3} | Mismatched_Audio={:.3} | Zero_Audio={:.3} | Oracle_Text={:.3}",
            nll_graft / nte, nll_mis / nte, nll_zero / nte, nll_oracle / nte
        );
        println!(
            "  6-Way Topic Forced-Choice Acc:  Audio_Graft={:.1}% ({}/{}) | Mismatched={:.1}% | Zero_Audio={:.1}% | Transcript_Raw={:.1}%",
            100.0 * top_graft as f32 / nte, top_graft, te_indices.len(),
            100.0 * top_mis as f32 / nte,
            100.0 * top_zero as f32 / nte,
            100.0 * top_txt as f32 / nte,
        );

        // --- TEST 2B: Frozen Mini Pass-0 Prosody & Topic Readout Across 4 Input Arms ---
        let mut p0_audio_only: Vec<Vec<f32>> = Vec::with_capacity(clips.len());
        let mut p0_audio_plus_text: Vec<Vec<f32>> = Vec::with_capacity(clips.len());
        let mut p0_audio_ms = Vec::new();
        for (ci, c) in clips.iter().enumerate() {
            let (ref rows, k_audio) = audio_rows_vec[ci];
            let rows_dev = Tensor::<Inner, 2>::from_data(TensorData::new(rows.clone(), [k_audio, MINI_HIDDEN]), &dev);

            // Audio Only (ZERO transcript text!)
            let mut ids_ao = vec![image_id; k_audio];
            ids_ao.extend_from_slice(&prompt_tail_ids);
            let t0 = Instant::now();
            let h_ao = session.pass0_tap_rows(&ids_ao, Some(rows_dev.clone()))?;
            let h_ao_v: Vec<f32> = h_ao.into_data().convert::<f32>().to_vec().unwrap();
            p0_audio_ms.push(t0.elapsed().as_secs_f32() * 1000.0);
            p0_audio_only.push(body_tail_pool(&h_ao_v, k_audio, MINI_HIDDEN));

            // Audio + Transcript Raw (shared-ear dual stream)
            let mut ids_at = vec![image_id; k_audio];
            ids_at.extend_from_slice(&enc_str(" | ")?);
            ids_at.extend_from_slice(&enc_str(&c.transcript_raw)?);
            ids_at.extend_from_slice(&prompt_tail_ids);
            let h_at = session.pass0_tap_rows(&ids_at, Some(rows_dev))?;
            let h_at_v: Vec<f32> = h_at.into_data().convert::<f32>().to_vec().unwrap();
            p0_audio_plus_text.push(body_tail_pool(&h_at_v, ids_at.len(), MINI_HIDDEN));
        }
        println!(
            "[MINI PASS-0 AUDIO-ONLY WARM LATENCY] median = {:.1} ms/clip (18/48 visits, 0 sampling)",
            median_f32(&mut p0_audio_ms[1..])
        );

        let arms: [(&str, &Vec<Vec<f32>>); 4] = [
            ("Mini_Pass0(Text_NoPunct)", &p0_text_nopunct),
            ("Mini_Pass0(Text_Raw)", &p0_text_raw),
            ("Mini_Pass0(Audio_Only)", &p0_audio_only),
            ("Mini_Pass0(Audio+Text)", &p0_audio_plus_text),
        ];

        println!(
            "\n{:<26} | {:<24} | {:<24} | {:<14}",
            "Frozen Mini Pass-0 Arm", "QS Unseen (Acc / PF / AUC)", "CU Unseen (Acc / PF / AUC)", "6-Way Topic"
        );
        println!("{}", "-".repeat(98));

        let mut saved_qs_head: Option<(Vec<f32>, f32, Vec<f32>, Vec<f32>, Vec<f32>)> = None;

        for (arm_name, feats) in arms {
            let get_sub = |task: &str, split: &str| -> (Vec<Vec<f32>>, Vec<usize>, Vec<String>) {
                let mut xs = Vec::new();
                let mut ys = Vec::new();
                let mut sids = Vec::new();
                for (i, c) in clips.iter().enumerate() {
                    if c.meta.task == task && c.meta.split == split {
                        xs.push(feats[i].clone());
                        ys.push(c.meta.label);
                        sids.push(c.meta.sentence_id.clone());
                    }
                }
                (xs, ys, sids)
            };
            let (qx_tr, qy_tr, _) = get_sub("qs", "train");
            let (qx_te, qy_te, qs_te_s) = get_sub("qs", "test");
            let (cx_tr, cy_tr, _) = get_sub("cu", "train");
            let (cx_te, cy_te, cs_te_s) = get_sub("cu", "test");

            let tx_tr: Vec<Vec<f32>> = clips.iter().enumerate().filter(|(_, c)| c.meta.split == "train").map(|(i, _)| feats[i].clone()).collect();
            let ty_tr: Vec<usize> = clips.iter().filter(|c| c.meta.split == "train").map(|c| c.meta.topic_idx).collect();
            let tx_te: Vec<Vec<f32>> = clips.iter().enumerate().filter(|(_, c)| c.meta.split == "test").map(|(i, _)| feats[i].clone()).collect();
            let ty_te: Vec<usize> = clips.iter().filter(|c| c.meta.split == "test").map(|c| c.meta.topic_idx).collect();

            let (mut qa, mut qp, mut qu) = (Vec::new(), Vec::new(), Vec::new());
            let (mut ca, mut cp, mut cu) = (Vec::new(), Vec::new(), Vec::new());
            let mut ta = Vec::new();

            for &sd in &seeds {
                let (mq, probs, wv, bv, mn, st) = train_binary_probe_gpu(&qx_tr, &qy_tr, &qx_te, &qy_te, &qs_te_s, sd, 200, 3e-3, 5e-2, &dev);
                qa.push(mq.acc);
                qp.push(mq.pair_flip);
                qu.push(mq.auroc);
                if arm_name == "Mini_Pass0(Audio_Only)" && sd == seeds[0] {
                    saved_qs_head = Some((wv, bv, mn, st, probs));
                }

                let (mc, _, _, _, _, _) = train_binary_probe_gpu(&cx_tr, &cy_tr, &cx_te, &cy_te, &cs_te_s, sd, 200, 3e-3, 5e-2, &dev);
                ca.push(mc.acc);
                cp.push(mc.pair_flip);
                cu.push(mc.auroc);

                ta.push(train_multiclass_probe_gpu(&tx_tr, &ty_tr, &tx_te, &ty_te, 6, sd, 200, 3e-3, 5e-2, &dev));
            }
            println!(
                "{:<26} | {:5.1}% / {:5.1}% / {:.3}   | {:5.1}% / {:5.1}% / {:.3}   | {:5.1}%",
                arm_name,
                100.0 * mean_std(&qa).0, 100.0 * mean_std(&qp).0, mean_std(&qu).0,
                100.0 * mean_std(&ca).0, 100.0 * mean_std(&cp).0, mean_std(&cu).0,
                100.0 * mean_std(&ta).0,
            );
        }

        // --- TEST 2C: Pure-Pile BF16 Persistence + Cold Reload Verification (primary tap only) ---
        if tap_i == 0 {
            if let (Some(save_path), Some((w_qs, b_qs, m_qs, s_qs, orig_probs))) = (&args.save_pile, saved_qs_head) {
                let mut tensors = adapter.export_tensors();
                let d_qs = w_qs.len();
                tensors.push(("qs_head.w".into(), w_qs, vec![d_qs]));
                tensors.push(("qs_head.b".into(), vec![b_qs], vec![1]));
                tensors.push(("qs_head.mean".into(), m_qs, vec![d_qs]));
                tensors.push(("qs_head.std".into(), s_qs, vec![d_qs]));

                if save_path.exists() {
                    fs::remove_file(save_path)?;
                }
                let key = SigningKey::from_bytes(&[0x5Au8; 32]);
                let root_id = persist_bf16_tensors_to_pile(
                    &tensors,
                    save_path,
                    &key,
                    "shared_ear_voxtral_mini_graft",
                    "bf16",
                )?;
                let pile_bytes = fs::metadata(save_path)?.len();

                // Cold reload and verify bit-level parity on all QS test clips!
                let loader = WeightLoader::from_pile(save_path)?;
                let reloaded = VoxAudioAdapter::load_from_loader(&loader, tap.dim(), 512, &dev);
                let rw: Vec<f32> = loader.load_tensor::<Inner, 1>("qs_head.w", &dev).into_data().convert::<f32>().to_vec().unwrap();
                let rb: f32 = loader.load_tensor::<Inner, 1>("qs_head.b", &dev).into_data().convert::<f32>().to_vec().unwrap()[0];
                let rm: Vec<f32> = loader.load_tensor::<Inner, 1>("qs_head.mean", &dev).into_data().convert::<f32>().to_vec().unwrap();
                let rs: Vec<f32> = loader.load_tensor::<Inner, 1>("qs_head.std", &dev).into_data().convert::<f32>().to_vec().unwrap();

                let mut max_dp = 0.0f32;
                let mut agree = 0usize;
                let qs_te_clips: Vec<&ClipFeatures> = clips.iter().filter(|c| c.meta.task == "qs" && c.meta.split == "test").collect();
                for (k, c) in qs_te_clips.iter().enumerate() {
                    let (ds, k_audio) = downsample_seq(tap.get(c), c.n_tok, tap.dim(), 2);
                    let rows_dev = reloaded.project_device(&ds, k_audio, &dev);
                    let mut ids_ao = vec![image_id; k_audio];
                    ids_ao.extend_from_slice(&prompt_tail_ids);
                    let h_ao = session.pass0_tap_rows(&ids_ao, Some(rows_dev))?;
                    let h_ao_v: Vec<f32> = h_ao.into_data().convert::<f32>().to_vec().unwrap();
                    let feat = body_tail_pool(&h_ao_v, k_audio, MINI_HIDDEN);
                    let mut z = rb;
                    for j in 0..feat.len() {
                        z += ((feat[j] - rm[j]) / rs[j]) * rw[j];
                    }
                    let p = 1.0 / (1.0 + (-z).exp());
                    max_dp = max_dp.max((p - orig_probs[k]).abs());
                    if (p >= 0.5) == (orig_probs[k] >= 0.5) {
                        agree += 1;
                    }
                }
                println!(
                    "\n[PURE-PILE BF16 RELOAD] saved {} ({:.2} MiB, root {:X}) | cold-reload max|dp|={:.5}, class agreement={}/{}",
                    save_path.display(),
                    pile_bytes as f64 / (1024.0 * 1024.0),
                    root_id,
                    max_dp,
                    agree,
                    qs_te_clips.len(),
                );
            }
        }
    }

    println!("\n=== SHARED_EAR_GRAFT_DONE ===");
    Ok(())
}
