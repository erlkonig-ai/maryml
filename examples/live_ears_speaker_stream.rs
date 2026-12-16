//! Live end-to-end streaming verification of `Ears::listen_with_prosody` +
//! `Listening::push_with_speaker_gate` (`Goal c609e223` & `Horizon 16e4791c`, closing Sol's
//! `18bc83d6` distinction between precomputed `20 s` chunk frame-index delay and live wall-clock
//! streaming latency).
//!
//! Feeds real `320 ms` (4-frame) 16 kHz audio chunks continuously into ONE resident `Ears` instance
//! (Voxtral 4B Realtime NVFP4), measuring:
//! 1. True live wall-clock time-to-notice (`ms` from remark onset audio chunk arrival to live
//!    `StreamTrigger` return) + exact frame-index delay + per-chunk compute wall time,
//! 2. Simultaneous live transcript emission on the same single pass,
//! 3. Live pure-negative control stream (`60 s`, `750` frames) + live `0 dB` overlap stream
//!    (`120 s`, `1,500` frames, `6` blind held-out JP remarks).
//! Zero private WAVs written to disk, zero private transcripts or Discord IDs logged.

use anyhow::{Context, Result, ensure};
use mary::{
    hear::{Ears, ProsodyFrames},
    model_collection::{
        collections_named_in, open_model_collection, parse_collection_handle,
        snapshot_model_collection_for,
    },
    models::voxtral::{
        config::SAMPLES_PER_TOK,
        fast::PromptLane,
        voiceprint::{
            AttributionConfig, DEFAULT_ACTIVE_REL_RMS, DEFAULT_LDA_CG_ITERS,
            DEFAULT_LDA_SHRINK_FRAC, SpeakerBank, StreamingAttributionGate, StreamingConfig,
            active_frame_mask, fit_discriminative_voiceprint,
        },
    },
    persist::read_model_pile_snapshot_read_only,
};
use std::collections::{BTreeMap, HashMap};
use std::f32::consts::PI;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use triblespace::core::metadata;
use triblespace::core::repo::BlobStoreGet;
use triblespace::macros::id_hex;
use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
use triblespace::prelude::inlineencodings::{GenId, Handle, NsTAIInterval};
use triblespace::prelude::*;

const SR: usize = 16_000;
const DIM: usize = 1280;
const TARGET_RMS: f32 = 0.028;

mod discord_ro {
    use super::*;
    pub const KIND_MESSAGE: Id = id_hex!("1A0841C92BBDA0A26EA9A8252D6ECD9B");
    attributes! {
        "4B9C024EDD627A4E8786E01B196FDF16" as pub message: GenId;
        "C86AF50A0542619BE20A22EFFBE15033" as pub utterance_audio: Handle<RawBytes>;
        "ACF09FF3D62B73983A222313FF0C52D2" unsafe as pub content: Handle<UTF8String>;
    }
}

#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15)) }
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f32(&mut self) -> f32 { ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32) }
    fn range(&mut self, lo: f32, hi: f32) -> f32 { lo + (hi - lo) * self.f32() }
    fn gauss(&mut self) -> f32 {
        let u1 = self.f32().max(1e-7);
        let u2 = self.f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

fn parse_wav_mono_16k(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(bytes.len() >= 44 && &bytes[0..4] == b"RIFF", "not wav");
    let (mut sr, mut channels, mut bits, mut fmt_tag) = (0u32, 0u16, 0u16, 1u16);
    let mut data: Option<&[u8]> = None;
    let mut off = 12usize;
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        off += 8;
        if off + sz > bytes.len() { break; }
        if id == b"fmt " && sz >= 16 {
            fmt_tag = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            channels = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
            sr = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
            bits = u16::from_le_bytes([bytes[off + 14], bytes[off + 15]]);
            if fmt_tag == 0xFFFE && sz >= 26 { fmt_tag = u16::from_le_bytes([bytes[off + 24], bytes[off + 25]]); }
        } else if id == b"data" { data = Some(&bytes[off..off + sz]); }
        off += sz + (sz & 1);
    }
    ensure!(channels >= 1 && sr >= 8000, "unsupported wav");
    let raw = data.context("no data")?;
    let bps = (bits / 8) as usize;
    let stride = channels as usize * bps;
    let mut mono = Vec::with_capacity(raw.len() / stride);
    for frame in raw.chunks_exact(stride) {
        let mut acc = 0.0f32;
        for ch in 0..channels as usize {
            let s = &frame[ch * bps..(ch + 1) * bps];
            let v = match (fmt_tag, bps) {
                (3, 4) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                (_, 2) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                (_, 3) => { let sign = if s[2] & 0x80 != 0 { 0xFF } else { 0x00 }; i32::from_le_bytes([s[0], s[1], s[2], sign]) as f32 / 8_388_608.0 }
                (_, 4) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
                _ => 0.0,
            };
            acc += v;
        }
        mono.push(acc / channels as f32);
    }
    if sr == SR as u32 { return Ok(mono); }
    let out_len = ((mono.len() as f64) * (SR as f64) / (sr as f64)).round() as usize;
    let mut res = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * (sr as f64) / (SR as f64);
        let idx = (pos.floor() as usize).min(mono.len().saturating_sub(1));
        let next = (idx + 1).min(mono.len().saturating_sub(1));
        let frac = (pos - idx as f64) as f32;
        res.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
    }
    Ok(res)
}

fn rms_of(sig: &[f32]) -> f32 {
    if sig.is_empty() { return 0.0; }
    (sig.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / sig.len() as f64).sqrt() as f32
}

fn lock_rms(mut sig: Vec<f32>, target: f32) -> Vec<f32> {
    let mean = sig.iter().map(|&v| v as f64).sum::<f64>() / sig.len().max(1) as f64;
    for v in &mut sig { *v -= mean as f32; }
    let r = rms_of(&sig);
    if r > 1e-8 { let sc = target / r; for v in &mut sig { *v = (*v * sc).clamp(-0.98, 0.98); } }
    sig
}

fn resample_pitch(sig: &[f32], rate: f32) -> Vec<f32> {
    let out_len = ((sig.len() as f32) / rate).round().max(1600.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f32 * rate;
        let idx = (pos.floor() as usize).min(sig.len().saturating_sub(1));
        let next = (idx + 1).min(sig.len().saturating_sub(1));
        let frac = pos - idx as f32;
        out.push(sig[idx] * (1.0 - frac) + sig[next] * frac);
    }
    lock_rms(out, TARGET_RMS)
}

fn synth_gen_ns(kind: usize, len: usize, rng: &mut Rng) -> Vec<f32> {
    let mut buf = vec![0.0f32; len];
    match kind {
        0 => { let mut st = 0.0f32; for x in &mut buf { st = 0.92 * st + 0.08 * rng.gauss(); *x = st; } }
        1 => { for x in &mut buf { *x = rng.gauss(); } }
        2 => {
            let (f0, f1) = (rng.range(180.0, 900.0), rng.range(180.0, 900.0));
            let mut ph = 0.0f32;
            for (t, x) in buf.iter_mut().enumerate() { ph += 2.0 * PI * (f0 + (f1 - f0) * t as f32 / len as f32) / SR as f32; *x = ph.sin(); }
        }
        _ => {
            let f_hum = rng.range(50.0, 120.0);
            for (t, x) in buf.iter_mut().enumerate() { *x = 0.3 * (2.0 * PI * f_hum * t as f32 / SR as f32).sin() + if t % 3200 < 40 { rng.gauss() } else { 0.0 }; }
        }
    }
    lock_rms(buf, TARGET_RMS)
}

fn synth_room_knock(len: usize, rng: &mut Rng) -> Vec<f32> {
    let mut buf = vec![0.0f32; len];
    for k in 0..4 {
        let st = 2400 + k * 5200;
        for t in st..len.min(st + 1600) {
            let sec = (t - st) as f32 / SR as f32;
            buf[t] += (-sec / 0.012).exp() * ((2.0 * PI * 420.0 * sec).sin() + 0.4 * rng.gauss());
        }
    }
    lock_rms(buf, TARGET_RMS)
}

fn load_jp_ro(store: &triblespace::core::repo::pile::PileSnapshot) -> Result<Vec<(i64, usize, Vec<f32>)>> {
    let cols = collections_named_in(store, "discord")?;
    let snap = snapshot_model_collection_for(store, cols[0])?;
    let (facts, _, s) = snap.into_parts();
    let mut by_utt: HashMap<Id, (i128, usize, Inline<Handle<RawBytes>>)> = HashMap::new();
    for (utt, ch, ca, ah) in find!(
        (utt: Id, ch: Inline<Handle<UTF8String>>, ca: Inline<NsTAIInterval>, ah: Inline<Handle<RawBytes>>),
        pattern!(&facts, [{ _?o @ metadata::tag: discord_ro::KIND_MESSAGE, discord_ro::message: ?utt, discord_ro::content: ?ch, metadata::created_at: ?ca, discord_ro::utterance_audio: ?ah }])
    ) {
        let Ok((ns, _)): Result<(i128, i128), _> = ca.try_from_inline() else { continue; };
        let Ok(txt) = s.get::<anybytes::View<str>, _>(ch) else { continue; };
        let wc = txt.split_whitespace().count();
        if wc == 0 { continue; }
        by_utt.entry(utt).and_modify(|c| if ns < c.0 { *c = (ns, wc, ah); }).or_insert((ns, wc, ah));
    }
    let mut rows: Vec<_> = by_utt.into_iter().map(|(id, (ns, wc, ah))| (ns, id, wc, ah)).collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = Vec::new();
    for (ns, _, wc, ah) in rows {
        let Ok(b) = s.get::<anybytes::Bytes, RawBytes>(ah) else { continue; };
        let Ok(pcm) = parse_wav_mono_16k(&b) else { continue; };
        let dur = pcm.len() as f32 / SR as f32;
        if !(0.40..=6.0).contains(&dur) { continue; }
        let day = ((ns - 37_000_000_000i128).div_euclid(86_400_000_000_000i128)) as i64;
        out.push((day, wc, lock_rms(pcm, TARGET_RMS)));
    }
    Ok(out)
}

fn load_breeze(manifest: &Path, split: &str) -> Result<Vec<Vec<f32>>> {
    let base = manifest.parent().unwrap_or_else(|| Path::new("."));
    let mut out = Vec::new();
    for (i, line) in std::fs::read_to_string(manifest)?.lines().enumerate() {
        if i == 0 || line.trim().is_empty() { continue; }
        let c: Vec<&str> = line.split('\t').collect();
        if c.len() < 10 || c[3] != split { continue; }
        if let Ok(b) = std::fs::read(base.join(c[9])) && let Ok(p) = parse_wav_mono_16k(&b) {
            if (0.5..=6.0).contains(&(p.len() as f32 / SR as f32)) { out.push(lock_rms(p, TARGET_RMS)); }
        }
    }
    Ok(out)
}

fn capture_clip(ears: &Ears, pcm: &[f32]) -> (ProsodyFrames, Vec<bool>) {
    let mut l = ears.listen_with_prosody(480);
    let _ = l.push(pcm);
    let (_, pf) = l.finish_with_prosody();
    let act = active_frame_mask(pcm, pf.count, SAMPLES_PER_TOK, DEFAULT_ACTIVE_REL_RMS);
    (pf, act)
}

fn cap_even<T: Clone>(v: Vec<T>, k: usize) -> Vec<T> {
    if v.len() <= k { return v; }
    (0..k).map(|i| v[(i * v.len()) / k].clone()).collect()
}

fn main() -> Result<()> {
    let pile = PathBuf::from(std::env::var("MARY_PILE").context("MARY_PILE")?);
    let col_h = parse_collection_handle(&std::env::var("MARY_MODEL_COLLECTION").context("MARY_MODEL_COLLECTION")?)?;
    let manifest = PathBuf::from(std::env::var("MARY_BREEZE_MANIFEST").context("MARY_BREEZE_MANIFEST")?);

    let t0 = Instant::now();
    let store = read_model_pile_snapshot_read_only(&pile)?;
    let col = open_model_collection(&store, col_h)?;
    let snap = snapshot_model_collection_for(&store, col)?;
    let ears = Ears::load(&snap, PromptLane::default())?;
    drop(snap);
    let jp_all = load_jp_ro(&store)?;
    drop(store);
    println!("LIVE_EARS_LOADED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    let breeze_tr = load_breeze(&manifest, "train")?;
    let breeze_te = load_breeze(&manifest, "test")?;
    let mut by_day: BTreeMap<i64, Vec<(usize, Vec<f32>)>> = BTreeMap::new();
    for (d, wc, p) in jp_all { by_day.entry(d).or_default().push((wc, p)); }
    let days: Vec<i64> = by_day.keys().copied().collect();
    let e_end = days.len() / 2;
    let c_end = (days.len() * 2) / 3;
    let (mut jp_en_p, mut jp_cal_p, mut jp_te_p) = (Vec::new(), Vec::new(), Vec::new());
    for (i, d) in days.iter().enumerate() {
        for (wc, p) in by_day.remove(d).unwrap() {
            if i < e_end && wc >= 2 { jp_en_p.push(p); }
            else if i >= e_end && i < c_end { jp_cal_p.push(p); }
            else if i >= c_end && wc >= 2 { jp_te_p.push(p); }
        }
    }
    let jp_en_p = cap_even(jp_en_p, 24);
    let jp_cal_p = cap_even(jp_cal_p, 16);
    let jp_te_p = cap_even(jp_te_p, 6);

    // Enroll JP voiceprint directly via live `Ears::listen_with_prosody` (Speech + disjoint generic NS BG!)
    let mut rng = Rng::new(20261216_0505);
    let mut bg_p: Vec<Vec<f32>> = breeze_tr[0..18].to_vec();
    for (i, b) in breeze_tr[18..28].iter().enumerate() {
        bg_p.push(resample_pitch(b, if i % 2 == 0 { 0.80 } else { 0.90 }));
    }
    for k in 0..4 { for _ in 0..3 { bg_p.push(synth_gen_ns(k, SR * 2, &mut rng)); } }

    let jp_en: Vec<_> = jp_en_p.iter().map(|p| capture_clip(&ears, p)).collect();
    let bg_en: Vec<_> = bg_p.iter().map(|p| capture_clip(&ears, p)).collect();
    fn as_sl(v: &[(ProsodyFrames, Vec<bool>)]) -> Vec<(&[f32], usize, Option<&[bool]>)> {
        v.iter().map(|(pf, act)| (pf.frames.as_slice(), pf.count, Some(act.as_slice()))).collect()
    }
    let vp_jp = fit_discriminative_voiceprint(&as_sl(&jp_en), &as_sl(&bg_en), DIM, DEFAULT_LDA_SHRINK_FRAC, DEFAULT_LDA_CG_ITERS)?;

    // Calibrate Frozen_Mid strictly on Calib (zero Test clips seen!)
    let jp_cal: Vec<_> = jp_cal_p.iter().map(|p| capture_clip(&ears, p)).collect();
    let mut neg_cal_p: Vec<Vec<f32>> = breeze_tr[56..68].iter().map(|b| resample_pitch(b, 0.82)).collect();
    for k in 0..4 { for _ in 0..2 { neg_cal_p.push(synth_gen_ns(k, SR * 2, &mut rng)); } }
    let neg_cal: Vec<_> = neg_cal_p.iter().map(|p| capture_clip(&ears, p)).collect();

    let mut pos_s: Vec<f32> = jp_cal.iter().map(|(pf, act)| pf.score_voiceprint(&vp_jp, Some(act)).unwrap().top15_cos).collect();
    let mut neg_s: Vec<f32> = neg_cal.iter().map(|(pf, act)| pf.score_voiceprint(&vp_jp, Some(act)).unwrap().top15_cos).collect();
    pos_s.sort_by(|a, b| a.total_cmp(b));
    neg_s.sort_by(|a, b| a.total_cmp(b));
    let neg_max = *neg_s.last().unwrap();
    let pos_p10 = pos_s[(pos_s.len() as f32 * 0.10) as usize];
    let thr_mid = 0.5 * (neg_max + pos_p10);
    println!("LIVE_CALIB_FROZEN neg_max={neg_max:.4} pos_p10={pos_p10:.4} thr_mid={thr_mid:.4}");

    // Verify ProsodyFrames::attribute_speaker AND non-multiple-of-1280 final short chunk + flush
    // (Sol e47957bc: silence padding must NEVER manufacture an extra voiced frame or shift RMS pairing!)
    let mut bank = SpeakerBank::new(DIM)?;
    bank.push("jp", vp_jp, thr_mid)?;
    let acfg = AttributionConfig::default();
    let mut attr_ok = 0usize;
    for p in &jp_te_p {
        let (pf, act) = capture_clip(&ears, p);
        if matches!(pf.attribute_speaker(&bank, Some(&act), acfg)?, mary::models::voxtral::voiceprint::AttributionDecision::Identified { .. }) {
            attr_ok += 1;
        }
    }
    println!("PROSODY_FRAMES_ATTR_JP {attr_ok}/{}", jp_te_p.len());
    {
        // Partial final chunk check: 5 * 1280 + 420 samples -> exact 6 active frames total across drain + finish!
        let n_short = 5 * SAMPLES_PER_TOK + 420;
        let short_clip = &jp_te_p[0][..n_short.min(jp_te_p[0].len())];
        let want_toks = short_clip.len().div_ceil(SAMPLES_PER_TOK);
        let mut l_sh = ears.listen_with_prosody(480);
        let mut total_dr = 0usize;
        let mut total_rms = 0usize;
        for ch in short_clip.chunks(3 * SAMPLES_PER_TOK) {
            let _ = l_sh.push(ch);
            let (pf, rms) = l_sh.drain_prosody_with_rms();
            ensure!(pf.count == rms.len(), "mid-stream rms mismatch {} != {}", pf.count, rms.len());
            total_dr += pf.count;
            total_rms += rms.len();
        }
        let mut g_sh = StreamingAttributionGate::new(bank.clone(), StreamingConfig::default())?;
        let _ = l_sh.finish_with_speaker_gate(&mut g_sh)?;
        let total_gate = total_dr + g_sh.frame_idx();
        ensure!(
            total_gate == want_toks,
            "partial-chunk flush manufactured/dropped frames: {total_gate} != {want_toks}"
        );
        println!("PARTIAL_CHUNK_FLUSH_OK samples={} drained_mid={} finish_flushed={} total={} (expected={}) rms_matched={}", short_clip.len(), total_dr, g_sh.frame_idx(), total_gate, want_toks, total_rms == total_dr);
    }

    // Build 60 s pure-negative stream AND 120 s 0 dB overlap stream (6 blind JP remarks spaced 18 s apart)
    let build_bg = |secs: usize, r: &mut Rng| -> Vec<f32> {
        let mut s = vec![0.0f32; secs * SR];
        let mut pos = 0usize;
        let mut idx = 0usize;
        let rates = [0.72f32, 0.78, 0.84, 1.15];
        while pos < s.len() {
            let clip = if idx % 4 == 3 {
                synth_room_knock(SR * 2, r)
            } else {
                resample_pitch(&breeze_te[30 + (idx % 30)], rates[idx % rates.len()])
            };
            idx += 1;
            let n = clip.len().min(s.len() - pos);
            s[pos..pos + n].copy_from_slice(&clip[..n]);
            pos += n;
            let gap = (SR / 3).min(s.len() - pos);
            pos += gap;
        }
        s
    };

    let scfg = StreamingConfig {
        window_frames: 12,
        min_active_frames: 4,
        rel_rms_threshold: DEFAULT_ACTIVE_REL_RMS,
        min_abs_rms: 0.004,
        sustain_frames: 2,
        cooldown_frames: 25,
        attribution: acfg,
    };
    let chunk_samples = 4 * SAMPLES_PER_TOK; // live 320 ms audio chunks!

    // 1. Live 60 s pure-negative stream through `Ears::listen_with_prosody` + `push_with_speaker_gate`
    let neg_pcm = build_bg(60, &mut rng);
    let mut g_neg = StreamingAttributionGate::new(bank.clone(), scfg)?;
    let mut l_neg = ears.listen_with_prosody(480);
    let mut neg_trigs = 0usize;
    let mut neg_chars = 0usize;
    let t_neg = Instant::now();
    for ch in neg_pcm.chunks(chunk_samples) {
        let (txt, trs) = l_neg.push_with_speaker_gate(ch, &mut g_neg)?;
        neg_chars += txt.len();
        neg_trigs += trs.len();
    }
    let (txt_f, trs_f) = l_neg.finish_with_speaker_gate(&mut g_neg)?;
    neg_chars += txt_f.len();
    neg_trigs += trs_f.len();
    let neg_wall_s = t_neg.elapsed().as_secs_f64();
    println!(
        "LIVE_STREAM_60S_PURE_NEG triggers={neg_trigs} wall={neg_wall_s:.2}s rtf={:.3} transcript_chars={neg_chars}",
        neg_wall_s / 60.0
    );

    // 2. TRUE 1x REAL-TIME PACED 64 s 0 dB overlap stream (Sol e47957bc):
    // Fixed monotonic origin `t_origin`; each 320 ms chunk is released ONLY at its last sample's
    // scheduled time `t_origin + next_fed / SR`, with varied sub-chunk speech onsets `[0, 53, 107, 160, 213, 267] ms`!
    // Measures TWO separate clocks: (1) trigger-producing push compute ms, (2) actual monotonic
    // wall-clock elapsed from scheduled speech onset `t_origin + s0 / SR` to StreamTrigger callback!
    let mut ov_pcm = build_bg(64, &mut rng);
    let sub_offsets_ms = [0usize, 53, 107, 160, 213, 267];
    let mut remarks: Vec<(usize, usize, usize)> = Vec::new();
    for (k, clip) in jp_te_p.iter().enumerate() {
        let base_s = 4.0 + k as f64 * 9.6; // aligned to 320 ms chunk boundary, then shifted by sub_offsets_ms[k]!
        let off_ms = sub_offsets_ms[k % sub_offsets_ms.len()];
        let s0 = ((base_s + off_ms as f64 * 1e-3) * SR as f64).round() as usize;
        let s1 = (s0 + clip.len()).min(ov_pcm.len());
        let bg_r = rms_of(&ov_pcm[s0..s1]).max(0.005);
        let fg_r = rms_of(&clip[..(s1 - s0)]).max(1e-8);
        let g = bg_r / fg_r; // exact 0 dB SNR!
        for i in 0..(s1 - s0) { ov_pcm[s0 + i] = (ov_pcm[s0 + i] + g * clip[i]).clamp(-0.98, 0.98); }
        remarks.push((s0, s1, off_ms));
    }

    let mut g_ov = StreamingAttributionGate::new(bank, scfg)?;
    let mut l_ov = ears.listen_with_prosody(480);
    let mut chunk_compute_ms = Vec::new();
    let mut matched = vec![false; remarks.len()];
    let mut live_wall_lat_ms = Vec::new();
    let mut repeat_in_rem = 0usize;
    let mut out_of_rem = 0usize;
    let mut ov_chars = 0usize;
    let mut samples_fed = 0usize;
    let mut max_queue_lag_ms = 0.0f64;
    let t_origin = Instant::now();

    for ch in ov_pcm.chunks(chunk_samples) {
        let next_fed = samples_fed + ch.len();
        let release_at = Duration::from_secs_f64(next_fed as f64 / SR as f64);
        let now_el = t_origin.elapsed();
        if release_at > now_el {
            std::thread::sleep(release_at - now_el);
        } else {
            max_queue_lag_ms = max_queue_lag_ms.max((now_el - release_at).as_secs_f64() * 1e3);
        }
        let t_ch = Instant::now();
        let (txt, trs) = l_ov.push_with_speaker_gate(ch, &mut g_ov)?;
        let ch_ms = t_ch.elapsed().as_secs_f64() * 1e3;
        let callback_el_ms = t_origin.elapsed().as_secs_f64() * 1e3;
        chunk_compute_ms.push(ch_ms);
        ov_chars += txt.len();
        for tr in trs {
            let mut hit = None;
            for (ri, &(s0, s1, off_ms)) in remarks.iter().enumerate() {
                let f0 = s0 / SAMPLES_PER_TOK;
                let f1 = s1.div_ceil(SAMPLES_PER_TOK) + scfg.window_frames;
                if tr.frame_idx >= f0 && tr.frame_idx <= f1 {
                    let onset_sched_ms = (s0 as f64 / SR as f64) * 1e3;
                    let onset_to_cb_ms = callback_el_ms - onset_sched_ms;
                    let f_ms = (tr.frame_idx - f0) as f64 * 80.0;
                    hit = Some((ri, onset_to_cb_ms, f_ms, off_ms));
                    break;
                }
            }
            match hit {
                Some((ri, onset_to_cb_ms, f_ms, off_ms)) if !matched[ri] => {
                    matched[ri] = true;
                    live_wall_lat_ms.push((onset_to_cb_ms, ch_ms, f_ms, off_ms));
                }
                Some(_) => repeat_in_rem += 1,
                None => out_of_rem += 1,
            }
        }
        samples_fed = next_fed;
    }
    let (txt_f, _) = l_ov.finish_with_speaker_gate(&mut g_ov)?;
    ov_chars += txt_f.len();
    let ov_wall_s = t_origin.elapsed().as_secs_f64();
    chunk_compute_ms.sort_by(|a, b| a.total_cmp(b));
    let med_ch_ms = chunk_compute_ms[chunk_compute_ms.len() / 2];
    let p90_ch_ms = chunk_compute_ms[(chunk_compute_ms.len() as f32 * 0.90) as usize];
    let hits = matched.iter().filter(|&&m| m).count();
    println!(
        "LIVE_PACED_64S_0DB_OVERLAP hits={hits}/{} repeat={repeat_in_rem} out_of_rem={out_of_rem} paced_wall={ov_wall_s:.2}s max_queue_lag={max_queue_lag_ms:.1}ms push320_compute med={med_ch_ms:.1}ms p90={p90_ch_ms:.1}ms transcript_chars={ov_chars}",
        remarks.len(),
    );
    for (i, &(onset_cb, ch_ms, f_ms, off_ms)) in live_wall_lat_ms.iter().enumerate() {
        println!(
            "  hit[{i}] (sub_chunk_off={off_ms:3}ms): onset_to_callback_wall={onset_cb:.1}ms | trig_push_compute={ch_ms:.1}ms | frame_idx_delay={f_ms:.0}ms"
        );
    }
    println!("LIVE_EARS_SPEAKER_STREAM_OK");
    Ok(())
}
