//! The stt' end-to-end pipeline: audio padding + prompt construction
//! (mirroring mistral_common's offline-streaming transcription encoding),
//! and the delay-conditioned autoregressive transcription loop.
//!
//! Schedule (batch=1): every decoder position is `tok_embed(id) + audio_embed`
//! — prompt positions use the fixed `[BOS, PAD×(32+delay)]` ids, generated
//! positions use the previously sampled token. The encoder side advances 4
//! stem positions (= 8 mel frames = 80 ms) per decoder position.

use burn::prelude::*;
use std::time::Instant;

use super::config::*;
use super::decoder::{Decoder, DecoderCaches};
use super::encoder::AudioEncoder;
use super::mel::VoxtralMel;
use super::tokenizer::Tekken;
use crate::nn::weight_loader::WeightLoader;

/// Left/right-pad a 16 kHz clip the way mistral_common does for OFFLINE
/// streaming: 32 tokens of leading silence; trailing pad to a token multiple
/// plus `(delay + 1 + 10)` extra silence tokens.
pub fn pad_audio(audio: &[f32], num_delay_tokens: usize) -> Vec<f32> {
    let left = N_LEFT_PAD_TOKENS * SAMPLES_PER_TOK;
    let align = (SAMPLES_PER_TOK - (audio.len() % SAMPLES_PER_TOK)) % SAMPLES_PER_TOK;
    let right = align + (num_delay_tokens + 1 + OFFLINE_BUFFER_TOKENS) * SAMPLES_PER_TOK;
    let mut out = vec![0f32; left + audio.len() + right];
    out[left..left + audio.len()].copy_from_slice(audio);
    out
}

/// `[BOS] + [STREAMING_PAD] × (32 + delay)`.
pub fn prompt_ids(num_delay_tokens: usize) -> Vec<u32> {
    let mut ids = vec![BOS];
    ids.extend(std::iter::repeat(STREAMING_PAD).take(N_LEFT_PAD_TOKENS + num_delay_tokens));
    ids
}

/// Canonical 1-based Voxtral `FastEncoder` mid-depth layer tapped for shared-ear
/// prosody and wordless audio impressions (`11.3%` DC energy vs `96.9%` constant DC
/// carrier at final L32, Goal `e97f1ce7`, Wiki `89576676`).
pub const PROSODY_TAP_LAYER: usize = 16;

/// The stage surface the transcription loops run against. Two implementations:
/// [`Transcriber`] — the parity-first op-for-op layout (the trust anchor, what the
/// probe gates against the oracle) — and [`super::fast::RealtimeTranscriber`] — the
/// folded realtime lane (wide fused qkv, norm weights in matmul rows), gated
/// token-identical against this one in f32.
pub trait SttPipeline<B: Backend> {
    type EncCaches;
    type DecCaches;
    fn device(&self) -> &B::Device;
    fn tekken(&self) -> &Tekken;
    fn mel(&self, samples: &[f32], center: bool) -> Tensor<B, 3>;
    fn stem(&self, mel: Tensor<B, 3>) -> Tensor<B, 3>;
    fn new_enc_caches(&self) -> Self::EncCaches;
    fn new_dec_caches(&self) -> Self::DecCaches;
    /// Encoder transformer over the next stem positions (append-only KV).
    fn encode(&self, embeds: Tensor<B, 3>, caches: &mut Self::EncCaches) -> Tensor<B, 3>;
    /// Like [`Self::encode`], also returning the weightless-normed mid-depth hidden
    /// state at 1-based `tap_layer` for prosody capture without extra encoder passes.
    fn encode_with_tap(
        &self,
        embeds: Tensor<B, 3>,
        caches: &mut Self::EncCaches,
        tap_layer: usize,
    ) -> (Tensor<B, 3>, Tensor<B, 3>);
    fn project(&self, hidden: Tensor<B, 3>) -> Tensor<B, 3>;
    fn ada_scales(&self, n_delay: usize) -> AdaScales<B>;
    fn embed(&self, ids: &[u32]) -> Tensor<B, 3>;
    /// One decoder pass (prefill or single step), appending to the caches.
    /// Returns hidden states in whatever form the lane's [`SttPipeline::logits_last`]
    /// expects (raw: final-normed; fast: unnormed residual).
    fn decode_step(
        &self,
        embeds: Tensor<B, 3>,
        ada: &AdaScales<B>,
        caches: &mut Self::DecCaches,
    ) -> Tensor<B, 3>;
    fn logits_last(&self, hidden: Tensor<B, 3>) -> Tensor<B, 1>;
}

use super::decoder::AdaScales;

pub struct Transcriber<B: Backend> {
    pub mel: VoxtralMel<B>,
    pub encoder: AudioEncoder<B>,
    pub decoder: Decoder<B>,
    pub tekken: Tekken,
    device: B::Device,
}

impl<B: Backend> SttPipeline<B> for Transcriber<B> {
    type EncCaches = super::encoder::EncoderCaches<B>;
    type DecCaches = DecoderCaches<B>;
    fn device(&self) -> &B::Device {
        &self.device
    }
    fn tekken(&self) -> &Tekken {
        &self.tekken
    }
    fn mel(&self, samples: &[f32], center: bool) -> Tensor<B, 3> {
        self.mel.forward(samples, center, &self.device)
    }
    fn stem(&self, mel: Tensor<B, 3>) -> Tensor<B, 3> {
        self.encoder.stem(mel)
    }
    fn new_enc_caches(&self) -> Self::EncCaches {
        self.encoder.new_caches()
    }
    fn new_dec_caches(&self) -> Self::DecCaches {
        self.decoder.new_caches()
    }
    fn encode(&self, embeds: Tensor<B, 3>, caches: &mut Self::EncCaches) -> Tensor<B, 3> {
        self.encoder.forward(embeds, caches)
    }
    fn encode_with_tap(
        &self,
        embeds: Tensor<B, 3>,
        caches: &mut Self::EncCaches,
        tap_layer: usize,
    ) -> (Tensor<B, 3>, Tensor<B, 3>) {
        self.encoder.forward_tapped(embeds, caches, tap_layer)
    }
    fn project(&self, hidden: Tensor<B, 3>) -> Tensor<B, 3> {
        self.encoder.project(hidden)
    }
    fn ada_scales(&self, n_delay: usize) -> AdaScales<B> {
        self.decoder.ada_scales(n_delay, &self.device)
    }
    fn embed(&self, ids: &[u32]) -> Tensor<B, 3> {
        self.decoder.embed.forward(ids, &self.device)
    }
    fn decode_step(
        &self,
        embeds: Tensor<B, 3>,
        ada: &AdaScales<B>,
        caches: &mut Self::DecCaches,
    ) -> Tensor<B, 3> {
        self.decoder.forward(embeds, ada, caches)
    }
    fn logits_last(&self, hidden: Tensor<B, 3>) -> Tensor<B, 1> {
        self.decoder.logits_last(hidden)
    }
}

/// Per-frame timing (ms) for the honest latency report.
pub struct FrameTiming {
    pub encoder_ms: f32,
    pub decoder_ms: f32,
}

pub struct Transcription {
    /// Full token sequence: prompt + generated (oracle-comparable).
    pub tokens: Vec<u32>,
    pub prompt_len: usize,
    pub text: String,
    pub timings: Vec<FrameTiming>,
}

impl<B: Backend> Transcriber<B> {
    pub fn load(
        loader: &WeightLoader,
        tekken: Tekken,
        max_tokens: usize,
        device: &B::Device,
    ) -> Self {
        Self {
            mel: VoxtralMel::new(device),
            encoder: AudioEncoder::load(loader, max_tokens * DOWNSAMPLE, device),
            decoder: Decoder::load(loader, max_tokens, device),
            tekken,
            device: device.clone(),
        }
    }

    /// Offline transcription of a full 16 kHz clip at the given delay.
    /// `incremental_encoder`: false = one batch encoder pass (the oracle's
    /// own semantic, cheapest for files); true = advance the encoder 4
    /// positions per frame through its KV cache (the streaming path — gated
    /// in the probe). "Identical output" there means the TRANSCRIPT: streaming
    /// must not change what the ears hear. It measured bit-identical because
    /// the KV cache re-derives the same attention over the same prefix, but
    /// that is an observation, not the bar — retiling the encoder is allowed to
    /// move the tensors and must be judged on the transcript
    /// (wiki:f5dcc88988bb28e472e50fa030332adb).
    pub fn transcribe(
        &self,
        audio: &[f32],
        delay_ms: usize,
        incremental_encoder: bool,
    ) -> Transcription {
        transcribe(self, audio, delay_ms, incremental_encoder)
    }
}

/// Offline transcription over any [`SttPipeline`] lane (see [`Transcriber::transcribe`]).
pub fn transcribe<B: Backend, O: SttPipeline<B>>(
    organs: &O,
    audio: &[f32],
    delay_ms: usize,
    incremental_encoder: bool,
) -> Transcription {
    let n_delay = delay_tokens(delay_ms);
    let padded = pad_audio(audio, n_delay);
    let prompt = prompt_ids(n_delay);
    let mel = organs.mel(&padded, true);
    let n_tokens = mel.dims()[2] / MEL_PER_TOK;

    // conv stem over the whole mel (streaming-equivalent: causal convs)
    let stem = organs.stem(mel); // [1, n_tokens*4, 1280]

    // audio embeds: batch (one pass) or incremental (4 positions/step)
    let mut enc_caches = organs.new_enc_caches();
    let audio_embeds: Tensor<B, 3> = if incremental_encoder {
        let mut chunks = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let h = organs.encode(
                stem.clone().narrow(1, t * DOWNSAMPLE, DOWNSAMPLE),
                &mut enc_caches,
            );
            chunks.push(organs.project(h));
        }
        Tensor::cat(chunks, 1)
    } else {
        let h = organs.encode(stem, &mut enc_caches);
        organs.project(h)
    }; // [1, n_tokens, 3072]

    let ada = organs.ada_scales(n_delay);
    let mut caches = organs.new_dec_caches();

    // prefill: prompt ids + aligned audio embeds
    let l = prompt.len();
    let tok = organs.embed(&prompt);
    let embeds = tok + audio_embeds.clone().narrow(1, 0, l);
    let hidden = organs.decode_step(embeds, &ada, &mut caches);
    let mut next = argmax_host::<B>(organs.logits_last(hidden));

    let mut tokens = prompt.clone();
    let mut timings = Vec::new();
    tokens.push(next);

    // decode: one token per remaining audio position
    for pos in l + 1..n_tokens {
        if next == EOS {
            break;
        }
        let t0 = Instant::now();
        let tok = organs.embed(&[next]);
        let embeds = tok + audio_embeds.clone().narrow(1, pos - 1, 1);
        let enc_ms = 0.0; // batch-encoder mode: encoder cost paid up front
        let hidden = organs.decode_step(embeds, &ada, &mut caches);
        next = argmax_host::<B>(organs.logits_last(hidden));
        tokens.push(next);
        timings.push(FrameTiming {
            encoder_ms: enc_ms,
            decoder_ms: t0.elapsed().as_secs_f32() * 1000.0,
        });
    }

    let text = organs.tekken().decode(&tokens);
    Transcription {
        tokens,
        prompt_len: l,
        text,
        timings,
    }
}

/// Argmax with host readback — one sync per frame.
fn argmax_host<B: Backend>(logits: Tensor<B, 1>) -> u32 {
    #[cfg(feature = "voxtral-cuda")]
    let idx = super::argmax_cuda::argmax(logits);
    #[cfg(not(feature = "voxtral-cuda"))]
    let idx = logits.argmax(0);
    let data = idx.into_data();
    let id = data.iter::<i64>().next().expect("argmax scalar") as u32;
    id
}

/// A token emitted by the streaming path, with its honest latency: wall time
/// from "the last audio sample this token needed became available" to "the
/// token id was read back from the GPU".
pub struct StreamedToken {
    pub id: u32,
    pub latency_ms: f32,
    /// Position in the full sequence (prompt included).
    pub pos: usize,
    /// Wall time spent producing this token's audio embed (mel + stem +
    /// encoder step + projector — host submission; the GPU drain lands in
    /// `dec_ms`'s sync). The first emission carries the whole prompt's worth.
    /// A grouped finish charges its shared frontend/encoder/projector submission
    /// once to the first tail emission; later embeds in that block carry zero.
    pub enc_ms: f32,
    /// Wall time of the decoder step through the argmax readback (the
    /// per-frame GPU sync). First emission = prefill.
    pub dec_ms: f32,
}

/// Incremental (online) transcription: push 16 kHz samples in, get tokens
/// out at the conditioned delay. The 32-token silence prefix is synthetic and
/// pre-loaded; every stage is chunk-exact against the batch path:
///   - mel: frame g needs samples [g·160−200, g·160+200) — recomputed from
///     the raw buffer per token, so torch's center=True semantics hold
///     exactly (the first 200 virtual samples fall in the silence prefix);
///   - conv stem: per token, re-run over 4 context mel frames + 8 new ones
///     and keep the last 4 positions (convs are local; parity-checked
///     against the batch stem in the listen bin's file mode);
///   - encoder: 4-position KV steps (probe gate 9: bit-identical to batch);
///   - decoder: prompt prefill once enough audio queued, then 1 step/token.
pub struct StreamingTranscriber<'a, B: Backend, O: SttPipeline<B>> {
    stt: &'a O,
    ada: super::decoder::AdaScales<B>,
    enc_caches: O::EncCaches,
    dec_caches: O::DecCaches,
    prompt: Vec<u32>,
    samples: Vec<f32>,
    tokens_encoded: usize, // audio tokens turned into embeds so far
    /// Per-token audio embeds + the instant their samples completed
    /// (latency is measured from here — encoder + queueing + decoder) + the
    /// wall time the encoder side spent on this token.
    queue: std::collections::VecDeque<(Tensor<B, 3>, Instant, f32)>,
    pub tokens: Vec<u32>, // full sequence: prompt + generated
    finished: bool,       // saw EOS
    /// Optional per-token mean-pooled encoder hidden states (`[1, ENC_HIDDEN]`)
    /// captured on the device for active speech steps (`k >= N_LEFT_PAD_TOKENS`)
    /// with zero per-step GPU-to-CPU sync. `None` on ordinary transcription.
    prosody_frames: Option<Vec<Tensor<B, 2>>>,
    /// Number of active-speech prosody frames already drained mid-stream via
    /// [`Self::drain_prosody_frames`], so [`Self::take_prosody_frames`] preserves the
    /// exact total `max_frames` truncation even after incremental drains.
    prosody_drained: usize,
    #[cfg(test)]
    encoder_calls: usize,
    #[cfg(test)]
    projector_calls: usize,
    #[cfg(test)]
    grouped_finishes: usize,
}

/// Immutable encoder-only silence prefix belonging to one loaded model/device
/// and its owning thread. Ears owns it; never persist or share across reloads.
/// Cloned cache containers append into fresh tensors; seed handles stay alive.
/// No decoder, samples, delay conditioning or request timestamps are retained.
pub(crate) struct EncoderPrefix<B: Backend, C> {
    caches: C,
    embeddings: Vec<Tensor<B, 3>>,
}

impl<'a, B: Backend, O: SttPipeline<B>> StreamingTranscriber<'a, B, O> {
    pub fn new(stt: &'a O, delay_ms: usize) -> Self {
        let n_delay = delay_tokens(delay_ms);
        Self {
            ada: stt.ada_scales(n_delay),
            enc_caches: stt.new_enc_caches(),
            dec_caches: stt.new_dec_caches(),
            prompt: prompt_ids(n_delay),
            samples: vec![0f32; N_LEFT_PAD_TOKENS * SAMPLES_PER_TOK],
            tokens_encoded: 0,
            queue: std::collections::VecDeque::new(),
            tokens: Vec::new(),
            finished: false,
            prosody_frames: None,
            prosody_drained: 0,
            #[cfg(test)]
            encoder_calls: 0,
            #[cfg(test)]
            projector_calls: 0,
            #[cfg(test)]
            grouped_finishes: 0,
            stt,
        }
    }

    /// Called once on the fresh load-time warmup stream, which then continues
    /// normally. Preserve the original 31 M4 calls, not one large encoder pass.
    pub(crate) fn prepare_encoder_prefix(&mut self) -> EncoderPrefix<B, O::EncCaches>
    where O::EncCaches: Clone {
        assert_eq!(self.tokens_encoded, 0, "prefix preparation needs a fresh stream");
        assert_eq!(self.samples.len(), N_LEFT_PAD_TOKENS * SAMPLES_PER_TOK);
        assert!(self.tokens.is_empty() && self.queue.is_empty() && !self.finished);
        assert!(self.push(&[]).is_empty(), "encoder prefix must not decode");
        // k31 needs the first40 real samples; it must never enter the seed.
        assert_eq!(self.tokens_encoded, N_LEFT_PAD_TOKENS - 1);
        assert_eq!(self.queue.len(), self.tokens_encoded);
        EncoderPrefix {
            caches: self.enc_caches.clone(),
            embeddings: self.queue.iter().map(|(t, _, _)| t.clone()).collect(),
        }
    }

    /// The caller must use the seed from this same loaded model/device/owner.
    /// Only Ears uses this in production. Each request owns its mutable state.
    pub(crate) fn from_encoder_prefix(
        stt: &'a O, delay_ms: usize, prefix: &EncoderPrefix<B, O::EncCaches>,
    ) -> Self where O::EncCaches: Clone {
        let mut stream = Self::new(stt, delay_ms);
        stream.enc_caches = prefix.caches.clone();
        stream.tokens_encoded = prefix.embeddings.len();
        let available = Instant::now();
        stream.queue = prefix.embeddings.iter()
            .map(|t| (t.clone(), available, 0.0)).collect();
        stream
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Opt into capturing per-80ms active-speech mid-depth `Vox_L16` encoder frames
    /// (`k >= N_LEFT_PAD_TOKENS`, [`PROSODY_TAP_LAYER`]) on the device during streaming,
    /// with zero per-step host sync. Read them once via [`Self::take_prosody_frames`].
    pub fn enable_prosody_capture(&mut self) {
        if self.prosody_frames.is_none() {
            self.prosody_frames = Some(Vec::new());
        }
    }

    /// Incrementally drain all newly captured active-speech `Vox_L16` frames so far
    /// (`[count, dim]` flat f32, single device readback) while keeping prosody capture
    /// active for subsequent [`Self::push`] calls.
    pub fn drain_prosody_frames(&mut self) -> (Vec<f32>, usize, usize) {
        let Some(pf) = self.prosody_frames.as_mut() else {
            return (Vec::new(), 0, 0);
        };
        if pf.is_empty() {
            return (Vec::new(), 0, 0);
        }
        let frames = std::mem::take(pf);
        let dim = frames[0].dims()[1];
        let count = frames.len();
        self.prosody_drained += count;
        let cat = Tensor::cat(frames, 0);
        let data: Vec<f32> = cat
            .into_data()
            .convert::<f32>()
            .to_vec()
            .expect("prosody frames drain readback");
        (data, count, dim)
    }

    /// Consume remaining captured active-speech `Vox_L16` frames up to `max_frames`
    /// total across the stream (`[count, dim]` flat f32, single device readback).
    pub fn take_prosody_frames(&mut self, max_frames: usize) -> (Vec<f32>, usize, usize) {
        let Some(mut frames) = self.prosody_frames.take() else {
            return (Vec::new(), 0, 0);
        };
        let keep = max_frames.saturating_sub(self.prosody_drained);
        frames.truncate(keep);
        if frames.is_empty() {
            return (Vec::new(), 0, 0);
        }
        let dim = frames[0].dims()[1];
        let count = frames.len();
        self.prosody_drained += count;
        let cat = Tensor::cat(frames, 0);
        let data: Vec<f32> = cat
            .into_data()
            .convert::<f32>()
            .to_vec()
            .expect("prosody frames readback");
        (data, count, dim)
    }

    /// Encoder-only `Vox_L16` extraction (`Goal c609e223`): runs the causal
    /// audio encoder with [`PROSODY_TAP_LAYER`] over `new_samples` using the
    /// exact same left-padding prefix and `stem_step` windows as live
    /// streaming, with zero projector calls and zero LM decoder steps.
    ///
    /// Returns `(frames, count, dim)` trimmed to `max_frames` active speech
    /// frames (`k >= N_LEFT_PAD_TOKENS`).
    pub(crate) fn encode_prosody_only(
        &mut self,
        new_samples: &[f32],
        max_frames: usize,
    ) -> (Vec<f32>, usize, usize) {
        if new_samples.is_empty() || max_frames == 0 {
            return (Vec::new(), 0, 0);
        }
        let align = (SAMPLES_PER_TOK - new_samples.len() % SAMPLES_PER_TOK) % SAMPLES_PER_TOK;
        self.samples.extend_from_slice(new_samples);
        self.samples
            .resize(self.samples.len() + align + N_FFT / 2, 0.0);

        let target_tokens = N_LEFT_PAD_TOKENS + max_frames;
        let mut collected: Vec<Tensor<B, 2>> = Vec::with_capacity(max_frames);
        // Use the exact two encoder block sizes (18 tokens and 1 token) that
        // `Ears::load` warmup already compiles and autotunes on GPU.
        const ENCODE_BLOCK_TOKENS: usize = 18;

        while self.tokens_encoded < target_tokens {
            let k0 = self.tokens_encoded;
            let n = if target_tokens - k0 >= ENCODE_BLOCK_TOKENS {
                ENCODE_BLOCK_TOKENS
            } else {
                1
            };
            let last_needed = (8 * (k0 + n - 1) + 7) * HOP + N_FFT / 2;
            debug_assert!(
                self.samples.len() >= last_needed,
                "encode_prosody_only padding too short: {} < {last_needed}",
                self.samples.len()
            );
            let stems: Vec<_> = (0..n).map(|i| self.stem_step(k0 + i)).collect();
            let (_hidden, tap) = self.stt.encode_with_tap(
                Tensor::cat(stems, 1),
                &mut self.enc_caches,
                PROSODY_TAP_LAYER,
            );
            #[cfg(test)]
            {
                self.encoder_calls += 1;
            }
            for i in 0..n {
                let k = k0 + i;
                if k >= N_LEFT_PAD_TOKENS && collected.len() < max_frames {
                    let tap_slice = tap.clone().narrow(1, i * DOWNSAMPLE, DOWNSAMPLE);
                    let dim = tap_slice.dims()[2];
                    collected.push(tap_slice.mean_dim(1).reshape([1, dim]));
                }
            }
            self.tokens_encoded += n;
        }

        if collected.is_empty() {
            return (Vec::new(), 0, 0);
        }
        let dim = collected[0].dims()[1];
        let count = collected.len();
        let cat = Tensor::cat(collected, 0);
        let data: Vec<f32> = cat
            .into_data()
            .convert::<f32>()
            .to_vec()
            .expect("encode_prosody_only readback");
        (data, count, dim)
    }

    /// Finish-only specialization: same finite padding, frontend windows and
    /// projector groups, but one causal encoder block for the known18-step tail.
    /// All other requests retain push's exact original schedule.
    pub(crate) fn push_finish(&mut self, new_samples: &[f32]) -> Vec<StreamedToken> {
        let total = self.samples.len() + new_samples.len();
        let ready = total.saturating_sub(N_FFT / 2 + 7 * HOP) / SAMPLES_PER_TOK + 1;
        if self.finished || self.tokens.is_empty() || !self.queue.is_empty()
            || self.prompt != prompt_ids(delay_tokens(480))
            || ready.saturating_sub(self.tokens_encoded) != 18 {
            return self.push(new_samples);
        }
        self.samples.extend_from_slice(new_samples);
        let available = Instant::now();
        let stems: Vec<_> = (0..18).map(|i| self.stem_step(self.tokens_encoded + i)).collect();
        let (hidden, tap_hidden) = if self.prosody_frames.is_some() {
            let (h, tap) = self
                .stt
                .encode_with_tap(Tensor::cat(stems, 1), &mut self.enc_caches, PROSODY_TAP_LAYER);
            (h, Some(tap))
        } else {
            (self.stt.encode(Tensor::cat(stems, 1), &mut self.enc_caches), None)
        };
        #[cfg(test)]
        { self.encoder_calls += 1; self.grouped_finishes += 1; }
        for i in 0..18 {
            let slice = hidden.clone().narrow(1, i * DOWNSAMPLE, DOWNSAMPLE);
            if self.tokens_encoded + i >= N_LEFT_PAD_TOKENS {
                if let (Some(pf), Some(tap)) = (self.prosody_frames.as_mut(), tap_hidden.as_ref()) {
                    let tap_slice = tap.clone().narrow(1, i * DOWNSAMPLE, DOWNSAMPLE);
                    let dim = tap_slice.dims()[2];
                    pf.push(tap_slice.mean_dim(1).reshape([1, dim]));
                }
            }
            // Keep each L4 projector's stacking and matmul shape unchanged.
            let projected = self.stt.project(slice);
            self.queue.push_back((projected, available, 0.0));
            #[cfg(test)]
            { self.projector_calls += 1; }
        }
        self.tokens_encoded += 18;
        // One shared submission cost, charged once to the first queued embed.
        // This is host submission time, not per-row GPU attribution.
        self.queue.front_mut().unwrap().2 = available.elapsed().as_secs_f32() * 1000.0;
        // No additional encoder row is ready; use the unchanged decoder drain.
        self.push(&[])
    }

    /// Exactly the original context window/stem calculation for audio step k.
    fn stem_step(&self, k: usize) -> Tensor<B, 3> {
        let g0 = (8 * k).saturating_sub(DOWNSAMPLE);
        let ctx = 8 * k - g0;
        let s0 = (g0 * HOP) as isize - (N_FFT / 2) as isize;
        let s1 = (8 * k + 7) * HOP + N_FFT / 2;
        let slice: Vec<f32> = if s0 < 0 {
            let mut v = vec![0f32; (-s0) as usize];
            v.extend_from_slice(&self.samples[..s1]);
            v
        } else {
            self.samples[s0 as usize..s1].to_vec()
        };
        let mel = self.stt.mel(&slice, false);
        let stem = self.stt.stem(mel);
        stem.clone().narrow(1, ctx / 2, DOWNSAMPLE)
    }

    /// Feed new samples; returns any tokens that became ready.
    pub fn push(&mut self, new_samples: &[f32]) -> Vec<StreamedToken> {
        self.samples.extend_from_slice(new_samples);
        let mut out = Vec::new();
        if self.finished {
            return out;
        }

        // 1. encode every audio token whose samples are complete
        loop {
            let k = self.tokens_encoded;
            let last_needed = (8 * k + 7) * HOP + N_FFT / 2; // exclusive
            if self.samples.len() < last_needed {
                break;
            }
            let avail = Instant::now();
            let new = self.stem_step(k);
            let h = if self.prosody_frames.is_some() {
                let (h, tap) = self
                    .stt
                    .encode_with_tap(new, &mut self.enc_caches, PROSODY_TAP_LAYER);
                if k >= N_LEFT_PAD_TOKENS {
                    if let Some(ref mut pf) = self.prosody_frames {
                        let dim = tap.dims()[2];
                        pf.push(tap.mean_dim(1).reshape([1, dim]));
                    }
                }
                h
            } else {
                self.stt.encode(new, &mut self.enc_caches)
            };
            let proj = self.stt.project(h);
            #[cfg(test)]
            { self.encoder_calls += 1; self.projector_calls += 1; }
            self.queue
                .push_back((proj, avail, avail.elapsed().as_secs_f32() * 1000.0));
            self.tokens_encoded += 1;
        }

        // 2. prefill once the prompt's audio positions are all queued
        let l = self.prompt.len();
        if self.tokens.is_empty() && self.queue.len() >= l {
            // latency counts from the LAST prompt-position embed becoming
            // available — the binding constraint for the first emission.
            let mut avail: Option<Instant> = None;
            let mut enc_ms = 0f32;
            let audio: Vec<_> = (0..l)
                .map(|_| {
                    let (t, a, e) = self.queue.pop_front().unwrap();
                    avail = Some(avail.map_or(a, |x| x.max(a)));
                    enc_ms += e;
                    t
                })
                .collect();
            let avail = avail.expect("l > 0");
            let t0 = Instant::now();
            let audio = Tensor::cat(audio, 1);
            let tok = self.stt.embed(&self.prompt);
            let hidden = self
                .stt
                .decode_step(tok + audio, &self.ada, &mut self.dec_caches);
            let id = argmax_host::<B>(self.stt.logits_last(hidden));
            self.tokens.extend_from_slice(&self.prompt);
            self.tokens.push(id);
            out.push(StreamedToken {
                id,
                latency_ms: avail.elapsed().as_secs_f32() * 1000.0,
                pos: self.tokens.len() - 1,
                enc_ms,
                dec_ms: t0.elapsed().as_secs_f32() * 1000.0,
            });
            if id == EOS {
                self.finished = true;
                return out;
            }
        }

        // 3. one decoder step per queued audio token
        while !self.tokens.is_empty() && !self.queue.is_empty() {
            let (audio, avail, enc_ms) = self.queue.pop_front().unwrap();
            let t0 = Instant::now();
            let prev = *self.tokens.last().unwrap();
            let tok = self.stt.embed(&[prev]);
            let hidden = self
                .stt
                .decode_step(tok + audio, &self.ada, &mut self.dec_caches);
            let id = argmax_host::<B>(self.stt.logits_last(hidden));
            self.tokens.push(id);
            out.push(StreamedToken {
                id,
                latency_ms: avail.elapsed().as_secs_f32() * 1000.0,
                pos: self.tokens.len() - 1,
                enc_ms,
                dec_ms: t0.elapsed().as_secs_f32() * 1000.0,
            });
            if id == EOS {
                self.finished = true;
                break;
            }
        }
        out
    }

    /// Transcript so far.
    pub fn text(&self) -> String {
        self.stt.tekken().decode(&self.tokens)
    }
}

#[cfg(test)]
#[derive(Debug, PartialEq)]
pub(crate) struct PrefixTestState {
    pub encoded: usize,
    pub queued: usize,
    pub tokens: usize,
    pub positions: Vec<usize>,
    pub last_embedding: Vec<f32>,
}

#[cfg(test)]
#[derive(Debug, serde::Serialize)]
pub(crate) struct TailBlockTestState {
    pub encoded: usize,
    pub encoder_calls: usize,
    pub projector_calls: usize,
    pub grouped_finishes: usize,
    pub decoder_steps: usize,
    pub queued: usize,
    pub samples: usize,
    pub eos: bool,
    pub encoder_positions: Vec<usize>,
}

#[cfg(test)]
impl<B: Backend> EncoderPrefix<B, super::fast::FastCaches<B>> {
    pub(crate) fn test_snapshot(&self) -> (Vec<(usize, usize, Vec<f32>, Vec<f32>)>, Vec<Vec<f32>>) {
        let caches = [&self.caches.0[0], self.caches.0.last().unwrap()].into_iter()
            .map(|c| c.prefix_test_sample()).collect();
        let embeds = self.embeddings.iter().map(|t| {
            t.clone().narrow(2, 0, t.dims()[2].min(8))
                .into_data().iter::<f32>().collect()
        }).collect();
        (caches, embeds)
    }
}

#[cfg(test)]
impl<'a, B: Backend, O: SttPipeline<B, EncCaches = super::fast::FastCaches<B>>>
    StreamingTranscriber<'a, B, O>
{
    pub(crate) fn prefix_test_state(&self) -> PrefixTestState {
        PrefixTestState {
            encoded: self.tokens_encoded, queued: self.queue.len(), tokens: self.tokens.len(),
            positions: self.enc_caches.0.iter().map(|c| c.pos).collect(),
            last_embedding: self.queue.back().map_or_else(Vec::new, |(t, _, _)|
                t.clone().into_data().iter::<f32>().collect()),
        }
    }

    pub(crate) fn tail_block_test_state(&self) -> TailBlockTestState {
        TailBlockTestState {
            encoded: self.tokens_encoded, encoder_calls: self.encoder_calls,
            projector_calls: self.projector_calls, grouped_finishes: self.grouped_finishes,
            decoder_steps: self.tokens.len().saturating_sub(self.prompt.len()),
            queued: self.queue.len(), samples: self.samples.len(), eos: self.finished,
            encoder_positions: self.enc_caches.0.iter().map(|c| c.pos).collect(),
        }
    }
}

#[cfg(test)]
mod prefix_tests {
    use super::*;
    use super::super::fast::{FastCaches, FastKv};
    use std::cell::{Cell, RefCell};
    type Cpu = burn_ndarray::NdArray<f32>;

    // Tiny deterministic stages exercise the REAL streaming schedule and
    // FastKv append/COW semantics. They are not a CPU model implementation.
    #[derive(Default)]
    struct Probe {
        device: burn_ndarray::NdArrayDevice,
        encodes: Cell<usize>,
        windows: RefCell<Vec<Vec<f32>>>,
        decode_shapes: RefCell<Vec<(usize, usize)>>,
        never_eos: Cell<bool>,
        encode_rows: RefCell<Vec<usize>>,
        projector_inputs: RefCell<Vec<Vec<f32>>>,
        decoder_inputs: RefCell<Vec<Vec<f32>>>,
    }

    impl SttPipeline<Cpu> for Probe {
        type EncCaches = FastCaches<Cpu>;
        type DecCaches = usize;
        fn device(&self) -> &burn_ndarray::NdArrayDevice { &self.device }
        fn tekken(&self) -> &Tekken { panic!("schedule fixture does not decode text") }
        fn mel(&self, samples: &[f32], center: bool) -> Tensor<Cpu, 3> {
            assert!(!center);
            self.windows.borrow_mut().push(samples.to_vec());
            let frames = (samples.len() - N_FFT) / HOP + 1;
            Tensor::full([1, 1, frames], samples.iter().sum::<f32>(), &self.device)
        }
        fn stem(&self, mel: Tensor<Cpu, 3>) -> Tensor<Cpu, 3> {
            let frames = mel.dims()[2] / 2;
            let value = mel.into_data().iter::<f32>().next().unwrap();
            Tensor::full([1, frames, 1], value, &self.device)
        }
        fn new_enc_caches(&self) -> FastCaches<Cpu> { FastCaches(vec![FastKv::new(ENC_WINDOW)]) }
        fn new_dec_caches(&self) -> usize { 0 }
        fn encode(&self, x: Tensor<Cpu, 3>, caches: &mut FastCaches<Cpu>) -> Tensor<Cpu, 3> {
            self.encodes.set(self.encodes.get() + 1);
            let rows = x.dims()[1];
            assert!(rows == DOWNSAMPLE || rows == 18 * DOWNSAMPLE);
            assert_eq!(x.dims(), [1, rows, 1]);
            self.encode_rows.borrow_mut().push(rows);
            let kv = x.clone().reshape([1, 1, rows, 1]);
            let _ = caches.0[0].update(kv.clone(), kv);
            x
        }
        fn encode_with_tap(
            &self,
            x: Tensor<Cpu, 3>,
            caches: &mut FastCaches<Cpu>,
            tap_layer: usize,
        ) -> (Tensor<Cpu, 3>, Tensor<Cpu, 3>) {
            assert_eq!(tap_layer, PROSODY_TAP_LAYER);
            let h = self.encode(x, caches);
            (h.clone(), h.add_scalar(1000.0))
        }
        fn project(&self, hidden: Tensor<Cpu, 3>) -> Tensor<Cpu, 3> {
            assert_eq!(hidden.dims(), [1, DOWNSAMPLE, 1], "projector must remain L4");
            self.projector_inputs.borrow_mut().push(hidden.clone().into_data().iter::<f32>().collect());
            hidden.sum_dim(1)
        }
        fn ada_scales(&self, delay: usize) -> AdaScales<Cpu> {
            AdaScales(vec![Tensor::full([1, 1, 1], delay as f32, &self.device)])
        }
        fn embed(&self, ids: &[u32]) -> Tensor<Cpu, 3> { Tensor::zeros([1, ids.len(), 1], &self.device) }
        fn decode_step(&self, x: Tensor<Cpu, 3>, ada: &AdaScales<Cpu>, calls: &mut usize) -> Tensor<Cpu, 3> {
            let delay = ada.0[0].clone().into_data().iter::<f32>().next().unwrap() as usize;
            self.decode_shapes.borrow_mut().push((x.dims()[1], delay));
            self.decoder_inputs.borrow_mut().push(x.clone().into_data().iter::<f32>().collect());
            *calls += 1;
            Tensor::full([1, 1, 1], *calls as f32, &self.device)
        }
        fn logits_last(&self, hidden: Tensor<Cpu, 3>) -> Tensor<Cpu, 1> {
            let calls = hidden.into_data().iter::<f32>().next().unwrap();
            let id = if calls >= 2.0 && !self.never_eos.get() { EOS as usize } else { 3 };
            let mut logits = vec![0.0f32; 4];
            logits[id] = 1.0;
            Tensor::from_data(TensorData::new(logits, [4]), &self.device)
        }
    }

    #[test]
    fn encoder_prefix_reuse_skips_completed_work() {
        let probe = Probe::default();
        let mut warm = StreamingTranscriber::new(&probe, 480);
        let seed = warm.prepare_encoder_prefix();
        assert_eq!(probe.encodes.get(), 31);
        assert_eq!(warm.prefix_test_state().positions, [124]);
        assert_eq!(seed.embeddings.len(), 31);
        assert!(warm.push(&[0.0; 40]).is_empty());
        assert_eq!(probe.encodes.get(), 32, "warmup continues without redoing prefix");

        let before = Instant::now();
        let mut request = StreamingTranscriber::from_encoder_prefix(&probe, 480, &seed);
        let after = Instant::now();
        assert!(request.queue.iter().all(|(_, at, cost)| *at >= before && *at <= after && *cost == 0.0));
        assert_eq!(request.samples.len(), N_LEFT_PAD_TOKENS * SAMPLES_PER_TOK);
        assert!(request.push(&[]).is_empty());
        // Genuine behavior: old whole-prefix scheduling spends another31 calls.
        assert_eq!(probe.encodes.get(), 32, "new request must reuse completed encoder work");
        assert!(request.push(&[0.0; 39]).is_empty());
        assert_eq!(probe.encodes.get(), 32);
        assert!(request.push(&[0.0]).is_empty());
        assert_eq!(probe.encodes.get(), 33);
        assert_eq!(request.prefix_test_state().positions, [128]);
    }

    #[test]
    fn encoder_prefix_boundary_keeps_first_real_impulse() {
        let probe = Probe::default();
        let mut fresh = StreamingTranscriber::new(&probe, 480);
        let seed = fresh.prepare_encoder_prefix();
        let original = seed.test_snapshot();
        let mut zero = StreamingTranscriber::from_encoder_prefix(&probe, 480, &seed);
        let mut impulse = StreamingTranscriber::from_encoder_prefix(&probe, 480, &seed);
        let mut first = [0.0; 39];
        first[0] = 1.0;
        let before = probe.encodes.get();
        assert!(impulse.push(&first).is_empty());
        assert_eq!(probe.encodes.get(), before);
        assert_eq!(impulse.prefix_test_state().encoded, 31);
        assert!(impulse.push(&[0.0]).is_empty());
        assert_eq!(probe.encodes.get(), before + 1);
        assert_eq!(probe.windows.borrow().last().unwrap().iter().sum::<f32>(), 1.0);
        assert_eq!(impulse.prefix_test_state().last_embedding, [4.0]);
        assert_eq!(zero.prefix_test_state().positions, [124]);
        assert!(zero.push(&[0.0; 40]).is_empty());
        assert_eq!(zero.prefix_test_state().last_embedding, [0.0]);
        assert_eq!(seed.test_snapshot(), original);
        assert_eq!(fresh.prefix_test_state().positions, [124]);
        // Advancing/consuming one queue never consumes another's31 seed slots.
        assert_eq!(fresh.queue.len(), 31);
        assert_eq!(zero.queue.len(), 32);
        assert_eq!(impulse.queue.len(), 32);
    }

    #[test]
    fn encoder_prefix_preserves_delay_prefill_empty_short_and_eos() {
        let probe = Probe::default();
        let mut warm = StreamingTranscriber::new(&probe, 480);
        let seed = warm.prepare_encoder_prefix();
        for (delay, samples) in [(80, Vec::new()), (480, vec![1.0]), (2400, vec![0.0; 40])] {
            let mut fresh = StreamingTranscriber::new(&probe, delay);
            let mut reused = StreamingTranscriber::from_encoder_prefix(&probe, delay, &seed);
            assert!(fresh.push(&samples).is_empty());
            assert!(reused.push(&samples).is_empty());
            let n_delay = delay_tokens(delay);
            let align = (SAMPLES_PER_TOK - samples.len() % SAMPLES_PER_TOK) % SAMPLES_PER_TOK;
            let tail = vec![0.0; align + (n_delay + 1 + OFFLINE_BUFFER_TOKENS) * SAMPLES_PER_TOK + N_FFT / 2];
            probe.decode_shapes.borrow_mut().clear();
            let a: Vec<_> = fresh.push(&tail).into_iter().map(|t| t.id).collect();
            let expected_shapes = probe.decode_shapes.borrow().clone();
            probe.decode_shapes.borrow_mut().clear();
            let b: Vec<_> = reused.push(&tail).into_iter().map(|t| t.id).collect();
            assert_eq!(a, b);
            assert_eq!(fresh.tokens, reused.tokens);
            assert_eq!(expected_shapes, *probe.decode_shapes.borrow());
            assert_eq!(expected_shapes[0], (prompt_ids(n_delay).len(), n_delay));
            assert_eq!(expected_shapes[1], (1, n_delay));
            assert!(fresh.is_finished() && reused.is_finished());
            assert!(fresh.push(&[1.0; 40]).is_empty());
            assert!(reused.push(&[1.0; 40]).is_empty());
        }
        assert_eq!(seed.caches.0[0].pos, 124);
    }

    fn tail_samples(accepted: usize, delay: usize) -> Vec<f32> {
        let align = (SAMPLES_PER_TOK - accepted % SAMPLES_PER_TOK) % SAMPLES_PER_TOK;
        vec![0.0; align + (delay_tokens(delay) + 1 + OFFLINE_BUFFER_TOKENS) * SAMPLES_PER_TOK + N_FFT / 2]
    }

    #[test]
    fn tail_block_replaces_18_encoder_calls_with_one_and_preserves_stage_order() {
        let eager_probe = Probe::default();
        let grouped_probe = Probe::default();
        eager_probe.never_eos.set(true);
        grouped_probe.never_eos.set(true);
        let mut eager = StreamingTranscriber::new(&eager_probe, 480);
        let mut grouped = StreamingTranscriber::new(&grouped_probe, 480);
        let real: Vec<f32> = (0..11520).map(|i| (i / 160 % 13) as f32 / 1024.0).collect();
        eager.push(&real);
        grouped.push(&real);
        let before_a = eager_probe.encodes.get();
        let before_b = grouped_probe.encodes.get();
        let tail = tail_samples(real.len(), 480);
        let a = eager.push(&tail);
        let b = grouped.push_finish(&tail);
        assert_eq!(eager_probe.encodes.get() - before_a, 18);
        assert_eq!(grouped_probe.encodes.get() - before_b, 1,
            "eligible finish must group the18 encoder calls");
        assert_eq!(grouped_probe.encode_rows.borrow().last(), Some(&72));
        assert_eq!(*eager_probe.windows.borrow(), *grouped_probe.windows.borrow());
        assert_eq!(*eager_probe.projector_inputs.borrow(), *grouped_probe.projector_inputs.borrow());
        assert_eq!(*eager_probe.decoder_inputs.borrow(), *grouped_probe.decoder_inputs.borrow());
        assert_eq!(*eager_probe.decode_shapes.borrow(), *grouped_probe.decode_shapes.borrow());
        assert_eq!(eager.samples, grouped.samples);
        assert_eq!(eager.tokens, grouped.tokens);
        assert_eq!(a.iter().map(|t| (t.id,t.pos)).collect::<Vec<_>>(),
            b.iter().map(|t| (t.id,t.pos)).collect::<Vec<_>>());
        assert_eq!(a.len(), 18);
        assert_eq!(grouped.enc_caches.0[0].pos, 58 * DOWNSAMPLE);
        assert_eq!(eager.enc_caches.0[0].prefix_test_sample(), grouped.enc_caches.0[0].prefix_test_sample());
        assert_eq!((grouped.queue.len(), grouped.grouped_finishes), (0,1));
        assert_eq!(grouped.projector_calls, eager.projector_calls);
        assert_eq!(grouped.tail_block_test_state().decoder_steps, eager.tail_block_test_state().decoder_steps);
        assert!(b.iter().skip(1).all(|t| t.enc_ms == 0.0), "shared submission cost is charged once");
    }

    #[test]
    fn tail_block_fallback_keeps_short_delay_count_queue_and_eos_behavior() {
        // Unprefilled, nondefault, and non18 readiness counts must use push.
        for (delay, count, tail_adjust) in [(480,0,0), (480,1,0), (480,39,0),
            (480,40,0), (480,8999,0), (80,11520,0), (2400,50000,0),
            (480,11520,-1280), (480,11520,1280)] {
            let a_probe = Probe::default();
            let b_probe = Probe::default();
            a_probe.never_eos.set(true);
            b_probe.never_eos.set(true);
            let mut a = StreamingTranscriber::new(&a_probe, delay);
            let mut b = StreamingTranscriber::new(&b_probe, delay);
            let real = vec![0.25; count];
            a.push(&real);
            b.push(&real);
            let len = (tail_samples(count,delay).len() as isize + tail_adjust) as usize;
            let tail = vec![0.0;len];
            let a_ids: Vec<_> = a.push(&tail).into_iter().map(|t| (t.id,t.pos)).collect();
            let b_ids: Vec<_> = b.push_finish(&tail).into_iter().map(|t| (t.id,t.pos)).collect();
            assert_eq!(b.grouped_finishes, 0);
            assert_eq!(a_ids,b_ids);
            assert_eq!(a.samples,b.samples);
            assert_eq!(*a_probe.encode_rows.borrow(),*b_probe.encode_rows.borrow());
            assert_eq!(*a_probe.windows.borrow(),*b_probe.windows.borrow());
            assert_eq!(*a_probe.decoder_inputs.borrow(),*b_probe.decoder_inputs.borrow());
            assert_eq!(a.enc_caches.0[0].prefix_test_sample(),b.enc_caches.0[0].prefix_test_sample());
        }
        let probe = Probe::default();
        let mut ended = StreamingTranscriber::new(&probe,480);
        ended.push(&vec![0.0;10280]);
        assert!(ended.finished);
        let before = probe.encodes.get();
        let len = ended.samples.len();
        let tail = tail_samples(10280,480);
        assert!(ended.push_finish(&tail).is_empty());
        assert_eq!(probe.encodes.get(),before);
        assert_eq!(ended.samples.len(),len+tail.len(), "retain original already-EOS push behavior");
        assert_eq!(ended.grouped_finishes,0);
    }

    #[test]
    fn tail_block_preserves_eos_during_decoder_drain() {
        let a_probe = Probe::default();
        let b_probe = Probe::default();
        let mut a = StreamingTranscriber::new(&a_probe,480);
        let mut b = StreamingTranscriber::new(&b_probe,480);
        assert!(a.push(&vec![0.0;8999]).is_empty());
        assert!(b.push(&vec![0.0;8999]).is_empty());
        assert_eq!(a.push(&[0.0]).len(),1);
        assert_eq!(b.push(&[0.0]).len(),1);
        let tail = tail_samples(9000,480);
        let left = a.push(&tail);
        let right = b.push_finish(&tail);
        assert_eq!(left.len(),1);
        assert_eq!((left[0].id,left[0].pos),(right[0].id,right[0].pos));
        assert_eq!(right[0].id,EOS);
        assert!(a.finished && b.finished);
        assert_eq!((a.queue.len(),b.queue.len(),b.grouped_finishes),(17,17,1));
        assert_eq!(a.tokens,b.tokens);
        assert_eq!(a.enc_caches.0[0].prefix_test_sample(),b.enc_caches.0[0].prefix_test_sample());
    }

    #[test]
    fn prosody_capture_preserves_tokens_and_trims_to_active_speech() {
        assert_eq!(PROSODY_TAP_LAYER, 16);
        let warm_probe = Probe::default();
        let mut warm = StreamingTranscriber::new(&warm_probe, 480);
        let seed = warm.prepare_encoder_prefix();

        let speech = vec![0.25f32; 5 * SAMPLES_PER_TOK];
        let tail = tail_samples(speech.len(), 480);

        let plain_probe = Probe::default();
        let with_p_probe = Probe::default();
        let mut plain = StreamingTranscriber::from_encoder_prefix(&plain_probe, 480, &seed);
        let mut with_p = StreamingTranscriber::from_encoder_prefix(&with_p_probe, 480, &seed);
        with_p.enable_prosody_capture();

        let a1: Vec<_> = plain.push(&speech).into_iter().map(|t| t.id).collect();
        let b1: Vec<_> = with_p.push(&speech).into_iter().map(|t| t.id).collect();
        let a2: Vec<_> = plain.push_finish(&tail).into_iter().map(|t| t.id).collect();
        let b2: Vec<_> = with_p.push_finish(&tail).into_iter().map(|t| t.id).collect();
        assert_eq!(a1, b1);
        assert_eq!(a2, b2);
        assert_eq!(plain.tokens, with_p.tokens);
        assert_eq!(with_p.grouped_finishes, 0);

        let (frames, count, dim) = with_p.take_prosody_frames(5);
        assert_eq!(count, 5);
        assert_eq!(dim, 1);
        assert_eq!(frames.len(), 5);
        assert!(frames.iter().all(|v| v.is_finite()));
        // Short utterances (5 * 1280 samples) stay on the single-step `push` path;
        // `from_encoder_prefix` starts at `k = N_LEFT_PAD_TOKENS - 1`, so projector input 0
        // is the boundary left-pad token (`k = 31`, excluded from active-speech capture) and
        // projector input `i + 1` is active speech frame `i` (`k = N_LEFT_PAD_TOKENS + i`).
        let plain_proj = plain_probe.projector_inputs.borrow();
        let with_p_proj = with_p_probe.projector_inputs.borrow();
        assert_eq!(*plain_proj, *with_p_proj);
        for (i, &f) in frames.iter().enumerate() {
            let expected_final: f32 =
                with_p_proj[i + 1].iter().sum::<f32>() / with_p_proj[i + 1].len() as f32;
            assert!(
                (f - (expected_final + 1000.0)).abs() < 1e-3,
                "frame {i} should come from tapped layer (+1000), got {f} vs final {expected_final}"
            );
        }
        assert_eq!(plain.take_prosody_frames(5), (Vec::new(), 0, 0));
    }

    #[test]
    fn prosody_capture_covers_grouped_tail_finish_and_matches_tapped_layer() {
        assert_eq!(PROSODY_TAP_LAYER, 16);
        let warm_probe = Probe::default();
        let mut warm = StreamingTranscriber::new(&warm_probe, 480);
        let seed = warm.prepare_encoder_prefix();

        let speech: Vec<f32> = (0..9 * SAMPLES_PER_TOK)
            .map(|i| (i / 160 % 13) as f32 / 1024.0 + 0.05)
            .collect();
        let tail = tail_samples(speech.len(), 480);

        let plain_probe = Probe::default();
        let with_p_probe = Probe::default();
        plain_probe.never_eos.set(true);
        with_p_probe.never_eos.set(true);
        let mut plain = StreamingTranscriber::from_encoder_prefix(&plain_probe, 480, &seed);
        let mut with_p = StreamingTranscriber::from_encoder_prefix(&with_p_probe, 480, &seed);
        with_p.enable_prosody_capture();

        let a1: Vec<_> = plain.push(&speech).into_iter().map(|t| t.id).collect();
        let b1: Vec<_> = with_p.push(&speech).into_iter().map(|t| t.id).collect();
        let before_finish_frames = with_p.prosody_frames.as_ref().map(|v| v.len()).unwrap_or(0);
        assert_eq!(
            before_finish_frames, 8,
            "9 * 1280 samples encode 8 active frames in push(), leaving frame 9 for grouped push_finish()"
        );
        let a2: Vec<_> = plain.push_finish(&tail).into_iter().map(|t| t.id).collect();
        let b2: Vec<_> = with_p.push_finish(&tail).into_iter().map(|t| t.id).collect();
        assert_eq!(a1, b1);
        assert_eq!(a2, b2);
        assert_eq!(plain.tokens, with_p.tokens);
        assert_eq!(plain.grouped_finishes, 1);
        assert_eq!(with_p.grouped_finishes, 1);
        assert_eq!(with_p_probe.encode_rows.borrow().last(), Some(&(18 * DOWNSAMPLE)));

        let (frames, count, dim) = with_p.take_prosody_frames(9);
        assert_eq!(count, 9);
        assert_eq!(dim, 1);
        assert_eq!(frames.len(), 9);
        let plain_proj = plain_probe.projector_inputs.borrow();
        let with_p_proj = with_p_probe.projector_inputs.borrow();
        assert_eq!(*plain_proj, *with_p_proj);
        for (i, &f) in frames.iter().enumerate() {
            let expected_final: f32 =
                with_p_proj[i + 1].iter().sum::<f32>() / with_p_proj[i + 1].len() as f32;
            assert!(
                (f - (expected_final + 1000.0)).abs() < 1e-3,
                "frame {i} should come from tapped layer (+1000), got {f} vs final {expected_final}"
            );
        }
    }

    #[test]
    fn prosody_mid_stream_drain_plus_finish_matches_single_take_exactly() {
        let warm_probe = Probe::default();
        let mut warm = StreamingTranscriber::new(&warm_probe, 480);
        let seed = warm.prepare_encoder_prefix();

        let speech: Vec<f32> = (0..9 * SAMPLES_PER_TOK)
            .map(|i| (i / 160 % 13) as f32 / 1024.0 + 0.05)
            .collect();
        let tail = tail_samples(speech.len(), 480);

        let batch_probe = Probe::default();
        let drain_probe = Probe::default();
        batch_probe.never_eos.set(true);
        drain_probe.never_eos.set(true);
        let mut batch = StreamingTranscriber::from_encoder_prefix(&batch_probe, 480, &seed);
        let mut drain = StreamingTranscriber::from_encoder_prefix(&drain_probe, 480, &seed);
        batch.enable_prosody_capture();
        drain.enable_prosody_capture();

        // Batch: push whole speech then finish, take all 9 active frames at once
        let _ = batch.push(&speech);
        let _ = batch.push_finish(&tail);
        let (batch_frames, batch_count, batch_dim) = batch.take_prosody_frames(9);
        assert_eq!(batch_count, 9);

        // Incremental: push in 3-frame chunks and drain after every push, then take tail on finish
        let mut inc_frames = Vec::new();
        let mut inc_count = 0usize;
        let mut inc_dim = 0usize;
        for chunk in speech.chunks(3 * SAMPLES_PER_TOK) {
            let _ = drain.push(chunk);
            let (f, c, d) = drain.drain_prosody_frames();
            if c > 0 {
                inc_dim = d;
                inc_count += c;
                inc_frames.extend_from_slice(&f);
            }
        }
        assert_eq!(inc_count, 8, "expected 8 frames drained mid-stream before finish");
        // Calling drain again before new samples yields empty with zero readback
        assert_eq!(drain.drain_prosody_frames(), (Vec::new(), 0, 0));

        let _ = drain.push_finish(&tail);
        let (tail_f, tail_c, tail_d) = drain.take_prosody_frames(9);
        assert_eq!(tail_c, 1, "expected exactly 1 remaining active frame (9 - 8) after finish");
        assert_eq!(tail_d, batch_dim);
        inc_count += tail_c;
        inc_frames.extend_from_slice(&tail_f);

        assert_eq!(inc_count, batch_count);
        assert_eq!(inc_dim, batch_dim);
        assert_eq!(inc_frames, batch_frames);

        // Non-multiple-of-1280 trailing short chunk (5 * 1280 + 420 -> 6 active tokens):
        // trailing silence flush must NEVER manufacture a 7th active frame!
        let short_speech: Vec<f32> = (0..5 * SAMPLES_PER_TOK + 420)
            .map(|i| (i / 160 % 11) as f32 / 1024.0 + 0.04)
            .collect();
        let short_tail = tail_samples(short_speech.len(), 480);
        let short_probe = Probe::default();
        short_probe.never_eos.set(true);
        let mut short_st = StreamingTranscriber::from_encoder_prefix(&short_probe, 480, &seed);
        short_st.enable_prosody_capture();
        let _ = short_st.push(&short_speech[..3 * SAMPLES_PER_TOK]);
        let (_, c1, _) = short_st.drain_prosody_frames();
        let _ = short_st.push(&short_speech[3 * SAMPLES_PER_TOK..]);
        let (_, c2, _) = short_st.drain_prosody_frames();
        let _ = short_st.push_finish(&short_tail);
        let active_tokens = short_speech.len().div_ceil(SAMPLES_PER_TOK);
        assert_eq!(active_tokens, 6);
        let (_, c3, _) = short_st.take_prosody_frames(active_tokens);
        assert_eq!(
            c1 + c2 + c3,
            active_tokens,
            "short trailing chunk must yield exact {active_tokens} active frames (got {c1}+{c2}+{c3})"
        );
    }

    #[test]
    fn encode_prosody_only_runs_zero_projector_or_decoder_calls() {
        let model = Probe::default();
        let mut seed_stream = StreamingTranscriber::new(&model, 480);
        let prefix = seed_stream.prepare_encoder_prefix();
        let proj_before = model.projector_inputs.borrow().len();
        let dec_before = model.decode_shapes.borrow().len();

        let pcm: Vec<f32> = (0..SAMPLES_PER_TOK * 5 + 320)
            .map(|i| 0.25 * ((i as f32) * 0.03).sin())
            .collect();
        let expected_frames = pcm.len().div_ceil(SAMPLES_PER_TOK);

        let mut enc_only = StreamingTranscriber::from_encoder_prefix(&model, 480, &prefix);
        let (frames, count, dim) = enc_only.encode_prosody_only(&pcm, expected_frames);

        assert_eq!(count, expected_frames);
        assert_eq!(dim, 1);
        assert_eq!(frames.len(), expected_frames);
        assert_eq!(
            model.projector_inputs.borrow().len(),
            proj_before,
            "encode_prosody_only must not invoke projector"
        );
        assert_eq!(
            model.decode_shapes.borrow().len(),
            dec_before,
            "encode_prosody_only must not invoke decoder"
        );

        // Compare against live streaming prosody capture on the exact same audio.
        let mut live = StreamingTranscriber::from_encoder_prefix(&model, 480, &prefix);
        live.enable_prosody_capture();
        live.push(&pcm);
        let align = (SAMPLES_PER_TOK - pcm.len() % SAMPLES_PER_TOK) % SAMPLES_PER_TOK;
        let tail = align + (delay_tokens(480) + 1 + OFFLINE_BUFFER_TOKENS) * SAMPLES_PER_TOK + N_FFT / 2;
        live.push(&vec![0.0; tail]);
        let (live_frames, live_count, live_dim) = live.take_prosody_frames(expected_frames);
        assert_eq!((live_count, live_dim), (count, dim));
        for (i, (&a, &b)) in frames.iter().zip(&live_frames).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "frame {i} diverged: encode_only={a} vs live={b}"
            );
        }
    }
}
