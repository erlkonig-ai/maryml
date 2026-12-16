//! Folded realtime lane for the stt — the qwen3tts playbook applied to
//! Voxtral. Same math as the parity-first layout in `encoder.rs`/`decoder.rs`
//! (gated token-identical in f32 by `voxtral_probe --lane fold`), laid out for
//! op-count and weight traffic instead of oracle-mirroring:
//!
//! - encoder: one **wide fused matmul** `[q‖k | R(q‖k) | v]`, with
//!   rotate_half pre-applied to the qk weight ROWS — RoPE becomes
//!   `qk·cos + qkR·sin`, no narrow/cat on activations. The encoder's biases
//!   ride along as `[b_q‖0 | R(b_q)‖0 | b_v]` (RoPE applies after the bias,
//!   and rope is linear, so the rotated block carries the rotated bias);
//!   decoder: compact `[q‖k | v]` for both prefill and decode, with the same
//!   activation-side rotate_half as the ordinary attention lane. No duplicate
//!   rotated decoder weights are retained;
//! - the preceding RMSNorm **weights** live folded into the consuming matmul
//!   rows (attention norm → fused qkv; encoder MLP norm → gate‖up; encoder
//!   final norm → projector rows, tiled ×4 across the frame-stack; decoder
//!   final norm → tied lm_head rows). Decoder post-attention norm weights
//!   fold into the per-session ada scales instead (they share the same
//!   elementwise slot). Norms in the layers are weightless rsqrt chains with
//!   f32 variance (f16 overflows on activation outliers);
//! - 1/√d pre-scaled into the q rows (and q bias) — no score scaling op;
//! - gate‖up fused into one matmul;
//! - single-token decode folds the GQA groups onto the query axis
//!   (`[B,H,1,D] ≅ [B,Hkv,G,D]`) — no kv expand, no mask;
//! - causal/sliding-window masks are built **once per stack forward** (the
//!   raw lane builds one per layer) and only when `l > 1`;
//! - KV caches trim to the sliding window (`keep = window − 1`, see
//!   [`FastKv`]) — bounded memory and bounded per-frame `cat` traffic on
//!   arbitrarily long sessions, and the l==1 path provably needs no mask.
//!
//! Runs on any backend; the realtime lanes are `RealtimeTranscriber<BFusedHalf>` (fusion
//! + f16 weights, `--lane half`) and `RealtimeTranscriber<BHalf>` (raw unfused f16,
//! `--lane rawhalf` — same folded graph, loaded ZERO-COPY: every f16 leaf
//! aliases the native collection mmap straight onto the GPU, the fold transforms
//! read the pile's own pages, and the embed table stays file-backed for the
//! process life). One frozen model-collection snapshot must contain the exact
//! f32 and full derived f16 roots with identical name/shape domains; missing or
//! ambiguous roots fail before model construction. Word-exactness gate:
//! `voxtral_listen` de_short@480 ms 13/13.

use burn::prelude::*;
use burn::tensor::FloatDType;
use burn::tensor::activation::{gelu, silu, softmax};

use super::config::*;
use super::decoder::{AdaScales, time_embedding};
use super::encoder::CausalConv;
use super::layers::{Embedding, Linear, RopeTable, rotate_half};
use super::mel::VoxtralMel;
use super::pipeline::SttPipeline;
use super::tokenizer::Tekken;
use crate::nn::weight_loader::WeightLoader;

/// Which weights a 16-bit-stored root's linear projections read. One explicit
/// choice per load. A root that stores its projections as NVFP4 leaves (the
/// `nvfp4` root `mary::hear` loads) needs none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Weights {
    /// The F16 weights only: byte-identical to the path before NVFP4.
    #[default]
    F16,
    /// Also a resident NVFP4 copy of every linear projection of the decoder
    /// (the folded q/k/v, o, the fused gate/up, down) and of the audio
    /// encoder's transformer (its wide q/k/rotated/v, o, gate/up, down),
    /// quantized once at load from the F16 values those projections multiply
    /// by. One- to eight-row activations take the W4A16 GEMV
    /// ([`crate::nn::nvfp4_gemv`]): every decode step and every four-row
    /// encoder step of a stream. The decoder's prompt prefill and the
    /// encoder's 72-row finishing block keep the F16 weights, which stay
    /// resident for them. The encoder follows by measurement: at its M of four
    /// the GEMV took 45/11/21 us against the F16 route's 110/30/74 us for the
    /// QKV and gate/up, O and down shapes (sky, 2026-10-10,
    /// `cuda_nvfp4_against_f16_route_bandwidth`). Embeddings, the LM head,
    /// norms, the ada scales, the projector and the audio frontend keep their
    /// precision. Needs the `voxtral-cuda` build.
    ///
    /// Measured end to end with `hear_offline` on sky (GB10), 2026-10-10: six
    /// 16 kHz clips of 7.3 to 11.5 s in 80 ms chunks, two runs per choice
    /// alternating, the live bot resident. Compute per second of audio
    /// (unpaced) went from 0.75-0.80 (median 0.77) to 0.41-0.43 (median
    /// 0.42), and the finish, from the last sample to the finished transcript
    /// with the audio paced at real time, from 0.76-0.85 s (median 0.78) to
    /// 0.40-0.44 s (median 0.42). Every transcript was identical to the F16
    /// one. With only the decoder quantized the compute was 0.50-0.52 and the
    /// finish the same 0.40-0.45 s: the encoder's share is streaming compute,
    /// since the finishing block it runs is 72 rows and stays F16. 2.34 GB of
    /// codes and scales are resident on top of the F16 weights.
    Nvfp4,
}

impl Weights {
    /// `f16` or `nvfp4`; anything else is refused rather than silently read
    /// as the default.
    pub fn parse(value: &str) -> anyhow::Result<Self> {
        match value {
            "f16" => Ok(Self::F16),
            "nvfp4" => Ok(Self::Nvfp4),
            other => anyhow::bail!("Voxtral weights must be f16 or nvfp4, not {other:?}"),
        }
    }
}

/// Load-time choices of the folded lane.
#[derive(Clone, Default)]
pub struct LoadOptions {
    /// What a root's 16-bit-stored projections run on. A projection the root
    /// stores as an NVFP4 leaf is bound as stored, whatever this says.
    pub weights: Weights,
    /// How stored NVFP4 projections multiply prompt-height activations.
    pub lane: PromptLane,
    /// The device stored NVFP4 leaves are copied to. Without one there is no
    /// CUDA lane, and a stored projection is decoded on the host to the
    /// backend's 16-bit type.
    #[cfg(feature = "voxtral-cuda")]
    pub fp4_device: Option<cubecl::cuda::CudaDevice>,
}

impl LoadOptions {
    /// 16-bit-stored projections at 16 bits, no binder.
    pub fn f16() -> Self {
        Self::default()
    }

    /// `weights` for 16-bit-stored projections, no binder.
    pub fn with_weights(weights: Weights) -> Self {
        Self {
            weights,
            ..Self::default()
        }
    }
}

pub use crate::nvfp4::PromptLane;

#[cfg(test)]
mod weights_tests {
    use super::Weights;

    #[test]
    fn weights_option_is_explicit() {
        assert_eq!(Weights::default(), Weights::F16);
        assert_eq!(Weights::parse("f16").unwrap(), Weights::F16);
        assert_eq!(Weights::parse("nvfp4").unwrap(), Weights::Nvfp4);
        for bad in ["", "NVFP4", "fp4", "bf16", "f16 "] {
            assert!(Weights::parse(bad).is_err(), "{bad:?}");
        }
    }
}

/// A projection's resident NVFP4 copy. Without CUDA there is none to hold.
#[cfg(feature = "voxtral-cuda")]
pub(super) type Fp4 = crate::nn::nvfp4_gemv::Nvfp4;
#[cfg(not(feature = "voxtral-cuda"))]
pub(super) type Fp4 = std::convert::Infallible;

/// The NVFP4 copy of a projection weight `[1, K, N]` under [`Weights::Nvfp4`].
fn fp4<B: Backend>(w: &Tensor<B, 3>, weights: Weights, name: &str) -> Option<Fp4> {
    match weights {
        Weights::F16 => None,
        #[cfg(feature = "voxtral-cuda")]
        Weights::Nvfp4 => Some(
            super::gemv_cuda::quantize(w)
                .unwrap_or_else(|error| panic!("{name}: NVFP4 quantization failed: {error:#}")),
        ),
        #[cfg(not(feature = "voxtral-cuda"))]
        Weights::Nvfp4 => {
            let _ = w;
            panic!("{name}: NVFP4 weights need the voxtral-cuda build")
        }
    }
}

/// `x` of any height against an NVFP4 weight with no 16-bit copy.
fn fp4_prompt<B: Backend>(x: Tensor<B, 3>, q: &Fp4, lane: PromptLane, what: &str) -> Tensor<B, 3> {
    #[cfg(feature = "voxtral-cuda")]
    return super::gemv_cuda::project_nvfp4_prompt(&x, q, lane)
        .unwrap_or_else(|error| panic!("Voxtral {what} NVFP4 prompt projection failed: {error:#}"));
    #[cfg(not(feature = "voxtral-cuda"))]
    {
        let _ = (x, lane, what);
        match *q {}
    }
}

/// One linear projection of the folded lane, `x [1, t, K] -> [1, t, N]`.
///
/// A 16-bit-stored root's projection is its folded 16-bit weight, plus an
/// NVFP4 copy quantized at load under [`Weights::Nvfp4`]. A stored NVFP4
/// projection is its device copy alone on CUDA: the GEMV takes one to eight
/// rows and the prompt GEMM ([`PromptLane`]) every other height, so no 16-bit
/// copy of it exists. Without CUDA it is decoded on the host to `dense`.
pub(super) struct Projection<B: Backend> {
    /// `[1, K, N]` at 16 bits.
    dense: Option<Tensor<B, 3>>,
    /// `[N, K]` NVFP4.
    fp4: Option<Fp4>,
    lane: PromptLane,
    /// Output width N.
    n: usize,
}

impl<B: Backend> Projection<B> {
    /// A folded 16-bit weight `[1, K, N]`, quantized at load if asked.
    fn folded(dense: Tensor<B, 3>, opts: &LoadOptions, name: &str) -> Self {
        let n = dense.dims()[2];
        Self {
            fp4: fp4(&dense, opts.weights, name),
            dense: Some(dense),
            lane: opts.lane,
            n,
        }
    }

    /// The projection the loader's root stores under `name` as an NVFP4 leaf
    /// `[N, K]`, or `None` when it stores none: the type is the query.
    fn stored(
        loader: &WeightLoader,
        name: &str,
        opts: &LoadOptions,
        device: &B::Device,
    ) -> Option<Self> {
        let leaf = loader
            .leaf(name)
            .filter(|leaf| leaf.elem() == crate::leaf::Elem::Nvfp4)?;
        let &[n, k] = leaf.dims() else {
            panic!("{name}: a stored NVFP4 projection is rank 2, not {:?}", leaf.dims())
        };
        let (n, k) = (n as usize, k as usize);
        #[cfg(feature = "voxtral-cuda")]
        if let Some(device) = &opts.fp4_device {
            let q = Fp4::upload(
                leaf.payload(),
                [n as u64, k as u64],
                burn::tensor::DType::F16,
                device,
            )
            .unwrap_or_else(|error| panic!("{name}: upload stored NVFP4 projection: {error:#}"));
            return Some(Self {
                dense: None,
                fp4: Some(q),
                lane: opts.lane,
                n,
            });
        }
        // No CUDA lane: decode the stored codes on the host (`Leaf::to_f32`).
        let w: Tensor<B, 2> = loader.load_tensor(name, device);
        Some(Self {
            dense: Some(w.transpose().reshape([1, k, n])),
            fp4: None,
            lane: opts.lane,
            n,
        })
    }

    fn forward(&self, x: Tensor<B, 3>, what: &str) -> Tensor<B, 3> {
        project(x, self.dense.as_ref(), self.fp4.as_ref(), self.lane, what)
    }
}

/// `x [1, t, K]` through the NVFP4 GEMV if there is a four-bit weight and it
/// takes `x`, else the 16-bit weight (its GEMV, then matmul), else the NVFP4
/// prompt GEMM.
fn project<B: Backend>(
    x: Tensor<B, 3>,
    dense: Option<&Tensor<B, 3>>,
    fp4: Option<&Fp4>,
    lane: PromptLane,
    what: &str,
) -> Tensor<B, 3> {
    #[cfg(feature = "voxtral-cuda")]
    if let Some(y) = fp4.and_then(|q| super::gemv_cuda::try_project_nvfp4(&x, q)) {
        return y;
    }
    if let Some(w) = dense {
        #[cfg(feature = "voxtral-cuda")]
        if let Some(y) = super::gemv_cuda::try_project(&x, w)
            .unwrap_or_else(|error| panic!("Voxtral {what} GEMV launch failed: {error:?}"))
        {
            return y;
        }
        return x.matmul(w.clone());
    }
    fp4_prompt(
        x,
        fp4.expect("a projection holds a 16-bit or an NVFP4 weight"),
        lane,
        what,
    )
}

/// The O/down routing over a [`Linear`]'s 16-bit weight and an optional NVFP4
/// copy: [`project`], then the bias. Kept for the routing controls.
#[cfg(test)]
pub(super) fn output_projection<B: Backend>(
    linear: &Linear<B>,
    fp4: &Option<Fp4>,
    x: Tensor<B, 3>,
) -> Tensor<B, 3> {
    let y = project(x, Some(&linear.weight_t), fp4.as_ref(), PromptLane::default(), "O/down");
    match &linear.bias {
        Some(bias) => y + bias.clone(),
        None => y,
    }
}

/// Weightless RMS normalization: `x · rsqrt(mean(x²)+eps)`; the variance
/// chain runs in f32 and casts back.
pub(super) fn rms<B: Backend>(x: Tensor<B, 3>, eps: f64) -> Tensor<B, 3> {
    #[cfg(feature = "voxtral-cuda")]
    if let Some(normalized) = super::norm_cuda::try_rms(&x, eps) {
        return normalized;
    }
    let dt = x.dtype();
    let x32 = x.cast(FloatDType::F32);
    let var = x32.clone().powf_scalar(2.0).mean_dim(2);
    x32.mul(var.add_scalar(eps).sqrt().recip()).cast(dt)
}

/// Pre-transposed matmul weight `[1, in, out]` with an optional per-input
/// scale folded into the rows (absorbing the preceding RMSNorm's weight).
fn linear_t<B: Backend>(
    loader: &WeightLoader,
    name: &str,
    fold_in: Option<Tensor<B, 1>>,
    device: &B::Device,
) -> Tensor<B, 3> {
    let w: Tensor<B, 2> = loader.load_tensor(&format!("{name}.weight"), device); // [out, in]
    let [o, i] = w.dims();
    let wt = w.transpose();
    let wt = match fold_in {
        Some(s) => wt.mul(s.reshape([i, 1])),
        None => wt,
    };
    wt.reshape([1, i, o])
}

/// Sliding-window KV cache with absolute-position bookkeeping. Stores at most
/// `window − 1` trailing keys: (a) every dropped key satisfies
/// `q − j ≥ window` for all FUTURE queries (safe to drop), and (b) after an
/// l==1 update `lk ≤ window`, so the single-query decode path needs no mask.
/// For l>1 updates the (per-forward) mask handles both in-block causality and
/// any key that outlived the window between trims.
pub struct FastKv<B: Backend> {
    k: Option<Tensor<B, 4>>,
    v: Option<Tensor<B, 4>>,
    /// Absolute positions processed so far (≥ stored length once trimming).
    pub pos: usize,
    keep: usize,
}

impl<B: Backend> Clone for FastKv<B> {
    fn clone(&self) -> Self {
        Self { k: self.k.clone(), v: self.v.clone(), pos: self.pos, keep: self.keep }
    }
}

impl<B: Backend> FastKv<B> {
    pub fn new(window: usize) -> Self {
        Self {
            k: None,
            v: None,
            pos: 0,
            keep: window - 1,
        }
    }

    fn stored(&self) -> usize {
        self.k.as_ref().map_or(0, |k| k.dims()[2])
    }

    /// Key count the next `update` of `l` positions will attend over.
    pub fn next_lk(&self, l: usize) -> usize {
        self.stored() + l
    }

    #[cfg(test)]
    pub(crate) fn prefix_test_sample(&self) -> (usize, usize, Vec<f32>, Vec<f32>) {
        let sample = |t: &Option<Tensor<B, 4>>| t.as_ref().map_or_else(Vec::new, |t| {
            let [_, _, len, width] = t.dims();
            t.clone().narrow(1, 0, 1).narrow(2, len - 1, 1)
                .narrow(3, 0, width.min(8)).into_data().iter::<f32>().collect()
        });
        (self.pos, self.stored(), sample(&self.k), sample(&self.v))
    }

    pub fn update(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let l = k.dims()[2];
        let (fk, fv) = match (self.k.take(), self.v.take()) {
            (Some(pk), Some(pv)) => (Tensor::cat(vec![pk, k], 2), Tensor::cat(vec![pv, v], 2)),
            _ => (k, v),
        };
        self.pos += l;
        let lk = fk.dims()[2];
        if lk > self.keep {
            self.k = Some(fk.clone().narrow(2, lk - self.keep, self.keep));
            self.v = Some(fv.clone().narrow(2, lk - self.keep, self.keep));
        } else {
            self.k = Some(fk.clone());
            self.v = Some(fv.clone());
        }
        (fk, fv)
    }
}

/// Per-layer sliding-window caches for one stack.
pub struct FastCaches<B: Backend>(pub Vec<FastKv<B>>);

impl<B: Backend> Clone for FastCaches<B> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

#[cfg(all(test, feature = "voxtral-cuda"))]
mod prefix_cache_tests {
    use super::*;
    use crate::nn::backend::hear::RawHalf;
    use burn::tensor::TensorData;
    use half::f16;

    fn read(t: Tensor<RawHalf, 4>) -> Vec<f16> {
        t.into_data().to_vec::<f16>().unwrap()
    }

    #[test]
    #[ignore = "one actual encoder-cache geometry; managed-handle alias/append control, no model"]
    fn cuda_prefix_cache_branches_append_without_mutating_seed() {
        let device = Default::default();
        let values: Vec<f16> = (0..ENC_HEADS * 124 * ENC_HEAD_DIM)
            .map(|i| f16::from_f32((i % 17) as f32 / 16.0)).collect();
        let original = Tensor::<RawHalf, 4>::from_data(
            TensorData::new(values.clone(), [1, ENC_HEADS, 124, ENC_HEAD_DIM]), &device);
        let mut seed = FastKv::new(ENC_WINDOW);
        let _ = seed.update(original.clone(), original.clone());
        let mut a = seed.clone();
        let b = seed.clone();
        let delta = Tensor::<RawHalf, 4>::full([1, ENC_HEADS, 4, ENC_HEAD_DIM], 2.0, &device);
        let (ak, av) = a.update(delta.clone(), delta);
        assert_eq!((a.pos, a.stored(), b.pos, b.stored(), seed.pos, seed.stored()),
            (128,128,124,124,124,124));
        assert_eq!(read(ak.clone().narrow(2,0,124)), values);
        assert_eq!(read(av.clone().narrow(2,124,4)), vec![f16::from_f32(2.0); ENC_HEADS*4*ENC_HEAD_DIM]);
        // A consumer may mutate its fresh append result; seed and other branch
        // must retain their old tensor contents, not just unchanged positions.
        let _ = read(ak.mul_scalar(-3.0));
        assert_eq!(read(b.k.as_ref().unwrap().clone()), values);
        assert_eq!(read(seed.v.as_ref().unwrap().clone()), values);
        let mut b = b;
        let delta = Tensor::<RawHalf, 4>::full([1, ENC_HEADS, 4, ENC_HEAD_DIM], -1.0, &device);
        let (bk, _) = b.update(delta.clone(), delta);
        assert_eq!(read(bk.narrow(2,124,4)), vec![f16::from_f32(-1.0); ENC_HEADS*4*ENC_HEAD_DIM]);
        assert_eq!(read(a.v.as_ref().unwrap().clone().narrow(2,124,4)),
            vec![f16::from_f32(2.0); ENC_HEADS*4*ENC_HEAD_DIM]);
        assert_eq!(read(seed.k.as_ref().unwrap().clone()), values);
        assert_eq!(read(original), values);
    }
}

/// Block-causal + sliding-window mask over ABSOLUTE positions: query `i` sits
/// at `pos + i`, key `j` at `(pos + l) − lk + j`. `None` when a single query
/// attends only its (window-trimmed) past — no mask needed.
fn build_mask<B: Backend>(
    l: usize,
    lk: usize,
    pos: usize,
    window: usize,
    device: &B::Device,
) -> Option<Tensor<B, 2, Bool>> {
    if l == 1 {
        return None;
    }
    let first_key = (pos + l) as isize - lk as isize;
    let mut blocked = vec![false; l * lk];
    for i in 0..l {
        let q = (pos + i) as isize;
        for j in 0..lk {
            let ja = first_key + j as isize;
            blocked[i * lk + j] = ja > q || q - ja >= window as isize;
        }
    }
    Some(Tensor::<B, 2, Bool>::from_data(
        burn::tensor::TensorData::new(blocked, [l, lk]),
        device,
    ))
}

#[cfg(test)]
mod tail_block_cache_tests {
    use super::*;
    use burn::tensor::TensorData;
    type Cpu = burn_ndarray::NdArray<f32>;

    #[test]
    fn tail_block_mask_and_cache_keep_the_full_750_window_before_trimming() {
        let device = Default::default();
        // Actual window/block lengths, two heads and two sentinel channels:
        // time slicing must retain each head's stride, not flat-truncate storage.
        let kv = |start: usize, len: usize| {
            let values: Vec<f32> = (0..2).flat_map(|head| (start..start+len)
                .flat_map(move |time| (0..2).map(move |channel|
                    (head * 10000 + time * 2 + channel) as f32))).collect();
            Tensor::<Cpu,4>::from_data(TensorData::new(values,[1,2,len,2]),&device)
        };
        let read = |t: Tensor<Cpu,4>| t.into_data().iter::<f32>().collect::<Vec<_>>();
        for pos in [748,750,1000] {
            let mut seed = FastKv::new(ENC_WINDOW);
            let initial = kv(0,pos);
            let _ = seed.update(initial.clone(), initial.clone().neg());
            let seed_before = read(seed.k.as_ref().unwrap().clone());
            let mut block = seed.clone();
            let mut sequential = seed.clone();
            let stored = seed.stored();
            let first_key = pos - stored;
            let lk = block.next_lk(72);
            let mask = build_mask::<Cpu>(72,lk,pos,ENC_WINDOW,&device).unwrap()
                .into_data().iter::<bool>().collect::<Vec<_>>();
            let added = kv(pos,72);
            let (full_k,full_v) = block.update(added.clone(),added.neg());
            assert_eq!(full_k.dims(),[1,2,stored+72,2], "attention receives untrimmed old+new");
            assert_eq!(read(full_k),read(kv(first_key,stored+72)));
            assert_eq!(read(full_v),read(kv(first_key,stored+72).neg()));
            for step in 0..18 {
                let q0 = pos + step*4;
                let step_lk = sequential.next_lk(4);
                let step_first = q0 - sequential.stored();
                let step_mask = build_mask::<Cpu>(4,step_lk,q0,ENC_WINDOW,&device).unwrap()
                    .into_data().iter::<bool>().collect::<Vec<_>>();
                let rows = kv(q0,4);
                let _ = sequential.update(rows.clone(),rows.neg());
                for row in 0..4 {
                    let query = q0+row;
                    let whole_allowed: Vec<_> = (0..lk)
                        .filter(|&j| !mask[(step*4+row)*lk+j]).map(|j|first_key+j).collect();
                    let step_allowed: Vec<_> = (0..step_lk)
                        .filter(|&j| !step_mask[row*step_lk+j]).map(|j|step_first+j).collect();
                    let expected: Vec<_> = ((query+1).saturating_sub(ENC_WINDOW)..=query).collect();
                    assert_eq!(whole_allowed,expected, "wrong causal/window visibility at {query}");
                    assert_eq!(whole_allowed,step_allowed);
                }
            }
            assert_eq!((block.pos,block.stored()),(pos+72,749));
            assert_eq!((sequential.pos,sequential.stored()),(pos+72,749));
            assert_eq!(read(block.k.as_ref().unwrap().clone()),read(kv(pos+72-749,749)));
            assert_eq!(read(block.k.as_ref().unwrap().clone()),read(sequential.k.as_ref().unwrap().clone()));
            assert_eq!(read(block.v.as_ref().unwrap().clone()),read(sequential.v.as_ref().unwrap().clone()));
            assert_eq!(read(seed.k.as_ref().unwrap().clone()),seed_before);
            assert_eq!(read(initial),read(kv(0,pos)));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QkvLayout {
    RotatedWeights,
    Compact,
}

/// One folded QKV representation per stack, 1/√d in the q rows, GQA
/// group-fold on single-token steps. Encoder retains its pre-rotated rows;
/// decoder rotates activations after the compact projection's F16 store.
struct FastAttention<B: Backend> {
    qkv: Projection<B>,             // [1, hidden, layout-dependent width]
    qkv_bias: Option<Tensor<B, 3>>, // [1, 1, same]
    layout: QkvLayout,
    o: Projection<B>,
    o_bias: Option<Tensor<B, 3>>, // [1, 1, hidden]
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

/// Name under which an `nvfp4` root stores a stack's fused, folded QKV
/// projection `[N, K]`: the q/k/v weights with the attention norm folded into
/// their columns, 1/√d into the q rows and, for the encoder, the
/// rotate_half rows, exactly as [`FastAttention::load`] folds a 16-bit root.
pub(crate) fn fused_qkv_name(prefix: &str) -> String {
    format!("{prefix}.fused_qkv.weight")
}

/// Name of a stack's fused gate‖up projection `[2I, K]` in an `nvfp4` root,
/// with the MLP norm folded into its columns where the stack has one.
pub(crate) fn fused_gate_up_name(prefix: &str) -> String {
    format!("{prefix}.fused_gate_up.weight")
}

impl<B: Backend> FastAttention<B> {
    #[allow(clippy::too_many_arguments)]
    fn load(
        loader: &WeightLoader,
        prefix: &str,
        (h, hkv, d): (usize, usize, usize),
        qvo_bias: bool,
        layout: QkvLayout,
        fold_in: Tensor<B, 1>,
        opts: &LoadOptions,
        device: &B::Device,
    ) -> Self {
        let half = d / 2;
        let n_out = match layout {
            QkvLayout::RotatedWeights => (2 * (h + hkv) + hkv) * d,
            QkvLayout::Compact => (h + 2 * hkv) * d,
        };
        let w2 = |n: &str| -> Tensor<B, 2> {
            loader.load_tensor(&format!("{prefix}.{n}.weight"), device)
        };
        let scale = (d as f64).powf(-0.5);

        let qkv = Projection::stored(loader, &fused_qkv_name(prefix), opts, device).unwrap_or_else(|| {
            // rotate_half on OUTPUT rows: per head, rows [d] → [-rows[half..] ‖ rows[..half]]
            let q = w2("q_proj").mul_scalar(scale); // 1/√d folded into the q rows
            let qk: Tensor<B, 2> = Tensor::cat(vec![q, w2("k_proj")], 0); // [(h+hkv)d, in]
            let hidden = qk.dims()[1];
            let fused = match layout {
                QkvLayout::RotatedWeights => {
                    let qk3 = qk.clone().reshape([h + hkv, d, hidden]);
                    let qk_rot = Tensor::cat(
                        vec![qk3.clone().narrow(1, half, half).neg(), qk3.narrow(1, 0, half)],
                        1,
                    ).reshape([(h + hkv) * d, hidden]);
                    Tensor::cat(vec![qk, qk_rot, w2("v_proj")], 0)
                }
                QkvLayout::Compact => Tensor::cat(vec![qk, w2("v_proj")], 0),
            };
            let qkv_t = fused
                .transpose()
                .mul(fold_in.reshape([hidden, 1]))
                .reshape([1, hidden, n_out]);
            Projection::folded(qkv_t, opts, &format!("{prefix} qkv"))
        });
        assert_eq!(qkv.n, n_out, "{prefix}: QKV width");

        // RoPE applies AFTER the bias (encoder), and rope is linear — the
        // rotated block carries the rotated bias. k_proj never has a bias.
        let qkv_bias = qvo_bias.then(|| {
            let b1 = |n: &str| -> Tensor<B, 1> {
                loader.load_tensor(&format!("{prefix}.{n}.bias"), device)
            };
            let bq = b1("q_proj").mul_scalar(scale);
            let bqk: Tensor<B, 1> = Tensor::cat(vec![bq, Tensor::zeros([hkv * d], device)], 0);
            let fused = match layout {
                QkvLayout::RotatedWeights => {
                    let b2 = bqk.clone().reshape([h + hkv, d]);
                    let b_rot = Tensor::cat(
                        vec![b2.clone().narrow(1, half, half).neg(), b2.narrow(1, 0, half)],
                        1,
                    ).reshape([(h + hkv) * d]);
                    Tensor::cat(vec![bqk, b_rot, b1("v_proj")], 0)
                }
                QkvLayout::Compact => Tensor::cat(vec![bqk, b1("v_proj")], 0),
            };
            fused.reshape([1, 1, n_out])
        });

        let o_name = format!("{prefix}.o_proj");
        let o = Projection::stored(loader, &format!("{o_name}.weight"), opts, device)
            .unwrap_or_else(|| {
                let w: Tensor<B, 2> = loader.load_tensor(&format!("{o_name}.weight"), device);
                let [o, i] = w.dims();
                Projection::folded(w.transpose().reshape([1, i, o]), opts, &o_name)
            });
        let o_bias = qvo_bias.then(|| {
            let b: Tensor<B, 1> = loader.load_tensor(&format!("{o_name}.bias"), device);
            b.reshape([1, 1, o.n])
        });
        Self {
            qkv,
            qkv_bias,
            layout,
            o,
            o_bias,
            heads: h,
            kv_heads: hkv,
            head_dim: d,
        }
    }

    fn output(&self, out: Tensor<B, 3>) -> Tensor<B, 3> {
        let y = self.o.forward(out, "O");
        match &self.o_bias {
            Some(bias) => y + bias.clone(),
            None => y,
        }
    }

    /// `x`: pre-normed (weightless) `[B, L, hidden]`; `cos`/`sin` are the
    /// stack's position slices; `mask` is the stack's per-forward mask
    /// (`None` exactly when `l == 1`).
    fn forward(
        &self,
        x: Tensor<B, 3>,
        cos: &Tensor<B, 4>,
        sin: &Tensor<B, 4>,
        mask: Option<&Tensor<B, 2, Bool>>,
        cache: &mut FastKv<B>,
    ) -> Tensor<B, 3> {
        let [b, l, _] = x.dims();
        let (h, hkv, d) = (self.heads, self.kv_heads, self.head_dim);
        let hh = h + hkv;

        // An NVFP4 weight takes one to eight rows in its GEMV. Otherwise
        // exact decoder M1 and existing encoder M4 geometry/layout can take
        // the F16 GEMV of a 16-bit weight; prefill takes its matmul, or the
        // NVFP4 prompt GEMM when the projection is stored four-bit.
        let mut qkv = self.qkv.forward(x, "QKV");
        if let Some(bias) = &self.qkv_bias {
            qkv = qkv + bias.clone();
        }
        // [B,L,heads·D] → [B,heads,L,D]; for L=1 the reshape alone is exact.
        let heads = |t: Tensor<B, 3>, n: usize| -> Tensor<B, 4> {
            if l == 1 {
                t.reshape([b, n, 1, d])
            } else {
                t.reshape([b, l, n, d]).swap_dims(1, 2)
            }
        };
        let qk = heads(qkv.clone().narrow(2, 0, hh * d), hh);
        let (qkr, v_start) = match self.layout {
            QkvLayout::RotatedWeights => (heads(qkv.clone().narrow(2, hh * d, hh * d), hh), 2 * hh * d),
            QkvLayout::Compact => (rotate_half(qk.clone()), hh * d),
        };
        let v = heads(qkv.narrow(2, v_start, hkv * d), hkv);

        let roped = qk.mul(cos.clone()) + qkr.mul(sin.clone());
        let q = roped.clone().narrow(1, 0, h);
        let k = roped.narrow(1, h, hkv);

        let (k, v) = cache.update(k, v);
        let lk = k.dims()[2];
        let groups = h / hkv;

        if l == 1 {
            // Trimmed cache guarantees lk ≤ window: single query, no mask.
            // GQA folds groups onto the query axis; MHA (groups=1) passes through.
            debug_assert!(mask.is_none());
            let q = q.reshape([b, hkv, groups, d]);
            let scores = q.matmul(k.swap_dims(2, 3)); // 1/√d pre-folded
            let probs = softmax(scores, 3);
            let out = probs.matmul(v).reshape([b, 1, h * d]);
            return self.output(out);
        }

        let expand = |t: Tensor<B, 4>| {
            if groups == 1 {
                t
            } else {
                t.reshape([b, hkv, 1, lk, d])
                    .expand([b, hkv, groups, lk, d])
                    .reshape([b, h, lk, d])
            }
        };
        let k = expand(k);
        let v = expand(v);

        let scores = q.matmul(k.swap_dims(2, 3)); // [B,H,L,Lk], 1/√d pre-folded
        let scores = match mask {
            Some(m) => scores.mask_fill(
                m.clone().reshape([1, 1, l, lk]).expand([b, h, l, lk]),
                f32::MIN,
            ),
            None => scores,
        };
        let probs = softmax(scores, 3);
        let out = probs.matmul(v).swap_dims(1, 2).reshape([b, l, h * d]);
        self.output(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_rope_intervened(
        &self,
        x: Tensor<B, 3>,
        cos: &Tensor<B, 4>,
        sin: &Tensor<B, 4>,
        mask: Option<&Tensor<B, 2, Bool>>,
        cache: &mut FastKv<B>,
        spec: &RopeFlipSpec,
        decomp_tail: Option<(usize, usize)>,
    ) -> (Tensor<B, 3>, Option<AttnDecompCapture>) {
        let [b, l, _] = x.dims();
        let (h, hkv, d) = (self.heads, self.kv_heads, self.head_dim);
        let hh = h + hkv;
        assert!(b == 1 && h == hkv && l > 1 && cache.pos == 0, "single-shot MHA encoder only");
        let dev = x.device();

        let mut qkv = self.qkv.forward(x, "QKV");
        if let Some(bias) = &self.qkv_bias {
            qkv = qkv + bias.clone();
        }
        let heads = |t: Tensor<B, 3>, n: usize| t.reshape([b, l, n, d]).swap_dims(1, 2);
        let qk = heads(qkv.clone().narrow(2, 0, hh * d), hh);
        let (qkr, v_start) = match self.layout {
            QkvLayout::RotatedWeights => (heads(qkv.clone().narrow(2, hh * d, hh * d), hh), 2 * hh * d),
            QkvLayout::Compact => (rotate_half(qk.clone()), hh * d),
        };
        let v = heads(qkv.narrow(2, v_start, hkv * d), hkv);

        let roped0 = qk.clone().mul(cos.clone()) + qkr.clone().mul(sin.clone());
        let q0 = roped0.clone().narrow(1, 0, h);
        let k0 = roped0.narrow(1, h, hkv);

        let apply_mask = |scores: Tensor<B, 4>| match mask {
            Some(m) => scores.mask_fill(
                m.clone().reshape([1, 1, l, l]).expand([b, h, l, l]),
                f32::MIN,
            ),
            None => scores,
        };

        let scores0_raw = q0.clone().matmul(k0.clone().swap_dims(2, 3));
        let probs0 = softmax(apply_mask(scores0_raw.clone()), 3);

        let (scores1_raw, g_vec): (Tensor<B, 4>, Vec<f32>) = match spec {
            RopeFlipSpec::None => (scores0_raw, vec![0.0; l]),
            RopeFlipSpec::FlipTailPos { pair, flip_from, .. } => {
                let half = d / 2;
                let mut s = vec![1.0f32; l * d];
                for p in (*flip_from)..l {
                    s[p * d + *pair] = -1.0;
                    s[p * d + half + *pair] = -1.0;
                }
                let sign_t = Tensor::<B, 1>::from_floats(s.as_slice(), &dev).reshape([1, 1, l, d]);
                let roped1 = qk.mul(cos.clone().mul(sign_t.clone()))
                    + qkr.mul(sin.clone().mul(sign_t));
                let q1 = roped1.clone().narrow(1, 0, h);
                let k1 = roped1.narrow(1, h, hkv);
                let g: Vec<f32> = (0..l).map(|p| if p < *flip_from { 1.0 } else { 0.0 }).collect();
                (q1.matmul(k1.swap_dims(2, 3)), g)
            }
            RopeFlipSpec::FlipPrefixKeysForTail { pair, join_padded, key_mask, .. } => {
                assert_eq!(key_mask.len(), l, "key_mask length must match sequence length");
                let half = d / 2;
                let mut ks = vec![1.0f32; l * d];
                let mut g = vec![0.0f32; l];
                for p in 0..l {
                    if key_mask[p] {
                        ks[p * d + *pair] = -1.0;
                        ks[p * d + half + *pair] = -1.0;
                        g[p] = 1.0;
                    }
                }
                let k_sign_t = Tensor::<B, 1>::from_floats(ks.as_slice(), &dev).reshape([1, 1, l, d]);
                let k_flip = k0.clone().mul(k_sign_t);
                let scores_flip_raw = q0.matmul(k_flip.swap_dims(2, 3));
                let combined = if *join_padded == 0 {
                    scores_flip_raw
                } else if *join_padded >= l {
                    scores0_raw
                } else {
                    Tensor::cat(
                        vec![
                            scores0_raw.narrow(2, 0, *join_padded),
                            scores_flip_raw.narrow(2, *join_padded, l - *join_padded),
                        ],
                        2,
                    )
                };
                (combined, g)
            }
        };

        let (_, v) = cache.update(k0, v);
        let probs1 = softmax(apply_mask(scores1_raw), 3);

        let has_g = g_vec.iter().any(|&x| x > 0.5);
        let decomp = if let (Some((tail_start, tail_len)), true) = (decomp_tail, has_g) {
            let p0_sub = probs0.narrow(2, tail_start, tail_len);
            let p1_sub = probs1.clone().narrow(2, tail_start, tail_len);
            let u_vec: Vec<f32> = g_vec.iter().map(|&x| 1.0 - x).collect();
            let g_t = Tensor::<B, 1>::from_floats(g_vec.as_slice(), &dev).reshape([1, 1, 1, l]);
            let u_t = Tensor::<B, 1>::from_floats(u_vec.as_slice(), &dev).reshape([1, 1, 1, l]);

            let p0_g = p0_sub.clone().mul(g_t.clone());
            let p1_g = p1_sub.clone().mul(g_t);
            let p0_u = p0_sub.clone().mul(u_t.clone());
            let p1_u = p1_sub.clone().mul(u_t);

            let to_vec = |t: Tensor<B, 4>| t.into_data().convert::<f32>().to_vec::<f32>().unwrap();
            Some(AttnDecompCapture {
                n_heads: h,
                head_dim: d,
                tail_start,
                tail_len,
                p0: to_vec(p0_g.clone().sum_dim(3)),
                p1: to_vec(p1_g.clone().sum_dim(3)),
                q0: to_vec(p0_u.clone().sum_dim(3)),
                q1: to_vec(p1_u.clone().sum_dim(3)),
                u0_num: to_vec(p0_g.matmul(v.clone())),
                u1_num: to_vec(p1_g.matmul(v.clone())),
                v0_num: to_vec(p0_u.matmul(v.clone())),
                v1_num: to_vec(p1_u.matmul(v.clone())),
                out0_gpu: to_vec(p0_sub.matmul(v.clone())),
                out1_gpu: to_vec(p1_sub.matmul(v.clone())),
            })
        } else {
            None
        };

        let out = probs1.matmul(v).swap_dims(1, 2).reshape([b, l, h * d]);
        (self.output(out), decomp)
    }
}

/// Causal RoPE pair sign-flip intervention specification for encoder probing (82065a08).
#[derive(Clone, Debug)]
pub enum RopeFlipSpec {
    None,
    /// Astra 25663b5e: negate cos & sin at (pair, pair + head_dim/2) for all pos >= flip_from.
    FlipTailPos {
        layer_1based: usize,
        pair: usize,
        flip_from: usize,
    },
    /// Sol e7c95313: for query pos >= join_padded only, negate K coordinates (pair, pair + head_dim/2)
    /// on keys where `key_mask[k]` is true, leaving prefix queries < join_padded unchanged.
    FlipPrefixKeysForTail {
        layer_1based: usize,
        pair: usize,
        join_padded: usize,
        key_mask: Vec<bool>,
    },
}

/// Pre-output-projection attention decomposition tensors captured at the intervened layer (Astra 7caf8d5b).
#[derive(Clone, Debug)]
pub struct AttnDecompCapture {
    pub n_heads: usize,
    pub head_dim: usize,
    pub tail_start: usize,
    pub tail_len: usize,
    pub p0: Vec<f32>,
    pub p1: Vec<f32>,
    pub q0: Vec<f32>,
    pub q1: Vec<f32>,
    pub u0_num: Vec<f32>,
    pub u1_num: Vec<f32>,
    pub v0_num: Vec<f32>,
    pub v1_num: Vec<f32>,
    pub out0_gpu: Vec<f32>,
    pub out1_gpu: Vec<f32>,
}

/// SwiGLU MLP with fused gate‖up; `down` optionally biased (encoder).
struct FastMlp<B: Backend> {
    gate_up: Projection<B>, // [1, hidden, 2·inter]
    down: Projection<B>,
    down_bias: Option<Tensor<B, 3>>,
    inter: usize,
}

impl<B: Backend> FastMlp<B> {
    fn load(
        loader: &WeightLoader,
        prefix: &str,
        down_bias: bool,
        fold_in: Option<Tensor<B, 1>>,
        opts: &LoadOptions,
        device: &B::Device,
    ) -> Self {
        let gate_up = Projection::stored(loader, &fused_gate_up_name(prefix), opts, device)
            .unwrap_or_else(|| {
                let gate: Tensor<B, 2> =
                    loader.load_tensor(&format!("{prefix}.gate_proj.weight"), device);
                let up: Tensor<B, 2> =
                    loader.load_tensor(&format!("{prefix}.up_proj.weight"), device);
                let gu = Tensor::cat(vec![gate, up], 0); // [2I, hidden]
                let [o2, hidden] = gu.dims();
                let gut = gu.transpose();
                let gut = match fold_in {
                    Some(s) => gut.mul(s.reshape([hidden, 1])),
                    None => gut,
                };
                Projection::folded(gut.reshape([1, hidden, o2]), opts, &format!("{prefix} gate/up"))
            });
        let down_name = format!("{prefix}.down_proj");
        let down = Projection::stored(loader, &format!("{down_name}.weight"), opts, device)
            .unwrap_or_else(|| {
                let w: Tensor<B, 2> = loader.load_tensor(&format!("{down_name}.weight"), device);
                let [o, i] = w.dims();
                Projection::folded(w.transpose().reshape([1, i, o]), opts, &down_name)
            });
        let down_bias = down_bias.then(|| {
            let b: Tensor<B, 1> = loader.load_tensor(&format!("{down_name}.bias"), device);
            b.reshape([1, 1, down.n])
        });
        Self {
            inter: gate_up.n / 2,
            gate_up,
            down,
            down_bias,
        }
    }

    fn forward(&self, h: Tensor<B, 3>) -> Tensor<B, 3> {
        let gu = self.gate_up.forward(h, "gate/up");
        #[cfg(feature = "voxtral-cuda")]
        let activated = super::swiglu_cuda::swiglu(gu, self.inter);
        #[cfg(not(feature = "voxtral-cuda"))]
        let activated = silu(gu.clone().narrow(2, 0, self.inter))
            .mul(gu.narrow(2, self.inter, self.inter));
        let y = self.down.forward(activated, "down");
        match &self.down_bias {
            Some(bias) => y + bias.clone(),
            None => y,
        }
    }
}

// ── encoder ────────────────────────────────────────────────────────────────

pub struct FastEncoder<B: Backend> {
    conv1: CausalConv<B>,
    conv2: CausalConv<B>,
    layers: Vec<(FastAttention<B>, FastMlp<B>)>,
    rope: RopeTable<B>,
    /// Projector `linear_1` with the encoder's final-norm weight (tiled ×4
    /// across the frame-stack) folded into the rows.
    proj1_t: Tensor<B, 3>,
    proj2: Linear<B>,
}

impl<B: Backend> FastEncoder<B> {
    pub fn load(
        loader: &WeightLoader,
        max_positions: usize,
        opts: &LoadOptions,
        device: &B::Device,
    ) -> Self {
        let geo = (ENC_HEADS, ENC_HEADS, ENC_HEAD_DIM);
        let w1 = |n: &str| -> Tensor<B, 1> { loader.load_tensor(n, device) };
        let layers = (0..ENC_LAYERS)
            .map(|i| {
                let p = format!("audio_tower.layers.{i}");
                (
                    FastAttention::load(
                        loader,
                        &format!("{p}.self_attn"),
                        geo,
                        true,
                        QkvLayout::RotatedWeights,
                        w1(&format!("{p}.self_attn_layer_norm.weight")),
                        opts,
                        device,
                    ),
                    FastMlp::load(
                        loader,
                        &format!("{p}.mlp"),
                        true,
                        Some(w1(&format!("{p}.final_layer_norm.weight"))),
                        opts,
                        device,
                    ),
                )
            })
            .collect();
        // final norm weight, tiled ×4 to match the projector's stacked input
        let norm = w1("audio_tower.norm.weight");
        let tiled: Tensor<B, 1> = Tensor::cat(vec![norm; DOWNSAMPLE], 0);
        Self {
            conv1: CausalConv::load(loader, "audio_tower.embedder.conv1", 1, device),
            conv2: CausalConv::load(loader, "audio_tower.embedder.conv2", 2, device),
            layers,
            rope: RopeTable::new(ROPE_THETA, ENC_HEAD_DIM, max_positions, device),
            proj1_t: linear_t(
                loader,
                "multi_modal_projector.linear_1",
                Some(tiled),
                device,
            ),
            proj2: Linear::load(loader, "multi_modal_projector.linear_2", false, device),
        }
    }

    pub fn new_caches(&self) -> FastCaches<B> {
        FastCaches((0..ENC_LAYERS).map(|_| FastKv::new(ENC_WINDOW)).collect())
    }

    /// mel `[1, 128, T_mel]` → conv-stem embeds `[1, T_mel/2, 1280]` (op-for-op
    /// the raw stem — the convs aren't where the frame budget goes).
    pub fn stem(&self, mel: Tensor<B, 3>) -> Tensor<B, 3> {
        let x = gelu(self.conv1.forward(mel));
        let x = gelu(self.conv2.forward(x));
        x.swap_dims(1, 2)
    }

    /// Encoder transformer over the next `l` stem positions. Returns the
    /// final-RMS'd (weightless — weight lives in the projector rows) hidden.
    pub fn forward(&self, embeds: Tensor<B, 3>, caches: &mut FastCaches<B>) -> Tensor<B, 3> {
        let l = embeds.dims()[1];
        let pos = caches.0[0].pos;
        let (cos, sin) = self.rope.slices(pos, l);
        let mask = build_mask::<B>(l, caches.0[0].next_lk(l), pos, ENC_WINDOW, &embeds.device());
        let mut x = embeds;
        for ((attn, mlp), cache) in self.layers.iter().zip(caches.0.iter_mut()) {
            let att = attn.forward(rms(x.clone(), EPS), &cos, &sin, mask.as_ref(), cache);
            let x1 = x + att;
            let m = mlp.forward(rms(x1.clone(), EPS));
            x = x1 + m;
        }
        rms(x, EPS)
    }

    /// Like [`Self::forward`], also returning weightless-RMS'd post-layer
    /// hidden tensors after each 1-based layer index in `tap_layers` (e.g.
    /// `&[4, 8, 16, 24]`). Leaves `forward` untouched for zero-overhead streaming.
    pub fn forward_tapped(
        &self,
        embeds: Tensor<B, 3>,
        caches: &mut FastCaches<B>,
        tap_layers: &[usize],
    ) -> (Tensor<B, 3>, Vec<(usize, Tensor<B, 3>)>) {
        let l = embeds.dims()[1];
        let pos = caches.0[0].pos;
        let (cos, sin) = self.rope.slices(pos, l);
        let mask = build_mask::<B>(l, caches.0[0].next_lk(l), pos, ENC_WINDOW, &embeds.device());
        let mut x = embeds;
        let mut taps = Vec::with_capacity(tap_layers.len());
        for (idx, ((attn, mlp), cache)) in self.layers.iter().zip(caches.0.iter_mut()).enumerate() {
            let att = attn.forward(rms(x.clone(), EPS), &cos, &sin, mask.as_ref(), cache);
            let x1 = x + att;
            let m = mlp.forward(rms(x1.clone(), EPS));
            x = x1 + m;
            let layer_1based = idx + 1;
            if tap_layers.contains(&layer_1based) {
                taps.push((layer_1based, rms(x.clone(), EPS)));
            }
        }
        (rms(x, EPS), taps)
    }

    /// Like [`Self::forward_tapped`], applying a single-layer causal RoPE sign-flip intervention
    /// (`RopeFlipSpec`) and optionally capturing pre-output-projection attention decomposition
    /// tensors (`AttnDecompCapture`) over `decomp_tail = Some((tail_start, tail_len))`.
    pub fn forward_rope_intervened(
        &self,
        embeds: Tensor<B, 3>,
        caches: &mut FastCaches<B>,
        tap_layers: &[usize],
        spec: &RopeFlipSpec,
        decomp_tail: Option<(usize, usize)>,
    ) -> (Tensor<B, 3>, Vec<(usize, Tensor<B, 3>)>, Option<AttnDecompCapture>) {
        let l = embeds.dims()[1];
        let pos = caches.0[0].pos;
        let (cos, sin) = self.rope.slices(pos, l);
        let mask = build_mask::<B>(l, caches.0[0].next_lk(l), pos, ENC_WINDOW, &embeds.device());
        let mut x = embeds;
        let mut taps = Vec::with_capacity(tap_layers.len());
        let mut decomp = None;
        let target_layer = match spec {
            RopeFlipSpec::None => 0,
            RopeFlipSpec::FlipTailPos { layer_1based, .. }
            | RopeFlipSpec::FlipPrefixKeysForTail { layer_1based, .. } => *layer_1based,
        };
        for (idx, ((attn, mlp), cache)) in self.layers.iter().zip(caches.0.iter_mut()).enumerate() {
            let layer_1based = idx + 1;
            let att = if layer_1based == target_layer {
                let (a, cap) = attn.forward_rope_intervened(
                    rms(x.clone(), EPS),
                    &cos,
                    &sin,
                    mask.as_ref(),
                    cache,
                    spec,
                    decomp_tail,
                );
                decomp = cap;
                a
            } else {
                attn.forward(rms(x.clone(), EPS), &cos, &sin, mask.as_ref(), cache)
            };
            let x1 = x + att;
            let m = mlp.forward(rms(x1.clone(), EPS));
            x = x1 + m;
            if tap_layers.contains(&layer_1based) {
                taps.push((layer_1based, rms(x.clone(), EPS)));
            }
        }
        (rms(x, EPS), taps, decomp)
    }

    /// Weightless-normed hidden `[1, l, 1280]` (l multiple of 4) → audio
    /// embeds `[1, l/4, 3072]`.
    pub fn project(&self, hidden: Tensor<B, 3>) -> Tensor<B, 3> {
        let [b, l, _] = hidden.dims();
        assert!(
            l % DOWNSAMPLE == 0,
            "project needs a multiple of {DOWNSAMPLE} positions"
        );
        let stacked = hidden.reshape([b, l / DOWNSAMPLE, ENC_HIDDEN * DOWNSAMPLE]);
        self.proj2
            .forward(gelu(stacked.matmul(self.proj1_t.clone())))
    }
}

// ── decoder ────────────────────────────────────────────────────────────────

struct FastDecLayer<B: Backend> {
    attn: FastAttention<B>,
    mlp: FastMlp<B>, // gate‖up UNfolded — post-norm weight lives in the ada scales
    ada1_t: Tensor<B, 3>, // [1, 3072, 32]
    ada2_t: Tensor<B, 3>, // [1, 32, 3072]
    post_w: Tensor<B, 1>, // post_attention_layernorm weight [3072]
}

pub struct FastDecoder<B: Backend> {
    pub embed: Embedding<B>,
    layers: Vec<FastDecLayer<B>>,
    /// Tied lm_head `[1, 3072, VOCAB]` with the final-norm weight folded in.
    head_t: Tensor<B, 3>,
    rope: RopeTable<B>,
}

impl<B: Backend> FastDecoder<B> {
    pub fn load(
        loader: &WeightLoader,
        max_positions: usize,
        opts: &LoadOptions,
        device: &B::Device,
    ) -> Self {
        let geo = (DEC_HEADS, DEC_KV_HEADS, DEC_HEAD_DIM);
        let layers = (0..DEC_LAYERS)
            .map(|i| {
                let p = format!("language_model.model.layers.{i}");
                let w1 = |n: &str| -> Tensor<B, 1> {
                    loader.load_tensor(&format!("{p}.{n}.weight"), device)
                };
                FastDecLayer {
                    attn: FastAttention::load(
                        loader,
                        &format!("{p}.self_attn"),
                        geo,
                        false,
                        QkvLayout::Compact,
                        w1("input_layernorm"),
                        opts,
                        device,
                    ),
                    mlp: FastMlp::load(loader, &format!("{p}.mlp"), false, None, opts, device),
                    ada1_t: linear_t(loader, &format!("{p}.ada_rms_norm.linear1"), None, device),
                    ada2_t: linear_t(loader, &format!("{p}.ada_rms_norm.linear2"), None, device),
                    post_w: w1("post_attention_layernorm"),
                }
            })
            .collect();
        let embed = Embedding::load(loader, "language_model.model.embed_tokens.weight", device);
        let [v, d] = embed.weight.dims();
        let norm: Tensor<B, 1> = loader.load_tensor("language_model.model.norm.weight", device);
        let head_t = embed
            .weight
            .clone()
            .transpose()
            .mul(norm.reshape([d, 1]))
            .reshape([1, d, v]);
        Self {
            embed,
            layers,
            head_t,
            rope: RopeTable::new(ROPE_THETA, DEC_HEAD_DIM, max_positions, device),
        }
    }

    pub fn new_caches(&self) -> FastCaches<B> {
        FastCaches((0..DEC_LAYERS).map(|_| FastKv::new(DEC_WINDOW)).collect())
    }

    /// The 26 per-session conditioning scales, with the post-attention norm
    /// weight PRE-multiplied: `w_post ⊙ (1 + ada(t_cond))`.
    pub fn ada_scales(&self, num_delay_tokens: usize, device: &B::Device) -> AdaScales<B> {
        let t = time_embedding(num_delay_tokens);
        let t = Tensor::<B, 1>::from_floats(t.as_slice(), device).reshape([1, 1, DEC_HIDDEN]);
        AdaScales(
            self.layers
                .iter()
                .map(|l| {
                    gelu(t.clone().matmul(l.ada1_t.clone()))
                        .matmul(l.ada2_t.clone())
                        .add_scalar(1.0)
                        .mul(l.post_w.clone().reshape([1, 1, DEC_HIDDEN]))
                })
                .collect(),
        )
    }

    /// One decoder pass (prefill or single step), appending to the caches.
    /// Returns the UNnormed residual stream — the final norm lives in
    /// [`Self::logits_last`]'s folded head.
    pub fn forward(
        &self,
        embeds: Tensor<B, 3>,
        ada: &AdaScales<B>,
        caches: &mut FastCaches<B>,
    ) -> Tensor<B, 3> {
        let l = embeds.dims()[1];
        let pos = caches.0[0].pos;
        let (cos, sin) = self.rope.slices(pos, l);
        let mask = build_mask::<B>(l, caches.0[0].next_lk(l), pos, DEC_WINDOW, &embeds.device());
        let mut x = embeds;
        for (i, (layer, cache)) in self.layers.iter().zip(caches.0.iter_mut()).enumerate() {
            let att = layer
                .attn
                .forward(rms(x.clone(), EPS), &cos, &sin, mask.as_ref(), cache);
            let x1 = x + att;
            let h = rms(x1.clone(), EPS).mul(ada.0[i].clone());
            x = x1 + layer.mlp.forward(h);
        }
        x
    }

    /// Logits for the LAST position: narrow → weightless rms → folded head.
    pub fn logits_last(&self, hidden: Tensor<B, 3>) -> Tensor<B, 1> {
        let [_, l, _] = hidden.dims();
        rms(hidden.narrow(1, l - 1, 1), EPS)
            .matmul(self.head_t.clone())
            .reshape([VOCAB])
    }
}

// ── NVFP4 export ───────────────────────────────────────────────────────────

/// Pack every projection the folded lane quantizes, for an `nvfp4` root.
///
/// `loader` indexes a 16-bit root. Each stack is loaded exactly as
/// [`Weights::Nvfp4`] loads it, one layer at a time: the 16-bit fold of the
/// projection, then the device quantizer's NVFP4 copy of it. The host packs
/// the same 16-bit values (`nvfp4::pack_nearest`) and must reproduce the
/// device's planes byte for byte (`Nvfp4::pack_matching`); the host packing
/// is what `sink` receives, with the names of the 16-bit tensors an `nvfp4`
/// root no longer needs because this projection replaces them.
///
/// Stored names: `{stack}.self_attn.fused_qkv.weight` ([`fused_qkv_name`])
/// and `{stack}.mlp.fused_gate_up.weight` ([`fused_gate_up_name`]) for the two
/// fused, folded projections, and the checkpoint's own `o_proj.weight` and
/// `down_proj.weight` names for the other two, which are not folded.
#[cfg(feature = "voxtral-cuda")]
pub fn export_nvfp4_projections(
    loader: &WeightLoader,
    device: &crate::nn::backend::hear::Device,
    mut sink: impl FnMut(crate::nvfp4::StoredProjection, Vec<String>) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    use crate::nn::backend::hear::RawHalf;
    let opts = LoadOptions::with_weights(Weights::Nvfp4);
    let mut export = |projection: &Projection<RawHalf>,
                      name: String,
                      replaces: Vec<String>|
     -> anyhow::Result<()> {
        let dense = projection
            .dense
            .clone()
            .ok_or_else(|| anyhow::anyhow!("{name}: exporting needs a 16-bit root"))?;
        let q = projection
            .fp4
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("{name}: no device NVFP4 copy"))?;
        let [_, k, n] = dense.dims();
        let values: Vec<f32> = dense
            .swap_dims(1, 2)
            .reshape([n, k])
            .into_data()
            .to_vec::<half::f16>()
            .map_err(|error| anyhow::anyhow!("{name}: read the 16-bit fold: {error:?}"))?
            .iter()
            .map(|v| v.to_f32())
            .collect();
        sink(q.pack_matching(&name, &values)?, replaces)
    };
    let names = |prefix: &str, leaves: &[&str]| -> Vec<String> {
        leaves.iter().map(|leaf| format!("{prefix}.{leaf}.weight")).collect()
    };
    let w1 = |n: &str| -> Tensor<RawHalf, 1> { loader.load_tensor(n, device) };
    let stacks = (0..ENC_LAYERS)
        .map(|i| (format!("audio_tower.layers.{i}"), true))
        .chain((0..DEC_LAYERS).map(|i| (format!("language_model.model.layers.{i}"), false)));
    for (p, encoder) in stacks {
        let (attn_norm, mlp_norm) = if encoder {
            (
                w1(&format!("{p}.self_attn_layer_norm.weight")),
                Some(w1(&format!("{p}.final_layer_norm.weight"))),
            )
        } else {
            (w1(&format!("{p}.input_layernorm.weight")), None)
        };
        let (geo, layout) = if encoder {
            ((ENC_HEADS, ENC_HEADS, ENC_HEAD_DIM), QkvLayout::RotatedWeights)
        } else {
            ((DEC_HEADS, DEC_KV_HEADS, DEC_HEAD_DIM), QkvLayout::Compact)
        };
        let attn_prefix = format!("{p}.self_attn");
        let attn = FastAttention::<RawHalf>::load(
            loader, &attn_prefix, geo, encoder, layout, attn_norm, &opts, device,
        );
        export(
            &attn.qkv,
            fused_qkv_name(&attn_prefix),
            names(&attn_prefix, &["q_proj", "k_proj", "v_proj"]),
        )?;
        export(
            &attn.o,
            format!("{attn_prefix}.o_proj.weight"),
            names(&attn_prefix, &["o_proj"]),
        )?;
        drop(attn);
        let mlp_prefix = format!("{p}.mlp");
        let mlp = FastMlp::<RawHalf>::load(loader, &mlp_prefix, encoder, mlp_norm, &opts, device);
        export(
            &mlp.gate_up,
            fused_gate_up_name(&mlp_prefix),
            names(&mlp_prefix, &["gate_proj", "up_proj"]),
        )?;
        export(
            &mlp.down,
            format!("{mlp_prefix}.down_proj.weight"),
            names(&mlp_prefix, &["down_proj"]),
        )?;
    }
    Ok(())
}

// ── the stage bundle ───────────────────────────────────────────────────────

pub struct RealtimeTranscriber<B: Backend> {
    pub mel: VoxtralMel<B>,
    pub encoder: FastEncoder<B>,
    pub decoder: FastDecoder<B>,
    pub tekken: Tekken,
    device: B::Device,
}

impl<B: Backend> RealtimeTranscriber<B> {
    /// A 16-bit root's weights at 16 bits ([`LoadOptions::f16`]).
    pub fn load(
        loader: &WeightLoader,
        tekken: Tekken,
        max_tokens: usize,
        device: &B::Device,
    ) -> Self {
        Self::load_with(loader, tekken, max_tokens, device, &LoadOptions::f16())
    }

    /// Load with explicit choices. Stored NVFP4 projections and
    /// [`Weights::Nvfp4`] need the raw CUDA F16 backend and panic on any
    /// other, like a missing leaf does.
    pub fn load_with(
        loader: &WeightLoader,
        tekken: Tekken,
        max_tokens: usize,
        device: &B::Device,
        opts: &LoadOptions,
    ) -> Self {
        #[cfg(feature = "voxtral-cuda")]
        let started = std::time::Instant::now();
        let stt = Self {
            mel: VoxtralMel::new(device),
            encoder: FastEncoder::load(loader, max_tokens * DOWNSAMPLE, opts, device),
            decoder: FastDecoder::load(loader, max_tokens, opts, device),
            tekken,
            device: device.clone(),
        };
        #[cfg(feature = "voxtral-cuda")]
        {
            let projections: Vec<&Projection<B>> = stt
                .decoder
                .layers
                .iter()
                .map(|l| (&l.attn, &l.mlp))
                .chain(stt.encoder.layers.iter().map(|(a, m)| (a, m)))
                .flat_map(|(a, m)| [&a.qkv, &a.o, &m.gate_up, &m.down])
                .collect();
            let copies: Vec<&Fp4> = projections.iter().filter_map(|p| p.fp4.as_ref()).collect();
            if !copies.is_empty() {
                B::sync(device).unwrap_or_else(|error| panic!("Voxtral load sync: {error:?}"));
                let dense = projections.iter().filter(|p| p.dense.is_some()).count();
                eprintln!(
                    "[voxtral] NVFP4 weights: {} projections, {} bytes, {} with a 16-bit copy, loaded in {:.3}s; prompt lane {:?}",
                    copies.len(),
                    copies.iter().map(|q| q.bytes()).sum::<u64>(),
                    dense,
                    started.elapsed().as_secs_f64(),
                    opts.lane
                );
            }
        }
        stt
    }
}

impl<B: Backend> SttPipeline<B> for RealtimeTranscriber<B> {
    type EncCaches = FastCaches<B>;
    type DecCaches = FastCaches<B>;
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
        assert!(
            (1..=self.encoder.layers.len()).contains(&tap_layer),
            "requested FastEncoder tap_layer {tap_layer} out of range 1..={}",
            self.encoder.layers.len()
        );
        let (final_h, mut taps) = self.encoder.forward_tapped(embeds, caches, &[tap_layer]);
        let (hit_layer, tapped) = taps
            .pop()
            .expect("FastEncoder::forward_tapped missing requested tap layer");
        assert_eq!(hit_layer, tap_layer);
        (final_h, tapped)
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

#[cfg(all(test, feature = "voxtral-cuda"))]
mod wide_qkv_tests {
    use super::*;
    use crate::nn::backend::hear::RawHalf;
    use burn::tensor::TensorData;
    use half::f16;

    fn read<const D: usize>(t: Tensor<RawHalf, D>) -> Vec<f16> {
        t.into_data().to_vec::<f16>().unwrap()
    }

    #[test]
    #[ignore = "finite real-geometry folded attention ordering control; no model weights"]
    fn cuda_wide_qkv_fold_rope_gqa_cache_and_fallback() {
        folded_attention_control(QkvLayout::RotatedWeights);
    }

    #[test]
    #[ignore = "compact decoder real-geometry projection/RoPE/GQA/prefill control; no model weights"]
    fn cuda_compact_qkv_fold_rope_gqa_prefill_and_fallback() {
        folded_attention_control(QkvLayout::Compact);
    }

    fn folded_attention_control(layout: QkvLayout) {
        let device = Default::default();
        let (k, h, kv, d) = (3072, 32, 8, 128);
        // Ephemeral synthetic loader for this one fixture, not a model index.
        let mut weights = std::collections::HashMap::new();
        let mut q = vec![0.0f32; h * d * k];
        let mut key = vec![0.0f32; kv * d * k];
        let mut value = vec![0.0f32; kv * d * k];
        let mut output = vec![0.0f32; k * h * d];
        for head in 0..h {
            q[head * d * k] = 8.0 + 2.0 * (head % 4) as f32;
            q[(head * d + d / 2) * k] = 4.0 + (head % 4) as f32;
            // Observe all 32 query heads, not merely the first 3072 channels.
            output[head * h * d + head * d] = 1.0;
        }
        for group in 0..kv {
            key[group * d * k] = 1.0 + group as f32 / 8.0;
            key[(group * d + d / 2) * k] = 0.25 + group as f32 / 16.0;
            value[group * d * k] = 1.5 + group as f32 / 4.0;
        }
        weights.insert("attn.q_proj.weight".to_owned(), (q, vec![h * d, k]));
        weights.insert("attn.k_proj.weight".to_owned(), (key, vec![kv * d, k]));
        weights.insert("attn.v_proj.weight".to_owned(), (value, vec![kv * d, k]));
        weights.insert("attn.o_proj.weight".to_owned(), (output, vec![k, h * d]));
        let loader = WeightLoader::Pile(weights);
        let mut norm = vec![f16::ONE; k];
        norm[0] = f16::from_f32(2.0);
        let attn = FastAttention::<RawHalf>::load(
            &loader,
            "attn",
            (h, kv, d),
            false,
            layout,
            Tensor::from_data(TensorData::new(norm, [k]), &device),
            &LoadOptions::f16(),
            &device,
        );
        drop(loader);
        assert!(attn.qkv_bias.is_none()); // This is the unbiased decoder path.
        let width = if layout == QkvLayout::Compact { 6144 } else { 11264 };
        assert_eq!(attn.qkv.dense.as_ref().unwrap().dims(), [1, k, width]);
        let mut input = vec![f16::ZERO; k];
        input[0] = f16::ONE;
        let x = Tensor::<RawHalf, 3>::from_data(TensorData::new(input.clone(), [1, 1, k]), &device);
        // Compact width must launch, not silently use the generic fallback.
        assert!(super::super::gemv_cuda::try_project(&x, attn.qkv.dense.as_ref().unwrap()).unwrap().is_some());

        // Distinct, nonzero head halves make a 90-degree RoPE observable.
        // Negating without swapping must fail, not merely an absent rotation.
        let cos = Tensor::<RawHalf, 4>::zeros([1, 1, 1, d], &device);
        let sin = Tensor::<RawHalf, 4>::ones([1, 1, 1, d], &device);
        let mut past_k = vec![f16::ZERO; kv * d];
        let mut past_v = vec![f16::ZERO; kv * d];
        for group in 0..kv {
            past_k[group * d + d / 2] = f16::from_f32(0.5 + group as f32 / 16.0);
            past_v[group * d] = f16::from_f32(-1.0 - group as f32 / 4.0);
        }
        let pk = Tensor::<RawHalf, 4>::from_data(TensorData::new(past_k.clone(), [1, kv, 1, d]), &device);
        let pv = Tensor::<RawHalf, 4>::from_data(TensorData::new(past_v.clone(), [1, kv, 1, d]), &device);
        let initial_cache = || {
            let mut cache = FastKv::new(4);
            let _ = cache.update(pk.clone(), pv.clone());
            cache
        };
        let mut expected = vec![0.0f32; k];
        for head in 0..h {
            let group = head / 4;
            // Reproduce only the two sparse scalar logits, including the
            // existing scale-then-affine F16 stores; no CPU attention twin.
            let qs = f16::from_f32((8.0 + 2.0 * (head % 4) as f32) / (d as f32).sqrt());
            let qf = f16::from_f32(qs.to_f32() * 2.0).to_f32();
            let qr = f16::from_f32((4.0 + (head % 4) as f32) / (d as f32).sqrt());
            let qr = f16::from_f32(qr.to_f32() * 2.0).to_f32();
            let current_k = 2.0 + group as f32 / 4.0;
            let current_k_half = 0.5 + group as f32 / 8.0;
            let a = f16::from_f32(qf * past_k[group * d + d / 2].to_f32()).to_f32();
            let b = f16::from_f32(qf * current_k + qr * current_k_half).to_f32();
            let p_current = 1.0 / (1.0 + (a - b).exp());
            expected[head] = past_v[group * d].to_f32() * (1.0 - p_current)
                + (3.0 + group as f32 / 2.0) * p_current;
        }
        assert!(expected[0] > 2.4 && expected[0] < 2.8);
        let check = |actual: Vec<f16>| {
            assert_eq!(actual.len(), k);
            for (a, b) in actual.iter().zip(&expected) {
                let a = a.to_f32();
                assert!(a.is_finite() && (a - b).abs() <= 0.006 + 0.003 * b.abs(), "{a}/{b}");
            }
        };
        let mut cache = initial_cache();
        check(read(attn.forward(x.clone(), &cos, &sin, None, &mut cache)));
        assert_eq!(cache.pos, 2);
        assert_eq!(cache.stored(), 2);
        let cached_k = read(cache.k.as_ref().unwrap().clone());
        let cached_v = read(cache.v.as_ref().unwrap().clone());
        for group in 0..kv {
            for c in 0..d {
                assert_eq!(cached_k[(group * 2) * d + c], past_k[group * d + c]);
                assert_eq!(cached_v[(group * 2) * d + c], past_v[group * d + c]);
                let key = if c == 0 { -(0.5 + group as f32 / 8.0) }
                    else if c == d / 2 { 2.0 + group as f32 / 4.0 } else { 0.0 };
                let value = if c == 0 { 3.0 + group as f32 / 2.0 } else { 0.0 };
                assert_eq!(cached_k[(group * 2 + 1) * d + c], f16::from_f32(key));
                assert_eq!(cached_v[(group * 2 + 1) * d + c], f16::from_f32(value));
            }
        }
        assert_eq!(cached_k[d], f16::from_f32(-0.5));
        assert_ne!(cached_k[d], f16::from_f32(-2.0), "wrong no-swap quarter turn");
        if layout == QkvLayout::Compact {
            // One compact representation is also used by prefill. M2 keeps
            // the existing generic matmul and causal mask, never this GEMV.
            let prefill = Tensor::cat(vec![x.clone(), x.clone()], 1);
            assert!(super::super::gemv_cuda::try_project(&prefill, attn.qkv.dense.as_ref().unwrap())
                .unwrap().is_none());
            let cos = Tensor::<RawHalf, 4>::from_data(TensorData::new(
                [vec![f16::ONE; d], vec![f16::ZERO; d]].concat(), [1,1,2,d]), &device);
            let sin = Tensor::<RawHalf, 4>::from_data(TensorData::new(
                [vec![f16::ZERO; d], vec![f16::ONE; d]].concat(), [1,1,2,d]), &device);
            let mut cache = FastKv::new(4);
            let mask = build_mask::<RawHalf>(2, 2, 0, 4, &device);
            let output = read(attn.forward(prefill, &cos, &sin, mask.as_ref(), &mut cache));
            for position in 0..2 {
                for c in 0..k {
                    let expected = if c < h { 3.0 + (c / 4) as f32 / 2.0 } else { 0.0 };
                    let value = output[position*k+c].to_f32();
                    assert!(value.is_finite() && (value-expected).abs() <= 0.008);
                }
            }
            assert_eq!((cache.pos, cache.stored()), (2,2));
            let keys = read(cache.k.unwrap());
            for group in 0..kv {
                let a = f16::from_f32(2.0 + group as f32 / 4.0);
                let b = f16::from_f32(0.5 + group as f32 / 8.0);
                assert_eq!(keys[group*2*d], a);
                assert_eq!(keys[group*2*d+d/2], b);
                assert_eq!(keys[group*2*d+d], -b);
                assert_eq!(keys[group*2*d+d+d/2], a);
            }
        }
        // Same folded weights, deliberately incompatible row-major storage:
        // generic matmul fallback must preserve the same attention expression.
        let row = Tensor::<RawHalf, 3>::from_data(attn.qkv.dense.clone().unwrap().into_data(), &device);
        assert!(super::super::gemv_cuda::try_project(&x, &row).unwrap().is_none());
        let fallback = FastAttention { qkv: Projection { dense: Some(row), ..attn.qkv }, ..attn };
        check(read(fallback.forward(x.clone(), &cos, &sin, None, &mut initial_cache())));
        assert_eq!(read(x), input);
        assert_eq!(read(pk), past_k);
        assert_eq!(read(pv), past_v);
    }
}

#[cfg(all(test, feature = "voxtral-cuda"))]
mod gate_up_tests {
    use super::*;
    use crate::nn::backend::hear::RawHalf;
    use burn::tensor::TensorData;
    use half::f16;

    fn read(t: Tensor<RawHalf, 3>) -> Vec<f16> {
        t.into_data().to_vec::<f16>().unwrap()
    }

    #[test]
    #[ignore = "finite native gate/up MLP ordering/fallback control; no model weights"]
    fn cuda_gate_up_mlp_order_and_layout_fallbacks() {
        let device = Default::default();
        let (k, inter) = (3072, 9216);
        let input: Vec<f16> = (0..k)
            .map(|i| f16::from_f32((i % 17) as f32 / 8.0 - 1.0))
            .collect();
        let h = Tensor::<RawHalf, 3>::from_data(TensorData::new(input.clone(), [1, 1, k]), &device);
        let mut gu = vec![f16::ZERO; 2 * inter * k];
        for row in 0..inter {
            gu[row * k + row % k] = f16::from_f32(1.5);
            gu[(inter + row) * k + (row * 7 + 3) % k] = f16::from_f32(-2.0);
        }
        let gu_tensor = Tensor::<RawHalf, 3>::from_data(
            TensorData::new(gu.clone(), [1, 2 * inter, k]),
            &device,
        )
        .swap_dims(1, 2);
        assert!(
            super::super::gemv_cuda::try_project(&h, &gu_tensor)
                .unwrap()
                .is_some()
        );
        // Sparse down selects known post-SiLU products; it remains the same
        // existing O/down path, with a separate F16 bias after projection.
        let mut down = vec![f16::ZERO; k * inter];
        for row in 0..k {
            down[row * inter + row] = f16::ONE;
        }
        let down_tensor =
            Tensor::<RawHalf, 3>::from_data(TensorData::new(down.clone(), [1, k, inter]), &device)
                .swap_dims(1, 2);
        let bias = Tensor::<RawHalf, 3>::full([1, 1, k], 0.0625, &device);
        let mlp = FastMlp {
            gate_up: Projection {
                dense: Some(gu_tensor.clone()),
                fp4: None,
                lane: PromptLane::default(),
                n: 2 * inter,
            },
            down: Projection {
                dense: Some(down_tensor.clone()),
                fp4: None,
                lane: PromptLane::default(),
                n: k,
            },
            down_bias: Some(bias.clone()),
            inter,
        };
        let old_gu = h.clone().matmul(gu_tensor.clone());
        let expected = read(
            old_gu
                .clone()
                .narrow(2, 0, inter)
                
                .mul(old_gu.narrow(2, inter, inter))
                .matmul(down_tensor.clone())
                + bias,
        );
        // Row0 is SiLU(-1.5)*1.25 + bias, unlike swapping gate/up or
        // applying SiLU after their product; the difference exceeds tolerance.
        assert!(expected[0].to_f32() < -0.25);
        let check = |actual: Vec<f16>| {
            for (a, b) in actual.iter().zip(&expected) {
                let (a, b) = (a.to_f32(), b.to_f32());
                assert!(a.is_finite() && b.is_finite());
                assert!((a - b).abs() <= 0.002 + 0.002 * b.abs(), "{a}/{b}");
            }
            assert_eq!(actual.len(), k);
        };
        check(read(mlp.forward(h.clone())));
        let row_major = Tensor::<RawHalf, 3>::from_data(gu_tensor.clone().into_data(), &device);
        assert!(
            super::super::gemv_cuda::try_project(&h, &row_major)
                .unwrap()
                .is_none()
        );
        let fallback = FastMlp {
            gate_up: Projection {
                dense: Some(row_major),
                ..mlp.gate_up
            },
            ..mlp
        };
        check(read(fallback.forward(h.clone())));
        assert_eq!(read(h), input);
        assert_eq!(read(gu_tensor.swap_dims(1, 2)), gu);
        assert_eq!(read(down_tensor.swap_dims(1, 2)), down);
    }
}

#[cfg(all(test, feature = "voxtral-cuda"))]
mod gemv_loaded_tests {
    use super::*;
    use crate::nn::backend::hear::{Device, RawHalf};
    use std::{fs::OpenOptions, path::PathBuf, time::Instant};

    #[test]
    #[ignore = "one real native decoder load; separately admitted model reservation and explicit pile/output required"]
    fn loaded_decoder_projection_eligibility_once() -> anyhow::Result<()> {
        let pile = PathBuf::from(std::env::var("MARY_HEARING_GEMV_PILE")?);
        let output = PathBuf::from(std::env::var("MARY_HEARING_GEMV_OBSERVATION")?);
        let file = OpenOptions::new().write(true).create_new(true).open(output)?;
        let started = Instant::now();
        // Existing native cohort selector/loader, kept alive through decoder
        // and all observation tensors. No source checkpoint or host-model copy.
        let snapshot = crate::model_collection::load_model_collection_local_latest(&pile)?;
        let loader = super::super::VoxtralWeights::from_snapshot(snapshot)?.into_loader();
        let device = Device::default();
        let decoder =
            FastDecoder::<RawHalf>::load(&loader, crate::hear::MAX_TOKENS, &LoadOptions::f16(), &device);
        RawHalf::sync(&device).map_err(|error| anyhow::anyhow!("decoder load sync: {error:?}"))?;
        let loaded_seconds = started.elapsed().as_secs_f64();
        // Genuine owned tensors, not fabricated input bindings. They establish
        // M1 eligibility only; no claim about each live activation is inferred.
        let o_input = Tensor::<RawHalf,3>::zeros([1,1,4096], &device);
        let down_input = Tensor::<RawHalf,3>::zeros([1,1,9216], &device);
        let gate_up_input = Tensor::<RawHalf,3>::zeros([1,1,3072], &device);
        let qkv_input = Tensor::<RawHalf,3>::zeros([1,1,3072], &device);
        RawHalf::sync(&device).map_err(|error| anyhow::anyhow!("owned fixture sync: {error:?}"))?;
        let mut records = Vec::new();
        for (layer, item) in decoder.layers.iter().enumerate() {
            for (role, x, weight) in [
                ("o", &o_input, item.attn.o.dense.as_ref().unwrap()),
                ("down", &down_input, item.mlp.down.dense.as_ref().unwrap()),
                ("gate_up", &gate_up_input, item.mlp.gate_up.dense.as_ref().unwrap()),
                ("compact_qkv", &qkv_input, item.attn.qkv.dense.as_ref().unwrap()),
            ] {
                let mut record = super::super::gemv_cuda::observe_loaded_weight(x,weight);
                record["layer"] = serde_json::json!(layer);
                record["role"] = serde_json::json!(role);
                println!("DECODER_PROJECTION_ELIGIBILITY {record}");
                records.push(record);
            }
        }
        assert_eq!(records.len(),104);
        let accepted = records.iter().filter(|r| r["accepted"] == true).count();
        let mut rejected_by_reason = serde_json::Map::new();
        for record in &records {
            for reason in record["reasons"].as_array().expect("reason list") {
                let key = reason.as_str().expect("reason string");
                let count = rejected_by_reason.get(key).and_then(|v| v.as_u64()).unwrap_or(0);
                rejected_by_reason.insert(key.to_owned(),serde_json::json!(count+1));
            }
        }
        let report = serde_json::json!({"kind":"loaded_decoder_projection_eligibility", "pile":pile,
            "records":records,"accepted":accepted,"rejected":104-accepted,
            "rejected_by_reason":rejected_by_reason,"load_seconds":loaded_seconds,
            "scope":"one native decoder load; real owned M1 fixture metadata; no GEMV, VAD, warmup or transcription"});
        serde_json::to_writer_pretty(file,&report)?;
        println!("DECODER_PROJECTION_ELIGIBILITY_SUMMARY accepted={accepted} rejected={}",104-accepted);
        // Drop device readers before the native pile owner. The externally
        // supplied pile must remain immutable through process/runtime teardown.
        drop((o_input,down_input,gate_up_input,qkv_input,decoder));
        drop(loader);
        Ok(())
    }
}
