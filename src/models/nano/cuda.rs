//! Packed multi-session decode and batched prefill on GB10. A DeviceModel can be
//! shared across sequences. Mutable convolution, GDP and sparse attention state
//! cannot.
use super::*;
use crate::nn::cuda_pool_cleanup::CudaPoolCleanupGuard;
use crate::nn::raw_cuda::{RawArgs, RawCudaKernel};
use cubecl::{
    client::ComputeClient,
    cuda::CudaRuntime,
    prelude::*,
    server::Handle,
};
use std::num::NonZeroUsize;
use std::ops::Deref;
use std::sync::Arc;
use std::time::Instant;

pub use cubecl::cuda::{BoundedDevicePool, CudaDevice, configure_bounded_host_uploads};

pub mod attn_probe;
pub mod gaze;
pub mod immune_watcher;
pub mod learn;
pub mod steer;
mod vision;
pub use steer::{NANO_HIDDEN, NANO_WIDE_DIM, NanoSteerGate, NanoSteerSpec};
const SOURCE: &str = include_str!("decode.cu");

/// Maximum tokens verified in one depth-3 MTP speculative batch (`t0 + 3 drafts`).
pub const MAX_SPECULATIVE_BATCH: usize = 4;

/// Byte sizes of the 4 mutable buffers per Gated DeltaProduct layer.
const GDP_STATE_BYTES: [usize; 4] = [3072 * 6, 9216 * 6, 4608 * 6, 1536 * 128 * 4];

/// Tokens per large single-session prefill chunk. Amortizes the 28-layer
/// MXFP4 MoE expert bank (`47.9 GiB`) across 1024 tokens (~20 tokens/expert on
/// average, fitting in one 4-M-tile weight load) while keeping transient
/// activations around ~330 MiB.
const PREFILL_BATCH: usize = 1024;

/// Chunk size for grouped multi-session forwards, speculative verify, and
/// sub-1024 single-session remainders so CubeCL's exclusive pool never
/// allocates arbitrary tail slabs between `129` and `1023`.
const PREFILL_SMALL_BATCH: usize = 128;

/// Maximum query rows per sparse-indexer sub-batch. When indexing is needed,
/// production requests `max_s * score_cap` FP32 scores. The longest span in
/// the batch sets `max_s`, capped at 64. At full context capacity (2^20),
/// the request ranges from 4 MiB for one row to 256 MiB for 64 rows.
const SPARSE_SCORE_SUBBATCH: usize = 64;

/// Initial private Split-IK KV slab height (`16,384` rows = `100.56 MiB` across
/// 8 Sparse + 1 Draft layer). Newly opened, adopted, or sealed `1M`-window
/// sessions start here instead of eagerly reserving `3.6-6.3 GiB` of empty tail
/// rows, and grow geometrically layer-by-layer up to `capacity - prefix_len`.
const INITIAL_PRIVATE_KV_ROWS: usize = 16_384;

fn initial_priv_rows(max_rows: usize) -> usize {
    max_rows.min(INITIAL_PRIVATE_KV_ROWS).max(1)
}

fn next_priv_rows(current: usize, needed: usize, max_rows: usize) -> usize {
    let mut cap = current.max(1);
    while cap < needed {
        cap = cap.saturating_mul(2);
    }
    cap.min(max_rows).max(needed).max(1)
}

enum Activation {
    Identity,
    Shared,
    Routed,
}

/// Wall-clock breakdown of [`Loader::upload_timed`] (seconds).
#[derive(Clone, Copy, Debug, Default)]
pub struct LoadTiming {
    pub validate_s: f64,
    pub dense_upload_s: f64,
    pub expert_gather_s: f64,
    pub expert_upload_s: f64,
    pub drain_s: f64,
}

fn nano_source() -> (Arc<str>, u64) {
    static CACHED: std::sync::OnceLock<(Arc<str>, u64)> = std::sync::OnceLock::new();
    let (src, hash) = CACHED.get_or_init(|| {
        let src: Arc<str> = Arc::from(SOURCE);
        let hash = RawCudaKernel::source_hash(&src);
        (src, hash)
    });
    (Arc::clone(src), *hash)
}

#[derive(Clone)]
struct Gpu(ComputeClient<CudaRuntime>);


impl Gpu {
    // All callers are private, with sizes determined by the verified layout.
    // Buffer order and scalar ABI match the same-named entry in decode.cu.
    fn run(
        &self,
        name: &str,
        blocks: usize,
        batch: usize,
        threads: u32,
        bufs: &[&Handle],
        params: &[usize],
    ) {
        let mut args = RawArgs::new();
        for v in bufs {
            args = args.buffer(v);
        }
        for &v in params {
            args = args.u32(v.try_into().unwrap());
        }
        let (src, hash) = nano_source();
        unsafe {
            RawCudaKernel::from_prehashed(name, src, hash, CubeDim::new_1d(threads)).launch(
                &self.0,
                CubeCount::Static(blocks.try_into().unwrap(), batch as u32, 1),
                args,
            );
        }
    }
    fn gather(&self, rows: &[&Handle]) -> Handle {
        if rows.len() == 1 {
            return rows[0].clone();
        }
        let out = self.buf(rows.len() * 6144);
        for (i, h) in rows.iter().enumerate() {
            self.run(
                "copy_row",
                12,
                1,
                256,
                &[h, &out.clone().offset_start((i * 6144) as u64)],
                &[3072, 0],
            );
        }
        out
    }
    /// Exact-sized persistent device allocation (KV caches, speculative
    /// checkpoints). Never power-of-two padded so multi-hundred-MiB caches
    /// waste zero VRAM.
    fn persistent(&self, n: usize) -> Handle {
        self.0.empty(n)
    }
    /// Transient scratch buffer. Rounds allocations above 64 KiB up to the next
    /// power of two and slices back to `n` via `offset_end` so CubeCL's
    /// exclusive pool reuses a handful of fixed slabs across arbitrary turn
    /// lengths (`1..127` tails + `128`/`1024` prefill chunks) instead of
    /// pinning one permanent slab per distinct `rows` count.
    fn buf(&self, n: usize) -> Handle {
        if n <= 65_536 {
            return self.0.empty(n);
        }
        let cap = n.next_power_of_two();
        let h = self.0.empty(cap);
        if cap == n {
            h
        } else {
            h.offset_end((cap - n) as u64)
        }
    }
    fn upload(&self, x: &[u8]) -> Handle {
        self.0.create_from_slice(x)
    }
    fn pack(&self, x: &Handle, n: usize, scale: Option<&Handle>) -> (Handle, Handle) {
        let (w, s) = (self.buf(n), self.buf(n / 32));
        if let Some(q) = scale {
            self.run(
                "fixed_quant",
                n.div_ceil(1024),
                1,
                256,
                &[x, q, &w, &s],
                &[n],
            );
        } else {
            self.run("quant", n.div_ceil(256), 1, 256, &[x, &w, &s], &[n]);
        }
        (w, s)
    }
    fn cast(&self, x: &Handle, n: usize, activation: Activation) -> Handle {
        let y = self.buf(n * 2);
        self.run(
            "cast_row",
            n.div_ceil(256),
            1,
            256,
            &[x, &y],
            &[n, activation as usize],
        );
        y
    }
    fn add(&self, x: &Handle, y: &Handle, n: usize) -> Handle {
        let out = self.buf(2 * n);
        self.run("plus_rows", n / 256, 1, 256, &[x, y, &out], &[]);
        out
    }
    fn copy_bytes_range(
        &self,
        src: &Handle,
        src_byte_off: usize,
        dst: &Handle,
        dst_byte_off: usize,
        bytes: usize,
    ) {
        if bytes == 0 {
            return;
        }
        assert!(bytes % 4 == 0 && src_byte_off % 4 == 0 && dst_byte_off % 4 == 0);
        let words = bytes / 4;
        let blocks = words.div_ceil(256).min(65_535);
        self.run(
            "copy_u32_range",
            blocks,
            1,
            256,
            &[src, dst],
            &[words, src_byte_off / 4, dst_byte_off / 4],
        );
    }
    fn split_scores(&self, rows: usize, stride: usize) -> (Handle, Handle) {
        // Allocate one power-of-two slab (same 256 MiB max footprint as FP32 scores)
        // and view it as two non-overlapping 16-byte-aligned u16 planes (hi16, lo16).
        let half = (rows * stride * 2).next_multiple_of(16);
        let slab = self.buf(half * 2);
        let total = slab.size_in_used();
        let hi = slab.clone().offset_end(total - half as u64);
        let lo = slab
            .offset_start(half as u64)
            .offset_end(total - (half * 2) as u64);
        (hi, lo)
    }
    #[allow(clippy::too_many_arguments)]
    fn index_scores(
        &self,
        q_code: &Handle,
        qw: &Handle,
        ik_code: &Handle,
        ik_scale: &Handle,
        scores_hi: &Handle,
        scores_lo: &Handle,
        start_pos: usize,
        stride: usize,
        s: usize,
        off: usize,
        g_offset: usize,
        k_len: usize,
    ) {
        let warps = s.div_ceil(4);
        if s <= 8 {
            self.run(
                "index_scores_tc_small",
                k_len.div_ceil(64),
                1,
                (warps * 32) as u32,
                &[q_code, qw, ik_code, ik_scale, scores_hi, scores_lo],
                &[start_pos, stride, s, off, g_offset, k_len],
            );
        } else {
            self.run(
                "index_scores_tc",
                k_len.div_ceil(256),
                1,
                (warps * 32) as u32,
                &[q_code, qw, ik_code, ik_scale, scores_hi, scores_lo],
                &[start_pos, stride, s, off, g_offset, k_len],
            );
        }
    }
    fn choose_par(
        &self,
        scores_hi: &Handle,
        scores_lo: &Handle,
        ids: &Handle,
        start_pos: usize,
        stride: usize,
        s: usize,
    ) {
        const WORK_ROW_WORDS: usize = 14_352;
        let blocks = (48 / s).max(1);
        let words = s * WORK_ROW_WORDS;
        let work = self.buf(words * 4);
        self.run("zero_u32", words.div_ceil(256), 1, 256, &[&work], &[words]);
        self.run(
            "choose_hist_par",
            blocks,
            s,
            256,
            &[scores_hi, &work],
            &[start_pos, stride],
        );
        self.run(
            "choose_collect_par",
            blocks,
            s,
            256,
            &[scores_hi, scores_lo, &work, ids],
            &[start_pos, stride],
        );
    }
    fn choose(
        &self,
        scores_hi: &Handle,
        scores_lo: &Handle,
        ids: &Handle,
        start_pos: usize,
        stride: usize,
        s: usize,
    ) {
        if s <= 8 && stride >= 131_072 {
            self.choose_par(scores_hi, scores_lo, ids, start_pos, stride, s);
        } else {
            self.run(
                "choose",
                1,
                s,
                256,
                &[scores_hi, scores_lo, ids],
                &[start_pos, stride],
            );
        }
    }
    fn norm(
        &self,
        x: &Handle,
        w: &Handle,
        bias: Option<&Handle>,
        n: usize,
        groups: usize,
        rows: usize,
    ) -> Handle {
        let y = self.buf(2 * n * groups * rows);
        self.run(
            "normalize",
            groups,
            rows,
            32,
            &[x, w, bias.unwrap_or(w), &y],
            &[n, bias.is_some() as usize],
        );
        y
    }
}

struct Matrix {
    w: Handle,
    s: Option<Handle>,
    n: usize,
    k: usize,
}
#[derive(Clone, Copy)]
enum ProjOut {
    F32,
    Bf16,
    Bf16Shared,
}
impl ProjOut {
    fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::Bf16Shared => 2,
        }
    }
}
impl Matrix {
    fn dense_out(&self, g: &Gpu, x: &Handle, rows: usize, out: ProjOut) -> Handle {
        assert!(self.s.is_none());
        let y = g.buf(rows * self.n * out.elem_bytes());
        if rows <= 4 && self.k % 256 == 0 {
            let kernel = match out {
                ProjOut::F32 => "dense_small",
                ProjOut::Bf16 => "dense_small_bf",
                ProjOut::Bf16Shared => "dense_small_act_bf",
            };
            g.run(
                kernel,
                self.n.div_ceil(8),
                1,
                256,
                &[x, &self.w, &y],
                &[self.k, self.n, rows],
            );
        } else if rows >= 128 && self.n >= 128 && self.k % 32 == 0 {
            let kernel = match out {
                ProjOut::F32 => "dense_m128n128",
                ProjOut::Bf16 => "dense_m128n128_bf",
                ProjOut::Bf16Shared => "dense_m128n128_act_bf",
            };
            g.run(
                kernel,
                self.n.div_ceil(128),
                rows.div_ceil(128),
                256,
                &[x, &self.w, &y],
                &[self.k, self.n, rows],
            );
        } else if rows > 16 && self.k % 64 == 0 {
            let kernel = match out {
                ProjOut::F32 => "dense_m64n64",
                ProjOut::Bf16 => "dense_m64n64_bf",
                ProjOut::Bf16Shared => "dense_m64n64_act_bf",
            };
            g.run(
                kernel,
                self.n.div_ceil(64),
                rows.div_ceil(64),
                256,
                &[x, &self.w, &y],
                &[self.k, self.n, rows],
            );
        } else if rows > 4 && self.k % 64 == 0 {
            let kernel = match out {
                ProjOut::F32 => "dense_m16n64",
                ProjOut::Bf16 => "dense_m16n64_bf",
                ProjOut::Bf16Shared => "dense_m16n64_act_bf",
            };
            g.run(
                kernel,
                self.n.div_ceil(64),
                rows.div_ceil(16),
                256,
                &[x, &self.w, &y],
                &[self.k, self.n, rows],
            );
        } else if rows > 16 {
            let kernel = match out {
                ProjOut::F32 => "dense_m64",
                ProjOut::Bf16 => "dense_m64_bf",
                ProjOut::Bf16Shared => "dense_m64_act_bf",
            };
            g.run(
                kernel,
                self.n.div_ceil(64),
                rows.div_ceil(64),
                256,
                &[x, &self.w, &y],
                &[self.k, self.n, rows],
            );
        } else {
            let kernel = match out {
                ProjOut::F32 => "dense",
                ProjOut::Bf16 => "dense_bf",
                ProjOut::Bf16Shared => "dense_act_bf",
            };
            g.run(
                kernel,
                self.n.div_ceil(64),
                rows.div_ceil(16),
                256,
                &[x, &self.w, &y],
                &[self.k, self.n, rows],
            );
        }
        y
    }
    fn dense(&self, g: &Gpu, x: &Handle, rows: usize) -> Handle {
        self.dense_out(g, x, rows, ProjOut::F32)
    }
    fn apply_packed_mxfp8_out(
        &self,
        g: &Gpu,
        xq: &Handle,
        xs: &Handle,
        rows: usize,
        out: ProjOut,
    ) -> Handle {
        let ws = self.s.as_ref().expect("MXFP8 matrix requires weight scales");
        let y = g.buf(rows * self.n * out.elem_bytes());
        if (1..=4).contains(&rows) && self.k % 32 == 0 {
            let kernel = match out {
                ProjOut::F32 => "linear_mxfp8_small",
                ProjOut::Bf16 => "linear_mxfp8_small_bf",
                ProjOut::Bf16Shared => "linear_mxfp8_small_act_bf",
            };
            g.run(
                kernel,
                self.n.div_ceil(4),
                1,
                128,
                &[xq, xs, &self.w, ws, &y],
                &[self.k, self.n, rows],
            );
        } else if rows >= 128 && self.n >= 128 && self.k % 64 == 0 {
            let kernel = match out {
                ProjOut::F32 => "linear_mxfp8_m128n128",
                ProjOut::Bf16 => "linear_mxfp8_m128n128_bf",
                ProjOut::Bf16Shared => "linear_mxfp8_m128n128_act_bf",
            };
            g.run(
                kernel,
                self.n.div_ceil(128),
                rows.div_ceil(128),
                256,
                &[xq, xs, &self.w, ws, &y],
                &[self.k, self.n, rows],
            );
        } else if rows > 16 && self.k % 128 == 0 {
            let kernel = match out {
                ProjOut::F32 => "linear_mxfp8_m64n64",
                ProjOut::Bf16 => "linear_mxfp8_m64n64_bf",
                ProjOut::Bf16Shared => "linear_mxfp8_m64n64_act_bf",
            };
            g.run(
                kernel,
                self.n.div_ceil(64),
                rows.div_ceil(64),
                256,
                &[xq, xs, &self.w, ws, &y],
                &[self.k, self.n, rows],
            );
        } else if rows > 4 && self.k % 128 == 0 {
            let kernel = match out {
                ProjOut::F32 => "linear_mxfp8_m16n64",
                ProjOut::Bf16 => "linear_mxfp8_m16n64_bf",
                ProjOut::Bf16Shared => "linear_mxfp8_m16n64_act_bf",
            };
            g.run(
                kernel,
                self.n.div_ceil(64),
                rows.div_ceil(16),
                256,
                &[xq, xs, &self.w, ws, &y],
                &[self.k, self.n, rows],
            );
        } else if rows > 16 {
            let kernel = match out {
                ProjOut::F32 => "linear_mxfp8_m64",
                ProjOut::Bf16 => "linear_mxfp8_m64_bf",
                ProjOut::Bf16Shared => "linear_mxfp8_m64_act_bf",
            };
            g.run(
                kernel,
                self.n.div_ceil(64),
                rows.div_ceil(64),
                256,
                &[xq, xs, &self.w, ws, &y],
                &[self.k, self.n, rows],
            );
        } else {
            let kernel = match out {
                ProjOut::F32 => "linear_mxfp8",
                ProjOut::Bf16 => "linear_mxfp8_bf",
                ProjOut::Bf16Shared => "linear_mxfp8_act_bf",
            };
            g.run(
                kernel,
                self.n.div_ceil(64),
                rows.div_ceil(16),
                256,
                &[xq, xs, &self.w, ws, &y],
                &[self.k, self.n, rows],
            );
        }
        y
    }
    fn apply_rows_out(&self, g: &Gpu, x: &Handle, rows: usize, out: ProjOut) -> Handle {
        if self.s.is_none() {
            return self.dense_out(g, x, rows, out);
        }
        let (xq, xs) = g.pack(x, rows * self.k, None);
        self.apply_packed_mxfp8_out(g, &xq, &xs, rows, out)
    }
    fn apply_rows(&self, g: &Gpu, x: &Handle, rows: usize) -> Handle {
        self.apply_rows_out(g, x, rows, ProjOut::F32)
    }
    #[cfg(test)]
    fn apply(&self, g: &Gpu, x: &Handle, mode: usize, route: Option<&Handle>) -> Handle {
        if self.s.is_none() {
            assert_eq!(mode, 0);
            return self.dense(g, x, 1);
        }
        let (x, xs) = g.pack(x, self.k * if mode == 2 { 10 } else { 1 }, None);
        let batch = if mode == 0 { 1 } else { 10 };
        let y = g.buf(batch * self.n * 4);
        g.run(
            "linear",
            self.n.div_ceil(64),
            batch,
            256,
            &[
                &x,
                &xs,
                &self.w,
                self.s.as_ref().unwrap(),
                route.unwrap_or(&x),
                &y,
            ],
            &[self.k, self.n, mode],
        );
        y
    }
}

// Row offsets address packed activations. Cache positions are session-local.
#[derive(Clone, Copy)]
pub(super) struct ImageGridSlice<'a> {
    pub(super) features: &'a Handle,
    pub(super) start_tok: usize,
    pub(super) cols: usize,
    pub(super) rows: usize,
}

#[derive(Clone, Copy)]
struct Span {
    offset: usize,
    len: usize,
    pos: usize,
}
impl Span {
    fn view(self, h: &Handle, bytes: usize) -> Handle {
        let end = ((self.offset + self.len) * bytes) as u64;
        h.clone()
            .offset_start((self.offset * bytes) as u64)
            .offset_end(h.size_in_used() - end)
    }
}

/// View of a single Sparse (or Draft) Split-IK cache split into an optional
/// immutable shared prefix `[0..prefix_len)` and a mutable private suffix
/// `[prefix_len..capacity)`.
#[derive(Clone, Copy)]
struct SparseCacheRef<'a> {
    prefix: Option<&'a [Handle; 3]>,
    prefix_len: usize,
    priv_cache: &'a [Handle],
}

impl<'a> SparseCacheRef<'a> {
    fn unshared(priv_cache: &'a [Handle]) -> Self {
        Self {
            prefix: None,
            prefix_len: 0,
            priv_cache,
        }
    }

    fn prefix_kv(&self) -> &'a Handle {
        self.prefix.map_or(&self.priv_cache[2], |p| &p[2])
    }

    fn prefix_ptr(&self) -> Option<usize> {
        self.prefix.map(|p| std::ptr::from_ref(p) as usize)
    }
}

/// One ordered segment fed into [`DeviceModel::tap_prefix_segments_bf16_handle`].
pub(crate) enum PrefixSegment<'a> {
    Tokens(&'a [u32]),
    Image {
        patches: &'a [u16],
        patch_width: usize,
        patch_height: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LoadedScope {
    Full,
    /// Full 72-slot LLM (`tok_embeddings`, `layers.0..=71`, `norm`, `output`,
    /// `wide_residual_readout`) without Pixtral vision (`~3.1 GiB`) or MTP
    /// speculative draft weights (`~1.9 GiB`). Supports all text `Session`
    /// operations (`append`, rewind, prefix sharing, E67 learning) while
    /// skipping `draft_cache_fill` and rejecting vision/draft calls cleanly.
    TextOnly,
    Prefix {
        max_slot: usize,
        include_vision: bool,
    },
    VisionOnly,
    Slice {
        min_slot: usize,
        max_slot: usize,
        include_embed: bool,
        include_output: bool,
    },
}

pub struct DeviceModel {
    g: Gpu,
    instance_id: Arc<()>,
    vectors: HashMap<String, Handle>,
    matrices: HashMap<String, Matrix>,
    pub tokenizer: Arc<crate::tiktoken::Tiktoken>,
    loaded_scope: LoadedScope,
    // Declared last so Rust drops `vectors` and `matrices` before reclaiming
    // their CubeCL pool slabs on the allocating stream.
    _cleanup: CudaPoolCleanupGuard,
}

/// Readout `(read_logit_key, norm_weight_key)` for extracting a `[rows, 3072]`
/// BF16 hidden state from the 3-stream wide residual right after physical slot
/// `slot_i` finishes. Uses the next physical slot's learned reader + norm
/// (skipping `E` markers in [`PATTERN`]), or the model's final readout after
/// the last slot.
pub(crate) fn next_readout_keys(slot_i: usize) -> (String, String) {
    if let Some((ns, next_kind, _)) = slots().find(|&(i, _, _)| i > slot_i) {
        let branch = if next_kind == Mixer::Dense {
            "ffn"
        } else {
            "attention"
        };
        (
            format!("layers.{ns}.{branch}_connection.reader.read_logit"),
            format!("layers.{ns}.{branch}_norm.weight"),
        )
    } else {
        (
            "wide_residual_readout.read_logit".to_owned(),
            "norm.weight".to_owned(),
        )
    }
}

fn slot_from_layer_tensor(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("layers.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse::<usize>().ok()
}

fn tensor_needed_for_vision(name: &str) -> bool {
    name.starts_with("vision_encoder.")
        || name.starts_with("patch_merger.")
        || name.starts_with("pre_mm_projector_norm.")
        || name.starts_with("vision_language_adapter.")
}

fn tensor_needed_for_text_only(name: &str) -> bool {
    !tensor_needed_for_vision(name) && !name.starts_with("mtp_")
}

fn tensor_needed_for_prefix(name: &str, max_slot: usize, extra_r: &str, extra_n: &str) -> bool {
    if name == "tok_embeddings.weight"
        || name == "norm.weight"
        || name == "wide_residual_readout.read_logit"
        || name == extra_r
        || name == extra_n
    {
        return true;
    }
    if let Some(s) = slot_from_layer_tensor(name) {
        return s <= max_slot;
    }
    false
}

/// Configure before the first CubeCL CUDA client in a dedicated model host, or
/// attach via [`Loader::from_existing_client`] when an owner process installed
/// CUDA policy at startup before initializing other models (e.g. WeMM / voice).
/// The largest source tensor is a 1.5 GiB BF16 table. Provision the
/// host copy separately from the weight bank and sequence storage.
pub struct Loader {
    gpu: Gpu,
    drain_bounded_uploads: bool,
}
impl Loader {
    pub fn new(device: CudaDevice) -> Result<Self> {
        Self::new_with_upload_limit(
            device,
            NonZeroUsize::new(2usize << 30).expect("non-zero default upload limit"),
        )
    }

    pub fn new_with_upload_limit(
        device: CudaDevice,
        host_upload_bytes: NonZeroUsize,
    ) -> Result<Self> {
        cubecl::cuda::configure_bounded_host_uploads(host_upload_bytes)?;
        Self::from_existing_client(device, true)
    }

    /// Attach to an already-configured CubeCL CUDA client without re-installing
    /// the one-shot host-upload limit. Pass `drain_bounded_uploads = true` only
    /// on the single load that owns completing an active process-wide bounded
    /// host-upload scope; when `false`, `upload_timed` synchronizes after each
    /// dense batch and expert matrix so a later reload still bounds host staging.
    pub fn from_existing_client(device: CudaDevice, drain_bounded_uploads: bool) -> Result<Self> {
        let client = CudaRuntime::client(&device);
        let probe = client.create_from_slice(&[0; 4]);
        client
            .read_one(probe)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(Self {
            gpu: Gpu(client),
            drain_bounded_uploads,
        })
    }
    /// Upload once. Transpose nothing. Scaled projections use the checkpoint
    /// scales. Unscaled projections keep BF16 operands.
    pub fn upload<S: triblespace::prelude::BlobStoreGet + Sync>(
        self,
        source: Nano<S>,
    ) -> Result<DeviceModel> {
        self.upload_timed(source).map(|(model, _)| model)
    }
    /// Upload only the 30-layer Pixtral vision encoder, patch merger, and
    /// vision-language adapter (`~3.27 GiB` VRAM), skipping all LLM weights.
    pub fn upload_vision_only<S: triblespace::prelude::BlobStoreGet + Sync>(
        self,
        source: Nano<S>,
    ) -> Result<DeviceModel> {
        self.upload_vision_only_timed(source).map(|(m, _)| m)
    }

    /// Timed variant of [`Self::upload_vision_only`].
    pub fn upload_vision_only_timed<S: triblespace::prelude::BlobStoreGet + Sync>(
        self,
        source: Nano<S>,
    ) -> Result<(DeviceModel, LoadTiming)> {
        self.upload_inner(source, LoadedScope::VisionOnly)
    }

    /// Upload only the prefix `0..=max_slot` (plus `tok_embeddings` and the
    /// readout norms needed to tap up to `max_slot`), skipping `output.weight`,
    /// `vision_encoder.*`, `mtp_layers.*`, and later layers.
    pub fn upload_prefix<S: triblespace::prelude::BlobStoreGet + Sync>(
        self,
        source: Nano<S>,
        max_slot: usize,
    ) -> Result<DeviceModel> {
        self.upload_prefix_timed(source, max_slot).map(|(m, _)| m)
    }

    /// Timed variant of [`Self::upload_prefix`].
    pub fn upload_prefix_timed<S: triblespace::prelude::BlobStoreGet + Sync>(
        self,
        source: Nano<S>,
        max_slot: usize,
    ) -> Result<(DeviceModel, LoadTiming)> {
        ensure!(
            slots().any(|(i, _, _)| i == max_slot),
            "invalid Nano prefix max_slot {max_slot}"
        );
        self.upload_inner(
            source,
            LoadedScope::Prefix {
                max_slot,
                include_vision: false,
            },
        )
    }

    /// Upload the early prefix `0..=max_slot` PLUS the Pixtral vision encoder
    /// (`vision_encoder.*`, `patch_merger.*`, `vision_language_adapter.*`) for
    /// stateless early-layer multimodal attention probing (`~0.85 GiB` above text prefix).
    pub fn upload_prefix_with_vision<S: triblespace::prelude::BlobStoreGet + Sync>(
        self,
        source: Nano<S>,
        max_slot: usize,
    ) -> Result<DeviceModel> {
        self.upload_prefix_with_vision_timed(source, max_slot)
            .map(|(m, _)| m)
    }

    /// Timed variant of [`Self::upload_prefix_with_vision`].
    pub fn upload_prefix_with_vision_timed<S: triblespace::prelude::BlobStoreGet + Sync>(
        self,
        source: Nano<S>,
        max_slot: usize,
    ) -> Result<(DeviceModel, LoadTiming)> {
        ensure!(
            slots().any(|(i, _, _)| i == max_slot),
            "invalid Nano prefix max_slot {max_slot}"
        );
        self.upload_inner(
            source,
            LoadedScope::Prefix {
                max_slot,
                include_vision: true,
            },
        )
    }

    /// Upload a contiguous physical slot range `min_slot..=max_slot` (optionally
    /// including `tok_embeddings` and/or final `wide_residual_readout` + `norm` + `output`),
    /// enabling bounded-VRAM staged execution of full 95B-A7B Nano without holding all 28 MoE layers at once.
    pub fn upload_slice_timed<S: triblespace::prelude::BlobStoreGet + Sync>(
        self,
        source: Nano<S>,
        min_slot: usize,
        max_slot: usize,
        include_embed: bool,
        include_output: bool,
    ) -> Result<(DeviceModel, LoadTiming)> {
        ensure!(min_slot <= max_slot, "invalid Nano slot slice");
        self.upload_inner(
            source,
            LoadedScope::Slice {
                min_slot,
                max_slot,
                include_embed,
                include_output,
            },
        )
    }

    /// Single-pass parallel streaming upload: each tensor blob is fetched,
    /// BLAKE3-verified, shape-checked, and uploaded to device exactly once.
    pub fn upload_timed<S: triblespace::prelude::BlobStoreGet + Sync>(
        self,
        source: Nano<S>,
    ) -> Result<(DeviceModel, LoadTiming)> {
        self.upload_inner(source, LoadedScope::Full)
    }

    /// Upload the full 72-slot text LLM (`tok_embeddings`, `layers.0..=71`,
    /// readout/norm/`output`), skipping Pixtral vision (`~3.1 GiB`) and MTP
    /// draft (`~1.9 GiB`) weights for bounded-VRAM text-only inference/eval.
    pub fn upload_text_only<S: triblespace::prelude::BlobStoreGet + Sync>(
        self,
        source: Nano<S>,
    ) -> Result<DeviceModel> {
        self.upload_text_only_timed(source).map(|(m, _)| m)
    }

    /// Timed variant of [`Self::upload_text_only`].
    pub fn upload_text_only_timed<S: triblespace::prelude::BlobStoreGet + Sync>(
        self,
        source: Nano<S>,
    ) -> Result<(DeviceModel, LoadTiming)> {
        self.upload_inner(source, LoadedScope::TextOnly)
    }

    fn upload_inner<S: triblespace::prelude::BlobStoreGet + Sync>(
        self,
        source: Nano<S>,
        scope: LoadedScope,
    ) -> Result<(DeviceModel, LoadTiming)> {
        let mut timing = LoadTiming::default();
        let t0 = Instant::now();
        validate_handles(&source.handles)?;
        let extra_readout = match scope {
            LoadedScope::Prefix { max_slot: ms, .. } => Some(next_readout_keys(ms)),
            _ => None,
        };
        let shapes = expected_shapes();
        timing.validate_s = t0.elapsed().as_secs_f64();
        let g = self.gpu;
        let drain_bounded_uploads = self.drain_bounded_uploads;
        let sync_upload_fence = |g: &Gpu| -> Result<()> {
            if !drain_bounded_uploads {
                let probe = g.0.create_from_slice(&[0; 4]);
                g.0.read_one(probe)
                    .map_err(|e| anyhow::anyhow!("sync Nano upload batch: {e:?}"))?;
                // CubeCL stages ordinary host uploads in PendingDropQueue and
                // frees staged bytes on the second flush of the uploading stream.
                g.0.flush()
                    .map_err(|e| anyhow::anyhow!("flush Nano upload drop queue (1/2): {e:?}"))?;
                g.0.flush()
                    .map_err(|e| anyhow::anyhow!("flush Nano upload drop queue (2/2): {e:?}"))?;
            }
            Ok(())
        };
        // Bound before `vectors` and `matrices` so any early `Err` or panic
        // drops uploaded GPU handles first and then reclaims their pool slabs.
        let upload_cleanup = CudaPoolCleanupGuard::new(&g.0);
        let mut vectors = HashMap::new();
        let mut matrices = HashMap::new();
        let Nano {
            store,
            handles,
            tokenizer,
            content_digest: _,
        } = source;

        let load_checked = |name: &str| -> Result<Leaf> {
            let leaf = handles[name]
                .load(&store)
                .with_context(|| format!("load Nano tensor {name}"))?;
            let (ty, dims) = &shapes[name];
            ensure!(
                leaf.elem() == *ty && leaf.dims() == dims.as_slice(),
                "wrong type or shape for {name}"
            );
            Ok(leaf)
        };

        let t_dense = Instant::now();
        let mut big_names: Vec<&str> = Vec::new();
        let mut dense_names: Vec<&str> = Vec::new();
        for name in handles.keys() {
            if name.contains(".experts.") || name.ends_with("qscale_weight") {
                continue;
            }
            match scope {
                LoadedScope::Full => {}
                LoadedScope::TextOnly => {
                    if !tensor_needed_for_text_only(name) {
                        continue;
                    }
                }
                LoadedScope::Prefix {
                    max_slot: ms,
                    include_vision,
                } => {
                    let (er, en) = extra_readout.as_ref().unwrap();
                    let keep = tensor_needed_for_prefix(name, ms, er, en)
                        || (include_vision && tensor_needed_for_vision(name));
                    if !keep {
                        continue;
                    }
                }
                LoadedScope::VisionOnly => {
                    if !tensor_needed_for_vision(name) {
                        continue;
                    }
                }
                LoadedScope::Slice {
                    min_slot,
                    max_slot,
                    include_embed,
                    include_output,
                } => {
                    let keep = (include_embed && name == "tok_embeddings.weight")
                        || (include_output
                            && (name == "output.weight"
                                || name == "norm.weight"
                                || name == "wide_residual_readout.read_logit"))
                        || slot_from_layer_tensor(name)
                            .is_some_and(|s| s >= min_slot && s <= max_slot);
                    if !keep {
                        continue;
                    }
                }
            }
            if name == "tok_embeddings.weight" || name == "output.weight" {
                big_names.push(name.as_str());
            } else {
                dense_names.push(name.as_str());
            }
        }
        dense_names.sort_unstable();
        big_names.sort_unstable();

        let dense_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);
        let handles_ref = &handles;
        let load_ref = &load_checked;
        let mut upload_batch = |batch: &[&str]| -> Result<()> {
            let loaded: Vec<Result<(&str, Leaf, Option<Leaf>)>> = std::thread::scope(|s| {
                let mut workers = Vec::with_capacity(batch.len());
                for &name in batch {
                    workers.push(s.spawn(move || {
                        let leaf = load_ref(name)?;
                        let scale = if let [_, k] = leaf.shape()[..]
                            && k % 32 == 0
                            && name != "tok_embeddings.weight"
                            && let Some(key) = name.strip_suffix(".weight")
                        {
                            let sname = format!("{key}.qscale_weight");
                            if handles_ref.contains_key(&sname) {
                                Some(load_ref(&sname)?)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        Ok((name, leaf, scale))
                    }));
                }
                workers.into_iter().map(|w| w.join().unwrap()).collect()
            });
            for item in loaded {
                let (name, leaf, scale) = item?;
                let h = g.upload(leaf.payload());
                if let [n, k] = leaf.shape()[..]
                    && k % 32 == 0
                    && name != "tok_embeddings.weight"
                {
                    let key = name.strip_suffix(".weight").context("matrix name")?;
                    let (w, s) = if let Some(sc_leaf) = scale {
                        let sc = g.upload(sc_leaf.payload());
                        let (w, s) = g.pack(&h, n * k, Some(&sc));
                        (w, Some(s))
                    } else {
                        (h, None)
                    };
                    matrices.insert(key.to_string(), Matrix { w, s, n, k });
                } else {
                    vectors.insert(name.to_string(), h);
                }
            }
            Ok(())
        };

        for &name in &big_names {
            upload_batch(&[name])?;
            sync_upload_fence(&g)?;
        }
        for batch in dense_names.chunks(dense_threads) {
            upload_batch(batch)?;
            sync_upload_fence(&g)?;
            g.0.memory_cleanup();
        }
        timing.dense_upload_s = t_dense.elapsed().as_secs_f64();

        let expert_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 12))
            .unwrap_or(4);
        // Reuse a single 768 MiB host staging buffer across all 116 expert weight
        // and scale uploads instead of allocating/freeing 46.21875 GiB of glibc slabs.
        let mut expert_prefixes: Vec<String> = match scope {
            LoadedScope::Full | LoadedScope::TextOnly => slots()
                .filter(|&(_, _, e)| e)
                .map(|(i, _, _)| format!("layers.{i}"))
                .collect(),
            LoadedScope::Prefix { max_slot: ms, .. } => slots()
                .filter(|&(i, _, e)| e && i <= ms)
                .map(|(i, _, _)| format!("layers.{i}"))
                .collect(),
            LoadedScope::VisionOnly => Vec::new(),
            LoadedScope::Slice {
                min_slot, max_slot, ..
            } => slots()
                .filter(|&(i, _, e)| e && i >= min_slot && i <= max_slot)
                .map(|(i, _, _)| format!("layers.{i}"))
                .collect(),
        };
        if scope == LoadedScope::Full {
            expert_prefixes.push("mtp_layers.0".to_owned());
        }
        let mut expert_staging = if expert_prefixes.is_empty() {
            Vec::new()
        } else {
            vec![0u8; 512 * (4096 * 768 / 2)]
        };
        for prefix in expert_prefixes {
            for (name, n, k) in [("w1", 4096, 768), ("w2", 768, 4096)] {
                let mut gather_and_upload = |suffix: &str| -> Result<Handle> {
                    let tg = Instant::now();
                    let stride = n * k / if suffix == "weight" { 2 } else { 32 };
                    let bytes = &mut expert_staging[..512 * stride];
                    let experts_per_worker = 512usize.div_ceil(expert_threads);
                    let chunk_bytes = experts_per_worker * stride;
                    let results: Vec<Result<()>> = std::thread::scope(|s| {
                        let mut workers = Vec::new();
                        for (w_idx, dst_group) in bytes.chunks_mut(chunk_bytes).enumerate() {
                            let start_i = w_idx * experts_per_worker;
                            let prefix = &prefix;
                            workers.push(s.spawn(move || {
                                for (local_i, dst) in dst_group.chunks_exact_mut(stride).enumerate() {
                                    let i = start_i + local_i;
                                    let tname = format!("{prefix}.experts.{i}.{name}.{suffix}");
                                    let leaf = load_checked(&tname)?;
                                    ensure!(
                                        leaf.payload().len() == stride,
                                        "unexpected byte length for {tname}"
                                    );
                                    dst.copy_from_slice(leaf.payload());
                                }
                                Ok(())
                            }));
                        }
                        workers.into_iter().map(|w| w.join().unwrap()).collect()
                    });
                    for res in results {
                        res?;
                    }
                    timing.expert_gather_s += tg.elapsed().as_secs_f64();
                    let tu = Instant::now();
                    let h = g.upload(bytes);
                    sync_upload_fence(&g)?;
                    timing.expert_upload_s += tu.elapsed().as_secs_f64();
                    Ok(h)
                };
                matrices.insert(
                    format!("{prefix}.experts.{name}"),
                    Matrix {
                        w: gather_and_upload("weight")?,
                        s: Some(gather_and_upload("weight_scale")?),
                        n,
                        k,
                    },
                );
            }
        }
        drop(expert_staging);
        let t_drain = Instant::now();
        if drain_bounded_uploads {
            g.0.finish_bounded_host_uploads()
                .map_err(|e| anyhow::anyhow!("drain Nano uploads: {e:?}"))?;
        } else {
            sync_upload_fence(&g)?;
        }
        g.0.memory_cleanup();
        timing.drain_s = t_drain.elapsed().as_secs_f64();
        Ok((
            DeviceModel {
                g,
                instance_id: Arc::new(()),
                vectors,
                matrices,
                tokenizer: Arc::new(tokenizer),
                loaded_scope: scope,
                _cleanup: upload_cleanup,
            },
            timing,
        ))
    }
}
impl DeviceModel {
    fn project_rows(&self, key: &str, x: &Handle, rows: usize, relu: bool) -> Handle {
        let out = if relu {
            ProjOut::Bf16Shared
        } else {
            ProjOut::Bf16
        };
        self.matrices[key].apply_rows_out(&self.g, x, rows, out)
    }
    fn project_packed_mxfp8(&self, key: &str, xq: &Handle, xs: &Handle, rows: usize) -> Handle {
        self.matrices[key].apply_packed_mxfp8_out(&self.g, xq, xs, rows, ProjOut::Bf16)
    }
    fn read(&self, x: &Handle, key: &str, norm: &str, rows: usize) -> Handle {
        let y = self.g.buf(rows * 6144);
        self.g.run(
            "read_wide_norm",
            1,
            rows,
            256,
            &[x, &self.vectors[key], &self.vectors[norm], &y],
            &[],
        );
        y
    }
    fn write(&self, x: &Handle, p: &str, y: &Handle, rows: usize) {
        self.g.run(
            "write_wide",
            36,
            rows,
            256,
            &[
                x,
                &self.vectors[&format!("{p}.write_logit")],
                &self.vectors[&format!("{p}.discount.retention_logit")],
                y,
            ],
            &[],
        );
    }
    fn moe(&self, p: &str, shortcut: &Handle, ffn: &Handle, rows: usize) -> Handle {
        self.moe_with_experts(p, shortcut, ffn, rows, None)
    }
    fn moe_with_experts(
        &self,
        p: &str,
        shortcut: &Handle,
        ffn: &Handle,
        rows: usize,
        custom_experts: Option<(&Matrix, &Matrix)>,
    ) -> Handle {
        let g = &self.g;
        let logits = self.matrices[&format!("{p}.gate")].apply_rows(g, shortcut, rows);
        let routes = g.buf(rows * 80);
        g.run(
            "select_route",
            rows,
            1,
            32,
            &[
                &logits,
                &self.vectors[&format!("{p}.router_biases")],
                &routes,
            ],
            &[],
        );
        let x = self.project_rows(
            &format!("{p}.routed_expert_down_proj"),
            shortcut,
            rows,
            false,
        );
        let routed_out = self.routed_with_experts(p, &x, &routes, rows, custom_experts);
        let sum = g.buf(rows * 1536);
        g.run("combine", 3, rows, 256, &[&routed_out, &routes, &sum], &[]);
        let sum = g.norm(
            &sum,
            &self.vectors[&format!("{p}.routed_expert_norm.weight")],
            None,
            768,
            1,
            rows,
        );
        let y = self.project_rows(&format!("{p}.routed_expert_up_proj"), &sum, rows, false);
        let shared = self.project_rows(&format!("{p}.shared_experts.w1"), ffn, rows, true);
        g.add(
            &y,
            &self.project_rows(&format!("{p}.shared_experts.w2"), &shared, rows, false),
            rows * 3072,
        )
    }
    fn routed(&self, p: &str, x: &Handle, routes: &Handle, rows: usize) -> Handle {
        self.routed_with_experts(p, x, routes, rows, None)
    }
    fn routed_with_experts(
        &self,
        p: &str,
        x: &Handle,
        routes: &Handle,
        rows: usize,
        custom_experts: Option<(&Matrix, &Matrix)>,
    ) -> Handle {
        let g = &self.g;
        let offsets = g.buf(1026 * 4);
        let pairs = g.buf(rows * 10 * 4);
        g.run(
            "bucket_routes",
            1,
            1,
            256,
            &[routes, &offsets, &pairs],
            &[rows],
        );
        let max_active = (rows * 10).min(512);
        let (w1, w2) = custom_experts.unwrap_or_else(|| {
            (
                &self.matrices[&format!("{p}.experts.w1")],
                &self.matrices[&format!("{p}.experts.w2")],
            )
        });
        assert_eq!(w1.n % 32, 0);
        let (xq, xs) = g.pack(x, rows * w1.k, None);
        let mq = g.buf(rows * 10 * w1.n);
        let ms = g.buf(rows * 10 * w1.n / 32);
        let out_fp32 = g.buf(rows * 10 * w2.n * 4);
        if (1..=4).contains(&rows) && w1.k % 32 == 0 && w2.k % 32 == 0 {
            g.run(
                "linear_moe_w1_pack_small",
                w1.n / 32,
                max_active,
                256,
                &[
                    &xq,
                    &xs,
                    &w1.w,
                    w1.s.as_ref().unwrap(),
                    &offsets,
                    &pairs,
                    &mq,
                    &ms,
                ],
                &[w1.k, w1.n],
            );
            g.run(
                "linear_moe_w2_small",
                w2.n.div_ceil(8),
                max_active,
                256,
                &[
                    &mq,
                    &ms,
                    &w2.w,
                    w2.s.as_ref().unwrap(),
                    &offsets,
                    &pairs,
                    &out_fp32,
                ],
                &[w2.k, w2.n],
            );
        } else {
            g.run(
                "linear_moe_w1_pack",
                w1.n.div_ceil(64),
                max_active,
                256,
                &[
                    &xq,
                    &xs,
                    &w1.w,
                    w1.s.as_ref().unwrap(),
                    &offsets,
                    &pairs,
                    &mq,
                    &ms,
                ],
                &[w1.k, w1.n],
            );
            g.run(
                "linear_moe_w2",
                w2.n.div_ceil(64),
                max_active,
                256,
                &[
                    &mq,
                    &ms,
                    &w2.w,
                    w2.s.as_ref().unwrap(),
                    &offsets,
                    &pairs,
                    &out_fp32,
                ],
                &[w2.k, w2.n],
            );
        }
        out_fp32
    }
    fn product(
        &self,
        p: &str,
        x: &Handle,
        parts: &[(Span, &[Handle], Option<&[Handle; 4]>)],
        rows: usize,
    ) -> Handle {
        let g = &self.g;
        let proj = |key: &str| self.project_rows(&format!("{p}.{key}"), x, rows, false);
        let w = |key: &str| &self.vectors[&format!("{p}.{key}")];
        let conv = |key: &str, n: usize, i: usize| {
            let y = proj(&format!("w{key}"));
            for &(span, state, ckpt) in parts {
                let rows = span.len;
                let y = span.view(&y, n * 2);
                if let Some(ck) = ckpt {
                    g.run(
                        "conv_batch_ckpt",
                        n / 256,
                        1,
                        256,
                        &[&y, w(&format!("{key}_conv1d.weight")), &state[i], &ck[i]],
                        &[n, rows],
                    );
                } else {
                    g.run(
                        "conv_batch",
                        n / 256,
                        1,
                        256,
                        &[&y, w(&format!("{key}_conv1d.weight")), &state[i]],
                        &[n, rows],
                    );
                }
            }
            y
        };
        let y = g.buf(rows * 3072);
        let cq = conv("q", 3072, 0);
        let ck = conv("k", 9216, 1);
        let cv = conv("v", 4608, 2);
        let wd = proj("w_decay");
        let wb = proj("w_beta");
        let wg = proj("wo_gate");
        for &(span, state, ckpt) in parts {
            let rows = span.len;
            let cq = span.view(&cq, 6144);
            let ck = span.view(&ck, 18432);
            let cv = span.view(&cv, 9216);
            let wd = span.view(&wd, 48);
            let wb = span.view(&wb, 144);
            let wg = span.view(&wg, 3072);
            let y = span.view(&y, 3072);
            if let Some(cp) = ckpt {
                g.run(
                    "product_ckpt",
                    192,
                    1,
                    256,
                    &[
                        &cq,
                        &ck,
                        &cv,
                        &wd,
                        &wb,
                        w("decay.A_log"),
                        w("decay.dt_bias"),
                        &wg,
                        &state[3],
                        &cp[3],
                        &y,
                    ],
                    &[rows],
                );
            } else if rows >= 16 {
                g.run(
                    "product_prefill",
                    48,
                    1,
                    512,
                    &[
                        &cq,
                        &ck,
                        &cv,
                        &wd,
                        &wb,
                        w("decay.A_log"),
                        w("decay.dt_bias"),
                        &wg,
                        &state[3],
                        &y,
                    ],
                    &[rows],
                );
            } else {
                g.run(
                    "product",
                    192,
                    1,
                    256,
                    &[
                        &cq,
                        &ck,
                        &cv,
                        &wd,
                        &wb,
                        w("decay.A_log"),
                        w("decay.dt_bias"),
                        &wg,
                        &state[3],
                        &y,
                    ],
                    &[rows],
                );
            }
        }
        let y = g.norm(&y, w("o_norm.weight"), None, 64, 24, rows);
        self.project_rows(&format!("{p}.wo"), &y, rows, false)
    }
    fn sparse_cache_only(
        &self,
        p: &str,
        x: &Handle,
        parts: &[(Span, SparseCacheRef<'_>)],
        rows: usize,
    ) {
        let packed = self.g.pack(x, rows * 3072, None);
        self.sparse_cache_only_with_packed(p, x, &packed, parts, rows);
    }
    fn sparse_cache_only_with_packed(
        &self,
        p: &str,
        x: &Handle,
        packed: &(Handle, Handle),
        parts: &[(Span, SparseCacheRef<'_>)],
        rows: usize,
    ) {
        let g = &self.g;
        let draft = usize::from(p == "mtp_layers.0.attention");
        let ik = g.norm(
            &self.project_rows(&format!("{p}.indexer.wk"), x, rows, false),
            &self.vectors[&format!("{p}.indexer.k_norm.weight")],
            Some(&self.vectors[&format!("{p}.indexer.k_norm.bias")]),
            128,
            1,
            rows,
        );
        let k = self.project_packed_mxfp8(&format!("{p}.wk"), &packed.0, &packed.1, rows);
        let v = self.project_packed_mxfp8(&format!("{p}.wv"), &packed.0, &packed.1, rows);
        for &(span, cache) in parts {
            assert!(
                span.pos >= cache.prefix_len,
                "cannot overwrite immutable shared prefix row {} < {}",
                span.pos,
                cache.prefix_len
            );
            let local_pos = span.pos - cache.prefix_len;
            g.run(
                "cache_row",
                5,
                span.len,
                32,
                &[
                    &span.view(&k, 512),
                    &span.view(&v, 512),
                    &span.view(&ik, 256),
                    &cache.priv_cache[0],
                    &cache.priv_cache[1],
                    &cache.priv_cache[2],
                ],
                &[local_pos, draft],
            );
        }
    }
    fn sparse(
        &self,
        p: &str,
        x: &Handle,
        parts: &[(Span, SparseCacheRef<'_>)],
        score_cap: usize,
        rows: usize,
    ) -> Handle {
        let g = &self.g;
        let draft = usize::from(p == "mtp_layers.0.attention");
        let packed = g.pack(x, rows * 3072, None);
        self.sparse_cache_only_with_packed(p, x, &packed, parts, rows);
        let wq = self.project_packed_mxfp8(&format!("{p}.wq"), &packed.0, &packed.1, rows);
        let y = g.buf(rows * 8192);

        // Identify multi-resident batches sharing an immutable prefix (`Arc::ptr_eq`,
        // `len <= SPARSE_SCORE_SUBBATCH`, `pos + len > 2048`) so `index_scores_tc`
        // reads the shared `ik_code + ik_scale` once from DRAM across the whole group.
        let mut batched_groups: Vec<Vec<usize>> = Vec::new();
        let mut in_batch = vec![false; parts.len()];
        let mut by_prefix: Vec<(usize, Vec<usize>)> = Vec::new();
        for (idx, &(span, cache)) in parts.iter().enumerate() {
            if span.pos + span.len > 2048
                && span.len <= SPARSE_SCORE_SUBBATCH
                && cache.prefix_len > 0
            {
                if let Some(ptr) = cache.prefix_ptr() {
                    if let Some((_, list)) = by_prefix.iter_mut().find(|(k, _)| *k == ptr) {
                        list.push(idx);
                    } else {
                        by_prefix.push((ptr, vec![idx]));
                    }
                }
            }
        }
        for (_, list) in by_prefix {
            if list.len() < 2 {
                continue;
            }
            let mut cur = Vec::new();
            let mut cur_rows = 0usize;
            for idx in list {
                let len = parts[idx].0.len;
                if !cur.is_empty() && cur_rows + len > SPARSE_SCORE_SUBBATCH {
                    if cur.len() >= 2 {
                        for &i in &cur {
                            in_batch[i] = true;
                        }
                        batched_groups.push(std::mem::take(&mut cur));
                    } else {
                        cur.clear();
                    }
                    cur_rows = 0;
                }
                cur.push(idx);
                cur_rows += len;
            }
            if cur.len() >= 2 {
                for &i in &cur {
                    in_batch[i] = true;
                }
                batched_groups.push(cur);
            }
        }

        let score_cap_aligned = score_cap.next_multiple_of(8);
        let index = parts.iter().any(|(s, _)| s.pos + s.len > 2048).then(|| {
            let iq = self.project_rows(
                &format!("{p}.indexer.wq_b"),
                &g.norm(
                    x,
                    &self.vectors[&format!("{p}.indexer.q_input_norm.weight")],
                    Some(&self.vectors[&format!("{p}.indexer.q_input_norm.bias")]),
                    3072,
                    1,
                    rows,
                ),
                rows,
                false,
            );
            let wp = self.project_rows(&format!("{p}.indexer.weights_proj"), x, rows, false);
            let q_code = g.buf(rows * 512);
            let qw = g.buf(rows * 16);
            g.run(
                "pack_index_q",
                (rows * 4).div_ceil(8),
                1,
                256,
                &[&iq, &wp, &q_code, &qw],
                &[rows * 4],
            );
            let max_single = parts
                .iter()
                .map(|(s, _)| s.len)
                .max()
                .unwrap_or(0)
                .min(SPARSE_SCORE_SUBBATCH);
            let max_group = batched_groups
                .iter()
                .map(|grp| grp.iter().map(|&i| parts[i].0.len).sum::<usize>())
                .max()
                .unwrap_or(0);
            let max_s = max_single.max(max_group).min(SPARSE_SCORE_SUBBATCH).max(1);
            let (scores_hi, scores_lo) = g.split_scores(max_s, score_cap_aligned);
            (q_code, qw, scores_hi, scores_lo)
        });

        // 1. Batched shared-prefix groups: ONE DRAM pass over shared `ik_code/ik_scale`
        //    per group, then per-resident private suffix scoring, choose, and split attend.
        for grp in &batched_groups {
            let (q_code, qw, scores_hi, scores_lo) = index.as_ref().unwrap();
            let prefix = parts[grp[0]].1.prefix.unwrap();
            let prefix_len = parts[grp[0]].1.prefix_len;
            let batch_rows: usize = grp.iter().map(|&i| parts[i].0.len).sum();
            let batch_stride = grp
                .iter()
                .map(|&i| parts[i].0.pos + parts[i].0.len)
                .max()
                .unwrap()
                .next_multiple_of(8);
            let plane_bytes = batch_rows * batch_stride * 2;
            let batch_hi = scores_hi
                .clone()
                .offset_end(scores_hi.size_in_used() - plane_bytes as u64);
            let batch_lo = scores_lo
                .clone()
                .offset_end(scores_lo.size_in_used() - plane_bytes as u64);

            // Fast zero-copy check when all group spans are contiguous in `q_code/qw`.
            let first_off = parts[grp[0]].0.offset;
            let mut expected_off = first_off;
            let mut contiguous = true;
            for &i in grp {
                if parts[i].0.offset != expected_off {
                    contiguous = false;
                    break;
                }
                expected_off += parts[i].0.len;
            }
            let (grp_qc, grp_qw) = if contiguous {
                let sp = Span {
                    offset: first_off,
                    len: batch_rows,
                    pos: 0,
                };
                (sp.view(q_code, 512), sp.view(qw, 16))
            } else {
                let gqc = g.buf(batch_rows * 512);
                let gqw = g.buf(batch_rows * 16);
                let mut r_dst = 0usize;
                for &i in grp {
                    let sp = parts[i].0;
                    g.copy_bytes_range(q_code, sp.offset * 512, &gqc, r_dst * 512, sp.len * 512);
                    g.copy_bytes_range(qw, sp.offset * 16, &gqw, r_dst * 16, sp.len * 16);
                    r_dst += sp.len;
                }
                (gqc, gqw)
            };

            g.index_scores(
                &grp_qc,
                &grp_qw,
                &prefix[0],
                &prefix[1],
                &batch_hi,
                &batch_lo,
                prefix_len,
                batch_stride,
                batch_rows,
                0,
                0,
                prefix_len,
            );

            let mut r_base = 0usize;
            for &i in grp {
                let (span, cache) = parts[i];
                let s = span.len;
                let row_pitch = batch_stride * 2;
                let row_hi = batch_hi
                    .clone()
                    .offset_start((r_base * row_pitch) as u64)
                    .offset_end(batch_hi.size_in_used() - ((r_base + s) * row_pitch) as u64);
                let row_lo = batch_lo
                    .clone()
                    .offset_start((r_base * row_pitch) as u64)
                    .offset_end(batch_lo.size_in_used() - ((r_base + s) * row_pitch) as u64);
                let qc_i = span.view(q_code, 512);
                let qw_i = span.view(qw, 16);
                let priv_len = span.pos + s - prefix_len;
                g.index_scores(
                    &qc_i,
                    &qw_i,
                    &cache.priv_cache[0],
                    &cache.priv_cache[1],
                    &row_hi,
                    &row_lo,
                    span.pos,
                    batch_stride,
                    s,
                    0,
                    prefix_len,
                    priv_len,
                );
                let ids = g.buf(s * 2048 * 4);
                g.choose(&row_hi, &row_lo, &ids, span.pos, batch_stride, s);
                let wq_i = span.view(&wq, 8192);
                let y_i = span.view(&y, 8192);
                if s >= 8 {
                    g.run(
                        "attend_mqa8",
                        2,
                        s,
                        256,
                        &[&wq_i, cache.prefix_kv(), &cache.priv_cache[2], &ids, &y_i],
                        &[span.pos, draft, 1, 0, prefix_len],
                    );
                } else {
                    g.run(
                        "attend",
                        16,
                        s,
                        256,
                        &[&wq_i, cache.prefix_kv(), &cache.priv_cache[2], &ids, &y_i],
                        &[span.pos, draft, 1, 0, prefix_len],
                    );
                }
                r_base += s;
            }
        }

        // 2. Remaining sessions (short context <= 2048, unshared, solo shared, or long prefill).
        for (idx, &(span, cache)) in parts.iter().enumerate() {
            if in_batch[idx] {
                continue;
            }
            let start_pos = span.pos;
            let rows = span.len;
            let wq = span.view(&wq, 8192);
            let y = span.view(&y, 8192);
            let (ik_code, ik_scale, kv) = (
                &cache.priv_cache[0],
                &cache.priv_cache[1],
                &cache.priv_cache[2],
            );
            let prefix_kv = cache.prefix_kv();
            let prefix_len = cache.prefix_len;
            if start_pos + rows <= 2048 {
                if rows >= 8 {
                    g.run(
                        "attend_mqa8",
                        2,
                        rows,
                        256,
                        &[&wq, prefix_kv, kv, kv, &y],
                        &[start_pos, draft, 0, 0, prefix_len],
                    );
                } else {
                    g.run(
                        "attend",
                        16,
                        rows,
                        256,
                        &[&wq, prefix_kv, kv, kv, &y],
                        &[start_pos, draft, 0, 0, prefix_len],
                    );
                }
                continue;
            }
            let (q_code, qw, scores_hi, scores_lo) = index.as_ref().unwrap();
            let q_code = span.view(q_code, 512);
            let qw = span.view(qw, 16);
            let mut off = 0;
            while off < rows {
                let s = (rows - off).min(SPARSE_SCORE_SUBBATCH);
                let valid_len = start_pos + off + s;
                let stride = valid_len.next_multiple_of(8);
                let ids = g.buf(s * 2048 * 4);
                if let Some(pref) = cache.prefix {
                    if prefix_len > 0 {
                        g.index_scores(
                            &q_code,
                            &qw,
                            &pref[0],
                            &pref[1],
                            scores_hi,
                            scores_lo,
                            prefix_len,
                            stride,
                            s,
                            off,
                            0,
                            prefix_len,
                        );
                    }
                    let priv_len = valid_len - prefix_len;
                    g.index_scores(
                        &q_code,
                        &qw,
                        ik_code,
                        ik_scale,
                        scores_hi,
                        scores_lo,
                        start_pos + off,
                        stride,
                        s,
                        off,
                        prefix_len,
                        priv_len,
                    );
                } else {
                    g.index_scores(
                        &q_code,
                        &qw,
                        ik_code,
                        ik_scale,
                        scores_hi,
                        scores_lo,
                        start_pos + off,
                        stride,
                        s,
                        off,
                        0,
                        valid_len,
                    );
                }
                g.choose(scores_hi, scores_lo, &ids, start_pos + off, stride, s);
                if s >= 8 {
                    g.run(
                        "attend_mqa8",
                        2,
                        s,
                        256,
                        &[&wq, prefix_kv, kv, &ids, &y],
                        &[start_pos + off, draft, 1, off, prefix_len],
                    );
                } else {
                    g.run(
                        "attend",
                        16,
                        s,
                        256,
                        &[&wq, prefix_kv, kv, &ids, &y],
                        &[start_pos + off, draft, 1, off, prefix_len],
                    );
                }
                off += s;
            }
        }
        self.project_rows(&format!("{p}.wo"), &y, rows, false)
    }
    fn alloc_sparse_cache(&self, rows: usize, draft: bool) -> [Handle; 3] {
        let rows = rows.max(1);
        [
            self.g.persistent(rows * 128),
            self.g.persistent(rows * 4),
            self.g.persistent(rows * if draft { 1024 } else { 528 }),
        ]
    }
    fn copy_sparse_prefix(
        &self,
        cache: SparseCacheRef<'_>,
        total_rows: usize,
        draft: bool,
    ) -> [Handle; 3] {
        let kv_row = if draft { 1024 } else { 528 };
        let dst = self.alloc_sparse_cache(total_rows, draft);
        let row_bytes = [128usize, 4, kv_row];
        let pref_rows = cache.prefix_len.min(total_rows);
        if let Some(pref) = cache.prefix {
            if pref_rows > 0 {
                for (k, &rb) in row_bytes.iter().enumerate() {
                    self.g
                        .copy_bytes_range(&pref[k], 0, &dst[k], 0, pref_rows * rb);
                }
            }
        }
        let priv_rows = total_rows.saturating_sub(pref_rows);
        if priv_rows > 0 {
            for (k, &rb) in row_bytes.iter().enumerate() {
                self.g.copy_bytes_range(
                    &cache.priv_cache[k],
                    0,
                    &dst[k],
                    pref_rows * rb,
                    priv_rows * rb,
                );
            }
        }
        dst
    }
    fn alloc_state(&self, sparse_rows: usize) -> Vec<Vec<Handle>> {
        slots()
            .map(|(_, kind, _)| match kind {
                Mixer::Product => GDP_STATE_BYTES
                    .map(|size| self.g.upload(&vec![0; size]))
                    .to_vec(),
                Mixer::Sparse => self.alloc_sparse_cache(sparse_rows, false).to_vec(),
                Mixer::Dense => vec![],
            })
            .collect()
    }
    fn alloc_state_from_rewind(&self, sparse_rows: usize, ckpt: &RewindCheckpoint) -> Vec<Vec<Handle>> {
        let mut gdp_idx = 0usize;
        slots()
            .map(|(_, kind, _)| match kind {
                Mixer::Product => {
                    let mut v = Vec::with_capacity(GDP_STATE_BYTES.len());
                    for _ in &GDP_STATE_BYTES {
                        v.push(self.g.upload(&ckpt.gdp[gdp_idx]));
                        gdp_idx += 1;
                    }
                    v
                }
                Mixer::Sparse => self.alloc_sparse_cache(sparse_rows, false).to_vec(),
                Mixer::Dense => vec![],
            })
            .collect()
    }
    /// Release any idle buffers held by CubeCL's exclusive memory pool back to CUDA
    /// across this model's allocating stream and the calling stream.
    pub fn memory_cleanup(&self) {
        self._cleanup.cleanup_now();
    }

    /// Current CubeCL pool `(bytes_in_use, bytes_reserved)` on the calling thread's stream.
    pub fn memory_usage_bytes(&self) -> Result<(u64, u64)> {
        let u = self
            .g
            .0
            .memory_usage()
            .map_err(|e| anyhow::anyhow!("memory_usage: {e:?}"))?;
        Ok((u.bytes_in_use, u.bytes_reserved))
    }

    pub fn session(&self, capacity: usize) -> Result<Session<&Self>> {
        ensure!(self.supports_text_session(), "partial Nano DeviceModel ({:?}) does not support full sessions", self.loaded_scope);
        ensure!(
            (1..=CONTEXT).contains(&capacity),
            "invalid sequence capacity"
        );
        let priv_rows = initial_priv_rows(capacity);
        Ok(Session {
            state: self.alloc_state(priv_rows),
            draft_cache: self.alloc_sparse_cache(priv_rows, true),
            model: self,
            pos: 0,
            last: None,
            capacity,
            prefix: None,
            priv_sparse_rows: priv_rows,
            priv_draft_rows: priv_rows,
            spec_ckpts: None,
            pending: None,
            learned_e67: None,
            steer: None,
            first_steered_pos: None,
            _cleanup: CudaPoolCleanupGuard::new(&self.g.0),
        })
    }
    /// Create a session directly adopting an immutable [`SharedPrefix`] without
    /// allocating a full-capacity temporary sparse KV cache.
    pub fn session_from_prefix(
        &self,
        capacity: usize,
        prefix: &SharedPrefix,
    ) -> Result<Session<&Self>> {
        ensure!(self.supports_text_session(), "partial Nano DeviceModel ({:?}) does not support full sessions", self.loaded_scope);
        ensure!(
            (1..=CONTEXT).contains(&capacity),
            "invalid sequence capacity"
        );
        ensure!(
            Arc::ptr_eq(&self.instance_id, &prefix.0.model_id),
            "shared prefix belongs to a different Nano DeviceModel"
        );
        ensure!(
            prefix.0.pos <= capacity,
            "shared prefix length {} exceeds session capacity {capacity}",
            prefix.0.pos
        );
        let priv_sparse_rows = initial_priv_rows(capacity - prefix.0.pos);
        let draft_prefix_len = prefix.0.pos.saturating_sub(1);
        let priv_draft_rows = initial_priv_rows(capacity - draft_prefix_len);
        Ok(Session {
            state: self.alloc_state_from_rewind(priv_sparse_rows, &prefix.0.rewind),
            draft_cache: self.alloc_sparse_cache(priv_draft_rows, true),
            model: self,
            pos: prefix.0.pos,
            last: Some(self.g.upload(&prefix.0.rewind.last)),
            capacity,
            prefix: Some(prefix.clone()),
            priv_sparse_rows,
            priv_draft_rows,
            spec_ckpts: None,
            pending: None,
            learned_e67: None,
            steer: None,
            first_steered_pos: None,
            _cleanup: CudaPoolCleanupGuard::new(&self.g.0),
        })
    }
    /// Create a `'static + Send` session backed by a shared `Arc<DeviceModel>`.
    pub fn owned_session(self: &Arc<Self>, capacity: usize) -> Result<Session<Arc<Self>>> {
        ensure!(self.supports_text_session(), "partial Nano DeviceModel ({:?}) does not support full sessions", self.loaded_scope);
        ensure!(
            (1..=CONTEXT).contains(&capacity),
            "invalid sequence capacity"
        );
        let priv_rows = initial_priv_rows(capacity);
        Ok(Session {
            state: self.alloc_state(priv_rows),
            draft_cache: self.alloc_sparse_cache(priv_rows, true),
            model: Arc::clone(self),
            pos: 0,
            last: None,
            capacity,
            prefix: None,
            priv_sparse_rows: priv_rows,
            priv_draft_rows: priv_rows,
            spec_ckpts: None,
            pending: None,
            learned_e67: None,
            steer: None,
            first_steered_pos: None,
            _cleanup: CudaPoolCleanupGuard::new(&self.g.0),
        })
    }
    /// Create a `'static + Send` session directly adopting an immutable
    /// [`SharedPrefix`] without allocating a full-capacity temporary sparse cache.
    pub fn owned_session_from_prefix(
        self: &Arc<Self>,
        capacity: usize,
        prefix: &SharedPrefix,
    ) -> Result<Session<Arc<Self>>> {
        ensure!(self.supports_text_session(), "partial Nano DeviceModel ({:?}) does not support full sessions", self.loaded_scope);
        ensure!(
            (1..=CONTEXT).contains(&capacity),
            "invalid sequence capacity"
        );
        ensure!(
            Arc::ptr_eq(&self.instance_id, &prefix.0.model_id),
            "shared prefix belongs to a different Nano DeviceModel"
        );
        ensure!(
            prefix.0.pos <= capacity,
            "shared prefix length {} exceeds session capacity {capacity}",
            prefix.0.pos
        );
        let priv_sparse_rows = initial_priv_rows(capacity - prefix.0.pos);
        let draft_prefix_len = prefix.0.pos.saturating_sub(1);
        let priv_draft_rows = initial_priv_rows(capacity - draft_prefix_len);
        Ok(Session {
            state: self.alloc_state_from_rewind(priv_sparse_rows, &prefix.0.rewind),
            draft_cache: self.alloc_sparse_cache(priv_draft_rows, true),
            model: Arc::clone(self),
            pos: prefix.0.pos,
            last: Some(self.g.upload(&prefix.0.rewind.last)),
            capacity,
            prefix: Some(prefix.clone()),
            priv_sparse_rows,
            priv_draft_rows,
            spec_ckpts: None,
            pending: None,
            learned_e67: None,
            steer: None,
            first_steered_pos: None,
            _cleanup: CudaPoolCleanupGuard::new(&self.g.0),
        })
    }
}

struct SharedPrefixInner {
    model_id: Arc<()>,
    pos: usize,
    /// Per-layer immutable Split-IK caches indexed by slot order (`Some` for the 8 Sparse layers).
    sparse: Vec<Option<[Handle; 3]>>,
    /// Immutable Draft Split-IK cache `[0..pos - 1)` (`None` when `pos == 1`).
    draft: Option<[Handle; 3]>,
    /// Host-RAM snapshot of the 32 Product (GDP) states + `last` hidden row (`27.1 MiB`).
    rewind: RewindCheckpoint,
    // Declared last so `sparse` and `draft` drop before reclaiming pool slabs.
    _cleanup: CudaPoolCleanupGuard,
}

/// Immutable, `Arc`-shared prefix snapshot of a Nano session at position `pos >= 1`:
/// owns exact-sized device Split-IK KV slabs (`8` Sparse target layers `[0..pos)` plus
/// `1` Draft layer `[0..pos - 1)`) independently of the seeder session, alongside a
/// host-RAM [`RewindCheckpoint`] (`27.1 MiB`) used to initialize each adopter's private
/// per-session Product (GDP) state.
#[derive(Clone)]
pub struct SharedPrefix(Arc<SharedPrefixInner>);

impl SharedPrefix {
    /// Frozen target token count `[0..pos)` (`>= 1`).
    pub fn position(&self) -> usize {
        self.0.pos
    }

    /// Frozen draft token count `[0..pos - 1)`.
    pub fn draft_position(&self) -> usize {
        self.0.pos.saturating_sub(1)
    }

    /// Exact device VRAM bytes required for a shared prefix of `pos` target tokens
    /// (`8` Sparse layers `[0..pos)` plus `1` Draft layer `[0..pos.saturating_sub(1))`).
    pub fn device_bytes_for_position(pos: usize) -> usize {
        let sparse_bytes = 8 * pos * (128 + 4 + 528);
        let draft_rows = pos.saturating_sub(1);
        let draft_bytes = draft_rows * (128 + 4 + 1024);
        sparse_bytes + draft_bytes
    }

    /// Exact device VRAM bytes held by this shared prefix (8 Sparse + 1 Draft Split-IK slabs).
    pub fn device_bytes(&self) -> usize {
        Self::device_bytes_for_position(self.0.pos)
    }

    /// Exact host-RAM bytes held by the embedded Product+last checkpoint (`28,416,000` B).
    pub fn host_bytes(&self) -> usize {
        self.0.rewind.byte_len()
    }

    /// Whether two handles reference the exact same underlying device prefix.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Post-FFN slot 39, contiguous `[3, 3072]` BF16, owned by this request.
pub struct CapturedRow {
    pub position: usize,
    pub data: Handle,
}

struct PendingSpeculative {
    emb: Handle,
    target_h: Handle,
    len: usize,
    first_steered_rel: Option<usize>,
}

/// Host-side snapshot of Mistral 5 Nano's recurrent state at position `pos`:
/// all 32 Product (GDP) layers' 4 buffers (`28,409,856` bytes) plus `Session.last`
/// (`6,144` bytes BF16 hidden row used by `draft_cache_fill` for row `pos - 1`),
/// totaling `28,416,000` bytes (`27.1 MiB`) in host RAM with zero GPU VRAM cost.
///
/// Valid only for same-session rewind to `ckpt.pos <= session.position()` while
/// the session's append-only Sparse KV (`[0, pos)`) and Draft KV (`[0, pos - 1)`)
/// caches remain intact and no earlier rewind has overwritten rows `< ckpt.pos`.
#[derive(Clone)]
pub struct RewindCheckpoint {
    pos: usize,
    gdp: Vec<Vec<u8>>,
    last: Vec<u8>,
    first_steered_pos: Option<usize>,
}

impl RewindCheckpoint {
    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn byte_len(&self) -> usize {
        self.gdp.iter().map(Vec::len).sum::<usize>() + self.last.len()
    }
}

pub struct Session<M: Deref<Target = DeviceModel>> {
    model: M,
    state: Vec<Vec<Handle>>,
    pos: usize,
    last: Option<Handle>,
    draft_cache: [Handle; 3],
    capacity: usize,
    prefix: Option<SharedPrefix>,
    priv_sparse_rows: usize,
    priv_draft_rows: usize,
    /// Lazily allocated 4-slot GDP checkpoints per Product layer (`108.375 MiB` total).
    spec_ckpts: Option<Vec<Option<[Handle; 4]>>>,
    pending: Option<PendingSpeculative>,
    learned_e67: Option<learn::NanoLearnedE67>,
    steer: Option<steer::DeviceSteer>,
    first_steered_pos: Option<usize>,
    // Declared last so every session GPU handle (`state`, `draft_cache`, `prefix`,
    // `spec_ckpts`, `last`, `pending`) drops before reclaiming pool slabs.
    _cleanup: CudaPoolCleanupGuard,
}
impl<M: Deref<Target = DeviceModel>> Session<M> {
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Target token length currently backed by an immutable [`SharedPrefix`] (`0` if unshared).
    pub fn shared_prefix_position(&self) -> usize {
        self.prefix.as_ref().map_or(0, SharedPrefix::position)
    }

    fn draft_prefix_len(&self) -> usize {
        self.prefix.as_ref().map_or(0, SharedPrefix::draft_position)
    }

    fn sparse_cache_ref(&self, layer_idx: usize) -> SparseCacheRef<'_> {
        match self.prefix.as_ref() {
            Some(pref) => SparseCacheRef {
                prefix: pref.0.sparse[layer_idx].as_ref(),
                prefix_len: pref.0.pos,
                priv_cache: self.state[layer_idx].as_slice(),
            },
            None => SparseCacheRef::unshared(self.state[layer_idx].as_slice()),
        }
    }

    fn draft_cache_ref(&self) -> SparseCacheRef<'_> {
        match self.prefix.as_ref() {
            Some(pref) => SparseCacheRef {
                prefix: pref.0.draft.as_ref(),
                prefix_len: pref.draft_position(),
                priv_cache: self.draft_cache.as_slice(),
            },
            None => SparseCacheRef::unshared(self.draft_cache.as_slice()),
        }
    }

    /// Exact device VRAM bytes allocated for this session's private Sparse+Draft suffix slabs.
    pub fn private_kv_bytes(&self) -> usize {
        8 * self.priv_sparse_rows * (128 + 4 + 528) + self.priv_draft_rows * (128 + 4 + 1024)
    }

    /// Exact device VRAM bytes allocated for this session's private 32 Product (GDP) buffers.
    pub fn product_state_bytes(&self) -> usize {
        32 * GDP_STATE_BYTES.iter().sum::<usize>()
    }

    /// Grow the 8 private target Sparse Split-IK slabs layer-by-layer when incoming
    /// writes exceed `self.priv_sparse_rows`, preserving `[0..pos - prefix_len)` bit-exact
    /// and releasing each replaced slab back to CUDA before allocating the next layer.
    fn ensure_private_sparse_rows(&mut self, needed: usize) {
        if needed <= self.priv_sparse_rows {
            return;
        }
        let m = &*self.model;
        let pref_len = self.shared_prefix_position();
        let max_rows = (self.capacity - pref_len).max(1);
        let new_rows = next_priv_rows(self.priv_sparse_rows, needed, max_rows);
        let copy_rows = self.pos.saturating_sub(pref_len);
        let row_bytes = [128usize, 4, 528];
        for (layer_idx, (_, kind, _)) in slots().enumerate() {
            if kind == Mixer::Sparse {
                let dst = m.alloc_sparse_cache(new_rows, false);
                if copy_rows > 0 {
                    for (k, &rb) in row_bytes.iter().enumerate() {
                        m.g.copy_bytes_range(
                            &self.state[layer_idx][k],
                            0,
                            &dst[k],
                            0,
                            copy_rows * rb,
                        );
                    }
                }
                self.state[layer_idx] = dst.to_vec();
                m.g.0.memory_cleanup();
            }
        }
        self.priv_sparse_rows = new_rows;
    }

    /// Grow the private Draft Split-IK slab when incoming writes exceed `self.priv_draft_rows`,
    /// preserving `[0..pos.saturating_sub(1) - draft_prefix_len)` bit-exact.
    fn ensure_private_draft_rows(&mut self, needed: usize) {
        if needed <= self.priv_draft_rows {
            return;
        }
        let m = &*self.model;
        let draft_pref = self.draft_prefix_len();
        let max_rows = (self.capacity - draft_pref).max(1);
        let new_rows = next_priv_rows(self.priv_draft_rows, needed, max_rows);
        let copy_rows = self.pos.saturating_sub(1).saturating_sub(draft_pref);
        let row_bytes = [128usize, 4, 1024];
        let dst = m.alloc_sparse_cache(new_rows, true);
        if copy_rows > 0 {
            for (k, &rb) in row_bytes.iter().enumerate() {
                m.g.copy_bytes_range(&self.draft_cache[k], 0, &dst[k], 0, copy_rows * rb);
            }
        }
        self.draft_cache = dst;
        m.g.0.memory_cleanup();
        self.priv_draft_rows = new_rows;
    }

    /// Freeze `[0..self.pos)` into an immutable [`SharedPrefix`] on device (`8` Sparse
    /// caches `[0..pos)` + `1` Draft cache `[0..pos - 1)` + host-RAM Product+last
    /// checkpoint) and re-bind `self` onto that shared prefix with a trimmed private
    /// suffix `(capacity - pos).max(1)`, preserving net VRAM for the seeder while
    /// enabling O(1) cross-resident adoption and batched shared-prefix sparse indexing.
    pub fn seal_prefix(&mut self) -> Result<SharedPrefix> {
        ensure!(
            self.pending.is_none(),
            "cannot seal shared prefix with uncommitted speculative batch"
        );
        ensure!(
            !self.has_mutated_weights(),
            "cannot seal shared prefix from a mutated learning session"
        );
        ensure!(
            !self.has_steered_history() && !self.has_active_steer(),
            "cannot seal shared prefix from a steered session (active={}, first_steered_pos={:?})",
            self.has_active_steer(),
            self.first_steered_pos
        );
        ensure!(
            self.pos > 0,
            "cannot seal shared prefix at position 0"
        );
        if let Some(existing) = &self.prefix {
            if existing.0.pos == self.pos {
                return Ok(existing.clone());
            }
        }
        enum OldPrefix {
            None,
            Unique(SharedPrefixInner),
            Shared(Arc<SharedPrefixInner>),
        }
        let rewind = self.capture_rewind()?;
        let m = &*self.model;
        let draft_rows = self.pos.saturating_sub(1);
        let priv_sparse_rows = initial_priv_rows(self.capacity - self.pos);
        let priv_draft_rows = initial_priv_rows(self.capacity - draft_rows);
        // Take ownership of `self.prefix` up front: when `self` is the sole holder of the
        // previous prefix (e.g. after LRU eviction before a nested reseal), unwrap it so
        // each old prefix slab drops inside the same layer loop before the next layer allocates.
        let mut old_prefix = match self.prefix.take() {
            None => OldPrefix::None,
            Some(pref) => match Arc::try_unwrap(pref.0) {
                Ok(inner) => OldPrefix::Unique(inner),
                Err(arc) => OldPrefix::Shared(arc),
            },
        };
        let mut sparse = Vec::with_capacity(self.state.len());
        for (layer_idx, (_, kind, _)) in slots().enumerate() {
            if kind == Mixer::Sparse {
                let cache_ref = match &old_prefix {
                    OldPrefix::None => SparseCacheRef::unshared(self.state[layer_idx].as_slice()),
                    OldPrefix::Unique(inner) => SparseCacheRef {
                        prefix: inner.sparse[layer_idx].as_ref(),
                        prefix_len: inner.pos,
                        priv_cache: self.state[layer_idx].as_slice(),
                    },
                    OldPrefix::Shared(arc) => SparseCacheRef {
                        prefix: arc.sparse[layer_idx].as_ref(),
                        prefix_len: arc.pos,
                        priv_cache: self.state[layer_idx].as_slice(),
                    },
                };
                let frozen = m.copy_sparse_prefix(cache_ref, self.pos, false);
                if let OldPrefix::Unique(inner) = &mut old_prefix {
                    inner.sparse[layer_idx] = None;
                }
                self.state[layer_idx].clear();
                m.g.0.memory_cleanup();
                self.state[layer_idx] = m.alloc_sparse_cache(priv_sparse_rows, false).to_vec();
                sparse.push(Some(frozen));
            } else {
                sparse.push(None);
            }
        }
        let draft = (draft_rows > 0).then(|| {
            let cache_ref = match &old_prefix {
                OldPrefix::None => SparseCacheRef::unshared(self.draft_cache.as_slice()),
                OldPrefix::Unique(inner) => SparseCacheRef {
                    prefix: inner.draft.as_ref(),
                    prefix_len: inner.pos.saturating_sub(1),
                    priv_cache: self.draft_cache.as_slice(),
                },
                OldPrefix::Shared(arc) => SparseCacheRef {
                    prefix: arc.draft.as_ref(),
                    prefix_len: arc.pos.saturating_sub(1),
                    priv_cache: self.draft_cache.as_slice(),
                },
            };
            m.copy_sparse_prefix(cache_ref, draft_rows, true)
        });
        if let OldPrefix::Unique(inner) = &mut old_prefix {
            inner.draft = None;
        }
        drop(old_prefix);
        m.g.0.memory_cleanup();
        self.draft_cache = m.alloc_sparse_cache(priv_draft_rows, true);
        m.g.0.memory_cleanup();
        let shared = SharedPrefix(Arc::new(SharedPrefixInner {
            model_id: Arc::clone(&m.instance_id),
            pos: self.pos,
            sparse,
            draft,
            rewind,
            _cleanup: CudaPoolCleanupGuard::new(&m.g.0),
        }));
        self.priv_sparse_rows = priv_sparse_rows;
        self.priv_draft_rows = priv_draft_rows;
        self.prefix = Some(shared.clone());
        Ok(shared)
    }

    /// Adopt an immutable [`SharedPrefix`] into an empty (`pos == 0`) session, replacing
    /// its full-capacity Sparse+Draft buffers with trimmed private suffix slabs and
    /// loading the prefix's Product (GDP) + `last` state onto device.
    pub fn adopt_prefix(&mut self, prefix: &SharedPrefix) -> Result<()> {
        ensure!(
            self.pending.is_none(),
            "cannot adopt shared prefix with uncommitted speculative batch"
        );
        ensure!(
            !self.has_mutated_weights(),
            "cannot adopt frozen shared prefix into a mutated learning session"
        );
        ensure!(
            !self.has_active_steer(),
            "cannot adopt frozen shared prefix while active steering is enabled"
        );
        ensure!(
            self.pos == 0,
            "cannot adopt shared prefix into non-empty session at position {}",
            self.pos
        );
        let m = &*self.model;
        ensure!(
            Arc::ptr_eq(&m.instance_id, &prefix.0.model_id),
            "shared prefix belongs to a different Nano DeviceModel"
        );
        ensure!(
            prefix.0.pos <= self.capacity,
            "shared prefix length {} exceeds session capacity {}",
            prefix.0.pos,
            self.capacity
        );
        let priv_sparse_rows = initial_priv_rows(self.capacity - prefix.0.pos);
        let priv_draft_rows = initial_priv_rows(self.capacity - prefix.draft_position());
        let resize_sparse = self.priv_sparse_rows != priv_sparse_rows;
        let resize_draft = self.priv_draft_rows != priv_draft_rows;
        let mut gdp_idx = 0usize;
        for ((_, kind, _), state) in slots().zip(&mut self.state) {
            match kind {
                Mixer::Product => {
                    for buf in state.iter_mut() {
                        *buf = m.g.upload(&prefix.0.rewind.gdp[gdp_idx]);
                        gdp_idx += 1;
                    }
                }
                Mixer::Sparse if resize_sparse => {
                    state.clear();
                    m.g.0.memory_cleanup();
                    *state = m.alloc_sparse_cache(priv_sparse_rows, false).to_vec();
                }
                _ => {}
            }
        }
        if resize_draft {
            self.draft_cache = m.alloc_sparse_cache(priv_draft_rows, true);
        }
        if resize_sparse || resize_draft {
            m.g.0.memory_cleanup();
        }
        self.priv_sparse_rows = priv_sparse_rows;
        self.priv_draft_rows = priv_draft_rows;
        self.last = Some(m.g.upload(&prefix.0.rewind.last));
        self.pos = prefix.0.pos;
        self.prefix = Some(prefix.clone());
        Ok(())
    }
    /// Snapshot all 32 Product (GDP) recurrent states and `Session.last` into host RAM
    /// so a later prefix mismatch can rewind to `self.pos` without wiping intact Sparse
    /// KV (`[0, pos)`) and Draft KV (`[0, pos - 1)`) rows.
    pub fn capture_rewind(&self) -> Result<RewindCheckpoint> {
        ensure!(
            self.pending.is_none(),
            "cannot capture rewind checkpoint with uncommitted speculative batch"
        );
        ensure!(
            self.pos > 0,
            "cannot capture rewind checkpoint at position 0; use reset() instead"
        );
        let last_h = self
            .last
            .as_ref()
            .context("Nano session missing last hidden row at position > 0")?;
        let g = &self.model.g;
        let mut gdp = Vec::with_capacity(32 * GDP_STATE_BYTES.len());
        for ((_, kind, _), state) in slots().zip(&self.state) {
            if kind == Mixer::Product {
                for (buf, &expected_bytes) in state.iter().zip(&GDP_STATE_BYTES) {
                    let bytes = g
                        .0
                        .read_one(buf.clone())
                        .map_err(|e| anyhow::anyhow!("read GDP rewind buffer: {e:?}"))?;
                    ensure!(
                        bytes.len() == expected_bytes,
                        "unexpected GDP buffer length {} (expected {expected_bytes})",
                        bytes.len()
                    );
                    gdp.push(bytes.to_vec());
                }
            }
        }
        let last = g
            .0
            .read_one(last_h.clone())
            .map_err(|e| anyhow::anyhow!("read Session.last rewind buffer: {e:?}"))?;
        ensure!(
            last.len() == 3072 * 2,
            "unexpected Session.last length {} (expected 6144)",
            last.len()
        );
        Ok(RewindCheckpoint {
            pos: self.pos,
            gdp,
            last: last.to_vec(),
            first_steered_pos: self.first_steered_pos,
        })
    }
    /// Restore all 32 Product (GDP) recurrent states, `Session.last`, and `self.pos`
    /// from a same-session [`RewindCheckpoint`], leaving append-only Sparse KV rows
    /// `[0, ckpt.pos)` and Draft KV rows `[0, ckpt.pos - 1)` intact.
    pub fn restore_rewind(&mut self, ckpt: &RewindCheckpoint) -> Result<()> {
        ensure!(
            self.pending.is_none(),
            "cannot restore rewind checkpoint with uncommitted speculative batch"
        );
        let min_pos = self.shared_prefix_position().max(1);
        ensure!(
            ckpt.pos >= min_pos && ckpt.pos <= self.pos,
            "rewind checkpoint position {} out of valid range {min_pos}..={}",
            ckpt.pos,
            self.pos
        );
        ensure!(
            ckpt.last.len() == 3072 * 2,
            "invalid rewind checkpoint last-hidden byte length {} (expected 6144)",
            ckpt.last.len()
        );
        let expected_bufs = 32 * GDP_STATE_BYTES.len();
        ensure!(
            ckpt.gdp.len() == expected_bufs,
            "invalid rewind checkpoint GDP buffer count {} (expected {expected_bufs})",
            ckpt.gdp.len()
        );
        let mut check_idx = 0usize;
        for (_, kind, _) in slots() {
            if kind == Mixer::Product {
                for &expected_bytes in &GDP_STATE_BYTES {
                    let got = ckpt.gdp[check_idx].len();
                    ensure!(
                        got == expected_bytes,
                        "invalid rewind checkpoint GDP buffer {check_idx} length {got} (expected {expected_bytes})"
                    );
                    check_idx += 1;
                }
            }
        }
        let g = &self.model.g;
        let mut idx = 0usize;
        for ((_, kind, _), state) in slots().zip(&mut self.state) {
            if kind == Mixer::Product {
                for buf in state.iter_mut() {
                    *buf = g.upload(&ckpt.gdp[idx]);
                    idx += 1;
                }
            }
        }
        self.last = Some(g.upload(&ckpt.last));
        self.pos = ckpt.pos;
        let retained_kv_steer = self.first_steered_pos.filter(|&p| p < ckpt.pos);
        self.first_steered_pos = match (ckpt.first_steered_pos, retained_kv_steer) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        Ok(())
    }
    /// Reset position, hidden state, and all 32 GDP conv+state buffers on device,
    /// releasing any attached shared prefix and shrinking overgrown private KV slabs
    /// back to `initial_priv_rows(self.capacity)` (reusing intact initial-sized slabs).
    pub fn reset(&mut self) -> Result<()> {
        let m = &*self.model;
        let g = &m.g;
        let had_prefix = self.prefix.take().is_some();
        let target_rows = initial_priv_rows(self.capacity);
        let resize_sparse = self.priv_sparse_rows != target_rows;
        let resize_draft = self.priv_draft_rows != target_rows;
        for ((_, kind, _), state) in slots().zip(&mut self.state) {
            match kind {
                Mixer::Product => {
                    for (buf, &bytes) in state.iter().zip(&GDP_STATE_BYTES) {
                        let words = bytes / 4;
                        g.run("zero_u32", words.div_ceil(256), 1, 256, &[buf], &[words]);
                    }
                }
                Mixer::Sparse if resize_sparse => {
                    state.clear();
                    g.0.memory_cleanup();
                    *state = m.alloc_sparse_cache(target_rows, false).to_vec();
                }
                _ => {}
            }
        }
        if resize_draft {
            self.draft_cache = m.alloc_sparse_cache(target_rows, true);
        }
        self.priv_sparse_rows = target_rows;
        self.priv_draft_rows = target_rows;
        if had_prefix || resize_sparse || resize_draft {
            g.0.memory_cleanup();
        }
        self.pos = 0;
        self.last = None;
        self.pending = None;
        self.first_steered_pos = None;
        Ok(())
    }
    /// Teacher-forced input only. Read back the last row of logits, never sample.
    pub fn append(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        Ok(DeviceModel::forward_grouped(&mut [(self, ids)], false)?
            .remove(0)
            .remove(0))
    }

    /// Enable per-session native MXFP4 `E67` (`layers.66.experts.{w1, w2}`) online learning
    /// (`1.50 GiB` D2D clone, sharing all frozen weights zero-copy). Idempotent.
    pub fn enable_learning(&mut self) -> Result<()> {
        if self.learned_e67.is_none() {
            self.learned_e67 = Some(learn::NanoLearnedE67::new(&self.model)?);
        }
        Ok(())
    }

    pub fn learning_enabled(&self) -> bool {
        self.learned_e67.is_some()
    }

    pub fn learned_steps(&self) -> u64 {
        self.learned_e67.as_ref().map_or(0, |l| l.step)
    }

    pub fn has_mutated_weights(&self) -> bool {
        self.learned_e67.as_ref().is_some_and(|l| l.is_mutated())
    }

    /// Configure or clear live per-session residual activation steering (`6064dc82`).
    /// Passing `None` stops future steering without clearing `first_steered_pos`
    /// (earlier steered recurrent/KV rows stay ineligible for shared `seal_prefix`).
    pub fn set_steer(&mut self, spec: Option<&NanoSteerSpec>) -> Result<()> {
        ensure!(
            self.pending.is_none(),
            "cannot change steering with uncommitted speculative batch"
        );
        self.steer = match spec {
            Some(sp) => Some(steer::DeviceSteer::from_spec(&self.model, sp)?),
            None => None,
        };
        Ok(())
    }

    pub fn steer(&self) -> Option<&NanoSteerSpec> {
        self.steer.as_ref().map(|st| &st.spec)
    }

    /// True iff a nonzero steering specification (`strength > 0.0`) is currently armed.
    pub fn has_active_steer(&self) -> bool {
        self.steer.as_ref().is_some_and(|st| st.spec.is_nonzero())
    }

    /// True iff any committed token in `[0..self.pos)` was modified by nonzero steering.
    pub fn has_steered_history(&self) -> bool {
        self.first_steered_pos.is_some()
    }

    pub fn first_steered_position(&self) -> Option<usize> {
        self.first_steered_pos
    }

    /// True iff this session cannot publish into the unsteered shared `PrefixStore`.
    pub fn is_prefix_cache_ineligible(&self) -> bool {
        self.has_mutated_weights() || self.has_steered_history() || self.has_active_steer()
    }

    /// Upload sparse persisted `E67` expert overrides directly into this session (`< 20 ms`).
    pub fn load_learned_experts(&mut self, experts: &[learn::LearnedMxfp4Expert]) -> Result<usize> {
        self.enable_learning()?;
        let learned = self.learned_e67.as_mut().unwrap();
        learned.load_expert_overrides(&self.model, experts)
    }

    /// Export only `E67` experts whose MXFP4 bytes differ from the frozen base `DeviceModel`.
    pub fn export_changed_experts(&self) -> Result<Vec<learn::LearnedMxfp4Expert>> {
        match self.learned_e67.as_ref() {
            Some(learned) => learned.export_changed_experts(&self.model),
            None => Ok(Vec::new()),
        }
    }

    fn snapshot_tail_gdn_states(&self) -> Result<([Vec<u8>; 4], [Vec<u8>; 4], [Vec<u8>; 4])> {
        let g = &self.model.g;
        let idx_of = |slot: usize| slots().position(|(i, _, _)| i == slot).unwrap();
        let read4 = |slot: usize| -> Result<[Vec<u8>; 4]> {
            let idx = idx_of(slot);
            let mut out = learn::zero_gdn_state();
            for k in 0..4 {
                out[k] = g
                    .0
                    .read_one(self.state[idx][k].clone())
                    .map_err(|e| anyhow::anyhow!("snapshot slot {slot} state[{k}]: {e:?}"))?
                    .to_vec();
            }
            Ok(out)
        };
        Ok((read4(66)?, read4(68)?, read4(70)?))
    }

    /// Append outgoing tokens while recording a frozen outgoing KL anchor for `E67`
    /// with zero extra full-model pass.
    pub fn append_recording_anchor(
        &mut self,
        ids: &[u32],
        scored_rows: &[usize],
        max_anchors: usize,
    ) -> Result<Vec<f32>> {
        if self.learned_e67.is_none() || scored_rows.is_empty() || max_anchors == 0 {
            return self.append(ids);
        }
        let (s66_in, s68_in, s70_in) = self.snapshot_tail_gdn_states()?;
        let mut x64_bytes = Vec::with_capacity(ids.len() * 9216 * 2);
        let g_ref = self.model.g.0.clone();
        let logits = DeviceModel::forward_observed(
            &mut [(self, ids)],
            false,
            &mut |slot, spans, x| {
                if slot == 64 && let Some(sp) = spans.first() {
                    let slice = sp.view(x, 9216 * 2);
                    if let Ok(raw) = g_ref.read_one(slice) {
                        x64_bytes.extend_from_slice(&raw);
                    }
                }
            },
        )?
        .remove(0)
        .remove(0);
        if x64_bytes.len() == ids.len() * 9216 * 2 {
            let input = learn::TailInput {
                rows: ids.len(),
                x64_bytes,
                state66_in: s66_in,
                state68_in: s68_in,
                state70_in: s70_in,
            };
            let learned = self.learned_e67.as_mut().unwrap();
            let anc = learned.capture_frozen_anchor(&self.model, input, scored_rows.to_vec())?;
            learned.push_anchor(anc, max_anchors);
        }
        Ok(logits)
    }

    /// Append incoming tokens, update `E67` MXFP4 experts in place on `targets` (plus one
    /// buffered outgoing KL anchor if available), and replay `66..=71` once so live GDP
    /// states and returned logits reflect the updated weights cleanly.
    pub fn append_and_learn_targets(
        &mut self,
        ids: &[u32],
        targets: &[Option<u32>],
        cfg: learn::LearnConfig,
    ) -> Result<(Vec<f32>, learn::StepStats)> {
        ensure!(ids.len() == targets.len(), "targets len != ids len");
        ensure!(
            !self
                .steer
                .as_ref()
                .is_some_and(|st| st.spec.is_nonzero() && st.spec.target_slot >= 66),
            "append_and_learn_targets does not replay steering at slots >= 66"
        );
        if self.learned_e67.is_none() || !targets.iter().any(|t| t.is_some()) {
            let logits = self.append(ids)?;
            return Ok((logits, learn::StepStats::default()));
        }
        let (s66_in, s68_in, s70_in) = self.snapshot_tail_gdn_states()?;
        let mut x64_bytes = Vec::with_capacity(ids.len() * 9216 * 2);
        let g_ref = self.model.g.0.clone();
        let _ = DeviceModel::forward_observed(
            &mut [(self, ids)],
            false,
            &mut |slot, spans, x| {
                if slot == 64 && let Some(sp) = spans.first() {
                    let slice = sp.view(x, 9216 * 2);
                    if let Ok(raw) = g_ref.read_one(slice) {
                        x64_bytes.extend_from_slice(&raw);
                    }
                }
            },
        )?;
        ensure!(
            x64_bytes.len() == ids.len() * 9216 * 2,
            "failed to capture x64 boundary during learning step"
        );
        let input = learn::TailInput {
            rows: ids.len(),
            x64_bytes,
            state66_in: s66_in,
            state68_in: s68_in,
            state70_in: s70_in,
        };
        let learned = self.learned_e67.as_mut().unwrap();
        let stats = learned.learn_step(&self.model, &input, targets, cfg)?;
        let (last_row, logits, s66_out, s68_out, s70_out) =
            learned.replay_updated_tail(&self.model, &input)?;
        let idx66 = slots().position(|(i, _, _)| i == 66).unwrap();
        let idx68 = slots().position(|(i, _, _)| i == 68).unwrap();
        let idx70 = slots().position(|(i, _, _)| i == 70).unwrap();
        self.state[idx66] = s66_out.to_vec();
        self.state[idx68] = s68_out.to_vec();
        self.state[idx70] = s70_out.to_vec();
        self.last = Some(last_row);
        Ok((logits, stats))
    }
    fn ensure_spec_ckpts(&mut self) {
        if self.spec_ckpts.is_some() {
            return;
        }
        let g = &self.model.g;
        let ckpts = slots()
            .map(|(_, kind, _)| {
                (kind == Mixer::Product)
                    .then(|| GDP_STATE_BYTES.map(|bytes| g.persistent(MAX_SPECULATIVE_BATCH * bytes)))
            })
            .collect();
        self.spec_ckpts = Some(ckpts);
    }
    /// Run a batched target verification pass over `1..=4` tokens (`[t0, d1, d2, d3]`),
    /// returning all `ids.len()` target logit rows while holding exact per-token GDP
    /// checkpoints. Follow with [`Self::commit_speculative`] (`1..=ids.len()`) before
    /// any further operation.
    pub fn speculative_verify(&mut self, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        Ok(DeviceModel::forward_grouped(&mut [(self, ids)], true)?.remove(0))
    }

    /// Commit the accepted prefix (`1..=pending_len`) of the active
    /// [`Self::speculative_verify`] batch, rewinding GDP state on device if
    /// `accepted < pending_len` and writing exact `draft_cache` rows for the
    /// accepted tokens only.
    pub fn commit_speculative(&mut self, accepted: usize) -> Result<()> {
        DeviceModel::commit_grouped(&mut [(self, accepted)])
    }

    pub fn check_commit(&self, accepted: usize) -> Result<()> {
        let pending_len = self
            .pending
            .as_ref()
            .context("no pending speculative verification batch")?
            .len;
        ensure!(
            (1..=pending_len).contains(&accepted),
            "accepted count {accepted} out of 1..={pending_len}"
        );
        if accepted < pending_len {
            ensure!(self.spec_ckpts.is_some(), "missing speculative checkpoints");
        }
        Ok(())
    }

    fn accept(group: &mut [(&mut Self, usize)]) {
        let rows: usize = group
            .iter()
            .map(|(s, n)| n - usize::from(s.last.is_none()))
            .sum();
        if rows > 0 && group[0].0.model.has_mtp() {
            for (s, n) in group.iter_mut() {
                let len = *n - usize::from(s.last.is_none());
                if len > 0 {
                    let draft_end = s.pos.saturating_sub(1) + len;
                    s.ensure_private_draft_rows(draft_end.saturating_sub(s.draft_prefix_len()));
                }
            }
            let m = &*group[0].0.model;
            let input = m.g.buf(rows * 12288);
            let mut offset = 0;
            let mut parts = Vec::with_capacity(group.len());
            for (s, n) in group.iter() {
                let pending = s.pending.as_ref().unwrap();
                let len = n - usize::from(s.last.is_none());
                if len == 0 {
                    continue;
                }
                let span = Span {
                    offset,
                    len,
                    pos: s.pos.saturating_sub(1),
                };
                m.draft_pairs(
                    &pending.emb,
                    s.last.as_ref(),
                    &pending.target_h,
                    &span.view(&input, 12288),
                    *n,
                    len,
                );
                parts.push((span, s.draft_cache_ref()));
                offset += len;
            }
            m.draft_cache_fill(&input, &parts, rows);
        }
        for (s, n) in group {
            s.advance(*n);
        }
    }

    fn advance(&mut self, accepted: usize) {
        let pending = self.pending.take().unwrap();
        let m = &*self.model;
        let g = &m.g;
        if accepted < pending.len {
            let ckpts = self.spec_ckpts.as_ref().unwrap();
            let slot = accepted - 1;
            for ((state, ckpt), (_, kind, _)) in self.state.iter().zip(ckpts).zip(slots()) {
                if kind == Mixer::Product {
                    let ck = ckpt.as_ref().expect("product checkpoint");
                    for ((dst, src), &bytes) in state.iter().zip(ck).zip(&GDP_STATE_BYTES) {
                        let words = bytes / 4;
                        g.run(
                            "copy_u32",
                            words.div_ceil(256),
                            1,
                            256,
                            &[src, dst],
                            &[words, slot],
                        );
                    }
                }
            }
        }
        self.last = Some(if pending.target_h.size_in_used() == 6144 {
            pending.target_h
        } else {
            let last_row = g.buf(6144);
            g.run(
                "copy_row",
                12,
                1,
                256,
                &[&pending.target_h, &last_row],
                &[3072, accepted - 1],
            );
            last_row
        });
        if let Some(rel) = pending.first_steered_rel {
            if rel < accepted {
                let abs_pos = self.pos + rel;
                self.first_steered_pos =
                    Some(self.first_steered_pos.map_or(abs_pos, |old| old.min(abs_pos)));
            }
        }
        self.pos += accepted;
    }
    pub fn check_input(&self, ids: &[u32], verify: bool) -> Result<()> {
        ensure!(
            self.pending.is_none(),
            "uncommitted speculative verification batch"
        );
        ensure!(
            !ids.is_empty()
                && ids.len() <= self.capacity - self.pos
                && (!verify || ids.len() <= MAX_SPECULATIVE_BATCH)
                && ids.iter().all(|&id| id < VOCAB as u32),
            "invalid Nano input"
        );
        Ok(())
    }

    fn forward_chunk(
        group: &mut [(&mut Self, &[u32])],
        verify: bool,
        score_cap: usize,
        image: Option<ImageGridSlice<'_>>,
        after_ffn: &mut impl FnMut(usize, &[Span], &Handle),
    ) -> Result<Handle> {
        let all_final = vec![true; group.len()];
        Self::forward_chunk_with_final(group, verify, score_cap, image, &all_final, after_ffn)
    }

    fn forward_chunk_with_final(
        group: &mut [(&mut Self, &[u32])],
        verify: bool,
        score_cap: usize,
        image: Option<ImageGridSlice<'_>>,
        is_final_chunk: &[bool],
        after_ffn: &mut impl FnMut(usize, &[Span], &Handle),
    ) -> Result<Handle> {
        debug_assert_eq!(group.len(), is_final_chunk.len());
        let mut rows = 0;
        let spans: Vec<_> = group
            .iter_mut()
            .map(|(s, ids)| {
                s.ensure_private_sparse_rows(
                    (s.pos + ids.len()).saturating_sub(s.shared_prefix_position()),
                );
                if verify {
                    s.ensure_spec_ckpts();
                }
                let span = Span {
                    offset: rows,
                    len: ids.len(),
                    pos: s.pos,
                };
                rows += ids.len();
                span
            })
            .collect();
        // Per-session `(rel_start, count)` within `span` for active steering.
        // During `speculative_verify`, every candidate decode row is steered even when
        // `last_token_only = true`, so partial acceptance (`commit_speculative(k)`)
        // matches serial `append([tok])` bit-for-bit (`2c79a7c7`).
        let steer_slices: Vec<(usize, usize)> = group
            .iter()
            .zip(spans.iter().zip(is_final_chunk.iter().copied()))
            .map(|((s, _), (&span, is_final))| match &s.steer {
                Some(st) if st.spec.is_nonzero() && span.len > 0 => {
                    if !st.spec.last_token_only || verify {
                        (0, span.len)
                    } else if is_final {
                        (span.len - 1, 1)
                    } else {
                        (0, 0)
                    }
                }
                _ => (0, 0),
            })
            .collect();
        let m = &*group[0].0.model;
        let g = &m.g;
        let x = g.buf(rows * 3 * 6144);
        let emb = g.buf(rows * 6144);
        if let Some(img) = image {
            g.run(
                "image_grid_rows",
                36,
                rows,
                256,
                &[
                    img.features,
                    &m.vectors["tok_embeddings.weight"],
                    &x,
                    &emb,
                ],
                &[img.start_tok, img.cols, img.rows],
            );
        } else {
            let bytes: Vec<_> = group
                .iter()
                .flat_map(|(_, ids)| ids.iter().flat_map(|id| id.to_le_bytes()))
                .collect();
            g.run(
                "embed_rows",
                36,
                rows,
                256,
                &[
                    &m.vectors["tok_embeddings.weight"],
                    &g.upload(&bytes),
                    &x,
                    &emb,
                ],
                &[],
            );
        }
        for (layer_idx, (i, kind, experts)) in slots().enumerate() {
            let p = format!("layers.{i}");
            let read = |b: &str| {
                m.read(
                    &x,
                    &format!("{p}.{b}_connection.reader.read_logit"),
                    &format!("{p}.{b}_norm.weight"),
                    rows,
                )
            };
            let shortcut = experts.then(|| {
                m.read(
                    &x,
                    &format!("{p}.shortcut_moe_reader.read_logit"),
                    &format!("{p}.shortcut_moe_pre_norm.weight"),
                    rows,
                )
            });
            if kind != Mixer::Dense {
                let h = read("attention");
                let a = format!("{p}.attention");
                let y = if kind == Mixer::Product {
                    let parts: Vec<_> = group
                        .iter()
                        .zip(&spans)
                        .map(|((s, _), &span)| {
                            let cp = if verify {
                                s.spec_ckpts.as_ref().unwrap()[layer_idx].as_ref()
                            } else {
                                None
                            };
                            (span, s.state[layer_idx].as_slice(), cp)
                        })
                        .collect();
                    m.product(&a, &h, &parts, rows)
                } else {
                    let parts: Vec<_> = group
                        .iter()
                        .zip(&spans)
                        .map(|((s, _), &span)| (span, s.sparse_cache_ref(layer_idx)))
                        .collect();
                    m.sparse(&a, &h, &parts, score_cap, rows)
                };
                m.write(&x, &format!("{p}.attention_connection.writer"), &y, rows);
            }
            if kind == Mixer::Dense || experts {
                let h = read("ffn");
                let y = if let Some(s) = shortcut {
                    let custom = (i == 66 && group.len() == 1)
                        .then(|| group[0].0.learned_e67.as_ref().map(|l| (&l.w1, &l.w2)))
                        .flatten();
                    m.moe_with_experts(&p, &s, &h, rows, custom)
                } else {
                    let h = m.project_rows(&format!("{p}.ffn.ffn.w1"), &h, rows, true);
                    m.project_rows(&format!("{p}.ffn.ffn.w2"), &h, rows, false)
                };
                m.write(&x, &format!("{p}.ffn_connection.writer"), &y, rows);
            }
            for ((s, _), (&span, &(rel_start, steer_count))) in
                group.iter().zip(spans.iter().zip(&steer_slices))
            {
                if steer_count > 0 {
                    if let Some(st) = &s.steer {
                        if st.spec.target_slot == i {
                            st.apply_rows(m, &x, span.offset + rel_start, steer_count);
                        }
                    }
                }
            }
            if kind == Mixer::Dense || experts {
                after_ffn(i, &spans, &x);
            }
        }

        let target_h = m.read(&x, "wide_residual_readout.read_logit", "norm.weight", rows);

        for ((s, _), (span, &(rel_start, steer_count))) in
            group.iter_mut().zip(spans.into_iter().zip(&steer_slices))
        {
            s.pending = Some(PendingSpeculative {
                emb: span.view(&emb, 6144),
                target_h: span.view(&target_h, 6144),
                len: span.len,
                first_steered_rel: (steer_count > 0).then_some(rel_start),
            });
        }
        if !verify {
            let mut accepted: Vec<_> = group
                .iter_mut()
                .map(|(s, ids)| (&mut **s, ids.len()))
                .collect();
            Self::accept(&mut accepted);
        }
        Ok(target_h)
    }
}
impl DeviceModel {
    /// Check every prefix before consuming any pending verification. GDP
    /// restores are private, but accepted draft projections share one pass.
    pub fn commit_grouped<M: Deref<Target = DeviceModel>>(
        group: &mut [(&mut Session<M>, usize)],
    ) -> Result<()> {
        let m = &*group.first().context("empty group")?.0.model;
        for (s, n) in group.iter() {
            ensure!(std::ptr::eq(m, &*s.model), "mixed device models");
            s.check_commit(*n)?;
        }
        for group in group.chunks_mut(PREFILL_SMALL_BATCH / MAX_SPECULATIVE_BATCH) {
            Session::accept(group);
        }
        Ok(())
    }

    /// One final logit row per append, or all rows per speculative verification.
    /// Preflight the entire group before mutating any session.
    pub fn forward_grouped<M: Deref<Target = DeviceModel>>(
        group: &mut [(&mut Session<M>, &[u32])],
        verify: bool,
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        Self::forward_observed(group, verify, &mut |_, _, _| {})
    }

    /// One synthetic text request in fresh state. Position is an absolute
    /// attended token, not a prediction index. Return the ordinary final
    /// next-token logits plus independent device storage for the selected row.
    /// Keep the model/device alive while consuming the row. No session hook.
    pub fn capture_synthetic(
        &self,
        ids: &[u32],
        position: usize,
    ) -> Result<(Vec<f32>, CapturedRow)> {
        ensure!(self.supports_text_session(), "partial Nano DeviceModel ({:?}) does not support full sessions", self.loaded_scope);
        pilot::check_position(ids.len(), position)?;
        let mut session = self.session(ids.len())?;
        let mut captured = None;
        // Singleton throughout, including after a flush. No active-group
        // ordinal can change to denote a different request.
        let mut logits = Self::forward_observed(
            &mut [(&mut session, ids)],
            false,
            &mut |slot, spans, x| {
                if slot != pilot::SLOT {
                    return;
                }
                let [span] = spans else {
                    unreachable!("singleton synthetic input")
                };
                if let Some(row) = pilot::packed_row(span.offset, span.pos, span.len, position) {
                    // x is written in place by the next layer. A view or
                    // singleton gather would alias it. Enqueue a real copy
                    // on the same stream before any later writer.
                    let data = self.g.persistent(pilot::ROW_BYTES);
                    self.g.run(
                        "copy_row",
                        pilot::WIDTH.div_ceil(256),
                        1,
                        256,
                        &[x, &data],
                        &[pilot::WIDTH, row],
                    );
                    captured = Some(CapturedRow { position, data });
                }
            },
        )?;
        Ok((
            logits.remove(0).remove(0),
            captured.context("missing slot 39 row")?,
        ))
    }

    // Static dispatch lets normal forwards erase the empty observer.
    fn forward_observed<M: Deref<Target = DeviceModel>>(
        group: &mut [(&mut Session<M>, &[u32])],
        verify: bool,
        after_ffn: &mut impl FnMut(usize, &[Span], &Handle),
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        {
            let m = &*group.first().context("empty group")?.0.model;
            for (s, ids) in group.iter() {
                ensure!(std::ptr::eq(m, &*s.model), "mixed device models");
                s.check_input(ids, verify)?;
            }
        }
        // Pre-grow each session once to its full incoming batch length so a large
        // single append jumping across multiple growth thresholds grows in one hop.
        for (s, ids) in group.iter_mut() {
            let needed_sparse = (s.pos + ids.len()).saturating_sub(s.shared_prefix_position());
            s.ensure_private_sparse_rows(needed_sparse);
            if !verify {
                let needed_draft = (s.pos + ids.len())
                    .saturating_sub(1)
                    .saturating_sub(s.draft_prefix_len());
                s.ensure_private_draft_rows(needed_draft);
            }
        }
        if group.len() > 1 && group.iter().any(|(s, _)| s.learned_e67.is_some()) {
            let mut results = Vec::with_capacity(group.len());
            for (s, ids) in group.iter_mut() {
                let mut single = Self::forward_observed(&mut [(&mut **s, *ids)], verify, after_ffn)?;
                results.push(single.remove(0));
            }
            return Ok(results);
        }
        let mut results = Vec::with_capacity(group.len());
        // Keep the existing multi-session working-set bound. Never split a verification.
        for group in group.chunks_mut(if verify {
            PREFILL_SMALL_BATCH / MAX_SPECULATIVE_BATCH
        } else {
            PREFILL_SMALL_BATCH
        }) {
            let score_cap = group.iter().map(|(s, _)| s.capacity).max().unwrap();
            let mut off = 0;
            let mut hidden = None;
            while group.iter().any(|(_, ids)| ids.len() > off) {
                let active_count = group.iter().filter(|(_, ids)| ids.len() > off).count();
                let chunk = if active_count == 1 && !verify {
                    let rem = group
                        .iter()
                        .find(|(_, ids)| ids.len() > off)
                        .unwrap()
                        .1
                        .len()
                        - off;
                    if rem >= PREFILL_BATCH {
                        PREFILL_BATCH
                    } else if rem >= PREFILL_SMALL_BATCH {
                        PREFILL_SMALL_BATCH
                    } else {
                        rem
                    }
                } else {
                    PREFILL_SMALL_BATCH / active_count
                };
                let mut active_final: Vec<bool> = Vec::new();
                let mut active: Vec<_> = group
                    .iter_mut()
                    .filter(|(_, ids)| ids.len() > off)
                    .map(|(s, ids)| {
                        active_final.push(off + chunk >= ids.len());
                        (&mut **s, &ids[off..ids.len().min(off + chunk)])
                    })
                    .collect();
                hidden = Some(Session::forward_chunk_with_final(
                    &mut active,
                    verify,
                    score_cap,
                    None,
                    &active_final,
                    after_ffn,
                )?);
                off += chunk;
                if group.iter().any(|(_, ids)| ids.len() > off) {
                    group[0]
                        .0
                        .model
                        .g
                        .0
                        .flush()
                        .map_err(|e| anyhow::anyhow!("prefill flush: {e:?}"))?;
                }
            }
            let m = &*group[0].0.model;
            let h = if verify {
                hidden.unwrap()
            } else {
                m.g.gather(
                    &group
                        .iter()
                        .map(|(s, _)| s.last.as_ref().unwrap())
                        .collect::<Vec<_>>(),
                )
            };
            let rows = if verify {
                group.iter().map(|(_, ids)| ids.len()).sum()
            } else {
                group.len()
            };
            let mut logits = m.logits_rows(&h, rows)?.into_iter();
            for (_, ids) in group.iter() {
                results.push(
                    logits
                        .by_ref()
                        .take(if verify { ids.len() } else { 1 })
                        .collect(),
                );
            }
        }
        Ok(results)
    }

    /// Compact away completed requests between draft steps.
    pub fn draft_grouped<M: Deref<Target = DeviceModel>>(
        group: &mut [(&mut Session<M>, u32, usize)],
    ) -> Result<Vec<Vec<u32>>> {
        {
            let m = &*group.first().context("empty group")?.0.model;
            for (s, id, n) in group.iter() {
                ensure!(std::ptr::eq(m, &*s.model), "mixed device models");
                s.check_draft(*id, *n)?;
            }
        }
        for (s, _, n) in group.iter_mut() {
            if *n > 0 {
                let needed = (s.pos - 1 + *n).saturating_sub(s.draft_prefix_len());
                s.ensure_private_draft_rows(needed);
            }
        }
        let m = &*group[0].0.model;
        let mut results = Vec::new();
        for group in group.chunks(PREFILL_SMALL_BATCH) {
            let score_cap = group.iter().map(|(s, _, _)| s.capacity).max().unwrap();
            let steps = group[0].2;
            if steps > 0 && group.iter().all(|(_, _, n)| *n == steps) {
                // Zero-sync device-chained drafting: keep winning draft token IDs and
                // hidden states on device across all `steps` iterations, then read back
                // all `steps * rows` u32 IDs in a single host transfer at the end.
                let rows = group.len();
                let mut prev = if rows == 1 {
                    group[0].0.last.clone().unwrap()
                } else {
                    m.g.gather(
                        &group
                            .iter()
                            .map(|(s, _, _)| s.last.as_ref().unwrap())
                            .collect::<Vec<_>>(),
                    )
                };
                let init_bytes: Vec<u8> = group
                    .iter()
                    .flat_map(|(_, id, _)| id.to_le_bytes())
                    .collect();
                let mut cur_ids = m.g.upload(&init_bytes);
                let all_ids = m.g.buf(steps * rows * 4);
                let width = m.matrices["output"].n;
                for step in 0..steps {
                    let parts: Vec<_> = group
                        .iter()
                        .enumerate()
                        .map(|(offset, (s, _, _))| {
                            (
                                Span {
                                    offset,
                                    len: 1,
                                    pos: s.pos - 1 + step,
                                },
                                s.draft_cache_ref(),
                            )
                        })
                        .collect();
                    let h = m.draft_step_dev(&cur_ids, rows, &prev, &parts, score_cap);
                    let dst = all_ids
                        .clone()
                        .offset_start((step * rows * 4) as u64)
                        .offset_end(((steps - 1 - step) * rows * 4) as u64);
                    m.argmax_rows_into(&h, rows, &dst);
                    cur_ids = dst;
                    prev = h;
                }
                let bytes = m
                    .g
                    .0
                    .read_one(all_ids)
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                let flat: Vec<u32> = bytes
                    .chunks_exact(4)
                    .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                    .collect();
                ensure!(
                    flat.len() == steps * rows && flat.iter().all(|&id| (id as usize) < width),
                    "invalid draft argmax"
                );
                for i in 0..rows {
                    results.push((0..steps).map(|step| flat[step * rows + i]).collect());
                }
                continue;
            }
            let mut hidden: Vec<_> = group
                .iter()
                .map(|(s, _, _)| s.last.clone().unwrap())
                .collect();
            let mut drafts = vec![Vec::new(); group.len()];
            for step in 0..3 {
                let active: Vec<_> = (0..group.len()).filter(|&i| group[i].2 > step).collect();
                if active.is_empty() {
                    break;
                }
                let previous =
                    m.g.gather(&active.iter().map(|&i| &hidden[i]).collect::<Vec<_>>());
                let ids: Vec<_> = active
                    .iter()
                    .map(|&i| drafts[i].last().copied().unwrap_or(group[i].1))
                    .collect();
                let parts: Vec<_> = active
                    .iter()
                    .enumerate()
                    .map(|(offset, &i)| {
                        let s = &group[i].0;
                        (
                            Span {
                                offset,
                                len: 1,
                                pos: s.pos - 1 + step,
                            },
                            s.draft_cache_ref(),
                        )
                    })
                    .collect();
                let h = m.draft_step(&ids, &previous, &parts, score_cap);
                for ((&i, (span, _)), id) in
                    active.iter().zip(&parts).zip(m.argmax_rows(&h, ids.len())?)
                {
                    drafts[i].push(id);
                    hidden[i] = span.view(&h, 6144);
                }
            }
            results.extend(drafts);
        }
        Ok(results)
    }

    /// Maximum loaded physical slot if this model was uploaded as a prefix,
    /// or `None` for a full 44-slot model.
    pub fn max_loaded_slot(&self) -> Option<usize> {
        match self.loaded_scope {
            LoadedScope::Full | LoadedScope::TextOnly => None,
            LoadedScope::Prefix { max_slot: ms, .. } => Some(ms),
            LoadedScope::VisionOnly => None,
            LoadedScope::Slice { max_slot, .. } => Some(max_slot),
        }
    }

    /// Whether this loaded `DeviceModel` holds MTP speculative draft weights.
    pub fn has_mtp(&self) -> bool {
        self.loaded_scope == LoadedScope::Full
    }

    /// Whether this loaded `DeviceModel` holds the complete 72-slot text LLM
    /// (`Full` or `TextOnly`) required for full `Session` evaluation.
    pub fn supports_text_session(&self) -> bool {
        matches!(self.loaded_scope, LoadedScope::Full | LoadedScope::TextOnly)
    }

    pub fn has_vision(&self) -> bool {
        matches!(
            self.loaded_scope,
            LoadedScope::Full
                | LoadedScope::VisionOnly
                | LoadedScope::Prefix {
                    include_vision: true,
                    ..
                }
        )
    }

    /// Encode one Pixtral patch-major BF16 image (`width x height` 14x14 patches,
    /// `width * height * 588` BF16 values) into `[(height/2) * (width/2), 3072]`
    /// GPU-resident visual token embeddings reusable across multiple cue probes.
    pub fn project_image_patches(
        &self,
        patches: &[u16],
        width: usize,
        height: usize,
    ) -> Result<Handle> {
        ensure!(
            (2..=110).contains(&width)
                && (2..=110).contains(&height)
                && width % 2 == 0
                && height % 2 == 0
                && patches.len() == width * height * 588,
            "invalid Nano image patches: {width}x{height}, {} values",
            patches.len()
        );
        self.vision(patches, width, height)
    }

    /// Stateless early-layer prefix tap over frozen weights: runs only
    /// physical slots `0..=max(tap_slots)` using ephemeral scratch state (zero
    /// resident sessions, zero persistent KV cache, zero `lm_head`, zero
    /// sampled tokens) and returns one flattened `[ids.len(), 3072]` BF16
    /// (`u16` bits) hidden-state buffer per requested slot in `tap_slots`.
    pub fn tap_prefix_layers_bf16_chunked(
        &self,
        ids: &[u32],
        tap_slots: &[usize],
        max_chunk: usize,
    ) -> Result<Vec<Vec<u16>>> {
        ensure!(!ids.is_empty() && ids.len() <= CONTEXT, "invalid tap input length");
        ensure!(
            ids.iter().all(|&id| (id as usize) < VOCAB),
            "token id out of Nano vocab range"
        );
        ensure!(!tap_slots.is_empty(), "tap_slots must not be empty");
        ensure!(max_chunk > 0, "max_chunk must be positive");
        ensure!(
            matches!(self.loaded_scope, LoadedScope::Full | LoadedScope::TextOnly | LoadedScope::Prefix { .. }),
            "vision-only Nano DeviceModel cannot run LLM prefix taps"
        );
        let loaded_limit = self.max_loaded_slot().unwrap_or(usize::MAX);
        for &ts in tap_slots {
            ensure!(
                slots().any(|(i, _, _)| i == ts),
                "invalid Nano physical tap slot {ts}"
            );
            ensure!(
                ts <= loaded_limit,
                "tap slot {ts} exceeds max_loaded_slot {loaded_limit}"
            );
        }
        let max_tap = *tap_slots.iter().max().unwrap();
        let readout_keys: Vec<(String, String)> =
            tap_slots.iter().map(|&ts| next_readout_keys(ts)).collect();

        // Allocate ephemeral scratch state strictly for slots `0..=max_tap`.
        let mut state: Vec<Vec<Handle>> = slots()
            .take_while(|&(i, _, _)| i <= max_tap)
            .map(|(_, kind, _)| match kind {
                Mixer::Product => GDP_STATE_BYTES
                    .map(|size| self.g.upload(&vec![0u8; size]))
                    .to_vec(),
                Mixer::Sparse => self.alloc_sparse_cache(ids.len(), false).to_vec(),
                Mixer::Dense => vec![],
            })
            .collect();

        let mut outputs: Vec<Vec<u16>> = (0..tap_slots.len())
            .map(|_| Vec::with_capacity(ids.len() * 3072))
            .collect();

        let score_cap = ids.len();
        let mut pos = 0usize;
        while pos < ids.len() {
            let chunk = &ids[pos..(pos + max_chunk).min(ids.len())];
            let rows = chunk.len();
            let span = Span {
                offset: 0,
                len: rows,
                pos,
            };
            let x = self.g.buf(rows * 3 * 6144);
            let emb = self.g.buf(rows * 6144);
            let bytes: Vec<u8> = chunk.iter().flat_map(|id| id.to_le_bytes()).collect();
            self.g.run(
                "embed_rows",
                36,
                rows,
                256,
                &[
                    &self.vectors["tok_embeddings.weight"],
                    &self.g.upload(&bytes),
                    &x,
                    &emb,
                ],
                &[],
            );
            drop(emb);

            let mut chunk_taps: Vec<(usize, Handle)> = Vec::with_capacity(tap_slots.len());
            for (layer_idx, (i, kind, experts)) in slots().enumerate() {
                if i > max_tap {
                    break;
                }
                let p = format!("layers.{i}");
                let read = |b: &str| {
                    self.read(
                        &x,
                        &format!("{p}.{b}_connection.reader.read_logit"),
                        &format!("{p}.{b}_norm.weight"),
                        rows,
                    )
                };
                let shortcut = experts.then(|| {
                    self.read(
                        &x,
                        &format!("{p}.shortcut_moe_reader.read_logit"),
                        &format!("{p}.shortcut_moe_pre_norm.weight"),
                        rows,
                    )
                });
                if kind != Mixer::Dense {
                    let h = read("attention");
                    let a = format!("{p}.attention");
                    let y = if kind == Mixer::Product {
                        let parts = [(span, state[layer_idx].as_slice(), None)];
                        self.product(&a, &h, &parts, rows)
                    } else {
                        let cache = SparseCacheRef {
                            prefix: None,
                            prefix_len: 0,
                            priv_cache: &state[layer_idx],
                        };
                        let parts = [(span, cache)];
                        self.sparse(&a, &h, &parts, score_cap, rows)
                    };
                    self.write(&x, &format!("{p}.attention_connection.writer"), &y, rows);
                }
                if kind == Mixer::Dense || experts {
                    let h = read("ffn");
                    let y = if let Some(s) = shortcut {
                        self.moe(&p, &s, &h, rows)
                    } else {
                        let h = self.project_rows(&format!("{p}.ffn.ffn.w1"), &h, rows, true);
                        self.project_rows(&format!("{p}.ffn.ffn.w2"), &h, rows, false)
                    };
                    self.write(&x, &format!("{p}.ffn_connection.writer"), &y, rows);
                }
                for (tap_idx, &ts) in tap_slots.iter().enumerate() {
                    if ts == i {
                        // `self.read` writes into a fresh output buffer on the
                        // current stream before any later layer mutates `x`.
                        let (ref rk, ref nk) = readout_keys[tap_idx];
                        let y = self.read(&x, rk, nk, rows);
                        chunk_taps.push((tap_idx, y));
                    }
                }
            }
            for (tap_idx, handle) in chunk_taps {
                let raw = self
                    .g
                    .0
                    .read_one(handle)
                    .map_err(|e| anyhow::anyhow!("read Nano tap output: {e:?}"))?;
                ensure!(
                    raw.len() == rows * 3072 * 2,
                    "unexpected Nano tap byte length: got {}, expected {}",
                    raw.len(),
                    rows * 3072 * 2
                );
                outputs[tap_idx].extend(
                    raw.chunks_exact(2)
                        .map(|b| u16::from_le_bytes([b[0], b[1]])),
                );
            }
            pos += rows;
        }
        drop(state);
        self.g.0.memory_cleanup();
        Ok(outputs)
    }

    /// Stateless early-layer prefix tap over an ordered sequence of text token
    /// chunks and Pixtral images, keeping `[total_tokens, 3072]` BF16 hidden
    /// states on GPU in one contiguous buffer (zero host round-trip, zero
    /// resident sessions or persistent KV cache).
    pub(crate) fn tap_prefix_segments_bf16_handle(
        &self,
        segments: &[PrefixSegment<'_>],
        tap_slot: usize,
    ) -> Result<Handle> {
        ensure!(
            matches!(self.loaded_scope, LoadedScope::Full | LoadedScope::TextOnly | LoadedScope::Prefix { .. }),
            "vision-only Nano DeviceModel cannot run LLM prefix taps"
        );
        let loaded_limit = self.max_loaded_slot().unwrap_or(usize::MAX);
        ensure!(
            slots().any(|(i, _, _)| i == tap_slot),
            "invalid Nano physical tap slot {tap_slot}"
        );
        ensure!(
            tap_slot <= loaded_limit,
            "tap slot {tap_slot} exceeds max_loaded_slot {loaded_limit}"
        );
        let mut total_tokens = 0usize;
        let mut needs_vision = false;
        for seg in segments {
            match *seg {
                PrefixSegment::Tokens(ids) => {
                    ensure!(
                        ids.iter().all(|&id| (id as usize) < VOCAB),
                        "token id out of Nano vocab range"
                    );
                    total_tokens = total_tokens
                        .checked_add(ids.len())
                        .context("prefix tap token count overflow")?;
                }
                PrefixSegment::Image {
                    patches,
                    patch_width,
                    patch_height,
                } => {
                    needs_vision = true;
                    ensure!(
                        (2..=110).contains(&patch_width)
                            && (2..=110).contains(&patch_height)
                            && patch_width % 2 == 0
                            && patch_height % 2 == 0
                            && patches.len() == patch_width * patch_height * 588,
                        "invalid Nano image patches: {patch_width}x{patch_height}, {} values",
                        patches.len()
                    );
                    let cols = patch_width / 2;
                    let grid_rows = patch_height / 2;
                    let img_tokens = grid_rows * (cols + 1);
                    total_tokens = total_tokens
                        .checked_add(img_tokens)
                        .context("prefix tap token count overflow")?;
                }
            }
        }
        ensure!(
            total_tokens > 0 && total_tokens <= CONTEXT,
            "invalid tap input length {total_tokens}"
        );
        if needs_vision {
            ensure!(
                self.has_vision(),
                "Nano DeviceModel ({:?}) does not hold Pixtral vision weights for multimodal prefix tap",
                self.loaded_scope
            );
        }

        let (rkey, nkey) = next_readout_keys(tap_slot);
        let mut state: Vec<Vec<Handle>> = slots()
            .take_while(|&(i, _, _)| i <= tap_slot)
            .map(|(_, kind, _)| match kind {
                Mixer::Product => GDP_STATE_BYTES
                    .map(|size| self.g.upload(&vec![0u8; size]))
                    .to_vec(),
                Mixer::Sparse => self.alloc_sparse_cache(total_tokens, false).to_vec(),
                Mixer::Dense => vec![],
            })
            .collect();

        let out_handle = self.g.buf(total_tokens * 3072 * 2);
        let score_cap = total_tokens;
        let mut pos = 0usize;

        let run_chunk = |state: &mut [Vec<Handle>], x: &Handle, pos: usize, rows: usize| {
            let span = Span {
                offset: 0,
                len: rows,
                pos,
            };
            for (layer_idx, (i, kind, experts)) in slots().enumerate() {
                if i > tap_slot {
                    break;
                }
                let p = format!("layers.{i}");
                let read = |b: &str| {
                    self.read(
                        x,
                        &format!("{p}.{b}_connection.reader.read_logit"),
                        &format!("{p}.{b}_norm.weight"),
                        rows,
                    )
                };
                let shortcut = experts.then(|| {
                    self.read(
                        x,
                        &format!("{p}.shortcut_moe_reader.read_logit"),
                        &format!("{p}.shortcut_moe_pre_norm.weight"),
                        rows,
                    )
                });
                if kind != Mixer::Dense {
                    let h = read("attention");
                    let a = format!("{p}.attention");
                    let y = if kind == Mixer::Product {
                        let parts = [(span, state[layer_idx].as_slice(), None)];
                        self.product(&a, &h, &parts, rows)
                    } else {
                        let cache = SparseCacheRef {
                            prefix: None,
                            prefix_len: 0,
                            priv_cache: &state[layer_idx],
                        };
                        let parts = [(span, cache)];
                        self.sparse(&a, &h, &parts, score_cap, rows)
                    };
                    self.write(x, &format!("{p}.attention_connection.writer"), &y, rows);
                }
                if kind == Mixer::Dense || experts {
                    let h = read("ffn");
                    let y = if let Some(s) = shortcut {
                        self.moe(&p, &s, &h, rows)
                    } else {
                        let h = self.project_rows(&format!("{p}.ffn.ffn.w1"), &h, rows, true);
                        self.project_rows(&format!("{p}.ffn.ffn.w2"), &h, rows, false)
                    };
                    self.write(x, &format!("{p}.ffn_connection.writer"), &y, rows);
                }
                if i == tap_slot {
                    let y = self.read(x, &rkey, &nkey, rows);
                    self.g.copy_bytes_range(&y, 0, &out_handle, pos * 3072 * 2, rows * 3072 * 2);
                }
            }
        };

        for seg in segments {
            match *seg {
                PrefixSegment::Tokens(ids) => {
                    let mut off = 0usize;
                    while off < ids.len() {
                        let chunk = &ids[off..(off + PREFILL_BATCH).min(ids.len())];
                        let rows = chunk.len();
                        let x = self.g.buf(rows * 3 * 6144);
                        let emb = self.g.buf(rows * 6144);
                        let bytes: Vec<u8> =
                            chunk.iter().flat_map(|id| id.to_le_bytes()).collect();
                        self.g.run(
                            "embed_rows",
                            36,
                            rows,
                            256,
                            &[
                                &self.vectors["tok_embeddings.weight"],
                                &self.g.upload(&bytes),
                                &x,
                                &emb,
                            ],
                            &[],
                        );
                        drop(emb);
                        run_chunk(&mut state, &x, pos, rows);
                        pos += rows;
                        off += rows;
                    }
                }
                PrefixSegment::Image {
                    patches,
                    patch_width,
                    patch_height,
                } => {
                    let features = self.project_image_patches(patches, patch_width, patch_height)?;
                    let cols = patch_width / 2;
                    let grid_rows = patch_height / 2;
                    let img_tokens = grid_rows * (cols + 1);
                    let mut start_tok = 0usize;
                    while start_tok < img_tokens {
                        let rows = PREFILL_BATCH.min(img_tokens - start_tok);
                        let x = self.g.buf(rows * 3 * 6144);
                        let emb = self.g.buf(rows * 6144);
                        self.g.run(
                            "image_grid_rows",
                            36,
                            rows,
                            256,
                            &[
                                &features,
                                &self.vectors["tok_embeddings.weight"],
                                &x,
                                &emb,
                            ],
                            &[start_tok, cols, grid_rows],
                        );
                        drop(emb);
                        run_chunk(&mut state, &x, pos, rows);
                        pos += rows;
                        start_tok += rows;
                    }
                    drop(features);
                }
            }
        }
        debug_assert_eq!(pos, total_tokens);
        drop(state);
        Ok(out_handle)
    }

    /// Stateless early-layer prefix tap keeping the `[ids.len(), 3072]` BF16
    /// hidden states on GPU in one contiguous buffer (zero host round-trip).
    pub(crate) fn tap_prefix_layer_bf16_handle(
        &self,
        ids: &[u32],
        tap_slot: usize,
    ) -> Result<Handle> {
        self.tap_prefix_segments_bf16_handle(&[PrefixSegment::Tokens(ids)], tap_slot)
    }

    /// Stateless early-layer prefix tap returning `[ids.len(), 3072]` BF16
    /// (`u16` bits) per requested slot, chunked at `PREFILL_BATCH`.
    pub fn tap_prefix_layers_bf16(
        &self,
        ids: &[u32],
        tap_slots: &[usize],
    ) -> Result<Vec<Vec<u16>>> {
        self.tap_prefix_layers_bf16_chunked(ids, tap_slots, PREFILL_BATCH)
    }

    /// Stateless early-layer prefix tap returning `[ids.len(), 3072]` `f32`
    /// per requested slot, chunked at `PREFILL_BATCH`.
    pub fn tap_prefix_layers(
        &self,
        ids: &[u32],
        tap_slots: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        let bf16s = self.tap_prefix_layers_bf16(ids, tap_slots)?;
        Ok(bf16s
            .into_iter()
            .map(|v| {
                v.into_iter()
                    .map(|bits| half::bf16::from_bits(bits).to_f32())
                    .collect()
            })
            .collect())
    }

    fn logits(&self, h: &Handle) -> Result<Vec<f32>> {
        let mut rows = self.logits_rows(h, 1)?;
        Ok(rows.pop().unwrap())
    }
    fn logits_rows(&self, h: &Handle, rows: usize) -> Result<Vec<Vec<f32>>> {
        let m = self;
        let g = &m.g;
        let logits = m.matrices["output"].apply_rows(g, h, rows);
        let bytes = g.0.read_one(logits).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let mut out = Vec::with_capacity(rows);
        for chunk in bytes.chunks_exact(m.matrices["output"].n * 4) {
            let values: Vec<_> = chunk
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect();
            ensure!(
                values.len() == m.matrices["output"].n && values.iter().all(|x| x.is_finite()),
                "invalid logits"
            );
            out.push(values);
        }
        ensure!(out.len() == rows, "unexpected logit row count");
        Ok(out)
    }
    fn argmax_rows_into(&self, h: &Handle, rows: usize, out: &Handle) {
        let g = &self.g;
        let width = self.matrices["output"].n;
        let logits = self.matrices["output"].apply_rows(g, h, rows);
        g.run("argmax_row", 1, rows, 256, &[&logits, out], &[width]);
    }
    fn argmax_rows(&self, h: &Handle, rows: usize) -> Result<Vec<u32>> {
        let g = &self.g;
        let width = self.matrices["output"].n;
        let out = g.buf(rows * 4);
        self.argmax_rows_into(h, rows, &out);
        let bytes = g.0.read_one(out).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let ids: Vec<_> = bytes
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        ensure!(
            ids.len() == rows && ids.iter().all(|&id| (id as usize) < width),
            "invalid draft argmax"
        );
        Ok(ids)
    }

    // Accepted history tokens only need the draft KV + index-key cache row;
    // skipping draft index_scores/choose/attend/wo and the 512-expert draft MoE
    // preserves draft_cache byte-for-byte for subsequent draft_logits calls.
    fn draft_pairs(
        &self,
        emb: &Handle,
        prev_last: Option<&Handle>,
        target_h: &Handle,
        input: &Handle,
        rows: usize,
        draft_rows: usize,
    ) {
        let has_prev = usize::from(prev_last.is_some());
        let g = &self.g;
        let ne = g.norm(emb, &self.vectors["mtp_norm_e.weight"], None, 3072, 1, rows);
        let nh = g.norm(
            target_h,
            &self.vectors["mtp_norm_h.weight"],
            None,
            3072,
            1,
            rows,
        );
        let nlast =
            prev_last.map(|h| g.norm(h, &self.vectors["mtp_norm_h.weight"], None, 3072, 1, 1));
        g.run(
            "concat_draft_pairs",
            12,
            draft_rows,
            256,
            &[&ne, nlast.as_ref().unwrap_or(&nh), &nh, input],
            &[has_prev],
        );
    }

    fn draft_cache_fill(&self, input: &Handle, parts: &[(Span, SparseCacheRef<'_>)], draft_rows: usize) {
        let g = &self.g;
        let x = self.project_rows("mtp_linear", input, draft_rows, false);
        let attn_in = g.norm(
            &x,
            &self.vectors["mtp_layers.0.attention_norm.weight"],
            None,
            3072,
            1,
            draft_rows,
        );
        self.sparse_cache_only("mtp_layers.0.attention", &attn_in, parts, draft_rows);
    }

    // MTP shares one SparseMQA + shortcut MoE block across the three speculative steps.
    fn draft_step(
        &self,
        ids: &[u32],
        previous: &Handle,
        parts: &[(Span, SparseCacheRef<'_>)],
        score_cap: usize,
    ) -> Handle {
        let bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let ids_buf = self.g.upload(&bytes);
        self.draft_step_dev(&ids_buf, ids.len(), previous, parts, score_cap)
    }

    fn draft_step_dev(
        &self,
        ids_buf: &Handle,
        rows: usize,
        previous: &Handle,
        parts: &[(Span, SparseCacheRef<'_>)],
        score_cap: usize,
    ) -> Handle {
        let g = &self.g;
        let norm = |h: &Handle, n: &str| g.norm(h, &self.vectors[n], None, 3072, 1, rows);
        let embedding = g.buf(6144 * rows);
        g.run(
            "draft_embed",
            12,
            rows,
            256,
            &[
                &self.vectors["tok_embeddings.weight"],
                ids_buf,
                &embedding,
            ],
            &[],
        );
        let input = g.buf(12288 * rows);
        g.run(
            "concat_rows",
            12,
            rows,
            256,
            &[
                &norm(&embedding, "mtp_norm_e.weight"),
                &norm(previous, "mtp_norm_h.weight"),
                &input,
            ],
            &[],
        );
        let x = self.project_rows("mtp_linear", &input, rows, false);
        let a = self.sparse(
            "mtp_layers.0.attention",
            &norm(&x, "mtp_layers.0.attention_norm.weight"),
            parts,
            score_cap,
            rows,
        );
        let h = g.add(&x, &a, 3072 * rows);
        let y = self.moe(
            "mtp_layers.0",
            &norm(&x, "mtp_layers.0.shortcut_moe_pre_norm.weight"),
            &norm(&h, "mtp_layers.0.ffn_norm.weight"),
            rows,
        );
        norm(&g.add(&h, &y, 3072 * rows), "mtp_norm.weight")
    }
}

impl<M: Deref<Target = DeviceModel>> Session<M> {
    /// Score three supplied continuations. Only the draft cache suffix is
    /// overwritten. The next accepted token replaces its first speculative row.
    pub fn draft_logits(&mut self, ids: [u32; 3]) -> Result<Vec<Vec<f32>>> {
        ensure!(self.model.has_mtp(), "Nano DeviceModel ({:?}) has no MTP draft weights", self.model.loaded_scope);
        ensure!(
            self.pending.is_none(),
            "uncommitted speculative verification batch"
        );
        ensure!(
            self.capacity - self.pos >= 3 && ids.iter().all(|&x| x < VOCAB as u32),
            "invalid draft positions"
        );
        let mut h = self.last.clone().context("missing target row")?;
        self.ensure_private_draft_rows((self.pos + 2).saturating_sub(self.draft_prefix_len()));
        let m = &*self.model;
        let mut out = Vec::new();
        for (i, id) in ids.into_iter().enumerate() {
            let span = Span {
                offset: 0,
                len: 1,
                pos: self.pos - 1 + i,
            };
            h = m.draft_step(&[id], &h, &[(span, self.draft_cache_ref())], self.capacity);
            out.push(m.logits(&h)?);
        }
        Ok(out)
    }

    /// Propose `count` (`1..=3`) greedy MTP continuation tokens after `first_id`
    /// using on-device `argmax_row` (chained on device with one `count * 4`-byte
    /// D2H readback). Leaves target `pos` and `last` untouched; only the draft
    /// cache suffix is overwritten.
    pub fn draft_propose(&mut self, first_id: u32, count: usize) -> Result<Vec<u32>> {
        Ok(DeviceModel::draft_grouped(&mut [(self, first_id, count)])?.remove(0))
    }

    pub fn check_draft(&self, id: u32, count: usize) -> Result<()> {
        ensure!(self.model.has_mtp(), "Nano DeviceModel ({:?}) has no MTP draft weights", self.model.loaded_scope);
        ensure!(
            self.pending.is_none()
                && (1..=3).contains(&count)
                && self.last.is_some()
                && self.capacity - self.pos >= count
                && (id as usize) < VOCAB,
            "invalid draft proposal state"
        );
        Ok(())
    }
}

#[cfg(test)]
mod grouped_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "GB10"]
    fn native_operands_and_sparse_ties() {
        let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
        let ones = g.upload(&0x3f80u16.to_le_bytes().repeat(32));
        let weights = g.upload(&0x3f80u16.to_le_bytes().repeat(32 * 8));
        let dense = Matrix {
            w: weights.clone(),
            s: None,
            n: 8,
            k: 32,
        }
        .dense(&g, &ones, 1);
        assert_eq!(
            &g.0.read_one(dense).unwrap()[..],
            32f32.to_le_bytes().repeat(8)
        );
        let (w, s) = g.pack(&weights, 32 * 8, None);
        let y = Matrix {
            w,
            s: Some(s),
            n: 8,
            k: 32,
        }
        .apply_rows(&g, &ones, 1);
        assert_eq!(&g.0.read_one(y).unwrap()[..], 32f32.to_le_bytes().repeat(8));
        let w = g.upload(&[0x22; 128]);
        let s = g.upload(&[127; 8]);
        let route = g.upload(&[0; 80]);
        let y = Matrix {
            w,
            s: Some(s),
            n: 8,
            k: 32,
        }
        .apply(&g, &ones, 1, Some(&route));
        assert_eq!(
            &g.0.read_one(y).unwrap()[..],
            32f32.to_le_bytes().repeat(80)
        );
        let mut scores_hi = vec![0u8; 2049 * 2];
        let scores_lo = vec![0u8; 2049 * 2];
        let one_hi = (1f32.to_bits() >> 16) as u16;
        scores_hi[4096..].copy_from_slice(&one_hi.to_le_bytes());
        let ids = g.buf(8192);
        g.run(
            "choose",
            1,
            1,
            256,
            &[&g.upload(&scores_hi), &g.upload(&scores_lo), &ids],
            &[2048, 2049],
        );
        let bytes = g.0.read_one(ids).unwrap();
        let indices: Vec<_> = bytes
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        assert_eq!(
            indices,
            std::iter::once(2048).chain(0..2047).collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore = "GB10"]
    fn batched_mxfp8_preserves_distinct_row_scales_and_tails() {
        let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
        let bf = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        // K = 64, N = 16, test rows = 1, 7, 16, 17, 33 so every M-lane (0..15)
        // and partial tail tiles are exercised with distinct per-row powers-of-two scales.
        let (k, n) = (64usize, 16usize);
        let mut w_bf = vec![0u8; n * k * 2];
        for r in 0..n {
            for c in 0..k {
                let sign = if (r + c) % 3 == 0 { -1.0f32 } else { 1.0f32 };
                let val = sign * ((c % 4 + 1) as f32) * 2f32.powi((r % 3) as i32);
                let at = (r * k + c) * 2;
                w_bf[at..at + 2].copy_from_slice(&bf(val));
            }
        }
        let w_h = g.upload(&w_bf);
        let (wq, ws) = g.pack(&w_h, n * k, None);
        let mat = Matrix {
            w: wq,
            s: Some(ws),
            n,
            k,
        };
        let dense_mat = Matrix {
            w: w_h,
            s: None,
            n,
            k,
        };

        for rows in [1usize, 7, 16, 17, 33, 64, 65, 128] {
            let mut x_bf = vec![0u8; rows * k * 2];
            for row in 0..rows {
                let row_scale = 2f32.powi((row % 5) as i32 - 2);
                for c in 0..k {
                    let sign = if (row * 7 + c) % 2 == 0 { 1.0f32 } else { -1.0f32 };
                    let val = sign * ((row % 3 + 1) as f32) * row_scale;
                    let at = (row * k + c) * 2;
                    x_bf[at..at + 2].copy_from_slice(&bf(val));
                }
            }
            let x_all = g.upload(&x_bf);
            let y_batched = g.0.read_one(mat.apply_rows(&g, &x_all, rows)).unwrap();
            let d_batched = g.0.read_one(dense_mat.apply_rows(&g, &x_all, rows)).unwrap();

            let mut y_single = Vec::with_capacity(rows * n * 4);
            let mut d_single = Vec::with_capacity(rows * n * 4);
            for row in 0..rows {
                let x_one = g.upload(&x_bf[row * k * 2..(row + 1) * k * 2]);
                let out = g.0.read_one(mat.apply(&g, &x_one, 0, None)).unwrap();
                y_single.extend_from_slice(&out);
                let dout = g.0.read_one(dense_mat.apply(&g, &x_one, 0, None)).unwrap();
                d_single.extend_from_slice(&dout);
            }
            assert_eq!(&y_batched[..], y_single.as_slice(), "MXFP8 mismatch at rows={rows}");
            assert_eq!(&d_batched[..], d_single.as_slice(), "BF16 dense mismatch at rows={rows}");
        }
    }

    #[test]
    #[ignore = "GB10"]
    fn dense_small_matches_dense_across_small_batches_and_odd_n() {
        let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
        let bf = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        let bf_f32 = |v: f32| f32::from_bits(v.to_bits() & 0xffff_0000);
        let read_f32 = |h: Handle| -> Vec<f32> {
            g.0.read_one(h)
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        const SENTINEL: f32 = 12345.5;
        let sentinel_buf = |len: usize| -> Handle {
            let mut bytes = vec![0u8; (len + 1) * 4];
            bytes[len * 4..].copy_from_slice(&SENTINEL.to_le_bytes());
            g.upload(&bytes)
        };
        for (k, n) in [(256usize, 17usize), (512, 256)] {
            let mut w_bf = vec![0u8; n * k * 2];
            let mut w_vals = vec![0.0f32; n * k];
            for r in 0..n {
                for c in 0..k {
                    let sign = if (r * 5 + c * 3) % 2 == 0 { 1.0f32 } else { -1.0f32 };
                    let val = sign * (((r + c) % 7 + 1) as f32) * 0.125;
                    w_vals[r * k + c] = bf_f32(val);
                    let at = (r * k + c) * 2;
                    w_bf[at..at + 2].copy_from_slice(&bf(val));
                }
            }
            let w_h = g.upload(&w_bf);
            let mat = Matrix { w: w_h.clone(), s: None, n, k };
            for rows in [1usize, 2, 3, 4] {
                let mut x_bf = vec![0u8; rows * k * 2];
                let mut x_vals = vec![0.0f32; rows * k];
                for row in 0..rows {
                    for c in 0..k {
                        let sign = if (row * 11 + c) % 3 == 0 { -1.0f32 } else { 1.0f32 };
                        let val = sign * (((row + c * 2) % 5 + 1) as f32) * 0.25;
                        x_vals[row * k + c] = bf_f32(val);
                        let at = (row * k + c) * 2;
                        x_bf[at..at + 2].copy_from_slice(&bf(val));
                    }
                }
                let x_h = g.upload(&x_bf);
                let got = read_f32(mat.apply_rows(&g, &x_h, rows));
                let y_ref = sentinel_buf(rows * n);
                g.run(
                    "dense",
                    n.div_ceil(64),
                    rows.div_ceil(16),
                    256,
                    &[&x_h, &w_h, &y_ref],
                    &[k, n, rows],
                );
                let expected_with_sentinel = read_f32(y_ref);
                assert_eq!(
                    expected_with_sentinel[rows * n], SENTINEL,
                    "dense overwrote trailing sentinel at k={k} n={n} rows={rows}"
                );
                let expected = &expected_with_sentinel[..rows * n];
                assert_eq!(got.len(), expected.len());
                let mut max_rel = 0.0f32;
                for row in 0..rows {
                    for col in 0..n {
                        let idx = row * n + col;
                        let a = got[idx];
                        let b = expected[idx];
                        assert!(a.is_finite(), "non-finite at k={k} n={n} rows={rows} idx={idx}");
                        let exact: f32 = (0..k)
                            .map(|c| x_vals[row * k + c] * w_vals[col * k + c])
                            .sum();
                        let rel_small = (a - exact).abs() / exact.abs().max(1.0);
                        let rel_dense = (b - exact).abs() / exact.abs().max(1.0);
                        max_rel = max_rel.max(rel_small).max(rel_dense);
                    }
                }
                assert!(
                    max_rel < 1e-5,
                    "dense/dense_small diverged at k={k} n={n} rows={rows}: max_rel={max_rel:.3e}"
                );
            }
            if n == 17 {
                // Also verify odd-N non-OOB sentinel safety and row-0 non-clobbering for
                // dense_m64, linear_mxfp8, and linear_mxfp8_m64 (rows = 17 crosses >16).
                let rows = 17usize;
                let mut x_bf = vec![0u8; rows * k * 2];
                let mut x_m64 = vec![0.0f32; rows * k];
                for row in 0..rows {
                    for c in 0..k {
                        let val = if (row + c) % 2 == 0 { 0.25f32 } else { -0.25f32 };
                        x_m64[row * k + c] = val;
                        let at = (row * k + c) * 2;
                        x_bf[at..at + 2].copy_from_slice(&bf(val));
                    }
                }
                let (xr, wr) = (x_m64.as_slice(), w_vals.as_slice());
                let exact_m64: Vec<f32> = (0..rows)
                    .flat_map(|row| {
                        (0..n).map(move |col| {
                            (0..k)
                                .map(|c| xr[row * k + c] * wr[col * k + c])
                                .sum::<f32>()
                        })
                    })
                    .collect();
                let x_h = g.upload(&x_bf);
                let y_m64 = sentinel_buf(rows * n);
                g.run(
                    "dense_m64",
                    n.div_ceil(64),
                    rows.div_ceil(64),
                    256,
                    &[&x_h, &w_h, &y_m64],
                    &[k, n, rows],
                );
                let got_m64 = read_f32(y_m64);
                assert_eq!(got_m64[rows * n], SENTINEL, "dense_m64 overwrote sentinel");
                assert_eq!(&got_m64[..rows * n], exact_m64.as_slice(), "dense_m64 odd-N mismatch");

                let (wq, ws) = g.pack(&w_h, n * k, None);
                let (xq, xs) = g.pack(&x_h, rows * k, None);
                let y_fp8 = sentinel_buf(rows * n);
                g.run(
                    "linear_mxfp8",
                    n.div_ceil(64),
                    rows.div_ceil(16),
                    256,
                    &[&xq, &xs, &wq, &ws, &y_fp8],
                    &[k, n, rows],
                );
                let got_fp8 = read_f32(y_fp8);
                assert_eq!(got_fp8[rows * n], SENTINEL, "linear_mxfp8 overwrote sentinel");
                assert_eq!(&got_fp8[..rows * n], exact_m64.as_slice(), "linear_mxfp8 odd-N mismatch");

                let y_fp8_m64 = sentinel_buf(rows * n);
                g.run(
                    "linear_mxfp8_m64",
                    n.div_ceil(64),
                    rows.div_ceil(64),
                    256,
                    &[&xq, &xs, &wq, &ws, &y_fp8_m64],
                    &[k, n, rows],
                );
                let got_fp8_m64 = read_f32(y_fp8_m64);
                assert_eq!(
                    got_fp8_m64[rows * n],
                    SENTINEL,
                    "linear_mxfp8_m64 overwrote sentinel"
                );
                assert_eq!(
                    &got_fp8_m64[..rows * n],
                    exact_m64.as_slice(),
                    "linear_mxfp8_m64 odd-N mismatch"
                );
            }
        }
    }

    #[test]
    #[ignore = "GB10"]
    fn grouped_moe_matches_single_token_with_collisions() {
        let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
        let bf = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        // 512 experts, K = 32, N in {64, 96} (exercises both full 64-col blocks and
        // 32-col half-block tails where gcol < n), B = 19 tokens (forces >16 tokens
        // onto popular experts so multi-tile and tail handling both execute).
        let (rows, k1) = (19usize, 32usize);
        for n1 in [64usize, 96usize] {
        let mut w1_raw = vec![0u8; 512 * n1 * (k1 / 2)];
        let mut s1_raw = vec![127u8; 512 * n1 * (k1 / 32)];
        let mut w2_raw = vec![0u8; 512 * k1 * (n1 / 2)];
        let mut s2_raw = vec![127u8; 512 * k1 * (n1 / 32)];
        for e in 0..512 {
            for r in 0..n1 {
                s1_raw[e * n1 + r] = 126 + ((e + r) % 4) as u8;
                for c in 0..(k1 / 2) {
                    let lo = ((e + r + c) % 7 + 1) as u8 | if (e + c) % 2 == 0 { 0 } else { 8 };
                    let hi = ((e + r + c + 3) % 7 + 1) as u8;
                    w1_raw[(e * n1 + r) * (k1 / 2) + c] = lo | (hi << 4);
                }
            }
            for r in 0..k1 {
                for b_idx in 0..(n1 / 32) {
                    s2_raw[(e * k1 + r) * (n1 / 32) + b_idx] = 126 + ((e + r + b_idx) % 3) as u8;
                }
                for c in 0..(n1 / 2) {
                    let lo = ((e + r + c * 3) % 7 + 1) as u8;
                    let hi = ((e + r + c) % 7 + 1) as u8 | 8;
                    w2_raw[(e * k1 + r) * (n1 / 2) + c] = lo | (hi << 4);
                }
            }
        }
        let w1 = Matrix {
            w: g.upload(&w1_raw),
            s: Some(g.upload(&s1_raw)),
            n: n1,
            k: k1,
        };
        let w2 = Matrix {
            w: g.upload(&w2_raw),
            s: Some(g.upload(&s2_raw)),
            n: k1,
            k: n1,
        };

        let mut x_bf = vec![0u8; rows * k1 * 2];
        let mut routes_raw = vec![0u8; rows * 80];
        for tok in 0..rows {
            let sc = 2f32.powi((tok % 4) as i32 - 1);
            for c in 0..k1 {
                let v = if (tok + c) % 2 == 0 { 1.5 } else { -1.0 } * sc;
                let at = (tok * k1 + c) * 2;
                x_bf[at..at + 2].copy_from_slice(&bf(v));
            }
            // Slot 0 always hits expert 7 (19 tokens -> exercises base=0 and base=16!);
            // slots 1..10 spread across other experts with repeats.
            for slot in 0..10 {
                let eid: u32 = if slot == 0 {
                    7
                } else {
                    ((tok * 13 + slot * 53) % 512) as u32
                };
                let coeff: f32 = 0.316;
                let base = tok * 80;
                routes_raw[base + slot * 4..base + slot * 4 + 4]
                    .copy_from_slice(&eid.to_le_bytes());
                routes_raw[base + 40 + slot * 4..base + 40 + slot * 4 + 4]
                    .copy_from_slice(&coeff.to_le_bytes());
            }
        }
        let x_h = g.upload(&x_bf);
        let r_h = g.upload(&routes_raw);
        let offsets = g.buf(1026 * 4);
        let pairs = g.buf(rows * 10 * 4);
        g.run("bucket_routes", 1, 1, 256, &[&r_h, &offsets, &pairs], &[rows]);
        let max_active = (rows * 10).min(512);
        let (xq, xs) = g.pack(&x_h, rows * k1, None);
        let mq = g.buf(rows * 10 * n1);
        let ms = g.buf(rows * 10 * n1 / 32);
        g.run(
            "linear_moe_w1_pack",
            n1.div_ceil(64),
            max_active,
            256,
            &[&xq, &xs, &w1.w, w1.s.as_ref().unwrap(), &offsets, &pairs, &mq, &ms],
            &[k1, n1],
        );
        let out_grouped = g.buf(rows * 10 * k1 * 4);
        g.run(
            "linear_moe_w2",
            k1.div_ceil(64),
            max_active,
            256,
            &[&mq, &ms, &w2.w, w2.s.as_ref().unwrap(), &offsets, &pairs, &out_grouped],
            &[n1, k1],
        );
        let grouped_bytes = g.0.read_one(out_grouped).unwrap();

        let mut single_bytes = Vec::with_capacity(rows * 10 * k1 * 4);
        for tok in 0..rows {
            let x_one = g.upload(&x_bf[tok * k1 * 2..(tok + 1) * k1 * 2]);
            let r_one = g.upload(&routes_raw[tok * 80..(tok + 1) * 80]);
            let m1 = w1.apply(&g, &x_one, 1, Some(&r_one));
            let m1_bf = g.cast(&m1, 10 * n1, Activation::Routed);
            let m2 = w2.apply(&g, &m1_bf, 2, Some(&r_one));
            single_bytes.extend_from_slice(&g.0.read_one(m2).unwrap());
        }
        assert_eq!(
            &grouped_bytes[..],
            single_bytes.as_slice(),
            "grouped MoE != single-token MoE for n1={n1}"
        );
        }
    }

    #[test]
    #[ignore = "GB10"]
    fn parallel_choose_matches_signed_zero_and_boundary_batch() {
        let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
        // Case 1: 2049 zeros with -0.0 at index 0 -> -0.0 orders below +0.0, so 1..=2048 win.
        let mut s = vec![0.0f32; 2049];
        s[0] = -0.0f32;
        let split_f32 = |vals: &[f32]| -> (Handle, Handle) {
            let mut hi = Vec::with_capacity(vals.len() * 2);
            let mut lo = Vec::with_capacity(vals.len() * 2);
            for &x in vals {
                let b = x.to_bits();
                let u = if b & 0x8000_0000 != 0 { !b } else { b ^ 0x8000_0000 };
                hi.extend_from_slice(&((u >> 16) as u16).to_le_bytes());
                lo.extend_from_slice(&((u & 0xffff) as u16).to_le_bytes());
            }
            (g.upload(&hi), g.upload(&lo))
        };
        let (hi1, lo1) = split_f32(&s);
        let ids = g.buf(2048 * 4);
        g.run("choose", 1, 1, 256, &[&hi1, &lo1, &ids], &[2048, 2049]);
        let got: Vec<u32> = g
            .0
            .read_one(ids)
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, (1u32..=2048).collect::<Vec<_>>());

        // Case 2: batched choose crossing 2048 (start_pos = 2046, S = 5 -> n_r = 2047..=2051)
        // with ties and high values near the tail.
        let (start_pos, s_rows, stride) = (2046usize, 5usize, 2051usize);
        let mut batch_scores = vec![0.0f32; s_rows * stride];
        for r in 0..s_rows {
            let n_r = start_pos + r + 1;
            for j in 0..n_r {
                batch_scores[r * stride + j] = match j % 11 {
                    0 => 3.0,
                    5 => 1.0,
                    _ => 1.0,
                };
            }
            batch_scores[r * stride + n_r - 1] = 10.0;
        }
        let (b_hi, b_lo) = split_f32(&batch_scores);
        let out_ids = g.buf(s_rows * 2048 * 4);
        g.run(
            "choose",
            1,
            s_rows,
            256,
            &[&b_hi, &b_lo, &out_ids],
            &[start_pos, stride],
        );
        let raw = g.0.read_one(out_ids).unwrap();
        for r in 0..s_rows {
            let n_r = start_pos + r + 1;
            let row: Vec<u32> = raw[r * 8192..(r + 1) * 8192]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            if n_r <= 2048 {
                assert_eq!(&row[..n_r], &(0..n_r as u32).collect::<Vec<_>>()[..]);
            } else {
                // Strict > 1.0 first (j % 11 == 0 and n_r - 1) in ascending order,
                // then earliest == 1.0 up to 2048 total.
                let mut exp = Vec::with_capacity(2048);
                for j in 0..n_r {
                    if batch_scores[r * stride + j] > 1.0 {
                        exp.push(j as u32);
                    }
                }
                for j in 0..n_r {
                    if exp.len() == 2048 {
                        break;
                    }
                    if batch_scores[r * stride + j] == 1.0 {
                        exp.push(j as u32);
                    }
                }
                assert_eq!(row, exp, "batched choose mismatch at r={r} n_r={n_r}");
            }
        }
    }

    #[test]
    #[ignore = "GB10"]
    fn batched_conv_and_product_match_single_token() {
        let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
        let bf = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        let rows = 17usize;
        // Conv check (channels = 256)
        let ch = 256usize;
        let x_bytes: Vec<u8> = (0..rows * ch)
            .flat_map(|i| bf(((i % 13) as f32 - 6.0) * 0.25))
            .collect();
        let w_bytes: Vec<u8> = (0..ch * 4)
            .flat_map(|i| bf(((i % 7) as f32 - 3.0) * 0.125))
            .collect();
        let h_init = vec![0u8; ch * 6];
        let x_b = g.upload(&x_bytes);
        let w_h = g.upload(&w_bytes);
        let h_b = g.upload(&h_init);
        g.run("conv_batch", ch / 256, 1, 256, &[&x_b, &w_h, &h_b], &[ch, rows]);

        let h_s = g.upload(&h_init);
        let mut x_s_all = Vec::with_capacity(x_bytes.len());
        for t in 0..rows {
            let x_one = g.upload(&x_bytes[t * ch * 2..(t + 1) * ch * 2]);
            g.run("conv_batch", ch / 256, 1, 256, &[&x_one, &w_h, &h_s], &[ch, 1]);
            x_s_all.extend_from_slice(&g.0.read_one(x_one).unwrap());
        }
        assert_eq!(&g.0.read_one(x_b).unwrap()[..], x_s_all.as_slice());
        assert_eq!(g.0.read_one(h_b).unwrap(), g.0.read_one(h_s).unwrap());

        // Product check (rows = 17)
        let q_bytes: Vec<u8> = (0..rows * 3072).flat_map(|i| bf(((i % 9) as f32 - 4.0) * 0.25)).collect();
        let k_bytes: Vec<u8> = (0..rows * 9216).flat_map(|i| bf(((i % 11) as f32 - 5.0) * 0.25)).collect();
        let v_bytes: Vec<u8> = (0..rows * 4608).flat_map(|i| bf(((i % 7) as f32 - 3.0) * 0.25)).collect();
        let dec_bytes: Vec<u8> = (0..rows * 24).flat_map(|i| bf((i % 5) as f32 * 0.1)).collect();
        let beta_bytes: Vec<u8> = (0..rows * 72).flat_map(|i| bf(((i % 5) as f32 - 2.0) * 0.2)).collect();
        let gate_bytes: Vec<u8> = (0..rows * 1536).flat_map(|i| bf(((i % 5) as f32 - 2.0) * 0.25)).collect();
        let alog = g.upload(&vec![0u8; 48]);
        let bias = g.upload(&vec![0u8; 48]);
        let st_init = vec![0u8; 1536 * 128 * 4];

        let st_b = g.upload(&st_init);
        let out_b = g.buf(rows * 3072);
        g.run(
            "product",
            192,
            1,
            256,
            &[
                &g.upload(&q_bytes),
                &g.upload(&k_bytes),
                &g.upload(&v_bytes),
                &g.upload(&dec_bytes),
                &g.upload(&beta_bytes),
                &alog,
                &bias,
                &g.upload(&gate_bytes),
                &st_b,
                &out_b,
            ],
            &[rows],
        );

        let st_s = g.upload(&st_init);
        let mut out_s_all = Vec::with_capacity(rows * 3072);
        for t in 0..rows {
            let o1 = g.buf(3072);
            g.run(
                "product",
                192,
                1,
                256,
                &[
                    &g.upload(&q_bytes[t * 6144..(t + 1) * 6144]),
                    &g.upload(&k_bytes[t * 18432..(t + 1) * 18432]),
                    &g.upload(&v_bytes[t * 9216..(t + 1) * 9216]),
                    &g.upload(&dec_bytes[t * 48..(t + 1) * 48]),
                    &g.upload(&beta_bytes[t * 144..(t + 1) * 144]),
                    &alog,
                    &bias,
                    &g.upload(&gate_bytes[t * 3072..(t + 1) * 3072]),
                    &st_s,
                    &o1,
                ],
                &[1],
            );
            out_s_all.extend_from_slice(&g.0.read_one(o1).unwrap());
        }
        assert_eq!(&g.0.read_one(out_b).unwrap()[..], out_s_all.as_slice());
        assert_eq!(g.0.read_one(st_b).unwrap(), g.0.read_one(st_s).unwrap());
    }

    #[test]
    #[ignore = "GB10"]
    fn speculative_ckpt_rewind_and_argmax_exact() {
        let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
        let bf = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();

        // 1. zero_u32 + argmax_row (tie breaks to earliest index, NaN ignored)
        let mut vals = vec![-3.0f32; 1024];
        vals[400] = 7.5;
        vals[700] = 7.5;
        vals[200] = f32::NAN;
        let v_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = g.buf(4);
        g.run("argmax_row", 1, 1, 256, &[&g.upload(&v_bytes), &out], &[1024]);
        let got = u32::from_le_bytes(g.0.read_one(out).unwrap()[..4].try_into().unwrap());
        assert_eq!(got, 400);

        let dirty = g.upload(&0xdead_beefu32.to_le_bytes().repeat(512));
        g.run("zero_u32", 2, 1, 256, &[&dirty], &[512]);
        assert_eq!(&g.0.read_one(dirty).unwrap()[..], &vec![0u8; 2048][..]);

        // 2. conv_batch_ckpt + product_ckpt + copy_u32 rewind at k = 1, 2, 3, 4
        let rows = 4usize;
        let ch = 256usize;
        let x_bytes: Vec<u8> = (0..rows * ch)
            .flat_map(|i| bf(((i % 13) as f32 - 6.0) * 0.25))
            .collect();
        let w_bytes: Vec<u8> = (0..ch * 4)
            .flat_map(|i| bf(((i % 7) as f32 - 3.0) * 0.125))
            .collect();
        let h_init = vec![0u8; ch * 6];
        let x_b = g.upload(&x_bytes);
        let w_h = g.upload(&w_bytes);
        let h_b = g.upload(&h_init);
        let h_ck = g.buf(rows * ch * 6);
        g.run(
            "conv_batch_ckpt",
            ch / 256,
            1,
            256,
            &[&x_b, &w_h, &h_b, &h_ck],
            &[ch, rows],
        );
        for k in 1..=rows {
            let h_ref = g.upload(&h_init);
            let x_ref = g.upload(&x_bytes[..k * ch * 2]);
            g.run("conv_batch", ch / 256, 1, 256, &[&x_ref, &w_h, &h_ref], &[ch, k]);
            let rew = g.buf(ch * 6);
            let words = (ch * 6) / 4;
            g.run("copy_u32", words.div_ceil(256), 1, 256, &[&h_ck, &rew], &[words, k - 1]);
            assert_eq!(g.0.read_one(rew).unwrap(), g.0.read_one(h_ref).unwrap(), "conv rewind k={k}");
        }

        let q_bytes: Vec<u8> = (0..rows * 3072).flat_map(|i| bf(((i % 9) as f32 - 4.0) * 0.25)).collect();
        let k_bytes: Vec<u8> = (0..rows * 9216).flat_map(|i| bf(((i % 11) as f32 - 5.0) * 0.25)).collect();
        let v_bytes: Vec<u8> = (0..rows * 4608).flat_map(|i| bf(((i % 7) as f32 - 3.0) * 0.25)).collect();
        let dec_bytes: Vec<u8> = (0..rows * 24).flat_map(|i| bf((i % 5) as f32 * 0.1)).collect();
        let beta_bytes: Vec<u8> = (0..rows * 72).flat_map(|i| bf(((i % 5) as f32 - 2.0) * 0.2)).collect();
        let gate_bytes: Vec<u8> = (0..rows * 1536).flat_map(|i| bf(((i % 5) as f32 - 2.0) * 0.25)).collect();
        let alog = g.upload(&vec![0u8; 48]);
        let bias = g.upload(&vec![0u8; 48]);
        let st_init = vec![0u8; 1536 * 128 * 4];
        let st_b = g.upload(&st_init);
        let st_ck = g.buf(rows * 1536 * 128 * 4);
        let out_b = g.buf(rows * 3072);
        g.run(
            "product_ckpt",
            192,
            1,
            256,
            &[
                &g.upload(&q_bytes),
                &g.upload(&k_bytes),
                &g.upload(&v_bytes),
                &g.upload(&dec_bytes),
                &g.upload(&beta_bytes),
                &alog,
                &bias,
                &g.upload(&gate_bytes),
                &st_b,
                &st_ck,
                &out_b,
            ],
            &[rows],
        );
        for k in 1..=rows {
            let st_ref = g.upload(&st_init);
            let o_ref = g.buf(k * 3072);
            g.run(
                "product",
                192,
                1,
                256,
                &[
                    &g.upload(&q_bytes[..k * 6144]),
                    &g.upload(&k_bytes[..k * 18432]),
                    &g.upload(&v_bytes[..k * 9216]),
                    &g.upload(&dec_bytes[..k * 48]),
                    &g.upload(&beta_bytes[..k * 144]),
                    &alog,
                    &bias,
                    &g.upload(&gate_bytes[..k * 3072]),
                    &st_ref,
                    &o_ref,
                ],
                &[k],
            );
            let rew = g.buf(1536 * 128 * 4);
            let words = 1536 * 128;
            g.run("copy_u32", words.div_ceil(256), 1, 256, &[&st_ck, &rew], &[words, k - 1]);
            assert_eq!(g.0.read_one(rew).unwrap(), g.0.read_one(st_ref).unwrap(), "product rewind k={k}");
        }
    }

    fn run_exclusive_pool_sweep(
        arm: &str,
        reuse_scores: bool,
        flush_per_chunk: bool,
        sweeps: usize,
    ) -> u64 {
        // Ensure `ExclusivePages` is actually selected even under scrubbed runners
        // (must be set before the first `CudaRuntime::client` init in this process).
        unsafe {
            std::env::set_var("CUBECL_MEMORY_CONFIG", "exclusive");
        }
        let cap: u64 = 12 * 1024 * 1024 * 1024; // 12 GiB synthetic cap to measure growth cleanly
        let pool = BoundedDevicePool::install(std::num::NonZeroU64::new(cap).unwrap())
            .expect("install BoundedDevicePool");
        let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
        let sparse_layers = slots()
            .filter(|(_, m, _)| matches!(m, Mixer::Sparse))
            .count();
        assert_eq!(sparse_layers, 8, "expected 8 sparse mixers in Nano PATTERN");
        let sync_buf = g.buf(4);
        let mut stride_count = 0usize;
        for sweep in 0..sweeps {
            // Simulate 171,722-token prefill across 1024-token + 128-token chunks (8 sparse layers per chunk)
            let mut pos = 2048usize;
            while pos < 171_722 {
                let rem = 171_722 - pos;
                let rows = if rem >= PREFILL_BATCH {
                    PREFILL_BATCH
                } else if rem >= PREFILL_SMALL_BATCH {
                    PREFILL_SMALL_BATCH
                } else {
                    rem
                };
                let _x = g.buf(rows * 3 * 6144);
                for _layer in 0..sparse_layers {
                    // The fixed arm reserves all 64 rows (256 MiB) even for short
                    // tails. Production sizes the request using the batch's max_s.
                    let fixed_scores =
                        reuse_scores.then(|| g.buf(SPARSE_SCORE_SUBBATCH * CONTEXT * 4));
                    let mut off = 0usize;
                    while off < rows {
                        let s = (rows - off).min(SPARSE_SCORE_SUBBATCH);
                        let stride = pos + off + s;
                        let dyn_scores = fixed_scores.is_none().then(|| g.buf(s * stride * 4));
                        let scores_ref = fixed_scores
                            .as_ref()
                            .or(dyn_scores.as_ref())
                            .unwrap();
                        // Real lightweight CUDA kernel consumer so DSD-0-0 binds every handle on-stream
                        g.run("zero_u32", 1, 1, 32, &[scores_ref], &[1]);
                        let _ids = g.buf(s * 2048 * 4);
                        stride_count += 1;
                        off += s;
                    }
                }
                // MoE runs after sparse() drops its scores slab, allocating only packed mq (40 MiB -> 64 MiB) + ms (1.25 MiB -> 2 MiB) + out_fp32 (30 MiB -> 32 MiB).
                let _mq = g.buf(rows * 10 * 4096);
                let _ms = g.buf(rows * 10 * 4096 / 32);
                let _out = g.buf(rows * 10 * 768 * 4);
                if flush_per_chunk {
                    g.0.flush().expect("flush after prefill chunk");
                }
                pos += rows;
            }
            // Exercise every short tail length rows = 1..=127 including sparse scores (Astra a66ed600 / 4c12e73b)
            for tail_rows in 1..PREFILL_SMALL_BATCH {
                let _x = g.buf(tail_rows * 3 * 6144);
                let s = tail_rows.min(SPARSE_SCORE_SUBBATCH);
                let stride = 171_722 + tail_rows;
                let fixed_scores =
                    reuse_scores.then(|| g.buf(SPARSE_SCORE_SUBBATCH * CONTEXT * 4));
                let dyn_scores = fixed_scores.is_none().then(|| g.buf(s * stride * 4));
                let scores_ref = fixed_scores
                    .as_ref()
                    .or(dyn_scores.as_ref())
                    .unwrap();
                g.run("zero_u32", 1, 1, 32, &[scores_ref], &[1]);
                let _ids = g.buf(s * 2048 * 4);
                let _choose_work = (s <= 8 && stride >= 131_072).then(|| g.buf(s * 14_352 * 4));
                drop(_choose_work);
                drop(fixed_scores);
                let _mq = g.buf(tail_rows * 10 * 4096);
                let _ms = g.buf(tail_rows * 10 * 4096 / 32);
                let _out = g.buf(tail_rows * 10 * 768 * 4);
                if flush_per_chunk {
                    g.0.flush().expect("flush after tail chunk");
                }
            }
            let _ = g.0.read_one(sync_buf.clone()).unwrap();
            let peak = pool.reserved_peak().expect("reserved_peak");
            eprintln!(
                "EXCLUSIVE_AUDIT arm={arm} sweep={} sparse_layers={sparse_layers} strides={stride_count} reserved_peak={peak} bytes ({:.2} MiB)",
                sweep + 1,
                peak as f64 / (1024.0 * 1024.0),
            );
        }
        pool.reserved_peak().expect("reserved_peak")
    }

    #[test]
    #[ignore = "GB10"]
    fn exclusive_pool_peak_arm_a_baseline_no_flush() {
        let peak = run_exclusive_pool_sweep("A_growing_no_flush", false, false, 1);
        eprintln!("FINAL_PEAK arm=A bytes={peak} mib={:.2}", peak as f64 / (1024.0 * 1024.0));
    }

    #[test]
    #[ignore = "GB10"]
    fn exclusive_pool_peak_arm_b_growing_with_flush() {
        let peak = run_exclusive_pool_sweep("B_growing_with_flush", false, true, 1);
        eprintln!("FINAL_PEAK arm=B bytes={peak} mib={:.2}", peak as f64 / (1024.0 * 1024.0));
    }

    #[test]
    #[ignore = "GB10"]
    fn exclusive_pool_peak_arm_c_fixed_scores_two_sweeps_and_tails() {
        let peak = run_exclusive_pool_sweep("C_fixed_scores_flush", true, true, 2);
        eprintln!("FINAL_PEAK arm=C bytes={peak} mib={:.2}", peak as f64 / (1024.0 * 1024.0));
        assert!(
            peak <= 1024 * 1024 * 1024,
            "expected peak <= 1024 MiB over two sweeps with fixed 64-row scores, packed MoE buffers and per-chunk flushes, got {} MiB",
            peak as f64 / (1024.0 * 1024.0),
        );
    }
}

#[cfg(test)]
#[test]
#[ignore = "GB10 and the isolated Nano pile"]
fn checkpoint_forward() -> Result<()> {
    let path = std::env::var("NANO_PILE")?;
    let t_total = Instant::now();
    let loader = Loader::from_existing_client(CudaDevice::default(), false)?;
    eprintln!("CUDA context ready ({:.2}s)", t_total.elapsed().as_secs_f64());

    let t0 = Instant::now();
    let store = crate::persist::read_model_pile_snapshot_read_only(std::path::Path::new(&path))?;
    let snap_open_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let snap = crate::model_collection::snapshot_model_collection_in(&store)?;
    let root = crate::selection::select_model_root(
        snap.facts(),
        snap.store(),
        crate::selection::ModelSelector::Only,
    )?;
    let coll_snap_s = t1.elapsed().as_secs_f64();
    eprintln!(
        "opening root={root:X}, facts={}, snap_open={snap_open_s:.2}s, coll_snap={coll_snap_s:.2}s",
        snap.facts().len()
    );

    let t2 = Instant::now();
    let (nano, st) = Nano::from_snapshot_timed(&snap, root)?;
    let from_snap_s = t2.elapsed().as_secs_f64();
    let text = "Café 1234567 猫";
    let encoded = nano.tokenizer.encode_ordinary(text);
    ensure!(
        nano.tokenizer.decode(&encoded) == text && nano.tokenizer.special_id("[IMG]") == Some(10),
        "Tekken roundtrip"
    );
    eprintln!(
        "indexed {} tensors and {} tokens in {from_snap_s:.2}s (config={:.2}s tokenizer={:.2}s graph_index={:.2}s layout_check={:.2}s), roundtrip={encoded:?}",
        nano.tensor_count(),
        nano.tokenizer.n_vocab(),
        st.config_s,
        st.tokenizer_s,
        st.graph_index_s,
        st.layout_check_s,
    );
    let ids = nano.tokenizer.encode_ordinary("2 + 3 =");
    eprintln!("input {ids:?} root={root:X}");

    let (m, lt) = loader.upload_timed(nano)?;
    eprintln!(
        "upload complete: validate={:.2}s dense_upload={:.2}s expert_gather={:.2}s expert_upload={:.2}s drain={:.2}s (total={:.2}s)",
        lt.validate_s,
        lt.dense_upload_s,
        lt.expert_gather_s,
        lt.expert_upload_s,
        lt.drain_s,
        t_total.elapsed().as_secs_f64()
    );

    // 1. Batched vs single-token exact parity + draft_logits parity on a 25-token prompt,
    // plus matched batched vs single-token timing on the same fixed IDs.
    let probe_ids = m
        .tokenizer
        .encode_ordinary("The quick brown fox jumps over the lazy dog. 2 + 3 = 5, 7 * 8 =");
    let mut batched = m.session(2200)?;
    let t_b25 = Instant::now();
    let batched_logits = batched.append(&probe_ids)?;
    let b25_s = t_b25.elapsed().as_secs_f64();
    let batched_draft = batched.draft_logits([1032, 1053, 1046])?;

    let mut serial = m.session(2200)?;
    let t_s25 = Instant::now();
    let mut serial_logits = Vec::new();
    for &id in &probe_ids {
        serial_logits = serial.append(&[id])?;
    }
    let s25_s = t_s25.elapsed().as_secs_f64();
    let serial_draft = serial.draft_logits([1032, 1053, 1046])?;
    let max_logit_diff = batched_logits
        .iter()
        .zip(&serial_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_draft_diff = batched_draft
        .iter()
        .zip(&serial_draft)
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "parity ({} tok): max_logit_diff={max_logit_diff:.6e} max_draft_diff={max_draft_diff:.6e} | batched={b25_s:.3}s ({:.1} tok/s) vs serial={s25_s:.3}s ({:.1} tok/s, {:.2}x)",
        probe_ids.len(),
        probe_ids.len() as f64 / b25_s,
        probe_ids.len() as f64 / s25_s,
        s25_s / b25_s
    );
    ensure!(
        max_logit_diff == 0.0 && max_draft_diff == 0.0,
        "batched vs serial parity diverged: logit={max_logit_diff} draft={max_draft_diff}"
    );
    drop(batched);
    drop(serial);

    // 2. Pisib's b315252d draft-cache subtraction control crossing pos=2048,
    // PLUS a 32-token batched vs single-token crossing check above 2048 (n > 2048).
    let mut long_ids = Vec::with_capacity(4096);
    while long_ids.len() < 4096 {
        long_ids.extend_from_slice(&probe_ids);
    }
    long_ids.truncate(4096);
    let diff_tok = 1099u32;

    let mut spec = m.session(4120)?;
    let t_pf2048 = Instant::now();
    let _ = spec.append(&long_ids[..2048])?;
    let pf_2048_s = t_pf2048.elapsed().as_secs_f64();
    eprintln!(
        "batched prefill 0..2048 (2048 tok): {pf_2048_s:.2}s ({:.1} tok/s)",
        2048.0 / pf_2048_s
    );
    let _ = spec.draft_logits([1032, 1053, 1046])?;
    let t_dec10 = Instant::now();
    let _ = spec.append(&[diff_tok])?;
    let spec_ik = m.g.0.read_one(spec.draft_cache[0].clone()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let spec_is = m.g.0.read_one(spec.draft_cache[1].clone()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let spec_kv = m.g.0.read_one(spec.draft_cache[2].clone()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let spec_next_draft = spec.draft_logits([1033, 1054, 1047])?;

    let mut clean = m.session(4120)?;
    let mut full_2049 = long_ids[..2048].to_vec();
    full_2049.push(diff_tok);
    let _ = clean.append(&full_2049)?;
    let clean_ik = m.g.0.read_one(clean.draft_cache[0].clone()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let clean_is = m.g.0.read_one(clean.draft_cache[1].clone()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let clean_kv = m.g.0.read_one(clean.draft_cache[2].clone()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let clean_next_draft = clean.draft_logits([1033, 1054, 1047])?;

    ensure!(
        spec_ik[2047 * 128..2048 * 128] == clean_ik[2047 * 128..2048 * 128]
            && spec_is[2047 * 4..2048 * 4] == clean_is[2047 * 4..2048 * 4]
            && spec_kv[2047 * 1024..2048 * 1024] == clean_kv[2047 * 1024..2048 * 1024],
        "draft_cache row 2047 bytes differed after speculation + differing accepted token"
    );
    ensure!(
        spec_next_draft == clean_next_draft,
        "subsequent draft_logits differed after differing accepted token"
    );
    eprintln!("draft_cache row 2047 (1,156 B) + subsequent draft_logits exact match at pos=2049");

    // 32-token crossing check above pos=2048: batched append(&tail32) vs 32 serial appends.
    let tail32 = &long_ids[2048..2080];
    let t_cross_b = Instant::now();
    let cross_batched = clean.append(tail32)?;
    let cross_b_s = t_cross_b.elapsed().as_secs_f64();
    let t_cross_s = Instant::now();
    let mut cross_serial = Vec::new();
    for &id in tail32 {
        cross_serial = spec.append(&[id])?;
    }
    let cross_s_s = t_cross_s.elapsed().as_secs_f64();
    let cross_diff = cross_batched
        .iter()
        .zip(&cross_serial)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "above-2048 crossing (32 tok, n=2050..2081): max_diff={cross_diff:.6e} | batched={cross_b_s:.3}s ({:.1} tok/s) vs serial={cross_s_s:.3}s ({:.1} tok/s, {:.2}x)",
        32.0 / cross_b_s,
        32.0 / cross_s_s,
        cross_s_s / cross_b_s
    );
    let _ = t_dec10;
    ensure!(
        cross_diff == 0.0,
        "above-2048 batched vs serial diverged: {cross_diff}"
    );
    drop(spec);

    // Finish 2081..4097 batched prefill timing (exercises sparse index_scores + parallel choose + attend).
    let t_pf_hi = Instant::now();
    let _ = clean.append(&long_ids[2080..4096])?;
    let pf_hi_s = t_pf_hi.elapsed().as_secs_f64();
    eprintln!(
        "batched prefill 2081..4097 (2016 tok, sparse active): {pf_hi_s:.2}s ({:.1} tok/s)",
        2016.0 / pf_hi_s
    );
    drop(clean);

    // 2b. Pisib's ce50f0d3 capacity-3 speculative rollback control + 4-token verify timing + reset check:
    // Start at capacity-3, verify 3 tokens, reject the 3rd (commit 2), append a different 3rd token,
    // and verify both final logits AND all 32 Product layers' mutable buffers match a clean append byte-for-byte.
    let base_cap = probe_ids.len() + 3;
    let mut s_spec = m.session(base_cap)?;
    let _ = s_spec.append(&probe_ids)?;
    let _ = s_spec.speculative_verify(&[1032, 1053, 1046])?;
    // Pisib's 5ca5aa3e negative control: invalid commit counts must fail WITHOUT consuming pending.
    ensure!(
        s_spec.commit_speculative(0).is_err(),
        "commit_speculative(0) must be rejected without consuming pending"
    );
    ensure!(
        s_spec.commit_speculative(4).is_err(),
        "commit_speculative(len+1) must be rejected without consuming pending"
    );
    ensure!(
        s_spec.append(&[1099]).is_err(),
        "append must remain rejected while pending speculative batch is uncommitted"
    );
    s_spec.commit_speculative(2)?;
    let spec_after_rej = s_spec.append(&[1099])?;

    let mut s_clean = m.session(base_cap)?;
    let mut clean_seq = probe_ids.clone();
    clean_seq.extend_from_slice(&[1032, 1053, 1099]);
    let clean_after_rej = s_clean.append(&clean_seq)?;
    let rej_logit_diff = spec_after_rej
        .iter()
        .zip(&clean_after_rej)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    ensure!(
        rej_logit_diff == 0.0,
        "capacity-3 speculative reject logits diverged: {rej_logit_diff}"
    );
    for (idx, ((st_a, st_b), (_, kind, _))) in s_spec
        .state
        .iter()
        .zip(&s_clean.state)
        .zip(slots())
        .enumerate()
    {
        if kind == Mixer::Product {
            for b in 0..4 {
                let ba = m.g.0.read_one(st_a[b].clone()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
                let bb = m.g.0.read_one(st_b[b].clone()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
                ensure!(ba == bb, "Product layer {idx} buf {b} diverged after rollback");
            }
        }
    }
    // Verify Session::reset() + re-append matches fresh session bit-for-byte.
    s_spec.reset()?;
    let reset_logits = s_spec.append(&clean_seq)?;
    ensure!(
        reset_logits == clean_after_rej,
        "Session::reset() did not reproduce clean logits bit-for-byte"
    );
    drop(s_spec);
    drop(s_clean);

    // Matched fixed-ID timing breakdown (zero sampling):
    // `draft_logits(3)` is a zero-sampling fixed-ID proxy for 3 draft steps (not a guaranteed upper
    // bound on `draft_propose(3)`: `draft_propose` adds `argmax_row` and feeds chosen IDs forward,
    // so expert routing may also differ, even though `draft_logits` transfers more bytes D2H).
    let mut s_timing = m.session(probe_ids.len() + 16)?;
    let _ = s_timing.append(&probe_ids)?;
    let t_draft = Instant::now();
    let _ = s_timing.draft_logits([1032, 1053, 1046])?;
    let draft3_ms = t_draft.elapsed().as_secs_f64() * 1e3;
    let t_v4 = Instant::now();
    let v4_logits = s_timing.speculative_verify(&[1032, 1053, 1046, 1099])?;
    let verify4_ms = t_v4.elapsed().as_secs_f64() * 1e3;
    let t_c4 = Instant::now();
    s_timing.commit_speculative(4)?;
    let commit4_ms = t_c4.elapsed().as_secs_f64() * 1e3;
    let t_d1 = Instant::now();
    let _ = s_timing.append(&[1033])?;
    let d1_ms = t_d1.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "speculative rollback capacity-3 + commit(0/4) negative control + 32-layer Product state + reset: 0.000000e0 exact | draft_logits-3={draft3_ms:.1}ms verify-4={verify4_ms:.1}ms commit-4={commit4_ms:.1}ms (total={:.1}ms) vs decode-1={d1_ms:.1}ms (rows={})",
        draft3_ms + verify4_ms + commit4_ms,
        v4_logits.len()
    );
    drop(s_timing);

    // 3. Full 1M-capacity session allocation + text + draft + image sanity check.
    let mut session = m.session(CONTEXT)?;
    let logits = session.append(&ids)?;
    ensure!(logits.windows(2).any(|p| p[0] != p[1]), "flat logits");
    let pos = session.position();
    let draft = session.draft_logits([1032, 1053, 1046])?;
    ensure!(
        session.position() == pos && draft.len() == 3,
        "draft moved target"
    );
    let mut alternative = m.session(16)?;
    alternative.append(&ids)?;
    let other = alternative.append_image(&[0xbe80; 4 * 588], 2, 2)?;
    let image = session.append_image(&[0x3e80; 4 * 588], 2, 2)?;
    ensure!(
        image != other && image != logits && session.position() == pos + 2,
        "image path"
    );
    eprintln!(
        "draft rows={} final position={}",
        draft.len(),
        session.position()
    );
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn both_cache_formats_at_sparse_boundary() {
    let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
    let ones = 0x3f80u16.to_le_bytes().repeat(4096);
    let input = g.upload(&ones);
    for draft in 0..=1 {
        let ik_code = g.buf(2049 * 128);
        let ik_scale = g.buf(2049 * 4);
        let kv = g.buf(2049 * if draft == 0 { 528 } else { 1024 });
        // Only position 2048 is initialized. Check that the selected row
        // is actually read via the position, including the last value.
        g.run(
            "cache_row",
            5,
            1,
            32,
            &[&input, &input, &input, &ik_code, &ik_scale, &kv],
            &[2048, draft],
        );
        let ids = g.upload(&2048u32.to_le_bytes());
        let y = g.buf(8192);
        g.run(
            "attend",
            16,
            1,
            256,
            &[&input, &kv, &kv, &ids, &y],
            &[0, draft, 1, 0, 0],
        );
        assert_eq!(&g.0.read_one(y).unwrap()[..], ones.as_slice());
        g.run(
            "cache_row",
            5,
            1,
            32,
            &[&input, &input, &input, &ik_code, &ik_scale, &kv],
            &[0, draft],
        );
        let scores = g.buf(4);
        let q_code = g.buf(512);
        let qw = g.buf(16);
        g.run("pack_index_q", 1, 1, 256, &[&input, &input, &q_code, &qw], &[4]);
        g.run(
            "index_scores_tc",
            1,
            1,
            32,
            &[&q_code, &qw, &ik_code, &ik_scale, &scores],
            &[0, 1, 1, 0, 0, 1],
        );
        assert_eq!(&g.0.read_one(scores).unwrap()[..], 512f32.to_le_bytes());
    }
}

#[test]
#[ignore = "GB10"]
fn product_decays_once_then_updates_three_times() {
    let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
    let one = 0x3f80u16.to_le_bytes();
    let mut keys = vec![0; 9216 * 2];
    for key in keys.chunks_exact_mut(256) {
        key[..2].copy_from_slice(&one);
    }
    let k = g.upload(&keys);
    let zeros = g.upload(&[0; 144]);
    let v = g.upload(&one.repeat(4608));
    let state = g.upload(&2f32.to_le_bytes().repeat(1536 * 128));
    let y = g.buf(3072);
    // Initial value 2 decays to 1. Three updates toward zero at beta=1/2
    // should leave 1/8 along the first key and 1 elsewhere.
    let values = g.upload(&[0; 9216]);
    g.run(
        "product",
        192,
        1,
        256,
        &[
            &k, &k, &values, &zeros, &zeros, &zeros, &zeros, &v, &state, &y,
        ],
        &[1],
    );
    let bytes = g.0.read_one(state).unwrap();
    for row in bytes.chunks_exact(512) {
        let first = f32::from_le_bytes(row[..4].try_into().unwrap());
        assert!((first - 0.125).abs() < 0.00001);
        assert_eq!(row[4..8], 1f32.to_le_bytes());
    }
}

#[test]
#[ignore = "GB10"]
fn fragments_preserve_row_scales_nibbles_and_routed_inputs() {
    // All values are exact in E4M3. Single-coordinate rows make each answer
    // a known lookup, including both halves of K and both nibble positions.
    let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
    let row: Vec<f32> = (1..=16)
        .map(|i| i as f32)
        .chain((1..=16).map(|i| -(i as f32)))
        .collect();
    let bf = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
    let inputs: Vec<_> = (0..10)
        .flat_map(|i| row.iter().flat_map(move |v| bf(v * 2f32.powi(i))))
        .collect();
    let x = g.upload(&inputs);
    let columns = [0usize, 5, 10, 15, 16, 21, 26, 31];
    let mut dense = vec![0u8; 8 * 32 * 2];
    let mut packed = vec![0u8; 10 * 8 * 16];
    let mut scales = vec![0u8; 10 * 8];
    let mut ids = [0u8; 80];
    for (r, k) in columns.into_iter().enumerate() {
        let at = (32 * r + k) * 2;
        dense[at..at + 2].copy_from_slice(&bf(2f32.powi(r as i32)));
        for e in 0..10 {
            scales[e * 8 + r] = 127 + r as u8;
            packed[(8 * e + r) * 16 + k / 2] = (if e % 2 == 0 { 2 } else { 10 }) << (4 * (k % 2));
            ids[e * 4] = (9 - e) as u8;
        }
    }
    let dense = g.upload(&dense);
    let y = Matrix {
        w: dense.clone(),
        s: None,
        n: 8,
        k: 32,
    }
    .dense(&g, &x, 1);
    let expected = [1f32, 12., 44., 128., -16., -192., -704., -2048.];
    let bytes = expected.map(f32::to_le_bytes).concat();
    assert_eq!(&g.0.read_one(y).unwrap()[..], bytes);
    let (w, s) = g.pack(&dense, 256, None);
    let y = Matrix {
        w,
        s: Some(s),
        n: 8,
        k: 32,
    }
    .apply_rows(&g, &x, 1);
    assert_eq!(&g.0.read_one(y).unwrap()[..], bytes);
    let y = Matrix {
        w: g.upload(&packed),
        s: Some(g.upload(&scales)),
        n: 8,
        k: 32,
    }
    .apply(&g, &x, 2, Some(&g.upload(&ids)));
    let data = g.0.read_one(y).unwrap();
    for (i, chunk) in data.chunks_exact(32).enumerate() {
        let factor = if i % 2 == 0 { -1. } else { 1. } * 2f32.powi(i as i32);
        assert_eq!(
            chunk,
            expected.map(|v| (v * factor).to_le_bytes()).concat(),
            "route {i}"
        );
    }
}

#[test]
#[ignore = "GB10"]
fn finite_negative_router_tail() {
    let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
    for v in [-90f32, -200f32] {
        let logits = g.upload(&v.to_le_bytes().repeat(512));
        let bias = g.upload(&[0; 2048]);
        let route = g.buf(80);
        g.run("select_route", 1, 1, 32, &[&logits, &bias, &route], &[]);
        let bytes = g.0.read_one(route).unwrap();
        for (i, pair) in bytes[..40]
            .chunks_exact(4)
            .zip(bytes[40..].chunks_exact(4))
            .enumerate()
        {
            assert_eq!(u32::from_le_bytes(pair.0.try_into().unwrap()), i as u32);
            assert!((f32::from_le_bytes(pair.1.try_into().unwrap()) - 0.316).abs() < 1e-6);
        }
    }
}

#[test]
#[ignore = "GB10"]
fn index_scores_tc_and_choose_par_edge_cases() {
    let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
    let bf = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
    let ordered_u32 = |bits: u32| -> u32 {
        if (bits & 0x8000_0000) != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        }
    };
    let host_choose_ref = |row_scores: &[u32]| -> Vec<u32> {
        let n_r = row_scores.len();
        if n_r <= 2048 {
            return (0..n_r as u32).collect();
        }
        let mut ord: Vec<u32> = row_scores.iter().copied().map(ordered_u32).collect();
        ord.sort_unstable();
        let key = ord[n_r - 2048];
        let mut out = Vec::with_capacity(2048);
        for (j, &bits) in row_scores.iter().enumerate() {
            if ordered_u32(bits) > key {
                out.push(j as u32);
            }
        }
        for (j, &bits) in row_scores.iter().enumerate() {
            if out.len() == 2048 {
                break;
            }
            if ordered_u32(bits) == key {
                out.push(j as u32);
            }
        }
        out
    };

    // 1. n = 2049 (bcnt <= 2048 and fallback), all +0.0f tie (bcnt > 2048 fallback),
    //    alternating -0.0f / +0.0f (exact signed-zero tie order), crossing 2048 inside
    //    one subbatch, and high-entropy odd-stride fast path (bcnt <= 2048).
    let cases: &[(usize, usize, usize)] = &[
        (2048, 2049, 1),   // n_r = 2049
        (4999, 5000, 1),   // all +0.0f tie (fallback bcnt > 2048)
        (4095, 4096, 1),   // alternating -0.0f / +0.0f
        (2040, 2056, 16),  // crossing 2048 inside one subbatch
        (7000, 7017, 17),  // high-entropy odd stride (fast path bcnt <= 2048)
    ];
    for (ci, &(start_pos, stride, s)) in cases.iter().enumerate() {
        let mut sc_bytes = vec![0u8; s * stride * 4];
        let mut sc_bits = vec![vec![0u32; 0]; s];
        for r in 0..s {
            let n_r = start_pos + r + 1;
            sc_bits[r].reserve(n_r);
            for j in 0..n_r {
                let v: f32 = match ci {
                    0 => if j == 2048 { 1.0 } else { 0.0 },
                    1 => 0.0,
                    2 => if j % 2 == 1 { 0.0 } else { -0.0 },
                    3 => ((j * 2654435761 + r * 97) % 1009) as f32 * 0.01 - 2.0,
                    _ => {
                        let h = (j as u32).wrapping_mul(2654435761) ^ ((r as u32).wrapping_mul(0x9e3779b1));
                        (h as f32) * 1e-6 - 1000.0
                    }
                };
                sc_bits[r].push(v.to_bits());
                let o = (r * stride + j) * 4;
                sc_bytes[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let mut hi_bytes = Vec::with_capacity(s * stride * 2);
        let mut lo_bytes = Vec::with_capacity(s * stride * 2);
        for chunk in sc_bytes.chunks_exact(4) {
            let b = u32::from_le_bytes(chunk.try_into().unwrap());
            let u = if b & 0x8000_0000 != 0 { !b } else { b ^ 0x8000_0000 };
            hi_bytes.extend_from_slice(&((u >> 16) as u16).to_le_bytes());
            lo_bytes.extend_from_slice(&((u & 0xffff) as u16).to_le_bytes());
        }
        let sc_hi = g.upload(&hi_bytes);
        let sc_lo = g.upload(&lo_bytes);
        let ids_gpu = g.buf(s * 2048 * 4);
        g.run("choose", 1, s, 256, &[&sc_hi, &sc_lo, &ids_gpu], &[start_pos, stride]);
        let b_gpu = g.0.read_one(ids_gpu).unwrap();
        let ids_par = g.buf(s * 2048 * 4);
        g.choose_par(&sc_hi, &sc_lo, &ids_par, start_pos, stride, s);
        let b_par = g.0.read_one(ids_par).unwrap();
        for r in 0..s {
            let exp = host_choose_ref(&sc_bits[r]);
            let off = r * 2048 * 4;
            let got: Vec<u32> = b_gpu[off..off + exp.len() * 4]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let got_par: Vec<u32> = b_par[off..off + exp.len() * 4]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(got, exp, "choose mismatch vs CPU ref on case {ci} row {r}");
            assert_eq!(got_par, exp, "choose_par mismatch vs CPU ref on case {ci} row {r}");
        }
    }

    // 2. index_scores_tc partial-warp queries (s = 1, 3, 5, 16) and partial/multi-64-key blocks
    //    (stride = 19, 71) over contiguous Split-IK buffers (layout shared by target and draft).
    for stride in [19usize, 71usize] {
        let mut ik_code_bytes = vec![0u8; stride * 128];
        let mut ik_scale_bytes = vec![0u8; stride * 4];
        for pos in 0..stride {
            for b in 0..128 {
                // Exact E4M3 values: +1.0 (0x38) or -1.0 (0xb8)
                ik_code_bytes[pos * 128 + b] = if (pos + b) % 3 == 0 { 0xb8 } else { 0x38 };
            }
            let sk = if pos % 2 == 0 { 1.0f32 } else { 0.5f32 };
            ik_scale_bytes[pos * 4..pos * 4 + 4].copy_from_slice(&sk.to_le_bytes());
        }
        let ik_code = g.upload(&ik_code_bytes);
        let ik_scale = g.upload(&ik_scale_bytes);
        for s in [1usize, 3, 5, 16] {
            let start_pos = stride - s;
            let mut iq_f = vec![0.0f32; s * 512];
            let mut wp_f = vec![0.0f32; s * 4];
            for r in 0..s {
                for h in 0..4 {
                    wp_f[r * 4 + h] = 0.25 * (1 + ((r + h) % 4)) as f32;
                    for j in 0..128 {
                        iq_f[(r * 4 + h) * 128 + j] = if (r + h + j) % 5 == 0 { -2.0 } else { 1.0 };
                    }
                }
            }
            let iq = g.upload(&iq_f.iter().flat_map(|&v| bf(v)).collect::<Vec<_>>());
            let wp = g.upload(&wp_f.iter().flat_map(|&v| bf(v)).collect::<Vec<_>>());
            let q_code = g.buf(s * 512);
            let qw = g.buf(s * 16);
            let (scores_hi, scores_lo) = g.split_scores(s, stride);
            g.run("pack_index_q", (s * 4).div_ceil(8), 1, 256, &[&iq, &wp, &q_code, &qw], &[s * 4]);
            g.index_scores(&q_code, &qw, &ik_code, &ik_scale, &scores_hi, &scores_lo, start_pos, stride, s, 0, 0, stride);
            let hi_b = g.0.read_one(scores_hi).unwrap();
            let lo_b = g.0.read_one(scores_lo).unwrap();
            let unorder = |u: u32| -> f32 {
                let b = if u & 0x8000_0000 != 0 { u ^ 0x8000_0000 } else { !u };
                f32::from_bits(b)
            };
            for r in 0..s {
                let n_r = start_pos + r + 1;
                for pos in 0..n_r {
                    let sk = if pos % 2 == 0 { 1.0f32 } else { 0.5f32 };
                    let mut exp = 0.0f32;
                    for h in 0..4 {
                        let mut dot = 0.0f32;
                        for j in 0..128 {
                            let kv = if (pos + j) % 3 == 0 { -1.0f32 } else { 1.0f32 };
                            dot += iq_f[(r * 4 + h) * 128 + j] * kv * sk;
                        }
                        exp += wp_f[r * 4 + h] * dot.max(0.0);
                    }
                    let o = (r * stride + pos) * 2;
                    let u = ((u16::from_le_bytes(hi_b[o..o + 2].try_into().unwrap()) as u32) << 16)
                        | (u16::from_le_bytes(lo_b[o..o + 2].try_into().unwrap()) as u32);
                    let got = unorder(u);
                    assert_eq!(got, exp, "index_scores_tc mismatch stride={stride} s={s} r={r} pos={pos}");
                }
            }
        }
    }

    // 3. index_scores_tc nonzero subbatch query offset (p.d = off = 16, s = 1) with a
    //    distinct 17th query so losing p.d during register hoisting fails immediately.
    {
        let stride = 71usize;
        let total_rows = 17usize;
        let off = 16usize;
        let s = 1usize;
        let start_pos = stride - total_rows;
        let mut ik_code_bytes = vec![0u8; stride * 128];
        let mut ik_scale_bytes = vec![0u8; stride * 4];
        for pos in 0..stride {
            for b in 0..128 {
                ik_code_bytes[pos * 128 + b] = if (pos + b) % 3 == 0 { 0xb8 } else { 0x38 };
            }
            let sk = if pos % 2 == 0 { 1.0f32 } else { 0.5f32 };
            ik_scale_bytes[pos * 4..pos * 4 + 4].copy_from_slice(&sk.to_le_bytes());
        }
        let ik_code = g.upload(&ik_code_bytes);
        let ik_scale = g.upload(&ik_scale_bytes);
        let mut iq_f = vec![0.0f32; total_rows * 512];
        let mut wp_f = vec![0.0f32; total_rows * 4];
        // Rows 0..16 carry distinct small values; row 16 carries a distinct sign/weight pattern.
        for r in 0..16 {
            for h in 0..4 {
                wp_f[r * 4 + h] = 0.25;
                for j in 0..128 {
                    iq_f[(r * 4 + h) * 128 + j] = -1.0;
                }
            }
        }
        for h in 0..4 {
            wp_f[off * 4 + h] = 0.5 * (h + 1) as f32;
            for j in 0..128 {
                iq_f[(off * 4 + h) * 128 + j] = if (h + j) % 4 == 0 { -2.0 } else { 1.5 };
            }
        }
        let iq = g.upload(&iq_f.iter().flat_map(|&v| bf(v)).collect::<Vec<_>>());
        let wp = g.upload(&wp_f.iter().flat_map(|&v| bf(v)).collect::<Vec<_>>());
        let q_code = g.buf(total_rows * 512);
        let qw = g.buf(total_rows * 16);
        let (scores_hi, scores_lo) = g.split_scores(s, stride);
        g.run(
            "pack_index_q",
            (total_rows * 4).div_ceil(8),
            1,
            256,
            &[&iq, &wp, &q_code, &qw],
            &[total_rows * 4],
        );
        g.index_scores(&q_code, &qw, &ik_code, &ik_scale, &scores_hi, &scores_lo, start_pos + off, stride, s, off, 0, stride);
        let hi_b = g.0.read_one(scores_hi).unwrap();
        let lo_b = g.0.read_one(scores_lo).unwrap();
        let unorder = |u: u32| -> f32 {
            let b = if u & 0x8000_0000 != 0 { u ^ 0x8000_0000 } else { !u };
            f32::from_bits(b)
        };
        for pos in 0..stride {
            let sk = if pos % 2 == 0 { 1.0f32 } else { 0.5f32 };
            let mut exp = 0.0f32;
            for h in 0..4 {
                let mut dot = 0.0f32;
                for j in 0..128 {
                    let kv = if (pos + j) % 3 == 0 { -1.0f32 } else { 1.0f32 };
                    dot += iq_f[(off * 4 + h) * 128 + j] * kv * sk;
                }
                exp += wp_f[off * 4 + h] * dot.max(0.0);
            }
            let u = ((u16::from_le_bytes(hi_b[pos * 2..pos * 2 + 2].try_into().unwrap()) as u32) << 16)
                | (u16::from_le_bytes(lo_b[pos * 2..pos * 2 + 2].try_into().unwrap()) as u32);
            let got = unorder(u);
            assert_eq!(got, exp, "index_scores_tc off=16 mismatch pos={pos}");
        }
    }
}

#[test]
#[ignore = "GB10"]
fn long_context_sparse_profile() {
    use std::collections::HashSet;
    use std::time::Instant;
    let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
    let sync = |buf: &Handle| {
        let _ = g.0.read_one(buf.clone()).unwrap();
    };
    let bf = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
    // Exact IEEE E4M3FN byte -> f32 decoder (non-NaN bytes) for host FP32 reference check.
    let e4m3_to_f32 = |byte: u8| -> f32 {
        let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (byte >> 3) & 0x0f;
        let mant = (byte & 0x07) as f32;
        if exp == 0 {
            sign * (mant / 8.0) * 2.0f32.powi(-6)
        } else {
            sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp as i32 - 7)
        }
    };
    let max_n = 1_031_149usize;
    let scales = [0.25f32, 0.5, 1.0, 2.0, 4.0];
    // High-entropy 524,288-row Split-IK target cache (128B ik_code + 4B ik_scale + 528B kv = 346 MiB):
    // fresh xorshift64 byte per coordinate (valid finite E4M3FN) and varied power-of-two key scales.
    let mut ik_code_bytes = vec![0u8; max_n * 128];
    let mut ik_scale_bytes = vec![0u8; max_n * 4];
    let mut kv_bytes = vec![0u8; max_n * 528];
    let mut st: u64 = 0x9e3779b97f4a7c15;
    let mut next_u64 = || -> u64 {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    for pos in 0..max_n {
        let ik_off = pos * 128;
        for blk in 0..16 {
            let mut w = next_u64();
            for j in 0..8 {
                let raw = ((w & 0xff) as u8) & 0xbf; // exponents 0..7 (finite, well-scaled)
                let code = if (raw & 0x7f) == 0x7f { 0x38 } else { raw };
                ik_code_bytes[ik_off + blk * 8 + j] = code;
                w >>= 8;
            }
        }
        let sk = scales[pos % scales.len()];
        ik_scale_bytes[pos * 4..pos * 4 + 4].copy_from_slice(&sk.to_le_bytes());
        let kv_off = pos * 528;
        for grp in 0..4 {
            kv_bytes[kv_off + grp * 132 + 128..kv_off + grp * 132 + 132]
                .copy_from_slice(&1.0f32.to_le_bytes());
        }
    }
    let ik_code = g.upload(&ik_code_bytes);
    let ik_scale = g.upload(&ik_scale_bytes);
    let kv = g.upload(&kv_bytes);
    let max_s = 16usize;
    let mut iq_f = vec![0.0f32; max_s * 512];
    for v in &mut iq_f {
        let u = (next_u64() & 0xff) as f32;
        *v = (u / 255.0 - 0.5) * 4.0;
    }
    let mut wp_f = vec![0.0f32; max_s * 4];
    for v in &mut wp_f {
        let u = (next_u64() & 0xff) as f32;
        *v = 0.25 + (u / 255.0) * 1.5;
    }
    let iq = g.upload(&iq_f.iter().flat_map(|&v| bf(v)).collect::<Vec<_>>());
    let wp = g.upload(&wp_f.iter().flat_map(|&v| bf(v)).collect::<Vec<_>>());
    let wq = g.upload(&(0..max_s * 16 * 256).flat_map(|i| bf((((i * 7) % 11) as f32 - 5.0) * 0.1)).collect::<Vec<_>>());
    let y = g.buf(max_s * 8192);
    let sync_buf = g.buf(4);

    // 1. Exact host FP32 reference check on the first 1,024 high-entropy varied keys x 16 queries
    //    (using the device's own packed E4M3 query codes + scales to isolate QMMA.SF.16832 vs FP32 dot).
    {
        let s = 16usize;
        let stride = 1024usize;
        let q_code = g.buf(s * 512);
        let qw = g.buf(s * 16);
        let (scores_hi, scores_lo) = g.split_scores(s, stride);
        g.run("pack_index_q", (s * 4).div_ceil(8), 1, 256, &[&iq, &wp, &q_code, &qw], &[s * 4]);
        g.index_scores(&q_code, &qw, &ik_code, &ik_scale, &scores_hi, &scores_lo, stride - s, stride, s, 0, 0, stride);
        let qc_b = g.0.read_one(q_code).unwrap();
        let qw_b = g.0.read_one(qw).unwrap();
        let hi_b = g.0.read_one(scores_hi).unwrap();
        let lo_b = g.0.read_one(scores_lo).unwrap();
        let unorder = |u: u32| -> f32 {
            let b = if u & 0x8000_0000 != 0 { u ^ 0x8000_0000 } else { !u };
            f32::from_bits(b)
        };
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        for r in 0..s {
            let n_r = (stride - s) + r + 1;
            for pos in 0..n_r {
                let sk = f32::from_le_bytes(ik_scale_bytes[pos * 4..pos * 4 + 4].try_into().unwrap());
                let mut ref_score = 0.0f32;
                for h in 0..4 {
                    let rh = r * 4 + h;
                    let w_s = f32::from_le_bytes(qw_b[rh * 4..rh * 4 + 4].try_into().unwrap());
                    let mut dot = 0.0f32;
                    for j in 0..128 {
                        dot += e4m3_to_f32(qc_b[rh * 128 + j]) * e4m3_to_f32(ik_code_bytes[pos * 128 + j]);
                    }
                    ref_score += w_s * dot.max(0.0);
                }
                ref_score *= sk;
                let o = (r * stride + pos) * 2;
                let u = ((u16::from_le_bytes(hi_b[o..o + 2].try_into().unwrap()) as u32) << 16)
                    | (u16::from_le_bytes(lo_b[o..o + 2].try_into().unwrap()) as u32);
                let got = unorder(u);
                assert!(
                    got.is_finite(),
                    "non-finite index_scores_tc at row {r} pos {pos}: {got}"
                );
                let abs_e = (got - ref_score).abs();
                let rel_e = abs_e / ref_score.abs().max(1e-6);
                max_abs = max_abs.max(abs_e);
                max_rel = max_rel.max(rel_e);
            }
        }
        eprintln!("HIGH-ENTROPY index_scores_tc vs host FP32 E4M3 ref (16x1024): max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
        assert!(max_rel < 1e-4, "index_scores_tc diverged from FP32 ref: abs={max_abs} rel={max_rel}");
    }

    // 2. High-entropy 64K-1.031M timing & bit-exact choose vs choose_par check.
    for &n in &[65_536usize, 262_144, 524_288, 1_031_149] {
        for &s in &[1usize, 4, 8, 16] {
            let start_pos = n - s;
            let stride = n;
            let q_code = g.buf(s * 512);
            let qw = g.buf(s * 16);
            let (scores_hi, scores_lo) = g.split_scores(s, stride.next_multiple_of(8));
            let s_stride = stride.next_multiple_of(8);
            let ids_1 = g.buf(s * 2048 * 4);
            let ids_p = g.buf(s * 2048 * 4);
            g.run("pack_index_q", (s * 4).div_ceil(8), 1, 256, &[&iq, &wp, &q_code, &qw], &[s * 4]);
            g.index_scores(&q_code, &qw, &ik_code, &ik_scale, &scores_hi, &scores_lo, start_pos, s_stride, s, 0, 0, stride);
            g.run("choose", 1, s, 256, &[&scores_hi, &scores_lo, &ids_1], &[start_pos, s_stride]);
            g.choose(&scores_hi, &scores_lo, &ids_p, start_pos, s_stride, s);
            if s >= 8 {
                g.run("attend_mqa8", 2, s, 256, &[&wq, &kv, &kv, &ids_p, &y], &[start_pos, 0, 1, 0, 0]);
            } else {
                g.run("attend", 16, s, 256, &[&wq, &kv, &kv, &ids_p, &y], &[start_pos, 0, 1, 0, 0]);
            }
            sync(&sync_buf);

            let b1 = g.0.read_one(ids_1.clone()).unwrap();
            let bp = g.0.read_one(ids_p.clone()).unwrap();
            assert_eq!(bp, b1, "choose_par diverged from single-block choose at n={n} s={s}");
            let distinct_note = if s == 1 {
                let hi0 = g.0.read_one(scores_hi.clone()).unwrap();
                let lo0 = g.0.read_one(scores_lo.clone()).unwrap();
                let mut set = HashSet::with_capacity(n.min(262_144));
                let mut zeros = 0usize;
                let mut ords = Vec::with_capacity(stride);
                for pos in 0..stride {
                    let o = ((u16::from_le_bytes(hi0[pos * 2..pos * 2 + 2].try_into().unwrap()) as u32) << 16)
                        | (u16::from_le_bytes(lo0[pos * 2..pos * 2 + 2].try_into().unwrap()) as u32);
                    if o == 0x8000_0000 || o == 0x7fff_ffff { zeros += 1; }
                    set.insert(o);
                    ords.push(o);
                }
                let cutoff_ord = bp
                    .chunks_exact(4)
                    .map(|c| ords[u32::from_le_bytes(c.try_into().unwrap()) as usize])
                    .min()
                    .unwrap();
                let mut gt_cut = 0usize;
                let mut eq_cut = 0usize;
                let mut b11 = [0u32; 2048];
                let mut b13 = [0u32; 8192];
                for &o in &ords {
                    b11[(o >> 21) as usize] += 1;
                    b13[(o >> 19) as usize] += 1;
                    if o > cutoff_ord { gt_cut += 1; } else if o == cutoff_ord { eq_cut += 1; }
                }
                let bcnt11 = b11[(cutoff_ord >> 21) as usize];
                let bcnt13 = b13[(cutoff_ord >> 19) as usize];
                let admitted_eq = 2048usize.saturating_sub(gt_cut);
                format!(
                    " | row0_distinct={} (zeros={}, bcnt11={}, bcnt13={}, cutoff_ties={}, admitted_ties={})",
                    set.len(),
                    zeros,
                    bcnt11,
                    bcnt13,
                    eq_cut,
                    admitted_eq
                )
            } else {
                String::new()
            };

            let iters = 3usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                g.run("pack_index_q", (s * 4).div_ceil(8), 1, 256, &[&iq, &wp, &q_code, &qw], &[s * 4]);
                g.index_scores(&q_code, &qw, &ik_code, &ik_scale, &scores_hi, &scores_lo, start_pos, s_stride, s, 0, 0, stride);
            }
            sync(&sync_buf);
            let idx_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                g.run("choose", 1, s, 256, &[&scores_hi, &scores_lo, &ids_1], &[start_pos, s_stride]);
            }
            sync(&sync_buf);
            let ch1_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t2 = Instant::now();
            for _ in 0..iters {
                g.choose(&scores_hi, &scores_lo, &ids_p, start_pos, s_stride, s);
            }
            sync(&sync_buf);
            let chp_ms = t2.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t3 = Instant::now();
            for _ in 0..iters {
                if s >= 8 {
                    g.run("attend_mqa8", 2, s, 256, &[&wq, &kv, &kv, &ids_p, &y], &[start_pos, 0, 1, 0, 0]);
                } else {
                    g.run("attend", 16, s, 256, &[&wq, &kv, &kv, &ids_p, &y], &[start_pos, 0, 1, 0, 0]);
                }
            }
            sync(&sync_buf);
            let att_ms = t3.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let sum = idx_ms + chp_ms + att_ms;
            eprintln!(
                "HIGH-ENTROPY n={n:7} s={s:2} | index_tc={idx_ms:6.3}ms choose_1={ch1_ms:6.3}ms choose_p={chp_ms:6.3}ms ({:.2}x) attend={att_ms:6.3}ms | sum={sum:6.3}ms/layer{distinct_note}",
                ch1_ms / chp_ms,
            );
        }
    }
}


#[cfg(test)]
mod prefix_tap_tests {
    use super::*;

    #[test]
    fn prefix_slot_accounting_and_next_readout_keys_skip_expert_markers() {
        assert_eq!(
            next_readout_keys(3),
            (
                "layers.4.attention_connection.reader.read_logit".to_owned(),
                "layers.4.attention_norm.weight".to_owned(),
            )
        );
        assert_eq!(
            next_readout_keys(5),
            (
                "layers.7.attention_connection.reader.read_logit".to_owned(),
                "layers.7.attention_norm.weight".to_owned(),
            )
        );
        assert_eq!(
            next_readout_keys(12),
            (
                "layers.14.attention_connection.reader.read_logit".to_owned(),
                "layers.14.attention_norm.weight".to_owned(),
            )
        );
        assert_eq!(
            next_readout_keys(21),
            (
                "layers.23.attention_connection.reader.read_logit".to_owned(),
                "layers.23.attention_norm.weight".to_owned(),
            )
        );
        assert_eq!(
            next_readout_keys(0),
            (
                "layers.1.ffn_connection.reader.read_logit".to_owned(),
                "layers.1.ffn_norm.weight".to_owned(),
            )
        );
        assert_eq!(
            next_readout_keys(71),
            (
                "wide_residual_readout.read_logit".to_owned(),
                "norm.weight".to_owned(),
            )
        );

        for (ms, want_layers, want_moes) in [(3usize, 4usize, 0usize), (5, 6, 1), (12, 10, 4), (21, 15, 8)] {
            let layers = slots().filter(|&(i, _, _)| i <= ms).count();
            let moes = slots().filter(|&(i, _, e)| e && i <= ms).count();
            assert_eq!((layers, moes), (want_layers, want_moes), "max_slot={ms}");
        }

        let (er, en) = next_readout_keys(21);
        assert!(tensor_needed_for_prefix("tok_embeddings.weight", 21, &er, &en));
        assert!(tensor_needed_for_prefix(&er, 21, &er, &en));
        assert!(tensor_needed_for_prefix(&en, 21, &er, &en));
        assert!(tensor_needed_for_prefix("layers.21.attention.wq.weight", 21, &er, &en));
        assert!(!tensor_needed_for_prefix("output.weight", 21, &er, &en));
        assert!(!tensor_needed_for_prefix("mtp_layers.0.attention.wq.weight", 21, &er, &en));
        assert!(!tensor_needed_for_prefix("vision_encoder.ln_pre.weight", 21, &er, &en));
        assert!(!tensor_needed_for_prefix("layers.23.attention.wq.weight", 21, &er, &en));
        assert!(tensor_needed_for_text_only("tok_embeddings.weight"));
        assert!(tensor_needed_for_text_only("layers.71.feed_forward.w2.weight"));
        assert!(tensor_needed_for_text_only("output.weight"));
        assert!(tensor_needed_for_text_only("wide_residual_readout.read_logit"));
        assert!(!tensor_needed_for_text_only("vision_encoder.ln_pre.weight"));
        assert!(!tensor_needed_for_text_only("patch_merger.merging_layer.weight"));
        assert!(!tensor_needed_for_text_only("pre_mm_projector_norm.weight"));
        assert!(!tensor_needed_for_text_only("vision_language_adapter.w_in.weight"));
        assert!(!tensor_needed_for_text_only("mtp_linear.weight"));
        assert!(!tensor_needed_for_text_only("mtp_layers.0.attention.wq.weight"));
    }

    #[test]
    #[ignore = "GB10 and NANO_PILE: validates upload_vision_only (~3.1 GiB) and NVFP4 visual impression extraction latency/cosine on real 30L Pixtral"]
    fn real_pixtral_vision_only_upload_and_nvfp4_visual_impression_check() {
        use crate::models::nano::visual_memory::{
            ImpressionConfig, NANO_VISUAL_HIDDEN, decode_visual_impression_bf16,
        };
        use std::path::Path;

        let pile_path = std::env::var("NANO_PILE")
            .expect("NANO_PILE env var must point to a Nano model pile");
        let store = crate::persist::read_model_pile_snapshot_read_only(Path::new(&pile_path))
            .unwrap();
        let snap = crate::model_collection::snapshot_model_collection_in(&store).unwrap();
        let root_id = crate::selection::select_model_root(
            snap.facts(),
            snap.store(),
            crate::selection::ModelSelector::Only,
        )
        .unwrap();
        let nano = crate::models::nano::Nano::from_snapshot(&snap, root_id).unwrap();
        let t0 = Instant::now();
        let (model, lt) = Loader::from_existing_client(CudaDevice::default(), false)
            .unwrap()
            .upload_vision_only_timed(nano)
            .unwrap();
        let (in_use, reserved) = model.memory_usage_bytes().unwrap();
        eprintln!(
            "Pixtral vision-only uploaded in {:.2}s (dense={:.2}s) | CubeCL in_use={:.2} GiB reserved={:.2} GiB",
            t0.elapsed().as_secs_f64(),
            lt.dense_upload_s,
            in_use as f64 / (1024.0 * 1024.0 * 1024.0),
            reserved as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        // Vision-only must refuse full sessions and prefix taps cleanly!
        assert!(model.session(64).is_err());
        assert!(model.tap_prefix_layers(&[1, 2], &[3]).is_err());

        for (w, h, want_tok) in [(2usize, 2usize, 1usize), (4, 4, 4), (16, 16, 16), (48, 36, 16)] {
            let mut x = (w as u64 * 1000 + h as u64) ^ 0x5EED_CAFEu64;
            let patches: Vec<u16> = (0..w * h * 588)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((x >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                    half::bf16::from_f32(u).to_bits()
                })
                .collect();
            let raw_h = model.vision(&patches, w, h).unwrap();
            let raw_bytes = model.g.0.read_one(raw_h).unwrap();
            let feats_f32: Vec<f32> = raw_bytes
                .chunks_exact(2)
                .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect();
            let (ref_rows, ref_cnt) = crate::models::nano::visual_memory::select_wordless_rows(
                &feats_f32,
                (h / 2, w / 2),
                NANO_VISUAL_HIDDEN,
                ImpressionConfig::default(),
            )
            .unwrap();
            assert_eq!(ref_cnt, want_tok);

            let t_ex = Instant::now();
            let imp = model
                .extract_visual_impression(&patches, w, h, ImpressionConfig::default())
                .unwrap();
            let ms = t_ex.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(imp.tokens, want_tok);
            assert_eq!(imp.as_bytes().len(), want_tok * 1728);
            let (dec_bf16, dec_tok) =
                decode_visual_impression_bf16(imp.as_bytes(), NANO_VISUAL_HIDDEN).unwrap();
            assert_eq!(dec_tok, want_tok);

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b_bits) in ref_rows.iter().zip(&dec_bf16) {
                let b = half::bf16::from_bits(b_bits).to_f32() as f64;
                let af = a as f64;
                dot += af * b;
                na += af * af;
                nb += b * b;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            eprintln!(
                "  grid={}x{} (merged {}x{}) -> {} tok ({} B) in {:.2} ms | NVFP4 cos={:.5}",
                w,
                h,
                h / 2,
                w / 2,
                imp.tokens,
                imp.as_bytes().len(),
                ms,
                cos
            );
            assert!(cos > 0.99, "Pixtral NVFP4 cosine too low: {cos}");
        }
    }
}
