//! Inkling 2 Mini's attention, sliding and full, in memory that does not grow
//! with the prompt: keys and values held in fixed segments, scores computed one
//! (query tile, key segment) pair at a time with an online softmax.
//!
//! What it computes is what the layers computed before, a materialised softmax
//! over `[heads, t, n]` (transformers 046bdb8c `Inkling2LoopSlidingAttention`
//! and `Inkling2LoopFullAttention`). For head `h` and the query at absolute
//! position `p`, over the visible keys `j`:
//!
//! ```text
//! s_j = q . k_j / sqrt(head_dim) + bias_h(p - j)
//! out = sum_j exp(s_j) v_j / (sum_j exp(s_j) + exp(sink_h))
//! ```
//!
//! A key is visible when `0 <= p - j` and, on a sliding layer, `p - j <
//! window`. `bias_h(d)` is the query's relative logit at distance `d` when `d <
//! rel_extent` and zero beyond. GQA: heads `g * rep .. (g + 1) * rep` read KV
//! head `g`. The log scale of a full layer is already in `q` and in the
//! relative states the caller passes.
//!
//! The online softmax starts each query row at `m = sink`, `l = 1` (the sink's
//! own term) and `o = 0`, and folds each key segment in: `m' = max(m,
//! max_j s_j)`, `l = l exp(m - m') + sum_j exp(s_j - m')`, `o = o exp(m - m') +
//! sum_j exp(s_j - m') v_j`. So the sink stays in the denominator, and a row
//! that sees no key in a segment (every `s_j` is `-inf`) leaves `m`, `l` and
//! `o` exactly as they were. The answer is the materialised softmax's up to the
//! order of the sums.
//!
//! Distances, the causal and window mask and the bias indices are built on the
//! device from two `arange`s, and only for a segment that needs them: a segment
//! wholly in the past and inside the window gets no mask, one wholly beyond
//! `rel_extent` no bias, one wholly in the future or wholly outside the window
//! is skipped.
//!
//! Memory. [`Kv`] holds a visit's keys and values in segments of
//! [`KEY_TILE`] rows, each allocated whole and filled in place, so a decode
//! step writes one row and allocates nothing. A sliding visit drops a segment
//! once no later query can see any of its keys ([`Kv::evict_before`]); a full
//! visit keeps every segment. The largest transient is a handful of `[heads,
//! QUERY_TILE, KEY_TILE]` tensors (scores, distances, bias indices, masks,
//! probabilities), never one as wide as the prompt.

use std::sync::Arc;

use burn::prelude::*;
use burn::tensor::{DType, Int};
use cubecl::cuda::CudaRuntime;
use cubecl::prelude::ComputeClient;
use cubecl::server::Handle;

use crate::models::inkling::bf16gemm::{self, Bf16W, bf16_linear_launch, to_bf16_launch};
use crate::models::inkling::flash::{self, KeyRun, KvElem};
use crate::models::inkling::fp4quant;
use crate::models::inkling::seam::{
    Bk, client_of, handle_of, handle_of_any, tensor_of, tensor_of_dt,
};
use crate::models::inkling2_loop::attend_mma;
use crate::models::inkling2_loop::rows;

/// Rows of one key/value segment, and so of one key tile.
pub const KEY_TILE: usize = 1024;

/// Queries scored together against one key segment.
pub const QUERY_TILE: usize = 1024;

/// Calls of at most this many queries (a decode step, a short draft) take the
/// fused flash-decoding kernel ([`crate::models::inkling::flash`]): one launch
/// per key segment and one to merge. Longer calls take the tensor-core kernel
/// ([`super::attend_mma`]) where it covers the shape, and otherwise the tiled
/// loop below, which launches a chain of about twenty per segment.
pub const FUSED_MAX_QUERIES: usize = 16;

/// Element storage format for a [`Kv`] cache.
///
/// Sliding-window visits always use [`KvFormat::Bf16`]. Global-attention visits
/// default to [`KvFormat::Bf16`] and may opt into [`KvFormat::Fp8E4m3`] (unscaled
/// E4M3, 2.00x smaller) or [`KvFormat::Nvfp4`] (packed E2M1 codes + block-16 E4M3
/// scales with Four-Over-Six selection, 3.556x smaller) via
/// [`super::session::MiniSession::with_global_kv_format`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvFormat {
    #[default]
    Bf16,
    Fp8E4m3,
    Nvfp4,
}

impl KvFormat {
    /// Corresponding kernel element type for [`flash`] and [`attend_mma`].
    pub fn kv_elem(self) -> KvElem {
        match self {
            KvFormat::Bf16 => KvElem::Bf16,
            KvFormat::Fp8E4m3 => KvElem::Fp8E4m3,
            KvFormat::Nvfp4 => KvElem::Nvfp4Vt,
        }
    }

    /// Exact allocated device bytes for one K+V page pair of `[tile, kv_dim]`.
    pub fn bytes_per_page(self, tile: usize, kv_dim: usize) -> usize {
        match self {
            KvFormat::Bf16 => 2 * tile * kv_dim * 2,
            KvFormat::Fp8E4m3 => 2 * tile * kv_dim,
            KvFormat::Nvfp4 => {
                assert!(
                    kv_dim.is_multiple_of(16),
                    "NVFP4 KV requires kv_dim ({kv_dim}) divisible by 16"
                );
                2 * (tile * (kv_dim / 8) * 4 + tile * (kv_dim / 16))
            }
        }
    }
}

/// Reservation of `t` contiguous rows inside one KV segment for fused direct writes.
pub(super) enum KvReserve {
    Bf16 {
        k: Handle,
        v: Handle,
        cap: usize,
        row_off: usize,
    },
    Fp8E4m3 {
        k: Handle,
        v: Handle,
        cap: usize,
        row_off: usize,
    },
    Nvfp4 {
        k_codes: Handle,
        k_scales: Handle,
        v_codes: Handle,
        v_scales: Handle,
        v_tail_f32: Handle,
        cap: usize,
        row_off: usize,
    },
}

enum KvSegment {
    Bf16 {
        k: Tensor<Bk, 2>,
        v: Tensor<Bk, 2>,
    },
    Fp8E4m3 {
        k: Handle,
        v: Handle,
        rows: usize,
        cols: usize,
        client: ComputeClient<CudaRuntime>,
        dev: burn::backend::cuda::CudaDevice,
    },
    Nvfp4 {
        k_codes: Handle,
        k_scales: Handle,
        v_codes: Handle,
        v_scales: Handle,
        rows: usize,
        cols: usize,
        client: ComputeClient<CudaRuntime>,
        dev: burn::backend::cuda::CudaDevice,
    },
}

impl KvSegment {
    fn dims(&self) -> [usize; 2] {
        match self {
            KvSegment::Bf16 { k, .. } => k.dims(),
            KvSegment::Fp8E4m3 { rows, cols, .. } | KvSegment::Nvfp4 { rows, cols, .. } => {
                [*rows, *cols]
            }
        }
    }

    fn device(&self) -> burn::backend::cuda::CudaDevice {
        match self {
            KvSegment::Bf16 { k, .. } => k.device(),
            KvSegment::Fp8E4m3 { dev, .. } | KvSegment::Nvfp4 { dev, .. } => dev.clone(),
        }
    }

    fn allocated_bytes(&self) -> usize {
        let [rows, cols] = self.dims();
        match self {
            KvSegment::Bf16 { .. } => KvFormat::Bf16.bytes_per_page(rows, cols),
            KvSegment::Fp8E4m3 { .. } => KvFormat::Fp8E4m3.bytes_per_page(rows, cols),
            KvSegment::Nvfp4 { .. } => KvFormat::Nvfp4.bytes_per_page(rows, cols),
        }
    }

    fn deep_clone(&self) -> KvSegment {
        match self {
            KvSegment::Bf16 { k, v } => {
                let [rows, cols] = k.dims();
                let client = client_of(k);
                let dev = k.device();
                let bytes = rows * cols * 2;
                let (kh, _) = handle_of_any(k.clone());
                let (vh, _) = handle_of_any(v.clone());
                let kc = rows::clone_device_buf(&client, &kh, bytes);
                let vc = rows::clone_device_buf(&client, &vh, bytes);
                KvSegment::Bf16 {
                    k: tensor_of_dt(client.clone(), dev.clone(), kc, rows, cols, DType::BF16),
                    v: tensor_of_dt(client, dev, vc, rows, cols, DType::BF16),
                }
            }
            KvSegment::Fp8E4m3 {
                k,
                v,
                rows,
                cols,
                client,
                dev,
            } => {
                let bytes = rows * cols;
                KvSegment::Fp8E4m3 {
                    k: rows::clone_device_buf(client, k, bytes),
                    v: rows::clone_device_buf(client, v, bytes),
                    rows: *rows,
                    cols: *cols,
                    client: client.clone(),
                    dev: dev.clone(),
                }
            }
            KvSegment::Nvfp4 {
                k_codes,
                k_scales,
                v_codes,
                v_scales,
                rows,
                cols,
                client,
                dev,
            } => {
                let code_bytes = rows * (cols / 8) * 4;
                let scale_bytes = rows * (cols / 16);
                KvSegment::Nvfp4 {
                    k_codes: rows::clone_device_buf(client, k_codes, code_bytes),
                    k_scales: rows::clone_device_buf(client, k_scales, scale_bytes),
                    v_codes: rows::clone_device_buf(client, v_codes, code_bytes),
                    v_scales: rows::clone_device_buf(client, v_scales, scale_bytes),
                    rows: *rows,
                    cols: *cols,
                    client: client.clone(),
                    dev: dev.clone(),
                }
            }
        }
    }

    fn to_tensors(&self, filled: usize) -> (Tensor<Bk, 2>, Tensor<Bk, 2>) {
        match self {
            KvSegment::Bf16 { k, v } => {
                let [_, c] = k.dims();
                (
                    k.clone().slice([0..filled, 0..c]),
                    v.clone().slice([0..filled, 0..c]),
                )
            }
            KvSegment::Fp8E4m3 {
                k,
                v,
                cols,
                client,
                dev,
                ..
            } => (
                rows::dequant_kv_fp8_to_f32(client, dev, k, filled, *cols),
                rows::dequant_kv_fp8_to_f32(client, dev, v, filled, *cols),
            ),
            KvSegment::Nvfp4 {
                k_codes,
                k_scales,
                v_codes,
                v_scales,
                rows,
                cols,
                client,
                dev,
            } => {
                if filled == 0 {
                    (
                        Tensor::<Bk, 2>::zeros([0, *cols], dev),
                        Tensor::<Bk, 2>::zeros([0, *cols], dev),
                    )
                } else {
                    let kh = fp4quant::dequantize_nvfp4(client, k_codes, k_scales, filled, *cols);
                    let vh = rows::dequantize_nvfp4_vt(client, v_codes, v_scales, *rows, filled, *cols);
                    (
                        tensor_of(client.clone(), dev.clone(), kh, filled, *cols),
                        tensor_of(client.clone(), dev.clone(), vh, filled, *cols),
                    )
                }
            }
        }
    }
}

/// One visit's keys and values: post-clip K and post-norm V `[rows, kv_dim]`
/// in [`KvFormat`] (BF16 by default, or opt-in FP8 E4M3 / packed NVFP4 for
/// global visits), in segments of `tile` rows, oldest first, from absolute
/// position `base`.
pub struct Kv {
    tile: usize,
    format: KvFormat,
    base: usize,
    /// Every segment but the last is full. Full segments are immutable once
    /// filled and may be shared across forked sessions via `Arc` copy-on-write.
    segs: Vec<Arc<KvSegment>>,
    /// Rows filled in the last segment.
    last: usize,
    /// 16-row f32 staging buffer for the active incomplete 16-token V^T block
    /// (used only when `format == KvFormat::Nvfp4`).
    v_tail_f32: Option<Handle>,
    /// Absolute 16-token block index currently stored in `v_tail_f32`.
    v_tail_abs_block: Option<usize>,
}

impl Kv {
    pub fn new(tile: usize) -> Kv {
        Self::with_format(tile, KvFormat::Bf16)
    }

    pub fn with_format(tile: usize, format: KvFormat) -> Kv {
        assert!(tile > 0, "a segment holds at least one row");
        if format == KvFormat::Nvfp4 {
            assert!(
                tile.is_multiple_of(64),
                "NVFP4 V^T KV cache requires tile ({tile}) divisible by 64"
            );
        }
        Kv {
            tile,
            format,
            base: 0,
            segs: Vec::new(),
            last: 0,
            v_tail_f32: None,
            v_tail_abs_block: None,
        }
    }

    fn ensure_v_tail(&mut self, c: usize, client: &ComputeClient<CudaRuntime>) -> Handle {
        self.v_tail_f32
            .get_or_insert_with(|| client.empty(16 * c * 4))
            .clone()
    }

    fn update_v_tail_block(&mut self) {
        if self.format == KvFormat::Nvfp4 {
            if self.last > 0 && !self.last.is_multiple_of(16) {
                self.v_tail_abs_block = Some((self.end() - 1) / 16);
            } else {
                self.v_tail_abs_block = None;
            }
        }
    }

    /// Storage format of every segment in this cache.
    pub fn format(&self) -> KvFormat {
        self.format
    }

    /// Corresponding kernel element type for attention launches.
    pub fn kv_elem(&self) -> KvElem {
        self.format.kv_elem()
    }

    /// Absolute position of the first row held.
    pub fn base(&self) -> usize {
        self.base
    }

    /// Rows held, dropped segments not counted.
    pub fn rows(&self) -> usize {
        match self.segs.len() {
            0 => 0,
            s => (s - 1) * self.tile + self.last,
        }
    }

    /// One past the absolute position of the last row held.
    pub fn end(&self) -> usize {
        self.base + self.rows()
    }

    /// Segments held, and the rows they are allocated for (full segments,
    /// whatever is filled).
    pub fn allocated_rows(&self) -> usize {
        self.segs.len() * self.tile
    }

    /// Total allocated device bytes across all segments (K + V, including scales
    /// for [`KvFormat::Nvfp4`]). Shared copy-on-write segments are counted in
    /// each referencing [`Kv`]; use [`Self::unique_allocated_bytes`] for the
    /// deduplicated device footprint across a group of caches.
    pub fn allocated_bytes(&self) -> usize {
        self.segs.iter().map(|s| s.allocated_bytes()).sum()
    }

    /// Deduplicated allocated device bytes across a slice of [`Kv`] caches,
    /// counting each shared `Arc` segment once.
    pub fn unique_allocated_bytes(kvs: &[&Kv]) -> usize {
        let mut seen: Vec<*const KvSegment> = Vec::new();
        let mut total = 0usize;
        for kv in kvs {
            for seg in &kv.segs {
                let ptr = Arc::as_ptr(seg);
                if !seen.contains(&ptr) {
                    seen.push(ptr);
                    total += seg.allocated_bytes();
                }
            }
        }
        total
    }

    /// Deduplicated count of allocated segments across a slice of [`Kv`]
    /// caches, counting each shared `Arc` segment once.
    pub fn unique_allocated_pages(kvs: &[&Kv]) -> usize {
        let mut seen: Vec<*const KvSegment> = Vec::new();
        for kv in kvs {
            for seg in &kv.segs {
                let ptr = Arc::as_ptr(seg);
                if !seen.contains(&ptr) {
                    seen.push(ptr);
                }
            }
        }
        seen.len()
    }

    /// Whether the trailing segment is partially filled and shared with
    /// another forked [`Kv`], so the next append will trigger a 1-page
    /// copy-on-write clone before writing.
    pub fn trailing_segment_shared(&self) -> bool {
        self.last > 0
            && self.last < self.tile
            && self
                .segs
                .last()
                .is_some_and(|seg| Arc::strong_count(seg) > 1)
    }

    /// Copy-on-write fork of this cache: all segments are shared in O(1) via
    /// `Arc::clone` with zero device bytes copied for full pages. Any later
    /// append or truncating tail write to a shared trailing segment clones only
    /// that single segment on the device before mutating it.
    pub fn fork(&self) -> Kv {
        let v_tail_f32 = match (&self.v_tail_f32, self.segs.last().map(Arc::as_ref)) {
            (Some(tail), Some(KvSegment::Nvfp4 { client, cols, .. }))
                if self.v_tail_abs_block.is_some() =>
            {
                Some(rows::clone_device_buf(client, tail, 16 * cols * 4))
            }
            _ => None,
        };
        Kv {
            tile: self.tile,
            format: self.format,
            base: self.base,
            segs: self.segs.clone(),
            last: self.last,
            v_tail_f32,
            v_tail_abs_block: self.v_tail_abs_block,
        }
    }

    /// Number of leading full segments shared by pointer identity (`Arc::ptr_eq`)
    /// between `self` and `other` with identical `base`, `tile`, and `format`.
    pub fn shared_prefix_pages(&self, other: &Kv) -> usize {
        if self.base != other.base || self.tile != other.tile || self.format != other.format {
            return 0;
        }
        let full_a = self.full_segments_len();
        let full_b = other.full_segments_len();
        let limit = full_a.min(full_b);
        let mut k = 0;
        while k < limit && Arc::ptr_eq(&self.segs[k], &other.segs[k]) {
            k += 1;
        }
        k
    }

    fn full_segments_len(&self) -> usize {
        if self.segs.is_empty() {
            0
        } else if self.last == self.tile {
            self.segs.len()
        } else {
            self.segs.len() - 1
        }
    }

    /// Ensure the trailing segment is uniquely owned before writing into it.
    fn ensure_last_unique(&mut self) {
        if let Some(last) = self.segs.last_mut()
            && Arc::strong_count(last) > 1
        {
            *last = Arc::new(last.deep_clone());
        }
    }

    fn alloc_empty_segment(
        &mut self,
        c: usize,
        client: &ComputeClient<CudaRuntime>,
        dev: &burn::backend::cuda::CudaDevice,
    ) {
        let seg = match self.format {
            KvFormat::Bf16 => {
                let bytes = self.tile * c * 2;
                let k = tensor_of_dt(
                    client.clone(),
                    dev.clone(),
                    client.empty(bytes),
                    self.tile,
                    c,
                    DType::BF16,
                );
                let v = tensor_of_dt(
                    client.clone(),
                    dev.clone(),
                    client.empty(bytes),
                    self.tile,
                    c,
                    DType::BF16,
                );
                KvSegment::Bf16 { k, v }
            }
            KvFormat::Fp8E4m3 => {
                let bytes = self.tile * c;
                KvSegment::Fp8E4m3 {
                    k: client.empty(bytes),
                    v: client.empty(bytes),
                    rows: self.tile,
                    cols: c,
                    client: client.clone(),
                    dev: dev.clone(),
                }
            }
            KvFormat::Nvfp4 => {
                assert!(
                    c.is_multiple_of(16),
                    "NVFP4 KV cache requires kv_dim ({c}) divisible by 16"
                );
                let code_bytes = self.tile * (c / 8) * 4;
                let scale_bytes = self.tile * (c / 16);
                let zero_scales = vec![0u8; scale_bytes];
                KvSegment::Nvfp4 {
                    k_codes: client.empty(code_bytes),
                    k_scales: client.empty(scale_bytes),
                    v_codes: client.empty(code_bytes),
                    v_scales: client.create_from_slice(&zero_scales),
                    rows: self.tile,
                    cols: c,
                    client: client.clone(),
                    dev: dev.clone(),
                }
            }
        };
        self.segs.push(Arc::new(seg));
        self.last = 0;
    }

    /// Reserve `t` contiguous rows inside a single segment of any [`KvFormat`],
    /// returning `None` if `t == 0` or `t` would span multiple segments.
    pub(super) fn try_reserve_single_segment_any(
        &mut self,
        t: usize,
        c: usize,
        client: &ComputeClient<CudaRuntime>,
        dev: &burn::backend::cuda::CudaDevice,
    ) -> Option<KvReserve> {
        if t == 0 || t > self.tile {
            return None;
        }
        if let Some(held) = self.segs.last() {
            assert_eq!(held.dims()[1], c, "the cache holds rows of one width");
        }
        let need_new = self.segs.is_empty() || self.last == self.tile;
        if !need_new && self.last + t > self.tile {
            return None;
        }
        if need_new {
            self.alloc_empty_segment(c, client, dev);
        } else {
            self.ensure_last_unique();
        }
        let v_tail_f32 = if self.format == KvFormat::Nvfp4 {
            Some(self.ensure_v_tail(c, client))
        } else {
            None
        };
        let row_off = self.last;
        self.last += t;
        self.update_v_tail_block();
        let cap = self.tile;
        let seg = self.segs.last().expect("a segment to fill").as_ref();
        Some(match seg {
            KvSegment::Bf16 { k, v } => {
                let (kh, kdt) = handle_of_any(k.clone());
                let (vh, vdt) = handle_of_any(v.clone());
                debug_assert_eq!((kdt, vdt), (DType::BF16, DType::BF16));
                KvReserve::Bf16 {
                    k: kh,
                    v: vh,
                    cap,
                    row_off,
                }
            }
            KvSegment::Fp8E4m3 { k, v, .. } => KvReserve::Fp8E4m3 {
                k: k.clone(),
                v: v.clone(),
                cap,
                row_off,
            },
            KvSegment::Nvfp4 {
                k_codes,
                k_scales,
                v_codes,
                v_scales,
                ..
            } => KvReserve::Nvfp4 {
                k_codes: k_codes.clone(),
                k_scales: k_scales.clone(),
                v_codes: v_codes.clone(),
                v_scales: v_scales.clone(),
                v_tail_f32: v_tail_f32.expect("nvfp4 v_tail"),
                cap,
                row_off,
            },
        })
    }

    /// Reserve `t` contiguous rows inside a single BF16 KV segment, returning
    /// `(k_handle, v_handle, cap_rows, row_off)` when `t` fits without crossing
    /// a segment boundary. Returns `None` if `t == 0`, the cache is not BF16,
    /// or `t` would span multiple segments (leaving `self` unchanged).
    pub fn try_reserve_single_segment(
        &mut self,
        t: usize,
        c: usize,
        client: &ComputeClient<CudaRuntime>,
        dev: &burn::backend::cuda::CudaDevice,
    ) -> Option<(Handle, Handle, usize, usize)> {
        if self.format != KvFormat::Bf16 {
            return None;
        }
        match self.try_reserve_single_segment_any(t, c, client, dev)? {
            KvReserve::Bf16 { k, v, cap, row_off } => Some((k, v, cap, row_off)),
            _ => unreachable!(),
        }
    }

    /// Reserve up to `max_rows` contiguous rows inside the tail BF16 segment
    /// (allocating a fresh segment if empty or full), returning
    /// `(k_handle, v_handle, cap_rows, row_off, take)`.
    pub(super) fn reserve_chunk(
        &mut self,
        max_rows: usize,
        c: usize,
        client: &ComputeClient<CudaRuntime>,
        dev: &burn::backend::cuda::CudaDevice,
    ) -> (Handle, Handle, usize, usize, usize) {
        assert_eq!(
            self.format,
            KvFormat::Bf16,
            "reserve_chunk is BF16-only (sliding layers)"
        );
        assert!(max_rows > 0, "reserve_chunk requires at least one row");
        if let Some(held) = self.segs.last() {
            assert_eq!(held.dims()[1], c, "the cache holds rows of one width");
        }
        if self.segs.is_empty() || self.last == self.tile {
            self.alloc_empty_segment(c, client, dev);
        } else {
            self.ensure_last_unique();
        }
        let take = (self.tile - self.last).min(max_rows);
        let seg = self.segs.last().expect("a segment to fill").as_ref();
        let (kh, vh) = match seg {
            KvSegment::Bf16 { k, v } => {
                let (kh, kdt) = handle_of_any(k.clone());
                let (vh, vdt) = handle_of_any(v.clone());
                debug_assert_eq!((kdt, vdt), (DType::BF16, DType::BF16));
                (kh, vh)
            }
            _ => unreachable!(),
        };
        let row_off = self.last;
        self.last += take;
        (kh, vh, self.tile, row_off, take)
    }

    /// Append pre-clip f32 keys `k` and pre-norm f32 values `v` (`[t, kvh * hd]`),
    /// applying per-head L2-clip to `k` and unit-RMS to `v` and writing directly
    /// into the cache segments in `self.format` without BF16 materialization.
    pub fn append_scaled_f32(
        &mut self,
        k: &Tensor<Bk, 2>,
        v: &Tensor<Bk, 2>,
        qk_clip: f32,
        eps: f64,
        kvh: usize,
        hd: usize,
    ) {
        let [t, c] = k.dims();
        assert_eq!(c, kvh * hd);
        assert_eq!(v.dims(), [t, c], "keys and values are the same shape");
        if let Some(held) = self.segs.last() {
            assert_eq!(held.dims()[1], c, "the cache holds rows of one width");
        }
        let client = client_of(k);
        let dev = k.device();
        let v_tail = if self.format == KvFormat::Nvfp4 {
            Some(self.ensure_v_tail(c, &client))
        } else {
            None
        };
        let mut i = 0;
        while i < t {
            if self.segs.is_empty() || self.last == self.tile {
                self.alloc_empty_segment(c, &client, &dev);
            } else {
                self.ensure_last_unique();
            }
            let take = (self.tile - self.last).min(t - i);
            let seg = self.segs.last().expect("a segment to fill").as_ref();
            match seg {
                KvSegment::Bf16 { k: sk, v: sv } => {
                    let (kh, _) = handle_of_any(sk.clone());
                    let (vh, _) = handle_of_any(sv.clone());
                    rows::scale_into_kv_bf16(
                        k, i, take, &kh, self.tile, self.last, qk_clip, kvh, hd, true,
                    );
                    rows::scale_into_kv_bf16(
                        v, i, take, &vh, self.tile, self.last, eps as f32, kvh, hd, false,
                    );
                }
                KvSegment::Fp8E4m3 { k: kh, v: vh, .. } => {
                    rows::scale_into_kv_fp8(
                        k, i, take, kh, self.tile, self.last, qk_clip, kvh, hd, true,
                    );
                    rows::scale_into_kv_fp8(
                        v, i, take, vh, self.tile, self.last, eps as f32, kvh, hd, false,
                    );
                }
                KvSegment::Nvfp4 {
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                    ..
                } => {
                    rows::scale_into_kv_nvfp4(
                        k, i, take, k_codes, k_scales, self.tile, self.last, qk_clip, kvh, hd, true,
                    );
                    rows::scale_v_into_kv_nvfp4_vt(
                        v,
                        i,
                        take,
                        v_tail.as_ref().expect("nvfp4 v_tail"),
                        v_codes,
                        v_scales,
                        self.tile,
                        self.last,
                        eps as f32,
                        kvh,
                        hd,
                    );
                }
            }
            self.last += take;
            i += take;
        }
        self.update_v_tail_block();
    }

    /// Append `k` and `v` (`[t, kv_dim]`) at positions `end() ..`, quantized to
    /// `self.format`.
    pub fn append(&mut self, k: Tensor<Bk, 2>, v: Tensor<Bk, 2>) {
        let [t, c] = k.dims();
        assert_eq!(v.dims(), [t, c], "keys and values are the same shape");
        if let Some(held) = self.segs.last() {
            assert_eq!(held.dims()[1], c, "the cache holds rows of one width");
        }
        let client = client_of(&k);
        let dev = k.device();
        match self.format {
            KvFormat::Bf16 => {
                let (k, v) = (k.cast(DType::BF16), v.cast(DType::BF16));
                let mut i = 0;
                while i < t {
                    if self.segs.is_empty() || self.last == self.tile {
                        self.alloc_empty_segment(c, &client, &dev);
                    } else {
                        self.ensure_last_unique();
                    }
                    let take = (self.tile - self.last).min(t - i);
                    let rows_range = self.last..self.last + take;
                    let seg = self.segs.pop().expect("a segment to fill");
                    let (sk, sv) = match Arc::try_unwrap(seg)
                        .ok()
                        .expect("unique trailing BF16 segment")
                    {
                        KvSegment::Bf16 { k, v } => (k, v),
                        _ => unreachable!(),
                    };
                    let sk = sk.slice_assign(
                        [rows_range.clone(), 0..c],
                        k.clone().slice([i..i + take, 0..c]),
                    );
                    let sv =
                        sv.slice_assign([rows_range, 0..c], v.clone().slice([i..i + take, 0..c]));
                    self.segs.push(Arc::new(KvSegment::Bf16 { k: sk, v: sv }));
                    self.last += take;
                    i += take;
                }
            }
            KvFormat::Fp8E4m3 => {
                let k = if k.dtype() == DType::F32 {
                    k
                } else {
                    k.cast(DType::F32)
                };
                let v = if v.dtype() == DType::F32 {
                    v
                } else {
                    v.cast(DType::F32)
                };
                let mut i = 0;
                while i < t {
                    if self.segs.is_empty() || self.last == self.tile {
                        self.alloc_empty_segment(c, &client, &dev);
                    } else {
                        self.ensure_last_unique();
                    }
                    let take = (self.tile - self.last).min(t - i);
                    let (kh, vh) = match self.segs.last().expect("a segment to fill").as_ref() {
                        KvSegment::Fp8E4m3 { k, v, .. } => (k, v),
                        _ => unreachable!(),
                    };
                    rows::quantize_into_kv_fp8(&k, i, take, kh, self.tile, self.last);
                    rows::quantize_into_kv_fp8(&v, i, take, vh, self.tile, self.last);
                    self.last += take;
                    i += take;
                }
            }
            KvFormat::Nvfp4 => {
                let k = if k.dtype() == DType::F32 {
                    k
                } else {
                    k.cast(DType::F32)
                };
                let v = if v.dtype() == DType::F32 {
                    v
                } else {
                    v.cast(DType::F32)
                };
                let v_tail = self.ensure_v_tail(c, &client);
                let mut i = 0;
                while i < t {
                    if self.segs.is_empty() || self.last == self.tile {
                        self.alloc_empty_segment(c, &client, &dev);
                    } else {
                        self.ensure_last_unique();
                    }
                    let take = (self.tile - self.last).min(t - i);
                    let (kc, ks, vc, vs) =
                        match self.segs.last().expect("a segment to fill").as_ref() {
                        KvSegment::Nvfp4 {
                            k_codes,
                            k_scales,
                            v_codes,
                            v_scales,
                            ..
                        } => (k_codes, k_scales, v_codes, v_scales),
                        _ => unreachable!(),
                    };
                    rows::quantize_into_kv_nvfp4(&k, i, take, kc, ks, self.tile, self.last);
                    rows::quantize_v_into_kv_nvfp4_vt(
                        &v, i, take, &v_tail, vc, vs, self.tile, self.last,
                    );
                    self.last += take;
                    i += take;
                }
                self.update_v_tail_block();
            }
        }
    }

    /// Forget every row at absolute position `end` and after. The rows left
    /// are untouched; what is past them in the last segment is dead.
    pub fn truncate(&mut self, end: usize) {
        assert!(
            end >= self.base && end <= self.end(),
            "truncate to {end} outside {}..{}",
            self.base,
            self.end()
        );
        if end == self.end() {
            return;
        }
        let rows = end - self.base;
        self.segs.truncate(rows.div_ceil(self.tile));
        self.last = match self.segs.len() {
            0 => 0,
            s => rows - (s - 1) * self.tile,
        };
        if self.format == KvFormat::Nvfp4 {
            if self.last == 0 || self.last.is_multiple_of(64) {
                self.v_tail_abs_block = None;
            } else {
                let target_block = if !self.last.is_multiple_of(16) {
                    Some((end - 1) / 16)
                } else {
                    None
                };
                let same_block = target_block.is_some() && self.v_tail_abs_block == target_block;
                self.ensure_last_unique();
                let (vc, vs, cols, client) =
                    match self.segs.last().expect("last nvfp4 seg").as_ref() {
                    KvSegment::Nvfp4 {
                        v_codes,
                        v_scales,
                        cols,
                        client,
                        ..
                    } => (v_codes.clone(), v_scales.clone(), *cols, client.clone()),
                    _ => unreachable!(),
                };
                let v_tail = self.ensure_v_tail(cols, &client);
                rows::truncate_kv_nvfp4_vt_tail(
                    &client,
                    &v_tail,
                    &vc,
                    &vs,
                    self.tile,
                    self.last,
                    same_block,
                    cols,
                );
                self.v_tail_abs_block = target_block;
            }
        }
    }

    /// Drop every whole segment whose rows all sit before absolute position
    /// `first`. The segment holding `first`, and the one being filled, stay.
    pub fn evict_before(&mut self, first: usize) {
        while self.segs.len() > 1 && self.base + self.tile <= first {
            self.segs.remove(0);
            self.base += self.tile;
        }
    }

    /// `(absolute position of row 0, keys, values)` of each segment, cut to
    /// its filled rows. For quantized formats, dequantizes on-demand to f32
    /// (diagnostic/fallback path only).
    pub fn segments(&self) -> impl Iterator<Item = (usize, Tensor<Bk, 2>, Tensor<Bk, 2>)> + '_ {
        let n = self.segs.len();
        self.segs.iter().enumerate().map(move |(s, seg)| {
            let rows = if s + 1 == n { self.last } else { self.tile };
            let (k, v) = seg.to_tensors(rows);
            (self.base + s * self.tile, k, v)
        })
    }

    /// Whole allocated BF16 segments `(base, k_full, v_full, filled_rows)` without slicing,
    /// for BF16 callers (such as the drafter) that pass full segment buffers directly to kernels.
    pub(super) fn whole_segments(
        &self,
    ) -> impl Iterator<Item = (usize, &Tensor<Bk, 2>, &Tensor<Bk, 2>, usize)> + '_ {
        let n = self.segs.len();
        self.segs.iter().enumerate().map(move |(s, seg)| {
            let rows = if s + 1 == n { self.last } else { self.tile };
            match seg.as_ref() {
                KvSegment::Bf16 { k, v } => (self.base + s * self.tile, k, v, rows),
                _ => panic!(
                    "whole_segments requires BF16 KV cache (found {:?})",
                    self.format
                ),
            }
        })
    }

    fn joined(&self, which: usize) -> Option<Tensor<Bk, 2>> {
        let parts: Vec<Tensor<Bk, 2>> = self
            .segments()
            .map(|(_, k, v)| if which == 0 { k } else { v })
            .collect();
        (!parts.is_empty()).then(|| Tensor::cat(parts, 0).cast(DType::F32))
    }

    /// Every key held, `[rows, kv_dim]`, as one f32 tensor: for the comparison
    /// binaries and [`super::session::VisitDigest`].
    pub fn keys(&self) -> Option<Tensor<Bk, 2>> {
        self.joined(0)
    }

    /// Every value held, as [`Self::keys`].
    pub fn values(&self) -> Option<Tensor<Bk, 2>> {
        self.joined(1)
    }
}

/// The fixed shape of one attention.
#[derive(Debug, Clone, Copy)]
pub struct AttnShape {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rel_extent: usize,
    /// `Some(w)` on a sliding layer: a key `w` or more positions back is not
    /// visible.
    pub window: Option<usize>,
}

/// A layer's relative projection `[d_rel, rel_extent]`: transposed, as the
/// weight of a BF16 GEMM, zeros filling a shape that does not tile.
pub struct RelProj {
    pub(super) w: Bf16W,
    pub(super) d_rel: usize,
    pub(super) rel_extent: usize,
}

impl RelProj {
    /// From the stored BF16 bytes, row order.
    pub fn new(
        client: &ComputeClient<CudaRuntime>,
        bytes: &[u8],
        d_rel: usize,
        rel_extent: usize,
    ) -> RelProj {
        assert_eq!(
            bytes.len(),
            d_rel * rel_extent * 2,
            "the projection is [{d_rel}, {rel_extent}] BF16"
        );
        let (n, k) = (
            rel_extent.next_multiple_of(bf16gemm::NTILE),
            d_rel.next_multiple_of(bf16gemm::KTILE),
        );
        let mut t = vec![0u8; n * k * 2];
        for (i, x) in bytes.chunks_exact(2).enumerate() {
            let at = (i % rel_extent * k + i / rel_extent) * 2;
            t[at..at + 2].copy_from_slice(x);
        }
        RelProj {
            w: Bf16W {
                h: client.create_from_slice(&t),
                n,
                k,
                align: 16,
            },
            d_rel,
            rel_extent,
        }
    }

    /// Padded inner dimension (`d_rel` rounded up to `KTILE`) expected by [`Self::table_bf16`].
    pub fn padded_k(&self) -> usize {
        self.w.k
    }

    /// Transposed BF16 weight `[rel_w_rows, padded_k()]` (row-major per distance `d`).
    pub(crate) fn weight(&self) -> (&Handle, usize, usize) {
        (&self.w.h, self.w.n, self.w.k)
    }

    /// Relative-bias table from a pre-padded BF16 `[pad_rows, padded_k()]` buffer.
    fn table_bf16(
        &self,
        client: &ComputeClient<CudaRuntime>,
        dev: &burn::backend::cuda::CudaDevice,
        rel_bf16: &Handle,
        m: usize,
        pad_rows: usize,
    ) -> Handle {
        let out = bf16_linear_launch(client, rel_bf16, &self.w.h, pad_rows, self.w.k, self.w.n);
        if self.w.n == self.rel_extent {
            return out;
        }
        handle_of(
            tensor_of(client.clone(), dev.clone(), out, pad_rows, self.w.n)
                .slice([0..m, 0..self.rel_extent]),
        )
    }

    /// The relative-bias table of `rel`'s rows, f32 `[rows at least, rel_extent]`:
    /// the product of BF16 operands, as upstream's, in an f32 accumulator.
    /// Burn's f32 matmul multiplies in TF32, which is neither.
    fn table(&self, client: &ComputeClient<CudaRuntime>, rel: Tensor<Bk, 2>) -> Handle {
        let [m, _] = rel.dims();
        let dev = rel.device();
        let pad = m.next_multiple_of(bf16gemm::MTILE);
        let rel = match self.w.k - self.d_rel {
            0 => rel,
            more => Tensor::cat(vec![rel, Tensor::zeros([m, more], &dev)], 1),
        };
        let a = to_bf16_launch(client, &handle_of(rel), m * self.w.k, pad * self.w.k);
        self.table_bf16(client, &dev, &a, m, pad)
    }
}

impl AttnShape {
    /// The operands of [`attend`] are what this shape says they are, and on
    /// one device. The kernels launch unchecked over extents named by the
    /// shape, so this comes before any handle is taken.
    fn check(
        &self,
        q: &Tensor<Bk, 3>,
        rel: &Tensor<Bk, 2>,
        rel_proj: &RelProj,
        sinks: &Tensor<Bk, 2>,
        kv: &Kv,
    ) {
        let AttnShape {
            heads,
            kv_heads,
            head_dim,
            rel_extent,
            ..
        } = *self;
        assert!(
            kv_heads > 0 && heads > 0 && heads % kv_heads == 0 && head_dim > 0 && rel_extent > 0,
            "attention operand: {self:?} is not a grouping of heads"
        );
        let [t, _, _] = q.dims();
        let [_, d_rel] = rel.dims();
        assert!(t > 0, "attention operand: no queries");
        assert_eq!(
            q.dims(),
            [t, heads, head_dim],
            "attention operand: queries of {self:?}"
        );
        assert_eq!(
            rel.dims(),
            [t * heads, d_rel],
            "attention operand: relative states of {t} queries of {self:?}"
        );
        assert_eq!(
            [rel_proj.d_rel, rel_proj.rel_extent],
            [d_rel, rel_extent],
            "attention operand: the relative projection of {self:?}"
        );
        assert_eq!(
            sinks.dims(),
            [t, heads],
            "attention operand: sinks of {t} queries of {self:?}"
        );
        let dev = q.device();
        for (what, d) in [("relative states", rel.device()), ("sinks", sinks.device())] {
            assert!(
                d == dev,
                "attention operand: the {what} are on {d:?}, the queries on {dev:?}"
            );
        }
        for seg in &kv.segs {
            assert_eq!(
                seg.dims(),
                [kv.tile, kv_heads * head_dim],
                "attention operand: keys of {self:?}"
            );
            assert!(
                seg.device() == dev,
                "attention operand: the cache is on {:?}, the queries on {dev:?}",
                seg.device()
            );
        }
    }
}

/// Whether [`attend_prepped`] wants `q` pre-cast to `DType::BF16` for `(a, t)`.
pub fn wants_bf16_q(a: &AttnShape, t: usize) -> bool {
    t > FUSED_MAX_QUERIES && attend_mma::applies(a.heads, a.kv_heads, a.head_dim)
}

/// [`attend`] taking pre-clipped `q` (already BF16 when [`wants_bf16_q`] holds,
/// F32 otherwise) and pre-padded BF16 `rel_bf16` (`[rel_pad_rows, rel_proj.padded_k()]`)
/// from [`rows::attn_qrs_prep`].
#[allow(clippy::too_many_arguments)]
pub fn attend_prepped(
    a: &AttnShape,
    q: Tensor<Bk, 3>,
    rel_bf16: Handle,
    rel_pad_rows: usize,
    rel_proj: &RelProj,
    sinks: Tensor<Bk, 2>,
    kv: &Kv,
    first: usize,
    query_tile: usize,
) -> Tensor<Bk, 2> {
    let [t, heads, hd] = q.dims();
    assert!(t > 0, "attention operand: no queries");
    assert_eq!(
        [heads, hd],
        [a.heads, a.head_dim],
        "attention operand: queries of {a:?}"
    );
    assert_eq!(
        sinks.dims(),
        [t, heads],
        "attention operand: sinks of {t} queries of {a:?}"
    );
    assert_eq!(
        kv.end(),
        first + t,
        "the cache holds exactly the keys up to the call's last query"
    );
    let dev = q.device();
    let client = client_of(&q);
    if wants_bf16_q(a, t) && attend_mma::applies_rel(rel_proj.padded_k()) {
        let scale = (hd as f32).powf(-0.5);
        let q = if q.dtype() == DType::BF16 {
            q.reshape([t, heads * hd])
        } else {
            q.reshape([t, heads * hd]).cast(DType::BF16)
        };
        let held = held_segments(kv);
        let (rel_w, rel_w_rows, d_rel_pad) = rel_proj.weight();
        let runs = visible_runs(&held, a.window, first, t);
        let (q_h, _) = handle_of_any(q);
        let sink_h = handle_of(sinks);
        let out = attend_mma::attend_mma_launch_kv(
            &client,
            &q_h,
            &runs,
            kv.kv_elem(),
            &rel_bf16,
            rel_w,
            rel_w_rows,
            d_rel_pad,
            &sink_h,
            t,
            first,
            heads,
            a.kv_heads,
            hd,
            a.rel_extent,
            a.window,
            scale,
        );
        return tensor_of(client, dev, out, t, heads * hd);
    }
    if t <= FUSED_MAX_QUERIES {
        let rows = flash::decode_rows(heads / a.kv_heads);
        if flash::applies(heads, a.kv_heads, hd, rows) && kv.rows() > 0 {
            let rel_h = rel_proj.table_bf16(&client, &dev, &rel_bf16, t * heads, rel_pad_rows);
            let q = if q.dtype() == DType::F32 {
                q.reshape([t, heads * hd])
            } else {
                q.reshape([t, heads * hd]).cast(DType::F32)
            };
            let q_h = handle_of(q);
            let sink_h = handle_of(sinks);
            let held = held_segments(kv);
            let runs = visible_runs(&held, a.window, first, t);
            let scale = (hd as f32).powf(-0.5);
            let out = flash::flash_attention_launch_sinked(
                &client,
                &q_h,
                &runs,
                &rel_h,
                &sink_h,
                kv.kv_elem(),
                t,
                first,
                heads,
                a.kv_heads,
                hd,
                a.rel_extent,
                a.window,
                scale,
                rows,
            );
            return tensor_of(client, dev, out, t, heads * hd);
        }
    }
    let q = if q.dtype() == DType::F32 {
        q
    } else {
        q.cast(DType::F32)
    };
    let rel = tensor_of_dt(
        client,
        dev,
        rel_bf16,
        rel_pad_rows,
        rel_proj.padded_k(),
        DType::BF16,
    )
    .slice([0..t * heads, 0..rel_proj.d_rel])
    .cast(DType::F32);
    attend(a, q, rel, rel_proj, sinks, kv, first, query_tile)
}

/// [`attend_prepped`] followed by `bf16(o * sigmoid(packed[:, gate_off..]))`,
/// fusing the sigmoid gate and BF16 cast into [`attend_mma`]'s finalizing
/// epilogue whenever `attend_mma` runs with `slots == 1` and even gate alignment.
#[allow(clippy::too_many_arguments)]
pub fn attend_prepped_gated_bf16(
    a: &AttnShape,
    q: Tensor<Bk, 3>,
    rel_bf16: Handle,
    rel_pad_rows: usize,
    rel_proj: &RelProj,
    sinks: Tensor<Bk, 2>,
    packed: &Tensor<Bk, 2>,
    gate_off: usize,
    kv: &Kv,
    first: usize,
    query_tile: usize,
) -> Tensor<Bk, 2> {
    let [t, heads, hd] = q.dims();
    let [pt, gate_stride] = packed.dims();
    assert_eq!(pt, t, "attention gate: row count matches queries");
    if wants_bf16_q(a, t)
        && attend_mma::applies_rel(rel_proj.padded_k())
        && gate_stride.is_multiple_of(2)
        && gate_off.is_multiple_of(2)
    {
        assert!(t > 0, "attention operand: no queries");
        assert_eq!(
            [heads, hd],
            [a.heads, a.head_dim],
            "attention operand: queries of {a:?}"
        );
        assert_eq!(
            sinks.dims(),
            [t, heads],
            "attention operand: sinks of {t} queries of {a:?}"
        );
        assert_eq!(
            kv.end(),
            first + t,
            "the cache holds exactly the keys up to the call's last query"
        );
        let (gate_h, gate_dt) = handle_of_any(packed.clone());
        if matches!(gate_dt, DType::BF16 | DType::F32) {
            let dev = q.device();
            let client = client_of(&q);
            let scale = (hd as f32).powf(-0.5);
            let q = if q.dtype() == DType::BF16 {
                q.reshape([t, heads * hd])
            } else {
                q.reshape([t, heads * hd]).cast(DType::BF16)
            };
            let held = held_segments(kv);
            let (rel_w, rel_w_rows, d_rel_pad) = rel_proj.weight();
            let runs = visible_runs(&held, a.window, first, t);
            let (q_h, _) = handle_of_any(q);
            let sink_h = handle_of(sinks);
            let out = match gate_dt {
                DType::BF16 => attend_mma::attend_mma_launch_gated_bf16::<_, half::bf16>(
                    &client,
                    &q_h,
                    &runs,
                    kv.kv_elem(),
                    &rel_bf16,
                    rel_w,
                    rel_w_rows,
                    d_rel_pad,
                    &sink_h,
                    &gate_h,
                    gate_stride,
                    gate_off,
                    t,
                    first,
                    heads,
                    a.kv_heads,
                    hd,
                    a.rel_extent,
                    a.window,
                    scale,
                ),
                DType::F32 => attend_mma::attend_mma_launch_gated_bf16::<_, f32>(
                    &client,
                    &q_h,
                    &runs,
                    kv.kv_elem(),
                    &rel_bf16,
                    rel_w,
                    rel_w_rows,
                    d_rel_pad,
                    &sink_h,
                    &gate_h,
                    gate_stride,
                    gate_off,
                    t,
                    first,
                    heads,
                    a.kv_heads,
                    hd,
                    a.rel_extent,
                    a.window,
                    scale,
                ),
                _ => unreachable!(),
            };
            return match out {
                attend_mma::GatedMmaOut::Bf16(h) => {
                    tensor_of_dt(client, dev, h, t, heads * hd, DType::BF16)
                }
                attend_mma::GatedMmaOut::F32(h) => {
                    let p_f32 = if packed.dtype() == DType::F32 {
                        packed.clone()
                    } else {
                        packed.clone().cast(DType::F32)
                    };
                    rows::gated_sigmoid_to_bf16(
                        tensor_of(client, dev, h, t, heads * hd),
                        &p_f32,
                        gate_off,
                    )
                }
            };
        }
    }
    let o = attend_prepped(
        a,
        q,
        rel_bf16,
        rel_pad_rows,
        rel_proj,
        sinks,
        kv,
        first,
        query_tile,
    );
    let p_f32 = if packed.dtype() == DType::F32 {
        packed.clone()
    } else {
        packed.clone().cast(DType::F32)
    };
    rows::gated_sigmoid_to_bf16(o, &p_f32, gate_off)
}

/// Exact causal+sinked attention mass from queries in `query_range` onto keys
/// in `key_range` for a single full-attention visit whose cache holds `0..t`.
///
/// Returns `(mean_over_heads, max_over_heads)` of length `key_range.len()`,
/// where each head's score for key `k` is its mean softmax probability across
/// `q in query_range`. Used off the hot path by visual-memory attention probes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_key_mass(
    a: &AttnShape,
    q: &Tensor<Bk, 3>,
    rel_bf16: &Handle,
    rel_pad_rows: usize,
    rel_proj: &RelProj,
    sinks: &Tensor<Bk, 2>,
    kv: &Kv,
    key_range: std::ops::Range<usize>,
    query_range: std::ops::Range<usize>,
) -> (Vec<f32>, Vec<f32>, Vec<Vec<f32>>) {
    let [t, heads, hd] = q.dims();
    let kvh = a.kv_heads;
    let rep = heads / kvh;
    let e = a.rel_extent;
    assert_eq!(kv.base(), 0, "attn_key_mass expects a single-span cache from 0");
    assert_eq!(kv.end(), t, "attn_key_mass expects cache end == query len");
    assert!(
        key_range.start <= key_range.end && key_range.end <= t,
        "key_range {key_range:?} outside 0..{t}"
    );
    assert!(
        query_range.start < query_range.end && query_range.end <= t,
        "query_range {query_range:?} outside 0..{t}"
    );
    let nk = key_range.len();
    if nk == 0 {
        return (Vec::new(), Vec::new(), vec![Vec::new(); heads]);
    }
    let tq = query_range.len();
    let dev = q.device();
    let client = client_of(q);

    let q_f32 = if q.dtype() == DType::F32 {
        q.clone()
    } else {
        q.clone().cast(DType::F32)
    };
    let q_sub = q_f32
        .slice([query_range.clone(), 0..heads, 0..hd])
        .swap_dims(0, 1); // [heads, tq, hd]
    let k_all = kv
        .keys()
        .expect("attn_key_mass: non-empty kv")
        .reshape([t, kvh, 1, hd])
        .repeat_dim(2, rep)
        .reshape([t, heads, hd])
        .swap_dims(0, 1); // [heads, t, hd]
    let scores_t = q_sub.matmul(k_all.swap_dims(1, 2)); // [heads, tq, t]
    let scores_vec: Vec<f32> = scores_t
        .into_data()
        .convert::<f32>()
        .to_vec()
        .expect("scores f32");

    let rel_h = rel_proj.table_bf16(&client, &dev, rel_bf16, t * heads, rel_pad_rows);
    let rel_sub = tensor_of(client, dev, rel_h, t * heads, e)
        .reshape([t, heads, e])
        .slice([query_range.clone(), 0..heads, 0..e]);
    let rel_vec: Vec<f32> = rel_sub
        .into_data()
        .convert::<f32>()
        .to_vec()
        .expect("rel f32");

    let sinks_vec: Vec<f32> = sinks
        .clone()
        .slice([query_range.clone(), 0..heads])
        .into_data()
        .convert::<f32>()
        .to_vec()
        .expect("sinks f32");

    let inv_sqrt_hd = 1.0 / (hd as f64).sqrt();
    let mut head_acc = vec![0.0f64; heads * nk];
    let mut logits = vec![0.0f64; t];
    for hh in 0..heads {
        for qi in 0..tq {
            let p = query_range.start + qi;
            let lo = a.window.map_or(0, |win| (p + 1).saturating_sub(win));
            let s_off = (hh * tq + qi) * t;
            let r_off = (qi * heads + hh) * e;
            let sink = sinks_vec[qi * heads + hh] as f64;
            let mut m = sink;
            for j in lo..=p {
                let mut s = scores_vec[s_off + j] as f64 * inv_sqrt_hd;
                let d = p - j;
                if d < e {
                    s += rel_vec[r_off + d] as f64;
                }
                logits[j] = s;
                if s > m {
                    m = s;
                }
            }
            let mut den = (sink - m).exp();
            for j in lo..=p {
                den += (logits[j] - m).exp();
            }
            let inv_den = 1.0 / den;
            for (ki, kpos) in (key_range.start..key_range.end).enumerate() {
                if kpos >= lo && kpos <= p {
                    head_acc[hh * nk + ki] += (logits[kpos] - m).exp() * inv_den;
                }
            }
        }
    }
    let inv_tq = 1.0 / (tq as f64);
    let inv_h = 1.0 / (heads as f64);
    let mut mean_mass = vec![0.0f32; nk];
    let mut max_head_mass = vec![0.0f32; nk];
    let mut per_head_mass = vec![vec![0.0f32; nk]; heads];
    for ki in 0..nk {
        let mut sum_h = 0.0f64;
        let mut max_h = 0.0f64;
        for hh in 0..heads {
            let v = head_acc[hh * nk + ki] * inv_tq;
            per_head_mass[hh][ki] = v as f32;
            sum_h += v;
            if v > max_h {
                max_h = v;
            }
        }
        mean_mass[ki] = (sum_h * inv_h) as f32;
        max_head_mass[ki] = max_h as f32;
    }
    (mean_mass, max_head_mass, per_head_mass)
}

/// Grouped single-token attention across `owners.len()` independent KV caches,
/// taking packed `[t, heads, head_dim]` `q`, packed pre-padded BF16 `rel_bf16`,
/// and packed `[t, heads]` `sinks` from a single [`rows::attn_qrs_prep_with_pos`]
/// launch. Computes `rel_proj.table_bf16` once across all owners and writes
/// every owner's output directly into one pre-allocated `[t, heads * head_dim]`
/// buffer via [`flash::flash_decode_bf16_sinked_into`] when the BF16 decode
/// kernel applies, with zero per-owner slices or `Tensor::cat`.
#[allow(clippy::too_many_arguments)]
pub fn attend_grouped_prepped(
    a: &AttnShape,
    q: Tensor<Bk, 3>,
    rel_bf16: Handle,
    rel_pad_rows: usize,
    rel_proj: &RelProj,
    sinks: Tensor<Bk, 2>,
    owners: &[(&Kv, usize)],
    query_tile: usize,
) -> Tensor<Bk, 2> {
    let [t, heads, hd] = q.dims();
    assert!(t > 0, "attention operand: no queries");
    assert_eq!(t, owners.len(), "grouped attention: one row per owner");
    assert_eq!(
        [heads, hd],
        [a.heads, a.head_dim],
        "attention operand: queries of {a:?}"
    );
    assert_eq!(
        sinks.dims(),
        [t, heads],
        "attention operand: sinks of {t} queries of {a:?}"
    );
    let dev = q.device();
    let client = client_of(&q);
    let q_f32 = if q.dtype() == DType::F32 {
        q
    } else {
        q.cast(DType::F32)
    };
    if owners
        .iter()
        .all(|&(kv, _)| flash::decode_supported(kv.kv_elem(), heads, a.kv_heads, hd, 1))
    {
        for &(kv, pos) in owners {
            assert_eq!(
                kv.end(),
                pos + 1,
                "the cache holds exactly the keys up to the call's last query"
            );
        }
        let rel_h = rel_proj.table_bf16(&client, &dev, &rel_bf16, t * heads, rel_pad_rows);
        let q_h = handle_of(q_f32.clone().reshape([t, heads * hd]));
        let sink_h = handle_of(sinks);
        let out_buf = client.empty(t * heads * hd * core::mem::size_of::<f32>());
        let scale = (hd as f32).powf(-0.5);
        let mut done = vec![false; t];

        // On global layers with >=2 owners, batch any group that shares a
        // common immutable full-page prefix beyond `rel_extent` (`Arc::ptr_eq`)
        // into one multi-query `flash_decode_partial` pass so the shared KV
        // pages are read from DRAM once instead of once per owner.
        if a.window.is_none() && t >= 2 {
            let mut buckets: Vec<(usize, KvFormat, *const KvSegment, Vec<usize>)> = Vec::new();
            for (i, &(kv, _)) in owners.iter().enumerate() {
                if kv.base != 0 || kv.full_segments_len() == 0 {
                    continue;
                }
                let first_ptr = Arc::as_ptr(&kv.segs[0]);
                if let Some(b) = buckets
                    .iter_mut()
                    .find(|(tile, fmt, ptr, _)| *tile == kv.tile && *fmt == kv.format && *ptr == first_ptr)
                {
                    b.3.push(i);
                } else {
                    buckets.push((kv.tile, kv.format, first_ptr, vec![i]));
                }
            }

            for (tile, _fmt, _ptr, indices) in buckets {
                if indices.len() < 2 {
                    continue;
                }
                let kv0 = owners[indices[0]].0;
                let mut shared_pages = kv0.full_segments_len();
                let mut min_pos = owners[indices[0]].1;
                for &idx in &indices[1..] {
                    let (kvi, posi) = owners[idx];
                    shared_pages = shared_pages.min(kv0.shared_prefix_pages(kvi));
                    min_pos = min_pos.min(posi);
                }
                let max_rel_free_pages = min_pos.saturating_sub(a.rel_extent) / tile;
                shared_pages = shared_pages.min(max_rel_free_pages);
                if shared_pages == 0 {
                    continue;
                }

                let shared_held = held_segments_range(kv0, 0, shared_pages);
                let shared_runs = visible_runs(&shared_held, None, min_pos, 1);

                for sub in indices.chunks(flash::DECODE_BF16_MAX_NQ) {
                    let m = sub.len();
                    if m < 2 || !flash::decode_supported(kv0.kv_elem(), heads, a.kv_heads, hd, m) {
                        continue;
                    }
                    let all_in_order = m == t && sub.iter().enumerate().all(|(k, &idx)| k == idx);
                    let q_sub_owned;
                    let (q_sub_h, q_sub_total) = if all_in_order {
                        (&q_h, t)
                    } else {
                        let slices: Vec<Tensor<Bk, 3>> = sub
                            .iter()
                            .map(|&idx| q_f32.clone().slice([idx..idx + 1, 0..heads, 0..hd]))
                            .collect();
                        q_sub_owned = handle_of(Tensor::cat(slices, 0).reshape([m, heads * hd]));
                        (&q_sub_owned, m)
                    };
                    let Some(pre) = flash::flash_decode_partial(
                        &client,
                        q_sub_h,
                        q_sub_total,
                        0,
                        &shared_runs,
                        &rel_h,
                        t,
                        kv0.kv_elem(),
                        m,
                        min_pos,
                        heads,
                        a.kv_heads,
                        hd,
                        a.rel_extent,
                        None,
                        scale,
                    ) else {
                        continue;
                    };

                    for (k, &i) in sub.iter().enumerate() {
                        let (kv, pos) = owners[i];
                        let suffix_held = held_segments_range(kv, shared_pages, kv.segs.len());
                        let suffix_runs = visible_runs(&suffix_held, None, pos, 1);
                        let ok = flash::flash_decode_sinked_with_pre_into(
                            &client,
                            &q_h,
                            t,
                            i,
                            &suffix_runs,
                            &rel_h,
                            t,
                            &sink_h,
                            t,
                            &out_buf,
                            t,
                            i,
                            &pre,
                            k,
                            kv.kv_elem(),
                            1,
                            pos,
                            heads,
                            a.kv_heads,
                            hd,
                            a.rel_extent,
                            None,
                            scale,
                        );
                        assert!(
                            ok,
                            "grouped shared-prefix flash_decode_sinked_with_pre_into refused owner {i} at pos {pos}"
                        );
                        done[i] = true;
                    }
                }
            }
        }

        for (i, &(kv, pos)) in owners.iter().enumerate() {
            if done[i] {
                continue;
            }
            let held = held_segments(kv);
            let runs = visible_runs(&held, a.window, pos, 1);
            let ok = flash::flash_decode_sinked_into(
                &client,
                &q_h,
                t,
                i,
                &runs,
                &rel_h,
                t,
                &sink_h,
                t,
                &out_buf,
                t,
                i,
                kv.kv_elem(),
                1,
                pos,
                heads,
                a.kv_heads,
                hd,
                a.rel_extent,
                a.window,
                scale,
            );
            assert!(
                ok,
                "grouped flash_decode_sinked_into refused owner {i} at pos {pos}"
            );
        }
        return tensor_of(client, dev, out_buf, t, heads * hd);
    }

    let rel = tensor_of_dt(
        client,
        dev,
        rel_bf16,
        rel_pad_rows,
        rel_proj.padded_k(),
        DType::BF16,
    )
    .slice([0..t * heads, 0..rel_proj.d_rel])
    .cast(DType::F32);
    let outs: Vec<_> = owners
        .iter()
        .enumerate()
        .map(|(i, &(kv, pos))| {
            let qi = q_f32.clone().slice([i..i + 1, 0..heads, 0..hd]);
            let ri = rel
                .clone()
                .slice([i * heads..(i + 1) * heads, 0..rel_proj.d_rel]);
            let si = sinks.clone().slice([i..i + 1, 0..heads]);
            attend(a, qi, ri, rel_proj, si, kv, pos, query_tile)
        })
        .collect();
    if outs.len() == 1 {
        outs.into_iter().next().expect("one owner")
    } else {
        Tensor::cat(outs, 0)
    }
}

/// Attention of `t` queries at absolute positions `first ..` over every key in
/// `kv`, which already holds the call's own rows.
///
/// `q` is `[t, heads, head_dim]`, `rel` `[t * heads, d_rel]` (both clipped and,
/// on a full layer, log-scaled), `rel_proj` the
/// layer's projection, `sinks`
/// `[t, heads]`. Returns `[t, heads * head_dim]`. Panics on an operand of
/// another shape or device.
#[allow(clippy::too_many_arguments)]
pub fn attend(
    a: &AttnShape,
    q: Tensor<Bk, 3>,
    rel: Tensor<Bk, 2>,
    rel_proj: &RelProj,
    sinks: Tensor<Bk, 2>,
    kv: &Kv,
    first: usize,
    query_tile: usize,
) -> Tensor<Bk, 2> {
    a.check(&q, &rel, rel_proj, &sinks, kv);
    let [t, heads, hd] = q.dims();
    let [_, d_rel] = rel.dims();
    assert_eq!(
        kv.end(),
        first + t,
        "the cache holds exactly the keys up to the call's last query"
    );
    if t > FUSED_MAX_QUERIES
        && attend_mma::applies(heads, a.kv_heads, hd)
        && attend_mma::applies_rel(rel_proj.padded_k())
    {
        return attend_blocks(a, q, rel, rel_proj, sinks, kv, first);
    }
    if t <= FUSED_MAX_QUERIES {
        let rows = flash::decode_rows(heads / a.kv_heads);
        if flash::applies(heads, a.kv_heads, hd, rows) && kv.rows() > 0 {
            return attend_fused(a, q, rel, rel_proj, sinks, kv, first, rows);
        }
    }
    let (kvh, e) = (a.kv_heads, a.rel_extent);
    let rep = heads / kvh;
    let dev = q.device();
    let scale = (hd as f32).powf(-0.5);
    let mut outs = Vec::with_capacity(t.div_ceil(query_tile));
    let mut i0 = 0;
    while i0 < t {
        let tq = query_tile.min(t - i0);
        let p0 = first + i0;
        // the layouts and the swap-then-reshape chains are the materialised
        // attention's, applied to a slice of rows
        let qt = q
            .clone()
            .slice([i0..i0 + tq, 0..heads, 0..hd])
            .swap_dims(0, 1)
            .reshape([kvh, rep * tq, hd]);
        let client = client_of(&q);
        let table = rel_proj.table(
            &client,
            rel.clone().slice([i0 * heads..(i0 + tq) * heads, 0..d_rel]),
        );
        let relt = tensor_of(client, dev.clone(), table, tq * heads, e)
            .reshape([tq, heads, e])
            .swap_dims(0, 1);
        // `[heads, tq, 1]`, never reshaped: on this backend a reshape after a
        // swap with a unit dimension has read zeros (the sliding layer's note)
        let mut m = sinks
            .clone()
            .slice([i0..i0 + tq, 0..heads])
            .reshape([tq, heads, 1])
            .swap_dims(0, 1);
        let mut l = m.ones_like();
        let mut o: Tensor<Bk, 3> = Tensor::zeros([heads, tq, hd], &dev);
        for (k0, k, v) in kv.segments() {
            let [tk, _] = k.dims();
            // the nearest and the farthest distance any (query, key) pair here has
            let near = p0 as i64 - (k0 + tk - 1) as i64;
            let far = (p0 + tq - 1) as i64 - k0 as i64;
            if far < 0 {
                break;
            }
            if a.window.is_some_and(|w| near >= w as i64) {
                continue;
            }
            let (k, v) = (k.cast(DType::F32), v.cast(DType::F32));
            let kt = k.reshape([tk, kvh, hd]).swap_dims(0, 1).swap_dims(1, 2);
            let mut s = qt
                .clone()
                .matmul(kt)
                .mul_scalar(scale)
                .reshape([heads, tq, tk]);
            let need_mask = near < 0 || a.window.is_some_and(|w| far >= w as i64);
            let need_bias = near < e as i64;
            if need_mask || need_bias {
                let qp = Tensor::<Bk, 1, Int>::arange(p0 as i64..(p0 + tq) as i64, &dev)
                    .reshape([tq, 1]);
                let kp = Tensor::<Bk, 1, Int>::arange(k0 as i64..(k0 + tk) as i64, &dev)
                    .reshape([1, tk]);
                let dist = (qp - kp).unsqueeze_dim::<3>(0).repeat_dim(0, heads);
                if need_bias {
                    let idx = dist.clone().clamp(0, e as i64 - 1);
                    let beyond = dist.clone().greater_equal_elem(e as i64);
                    s = s + relt.clone().gather(2, idx).mask_fill(beyond, 0.0);
                }
                if need_mask {
                    let mut hidden = dist.clone().lower_elem(0);
                    if let Some(w) = a.window {
                        hidden = hidden.bool_or(dist.greater_equal_elem(w as i64));
                    }
                    s = s.mask_fill(hidden, f32::NEG_INFINITY);
                }
            }
            let m_new = m.clone().max_pair(s.clone().max_dim(2));
            let alpha = (m - m_new.clone()).exp();
            let p = (s - m_new.clone()).exp();
            l = l * alpha.clone() + p.clone().sum_dim(2);
            let vv = v.reshape([tk, kvh, hd]).swap_dims(0, 1);
            let pv = p
                .reshape([kvh, rep * tq, tk])
                .matmul(vv)
                .reshape([heads, tq, hd]);
            o = o * alpha + pv;
            m = m_new;
        }
        outs.push((o / l).swap_dims(0, 1).reshape([tq, heads * hd]));
        i0 += tq;
    }
    if outs.len() == 1 {
        outs.pop().expect("one tile")
    } else {
        Tensor::cat(outs, 0)
    }
}

/// [`attend`] on tensor cores ([`attend_mma`]): pads and casts `rel` to BF16
/// once and projects relative bias on the fly inside the batched MMA kernel.
#[allow(clippy::too_many_arguments)]
fn attend_blocks(
    a: &AttnShape,
    q: Tensor<Bk, 3>,
    rel: Tensor<Bk, 2>,
    rel_proj: &RelProj,
    sinks: Tensor<Bk, 2>,
    kv: &Kv,
    first: usize,
) -> Tensor<Bk, 2> {
    let [t, heads, hd] = q.dims();
    let [m, d_rel] = rel.dims();
    let dev = q.device();
    let client = client_of(&q);
    let scale = (hd as f32).powf(-0.5);
    let q = q.reshape([t, heads * hd]).cast(DType::BF16);
    let (rel_w, rel_w_rows, d_rel_pad) = rel_proj.weight();
    let rel_padded = match d_rel_pad - d_rel {
        0 => rel,
        more => Tensor::cat(vec![rel, Tensor::zeros([m, more], &dev)], 1),
    };
    let rel_bf16 = to_bf16_launch(
        &client,
        &handle_of(rel_padded),
        m * d_rel_pad,
        m * d_rel_pad,
    );
    let held = held_segments(kv);
    let runs = visible_runs(&held, a.window, first, t);
    let (q_h, _) = handle_of_any(q);
    let sink_h = handle_of(sinks);
    let out = attend_mma::attend_mma_launch_kv(
        &client,
        &q_h,
        &runs,
        kv.kv_elem(),
        &rel_bf16,
        rel_w,
        rel_w_rows,
        d_rel_pad,
        &sink_h,
        t,
        first,
        heads,
        a.kv_heads,
        hd,
        a.rel_extent,
        a.window,
        scale,
    );
    tensor_of(client, dev, out, t, heads * hd)
}

/// One held segment's handles: keys, values, optional NVFP4 block scales,
/// allocated rows, absolute position of row 0, filled rows.
struct Held {
    k: Handle,
    v: Handle,
    k_scales: Option<Handle>,
    v_scales: Option<Handle>,
    rows: usize,
    base: usize,
    filled: usize,
}

fn held_segments(kv: &Kv) -> Vec<Held> {
    held_segments_range(kv, 0, kv.segs.len())
}

fn held_segments_range(kv: &Kv, start_seg: usize, end_seg: usize) -> Vec<Held> {
    let n = kv.segs.len();
    let end = end_seg.min(n);
    (start_seg..end)
        .map(|s| {
            let seg = kv.segs[s].as_ref();
            let filled = if s + 1 == n { kv.last } else { kv.tile };
            let base = kv.base + s * kv.tile;
            let [rows, _] = seg.dims();
            match seg {
                KvSegment::Bf16 { k, v } => {
                    let (k, dt) = handle_of_any(k.clone());
                    let (v, vdt) = handle_of_any(v.clone());
                    assert_eq!(
                        (dt, vdt),
                        (DType::BF16, DType::BF16),
                        "the BF16 cache holds BF16"
                    );
                    Held {
                        k,
                        v,
                        k_scales: None,
                        v_scales: None,
                        rows,
                        base,
                        filled,
                    }
                }
                KvSegment::Fp8E4m3 { k, v, .. } => Held {
                    k: k.clone(),
                    v: v.clone(),
                    k_scales: None,
                    v_scales: None,
                    rows,
                    base,
                    filled,
                },
                KvSegment::Nvfp4 {
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                    ..
                } => Held {
                    k: k_codes.clone(),
                    v: v_codes.clone(),
                    k_scales: Some(k_scales.clone()),
                    v_scales: Some(v_scales.clone()),
                    rows,
                    base,
                    filled,
                },
            }
        })
        .collect()
}

/// The segments with a key some query of `p0 .. p0 + tq` can see, as key runs.
fn visible_runs(held: &[Held], window: Option<usize>, p0: usize, tq: usize) -> Vec<KeyRun<'_>> {
    held.iter()
        .filter(|s| s.base < p0 + tq && window.is_none_or(|w| s.base + s.filled + w > p0 + 1))
        .map(|s| KeyRun {
            k: &s.k,
            v: &s.v,
            k_scales: s.k_scales.as_ref(),
            v_scales: s.v_scales.as_ref(),
            rows: s.rows,
            base: s.base,
            lo: 0,
            hi: s.filled,
            row0: 0,
        })
        .collect()
}

/// [`attend`] for a short call, through the fused kernel: the relative-bias
/// table `[t, heads, rel_extent]` is built here (the same product the tiled
/// loop takes per query tile), and every held segment a query can see is one
/// key run whose live rows are its filled ones. Causality, the window and the
/// distance bias are the kernel's, per (query, key) cell; the sink enters each
/// row's denominator in the merge.
#[allow(clippy::too_many_arguments)]
fn attend_fused(
    a: &AttnShape,
    q: Tensor<Bk, 3>,
    rel: Tensor<Bk, 2>,
    rel_proj: &RelProj,
    sinks: Tensor<Bk, 2>,
    kv: &Kv,
    first: usize,
    rows: usize,
) -> Tensor<Bk, 2> {
    let [t, heads, hd] = q.dims();
    let dev = q.device();
    let client = client_of(&q);
    let rel_h = rel_proj.table(&client, rel);
    let q_h = handle_of(q.reshape([t, heads * hd]));
    let sink_h = handle_of(sinks);
    let held = held_segments(kv);
    let runs = visible_runs(&held, a.window, first, t);
    let scale = (hd as f32).powf(-0.5);
    let out = flash::flash_attention_launch_sinked(
        &client,
        &q_h,
        &runs,
        &rel_h,
        &sink_h,
        kv.kv_elem(),
        t,
        first,
        heads,
        a.kv_heads,
        hd,
        a.rel_extent,
        a.window,
        scale,
        rows,
    );
    tensor_of(client, dev, out, t, heads * hd)
}

#[cfg(test)]
mod tests {
    //! [`attend`] against the materialised softmax the layers ran before (the
    //! code of mary d17aa9d `SlidingLayer::attention` / `FullLayer::attention`
    //! from the projections on), on the device, with random inputs.

    use super::*;
    use burn::tensor::activation::softmax;
    use burn::tensor::{Bool, TensorData};

    type Dev = burn::backend::cuda::CudaDevice;

    struct Lcg(u64);
    impl Lcg {
        /// Roughly standard normal: a sum of four uniforms, centred and scaled.
        fn normal(&mut self) -> f32 {
            let mut s = 0.0;
            for _ in 0..4 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                s += (self.0 >> 40) as f32 / (1u64 << 24) as f32;
            }
            (s - 2.0) * 3f32.sqrt()
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.normal() * scale).collect()
        }
    }

    fn up<const D: usize>(v: Vec<f32>, shape: [usize; D], dev: &Dev) -> Tensor<Bk, D> {
        Tensor::from_data(TensorData::new(v, shape), dev)
    }

    fn host<const D: usize>(t: Tensor<Bk, D>) -> Vec<f32> {
        t.into_data().convert::<f32>().to_vec().expect("f32")
    }

    /// The materialised attention of d17aa9d, generalised only in taking the
    /// window as an option: queries at `first ..`, keys at `0 .. n`.
    #[allow(clippy::too_many_arguments)]
    fn materialised(
        a: &AttnShape,
        q: Tensor<Bk, 3>,
        rel: Tensor<Bk, 2>,
        rel_proj: &Tensor<Bk, 2>,
        sinks: Tensor<Bk, 2>,
        k_all: Tensor<Bk, 2>,
        v_all: Tensor<Bk, 2>,
        first: usize,
    ) -> Tensor<Bk, 2> {
        let [t, heads, hd] = q.dims();
        let [n, _] = k_all.dims();
        let dev = q.device();
        let (kvh, e) = (a.kv_heads, a.rel_extent);
        let rel_logits = rel
            .matmul(rel_proj.clone())
            .reshape([t, heads, e])
            .swap_dims(0, 1);
        let mut gather = Vec::with_capacity(heads * t * n);
        let mut masked = Vec::with_capacity(heads * t * n);
        let mut no_bias = Vec::with_capacity(heads * t * n);
        for _ in 0..heads {
            for i in 0..t {
                for j in 0..n {
                    let dist = (first + i) as i64 - j as i64;
                    gather.push(dist.clamp(0, e as i64 - 1));
                    masked.push(dist < 0 || a.window.is_some_and(|w| dist >= w as i64));
                    no_bias.push(dist < 0 || dist >= e as i64);
                }
            }
        }
        let gather = Tensor::<Bk, 3, Int>::from_data(TensorData::new(gather, [heads, t, n]), &dev);
        let masked = Tensor::<Bk, 3, Bool>::from_data(TensorData::new(masked, [heads, t, n]), &dev);
        let no_bias =
            Tensor::<Bk, 3, Bool>::from_data(TensorData::new(no_bias, [heads, t, n]), &dev);
        let bias = rel_logits.gather(2, gather).mask_fill(no_bias, 0.0);
        let rep = heads / kvh;
        let q = q.swap_dims(0, 1).reshape([kvh, rep * t, hd]);
        let kt = k_all.reshape([n, kvh, hd]).swap_dims(0, 1).swap_dims(1, 2);
        let scores = q
            .matmul(kt)
            .mul_scalar((hd as f32).powf(-0.5))
            .reshape([heads, t, n])
            + bias;
        let scores = scores.mask_fill(masked, f32::NEG_INFINITY);
        let sinks = sinks.reshape([t, heads, 1]).swap_dims(0, 1);
        let probs = softmax(Tensor::cat(vec![scores, sinks], 2), 2).slice([0..heads, 0..t, 0..n]);
        let vv = v_all.reshape([n, kvh, hd]).swap_dims(0, 1);
        probs
            .reshape([kvh, rep * t, n])
            .matmul(vv)
            .reshape([heads, t, hd])
            .swap_dims(0, 1)
            .reshape([t, heads * hd])
    }

    fn bf(v: Vec<f32>) -> Vec<f32> {
        v.into_iter()
            .map(|x| half::bf16::from_f32(x).to_f32())
            .collect()
    }

    /// One random sequence of `n` positions: per-position Q, rel states and
    /// sinks, and K, V.
    struct Case {
        a: AttnShape,
        d_rel: usize,
        n: usize,
        q: Vec<f32>,
        rel: Vec<f32>,
        sinks: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        /// `[d_rel, rel_extent]`, BF16 values.
        proj: Vec<f32>,
        dev: Dev,
    }

    impl Case {
        fn new(a: AttnShape, d_rel: usize, n: usize, seed: u64) -> Case {
            let dev = Dev::default();
            let mut r = Lcg(seed);
            let (h, kvd) = (a.heads, a.kv_heads * a.head_dim);
            let q = r.vec(n * h * a.head_dim, 2.0);
            // the states and the projection as the bias table's GEMM rounds them
            let rel = bf(r.vec(n * h * d_rel, 1.0));
            let mut sinks = r.vec(n * h, 2.0);
            // a sink-dominated row: every head of position 7 sinks hard
            for x in &mut sinks[7 * h..8 * h] {
                *x = 60.0;
            }
            let k = r.vec(n * kvd, 1.0);
            let v = r.vec(n * kvd, 1.0);
            let proj = bf(r.vec(d_rel * a.rel_extent, 1.0));
            // BF16 values, so the rounding of Q, K and V changes nothing
            Case {
                a,
                d_rel,
                n,
                q,
                rel,
                sinks,
                k,
                v,
                proj,
                dev,
            }
            .rounded(true, true)
        }

        /// [`Self::new`]'s shapes with Q, K and V that BF16 does not hold
        /// (every value of them has low f32 bits), and the bias table exact:
        /// one-hot relative states over a BF16 profile.
        fn unrounded(a: AttnShape, n: usize, seed: u64) -> Case {
            let mut c = Case::new(a, 16, n, seed);
            let mut r = Lcg(seed + 1);
            let mut odd = |n: usize, scale: f32| -> Vec<f32> {
                let v = r.vec(n, scale);
                v.into_iter()
                    .map(|x| f32::from_bits(half::bf16::from_f32(x).to_f32().to_bits() | 0x6a5b))
                    .collect()
            };
            c.q = odd(c.q.len(), 2.0);
            c.k = odd(c.k.len(), 1.0);
            c.v = odd(c.v.len(), 1.0);
            c.exact_table(seed + 2);
            c
        }

        fn rounded(mut self, q: bool, kv: bool) -> Case {
            if q {
                self.q = bf(self.q);
            }
            if kv {
                (self.k, self.v) = (bf(self.k), bf(self.v));
            }
            self
        }

        fn rel_proj(&self) -> RelProj {
            let bytes: Vec<u8> = self
                .proj
                .iter()
                .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
                .collect();
            RelProj::new(
                &client_of(&Tensor::<Bk, 1>::zeros([1], &self.dev)),
                &bytes,
                self.d_rel,
                self.a.rel_extent,
            )
        }

        /// One-hot relative states over a BF16 profile: the bias table has no
        /// rounding of its own.
        fn exact_table(&mut self, seed: u64) {
            let (dr, e) = (self.d_rel, self.a.rel_extent);
            for (i, x) in self.rel.iter_mut().enumerate() {
                *x = if i % dr == i / dr % dr { 1.0 } else { 0.0 };
            }
            self.proj = bf(Lcg(seed).vec(dr * e, 1.0));
        }

        fn rows(
            &self,
            r: std::ops::Range<usize>,
        ) -> (
            Tensor<Bk, 3>,
            Tensor<Bk, 2>,
            Tensor<Bk, 2>,
            Tensor<Bk, 2>,
            Tensor<Bk, 2>,
        ) {
            let (h, hd, kvd, t) = (
                self.a.heads,
                self.a.head_dim,
                self.a.kv_heads * self.a.head_dim,
                r.len(),
            );
            (
                up(
                    self.q[r.start * h * hd..r.end * h * hd].to_vec(),
                    [t, h, hd],
                    &self.dev,
                ),
                up(
                    self.rel[r.start * h * self.d_rel..r.end * h * self.d_rel].to_vec(),
                    [t * h, self.d_rel],
                    &self.dev,
                ),
                up(
                    self.sinks[r.start * h..r.end * h].to_vec(),
                    [t, h],
                    &self.dev,
                ),
                up(
                    self.k[r.start * kvd..r.end * kvd].to_vec(),
                    [t, kvd],
                    &self.dev,
                ),
                up(
                    self.v[r.start * kvd..r.end * kvd].to_vec(),
                    [t, kvd],
                    &self.dev,
                ),
            )
        }

        /// Every position's output, from the materialised attention over the
        /// whole sequence at once.
        fn reference(&self) -> Vec<f32> {
            let (q, rel, sinks, k, v) = self.rows(0..self.n);
            host(materialised(
                &self.a,
                q,
                rel,
                &up(
                    self.proj.clone(),
                    [self.d_rel, self.a.rel_extent],
                    &self.dev,
                ),
                sinks,
                k,
                v,
                0,
            ))
        }

        /// Every position's output in f64 on the host, from the definition in
        /// the module doc: no device arithmetic at all.
        fn exact(&self) -> Vec<f32> {
            self.exact_and_p_rounding().0
        }

        /// [`Self::exact`], and the most each output moves when every `exp(s -
        /// m)` is rounded to BF16 (at most half a unit of eight significant bits,
        /// 2^-8 of it) before it weighs its value: `2^-8 sum p |v| / den`.
        fn exact_and_p_rounding(&self) -> (Vec<f32>, Vec<f32>) {
            let a = &self.a;
            let (h, hd, kvh, e, dr) = (a.heads, a.head_dim, a.kv_heads, a.rel_extent, self.d_rel);
            let rep = h / kvh;
            let proj = &self.proj;
            let mut out = vec![0f32; self.n * h * hd];
            let mut slack = vec![0f32; self.n * h * hd];
            let mut w = vec![0f64; self.n];
            for p in 0..self.n {
                for hh in 0..h {
                    let g = hh / rep;
                    let q = &self.q[(p * h + hh) * hd..(p * h + hh + 1) * hd];
                    let rel = &self.rel[(p * h + hh) * dr..(p * h + hh + 1) * dr];
                    let sink = self.sinks[p * h + hh] as f64;
                    let lo = a.window.map_or(0, |win| (p + 1).saturating_sub(win));
                    let mut m = sink;
                    for j in lo..=p {
                        let k = &self.k[(j * kvh + g) * hd..(j * kvh + g + 1) * hd];
                        let mut s: f64 = q
                            .iter()
                            .zip(k)
                            .map(|(x, y)| *x as f64 * *y as f64)
                            .sum::<f64>()
                            / (hd as f64).sqrt();
                        let d = p - j;
                        if d < e {
                            s += (0..dr)
                                .map(|r| rel[r] as f64 * proj[r * e + d] as f64)
                                .sum::<f64>();
                        }
                        w[j] = s;
                        m = m.max(s);
                    }
                    let mut den = (sink - m).exp();
                    let mut acc = vec![0f64; hd];
                    let mut abs = vec![0f64; hd];
                    for j in lo..=p {
                        let pj = (w[j] - m).exp();
                        den += pj;
                        let v = &self.v[(j * kvh + g) * hd..(j * kvh + g + 1) * hd];
                        for ((o, b), x) in acc.iter_mut().zip(&mut abs).zip(v) {
                            *o += pj * *x as f64;
                            *b += pj * (*x as f64).abs();
                        }
                    }
                    for (d, (o, b)) in acc.iter().zip(&abs).enumerate() {
                        out[(p * h + hh) * hd + d] = (o / den) as f32;
                        slack[(p * h + hh) * hd + d] = (b / den / 256.0) as f32;
                    }
                }
            }
            (out, slack)
        }

        /// Every position's output from [`attend`], fed in calls of `plan`
        /// lengths, with a sliding window's eviction after each call. Checks
        /// after each call that the cache starts no later than the oldest key
        /// the next query can see, and drops everything a segment earlier.
        fn tiled(&self, plan: &[usize], key_tile: usize, query_tile: usize) -> Vec<f32> {
            let mut kv = Kv::new(key_tile);
            let proj = self.rel_proj();
            let mut out = Vec::new();
            let mut at = 0;
            for &len in plan {
                let (q, rel, sinks, k, v) = self.rows(at..at + len);
                kv.append(k, v);
                out.extend(host(attend(
                    &self.a, q, rel, &proj, sinks, &kv, at, query_tile,
                )));
                at += len;
                if let Some(w) = self.a.window {
                    let oldest = (at + 1).saturating_sub(w);
                    kv.evict_before(oldest);
                    assert!(
                        kv.base() <= oldest,
                        "at {at}: the cache starts at {} after the oldest visible key {oldest}",
                        kv.base()
                    );
                    assert!(
                        kv.base() + key_tile > oldest || kv.allocated_rows() <= key_tile,
                        "at {at}: a whole segment before {oldest} survived (base {})",
                        kv.base()
                    );
                    assert!(
                        kv.allocated_rows() <= (w - 1).div_ceil(key_tile) * key_tile + 2 * key_tile
                    );
                }
                assert_eq!(kv.end(), at);
            }
            assert_eq!(at, self.n, "the plan covers the sequence");
            out
        }
    }

    /// The largest absolute difference of `a` and `b`, which must be as long
    /// as each other and finite throughout: `f32::max` drops a NaN, and a zip
    /// drops what the longer side has left.
    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "the sides differ in length");
        let mut w = 0f32;
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                x.is_finite() && y.is_finite(),
                "element {i} is not finite: {x} and {y}"
            );
            w = w.max((x - y).abs());
        }
        w
    }

    #[test]
    fn attn_key_mass_matches_exact() {
        let f = Case::new(
            AttnShape {
                heads: 4,
                kv_heads: 2,
                head_dim: 16,
                rel_extent: 8,
                window: None,
            },
            4,
            12,
            1337,
        );
        let (q, rel, sinks, k, v) = f.rows(0..f.n);
        let proj = f.rel_proj();
        let client = client_of(&q);
        let mut kv = Kv::new(16);
        kv.append(k, v);
        let m = f.n * f.a.heads;
        let pad = m.next_multiple_of(bf16gemm::MTILE);
        let rel_pad = match proj.padded_k() - f.d_rel {
            0 => rel.clone(),
            more => Tensor::cat(vec![rel.clone(), Tensor::zeros([m, more], &f.dev)], 1),
        };
        let rel_bf16 = to_bf16_launch(&client, &handle_of(rel_pad), m * proj.padded_k(), pad * proj.padded_k());

        let key_range = 2..7;
        let query_range = 8..12;
        let (got_mean, got_max, got_per_head) = attn_key_mass(
            &f.a,
            &q,
            &rel_bf16,
            pad,
            &proj,
            &sinks,
            &kv,
            key_range.clone(),
            query_range.clone(),
        );

        let (h, hd, kvh, e, dr) = (f.a.heads, f.a.head_dim, f.a.kv_heads, f.a.rel_extent, f.d_rel);
        let rep = h / kvh;
        let nk = key_range.len();
        let tq = query_range.len();
        let mut head_acc = vec![0.0f64; h * nk];
        for hh in 0..h {
            let g = hh / rep;
            for p in query_range.clone() {
                let qv = &f.q[(p * h + hh) * hd..(p * h + hh + 1) * hd];
                let rv = &f.rel[(p * h + hh) * dr..(p * h + hh + 1) * dr];
                let sink = f.sinks[p * h + hh] as f64;
                let mut w = vec![0.0f64; p + 1];
                let mut mx = sink;
                for j in 0..=p {
                    let kv_row = &f.k[(j * kvh + g) * hd..(j * kvh + g + 1) * hd];
                    let mut s: f64 = qv.iter().zip(kv_row).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>()
                        / (hd as f64).sqrt();
                    let d = p - j;
                    if d < e {
                        s += (0..dr).map(|r| rv[r] as f64 * f.proj[r * e + d] as f64).sum::<f64>();
                    }
                    w[j] = s;
                    mx = mx.max(s);
                }
                let den = (sink - mx).exp() + w.iter().map(|&s| (s - mx).exp()).sum::<f64>();
                for (ki, kpos) in key_range.clone().enumerate() {
                    head_acc[hh * nk + ki] += (w[kpos] - mx).exp() / den;
                }
            }
        }
        for ki in 0..nk {
            let mut sum_h = 0.0f64;
            let mut max_h = 0.0f64;
            for hh in 0..h {
                let v = head_acc[hh * nk + ki] / tq as f64;
                assert!(
                    (got_per_head[hh][ki] - v as f32).abs() < 2e-3,
                    "per_head[{hh}][{ki}]: got={} exp={v}",
                    got_per_head[hh][ki]
                );
                sum_h += v;
                max_h = max_h.max(v);
            }
            let exp_mean = (sum_h / h as f64) as f32;
            let exp_max = max_h as f32;
            assert!((got_mean[ki] - exp_mean).abs() < 2e-3, "mean[{ki}]: got={} exp={exp_mean}", got_mean[ki]);
            assert!((got_max[ki] - exp_max).abs() < 2e-3, "max[{ki}]: got={} exp={exp_max}", got_max[ki]);
        }
    }

    /// Worst absolute difference of any row of `width`, and that row.
    fn worst(got: &[f32], want: &[f32], width: usize) -> (f32, usize) {
        assert!(
            !got.is_empty() && got.len() % width == 0,
            "{} values are not rows of {width}",
            got.len()
        );
        assert_eq!(got.len(), want.len(), "the sides differ in length");
        let mut w = (0f32, 0usize);
        for (i, (g, r)) in got.chunks(width).zip(want.chunks(width)).enumerate() {
            let d = max_abs_diff(g, r);
            if d > w.0 {
                w = (d, i);
            }
        }
        w
    }

    /// How far `got` is from `want` beyond `slack`, element by element.
    fn worst_beyond(got: &[f32], want: &[f32], slack: &[f32], width: usize) -> (f32, usize) {
        assert_eq!(slack.len(), want.len(), "the sides differ in length");
        let near: Vec<f32> = got
            .iter()
            .zip(want)
            .zip(slack)
            .map(|((g, w), s)| if (g - w).abs() <= *s { *w } else { *g })
            .collect();
        assert_eq!(near.len(), want.len(), "the sides differ in length");
        worst(&near, want, width)
    }

    #[test]
    fn worst_rejects_missing_and_non_finite_values() {
        let good = vec![1f32; 12];
        assert_eq!(worst(&good, &good, 4), (0.0, 0));
        let refused =
            |got: &[f32], want: &[f32]| std::panic::catch_unwind(|| worst(got, want, 4)).is_err();
        assert!(refused(&good[..8], &good), "a missing row passes");
        assert!(refused(&good, &good[..8]), "a missing reference row passes");
        assert!(refused(&good[..10], &good[..10]), "a partial row passes");
        assert!(refused(&[], &[]), "no rows at all pass");
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for at in [0, 5, 11] {
                let mut x = good.clone();
                x[at] = bad;
                assert!(refused(&x, &good), "{bad} at {at} passes");
                assert!(refused(&good, &x), "{bad} at {at} of the reference passes");
            }
        }
    }

    /// Each plan through [`attend`] against the exact host attention, beside
    /// the materialised device attention against the same: the definition on
    /// the operands as each call rounds them, a long call's P included, and
    /// the sink-dominated row
    /// must be zero.
    fn check(c: &Case, plans: &[(&[usize], usize, usize)]) {
        let (exact, slack) = c.exact_and_p_rounding();
        let width = c.a.heads * c.a.head_dim;
        let zeros = vec![0f32; width];
        let sunk = max_abs_diff(&exact[7 * width..8 * width], &zeros);
        assert!(sunk < 1e-12, "position 7's sink does not dominate: {sunk}");
        let mat = c.reference();
        let (dm, rm) = worst(&mat, &exact, width);
        println!("materialised (d17aa9d) vs exact: worst abs {dm:.3e} at position {rm}");
        for &(plan, kt, qt) in plans {
            let got = c.tiled(plan, kt, qt);
            let (d, row) = worst_beyond(&got, &exact, &slack, width);
            let (dt, rt) = worst(&got, &mat, width);
            println!(
                "plan {:?}{} key tile {kt} query tile {qt}: vs exact, beyond P's rounding, worst abs {d:.3e} at position {row}; vs materialised {dt:.3e} at {rt}",
                &plan[..plan.len().min(12)],
                if plan.len() > 12 {
                    format!(" .. ({} calls)", plan.len())
                } else {
                    String::new()
                }
            );
            assert!(
                d < 5e-5,
                "plan {plan:?}, tiles {kt}/{qt}: position {row} is {d} from exact, the materialised path {dm}"
            );
            let s = max_abs_diff(&got[7 * width..8 * width], &zeros);
            assert!(s < 1e-12, "position 7 under the sink: {s}");
        }
    }

    // Mini's head grouping (24 over 8 is three heads a KV head), small sizes so
    // a sequence crosses many segments, windows and the bias extent.
    fn small(window: Option<usize>, rel_extent: usize) -> AttnShape {
        AttnShape {
            heads: 6,
            kv_heads: 2,
            head_dim: 32,
            rel_extent,
            window,
        }
    }

    #[test]
    fn sliding_tiles_match_materialised() {
        // window 48 = rel_extent, as on Mini's sliding layers; key tiles of 16
        // and query tiles of 12 never line up, so query tiles straddle segments
        // and some rows see no key of a live segment (rows 12..15 of the tile
        // at 12 against the segment at 16, and rows beyond the window)
        let c = Case::new(small(Some(48), 48), 16, 203, 11);
        check(
            &c,
            &[
                (&[203], 16, 12),
                (&[203], 1024, 1024),
                (&[30, 20, 1, 1, 1, 50, 47, 3, 1, 49], 16, 12),
                (&[47, 1, 1, 48, 1, 105], 16, 5),
                (&[1; 203], 16, 12),
            ],
        );
    }

    #[test]
    fn full_tiles_match_materialised() {
        // no window, rel_extent 40: many full segments behind every query,
        // some wholly beyond the bias extent
        let c = Case::new(small(None, 40), 16, 211, 23);
        check(
            &c,
            &[
                (&[211], 16, 12),
                (&[211], 64, 64),
                (&[100, 1, 1, 1, 60, 48], 16, 12),
                (&[1; 211], 16, 7),
            ],
        );
    }

    #[test]
    fn decode_appends_pack_into_segments() {
        let dev = Dev::default();
        let mut kv = Kv::new(16);
        let row = || Tensor::<Bk, 2>::ones([1, 4], &dev);
        for i in 1..=40 {
            kv.append(row(), row());
            assert_eq!(kv.end(), i);
            assert_eq!(kv.segments().count(), i.div_ceil(16), "{i} rows");
        }
        assert_eq!(kv.allocated_rows(), 48);
        kv.evict_before(33);
        assert_eq!((kv.base(), kv.rows()), (32, 8));
        let keys = host(kv.keys().unwrap());
        assert_eq!(keys.len(), 8 * 4);
    }

    /// The edges, made sharp: one key dominates every query that can see it,
    /// so a query's output is that key's value exactly when the key is
    /// visible, and an off-by-one at the window's edge or the bias extent
    /// moves an output by O(1), not by the device's rounding.
    ///
    /// Every query is the same vector `u` per head, every key orthogonal-ish
    /// noise except key `j0`, which is `30 u / |u|^2 * sqrt(head_dim)` (a score
    /// of 30 against every query). Sinks are 0, bias off (`rel` zero). On a
    /// sliding layer queries `j0 ..= j0 + window - 1` must return `v[j0]`, and
    /// query `j0 + window` must not; checked one-shot, in Drive-sized chunks
    /// and one token at a time across the window.
    #[test]
    fn the_oldest_visible_key_is_exactly_the_windows_edge() {
        let a = AttnShape {
            heads: 24,
            kv_heads: 8,
            head_dim: 128,
            rel_extent: 1024,
            window: Some(1024),
        };
        let (j0, n) = (5usize, 1300usize);
        let mut c = Case::new(a, 16, n, 41);
        let (h, hd, kvh) = (a.heads, a.head_dim, a.kv_heads);
        let mut r = Lcg(99);
        let u: Vec<f32> = r.vec(hd, 1.0);
        let uu: f32 = u.iter().map(|x| x * x).sum();
        for p in 0..n {
            for hh in 0..h {
                c.q[(p * h + hh) * hd..(p * h + hh + 1) * hd].copy_from_slice(&u);
            }
        }
        c.k.iter_mut().for_each(|x| *x *= 0.05);
        for g in 0..kvh {
            for (d, x) in c.k[(j0 * kvh + g) * hd..(j0 * kvh + g + 1) * hd]
                .iter_mut()
                .enumerate()
            {
                *x = 30.0 * u[d] / uu * (hd as f32).sqrt();
            }
        }
        c.rel.iter_mut().for_each(|x| *x = 0.0);
        c.sinks.iter_mut().for_each(|x| *x = 0.0);
        let width = h * hd;
        let vj0: Vec<f32> = (0..h)
            .flat_map(|hh| c.v[(j0 * kvh + hh / (h / kvh)) * hd..][..hd].to_vec())
            .collect();
        let near = |row: &[f32]| max_abs_diff(row, &vj0);
        for plan in [
            &[n][..],
            &[1000, 23, 1, 1, 1, 274],
            &[
                1020, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 261,
            ],
        ] {
            let got = c.tiled(plan, KEY_TILE, QUERY_TILE);
            for p in 0..n {
                let d = near(&got[p * width..(p + 1) * width]);
                let sees = p >= j0 && p < j0 + 1024;
                if sees {
                    assert!(
                        d < 5e-2,
                        "plan {plan:?}: query {p} sees key {j0} but its output is {d} from v[{j0}]"
                    );
                } else {
                    assert!(
                        d > 0.1,
                        "plan {plan:?}: query {p} cannot see key {j0} yet returns v[{j0}] ({d})"
                    );
                }
            }
            println!(
                "plan {:?}..: queries {j0}..={} return v[{j0}], {} onward do not",
                &plan[..plan.len().min(4)],
                j0 + 1023,
                j0 + 1024
            );
        }
    }

    /// The bias extent, made sharp on a full layer: the relative profile
    /// puts +30 at distance `rel_extent - 1` and nothing else, so every query
    /// `p >= rel_extent - 1` returns `v[p - rel_extent + 1]`, and the key one
    /// further back, visible but unbiased, does not take over.
    #[test]
    fn the_bias_ends_exactly_at_rel_extent() {
        let a = AttnShape {
            heads: 24,
            kv_heads: 8,
            head_dim: 128,
            rel_extent: 1024,
            window: None,
        };
        let n = 1300usize;
        let mut c = Case::new(a, 16, n, 43);
        let (h, hd, kvh, e) = (a.heads, a.head_dim, a.kv_heads, a.rel_extent);
        c.q.iter_mut().for_each(|x| *x *= 0.02);
        c.sinks.iter_mut().for_each(|x| *x = 0.0);
        // rel states all (1, 0, ..), and a profile whose row 0 is +30 at e - 1
        for p in 0..n * h {
            for r in 0..16 {
                c.rel[p * 16 + r] = if r == 0 { 1.0 } else { 0.0 };
            }
        }
        let mut proj = vec![0f32; 16 * e];
        proj[e - 1] = 30.0;
        c.proj = proj;
        let width = h * hd;
        for plan in [&[n][..], &[1000, 23, 1, 1, 1, 274]] {
            let got = c.tiled(plan, KEY_TILE, QUERY_TILE);
            for p in (e - 1)..n {
                let j = p + 1 - e;
                let want: Vec<f32> = (0..h)
                    .flat_map(|hh| c.v[(j * kvh + hh / (h / kvh)) * hd..][..hd].to_vec())
                    .collect();
                let d = max_abs_diff(&got[p * width..(p + 1) * width], &want);
                assert!(
                    d < 5e-2,
                    "plan {plan:?}: query {p} should return v[{j}] (biased at distance {}), is {d} away",
                    e - 1
                );
            }
        }
    }

    /// The kernels without the bias table's own rounding: one-hot relative
    /// states over a BF16 profile make the table exact, so what is left is the
    /// attention's arithmetic against the f64 definition, for long calls (the
    /// tensor-core kernel) and for single tokens (the fused kernel) alike.
    #[test]
    fn the_kernels_match_the_definition_given_an_exact_table() {
        for (window, e, n) in [(Some(48), 48, 203), (None, 40, 211)] {
            let mut c = Case::new(small(window, e), 16, n, 61);
            c.exact_table(62);
            let (exact, rounding) = c.exact_and_p_rounding();
            let none = vec![0f32; exact.len()];
            let width = c.a.heads * c.a.head_dim;
            for (label, plan, kt, qt, long) in [
                ("one call", vec![n], 1024, 1024, true),
                ("one call, small tiles", vec![n], 16, 40, true),
                ("single tokens", vec![1; n], 16, 12, false),
            ] {
                let got = c.tiled(&plan, kt, qt);
                let (d, row) =
                    worst_beyond(&got, &exact, if long { &rounding } else { &none }, width);
                let plain = worst(&got, &exact, width).0;
                println!(
                    "window {window:?} {label}: worst abs {plain:.3e}, {d:.3e} past P's rounding at position {row}"
                );
                assert!(
                    d < 2e-5,
                    "window {window:?} {label}: {d} from exact at position {row}"
                );
                // the long call's P is BF16 and the short one's is not
                assert_eq!(
                    plain > 1e-4,
                    long,
                    "window {window:?} {label}: {plain} from exact"
                );
            }
        }
    }

    /// The cache holds what upstream's does: each key and value rounded to
    /// BF16 (nearest, ties to even), read back bit for bit, however the rows
    /// arrived.
    #[test]
    fn the_cache_reads_back_the_bf16_rounding() {
        let c = Case::unrounded(small(None, 40), 211, 71);
        let want =
            c.k.iter()
                .chain(&c.v)
                .map(|x| half::bf16::from_f32(*x).to_f32().to_bits())
                .collect::<Vec<_>>();
        assert!(
            c.k.iter()
                .chain(&c.v)
                .zip(&want)
                .all(|(x, w)| x.to_bits() != *w),
            "an input BF16 already holds"
        );
        for plan in [vec![211], vec![100, 1, 1, 1, 60, 48], vec![1; 211]] {
            let mut kv = Kv::new(16);
            let mut at = 0;
            for len in &plan {
                let (_, _, _, k, v) = c.rows(at..at + len);
                kv.append(k, v);
                at += len;
            }
            let held: Vec<u32> = [kv.keys(), kv.values()]
                .into_iter()
                .flat_map(|t| host(t.expect("rows")))
                .map(f32::to_bits)
                .collect();
            assert!(
                held == want,
                "plan of {} calls: the cache is not the BF16 rounding",
                plan.len()
            );
        }
    }

    /// What each call length does to operands BF16 does not hold, against the
    /// definition in f64 on the operands as the call should see them. K and V
    /// are rounded in every call; Q is rounded in a long call and not in a
    /// short one. The same output is far from the definition on either other
    /// reading of the operands.
    #[test]
    fn operands_bf16_does_not_hold() {
        for (window, e, n) in [(Some(48), 48, 203), (None, 40, 211)] {
            let seen = |q, kv| {
                Case::unrounded(small(window, e), n, 81)
                    .rounded(q, kv)
                    .exact_and_p_rounding()
            };
            let (both, kv_only, q_only) = (seen(true, true), seen(false, true), seen(true, false));
            let none = vec![0f32; both.0.len()];
            let c = Case::unrounded(small(window, e), n, 81);
            let width = c.a.heads * c.a.head_dim;
            for (label, plan, kt, qt, want, others, long) in [
                (
                    "one call",
                    vec![n],
                    1024,
                    1024,
                    &both,
                    [&kv_only, &q_only],
                    true,
                ),
                (
                    "one call, small tiles",
                    vec![n],
                    16,
                    40,
                    &both,
                    [&kv_only, &q_only],
                    true,
                ),
                (
                    "single tokens",
                    vec![1; n],
                    16,
                    12,
                    &kv_only,
                    [&both, &q_only],
                    false,
                ),
            ] {
                let got = c.tiled(&plan, kt, qt);
                let (d, row) =
                    worst_beyond(&got, &want.0, if long { &want.1 } else { &none }, width);
                let on = others.map(|o| along(&got, &o.0, &want.0));
                println!(
                    "window {window:?} {label}: worst abs {d:.3e} at {row}; from the other readings to this one {on:.3?}"
                );
                assert!(
                    d < 2e-5,
                    "window {window:?} {label}: {d} from the definition at position {row}"
                );
                assert!(
                    on.iter().all(|x| (x - 1.0).abs() < 0.1),
                    "window {window:?} {label}: {on:?} of the way from another reading"
                );
            }
        }
    }

    /// How far `got` is along the way from `from` to `to`: 0 at `from`, 1 at `to`.
    fn along(got: &[f32], from: &[f32], to: &[f32]) -> f64 {
        assert!(
            got.len() == to.len() && from.len() == to.len(),
            "the sides differ in length"
        );
        let (mut num, mut den) = (0f64, 0f64);
        for ((g, f), t) in got.iter().zip(from).zip(to) {
            num += (*g - *f) as f64 * (*t - *f) as f64;
            den += ((*t - *f) as f64).powi(2);
        }
        num / den
    }

    /// A malformed operand is refused at the typed boundary, before any
    /// handle is taken: the kernels are launched unchecked with extents named
    /// by the shape, so a narrower buffer would be read past its end.
    mod malformed {
        use super::*;

        struct Args {
            a: AttnShape,
            t: usize,
            q: [usize; 3],
            rel: [usize; 2],
            proj: [usize; 2],
            sinks: [usize; 2],
            kv: usize,
        }

        impl Args {
            fn good(t: usize) -> Args {
                let a = small(Some(48), 48);
                Args {
                    a,
                    t,
                    q: [t, 6, 32],
                    rel: [t * 6, 16],
                    proj: [16, 48],
                    sinks: [t, 6],
                    kv: 64,
                }
            }

            fn run(&self) -> Vec<f32> {
                let dev = Dev::default();
                let mut kv = Kv::new(16);
                kv.append(
                    Tensor::ones([self.t, self.kv], &dev),
                    Tensor::ones([self.t, self.kv], &dev),
                );
                let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev));
                let proj = RelProj::new(
                    &client,
                    &vec![0u8; self.proj[0] * self.proj[1] * 2],
                    self.proj[0],
                    self.proj[1],
                );
                host(attend(
                    &self.a,
                    Tensor::ones(self.q, &dev),
                    Tensor::ones(self.rel, &dev),
                    &proj,
                    Tensor::zeros(self.sinks, &dev),
                    &kv,
                    0,
                    QUERY_TILE,
                ))
            }
        }

        /// Every malformation, in a long call and in a short one.
        fn refused(what: &str, spoil: impl Fn(&mut Args)) {
            for t in [40, 3] {
                assert_eq!(Args::good(t).run().len(), t * 192, "the well-formed call");
                let mut args = Args::good(t);
                spoil(&mut args);
                let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| args.run()))
                    .expect_err(&format!("{what} of {t} queries is accepted"));
                let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
                assert!(
                    msg.contains("attention operand"),
                    "{what} of {t} queries fails elsewhere: {msg}"
                );
            }
        }

        #[test]
        fn a_narrower_cache() {
            refused("a cache of one KV head", |x| x.kv = 32);
        }

        #[test]
        fn a_narrower_projection() {
            refused("a projection short of the extent", |x| x.proj = [16, 40]);
        }

        #[test]
        fn another_relative_width() {
            refused("relative states of another width", |x| x.rel[1] = 32);
        }

        #[test]
        fn too_few_relative_rows() {
            refused("relative states one head short", |x| x.rel[0] -= 1);
        }

        #[test]
        fn too_few_sinks() {
            refused("sinks one row short", |x| x.sinks[0] -= 1);
            refused("sinks one head short", |x| x.sinks[1] -= 1);
        }

        #[test]
        fn another_head_dim() {
            refused("queries of another head dim", |x| x.q[2] = 16);
        }

        #[test]
        fn another_head_count() {
            refused("queries of another head count", |x| x.q[1] = 5);
            refused("heads that do not divide over the KV heads", |x| {
                x.a.kv_heads = 4
            });
        }

        #[test]
        fn a_cache_whose_width_changes() {
            let dev = Dev::default();
            for next in [32, 128] {
                let mut kv = Kv::new(16);
                kv.append(Tensor::ones([3, 64], &dev), Tensor::ones([3, 64], &dev));
                let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    kv.append(Tensor::ones([3, next], &dev), Tensor::ones([3, next], &dev))
                }));
                assert!(err.is_err(), "rows of {next} follow rows of 64");
            }
        }
    }

    /// Mini's real attention shape and window, across the 1024 boundary with
    /// the production tiles, in one call and in Drive-like and decode-like
    /// calls.
    #[test]
    fn mini_shape_across_the_window() {
        let sliding = AttnShape {
            heads: 24,
            kv_heads: 8,
            head_dim: 128,
            rel_extent: 1024,
            window: Some(1024),
        };
        let c = Case::new(sliding, 16, 1300, 5);
        check(
            &c,
            &[
                (&[1300], KEY_TILE, QUERY_TILE),
                (&[1000, 23, 1, 1, 1, 274], KEY_TILE, QUERY_TILE),
                (&[1020, 1, 1, 1, 1, 1, 1, 274], KEY_TILE, QUERY_TILE),
            ],
        );
        let full = AttnShape {
            window: None,
            ..sliding
        };
        let c = Case::new(full, 16, 1300, 6);
        check(
            &c,
            &[
                (&[1300], KEY_TILE, QUERY_TILE),
                (&[1000, 23, 1, 1, 1, 274], KEY_TILE, QUERY_TILE),
            ],
        );
    }

    #[test]
    fn splitk_matches_single_slot_across_edge_cases() {
        let dev = Dev::default();
        let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev));
        let heads = 24usize;
        let kv_heads = 8usize;
        let head_dim = 128usize;
        let eff = 1024usize;
        let kvd = kv_heads * head_dim;
        let scale = (head_dim as f32).powf(-0.5);

        let cases: &[(&str, usize, usize, Option<usize>, bool)] = &[
            ("nq40-p0-full", 40, 0, None, false),
            ("nq40-p1000-full", 40, 1000, None, false),
            ("nq40-p4096-full", 40, 4096, None, false),
            ("nq40-p2040-slide-short-run0", 40, 2040, Some(1024), false),
            (
                "nq128-p2000-slide-empty-qt1-run0",
                128,
                2000,
                Some(1024),
                false,
            ),
            ("nq40-p1000-empty-run0", 40, 1000, None, true),
            ("nq1024-p2048-carry-fallback", 1024, 2048, None, false),
        ];

        for &(name, nq, prior, window, prepend_empty_run) in cases {
            let mut kv = Kv::new(KEY_TILE);
            let total = prior + nq;
            let mut filled = 0;
            while filled < total {
                let take = (total - filled).min(KEY_TILE);
                let k = Tensor::<Bk, 2>::random(
                    [take, kvd],
                    burn::tensor::Distribution::Normal(0.0, 0.5),
                    &dev,
                );
                let v = Tensor::<Bk, 2>::random(
                    [take, kvd],
                    burn::tensor::Distribution::Normal(0.0, 0.5),
                    &dev,
                );
                kv.append(k, v);
                filled += take;
            }
            if let Some(w) = window {
                kv.evict_before((prior + 1).saturating_sub(w));
            }
            let held = held_segments(&kv);
            let mut runs = visible_runs(&held, window, prior, nq);
            let empty_k_v = if prepend_empty_run {
                let k = Tensor::<Bk, 2>::zeros([16, kvd], &dev).cast(DType::BF16);
                let v = Tensor::<Bk, 2>::zeros([16, kvd], &dev).cast(DType::BF16);
                let (kh, _) = handle_of_any(k);
                let (vh, _) = handle_of_any(v);
                Some((kh, vh))
            } else {
                None
            };
            if let Some((ref kh, ref vh)) = empty_k_v {
                // Run 0 placed past the last query so every query tile sees 0 keys.
                runs.insert(
                    0,
                    flash::KeyRun {
                        k: kh,
                        v: vh,
                        k_scales: None,
                        v_scales: None,
                        rows: 16,
                        lo: 0,
                        hi: 16,
                        base: prior + nq + 100,
                        row0: 0,
                    },
                );
            }
            let q = Tensor::<Bk, 2>::random(
                [nq, heads * head_dim],
                burn::tensor::Distribution::Normal(0.0, 1.0),
                &dev,
            )
            .cast(DType::BF16);
            let d_rel_pad = 16usize;
            let rel_state = Tensor::<Bk, 2>::random(
                [nq * heads, d_rel_pad],
                burn::tensor::Distribution::Normal(0.0, 0.2),
                &dev,
            )
            .cast(DType::BF16);
            let rel_w = Tensor::<Bk, 2>::random(
                [eff, d_rel_pad],
                burn::tensor::Distribution::Normal(0.0, 0.2),
                &dev,
            )
            .cast(DType::BF16);
            let sinks = Tensor::<Bk, 2>::random(
                [nq, heads],
                burn::tensor::Distribution::Normal(0.0, 1.0),
                &dev,
            );
            let (q_h, _) = handle_of_any(q);
            let (rel_state_h, _) = handle_of_any(rel_state);
            let (rel_w_h, _) = handle_of_any(rel_w);
            let sink_h = handle_of(sinks);

            let base_h = attend_mma::attend_mma_launch_with(
                &client,
                &q_h,
                &runs,
                &rel_state_h,
                &rel_w_h,
                eff,
                d_rel_pad,
                &sink_h,
                nq,
                prior,
                heads,
                kv_heads,
                head_dim,
                eff,
                window,
                scale,
                1,
                64,
                64 * 1024 * 1024,
            );
            let base: Vec<f32> =
                tensor_of(client.clone(), dev.clone(), base_h, nq, heads * head_dim)
                    .into_data()
                    .convert::<f32>()
                    .to_vec()
                    .expect("f32");

            let split_h = attend_mma::attend_mma_launch(
                &client,
                &q_h,
                &runs,
                &rel_state_h,
                &rel_w_h,
                eff,
                d_rel_pad,
                &sink_h,
                nq,
                prior,
                heads,
                kv_heads,
                head_dim,
                eff,
                window,
                scale,
            );
            let split: Vec<f32> =
                tensor_of(client.clone(), dev.clone(), split_h, nq, heads * head_dim)
                    .into_data()
                    .convert::<f32>()
                    .to_vec()
                    .expect("f32");

            assert!(
                split.iter().all(|x| x.is_finite()),
                "{name}: non-finite output in split-k"
            );
            let max_diff = base
                .iter()
                .zip(&split)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!(
                "PARITY case={name:<34} runs={} max_diff={max_diff:.3e}",
                runs.len()
            );
            if nq >= 1024 {
                assert_eq!(
                    max_diff, 0.0,
                    "{name}: long prefill must stay on 1-slot carry"
                );
            } else {
                // Each split keeps a tighter local running maximum `m_new` before
                // casting `P = exp(s - m_new)` to BF16 (7-bit mantissa, ~3.9e-3 ULP),
                // so per-split outputs differ from 1-slot carry by ~1e-4..2e-3.
                assert!(
                    max_diff <= 5e-3,
                    "{name}: split-k diverged from 1-slot carry: max_diff={max_diff:.3e}"
                );
            }
        }
    }

    #[test]
    fn batched_multi_run_and_empty_tail_matches_reference() {
        // 20 segments of 64 keys (1280 total) crosses the 16-run batch boundary
        // (batch 0: 16 runs covering keys 0..1024, batch 1: 4 runs covering
        // keys 1024..1280). Launching 400 queries at positions 880..1280 puts
        // early query tiles (880..1007) strictly before batch 1 so they have
        // zero visible keys in the finalizing batch while late tiles attend
        // across both batches.
        let a = AttnShape {
            heads: 24,
            kv_heads: 8,
            head_dim: 128,
            rel_extent: 256,
            window: None,
        };
        let case = Case::new(a, 16, 1280, 0x5EED_BA7C);
        let expected = case.reference();
        let got = case.tiled(&[880, 400], 64, QUERY_TILE);
        let mut worst = 0.0f32;
        for (idx, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            let d = (g - e).abs();
            if d > worst {
                worst = d;
            }
            assert!(
                d <= 6e-3,
                "batched multi-run mismatch at {idx}: got {g} expected {e} diff {d}"
            );
        }
        println!("batched_multi_run_and_empty_tail max_diff={worst:.3e}");
    }
    pub(super) fn seq(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed * 17) % 199) as f32 - 99.0) * 0.013)
            .collect()
    }

    pub(super) fn to_vec(t: Tensor<Bk, 2>) -> Vec<f32> {
        t.into_data().to_vec::<f32>().expect("f32 tensor data")
    }

    #[test]
    fn kv_fork_cow_isolation_bf16_fp8_nvfp4() {
        let dev = Default::default();
        let kv_dim = 128usize;
        let tile = 128usize;
        let pre_len = 2 * tile + 37; // 2 full pages + 37 partial rows (not % 16, not % 64)
        let suf_a_len = 140usize;
        let suf_b_len = 115usize;

        let make_t = |rows: usize, seed: usize| {
            Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(rows * kv_dim, seed), [rows, kv_dim]),
                &dev,
            )
        };
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        for fmt in [KvFormat::Bf16, KvFormat::Fp8E4m3, KvFormat::Nvfp4] {
            let pk = make_t(pre_len, 11);
            let pv = make_t(pre_len, 23);
            let ak = make_t(suf_a_len, 37);
            let av = make_t(suf_a_len, 53);
            let bk = make_t(suf_b_len, 71);
            let bv = make_t(suf_b_len, 89);

            let mut base = Kv::with_format(tile, fmt);
            base.append(pk.clone(), pv.clone());
            let base_k0 = to_vec(base.keys().unwrap());
            let base_v0 = to_vec(base.values().unwrap());

            let mut kv_a = base.fork();
            let mut kv_b = base.fork();
            assert_eq!(base.shared_prefix_pages(&kv_a), 2, "{fmt:?} shared full pages");
            assert_eq!(
                Kv::unique_allocated_pages(&[&base, &kv_a, &kv_b]),
                3,
                "{fmt:?}: 2 full + 1 partial segment shared once"
            );
            assert!(kv_a.trailing_segment_shared(), "{fmt:?} partial tail is shared before append");
            assert_eq!(
                Kv::unique_allocated_bytes(&[&base, &kv_a, &kv_b]),
                base.allocated_bytes(),
                "{fmt:?}: fork must share all segments with zero extra bytes"
            );

            kv_a.append(ak.clone(), av.clone());
            assert!(!kv_a.trailing_segment_shared(), "{fmt:?} tail unshared after CoW append");
            kv_b.append(bk.clone(), bv.clone());
            assert_eq!(
                Kv::unique_allocated_pages(&[&base, &kv_a, &kv_b]),
                2 + 1 + 2 + 2,
                "{fmt:?}: 2 shared full + 1 base partial + 2 kv_a private + 2 kv_b private"
            );
            assert_eq!(kv_a.shared_prefix_pages(&kv_b), 2, "{fmt:?} full prefix preserved");
            assert_eq!(max_diff(&to_vec(base.keys().unwrap()), &base_k0), 0.0, "{fmt:?} base K untouched");
            assert_eq!(max_diff(&to_vec(base.values().unwrap()), &base_v0), 0.0, "{fmt:?} base V untouched");

            let mut ref_a = Kv::with_format(tile, fmt);
            ref_a.append(pk.clone(), pv.clone());
            ref_a.append(ak.clone(), av.clone());
            let mut ref_b = Kv::with_format(tile, fmt);
            ref_b.append(pk.clone(), pv.clone());
            ref_b.append(bk.clone(), bv.clone());
            assert_eq!(
                max_diff(&to_vec(kv_a.keys().unwrap()), &to_vec(ref_a.keys().unwrap())),
                0.0,
                "{fmt:?} kv_a K vs independent"
            );
            assert_eq!(
                max_diff(&to_vec(kv_a.values().unwrap()), &to_vec(ref_a.values().unwrap())),
                0.0,
                "{fmt:?} kv_a V vs independent"
            );
            assert_eq!(
                max_diff(&to_vec(kv_b.keys().unwrap()), &to_vec(ref_b.keys().unwrap())),
                0.0,
                "{fmt:?} kv_b K vs independent"
            );
            assert_eq!(
                max_diff(&to_vec(kv_b.values().unwrap()), &to_vec(ref_b.values().unwrap())),
                0.0,
                "{fmt:?} kv_b V vs independent"
            );

            let snap_a_k = to_vec(kv_a.keys().unwrap());
            let snap_a_v = to_vec(kv_a.values().unwrap());
            kv_b.truncate(tile + 21);
            ref_b.truncate(tile + 21);
            let ck = make_t(45, 131);
            let cv = make_t(45, 149);
            kv_b.append(ck.clone(), cv.clone());
            ref_b.append(ck, cv);
            assert_eq!(kv_a.shared_prefix_pages(&kv_b), 1, "{fmt:?} page 0 still shared");
            assert_eq!(max_diff(&to_vec(base.keys().unwrap()), &base_k0), 0.0, "{fmt:?} base K after truncate");
            assert_eq!(max_diff(&to_vec(base.values().unwrap()), &base_v0), 0.0, "{fmt:?} base V after truncate");
            assert_eq!(max_diff(&to_vec(kv_a.keys().unwrap()), &snap_a_k), 0.0, "{fmt:?} kv_a K after sibling truncate");
            assert_eq!(max_diff(&to_vec(kv_a.values().unwrap()), &snap_a_v), 0.0, "{fmt:?} kv_a V after sibling truncate");
            assert_eq!(
                max_diff(&to_vec(kv_b.keys().unwrap()), &to_vec(ref_b.keys().unwrap())),
                0.0,
                "{fmt:?} kv_b K after truncate+append"
            );
            assert_eq!(
                max_diff(&to_vec(kv_b.values().unwrap()), &to_vec(ref_b.values().unwrap())),
                0.0,
                "{fmt:?} kv_b V after truncate+append"
            );

            kv_b.truncate(0);
            let mut empty_fork = kv_b.fork();
            assert_eq!(empty_fork.end(), 0);
            empty_fork.append(make_t(19, 173), make_t(19, 179));
            assert_eq!(empty_fork.end(), 19);
        }
    }

    #[test]
    fn attend_grouped_shared_prefix_matches_independent_staggered_positions() {
        use cubecl::Runtime;
        let dev = Default::default();
        let client = CudaRuntime::client(&dev);
        let (heads, kv_heads, hd, d_rel, rel_extent, tile) = (24usize, 8, 128, 16, 512, 256);
        let kv_dim = kv_heads * hd;
        let shape = AttnShape {
            heads,
            kv_heads,
            head_dim: hd,
            rel_extent,
            window: None,
        };
        let rel_bytes: Vec<u8> = seq(d_rel * rel_extent, 100 + rel_extent)
            .into_iter()
            .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        let rel_proj = RelProj::new(&client, &rel_bytes, d_rel, rel_extent);

        let make_t = |rows: usize, seed: usize| {
            Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(rows * kv_dim, seed), [rows, kv_dim]),
                &dev,
            )
        };

        let formats: Vec<KvFormat> = if flash::device_supports_nvfp4_mma(&client) {
            vec![KvFormat::Bf16, KvFormat::Fp8E4m3, KvFormat::Nvfp4]
        } else {
            vec![KvFormat::Bf16, KvFormat::Fp8E4m3]
        };

        for fmt in formats {
            let mut shared = Kv::with_format(tile, fmt);
            shared.append(make_t(4 * tile, 201), make_t(4 * tile, 301));

            let mut all_shared = Vec::new();
            for (i, &suf) in [540usize, 720, 910, 1100].iter().enumerate() {
                let mut kv = shared.fork();
                kv.append(make_t(suf, 400 + i * 17), make_t(suf, 500 + i * 17));
                all_shared.push(kv);
            }
            let mut unshared = Kv::with_format(tile, fmt);
            unshared.append(make_t(1350, 777), make_t(1350, 888));
            let mixed: Vec<&Kv> = vec![&all_shared[0], &unshared, &all_shared[2], &all_shared[3]];

            for (case_name, kv_refs) in [
                ("all_shared_4", all_shared.iter().collect::<Vec<_>>()),
                ("mixed_3shared_1solo", mixed),
            ] {
                let n = kv_refs.len();
                let owners: Vec<(&Kv, usize)> =
                    kv_refs.iter().map(|kv| (*kv, kv.end() - 1)).collect();
                let q_all = Tensor::<Bk, 3>::from_data(
                    burn::tensor::TensorData::new(seq(n * heads * hd, 900), [n, heads, hd]),
                    &dev,
                );
                let rel_pad_k = rel_proj.padded_k();
                let rel_pad_rows = (n * heads).next_multiple_of(bf16gemm::MTILE);
                let mut rel_f32 = vec![0.0f32; rel_pad_rows * rel_pad_k];
                let rel_raw = seq(n * heads * d_rel, 901);
                for r in 0..n * heads {
                    rel_f32[r * rel_pad_k..r * rel_pad_k + d_rel]
                        .copy_from_slice(&rel_raw[r * d_rel..(r + 1) * d_rel]);
                }
                let rel_bf16_bytes: Vec<u8> = rel_f32
                    .iter()
                    .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                    .collect();
                let rel_bf16_all = client.create_from_slice(&rel_bf16_bytes);
                let sinks_all = Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(seq(n * heads, 902), [n, heads]),
                    &dev,
                );

                let got = to_vec(attend_grouped_prepped(
                    &shape,
                    q_all.clone(),
                    rel_bf16_all,
                    rel_pad_rows,
                    &rel_proj,
                    sinks_all.clone(),
                    &owners,
                    QUERY_TILE,
                ));

                for (i, &(kv, pos)) in owners.iter().enumerate() {
                    let qi = q_all.clone().slice([i..i + 1, 0..heads, 0..hd]);
                    let si = sinks_all.clone().slice([i..i + 1, 0..heads]);
                    let one_pad = heads.next_multiple_of(bf16gemm::MTILE);
                    let mut one_f32 = vec![0.0f32; one_pad * rel_pad_k];
                    for h in 0..heads {
                        let src_r = i * heads + h;
                        one_f32[h * rel_pad_k..h * rel_pad_k + d_rel]
                            .copy_from_slice(&rel_raw[src_r * d_rel..(src_r + 1) * d_rel]);
                    }
                    let one_bytes: Vec<u8> = one_f32
                        .iter()
                        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                        .collect();
                    let one_rel = client.create_from_slice(&one_bytes);
                    let expected = to_vec(attend_prepped(
                        &shape, qi, one_rel, one_pad, &rel_proj, si, kv, pos, QUERY_TILE,
                    ));
                    let row = &got[i * heads * hd..(i + 1) * heads * hd];
                    let delta = row
                        .iter()
                        .zip(&expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        delta < 1e-4,
                        "{fmt:?} {case_name} owner {i} (pos={pos}): shared-prefix grouped mismatch {delta:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn grouped_conv_and_kv_bf16_match_per_owner() {
        use cubecl::Runtime;
        let dev = Default::default();
        let client = CudaRuntime::client(&dev);

        // 1. Batched static conv (kernel=3 and kernel=4, with & without residual, N=10 > CAP=8).
        for &(c, kernel, with_res) in &[(2304usize, 3usize, false), (2304, 4, true)] {
            let n = 10usize;
            let keep = kernel - 1;
            let x = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(n * c, 11), [n, c]),
                &dev,
            );
            let w = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(c * kernel, 23), [c, kernel]),
                &dev,
            );
            let res = with_res.then(|| {
                Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(seq(n * c, 37), [n, c]),
                    &dev,
                )
            });
            let mut h_ref: Vec<Tensor<Bk, 2>> = (0..n)
                .map(|i| {
                    Tensor::<Bk, 2>::from_data(
                        burn::tensor::TensorData::new(seq(keep * c, 100 + i), [keep, c]),
                        &dev,
                    )
                })
                .collect();
            let mut h_grp: Vec<Tensor<Bk, 2>> = (0..n)
                .map(|i| {
                    Tensor::<Bk, 2>::from_data(
                        burn::tensor::TensorData::new(seq(keep * c, 100 + i), [keep, c]),
                        &dev,
                    )
                })
                .collect();
            let out_ref = client.empty(n * c * 4);
            let out_grp = client.empty(n * c * 4);
            for i in 0..n {
                assert!(rows::conv_step_strided_into(
                    &mut h_ref[i],
                    &x,
                    i,
                    1,
                    0,
                    c,
                    &w,
                    0.5,
                    res.as_ref(),
                    i,
                    &out_ref,
                    n,
                    i,
                ));
            }
            let mut h_refs: Vec<&mut Tensor<Bk, 2>> = h_grp.iter_mut().collect();
            assert!(rows::conv_step_grouped_into(
                &mut h_refs,
                &x,
                &w,
                0.5,
                res.as_ref(),
                &out_grp,
            ));
            let y_ref = to_vec(tensor_of(client.clone(), dev.clone(), out_ref, n, c));
            let y_grp = to_vec(tensor_of(client.clone(), dev.clone(), out_grp, n, c));
            let dy = y_ref
                .iter()
                .zip(&y_grp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                dy < 1e-6,
                "conv_step_grouped k={kernel} res={with_res} out diff={dy:e}"
            );
            for i in 0..n {
                let dh = to_vec(h_ref[i].clone())
                    .into_iter()
                    .zip(to_vec(h_grp[i].clone()))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(dh, 0.0, "conv_step_grouped hist {i} diff={dh:e}");
            }
        }

        // 2. Batched sliding BF16 K/V conv + clip/RMS (N=10 > CAP=8, both L2-clip & unit-RMS).
        let (kvh, hd) = (8usize, 128usize);
        let kv_dim = kvh * hd;
        for &is_clip in &[true, false] {
            let n = 10usize;
            let kernel = 3usize;
            let keep = kernel - 1;
            let src = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(n * kv_dim, 51), [n, kv_dim]),
                &dev,
            );
            let w = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(kv_dim * kernel, 61), [kv_dim, kernel]),
                &dev,
            );
            let mut h_ref: Vec<Tensor<Bk, 2>> = (0..n)
                .map(|i| {
                    Tensor::<Bk, 2>::from_data(
                        burn::tensor::TensorData::new(seq(keep * kv_dim, 200 + i), [keep, kv_dim]),
                        &dev,
                    )
                })
                .collect();
            let mut h_grp: Vec<Tensor<Bk, 2>> = (0..n)
                .map(|i| {
                    Tensor::<Bk, 2>::from_data(
                        burn::tensor::TensorData::new(seq(keep * kv_dim, 200 + i), [keep, kv_dim]),
                        &dev,
                    )
                })
                .collect();
            let segs_ref: Vec<Handle> = (0..n).map(|_| client.empty(16 * kv_dim * 2)).collect();
            let segs_grp: Vec<Handle> = (0..n).map(|_| client.empty(16 * kv_dim * 2)).collect();
            let offs: Vec<usize> = (0..n).map(|i| (i * 3) % 15).collect();
            let param = if is_clip { 22.627f32 } else { 1e-6f32 };
            for i in 0..n {
                assert!(rows::conv_step_into_kv_bf16_rows(
                    &mut h_ref[i],
                    &src,
                    i,
                    1,
                    0,
                    &w,
                    &segs_ref[i],
                    16,
                    offs[i],
                    0.5,
                    param,
                    kvh,
                    hd,
                    is_clip,
                ));
            }
            let targets: Vec<(&Handle, usize, usize)> = segs_grp
                .iter()
                .zip(&offs)
                .map(|(h, &o)| (h, 16usize, o))
                .collect();
            let mut h_refs: Vec<&mut Tensor<Bk, 2>> = h_grp.iter_mut().collect();
            assert!(rows::conv_step_into_kv_bf16_grouped(
                &mut h_refs,
                &src,
                0,
                &w,
                &targets,
                0.5,
                param,
                kvh,
                hd,
                is_clip,
            ));
            for i in 0..n {
                let r_row = to_vec(
                    tensor_of_dt(client.clone(), dev.clone(), segs_ref[i].clone(), 16, kv_dim, DType::BF16)
                        .slice([offs[i]..offs[i] + 1, 0..kv_dim])
                        .cast(DType::F32),
                );
                let g_row = to_vec(
                    tensor_of_dt(client.clone(), dev.clone(), segs_grp[i].clone(), 16, kv_dim, DType::BF16)
                        .slice([offs[i]..offs[i] + 1, 0..kv_dim])
                        .cast(DType::F32),
                );
                let dk = r_row
                    .iter()
                    .zip(&g_row)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(dk, 0.0, "kv_conv_bf16_grouped clip={is_clip} owner {i} diff={dk:e}");
                let dh = to_vec(h_ref[i].clone())
                    .into_iter()
                    .zip(to_vec(h_grp[i].clone()))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(dh, 0.0, "kv_conv_bf16_grouped hist {i} diff={dh:e}");
            }
        }
    }
}

#[cfg(test)]
mod cost {
    //! Wall time of [`attend`] alone at Mini's full-attention shape, with the
    //! production tiles, synchronised by downloading the output. Not a test of
    //! anything; run with `--ignored --nocapture` to print.

    use super::*;
    use cubecl::Runtime;
    use std::time::Instant;

    type Dev = burn::backend::cuda::CudaDevice;

    fn time(
        kv: &Kv,
        t: usize,
        first: usize,
        a: &AttnShape,
        proj: &RelProj,
        dev: &Dev,
        reps: usize,
    ) -> f64 {
        let q = Tensor::<Bk, 3>::random(
            [t, a.heads, a.head_dim],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            dev,
        );
        let rel = Tensor::<Bk, 2>::random(
            [t * a.heads, 16],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            dev,
        );
        let sinks = Tensor::<Bk, 2>::zeros([t, a.heads], dev);
        let _ = attend(
            a,
            q.clone(),
            rel.clone(),
            proj,
            sinks.clone(),
            kv,
            first,
            QUERY_TILE,
        )
        .into_data();
        let t0 = Instant::now();
        for _ in 0..reps {
            let _ = attend(
                a,
                q.clone(),
                rel.clone(),
                proj,
                sinks.clone(),
                kv,
                first,
                QUERY_TILE,
            )
            .into_data();
        }
        t0.elapsed().as_secs_f64() / reps as f64
    }

    #[test]
    #[ignore]
    fn full_attention_cost_at_length() {
        let dev = Dev::default();
        let a = AttnShape {
            heads: 24,
            kv_heads: 8,
            head_dim: 128,
            rel_extent: 1024,
            window: None,
        };
        let proj = RelProj::new(
            &client_of(&Tensor::<Bk, 1>::zeros([1], &dev)),
            &[0u8; 16 * 1024 * 2],
            16,
            1024,
        );
        let kvd = a.kv_heads * a.head_dim;
        let mut kv = Kv::new(KEY_TILE);
        let mut filled = 0;
        for n in [4096usize, 16384, 65536, 131072] {
            while filled < n {
                let r = Tensor::<Bk, 2>::random(
                    [4096, kvd],
                    burn::tensor::Distribution::Normal(0.0, 1.0),
                    &dev,
                );
                kv.append(r.clone(), r);
                filled += 4096;
            }
            // a 4096-query chunk ending at n (Drive's prefill call), and one decode query at n - 1
            let chunk = time(&kv, 4096, n - 4096, &a, &proj, &dev, 2);
            let step = time(&kv, 1, n - 1, &a, &proj, &dev, 5);
            println!(
                "keys {n}: 4096-query chunk {chunk:.3} s ({} tile pairs, {:.2} ms a pair); one decode query {:.1} ms ({} segments)",
                4 * n / KEY_TILE - 6,
                chunk * 1e3 / (4 * n / KEY_TILE - 6) as f64,
                step * 1e3,
                n / KEY_TILE
            );
        }
    }

    #[test]
    #[ignore]
    fn splitk_target_sweep() {
        use burn::tensor::backend::Backend;
        let dev = Dev::default();
        let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev));
        let heads = 24usize;
        let kv_heads = 8usize;
        let head_dim = 128usize;
        let eff = 1024usize;
        let kvd = kv_heads * head_dim;
        let scale = (head_dim as f32).powf(-0.5);
        let configs: &[(&str, usize, usize)] = &[
            ("base-carry", 1, 64),
            ("t24-m64", 24, 64),
            ("t48-m64", 48, 64),
            ("t64-m64", 64, 64),
            ("t96-m64", 96, 64),
            ("t128-m64", 128, 64),
            ("t48-m128", 48, 128),
            ("t96-m128", 96, 128),
            ("t128-m128", 128, 128),
        ];
        let cases: &[(&str, usize, usize, Option<usize>)] = &[
            ("nq40-p0-full", 40, 0, None),
            ("nq40-p1000-slide", 40, 1000, Some(1024)),
            ("nq40-p1000-full", 40, 1000, None),
            ("nq40-p4096-slide", 40, 4096, Some(1024)),
            ("nq40-p4096-full", 40, 4096, None),
            ("nq40-p8192-full", 40, 8192, None),
            ("nq40-p32768-full", 40, 32768, None),
            ("nq128-p4096-full", 128, 4096, None),
            ("nq1024-p4096-full", 1024, 4096, None),
        ];
        let mut results: std::collections::BTreeMap<(String, String), f64> =
            std::collections::BTreeMap::new();
        for &(cname, nq, prior, window) in cases {
            let mut kv = Kv::new(KEY_TILE);
            let total = prior + nq;
            let mut filled = 0;
            while filled < total {
                let take = (total - filled).min(KEY_TILE);
                let k = Tensor::<Bk, 2>::random(
                    [take, kvd],
                    burn::tensor::Distribution::Normal(0.0, 0.5),
                    &dev,
                );
                let v = Tensor::<Bk, 2>::random(
                    [take, kvd],
                    burn::tensor::Distribution::Normal(0.0, 0.5),
                    &dev,
                );
                kv.append(k, v);
                filled += take;
            }
            if let Some(w) = window {
                kv.evict_before((prior + 1).saturating_sub(w));
            }
            let held = held_segments(&kv);
            let runs = visible_runs(&held, window, prior, nq);
            let q = Tensor::<Bk, 2>::random(
                [nq, heads * head_dim],
                burn::tensor::Distribution::Normal(0.0, 1.0),
                &dev,
            )
            .cast(DType::BF16);
            let d_rel_pad = 16usize;
            let rel_state = Tensor::<Bk, 2>::random(
                [nq * heads, d_rel_pad],
                burn::tensor::Distribution::Normal(0.0, 0.2),
                &dev,
            )
            .cast(DType::BF16);
            let rel_w = Tensor::<Bk, 2>::random(
                [eff, d_rel_pad],
                burn::tensor::Distribution::Normal(0.0, 0.2),
                &dev,
            )
            .cast(DType::BF16);
            let sinks = Tensor::<Bk, 2>::zeros([nq, heads], &dev);
            let (q_h, _) = handle_of_any(q);
            let (rel_state_h, _) = handle_of_any(rel_state);
            let (rel_w_h, _) = handle_of_any(rel_w);
            let sink_h = handle_of(sinks);

            let mut baseline_out: Option<Vec<f32>> = None;
            let reps = if nq >= 1024 || prior >= 32768 { 15 } else { 40 };
            for &(label, target, min_k) in configs {
                let mut sample_out: Option<Vec<f32>> = None;
                for w in 0..5 {
                    let out_h = attend_mma::attend_mma_launch_with(
                        &client,
                        &q_h,
                        &runs,
                        &rel_state_h,
                        &rel_w_h,
                        eff,
                        d_rel_pad,
                        &sink_h,
                        nq,
                        prior,
                        heads,
                        kv_heads,
                        head_dim,
                        eff,
                        window,
                        scale,
                        target,
                        min_k,
                        64 * 1024 * 1024,
                    );
                    if w == 0 {
                        let t = tensor_of(client.clone(), dev.clone(), out_h, nq, heads * head_dim);
                        sample_out = Some(t.into_data().convert::<f32>().to_vec().expect("f32"));
                    }
                }
                <Bk as Backend>::sync(&dev).expect("sync");
                let sample = sample_out.unwrap();
                let max_diff = match &baseline_out {
                    None => {
                        baseline_out = Some(sample);
                        0.0f32
                    }
                    Some(base) => base
                        .iter()
                        .zip(&sample)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max),
                };
                let mut times_us = Vec::with_capacity(reps);
                for _ in 0..reps {
                    <Bk as Backend>::sync(&dev).expect("sync");
                    let t0 = Instant::now();
                    let _out = attend_mma::attend_mma_launch_with(
                        &client,
                        &q_h,
                        &runs,
                        &rel_state_h,
                        &rel_w_h,
                        eff,
                        d_rel_pad,
                        &sink_h,
                        nq,
                        prior,
                        heads,
                        kv_heads,
                        head_dim,
                        eff,
                        window,
                        scale,
                        target,
                        min_k,
                        64 * 1024 * 1024,
                    );
                    <Bk as Backend>::sync(&dev).expect("sync");
                    times_us.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                times_us.sort_by(f64::total_cmp);
                let med = times_us[times_us.len() / 2];
                let min_t = times_us[0];
                results.insert((cname.to_string(), label.to_string()), med);
                println!(
                    "SWEEP case={cname:<18} cfg={label:<10} runs={} med_us={med:8.1} min_us={min_t:8.1} max_diff={max_diff:.3e}",
                    runs.len()
                );
            }
        }
        println!("--- 48-visit P3 estimate (40*slide + 8*full, ms) ---");
        for &(label, _, _) in configs {
            let p1000 = (40.0 * results[&("nq40-p1000-slide".into(), label.into())]
                + 8.0 * results[&("nq40-p1000-full".into(), label.into())])
                / 1000.0;
            let p4096 = (40.0 * results[&("nq40-p4096-slide".into(), label.into())]
                + 8.0 * results[&("nq40-p4096-full".into(), label.into())])
                / 1000.0;
            let p8192 = (40.0 * results[&("nq40-p4096-slide".into(), label.into())]
                + 8.0 * results[&("nq40-p8192-full".into(), label.into())])
                / 1000.0;
            let p32768 = (40.0 * results[&("nq40-p4096-slide".into(), label.into())]
                + 8.0 * results[&("nq40-p32768-full".into(), label.into())])
                / 1000.0;
            println!(
                "EST48 cfg={label:<10} p1000={p1000:6.3}ms p4096={p4096:6.3}ms p8192={p8192:6.3}ms p32768={p32768:6.3}ms"
            );
        }
    }

    #[test]
    #[ignore]
    fn long_prefill_4096_cost() {
        use burn::tensor::backend::Backend;
        let dev = Dev::default();
        let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev));
        let heads = 24usize;
        let kv_heads = 8usize;
        let head_dim = 128usize;
        let d_rel = 16usize;
        let rel_extent = 1024usize;
        let kvd = kv_heads * head_dim;
        let proj = RelProj::new(&client, &[0u8; 16 * 1024 * 2], d_rel, rel_extent);

        let bench = |name: &str, prior: usize, window: Option<usize>, reps: usize| -> f64 {
            let a = AttnShape {
                heads,
                kv_heads,
                head_dim,
                rel_extent,
                window,
            };
            let nq = 4096usize;
            let mut kv = Kv::new(KEY_TILE);
            let total = prior + nq;
            let mut filled = 0;
            while filled < total {
                let take = (total - filled).min(KEY_TILE);
                let k = Tensor::<Bk, 2>::random(
                    [take, kvd],
                    burn::tensor::Distribution::Normal(0.0, 0.5),
                    &dev,
                );
                let v = Tensor::<Bk, 2>::random(
                    [take, kvd],
                    burn::tensor::Distribution::Normal(0.0, 0.5),
                    &dev,
                );
                kv.append(k, v);
                filled += take;
            }
            if let Some(w) = window {
                kv.evict_before((prior + 1).saturating_sub(w));
            }
            let q = Tensor::<Bk, 3>::random(
                [nq, heads, head_dim],
                burn::tensor::Distribution::Normal(0.0, 1.0),
                &dev,
            )
            .cast(DType::BF16);
            let rel_bf16_t = Tensor::<Bk, 2>::random(
                [nq * heads, proj.padded_k()],
                burn::tensor::Distribution::Normal(0.0, 0.2),
                &dev,
            )
            .cast(DType::BF16);
            let (rel_bf16, _) = handle_of_any(rel_bf16_t);
            let sinks = Tensor::<Bk, 2>::zeros([nq, heads], &dev);
            for _ in 0..3 {
                let _ = attend_prepped(
                    &a,
                    q.clone(),
                    rel_bf16.clone(),
                    nq * heads,
                    &proj,
                    sinks.clone(),
                    &kv,
                    prior,
                    QUERY_TILE,
                );
            }
            <Bk as Backend>::sync(&dev).expect("sync");
            let mut times_ms = Vec::with_capacity(reps);
            for _ in 0..reps {
                <Bk as Backend>::sync(&dev).expect("sync");
                let t0 = Instant::now();
                let _ = attend_prepped(
                    &a,
                    q.clone(),
                    rel_bf16.clone(),
                    nq * heads,
                    &proj,
                    sinks.clone(),
                    &kv,
                    prior,
                    QUERY_TILE,
                );
                <Bk as Backend>::sync(&dev).expect("sync");
                times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            times_ms.sort_by(f64::total_cmp);
            let med = times_ms[times_ms.len() / 2];
            let min_t = times_ms[0];
            println!("PREFILL4096 case={name:<18} med_ms={med:7.3} min_ms={min_t:7.3}");
            med
        };

        let slide_p4k = bench("slide-p4096", 4096, Some(1024), 10);
        let full_p0 = bench("full-p0", 0, None, 10);
        let full_p4k = bench("full-p4096", 4096, None, 10);
        let full_p28k = bench("full-p28672", 28672, None, 8);
        println!(
            "EST48_PREFILL4096 p4096={:.2}ms (slide40={:.2} full8={:.2}) p28672={:.2}ms (slide40={:.2} full8={:.2}) [p0_full8={:.2}]",
            40.0 * slide_p4k + 8.0 * full_p4k,
            40.0 * slide_p4k,
            8.0 * full_p4k,
            40.0 * slide_p4k + 8.0 * full_p28k,
            40.0 * slide_p4k,
            8.0 * full_p28k,
            8.0 * full_p0,
        );
    }

    #[test]
    fn attend_grouped_prepped_matches_single_owner_heterogeneous() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let probe = Tensor::<Bk, 1>::zeros([1], &dev);
        let client = client_of(&probe);
        let seq = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 53 + seed * 29 + 13) % 223) as f32 - 111.0) * 0.012)
                .collect()
        };
        let to_vec = |t: Tensor<Bk, 2>| -> Vec<f32> {
            t.into_data().convert::<f32>().to_vec::<f32>().unwrap()
        };

        let (heads, kv_heads, hd, d_rel) = (24usize, 8usize, 128usize, 64usize);
        let kv_dim = kv_heads * hd;
        let q_dim = heads * hd;
        // Covers direct_out=true (pos=0, 12) and multi-split combine across 1..2 segments (pos=511, 1024, 1500).
        let owner_pos = [0usize, 12, 511, 1024, 1500];
        let n = owner_pos.len();

        for (label, rel_extent, window) in [
            ("sliding", 512usize, Some(512usize)),
            ("full", 2048usize, None),
        ] {
            let shape = AttnShape {
                heads,
                kv_heads,
                head_dim: hd,
                rel_extent,
                window,
            };
            let rel_bytes: Vec<u8> = seq(d_rel * rel_extent, 100 + rel_extent)
                .into_iter()
                .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
                .collect();
            let rel_proj = RelProj::new(&client, &rel_bytes, d_rel, rel_extent);

            let mut kvs: Vec<Kv> = Vec::with_capacity(n);
            for (i, &pos) in owner_pos.iter().enumerate() {
                let mut kv = Kv::new(KEY_TILE);
                let len = pos + 1;
                let k = Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(seq(len * kv_dim, 200 + i * 7), [len, kv_dim]),
                    &dev,
                );
                let v = Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(seq(len * kv_dim, 300 + i * 7), [len, kv_dim]),
                    &dev,
                );
                kv.append(k, v);
                if let Some(w) = window {
                    kv.evict_before((pos + 1).saturating_sub(w));
                }
                kvs.push(kv);
            }

            let q_all = Tensor::<Bk, 3>::from_data(
                burn::tensor::TensorData::new(seq(n * q_dim, 400), [n, heads, hd]),
                &dev,
            );
            let rel_pad_k = rel_proj.padded_k();
            let rel_pad_rows = (n * heads).next_multiple_of(bf16gemm::MTILE);
            let mut rel_f32 = vec![0.0f32; rel_pad_rows * rel_pad_k];
            let rel_raw = seq(n * heads * d_rel, 401);
            for r in 0..n * heads {
                rel_f32[r * rel_pad_k..r * rel_pad_k + d_rel]
                    .copy_from_slice(&rel_raw[r * d_rel..(r + 1) * d_rel]);
            }
            let rel_bf16_bytes: Vec<u8> = rel_f32
                .iter()
                .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                .collect();
            let rel_bf16_all = client.create_from_slice(&rel_bf16_bytes);
            let sinks_all = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(n * heads, 402), [n, heads]),
                &dev,
            );

            let owner_refs: Vec<(&Kv, usize)> = kvs
                .iter()
                .zip(owner_pos)
                .map(|(kv, pos)| (kv, pos))
                .collect();
            let got = to_vec(attend_grouped_prepped(
                &shape,
                q_all.clone(),
                rel_bf16_all,
                rel_pad_rows,
                &rel_proj,
                sinks_all.clone(),
                &owner_refs,
                QUERY_TILE,
            ));

            for (i, &pos) in owner_pos.iter().enumerate() {
                let qi = q_all.clone().slice([i..i + 1, 0..heads, 0..hd]);
                let si = sinks_all.clone().slice([i..i + 1, 0..heads]);
                let one_pad = heads.next_multiple_of(bf16gemm::MTILE);
                let mut one_f32 = vec![0.0f32; one_pad * rel_pad_k];
                for h in 0..heads {
                    let src_r = i * heads + h;
                    one_f32[h * rel_pad_k..h * rel_pad_k + d_rel]
                        .copy_from_slice(&rel_raw[src_r * d_rel..(src_r + 1) * d_rel]);
                }
                let one_bytes: Vec<u8> = one_f32
                    .iter()
                    .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                    .collect();
                let one_rel = client.create_from_slice(&one_bytes);
                let expected = to_vec(attend_prepped(
                    &shape, qi, one_rel, one_pad, &rel_proj, si, &kvs[i], pos, QUERY_TILE,
                ));
                let got_row = &got[i * q_dim..(i + 1) * q_dim];
                let max_mag = expected.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                let err = got_row
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_mag > 1e-2,
                    "{label} owner {i} pos {pos}: degenerate output max_mag={max_mag}"
                );
                assert!(
                    err <= 5e-4,
                    "{label} owner {i} pos {pos}: grouped vs single err={err:e}"
                );
            }
        }
    }

    #[test]
    fn attend_mma_toeplitz_rel_and_fused_gate_parity() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev));
        let seq = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 53 + seed * 29 + 13) % 223) as f32 - 111.0) * 0.012)
                .collect()
        };
        let to_vec = |t: Tensor<Bk, 2>| -> Vec<f32> {
            t.into_data().convert::<f32>().to_vec::<f32>().unwrap()
        };
        let (heads, kv_heads, hd, d_rel, rel_extent) = (24, 8, 128, 16, 1024);
        let q_dim = heads * hd;
        let kv_dim = kv_heads * hd;

        let rel_bytes: Vec<u8> = seq(d_rel * rel_extent, 777)
            .into_iter()
            .flat_map(|v| half::bf16::from_f32(v * 0.5).to_le_bytes())
            .collect();
        let rel_proj = RelProj::new(&client, &rel_bytes, d_rel, rel_extent);

        // Cover:
        // 1. Sliding window with prior=1024, nq=384 (slots=1, fuse_gate=true, interior_near + boundary_near)
        // 2. Full attention with prior=0, nq=400 (slots=1, fuse_gate=true, non-multiple of 16/64 tail)
        // 3. Multi-batch full attention (17 segs > 16, nq=384, slots=1, carry+finalize+fuse_gate=true)
        // 4. Split-K fallback (prior=1024, nq=130, slots>1, fuse_gate=false -> F32 -> gated_sigmoid)
        let cases = [
            (
                "sliding_fused_slots1",
                1024usize,
                384usize,
                Some(1024usize),
                1024usize,
            ),
            ("full_fused_non_mult16", 0usize, 400usize, None, 1024usize),
            ("full_fused_multibatch_17", 17 * 64, 384usize, None, 64usize),
            (
                "sliding_splitk_fallback",
                1024usize,
                130usize,
                Some(1024usize),
                1024usize,
            ),
        ];

        for (label, prior, nq, window, seg_rows) in cases {
            let shape = AttnShape {
                heads,
                kv_heads,
                head_dim: hd,
                rel_extent,
                window,
            };
            let mut kv = Kv::new(seg_rows);
            let total = prior + nq;
            let k = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(total * kv_dim, 11 + prior), [total, kv_dim]),
                &dev,
            );
            let v = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(total * kv_dim, 29 + prior), [total, kv_dim]),
                &dev,
            );
            kv.append(k, v);
            let q = Tensor::<Bk, 3>::from_data(
                burn::tensor::TensorData::new(seq(nq * q_dim, 47 + nq), [nq, heads, hd]),
                &dev,
            );
            let rel = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(
                    seq(nq * heads * d_rel, 61 + nq),
                    [nq * heads, d_rel],
                ),
                &dev,
            );
            let sinks = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(nq * heads, 73 + nq), [nq, heads]),
                &dev,
            );

            // Reference: materialised exact softmax (`attend` with query_tile = 16 -> non-MMA path
            // isn't triggered when attend_mma applies, so compare against `attend_fused`/materialised
            // row-by-row via `attend` slices of 16 queries, which stay below FUSED_MAX_QUERIES=32).
            let mut ref_rows = Vec::with_capacity(nq * q_dim);
            let mut row0 = 0;
            while row0 < nq {
                let step = 16usize.min(nq - row0);
                let mut sub_kv = Kv::new(seg_rows);
                let sub_total = prior + row0 + step;
                let sk = Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(
                        seq(total * kv_dim, 11 + prior)[..sub_total * kv_dim].to_vec(),
                        [sub_total, kv_dim],
                    ),
                    &dev,
                );
                let sv = Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(
                        seq(total * kv_dim, 29 + prior)[..sub_total * kv_dim].to_vec(),
                        [sub_total, kv_dim],
                    ),
                    &dev,
                );
                sub_kv.append(sk, sv);
                let o_ref = attend(
                    &shape,
                    q.clone().slice([row0..row0 + step, 0..heads, 0..hd]),
                    rel.clone()
                        .slice([row0 * heads..(row0 + step) * heads, 0..d_rel]),
                    &rel_proj,
                    sinks.clone().slice([row0..row0 + step, 0..heads]),
                    &sub_kv,
                    prior + row0,
                    QUERY_TILE,
                );
                ref_rows.extend_from_slice(&to_vec(o_ref));
                row0 += step;
            }

            // Unfused MMA output vs reference.
            let o_mma = attend(
                &shape,
                q.clone(),
                rel.clone(),
                &rel_proj,
                sinks.clone(),
                &kv,
                prior,
                QUERY_TILE,
            );
            let mma_vec = to_vec(o_mma.clone());
            let rel_err = ref_rows
                .iter()
                .zip(&mma_vec)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                rel_err <= 2e-2,
                "{label}: Toeplitz MMA vs flash ref max_abs={rel_err:e}"
            );

            // Fused gate-sigmoid-bf16 (both BF16 and F32 packed gate) vs unfused MMA + gated_sigmoid_to_bf16.
            let gate_off = q_dim;
            let stride = q_dim * 2 + 128;
            let packed_f32 = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(nq * stride, 99 + nq), [nq, stride]),
                &dev,
            );
            let rel_pad_k = rel_proj.padded_k();
            let rel_pad_rows = (nq * heads).next_multiple_of(bf16gemm::MTILE);
            let mut rel_f32 = vec![0.0f32; rel_pad_rows * rel_pad_k];
            let rel_raw = to_vec(rel.clone());
            for r in 0..nq * heads {
                rel_f32[r * rel_pad_k..r * rel_pad_k + d_rel]
                    .copy_from_slice(&rel_raw[r * d_rel..(r + 1) * d_rel]);
            }
            let rel_bf16_bytes: Vec<u8> = rel_f32
                .iter()
                .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                .collect();

            let expected_f32 = to_vec(
                rows::gated_sigmoid_to_bf16(o_mma.clone(), &packed_f32, gate_off).cast(DType::F32),
            );
            for (g_label, packed) in [
                ("bf16_gate", packed_f32.clone().cast(DType::BF16)),
                ("f32_gate", packed_f32),
            ] {
                let rel_h = client.create_from_slice(&rel_bf16_bytes);
                let got_t = attend_prepped_gated_bf16(
                    &shape,
                    q.clone().cast(DType::BF16),
                    rel_h,
                    rel_pad_rows,
                    &rel_proj,
                    sinks.clone(),
                    &packed,
                    gate_off,
                    &kv,
                    prior,
                    QUERY_TILE,
                );
                assert_eq!(
                    got_t.dtype(),
                    DType::BF16,
                    "{label}/{g_label}: expected BF16"
                );
                let got = to_vec(got_t.cast(DType::F32));
                let g_err = expected_f32
                    .iter()
                    .zip(&got)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    g_err <= 2e-2,
                    "{label}/{g_label}: fused gate vs unfused max_abs={g_err:e}"
                );
            }
        }
    }

    #[test]
    fn kv_format_bytes_per_page_and_allocation() {
        assert_eq!(KvFormat::Bf16.bytes_per_page(1024, 1024), 4_194_304);
        assert_eq!(KvFormat::Fp8E4m3.bytes_per_page(1024, 1024), 2_097_152);
        assert_eq!(KvFormat::Nvfp4.bytes_per_page(1024, 1024), 1_179_648);

        let dev = burn::backend::cuda::CudaDevice::default();
        let kv_dim = 8 * 128;
        let data = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 37 + seed * 19 + 7) % 199) as f32 - 99.0) * 0.03)
                .collect()
        };
        let k1 = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(data(1500 * kv_dim, 1), [1500, kv_dim]),
            &dev,
        );
        let v1 = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(data(1500 * kv_dim, 2), [1500, kv_dim]),
            &dev,
        );
        for fmt in [KvFormat::Bf16, KvFormat::Fp8E4m3, KvFormat::Nvfp4] {
            let mut kv = Kv::with_format(1024, fmt);
            assert_eq!(kv.allocated_bytes(), 0);
            kv.append(k1.clone(), v1.clone());
            assert_eq!(kv.rows(), 1500);
            assert_eq!(kv.allocated_rows(), 2048);
            assert_eq!(kv.allocated_bytes(), 2 * fmt.bytes_per_page(1024, kv_dim));
            // Truncate back inside first page drops second page.
            kv.truncate(900);
            assert_eq!(kv.rows(), 900);
            assert_eq!(kv.allocated_rows(), 1024);
            assert_eq!(kv.allocated_bytes(), fmt.bytes_per_page(1024, kv_dim));
            let k_back = kv
                .keys()
                .expect("keys")
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(k_back.len(), 900 * kv_dim);
            assert!(k_back.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn quantized_kv_attend_mma_decode_and_grouped_match_dequant_bf16_reference() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev));
        let seq = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 41 + seed * 31 + 11) % 211) as f32 - 105.0) * 0.015)
                .collect()
        };
        let to_vec = |t: Tensor<Bk, 2>| -> Vec<f32> {
            t.into_data().convert::<f32>().to_vec::<f32>().unwrap()
        };
        let (heads, kv_heads, hd, d_rel, rel_extent) = (24, 8, 128, 16, 1024);
        let q_dim = heads * hd;
        let kv_dim = kv_heads * hd;
        let shape = AttnShape {
            heads,
            kv_heads,
            head_dim: hd,
            rel_extent,
            window: None,
        };
        let rel_bytes: Vec<u8> = seq(d_rel * rel_extent, 313)
            .into_iter()
            .flat_map(|v| half::bf16::from_f32(v * 0.4).to_le_bytes())
            .collect();
        let rel_proj = RelProj::new(&client, &rel_bytes, d_rel, rel_extent);

        // Multi-segment global KV (tile=1024, prior=1050 across 2 segments).
        for fmt in [KvFormat::Fp8E4m3, KvFormat::Nvfp4] {
            for (label, prior, nq) in [
                ("splitk_nq40", 1050usize, 40usize),
                ("prefill_nq128", 1040usize, 128usize),
                ("decode_nq1", 1050usize, 1usize),
            ] {
                let total = prior + nq;
                let k_all = Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(seq(total * kv_dim, 17 + nq), [total, kv_dim]),
                    &dev,
                );
                let v_all = Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(seq(total * kv_dim, 53 + nq), [total, kv_dim]),
                    &dev,
                );
                let mut kv_q = Kv::with_format(1024, fmt);
                kv_q.append_scaled_f32(&k_all, &v_all, 22.627, 1e-6, kv_heads, hd);
                assert_eq!(kv_q.rows(), total);

                // Exact reference: dequantized K and V held in a BF16 Kv cache.
                let k_deq = kv_q.keys().expect("dequant keys");
                let v_deq = kv_q.values().expect("dequant values");
                let mut kv_ref = Kv::with_format(1024, KvFormat::Bf16);
                kv_ref.append(k_deq, v_deq);

                let q = Tensor::<Bk, 3>::from_data(
                    burn::tensor::TensorData::new(seq(nq * q_dim, 71 + nq), [nq, heads, hd]),
                    &dev,
                );
                let rel = Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(
                        seq(nq * heads * d_rel, 89 + nq),
                        [nq * heads, d_rel],
                    ),
                    &dev,
                );
                let sinks = Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(seq(nq * heads, 101 + nq), [nq, heads]),
                    &dev,
                );

                let o_ref = to_vec(attend(
                    &shape,
                    q.clone(),
                    rel.clone(),
                    &rel_proj,
                    sinks.clone(),
                    &kv_ref,
                    prior,
                    QUERY_TILE,
                ));
                let o_q = to_vec(attend(
                    &shape,
                    q.clone(),
                    rel.clone(),
                    &rel_proj,
                    sinks.clone(),
                    &kv_q,
                    prior,
                    QUERY_TILE,
                ));
                let mut max_err = 0.0f32;
                let mut sum_sq_err = 0.0f64;
                let mut sum_sq_ref = 0.0f64;
                let mut dot = 0.0f64;
                let mut sum_sq_q = 0.0f64;
                for (&a, &b) in o_ref.iter().zip(&o_q) {
                    assert!(b.is_finite(), "{fmt:?}/{label}: non-finite output {b}");
                    let d = (a - b) as f64;
                    max_err = max_err.max((a - b).abs());
                    sum_sq_err += d * d;
                    sum_sq_ref += (a as f64) * (a as f64);
                    sum_sq_q += (b as f64) * (b as f64);
                    dot += (a as f64) * (b as f64);
                }
                let rel_rms = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt() as f32;
                let cos = (dot / (sum_sq_ref.sqrt() * sum_sq_q.sqrt()).max(1e-12)) as f32;
                eprintln!(
                    "  parity {fmt:?}/{label}: max_abs={max_err:.4e} rel_rms={rel_rms:.4e} cos={cos:.6}"
                );
                let (max_rel, min_cos) = match (fmt, nq) {
                    (KvFormat::Fp8E4m3, 1) => (5e-3, 0.9999),
                    (KvFormat::Nvfp4, 1) => (5e-2, 0.999),
                    (KvFormat::Fp8E4m3, _) => (5e-2, 0.999),
                    (KvFormat::Nvfp4, _) => (1.5e-1, 0.99),
                    _ => (5e-3, 0.9999),
                };
                assert!(
                    rel_rms <= max_rel && cos >= min_cos,
                    "{fmt:?}/{label}: quantized attend vs dequant BF16 ref max_abs={max_err:e} rel_rms={rel_rms:e} cos={cos:.6}"
                );
                if nq == 1 {
                    let max_dec_abs = match fmt {
                        KvFormat::Nvfp4 => 1.5e-1,
                        _ => 2e-2,
                    };
                    assert!(
                        max_err <= max_dec_abs,
                        "{fmt:?}/{label}: quantized decode vs dequant BF16 ref max_abs={max_err:e}"
                    );
                }

                // Also verify fused gated BF16 prefill path for nq >= 40.
                if nq >= 40 {
                    let gate_off = q_dim;
                    let stride = q_dim * 2 + 128;
                    let packed = Tensor::<Bk, 2>::from_data(
                        burn::tensor::TensorData::new(seq(nq * stride, 131 + nq), [nq, stride]),
                        &dev,
                    )
                    .cast(DType::BF16);
                    let rel_pad_k = rel_proj.padded_k();
                    let rel_pad_rows = (nq * heads).next_multiple_of(bf16gemm::MTILE);
                    let mut rel_f32 = vec![0.0f32; rel_pad_rows * rel_pad_k];
                    let rel_raw = to_vec(rel.clone());
                    for r in 0..nq * heads {
                        rel_f32[r * rel_pad_k..r * rel_pad_k + d_rel]
                            .copy_from_slice(&rel_raw[r * d_rel..(r + 1) * d_rel]);
                    }
                    let rel_bf16_bytes: Vec<u8> = rel_f32
                        .iter()
                        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                        .collect();
                    let rel_h_ref = client.create_from_slice(&rel_bf16_bytes);
                    let rel_h_q = client.create_from_slice(&rel_bf16_bytes);
                    let g_ref = to_vec(
                        attend_prepped_gated_bf16(
                            &shape,
                            q.clone().cast(DType::BF16),
                            rel_h_ref,
                            rel_pad_rows,
                            &rel_proj,
                            sinks.clone(),
                            &packed,
                            gate_off,
                            &kv_ref,
                            prior,
                            QUERY_TILE,
                        )
                        .cast(DType::F32),
                    );
                    let g_q = to_vec(
                        attend_prepped_gated_bf16(
                            &shape,
                            q.clone().cast(DType::BF16),
                            rel_h_q,
                            rel_pad_rows,
                            &rel_proj,
                            sinks.clone(),
                            &packed,
                            gate_off,
                            &kv_q,
                            prior,
                            QUERY_TILE,
                        )
                        .cast(DType::F32),
                    );
                    let mut g_err = 0.0f32;
                    let mut g_sq_err = 0.0f64;
                    let mut g_sq_ref = 0.0f64;
                    let mut g_sq_q = 0.0f64;
                    let mut g_dot = 0.0f64;
                    for (&a, &b) in g_ref.iter().zip(&g_q) {
                        assert!(b.is_finite(), "{fmt:?}/{label}/gated: non-finite {b}");
                        let d = (a - b) as f64;
                        g_err = g_err.max((a - b).abs());
                        g_sq_err += d * d;
                        g_sq_ref += (a as f64) * (a as f64);
                        g_sq_q += (b as f64) * (b as f64);
                        g_dot += (a as f64) * (b as f64);
                    }
                    let g_rel = (g_sq_err / g_sq_ref.max(1e-12)).sqrt() as f32;
                    let g_cos = (g_dot / (g_sq_ref.sqrt() * g_sq_q.sqrt()).max(1e-12)) as f32;
                    eprintln!(
                        "  parity {fmt:?}/{label}/gated: max_abs={g_err:.4e} rel_rms={g_rel:.4e} cos={g_cos:.6}"
                    );
                    assert!(
                        g_rel <= max_rel && g_cos >= min_cos,
                        "{fmt:?}/{label}: gated BF16 prefill vs dequant ref max_abs={g_err:e} rel_rms={g_rel:e} cos={g_cos:.6}"
                    );
                }
            }
        }

        // Mixed-format grouped decode (`attend_grouped_prepped`) with 3 owners: Bf16, Fp8E4m3, Nvfp4.
        let lens = [1051usize, 1052usize, 1053usize];
        let fmts = [KvFormat::Bf16, KvFormat::Fp8E4m3, KvFormat::Nvfp4];
        let mut kvs = Vec::new();
        for (i, (&len, &fmt)) in lens.iter().zip(&fmts).enumerate() {
            let mut kv = Kv::with_format(1024, fmt);
            let k = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(len * kv_dim, 200 + i), [len, kv_dim]),
                &dev,
            );
            let v = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(seq(len * kv_dim, 300 + i), [len, kv_dim]),
                &dev,
            );
            kv.append_scaled_f32(&k, &v, 22.627, 1e-6, kv_heads, hd);
            kvs.push(kv);
        }
        let n_own = kvs.len();
        let q_g = Tensor::<Bk, 3>::from_data(
            burn::tensor::TensorData::new(seq(n_own * q_dim, 401), [n_own, heads, hd]),
            &dev,
        );
        let rel_g = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(seq(n_own * heads * d_rel, 402), [n_own * heads, d_rel]),
            &dev,
        );
        let sinks_g = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(seq(n_own * heads, 403), [n_own, heads]),
            &dev,
        );
        let rel_pad_k = rel_proj.padded_k();
        let rel_pad_rows = (n_own * heads).next_multiple_of(bf16gemm::MTILE);
        let mut rel_f32 = vec![0.0f32; rel_pad_rows * rel_pad_k];
        let rel_raw = to_vec(rel_g.clone());
        for r in 0..n_own * heads {
            rel_f32[r * rel_pad_k..r * rel_pad_k + d_rel]
                .copy_from_slice(&rel_raw[r * d_rel..(r + 1) * d_rel]);
        }
        let rel_bf16_bytes: Vec<u8> = rel_f32
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        let rel_h = client.create_from_slice(&rel_bf16_bytes);
        let owners: Vec<(&Kv, usize)> = kvs.iter().zip(lens).map(|(kv, l)| (kv, l - 1)).collect();
        let grouped = to_vec(attend_grouped_prepped(
            &shape,
            q_g.clone(),
            rel_h,
            rel_pad_rows,
            &rel_proj,
            sinks_g.clone(),
            &owners,
            QUERY_TILE,
        ));
        for (i, (kv, &len)) in kvs.iter().zip(&lens).enumerate() {
            let single = to_vec(attend(
                &shape,
                q_g.clone().slice([i..i + 1, 0..heads, 0..hd]),
                rel_g.clone().slice([i * heads..(i + 1) * heads, 0..d_rel]),
                &rel_proj,
                sinks_g.clone().slice([i..i + 1, 0..heads]),
                kv,
                len - 1,
                QUERY_TILE,
            ));
            let err = single
                .iter()
                .zip(&grouped[i * q_dim..(i + 1) * q_dim])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err <= 5e-4,
                "mixed grouped owner {i} ({:?}) err={err:e}",
                fmts[i]
            );
        }
    }

    #[test]
    fn quantized_kv_fused_dyn_conv_matches_unfused_append_scaled() {
        let dev = burn::backend::cuda::CudaDevice::default();
        let client = client_of(&Tensor::<Bk, 1>::zeros([1], &dev));
        let (kvh, hd, kernel, rows) = (8usize, 128usize, 4usize, 37usize);
        let kv_dim = kvh * hd;
        let dyn_n = kvh * kernel;
        let stride = kv_dim + dyn_n;
        let seq = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 29 + seed * 17 + 5) % 193) as f32 - 96.0) * 0.025)
                .collect()
        };
        let to_vec = |t: Tensor<Bk, 2>| -> Vec<f32> {
            t.into_data().convert::<f32>().to_vec::<f32>().unwrap()
        };
        let kp = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(seq(rows * stride, 11), [rows, stride]),
            &dev,
        );
        let vp = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(seq(rows * stride, 22), [rows, stride]),
            &dev,
        );
        let k_stat = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(seq(kernel * kv_dim, 33), [kernel, kv_dim]),
            &dev,
        );
        let v_stat = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(seq(kernel * kv_dim, 44), [kernel, kv_dim]),
            &dev,
        );
        let h0_k = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(seq((kernel - 1) * kv_dim, 55), [kernel - 1, kv_dim]),
            &dev,
        );
        let h0_v = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(seq((kernel - 1) * kv_dim, 66), [kernel - 1, kv_dim]),
            &dev,
        );

        for fmt in [KvFormat::Fp8E4m3, KvFormat::Nvfp4] {
            // Unfused path: dyn_conv_step_strided + Kv::append_scaled_f32
            let mut hk_ref = h0_k.clone();
            let mut hv_ref = h0_v.clone();
            let k_f32 =
                rows::dyn_conv_step_strided(&mut hk_ref, &kp, kv_dim, &k_stat, kvh, hd, kernel)
                    .expect("k strided");
            let v_f32 =
                rows::dyn_conv_step_strided(&mut hv_ref, &vp, kv_dim, &v_stat, kvh, hd, kernel)
                    .expect("v strided");
            let mut kv_ref = Kv::with_format(1024, fmt);
            kv_ref.append_scaled_f32(&k_f32, &v_f32, 22.627, 1e-6, kvh, hd);

            // Fused path: try_reserve_single_segment_any + dyn_conv_step_into_kv_*_rows
            let mut hk_f = h0_k.clone();
            let mut hv_f = h0_v.clone();
            let mut kv_f = Kv::with_format(1024, fmt);
            match kv_f
                .try_reserve_single_segment_any(rows, kv_dim, &client, &dev)
                .expect("reserve single seg")
            {
                KvReserve::Fp8E4m3 { k, v, cap, row_off } => {
                    assert!(rows::dyn_conv_step_into_kv_fp8_rows(
                        &mut hk_f, &kp, 0, rows, kv_dim, &k_stat, &k, cap, row_off, 22.627, kvh,
                        hd, kernel, true,
                    ));
                    assert!(rows::dyn_conv_step_into_kv_fp8_rows(
                        &mut hv_f, &vp, 0, rows, kv_dim, &v_stat, &v, cap, row_off, 1e-6, kvh, hd,
                        kernel, false,
                    ));
                }
                KvReserve::Nvfp4 {
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                    v_tail_f32,
                    cap,
                    row_off,
                } => {
                    assert!(rows::dyn_conv_step_into_kv_nvfp4_rows(
                        &mut hk_f, &kp, 0, rows, kv_dim, &k_stat, &k_codes, &k_scales, cap,
                        row_off, 22.627, kvh, hd, kernel, true,
                    ));
                    assert!(rows::dyn_conv_step_into_kv_nvfp4_vt_rows(
                        &mut hv_f,
                        &vp,
                        0,
                        rows,
                        kv_dim,
                        &v_stat,
                        &v_tail_f32,
                        &v_codes,
                        &v_scales,
                        cap,
                        row_off,
                        1e-6,
                        kvh,
                        hd,
                        kernel,
                    ));
                }
                KvReserve::Bf16 { .. } => unreachable!(),
            }

            let dk = to_vec(kv_ref.keys().unwrap())
                .into_iter()
                .zip(to_vec(kv_f.keys().unwrap()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let dv = to_vec(kv_ref.values().unwrap())
                .into_iter()
                .zip(to_vec(kv_f.values().unwrap()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let dhk = to_vec(hk_ref)
                .into_iter()
                .zip(to_vec(hk_f))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let dhv = to_vec(hv_ref)
                .into_iter()
                .zip(to_vec(hv_f))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(dk, 0.0, "{fmt:?}: fused vs unfused K diff={dk:e}");
            assert_eq!(dv, 0.0, "{fmt:?}: fused vs unfused V diff={dv:e}");
            assert_eq!(dhk, 0.0, "{fmt:?}: fused vs unfused hist K diff={dhk:e}");
            assert_eq!(dhv, 0.0, "{fmt:?}: fused vs unfused hist V diff={dhv:e}");
        }
    }

    #[test]
    #[ignore = "Sky GB10 GPU benchmark for f5b06175 shared-prefix grouped decode at 786K context"]
    fn bench_grouped_shared_prefix_768k() {
        let dev = Default::default();
        let client = CudaRuntime::client(&dev);
        assert!(
            flash::device_supports_nvfp4_mma(&client),
            "requires Blackwell NVFP4 MMA"
        );
        let (heads, kv_heads, hd, d_rel, rel_extent, tile) = (24usize, 8, 128, 16, 512, KEY_TILE);
        let kv_dim = kv_heads * hd;
        let shape = AttnShape {
            heads,
            kv_heads,
            head_dim: hd,
            rel_extent,
            window: None,
        };
        let rel_bytes: Vec<u8> = super::tests::seq(d_rel * rel_extent, 100 + rel_extent)
            .into_iter()
            .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        let rel_proj = RelProj::new(&client, &rel_bytes, d_rel, rel_extent);

        let mut proto = Kv::with_format(tile, KvFormat::Nvfp4);
        let pk = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(super::tests::seq(tile * kv_dim, 7), [tile, kv_dim]),
            &dev,
        );
        let pv = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(super::tests::seq(tile * kv_dim, 19), [tile, kv_dim]),
            &dev,
        );
        proto.append(pk, pv);
        let proto_seg = proto.segs[0].as_ref();

        let shared_pages = 750usize; // 768,000 tokens
        let suffixes = [18_433usize, 14_337, 9_217, 4_097];

        let mut shared_base = Kv::with_format(tile, KvFormat::Nvfp4);
        shared_base.segs = (0..shared_pages)
            .map(|_| Arc::new(proto_seg.deep_clone()))
            .collect();
        shared_base.last = tile;

        let build_suffix = |kv: &mut Kv, suf: usize, seed: usize| {
            let full = suf / tile;
            let rem = suf % tile;
            for _ in 0..full {
                kv.segs.push(Arc::new(proto_seg.deep_clone()));
            }
            kv.last = tile;
            if rem > 0 {
                let sk = Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(super::tests::seq(rem * kv_dim, seed), [rem, kv_dim]),
                    &dev,
                );
                let sv = Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(super::tests::seq(rem * kv_dim, seed + 13), [rem, kv_dim]),
                    &dev,
                );
                kv.append(sk, sv);
            }
        };

        let mut shared_kvs = Vec::new();
        for (i, &suf) in suffixes.iter().enumerate() {
            let mut kv = shared_base.fork();
            build_suffix(&mut kv, suf, 300 + i * 29);
            shared_kvs.push(kv);
        }

        let mut unshared_kvs = Vec::new();
        for (i, &suf) in suffixes.iter().enumerate() {
            let mut kv = Kv::with_format(tile, KvFormat::Nvfp4);
            kv.segs = (0..shared_pages)
                .map(|_| Arc::new(proto_seg.deep_clone()))
                .collect();
            kv.last = tile;
            build_suffix(&mut kv, suf, 300 + i * 29);
            unshared_kvs.push(kv);
        }

        println!(
            "\n=== ATTEND_GROUPED_PREPPED SHARED-PREFIX 768K BENCH (shared_prefix={} tokens, suffixes={:?}) ===",
            shared_pages * tile,
            suffixes
        );

        let iters = 20usize;
        for &n in &[1usize, 2, 4] {
            let q_all = Tensor::<Bk, 3>::from_data(
                burn::tensor::TensorData::new(super::tests::seq(n * heads * hd, 900 + n), [n, heads, hd]),
                &dev,
            );
            let rel_pad_k = rel_proj.padded_k();
            let rel_pad_rows = (n * heads).next_multiple_of(bf16gemm::MTILE);
            let mut rel_f32 = vec![0.0f32; rel_pad_rows * rel_pad_k];
            let rel_raw = super::tests::seq(n * heads * d_rel, 910 + n);
            for r in 0..n * heads {
                rel_f32[r * rel_pad_k..r * rel_pad_k + d_rel]
                    .copy_from_slice(&rel_raw[r * d_rel..(r + 1) * d_rel]);
            }
            let rel_bf16_bytes: Vec<u8> = rel_f32
                .iter()
                .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                .collect();
            let rel_bf16_all = client.create_from_slice(&rel_bf16_bytes);
            let sinks_all = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(super::tests::seq(n * heads, 920 + n), [n, heads]),
                &dev,
            );

            let u_refs: Vec<&Kv> = unshared_kvs[..n].iter().collect();
            let s_refs: Vec<&Kv> = shared_kvs[..n].iter().collect();
            let u_owners: Vec<(&Kv, usize)> = u_refs.iter().map(|kv| (*kv, kv.end() - 1)).collect();
            let s_owners: Vec<(&Kv, usize)> = s_refs.iter().map(|kv| (*kv, kv.end() - 1)).collect();

            let u_out = super::tests::to_vec(attend_grouped_prepped(
                &shape,
                q_all.clone(),
                rel_bf16_all.clone(),
                rel_pad_rows,
                &rel_proj,
                sinks_all.clone(),
                &u_owners,
                QUERY_TILE,
            ));
            let s_out = super::tests::to_vec(attend_grouped_prepped(
                &shape,
                q_all.clone(),
                rel_bf16_all.clone(),
                rel_pad_rows,
                &rel_proj,
                sinks_all.clone(),
                &s_owners,
                QUERY_TILE,
            ));
            let delta = u_out
                .iter()
                .zip(&s_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(delta < 1e-4, "N={n}: unshared vs shared mismatch {delta:e}");

            let time_arm = |owners: &[(&Kv, usize)]| -> f64 {
                for _ in 0..4 {
                    let _ = attend_grouped_prepped(
                        &shape,
                        q_all.clone(),
                        rel_bf16_all.clone(),
                        rel_pad_rows,
                        &rel_proj,
                        sinks_all.clone(),
                        owners,
                        QUERY_TILE,
                    );
                }
                cubecl::future::block_on(client.sync()).unwrap();
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = attend_grouped_prepped(
                        &shape,
                        q_all.clone(),
                        rel_bf16_all.clone(),
                        rel_pad_rows,
                        &rel_proj,
                        sinks_all.clone(),
                        owners,
                        QUERY_TILE,
                    );
                }
                cubecl::future::block_on(client.sync()).unwrap();
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            };

            let ms_unshared = time_arm(&u_owners);
            let ms_shared = time_arm(&s_owners);
            let mib_u = Kv::unique_allocated_bytes(&u_refs) as f64 / (1024.0 * 1024.0);
            let mib_s = Kv::unique_allocated_bytes(&s_refs) as f64 / (1024.0 * 1024.0);
            println!(
                "  N={n} | Unshared: {:6.3} ms/visit ({:5.2} ms x8/seq, {:7.1} MiB/v = {:5.2} GiB x8) | Shared: {:6.3} ms/visit ({:5.2} ms x8/seq, {:7.1} MiB/v = {:5.2} GiB x8) | speedup={:.2}x | vram_saved={:.2} GiB | max_abs={:.2e}",
                ms_unshared,
                ms_unshared * 8.0 / n as f64,
                mib_u,
                mib_u * 8.0 / 1024.0,
                ms_shared,
                ms_shared * 8.0 / n as f64,
                mib_s,
                mib_s * 8.0 / 1024.0,
                ms_unshared / ms_shared,
                (mib_u - mib_s) * 8.0 / 1024.0,
                delta,
            );
        }
        println!("GROUPED_SHARED_PREFIX_768K_OK");
    }

    #[test]
    #[ignore = "Sky GB10 GPU benchmark comparing unbatched vs batched grouped short-conv and sliding KV conv"]
    fn bench_grouped_conv_speedup() {
        let dev = Default::default();
        let client = CudaRuntime::client(&dev);
        let (kv_heads, hd) = (8usize, 128usize);
        let kv_dim = kv_heads * hd;
        let hidden = 2304usize;

        let w_hid = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(super::tests::seq(hidden * 3, 200), [hidden, 3]),
            &dev,
        );
        let w_kv = Tensor::<Bk, 2>::from_data(
            burn::tensor::TensorData::new(super::tests::seq(kv_dim * 3, 201), [kv_dim, 3]),
            &dev,
        );
        let mut hists_hid: Vec<Tensor<Bk, 2>> = (0..8)
            .map(|i| {
                Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(super::tests::seq(2 * hidden, 300 + i), [2, hidden]),
                    &dev,
                )
            })
            .collect();
        let mut hists_kv: Vec<Tensor<Bk, 2>> = (0..8)
            .map(|i| {
                Tensor::<Bk, 2>::from_data(
                    burn::tensor::TensorData::new(super::tests::seq(2 * kv_dim, 400 + i), [2, kv_dim]),
                    &dev,
                )
            })
            .collect();
        let kv_segs: Vec<Handle> = (0..8)
            .map(|_| client.empty(KEY_TILE * kv_dim * 2))
            .collect();

        println!("\n=== DECODE_GROUPED CONV BATCHED VS UNBATCHED (96 static convs, 80 kv-conv-bf16) ===");
        let iters = 20usize;
        for &n in &[1usize, 2, 4, 8] {
            // 1. Static conv (x96): unbatched vs batched
            let x_hid = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(super::tests::seq(n * hidden, 950 + n), [n, hidden]),
                &dev,
            );
            let out_hid = client.empty(n * hidden * 4);
            for _ in 0..4 {
                let mut refs: Vec<&mut Tensor<Bk, 2>> = hists_hid[..n].iter_mut().collect();
                assert!(rows::conv_step_grouped_into(&mut refs, &x_hid, &w_hid, 1.0, None, &out_hid));
            }
            cubecl::future::block_on(client.sync()).unwrap();
            let t1 = Instant::now();
            for _ in 0..iters {
                for _ in 0..96 {
                    let mut refs: Vec<&mut Tensor<Bk, 2>> = hists_hid[..n].iter_mut().collect();
                    assert!(rows::conv_step_grouped_into(&mut refs, &x_hid, &w_hid, 1.0, None, &out_hid));
                }
            }
            cubecl::future::block_on(client.sync()).unwrap();
            let ms_conv_batched = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t1u = Instant::now();
            for _ in 0..iters {
                for _ in 0..96 {
                    for i in 0..n {
                        assert!(rows::conv_step_strided_into(&mut hists_hid[i], &x_hid, i, 1, 0, hidden, &w_hid, 1.0, None, 0, &out_hid, n, i));
                    }
                }
            }
            cubecl::future::block_on(client.sync()).unwrap();
            let ms_conv_unbatched = t1u.elapsed().as_secs_f64() * 1e3 / iters as f64;

            // 2. KV conv BF16 (x80): unbatched vs batched
            let x_kv = Tensor::<Bk, 2>::from_data(
                burn::tensor::TensorData::new(super::tests::seq(n * kv_dim, 970 + n), [n, kv_dim]),
                &dev,
            );
            let kv_targets: Vec<(&Handle, usize, usize)> = kv_segs[..n].iter().map(|h| (h, KEY_TILE, 512usize)).collect();
            for _ in 0..4 {
                let mut refs: Vec<&mut Tensor<Bk, 2>> = hists_kv[..n].iter_mut().collect();
                assert!(rows::conv_step_into_kv_bf16_grouped(&mut refs, &x_kv, 0, &w_kv, &kv_targets, 1.0, 22.627, kv_heads, hd, true));
            }
            cubecl::future::block_on(client.sync()).unwrap();
            let t2 = Instant::now();
            for _ in 0..iters {
                for _ in 0..80 {
                    let mut refs: Vec<&mut Tensor<Bk, 2>> = hists_kv[..n].iter_mut().collect();
                    assert!(rows::conv_step_into_kv_bf16_grouped(&mut refs, &x_kv, 0, &w_kv, &kv_targets, 1.0, 22.627, kv_heads, hd, true));
                }
            }
            cubecl::future::block_on(client.sync()).unwrap();
            let ms_kv_batched = t2.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t2u = Instant::now();
            for _ in 0..iters {
                for _ in 0..80 {
                    for i in 0..n {
                        assert!(rows::conv_step_into_kv_bf16_rows(&mut hists_kv[i], &x_kv, i, 1, 0, &w_kv, &kv_segs[i], KEY_TILE, 512, 1.0, 22.627, kv_heads, hd, true));
                    }
                }
            }
            cubecl::future::block_on(client.sync()).unwrap();
            let ms_kv_unbatched = t2u.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let tot_u = ms_conv_unbatched + ms_kv_unbatched;
            let tot_b = ms_conv_batched + ms_kv_batched;
            println!(
                "  N={n} | conv(x96): {:5.2} -> {:5.2} ms ({:.2}x) | kv_bf16(x80): {:5.2} -> {:5.2} ms ({:.2}x) | TOTAL: {:5.2} -> {:5.2} ms/tok ({:.2}x, {:4.2} ms/tok/seq)",
                ms_conv_unbatched,
                ms_conv_batched,
                ms_conv_unbatched / ms_conv_batched,
                ms_kv_unbatched,
                ms_kv_batched,
                ms_kv_unbatched / ms_kv_batched,
                tot_u,
                tot_b,
                tot_u / tot_b,
                tot_b / n as f64,
            );
        }
        println!("GROUPED_CONV_SPEEDUP_OK");
    }
}
