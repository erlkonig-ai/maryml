//! `fp4quant` — dynamic **NVFP4 activation quantization** as a CubeCL kernel.
//!
//! The weight side of Inkling arrives already quantized and only has to be
//! *decoded* ([`super::nvfp4`]). The activation side does not: `hf_quant_config`
//! asks for `"*input_quantizer": { num_bits: [2,1], block_sizes: {-1: 16,
//! type: "dynamic", scale_bits: [4,3]}, algorithm: "max" }`, i.e. the
//! activations must be quantized **at run time, per forward pass**, into the
//! same NVFP4 shape the weights are already in. That is this module.
//!
//! ## The recipe (one 16-element block along the contiguous axis)
//!
//! ```text
//! amax   = max |x_i|                      over the 16 elements
//! scale  = amax / 6.0                     6.0 = largest E2M1 magnitude
//! byte   = E4M3(scale)                    round-to-nearest-even
//! s      = decode(byte)                   the value actually stored
//! code_i = argmin_c |E2M1[c] - x_i / s|   round-to-nearest
//! ```
//!
//! There is **no second (`scale2`) level** here. The weights have one because
//! they are quantized offline against a whole tensor; a dynamic per-block
//! activation quantizer has only the block, so `scale` must land in E4M3's own
//! range (`2^-9 .. 448`) unaided. `scale` is clamped to 448 before the cast so
//! that overflow behaviour is this kernel's decision and not the conversion
//! instruction's — CubeCL emits `__nv_cvt_float_to_fp8(..., __NV_NOSAT, ...)`,
//! which would otherwise turn an overflowing scale into the E4M3 NaN pattern.
//!
//! ## Tie-breaking, stated rather than left to chance
//!
//! * **The E4M3 scale** rounds to nearest, ties to **even** significand — that
//!   is what `__nv_cvt_float_to_fp8` does, and `fp4quant_gate` reproduces it on
//!   the host by bracketing the 127 non-negative E4M3 patterns.
//! * **The E2M1 code** is chosen by the GB10's own
//!   `cvt.rn.satfinite.e2m1x2.f32`, which rounds to nearest with ties to the
//!   **even code**. That is not the same rule the seven-comparison `>=` ladder
//!   this kernel used to run applied — that one sent an exact tie *away from
//!   zero* — and the two part on four of the seven midpoints (`0.25 -> 0` vs
//!   `1`, `1.25 -> 2` vs `3`, `2.5 -> 4` vs `5`, `5.0 -> 6` vs `7`; on `0.75`,
//!   `1.75` and `3.5` rounding up already *is* the even code). Ties-to-even is
//!   what the hardware, `cuda_fp4.hpp`, and every NVFP4 producer built on them
//!   do, so it is the rule to be identical to. An exact midpoint requires the
//!   quotient `x/s` to land on a dyadic value with ≤3 significant bits, which
//!   is measure-zero for activation-shaped input: over 1,048,576 real elements
//!   zero codes differ between the two rules. On input drawn from a coarse
//!   dyadic grid 2.2% differ, every one by exactly one E2M1 step.
//! * The instruction also **saturates**: `|x/s| > 6` clamps to `±6.0` rather
//!   than overflowing, and NaN saturates to `±6.0` instead of failing every
//!   comparison and falling out as zero.
//! * A negative input that rounds to magnitude zero keeps its sign and becomes
//!   code `0x8` (`-0.0`), not code `0x0` — including a `-0.0` input, which the
//!   old ladder mapped to `0x0` because `-0.0 < 0.0` is false. Both codes
//!   decode to the same number.
//! * An all-zero block emits a zero scale byte and a zero reciprocal, so every
//!   element becomes `±0.0` and its code is `0x0`/`0x8` — no per-element `s > 0`
//!   guard, and no reliance on `0/0` producing a NaN.
//!
//! ## Output layout
//!
//! `codes` is `[rows, k/8]` `u32`: word `w` holds elements `8w..8w+7`, element
//! `i` at bits `4*(i%8)` — lowest index in the **low** nibble, the ordering
//! [`super::nvfp4`] settled against `compressed_tensors`. On a little-endian
//! host that is byte-identical to the checkpoint's packed `e2m1x2` rows, so the
//! same buffer can be bound straight into the NVFP4 tensor-core MMA (see
//! `nvfp4_mma_probe`) without a repack. `scales` is `[rows, k/16]` `e4m3`, one
//! byte per block, in the same row-major order.
//!
//! ## What the GB10 rewrite cost, measured
//!
//! Framing rule: **static** SASS instruction counts for one thread = one
//! 16-element NVFP4 block, `NOP`/`BRA` excluded. The source is the CUDA CubeCL
//! itself generated for `quantize_nvfp4_kernel` (captured by running
//! `minifloat_caps_probe` under `CUBECL_DEBUG_LOG`), assembled with CUDA 13.0
//! V13.0.88 `nvcc --gpu-architecture=sm_121a -lineinfo -cubin`. *Static*, not
//! wall time — nothing here was timed, and the box was shared. "body" is the
//! straight-line kernel through its last `EXIT`; "helper" is the out-of-line
//! correctly-rounded-division routine `ptxas` plants behind an `FCHK`, which
//! costs I-cache but is not executed on the normal path. The two must not be
//! added and quoted as one number.
//!
//! | lane | | body | helper | loads per block |
//! | ---- | -------- | ---: | ---: | --------------- |
//! | f32  | before   |  660 |   87 | 16 × `LDG.E`     |
//! | f32  | **after**|**170**| 132 | 2 × `LDG.E.256`  |
//! | BF16 | before   |  741 |   87 | 16 × `LDG.E.U16` |
//! | BF16 | **after**|**195**| 133 | 2 × `LDG.E.128`  |
//!
//! Three levers, all of them landing in the default path because each is either
//! free or measured bit-identical: the hardware `F2FP` conversion in place of
//! the ladder (−130 `FSETP`, −110 `SEL`), one hoisted reciprocal in place of
//! sixteen correctly-rounded divides (−16 `FCHK`/`CALL` pairs, −11 `MUFU`), and
//! an eight-wide line in place of scalar loads. The helper column grows because
//! `amax / 6` and `1.0 / s` are two differently-shaped divides where the old
//! kernel's seventeen were all the same shape and shared one routine.
//!
//! Behind the `q4` feature, which is what pulls the `cubecl` dependency in
//! (`cuda-backend` enables it). Gated by `fp4quant_gate`.

use cubecl::client::ComputeClient;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::{e2m1x2, e4m3};

/// Logical elements covered by one E4M3 block scale (NVFP4's `group_size`).
pub const GROUP: usize = 16;
/// Largest representable E2M1 magnitude — the divisor in `scale = amax / 6`.
pub const FP4_MAX: f32 = 6.0;
/// Largest finite E4M3 magnitude; `scale` is clamped here before the cast.
pub const E4M3_MAX: f32 = 448.0;
/// Elements per packed `u32` word (eight nibbles).
pub const CODES_PER_WORD: usize = 8;

/// Elements per vectorized activation load, and the width of one output word.
///
/// Eight is not a compromise between the two element types — it is the widest
/// load each one has: for f32 the eight elements are 32 B and `ptxas` issues one
/// `LDG.E.256`, for BF16 they are 16 B and it issues one `LDG.E.128`. A block is
/// two loads either way, where sixteen scalar `LDG.E` used to be four times that
/// on the f32 lane and eight times on the BF16 one. The block base is 64 B (f32)
/// or 32 B (BF16) aligned, so every one of them is naturally aligned.
///
/// Eight is also exactly one output `u32`, which is why nothing has to be
/// shifted or or-ed together afterwards: eight scaled f32 cast straight to a
/// four-byte `Vector<e2m1x2, 4>` *is* the word.
pub const LINE: usize = 8;

/// One thread per 16-element block, this many threads per cube.
const CUBE_SIZE: u32 = 256;

/// One thread per 16-element block: reduce `amax`, emit the E4M3 scale byte and
/// the block's two packed `u32` code words.
///
/// A block is exactly two output words, so no two threads ever touch the same
/// word — the pack needs no atomics and no shared memory.
///
/// ## The encode is the hardware's, not a comparison ladder
///
/// `Vector::<e2m1x2, 4>::cast_from` of eight f32 lowers, through CubeCL's
/// `__nv_cvt_float2_to_fp4x2`, to four `cvt.rn.satfinite.e2m1x2.f32` — SASS
/// `F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C`, two f32 in and one byte holding
/// two E2M1 codes out. Eight of them cover the block's sixteen elements, in
/// place of the 130 `FSETP` + 110 `SEL` the seven-midpoint ladder cost. The
/// header's inline-PTX path is gated on `__CUDA_ARCH_FAMILY_SPECIFIC__`, which
/// only `sm_121a` defines; CubeCL passes `--gpu-architecture=sm_{arch}a` for
/// every arch ≥ 90, so this lane gets it. On plain `sm_121` the same header
/// silently *emulates* the conversion at ~88 SASS instructions, i.e. the `a`
/// suffix is the difference between a 3× win and a loss.
///
/// The pair packing is little-endian — the first f32 of a pair lands in the LOW
/// nibble — which is exactly the order [`super::nvfp4`] settled against
/// `compressed_tensors`, so the four bytes reinterpret straight to the `u32`.
///
/// ## Why the block is *one* divide and sixteen multiplies
///
/// The obvious spelling, `x_i / s` per element, is what this kernel used to be,
/// and it was the single most expensive thing in it: CUDA's `/` is correctly
/// rounded, so `ptxas` plants an `FCHK` + `CALL` slow-path pair *per element* —
/// seventeen of them counting `amax / 6` — plus eighteen `MUFU`. Hoisting one
/// reciprocal deletes all sixteen element divides in favour of sixteen `FMUL`.
///
/// `amax / 6.0` **stays a real divide**. It runs once per block rather than once
/// per element, so it is a sixteenth of the cost, and it is the one rounding the
/// whole block hangs on: the E4M3 scale byte is a bit-checked output, and
/// `amax * (1/6)` rounds twice and can land on the other side of an E4M3
/// midpoint. Exactness is cheap here and expensive per element, so it is bought
/// where it is cheap. (Measured, `sm_121a`: spending it costs 93 static SASS
/// instructions, all but ~12 of them in a never-executed out-of-line helper.)
///
/// The per-element reciprocal is not free of that concern either — `x * fl(1/s)`
/// rounds twice where `x / s` rounds once, so a quotient within ~1e-7 relative
/// of an E2M1 midpoint can fall the other way. `fp4quant_gate` counts those
/// near-boundary elements explicitly and checks every code bitwise against an
/// f64 host reference, so the claim is measured on real Inkling data rather than
/// assumed.
///
/// ## The block amax has no hardware assist on this chip, and does not need one
///
/// Probed against `ptxas` 13.0.88 rather than the ISA docs, which disagree with
/// it here: `redux.sync.max.f32` is a *die-family* gap, not a suffix gap — it
/// assembles to `CREDUX.MAX.F32` on `sm_100a`/`sm_103a` and is rejected
/// identically on `sm_120a`, `sm_121`, `sm_121a` and `sm_121f`. Nor is there an
/// f16 door around it: `redux` is 32-bit-integer-only on every architecture, and
/// while `red.global.max.noftz.v2.bf16` and
/// `cp.reduce.async.bulk…max.bf16` *do* exist where their f32 forms are
/// rejected, both are element-wise memory reductions, not horizontal ones. Every
/// reduction unit on GB10 is cross-*lane* (`REDUX`, `SHFL`, `ATOM`, `UBLKRED`);
/// none of them reduces a thread's own registers.
///
/// That is not a limitation to work around — it is why this layout is cheap. A
/// `redux` is one instruction for 32 elements; one `FMNMX` here is one
/// instruction for 32 independent *blocks*. Re-laying the kernel out as sixteen
/// threads per block to reach `redux` costs ~10× more warp-instruction slots per
/// block and drops the loads from `LDG.E.256` to `LDG.E.32`.
///
/// So the amax is software, written to cost as little as software can: `FMNMX`
/// takes an `|src|` operand modifier, so `max(|a|, |b|)` is one instruction and
/// the `abs` is free — where the old `if v < 0 { a = -v }` / `if a > amax` pair
/// spent an `FSETP` and a `SEL` each. Sixteen elements, fifteen `FMNMX`, as a
/// tree rather than a chain so the dependency depth is 4 instead of 16.
#[cube(launch_unchecked)]
fn quantize_nvfp4_kernel<E: Scalar + Cast>(
    x: &Array<Vector<E, Const<8>>>,
    codes: &mut Array<u32>,
    scales: &mut Array<e4m3>,
    blocks: usize,
) {
    let blk = ABSOLUTE_POS;
    if blk < blocks {
        let base = blk * 2;

        let l0 = Vector::<f32, Const<8>>::cast_from(x[base]);
        let l1 = Vector::<f32, Const<8>>::cast_from(x[base + 1]);

        let hi = max(l0.abs(), l1.abs());
        let a01 = max(max(hi[0], hi[1]), max(hi[2], hi[3]));
        let a23 = max(max(hi[4], hi[5]), max(hi[6], hi[7]));
        let amax = max(a01, a23);

        let sf = min(amax / 6.0, f32::new(448.0f32));
        let se = e4m3::cast_from(sf);
        // Round-trip through the stored byte: the codes must be chosen against
        // the scale the consumer will actually read back, not the f32 that was
        // rounded to produce it.
        let s = f32::cast_from(se);
        scales[blk] = se;

        // An all-zero block stores a zero scale byte; `r = 0` then sends every
        // element to `±0.0`, which is code `0x0`/`0x8` — the same number either
        // way — with no per-element guard and no `0/0`.
        let mut r = f32::new(0.0f32);
        if s > 0.0 {
            r = 1.0 / s;
        }
        let rv = Vector::<f32, Const<8>>::new(r);

        codes[blk * 2] = u32::reinterpret(Vector::<e2m1x2, Const<4>>::cast_from(l0 * rv));
        codes[blk * 2 + 1] = u32::reinterpret(Vector::<e2m1x2, Const<4>>::cast_from(l1 * rv));
    }
}

/// Quantize `x` (`[rows, k]`, f32, row-major, contiguous) to NVFP4 on device.
///
/// Returns `(codes, scales)`: `codes` is `[rows, k/8]` `u32` (element `i` of
/// word `w` at bits `4*(i%8)`, low nibble = lowest index), `scales` is
/// `[rows, k/16]` [`e4m3`] bytes. Both buffers are freshly allocated.
///
/// `k` must be a positive multiple of 64 (every Inkling activation width is);
/// `rows` is unconstrained. Blocks never straddle a row because `k % 16 == 0`
/// follows from `k % 64 == 0`.
pub fn quantize_nvfp4<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    rows: usize,
    k: usize,
) -> (Handle, Handle) {
    quantize_nvfp4_as::<f32, R>(client, x, rows, k)
}

/// The same, reading a BF16 activation.
///
/// The quantizer's own arithmetic does not move: every element is widened to
/// f32 on the way in and the block amax, the E4M3 scale and the seven midpoint
/// comparisons are the f32 ones they were. What changes is the buffer the
/// producer had to write, and on a prefill that is the whole point -- the
/// stacked `[k * n, hidden]` activation this reads is the largest thing a
/// routed-expert layer holds.
///
/// It costs nothing in accuracy that the lane was not already paying: the
/// destination is FOUR BITS with one E4M3 scale per sixteen elements, so the
/// question is whether BF16's eight mantissa bits can miss an E2M1 code the f32
/// would have hit, and the codes are seven comparisons against midpoints two
/// orders of magnitude coarser than that.
pub fn quantize_nvfp4_bf16<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    rows: usize,
    k: usize,
) -> (Handle, Handle) {
    quantize_nvfp4_as::<half::bf16, R>(client, x, rows, k)
}

/// [`quantize_nvfp4`] at a named input element type.
fn quantize_nvfp4_as<E: Scalar + Cast, R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    rows: usize,
    k: usize,
) -> (Handle, Handle) {
    assert!(
        k > 0 && k % 64 == 0 && rows > 0,
        "NVFP4 needs rows > 0 and k a positive multiple of 64"
    );
    let n = rows * k;
    let codes = client.empty(n / CODES_PER_WORD * core::mem::size_of::<u32>());
    let scales = client.empty(n / GROUP);
    quantize_nvfp4_into::<E, R>(client, x, rows, k, &codes, &scales);
    (codes, scales)
}

/// [`quantize_nvfp4_bf16`] into caller-owned destinations: `rows` rows of
/// codes and scales written at the START of `codes` and `scales`, which may be
/// offset views ([`Handle::offset_start`]) into longer buffers. An appending
/// cache uses it to write new rows behind the ones it already holds, which it
/// never rewrites: the rows are independent, so the bytes are the ones
/// [`quantize_nvfp4_bf16`] would return for the same input. The views must
/// hold at least `rows * k / 8` `u32` and `rows * k / 16` bytes.
pub fn quantize_nvfp4_bf16_into<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    rows: usize,
    k: usize,
    codes: &Handle,
    scales: &Handle,
) {
    quantize_nvfp4_into::<half::bf16, R>(client, x, rows, k, codes, scales)
}

fn quantize_nvfp4_into<E: Scalar + Cast, R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    rows: usize,
    k: usize,
    codes: &Handle,
    scales: &Handle,
) {
    assert!(
        k > 0 && k % 64 == 0,
        "k must be a positive multiple of 64, got {k}"
    );
    assert!(rows > 0, "rows must be non-zero");

    let n = rows * k;
    let blocks = n / GROUP;
    let words = n / CODES_PER_WORD;
    assert!(
        codes.size_in_used() >= (words * core::mem::size_of::<u32>()) as u64
            && scales.size_in_used() >= blocks as u64,
        "NVFP4 destinations shorter than {rows} rows of {k}"
    );

    let cubes = blocks.div_ceil(CUBE_SIZE as usize) as u32;
    unsafe {
        quantize_nvfp4_kernel::launch_unchecked::<E, R>(
            client,
            CubeCount::new_1d(cubes),
            CubeDim::new_1d(CUBE_SIZE),
            // Length in LINES, not elements: `k % 64 == 0` makes `n % 4 == 0`.
            ArrayArg::from_raw_parts(x.clone(), n / LINE),
            ArrayArg::from_raw_parts(codes.clone(), words),
            ArrayArg::from_raw_parts(scales.clone(), blocks),
            blocks,
        );
    }
}

/// Largest E4M3 value Four Over Six lets the per-token outer scale target:
/// `256 * 6 / 4 = 384` is still an E4M3, so a block holding its row's largest
/// value can still take the scale-to-4 candidate (arXiv 2512.02010, §3.1).
pub(crate) const FOUR_OVER_SIX_E4M3_MAX: f32 = 256.0;

/// Threads per cube of [`quantize_nvfp4_46_kernel`]: one per 16-element block
/// of a row, so a row of up to `16 * 256` elements is one cube.
const ROW_CUBE: u32 = 256;

/// The summed absolute error of a block's two code words, dequantized at
/// `a` (block scale times outer scale), against the input.
#[cube]
fn four_over_six_error(
    l0: Vector<f32, Const<8>>,
    l1: Vector<f32, Const<8>>,
    w0: u32,
    w1: u32,
    a: f32,
) -> f32 {
    let mut err = f32::new(0.0f32);
    #[unroll]
    for i in 0..8usize {
        err += Abs::abs(e2m1_value((w0 >> (4 * i) as u32) & 15) * a - l0[i]);
        err += Abs::abs(e2m1_value((w1 >> (4 * i) as u32) & 15) * a - l1[i]);
    }
    err
}

/// Largest finite IEEE-754 f32 (`f32::MAX`, `0x7f7fffff`).
const F32_MAX: f32 = f32::MAX;

/// `1 / a` when `a > 0.0` and `1 / a` is finite (`<= f32::MAX`), or `0.0`
/// otherwise.
///
/// For subnormal positive scales below `1 / f32::MAX` (e.g. Four Over Six on
/// smallest normal BF16 `2^-126`), `1.0 / a` overflows to `+Inf`, which turns
/// `0.0 * r` into `NaN` — and on GB10 (`sm_121a`) `F2FP.SATFINITE.E2M1(NaN)`
/// saturates to `+6.0` (`0x7`). Returning `0.0` ensures no caller ever sees
/// `+Inf`.
#[cube]
pub(crate) fn recip_or_zero(a: f32) -> f32 {
    let mut r = f32::new(0.0f32);
    if a > 0.0f32 {
        let inv = 1.0f32 / a;
        if inv <= F32_MAX {
            r = inv;
        }
    }
    r
}

/// Divide a length-8 `f32` vector by positive scale `a` (`0.0` when `a <= 0.0`),
/// using the precomputed finite reciprocal `r = recip_or_zero(a)` on the fast
/// path and falling back to direct `x / a` when `a` is subnormal enough that
/// `1 / a` overflowed to `+Inf` (`r == 0.0`).
#[cube]
pub(crate) fn div_scale_vec8(x: Vector<f32, Const<8>>, a: f32, r: f32) -> Vector<f32, Const<8>> {
    let mut out = Vector::<f32, Const<8>>::new(0.0f32);
    if a > 0.0f32 {
        if r > 0.0f32 {
            out = x * Vector::<f32, Const<8>>::new(r);
        } else {
            out = x / Vector::<f32, Const<8>>::new(a);
        }
    }
    out
}

/// NVFP4 with a per-row (per-token) f32 outer scale and Four Over Six block
/// scales, the activation quantisation Inkling 2 Mini's `hf_quant_config.json`
/// declares for its NVFP4 experts: `{amax_type: per_token, block_size: 16,
/// format: nvfp4_e2m1, rounding: nearest, scale_dtype: float8_e4m3fn,
/// scale_selection_rule: fouroversix_mae}`.
///
/// One cube per row, one unit per 16-element block:
///
/// ```text
/// alpha   = amax(row) / (6 * 256)                   f32, per row
/// D_M     = E4M3(amax(block) / (alpha * M))         M = 6 and M = 4
/// codes_M = E2M1_rn(x / (alpha * D_M))
/// E_M     = sum |E2M1(codes_M) * D_M * alpha - x|   (16 times the mean absolute error)
/// keep M = 4 if E_4 < E_6, else M = 6              a tie keeps 6 (the paper's rule)
/// ```
///
/// A value is `E2M1 * D * alpha`; the GEMM applies `D` through the block-scaled
/// MMA and the caller applies `alpha` to the output row. A zero row has
/// `alpha = 0`, zero scales and zero codes. Codes and scales are laid out as
/// [`quantize_nvfp4_kernel`] lays them out.
#[cube(launch_unchecked)]
fn quantize_nvfp4_46_kernel<E: Scalar + Cast>(
    x: &Array<Vector<E, Const<8>>>,
    codes: &mut Array<u32>,
    scales: &mut Array<e4m3>,
    alpha_out: &mut Array<f32>,
    #[comptime] bpr: usize,
) {
    let row = CUBE_POS_X as usize;
    let b = UNIT_POS_X as usize;
    let mut red = SharedMemory::<f32>::new(comptime!(ROW_CUBE as usize));

    let blk = row * bpr + b;
    let mut l0 = Vector::<f32, Const<8>>::new(0.0f32);
    let mut l1 = Vector::<f32, Const<8>>::new(0.0f32);
    let mut amax = f32::new(0.0f32);
    if b < bpr {
        l0 = Vector::<f32, Const<8>>::cast_from(x[blk * 2]);
        l1 = Vector::<f32, Const<8>>::cast_from(x[blk * 2 + 1]);
        let hi = max(l0.abs(), l1.abs());
        let a01 = max(max(hi[0], hi[1]), max(hi[2], hi[3]));
        let a23 = max(max(hi[4], hi[5]), max(hi[6], hi[7]));
        amax = max(a01, a23);
    }
    red[b] = amax;
    sync_cube();
    let mut stride = CUBE_DIM_X / 2u32;
    while stride > 0u32 {
        if (b as u32) < stride {
            red[b] = max(red[b], red[b + stride as usize]);
        }
        sync_cube();
        stride /= 2u32;
    }
    let alpha = red[0] / (6.0f32 * FOUR_OVER_SIX_E4M3_MAX);

    if b < bpr {
        if b == 0 {
            alpha_out[row] = alpha;
        }
        let mut se = e4m3::cast_from(0.0f32);
        let mut w0 = 0u32;
        let mut w1 = 0u32;
        if alpha > 0.0 && amax > 0.0 {
            // block max onto 6, the standard NVFP4 candidate
            let s6 = e4m3::cast_from(amax / (alpha * 6.0f32));
            let a6 = f32::cast_from(s6) * alpha;
            let r6 = recip_or_zero(a6);
            let w06 = u32::reinterpret(Vector::<e2m1x2, Const<4>>::cast_from(div_scale_vec8(
                l0, a6, r6,
            )));
            let w16 = u32::reinterpret(Vector::<e2m1x2, Const<4>>::cast_from(div_scale_vec8(
                l1, a6, r6,
            )));
            let e6 = four_over_six_error(l0, l1, w06, w16, a6);
            // block max onto 4
            let s4 = e4m3::cast_from(amax / (alpha * 4.0f32));
            let a4 = f32::cast_from(s4) * alpha;
            let r4 = recip_or_zero(a4);
            let w04 = u32::reinterpret(Vector::<e2m1x2, Const<4>>::cast_from(div_scale_vec8(
                l0, a4, r4,
            )));
            let w14 = u32::reinterpret(Vector::<e2m1x2, Const<4>>::cast_from(div_scale_vec8(
                l1, a4, r4,
            )));
            let e4 = four_over_six_error(l0, l1, w04, w14, a4);
            se = s6;
            w0 = w06;
            w1 = w16;
            if e4 < e6 {
                se = s4;
                w0 = w04;
                w1 = w14;
            }
        }
        scales[blk] = se;
        codes[blk * 2] = w0;
        codes[blk * 2 + 1] = w1;
    }
}

/// [`quantize_nvfp4_46_kernel`] over `rows` rows of `k` BF16 values: `(codes
/// [rows, k/8] u32, scales [rows, k/16] e4m3, alpha [rows] f32)`. Every row is
/// read, so every row of `x` must have been written.
pub(crate) fn quantize_nvfp4_46_bf16<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    rows: usize,
    k: usize,
) -> (Handle, Handle, Handle) {
    let bpr = k / GROUP;
    assert!(
        k > 0 && k % 64 == 0 && rows > 0,
        "4/6 NVFP4 needs rows > 0 and k a positive multiple of 64"
    );
    assert!(
        bpr <= ROW_CUBE as usize,
        "a row of {k} is more blocks than one cube of {ROW_CUBE}"
    );
    let n = bf16_extent(x, rows, k);
    let cubes = u32::try_from(rows).expect("4/6 NVFP4: more rows than a u32 counts");
    let codes = client.empty(n / CODES_PER_WORD * core::mem::size_of::<u32>());
    let scales = client.empty(n / GROUP);
    let alpha = client.empty(rows * core::mem::size_of::<f32>());
    unsafe {
        quantize_nvfp4_46_kernel::launch_unchecked::<half::bf16, R>(
            client,
            CubeCount::new_1d(cubes),
            CubeDim::new_1d(ROW_CUBE),
            ArrayArg::from_raw_parts(x.clone(), n / LINE),
            ArrayArg::from_raw_parts(codes.clone(), n / CODES_PER_WORD),
            ArrayArg::from_raw_parts(scales.clone(), n / GROUP),
            ArrayArg::from_raw_parts(alpha.clone(), rows),
            bpr,
        );
    }
    (codes, scales, alpha)
}

/// Fused grouped gather + Four Over Six NVFP4 activation quantiser.
///
/// Skips unowned tiles (`tile_slot[row / 16] == 0xFFFF_FFFF`) immediately and
/// writes exact zeros for padding rows (`row_src[row] < 0`) inside owned tiles
/// without reading `x` or synchronizing. Active rows use warp-level `plane_max`
/// plus one shared-memory barrier across warps instead of an 8-barrier tree.
/// When `gathered` is true, reads `x[row_src[row], :]` (rounding through BF16
/// when `round_bf16` is true, matching `gather_grouped_bf16` + `quantize_nvfp4_46_bf16`
/// bit for bit); when false, reads `x[row, :]` directly.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn quantize_nvfp4_46_grouped_kernel<I: Scalar + Cast>(
    x: &Array<Vector<I, Const<8>>>,
    tile_slot: &Array<u32>,
    row_src: &Array<i32>,
    codes: &mut Array<u32>,
    scales: &mut Array<e4m3>,
    alpha_out: &mut Array<f32>,
    #[comptime] bpr: usize,
    #[comptime] n_warps: usize,
    #[comptime] gathered: bool,
    #[comptime] round_bf16: bool,
) {
    let row = CUBE_POS_X as usize;
    if tile_slot[row / 16usize] == 0xFFFF_FFFFu32 {
        terminate!();
    }
    let b = UNIT_POS_X as usize;
    let t = row_src[row];
    if t < 0i32 {
        if b == 0usize {
            alpha_out[row] = 0.0f32;
        }
        if b < bpr {
            let blk = row * bpr + b;
            scales[blk] = e4m3::cast_from(0.0f32);
            codes[blk * 2usize] = 0u32;
            codes[blk * 2usize + 1usize] = 0u32;
        }
        terminate!();
    }

    let src_row = if comptime!(gathered) {
        u32::cast_from(t) as usize
    } else {
        row
    };
    let mut l0 = Vector::<f32, Const<8>>::new(0.0f32);
    let mut l1 = Vector::<f32, Const<8>>::new(0.0f32);
    let mut amax = f32::new(0.0f32);
    if b < bpr {
        let sblk = src_row * bpr + b;
        if comptime!(round_bf16) {
            let b0 = Vector::<half::bf16, Const<8>>::cast_from(x[sblk * 2usize]);
            let b1 = Vector::<half::bf16, Const<8>>::cast_from(x[sblk * 2usize + 1usize]);
            l0 = Vector::<f32, Const<8>>::cast_from(b0);
            l1 = Vector::<f32, Const<8>>::cast_from(b1);
        } else {
            l0 = Vector::<f32, Const<8>>::cast_from(x[sblk * 2usize]);
            l1 = Vector::<f32, Const<8>>::cast_from(x[sblk * 2usize + 1usize]);
        }
        let hi = max(l0.abs(), l1.abs());
        let a01 = max(max(hi[0], hi[1]), max(hi[2], hi[3]));
        let a23 = max(max(hi[4], hi[5]), max(hi[6], hi[7]));
        amax = max(a01, a23);
    }

    let wmax = plane_max(amax);
    let mut row_amax = wmax;
    if comptime!(n_warps > 1usize) {
        let mut red = SharedMemory::<f32>::new(comptime!(n_warps));
        if UNIT_POS_PLANE == 0u32 {
            red[PLANE_POS as usize] = wmax;
        }
        sync_cube();
        row_amax = red[0];
        #[unroll]
        for w in 1..n_warps {
            row_amax = max(row_amax, red[w]);
        }
    }
    let alpha = row_amax / (6.0f32 * FOUR_OVER_SIX_E4M3_MAX);

    if b < bpr {
        if b == 0usize {
            alpha_out[row] = alpha;
        }
        let mut se = e4m3::cast_from(0.0f32);
        let mut w0 = 0u32;
        let mut w1 = 0u32;
        if alpha > 0.0f32 && amax > 0.0f32 {
            let s6 = e4m3::cast_from(amax / (alpha * 6.0f32));
            let a6 = f32::cast_from(s6) * alpha;
            let r6 = recip_or_zero(a6);
            let w06 = u32::reinterpret(Vector::<e2m1x2, Const<4>>::cast_from(div_scale_vec8(
                l0, a6, r6,
            )));
            let w16 = u32::reinterpret(Vector::<e2m1x2, Const<4>>::cast_from(div_scale_vec8(
                l1, a6, r6,
            )));
            let e6 = four_over_six_error(l0, l1, w06, w16, a6);

            let s4 = e4m3::cast_from(amax / (alpha * 4.0f32));
            let a4 = f32::cast_from(s4) * alpha;
            let r4 = recip_or_zero(a4);
            let w04 = u32::reinterpret(Vector::<e2m1x2, Const<4>>::cast_from(div_scale_vec8(
                l0, a4, r4,
            )));
            let w14 = u32::reinterpret(Vector::<e2m1x2, Const<4>>::cast_from(div_scale_vec8(
                l1, a4, r4,
            )));
            let e4 = four_over_six_error(l0, l1, w04, w14, a4);

            se = s6;
            w0 = w06;
            w1 = w16;
            if e4 < e6 {
                se = s4;
                w0 = w04;
                w1 = w14;
            }
        }
        let blk = row * bpr + b;
        scales[blk] = se;
        codes[blk * 2usize] = w0;
        codes[blk * 2usize + 1usize] = w1;
    }
}

fn scalar_extent<I>(x: &Handle, rows: usize, k: usize) -> usize {
    let n = rows.checked_mul(k).filter(|n| u32::try_from(*n).is_ok());
    let n = n.unwrap_or_else(|| panic!("{rows} rows of {k} are more elements than a u32 counts"));
    let bytes = n as u64 * core::mem::size_of::<I>() as u64;
    assert!(
        x.size_in_used() >= bytes,
        "a buffer of {} bytes is shorter than {rows} rows of {k} elements",
        x.size_in_used()
    );
    n
}

#[allow(clippy::too_many_arguments)]
fn quantize_nvfp4_46_grouped_as<I: Scalar + Cast, R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    tile_slot: &Handle,
    row_src: &Handle,
    src_rows: usize,
    m_total: usize,
    k: usize,
    gathered: bool,
    round_bf16: bool,
) -> (Handle, Handle, Handle) {
    let bpr = k / GROUP;
    assert!(
        k > 0 && k % 64 == 0 && m_total > 0 && m_total % 16 == 0,
        "4/6 grouped NVFP4 needs m_total a positive multiple of 16 and k a multiple of 64"
    );
    assert!(
        bpr <= ROW_CUBE as usize,
        "a row of {k} is more blocks than one cube of {ROW_CUBE}"
    );
    let src_n = scalar_extent::<I>(x, src_rows, k);
    let out_n = m_total * k;
    let n_warps = bpr.div_ceil(32);
    let cube_dim = (n_warps * 32) as u32;
    let cubes = u32::try_from(m_total).expect("4/6 NVFP4: more rows than a u32 counts");
    let codes = client.empty(out_n / CODES_PER_WORD * core::mem::size_of::<u32>());
    let scales = client.empty(out_n / GROUP);
    let alpha = client.empty(m_total * core::mem::size_of::<f32>());
    unsafe {
        quantize_nvfp4_46_grouped_kernel::launch_unchecked::<I, R>(
            client,
            CubeCount::new_1d(cubes),
            CubeDim::new_1d(cube_dim),
            ArrayArg::from_raw_parts(x.clone(), src_n / LINE),
            ArrayArg::from_raw_parts(tile_slot.clone(), m_total / 16),
            ArrayArg::from_raw_parts(row_src.clone(), m_total),
            ArrayArg::from_raw_parts(codes.clone(), out_n / CODES_PER_WORD),
            ArrayArg::from_raw_parts(scales.clone(), out_n / GROUP),
            ArrayArg::from_raw_parts(alpha.clone(), m_total),
            bpr,
            n_warps,
            gathered,
            round_bf16,
        );
    }
    (codes, scales, alpha)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_quantize_nvfp4_46_f32<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    tile_slot: &Handle,
    row_src: &Handle,
    src_rows: usize,
    m_total: usize,
    k: usize,
) -> (Handle, Handle, Handle) {
    quantize_nvfp4_46_grouped_as::<f32, R>(
        client, x, tile_slot, row_src, src_rows, m_total, k, true, true,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_quantize_nvfp4_46_bf16<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    tile_slot: &Handle,
    row_src: &Handle,
    src_rows: usize,
    m_total: usize,
    k: usize,
) -> (Handle, Handle, Handle) {
    quantize_nvfp4_46_grouped_as::<half::bf16, R>(
        client, x, tile_slot, row_src, src_rows, m_total, k, true, false,
    )
}

pub(crate) fn quantize_nvfp4_46_active_bf16<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    tile_slot: &Handle,
    row_src: &Handle,
    m_total: usize,
    k: usize,
) -> (Handle, Handle, Handle) {
    quantize_nvfp4_46_grouped_as::<half::bf16, R>(
        client, x, tile_slot, row_src, m_total, m_total, k, false, false,
    )
}

/// `rows * k`, checked to fit a u32 and to lie inside `x` as BF16 values: the
/// launches below are unchecked.
fn bf16_extent(x: &Handle, rows: usize, k: usize) -> usize {
    let n = rows.checked_mul(k).filter(|n| u32::try_from(*n).is_ok());
    let n = n.unwrap_or_else(|| panic!("{rows} rows of {k} are more elements than a u32 counts"));
    let bytes = n as u64 * core::mem::size_of::<half::bf16>() as u64;
    assert!(
        x.size_in_used() >= bytes,
        "a buffer of {} bytes is shorter than {rows} rows of {k} BF16 values",
        x.size_in_used()
    );
    n
}

/// Elements per MXFP8 block scale.
pub(crate) const MX_BLOCK: usize = 32;

/// Mini's block exponent policy, shared by the BF16 and native consumers.
#[cube]
fn mxfp8_exponent(x: &Array<half::bf16>, base: usize) -> u8 {
    let mut amax = f32::new(0.0f32);
    #[unroll]
    for i in 0..MX_BLOCK {
        amax = max(amax, Abs::abs(f32::cast_from(x[base + i])));
    }
    // floor(log2 amax) from the f32 exponent field; a zero or subnormal
    // amax gives the smallest normal scale.
    let ex = i32::cast_from((u32::reinterpret(amax) >> 23) & 255u32);
    u8::cast_from(max(min(ex - 8i32, 254i32), 1i32))
}

#[cube]
fn mxfp8_code(x: half::bf16, inv: f32) -> e4m3 {
    let v = f32::cast_from(x) * inv;
    e4m3::cast_from(max(min(v, 448.0f32), -448.0f32))
}

/// MXFP8 (E4M3 elements, one UE8M0 scale per 32) quantised and dequantised in
/// one pass, BF16 in and BF16 out: one unit per 32-element block.
///
/// The scale is the OCP MX v1.0 rule, `2^(floor(log2 amax) - 8)` (8 is E4M3's
/// largest exponent), and the scaled elements round to nearest E4M3 after a
/// clamp to ±448. A result is an E4M3 value times a power of two, which a BF16
/// holds exactly down to its smallest subnormal, 2^-133; below that it rounds.
/// So a BF16 GEMM over the output sees MXFP8-rounded operands. That is all it
/// claims: its accumulator and its order of summation are the BF16 MMA's, and
/// nothing here shows a product equal to an FP8 MMA's.
#[cube(launch_unchecked)]
fn qdq_mxfp8_bf16_kernel(x: &Array<half::bf16>, out: &mut Array<half::bf16>, blocks: usize) {
    let blk = ABSOLUTE_POS;
    if blk < blocks {
        let base = blk * MX_BLOCK;
        let exponent = mxfp8_exponent(x, base);
        let scale = f32::reinterpret(u32::cast_from(exponent) << 23);
        let inv = 1.0f32 / scale;
        #[unroll]
        for i in 0..MX_BLOCK {
            let q = mxfp8_code(x[base + i], inv);
            out[base + i] = half::bf16::cast_from(f32::cast_from(q) * scale);
        }
    }
}

/// [`qdq_mxfp8_bf16_kernel`] over `rows` rows of `k` BF16 values (`k % 32 ==
/// 0`, blocks along the row), into a fresh buffer. Every row is read, so every
/// row of `x` must have been written.
pub(crate) fn qdq_mxfp8_bf16<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    rows: usize,
    k: usize,
) -> Handle {
    assert!(
        k > 0 && k % MX_BLOCK == 0 && rows > 0,
        "{rows} rows of {k} are not whole MX blocks of {MX_BLOCK}"
    );
    let n = bf16_extent(x, rows, k);
    let blocks = n / MX_BLOCK;
    let out = client.empty(n * core::mem::size_of::<half::bf16>());
    unsafe {
        qdq_mxfp8_bf16_kernel::launch_unchecked::<R>(
            client,
            CubeCount::new_1d(blocks.div_ceil(CUBE_SIZE as usize) as u32),
            CubeDim::new_1d(CUBE_SIZE),
            ArrayArg::from_raw_parts(x.clone(), n),
            ArrayArg::from_raw_parts(out.clone(), n),
            blocks,
        );
    }
    out
}

#[cube(launch_unchecked)]
fn pack_mxfp8_vec_kernel<I: Scalar + Cast>(
    x: &Array<Vector<I, Const<8>>>,
    out: &mut Array<Vector<u32, Const<2>>>,
    scales: &mut Array<u8>,
    #[comptime] bpr: usize,
    #[comptime] round_bf16: bool,
) {
    let row = CUBE_POS_Y as usize;
    let tid = CUBE_POS_X as usize * CUBE_DIM_X as usize + UNIT_POS_X as usize;
    let blk_in_row = tid / 4usize;
    let sub = tid % 4usize;
    let active = blk_in_row < bpr;
    let idx = (row * bpr + blk_in_row) * 4usize + sub;
    let mut v = Vector::<f32, Const<8>>::new(0.0f32);
    let mut amax = f32::new(0.0f32);
    if active {
        if comptime!(round_bf16) {
            let bv = Vector::<half::bf16, Const<8>>::cast_from(x[idx]);
            v = Vector::<f32, Const<8>>::cast_from(bv);
        } else {
            v = Vector::<f32, Const<8>>::cast_from(x[idx]);
        }
        let hi = v.abs();
        let a01 = max(max(hi[0], hi[1]), max(hi[2], hi[3]));
        let a23 = max(max(hi[4], hi[5]), max(hi[6], hi[7]));
        amax = max(a01, a23);
    }
    amax = max(amax, plane_shuffle_xor(amax, 1u32));
    amax = max(amax, plane_shuffle_xor(amax, 2u32));

    if active {
        let ex = i32::cast_from((u32::reinterpret(amax) >> 23) & 255u32);
        let exponent = u8::cast_from(max(min(ex - 8i32, 254i32), 1i32));
        if sub == 0usize {
            scales[row * bpr + blk_in_row] = exponent;
        }
        let inv = 1.0f32 / f32::reinterpret(u32::cast_from(exponent) << 23);
        let mut c0 = Vector::<e4m3, Const<4>>::empty();
        let mut c1 = Vector::<e4m3, Const<4>>::empty();
        #[unroll]
        for i in 0..4usize {
            c0[i] = e4m3::cast_from(max(min(v[i] * inv, 448.0f32), -448.0f32));
            c1[i] = e4m3::cast_from(max(min(v[i + 4usize] * inv, 448.0f32), -448.0f32));
        }
        let mut pair = Vector::<u32, Const<2>>::empty();
        pair[0] = u32::reinterpret(c0);
        pair[1] = u32::reinterpret(c1);
        out[idx] = pair;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pack_mxfp8_grouped_kernel<I: Scalar + Cast>(
    x: &Array<Vector<I, Const<8>>>,
    tile_slot: &Array<u32>,
    row_src: &Array<i32>,
    out: &mut Array<Vector<u32, Const<2>>>,
    scales: &mut Array<u8>,
    #[comptime] bpr: usize,
    #[comptime] gathered: bool,
    #[comptime] round_bf16: bool,
) {
    let row = CUBE_POS_Y as usize;
    if tile_slot[row / 16usize] == 0xFFFF_FFFFu32 {
        terminate!();
    }
    let tid = CUBE_POS_X as usize * CUBE_DIM_X as usize + UNIT_POS_X as usize;
    let blk_in_row = tid / 4usize;
    let sub = tid % 4usize;
    let active = blk_in_row < bpr;
    let dst_idx = (row * bpr + blk_in_row) * 4usize + sub;
    let t = row_src[row];
    if t < 0i32 {
        if active {
            if sub == 0usize {
                scales[row * bpr + blk_in_row] = 1u8;
            }
            let mut zero = Vector::<u32, Const<2>>::empty();
            zero[0] = 0u32;
            zero[1] = 0u32;
            out[dst_idx] = zero;
        }
        terminate!();
    }
    let src_row = if comptime!(gathered) {
        u32::cast_from(t) as usize
    } else {
        row
    };
    let src_idx = (src_row * bpr + blk_in_row) * 4usize + sub;
    let mut v = Vector::<f32, Const<8>>::new(0.0f32);
    let mut amax = f32::new(0.0f32);
    if active {
        if comptime!(round_bf16) {
            let bv = Vector::<half::bf16, Const<8>>::cast_from(x[src_idx]);
            v = Vector::<f32, Const<8>>::cast_from(bv);
        } else {
            v = Vector::<f32, Const<8>>::cast_from(x[src_idx]);
        }
        let hi = v.abs();
        let a01 = max(max(hi[0], hi[1]), max(hi[2], hi[3]));
        let a23 = max(max(hi[4], hi[5]), max(hi[6], hi[7]));
        amax = max(a01, a23);
    }
    amax = max(amax, plane_shuffle_xor(amax, 1u32));
    amax = max(amax, plane_shuffle_xor(amax, 2u32));

    if active {
        let ex = i32::cast_from((u32::reinterpret(amax) >> 23) & 255u32);
        let exponent = u8::cast_from(max(min(ex - 8i32, 254i32), 1i32));
        if sub == 0usize {
            scales[row * bpr + blk_in_row] = exponent;
        }
        let inv = 1.0f32 / f32::reinterpret(u32::cast_from(exponent) << 23);
        let mut c0 = Vector::<e4m3, Const<4>>::empty();
        let mut c1 = Vector::<e4m3, Const<4>>::empty();
        #[unroll]
        for i in 0..4usize {
            c0[i] = e4m3::cast_from(max(min(v[i] * inv, 448.0f32), -448.0f32));
            c1[i] = e4m3::cast_from(max(min(v[i + 4usize] * inv, 448.0f32), -448.0f32));
        }
        let mut pair = Vector::<u32, Const<2>>::empty();
        pair[0] = u32::reinterpret(c0);
        pair[1] = u32::reinterpret(c1);
        out[dst_idx] = pair;
    }
}

pub(crate) fn pack_mxfp8<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    rows: usize,
    k: usize,
) -> (Handle, Handle) {
    assert!(
        k > 0 && k % MX_BLOCK == 0 && rows > 0,
        "{rows} rows of {k} are not whole MX blocks of {MX_BLOCK}"
    );
    let n = bf16_extent(x, rows, k);
    let bpr = k / MX_BLOCK;
    let blocks = n / MX_BLOCK;
    let out = client.empty(n);
    let scales = client.empty(blocks);
    let cube_dim = 128u32;
    let x_cubes = (bpr * 4).div_ceil(cube_dim as usize) as u32;
    unsafe {
        pack_mxfp8_vec_kernel::launch_unchecked::<half::bf16, R>(
            client,
            CubeCount::Static(x_cubes, rows as u32, 1),
            CubeDim::new_1d(cube_dim),
            ArrayArg::from_raw_parts(x.clone(), n / LINE),
            ArrayArg::from_raw_parts(out.clone(), n / LINE),
            ArrayArg::from_raw_parts(scales.clone(), blocks),
            bpr,
            false,
        );
    }
    (out, scales)
}

#[allow(clippy::too_many_arguments)]
fn pack_mxfp8_grouped_as<I: Scalar + Cast, R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    tile_slot: &Handle,
    row_src: &Handle,
    src_rows: usize,
    m_total: usize,
    k: usize,
    gathered: bool,
    round_bf16: bool,
) -> (Handle, Handle) {
    assert!(
        k > 0 && k % MX_BLOCK == 0 && m_total > 0 && m_total % 16 == 0,
        "{m_total} rows of {k} are not whole MX blocks of {MX_BLOCK}"
    );
    let src_n = scalar_extent::<I>(x, src_rows, k);
    let out_n = m_total * k;
    let bpr = k / MX_BLOCK;
    let blocks = out_n / MX_BLOCK;
    let out = client.empty(out_n);
    let scales = client.empty(blocks);
    let cube_dim = 128u32;
    let x_cubes = (bpr * 4).div_ceil(cube_dim as usize) as u32;
    unsafe {
        pack_mxfp8_grouped_kernel::launch_unchecked::<I, R>(
            client,
            CubeCount::Static(x_cubes, m_total as u32, 1),
            CubeDim::new_1d(cube_dim),
            ArrayArg::from_raw_parts(x.clone(), src_n / LINE),
            ArrayArg::from_raw_parts(tile_slot.clone(), m_total / 16),
            ArrayArg::from_raw_parts(row_src.clone(), m_total),
            ArrayArg::from_raw_parts(out.clone(), out_n / LINE),
            ArrayArg::from_raw_parts(scales.clone(), blocks),
            bpr,
            gathered,
            round_bf16,
        );
    }
    (out, scales)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_pack_mxfp8_f32<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    tile_slot: &Handle,
    row_src: &Handle,
    src_rows: usize,
    m_total: usize,
    k: usize,
) -> (Handle, Handle) {
    pack_mxfp8_grouped_as::<f32, R>(
        client, x, tile_slot, row_src, src_rows, m_total, k, true, true,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_pack_mxfp8_bf16<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    tile_slot: &Handle,
    row_src: &Handle,
    src_rows: usize,
    m_total: usize,
    k: usize,
) -> (Handle, Handle) {
    pack_mxfp8_grouped_as::<half::bf16, R>(
        client, x, tile_slot, row_src, src_rows, m_total, k, true, false,
    )
}

pub(crate) fn pack_mxfp8_active<R: Runtime>(
    client: &ComputeClient<R>,
    x: &Handle,
    tile_slot: &Handle,
    row_src: &Handle,
    m_total: usize,
    k: usize,
) -> (Handle, Handle) {
    pack_mxfp8_grouped_as::<half::bf16, R>(
        client, x, tile_slot, row_src, m_total, m_total, k, false, false,
    )
}

/// The eight representable E2M1 magnitudes, indexed by the code's low three
/// bits — the exact inverse of what [`quantize_nvfp4_kernel`] encodes.
///
/// Written as seven `>=` tests rather than as a lookup table because a table in
/// device memory is an indexed load per element. Sign last, so a code that
/// rounded to magnitude zero comes back as `-0.0` exactly as it was stored.
#[cube]
pub(crate) fn e2m1_value(code: u32) -> f32 {
    let a = f32::cast_from(code & 7);
    let mut m = f32::new(0.0f32);
    if a >= 0.5 {
        m = f32::new(0.5f32);
    }
    if a >= 1.5 {
        m = f32::new(1.0f32);
    }
    if a >= 2.5 {
        m = f32::new(1.5f32);
    }
    if a >= 3.5 {
        m = f32::new(2.0f32);
    }
    if a >= 4.5 {
        m = f32::new(3.0f32);
    }
    if a >= 5.5 {
        m = f32::new(4.0f32);
    }
    if a >= 6.5 {
        m = f32::new(6.0f32);
    }
    if f32::cast_from(code & 8) > 0.0 {
        m = -m;
    }
    m
}

/// [`e2m1_value`] with the ladder replaced by bit construction.
///
/// The seven nonzero E2M1 magnitudes are already IEEE-754 floats, spelled in
/// the wrong field widths: for `m = code & 7` in `1..8` the value is
/// `2^((m >> 1) - 1) * (1 + (m & 1) / 2)`, so the f32 exponent field is
/// `126 + (m >> 1)` and the mantissa is one bit at position 22. `m == 1` is
/// the single exception — `0.5` is `2^-1 * 1.0`, and its low bit is not a
/// mantissa — and `m == 0` is a signed zero. Both are selects, not branches.
///
/// # Why both exist
///
/// They compute the same eight numbers and the difference is entirely where
/// they are called from. [`dequantize_nvfp4_kernel`] decodes each element ONCE
/// per launch and is bound by the store, so the ladder's ~18 operations are
/// free there and its shape is the clearer statement of what a code means.
/// [`super::flash`]'s packed reader decodes each element once per PLANE per key
/// tile — 160 decodes a unit a tile at the decode shape — where it is the
/// innermost loop and ~7 operations against ~18 is the whole difference between
/// the arms.
///
/// The two cannot be allowed to drift, and the thing that stops them is not
/// this comment: `flash`'s `the_packed_reader_is_the_dequantising_reader_to_the_bit`
/// runs a page through the ladder and the same page through this, and demands
/// the attention outputs be equal to the bit.
#[cube]
pub(crate) fn e2m1_bits(code: u32) -> f32 {
    let m = code & 7;
    // The sign bit lands in bit 31, and on its own it is the signed zero that
    // `m == 0` decodes to — including the `-0.0` a value that rounded to zero
    // was stored as.
    let mut bits = (code & 8) << 28;
    if m > 0 {
        let mut frac = m & 1;
        if m == 1 {
            frac = 0;
        }
        bits |= ((126 + (m >> 1)) << 23) | (frac << 22);
    }
    f32::reinterpret(bits)
}

/// One thread per 16-element block, mirroring [`quantize_nvfp4_kernel`]: read
/// the block's E4M3 scale and its two packed `u32` code words, write sixteen
/// dense values.
///
/// The same one-block-is-two-words property that let the pack skip atomics lets
/// the unpack skip bounds arithmetic: a thread owns a contiguous sixteen and no
/// two threads share a word or a scale.
#[cube(launch_unchecked)]
fn dequantize_nvfp4_kernel<O: Scalar + Cast>(
    codes: &Array<u32>,
    scales: &Array<e4m3>,
    out: &mut Array<O>,
    blocks: usize,
) {
    let blk = ABSOLUTE_POS;
    if blk < blocks {
        let s = f32::cast_from(scales[blk]);
        let base = blk * 16;
        let w0 = codes[blk * 2];
        let w1 = codes[blk * 2 + 1];
        #[unroll]
        for i in 0..8usize {
            out[base + i] = O::cast_from(e2m1_value((w0 >> (4 * i) as u32) & 15) * s);
        }
        #[unroll]
        for i in 0..8usize {
            out[base + 8 + i] = O::cast_from(e2m1_value((w1 >> (4 * i) as u32) & 15) * s);
        }
    }
}

/// Undo [`quantize_nvfp4`]: `[rows, k/8]` codes plus `[rows, k/16]` E4M3 scales
/// back to a dense `[rows, k]` f32 buffer.
///
/// This is not a *lossless* inverse and cannot be — four bits went in. What it
/// is is the DEFINITION of what the stored codes mean, and the reason it exists
/// as a kernel rather than as a host loop is that the FP4 KV cache reads its
/// whole retained context back on every decode step. A host round trip there
/// would cost more than the four bits saved.
pub fn dequantize_nvfp4<R: Runtime>(
    client: &ComputeClient<R>,
    codes: &Handle,
    scales: &Handle,
    rows: usize,
    k: usize,
) -> Handle {
    dequantize_nvfp4_as::<f32, R>(client, codes, scales, rows, k)
}

/// The same, writing a BF16 buffer.
///
/// The KV cache's consumer holds its operands BF16 (see `attn_bf16`), so
/// widening to f32 on the way out only to narrow again at the matmul would
/// double what the dequant writes for nothing. The arithmetic inside the kernel
/// is f32 either way; only the store narrows.
pub fn dequantize_nvfp4_bf16<R: Runtime>(
    client: &ComputeClient<R>,
    codes: &Handle,
    scales: &Handle,
    rows: usize,
    k: usize,
) -> Handle {
    dequantize_nvfp4_as::<half::bf16, R>(client, codes, scales, rows, k)
}

/// [`dequantize_nvfp4`] at a named output element type.
fn dequantize_nvfp4_as<O: Scalar + Cast, R: Runtime>(
    client: &ComputeClient<R>,
    codes: &Handle,
    scales: &Handle,
    rows: usize,
    k: usize,
) -> Handle {
    assert!(
        k > 0 && k % 64 == 0,
        "k must be a positive multiple of 64, got {k}"
    );
    assert!(rows > 0, "rows must be non-zero");

    let n = rows * k;
    let blocks = n / GROUP;
    let words = n / CODES_PER_WORD;

    let out = client.empty(n * core::mem::size_of::<O>());

    let cubes = blocks.div_ceil(CUBE_SIZE as usize) as u32;
    unsafe {
        dequantize_nvfp4_kernel::launch_unchecked::<O, R>(
            client,
            CubeCount::new_1d(cubes),
            CubeDim::new_1d(CUBE_SIZE),
            ArrayArg::from_raw_parts(codes.clone(), words),
            ArrayArg::from_raw_parts(scales.clone(), blocks),
            ArrayArg::from_raw_parts(out.clone(), n),
            blocks,
        );
    }

    out
}

#[cfg(test)]
mod tests {
    /// [`e2m1_bits`]' arithmetic, on the host, so the algebra can be checked
    /// without a GPU.
    ///
    /// This is not a duplicate of the device test in [`super::super::flash`]:
    /// that one proves the two decoders agree AS LOWERED, this one proves the
    /// bit construction is the right formula in the first place. The `m == 1`
    /// line is the whole reason it exists — `0.5` is the one magnitude whose
    /// low bit is not its mantissa, and a formula that forgets it returns
    /// `0.75` and nothing else moves.
    fn e2m1_bits_host(code: u32) -> f32 {
        let m = code & 7;
        let mut bits = (code & 8) << 28;
        if m > 0 {
            let frac = if m == 1 { 0 } else { m & 1 };
            bits |= ((126 + (m >> 1)) << 23) | (frac << 22);
        }
        f32::from_bits(bits)
    }

    #[test]
    fn the_bit_construction_is_the_e2m1_ladder() {
        const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for code in 0u32..16 {
            let want = if code & 8 != 0 {
                -MAG[(code & 7) as usize]
            } else {
                MAG[(code & 7) as usize]
            };
            let got = e2m1_bits_host(code);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "code {code}: {got} is not {want} (signed zero included: \
                 a code that rounded to zero was stored as -0.0)"
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA device (GB10 subnormal scale 4/6 quantizer test)"]
    fn cuda_46_subnormal_scale_zero_elements_stay_zero() {
        use cubecl::Runtime as _;
        use cubecl::cuda::{CudaDevice, CudaRuntime};

        let client = CudaRuntime::client(&CudaDevice::default());
        let k = 64usize;
        let rows = 1usize;
        // Smallest normal BF16 (2^-126 = 0x0080) in element 0, exact +0.0 in elements 1..64.
        // alpha = 2^-126 / 1536 is subnormal, and a6 = 256 * alpha, a4 = 384 * alpha both
        // have 1 / a > f32::MAX (+Inf), turning 0.0 * (+Inf) into NaN -> GB10 F2FP +6.0 (0x7).
        let mut host = vec![half::bf16::from_bits(0x0000); k];
        host[0] = half::bf16::from_bits(0x0080);
        let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = client.create_from_slice(&bytes);

        let (codes, scales, alpha) = super::quantize_nvfp4_46_bf16(&client, &x, rows, k);
        let code_bytes = client.read_one_unchecked(codes);
        let scale_bytes = client.read_one_unchecked(scales);
        let alpha_bytes = client.read_one_unchecked(alpha);

        let alpha_val = f32::from_le_bytes(alpha_bytes[0..4].try_into().unwrap());
        let w0 = u32::from_le_bytes(code_bytes[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(code_bytes[4..8].try_into().unwrap());
        eprintln!(
            "GB10 4/6 smallest-normal-BF16: alpha={alpha_val:e} (0x{:08x}), scale0=0x{:02x}, w0=0x{w0:08x}, w1=0x{w1:08x}",
            alpha_val.to_bits(),
            scale_bytes[0],
        );
        // Every element 1..16 of block 0 was 0.0 and must encode as ±0 (magnitude bits == 0),
        // never +6.0 (0x7) from 0.0 * (+Inf) = NaN!
        for j in 1u32..8 {
            let nib = (w0 >> (4 * j)) & 0xf;
            assert_eq!(
                nib & 7,
                0,
                "block 0 elem {j} was 0.0 but quantized to nibble 0x{nib:x} (w0=0x{w0:08x}, w1=0x{w1:08x})"
            );
        }
        for j in 0u32..8 {
            let nib = (w1 >> (4 * j)) & 0xf;
            assert_eq!(
                nib & 7,
                0,
                "block 0 elem {} was 0.0 but quantized to nibble 0x{nib:x} (w0=0x{w0:08x}, w1=0x{w1:08x})",
                8 + j
            );
        }
        // Element 0 was +2^-126 (nonzero positive block amax) and must not be wiped to 0.
        assert_eq!(
            w0 & 0xf,
            0x7,
            "block 0 elem 0 (+2^-126) should quantize to +6.0 (0x7), got 0x{:x}",
            w0 & 0xf
        );

        // Also check the grouped kernel (`gather_quantize_nvfp4_46_bf16`) on row 0 = smallest
        // normal BF16 and row 1 = ordinary normal scale 1.0 (fast reciprocal path).
        let mut ghost = vec![half::bf16::from_bits(0x0000); 2 * k];
        ghost[0] = half::bf16::from_bits(0x0080);
        ghost[k] = half::bf16::from_f32(1.0);
        ghost[k + 1] = half::bf16::from_f32(-0.5);
        let gbytes: Vec<u8> = ghost.iter().flat_map(|v| v.to_le_bytes()).collect();
        let gx = client.create_from_slice(&gbytes);
        let tile_slot = client.create_from_slice(&0u32.to_le_bytes());
        let mut row_src_vec = vec![-1i32; 16];
        row_src_vec[0] = 0;
        row_src_vec[1] = 1;
        let row_src_bytes: Vec<u8> = row_src_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
        let row_src = client.create_from_slice(&row_src_bytes);
        let (gcodes, _gscales, _galpha) =
            super::gather_quantize_nvfp4_46_bf16(&client, &gx, &tile_slot, &row_src, 2, 16, k);
        let gcode_bytes = client.read_one_unchecked(gcodes);
        let gw0 = u32::from_le_bytes(gcode_bytes[0..4].try_into().unwrap());
        let gw1 = u32::from_le_bytes(gcode_bytes[4..8].try_into().unwrap());
        assert_eq!(gw0, 0x0000_0007, "grouped row 0 w0=0x{gw0:08x}");
        assert_eq!(gw1, 0x0000_0000, "grouped row 0 w1=0x{gw1:08x}");
        // Row 1 (normal 1.0, -0.5, zeros): Four Over Six chooses M = 4 (`s4 = 384`,
        // `384 * alpha = 0.25` exact in binary) so elem 0 encodes +4.0 (`0x6`),
        // elem 1 encodes -2.0 (`0xc`), and elems 2..15 encode 0.0.
        let r1_off = (k / super::CODES_PER_WORD) * 4;
        let r1w0 = u32::from_le_bytes(gcode_bytes[r1_off..r1_off + 4].try_into().unwrap());
        let r1w1 = u32::from_le_bytes(gcode_bytes[r1_off + 4..r1_off + 8].try_into().unwrap());
        assert_eq!(
            r1w0 & 0xf,
            0x6,
            "normal row 1 elem 0 (1.0 under M=4 exact 0.25 scale) should be +4.0 (0x6), got 0x{:x}",
            r1w0 & 0xf
        );
        assert_eq!(
            (r1w0 >> 4) & 0xf,
            0xc,
            "normal row 1 elem 1 (-0.5 under M=4 exact 0.25 scale) should be -2.0 (0xc), got 0x{:x}",
            (r1w0 >> 4) & 0xf
        );
        assert_eq!(r1w0 >> 8, 0, "normal row 1 elems 2..7 should be 0");
        assert_eq!(r1w1, 0, "normal row 1 elems 8..15 should be 0");
    }
}
