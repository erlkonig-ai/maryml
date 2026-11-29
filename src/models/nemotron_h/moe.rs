//! Native Super MoE mixer, before the outer residual, without state/history.
//!
//! BF16 H4096 -> F32 router; BF16 latent1024 -> 22/512 NVFP4 ReLU2
//! experts -> F32 weighted sum -> BF16 -> BF16 latent expansion. Add the
//! independent full-width shared NVFP4 ReLU2 branch. No latent norm/gate.
//! Router BF16 operands use existing BF16 MMA with F32 accumulation/output:
//! this is a reduction variant of HF's widened F32 dot, NOT bit parity.
//! All arithmetic stays on GPU. Small routing metadata alone returns to host
//! to pick which of the already resident expert pairs run.
//!
//! Upload copies every one of the 512 expert pairs into device memory once,
//! beside the fixed operands, and fences. Forward and prefill only read that
//! bank; no expert is looked up, validated or uploaded per call.
//! Selected experts are enqueued back to back on the one stream; the final
//! result is fenced once per call (not once per expert).
//! After dispatch any error/panic poisons this owner until reset succeeds.
//! An outer hybrid owner must also discard/reset attention AND Mamba history;
//! resetting this stateless mixer alone cannot undo another layer's effects.

#[cfg(feature = "nemotron-timing")]
use super::host_timing::{self, Phase, Timings};
use crate::{
    models::inkling::{bf16gemm, moegroup},
    nn::{nvfp4_gemm::{self, GroupedBank, GroupedBatchPlan, calibrated_scale}, nvfp4_gemv::Nvfp4},
};
use burn::tensor::DType;
use burn_cubecl::tensor::CubeTensor;
use cubecl::{
    cuda::{CudaDevice, CudaRuntime},
    prelude::*,
    server::Handle,
};
use half::bf16;
use std::sync::Arc;
use triblespace::prelude::Id;

pub type CudaTensor = CubeTensor<CudaRuntime>;
pub type Result<T> = std::result::Result<T, String>;
pub const HIDDEN: usize = 4096;
pub const LATENT: usize = 1024;
pub const INTERMEDIATE: usize = 2688;
pub const SHARED: usize = 5376;
pub const EXPERTS: usize = 512;
pub const TOP_K: usize = 22;
pub const MAX_CHUNK: usize = 256;
const ROUTE_WIDTH: usize = TOP_K * 2 + 3; // IDs, weights, two cutoff scores, error
const THREADS: u32 = 256;

/// Caller-selected provenance, not proof that arbitrary bytes are upstream
/// weights. Fixed operands and the expert provider must use ONE held immutable
/// ModelSnapshot. IDs do not replace that observation/descriptor lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceBinding {
    pub model_root: Id,
    pub layer: Id,
}

/// Already selected typed leaf payload: E2M1 codes || E4M3FN scales || F32
/// weight global. Input global belongs to this same operation, not its peer.
pub struct PackedOperation<'a> {
    pub operation: Id,
    pub payload: &'a [u8],
    pub input_scale: f32,
}
pub struct FixedOperands<'a> {
    /// Router, correction bias, fc1, fc2 in that order.
    pub operations: [Id; 4],
    pub router_bf16: &'a [u8],
    pub correction_bias: &'a [f32],
    pub fc1_bf16: &'a [u8],
    pub fc2_bf16: &'a [u8],
    pub shared_up: PackedOperation<'a>,
    pub shared_down: PackedOperation<'a>,
}
pub struct ExpertPair<'a> {
    pub index: usize,
    pub up: PackedOperation<'a>,
    pub down: PackedOperation<'a>,
}

/// Source of the expert pairs, read once per index at upload. Use the SAME
/// frozen snapshot that selected FixedOperands. Moe does not retain it.
pub trait ExpertProvider {
    fn source(&self) -> SourceBinding;
    /// The selected views need only live for this callback.
    fn with_expert<T>(
        &self,
        index: usize,
        use_pair: impl FnOnce(ExpertPair<'_>) -> Result<T>,
    ) -> Result<T>;
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Fixed operands plus the whole expert bank, logical payload bytes.
    pub max_resident_bytes: usize,
    /// Conservative sum of logical temporary allocations for ONE call.
    /// Excludes caller input, host staging, allocator/JIT and runtime
    /// internals. This is not a whole-device or cgroup memory bound.
    pub max_working_bytes: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct Admission {
    pub fixed_bytes: usize,
    /// All EXPERTS pairs' device planes, resident from upload on.
    pub bank_bytes: usize,
}

/// The tiny readback needed for scheduling, not an activation/weight export.
/// Lowest expert ID wins exact biased-score ties. HF sorted=False topk does
/// not guarantee this ordering/tie rule. Compare ID-weight associations and
/// cutoff margins; zero margin is an inherently ambiguous selection witness.
pub struct Routing {
    pub tokens: usize,
    pub ids: Vec<usize>,
    pub weights: Vec<f32>,
    pub cutoff_margins: Vec<f64>,
}
pub struct Output {
    pub values: CudaTensor,
    pub routing: Routing,
    pub working_bytes: usize,
}

struct PackedWeight {
    weight: Nvfp4,
    input_scale: f32,
}
impl PackedWeight {
    fn upload(op: &PackedOperation<'_>, n: usize, k: usize, device: &CudaDevice) -> Result<Self> {
        Ok(Self {
            weight: Nvfp4::upload(op.payload, [n as u64, k as u64], DType::BF16, device)
                .map_err(|e| e.to_string())?,
            input_scale: op.input_scale,
        })
    }
    fn project(&self, x: &CudaTensor) -> Result<CudaTensor> {
        self.weight
            .project_w4a4_scaled(x, self.input_scale)
            .map_err(|e| e.to_string())
    }
}

/// Immutable device operands of one MoE layer, shared by every Session of a
/// DeviceModel: the fixed operands and the bank of all EXPERTS (up, down)
/// pairs, indexed by expert ID.
pub(super) struct Weights {
    source: SourceBinding,
    fixed_operations: [Id; 6],
    client: ComputeClient<CudaRuntime>,
    device: CudaDevice,
    router: Handle,
    bias: Handle,
    fc1: Handle,
    fc2: Handle,
    shared_up: PackedWeight,
    shared_down: PackedWeight,
    /// Every expert's (up, down); each plane is a view into `bank`.
    experts: Vec<(PackedWeight, PackedWeight)>,
    bank: Bank,
}

/// One layer's whole expert bank as contiguous `[EXPERTS, n, ...]` planes,
/// the same bytes the per-expert views in `Weights::experts` read (no second
/// copy), plus every expert's activation input scale and its f32 epilogue
/// product `scale2 * input_scale`, indexed by expert ID. A decode step runs
/// all of its selected experts from here in one grouped launch per side.
struct Bank {
    up_codes: Handle,
    up_scales: Handle,
    up_input: Handle,
    up_alpha: Handle,
    down_codes: Handle,
    down_scales: Handle,
    down_input: Handle,
    down_alpha: Handle,
    /// The shared expert as two one-expert banks for the decode path: ID 0
    /// plus each side's input scale and epilogue product.
    zero: Handle,
    one: Handle,
    shared_up_input: Handle,
    shared_up_alpha: Handle,
    shared_down_input: Handle,
    shared_down_alpha: Handle,
    /// A one-token tile's scatter rows (0..TOP_K) and per-token count (TOP_K).
    rows: Handle,
    counts: Handle,
    /// Per-token counts (`[TOP_K; MAX_DEFERRED_BATCH]`) for batched scatter.
    batch_counts: Handle,
}

#[cube(launch_unchecked)]
fn copy_words_kernel(x: &Array<u32>, out: &mut Array<u32>, n: usize, offset: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < n {
        out[offset + i] = x[i];
    }
}

/// Upload every expert pair (ascending ID, through `load_expert`) into the
/// contiguous bank and return per-expert views of it. Each pair is uploaded
/// on its own as before and copied on the device into its slot; the
/// temporary is dropped and its memory reused in stream order, so at most
/// one extra pair is resident during the upload.
fn upload_bank<P: ExpertProvider>(
    provider: &P,
    client: &ComputeClient<CudaRuntime>,
    device: &CudaDevice,
    shared: [&PackedWeight; 2],
) -> Result<(Vec<(PackedWeight, PackedWeight)>, Bank)> {
    let (up_c, up_s) = (INTERMEDIATE * LATENT / 2, INTERMEDIATE * LATENT / 16);
    let (down_c, down_s) = (LATENT * INTERMEDIATE / 2, LATENT * INTERMEDIATE / 16);
    let planes = [client.empty(EXPERTS * up_c), client.empty(EXPERTS * up_s),
        client.empty(EXPERTS * down_c), client.empty(EXPERTS * down_s)];
    let mut scales: [Vec<f32>; 4] = Default::default(); // up input, up alpha, down input, down alpha
    let mut experts = Vec::with_capacity(EXPERTS);
    for index in 0..EXPERTS {
        let pair = load_expert(provider, index, |op, n, k| {
            let up = n == INTERMEDIATE;
            let (codes, scales_dst, cb, sb) = if up {
                (&planes[0], &planes[1], up_c, up_s)
            } else {
                (&planes[2], &planes[3], down_c, down_s)
            };
            let temp = PackedWeight::upload(op, n, k, device)?;
            let alpha = calibrated_scale(temp.input_scale, temp.weight.scale2).map_err(|e| e.to_string())?;
            for (src, dst, bytes) in [(&temp.weight.codes, codes, cb), (&temp.weight.scales, scales_dst, sb)] {
                let words = bytes / 4;
                // SAFETY: src holds this operation's `bytes` (whole words); the
                // slot [index * words, (index + 1) * words) is inside dst.
                unsafe {
                    copy_words_kernel::launch_unchecked::<CudaRuntime>(
                        client,
                        CubeCount::new_1d(words.div_ceil(THREADS as usize) as u32),
                        CubeDim::new_1d(THREADS),
                        ArrayArg::from_raw_parts(src.clone(), words),
                        ArrayArg::from_raw_parts(dst.clone(), EXPERTS * words),
                        words,
                        index * words,
                    );
                }
            }
            let view = |h: &Handle, bytes: usize| h.clone().offset_start((index * bytes) as u64)
                .offset_end(((EXPERTS - 1 - index) * bytes) as u64);
            let weight = Nvfp4::from_parts(view(codes, cb), view(scales_dst, sb), temp.weight.scale2,
                n, k, DType::BF16, device.clone()).map_err(|e| e.to_string())?;
            let side = if up { 0 } else { 2 };
            scales[side].push(temp.input_scale);
            scales[side + 1].push(alpha);
            Ok(PackedWeight { weight, input_scale: temp.input_scale })
        })?;
        experts.push(pair);
    }
    let [up_codes, up_scales, down_codes, down_scales] = planes;
    let [up_input, up_alpha, down_input, down_alpha] =
        scales.map(|v| client.create_from_slice(f32::as_bytes(&v)));
    let one = |v: f32| client.create_from_slice(f32::as_bytes(&[v]));
    let (su, sd) = (shared[0], shared[1]);
    let su_alpha = calibrated_scale(su.input_scale, su.weight.scale2).map_err(|e| e.to_string())?;
    let sd_alpha = calibrated_scale(sd.input_scale, sd.weight.scale2).map_err(|e| e.to_string())?;
    Ok((experts, Bank { up_codes, up_scales, up_input, up_alpha, down_codes, down_scales, down_input, down_alpha,
        zero: client.create_from_slice(u32::as_bytes(&[0u32])),
        one: client.create_from_slice(u32::as_bytes(&[1u32])),
        shared_up_input: one(su.input_scale), shared_up_alpha: one(su_alpha),
        shared_down_input: one(sd.input_scale), shared_down_alpha: one(sd_alpha),
        rows: client.create_from_slice(u32::as_bytes(&(0..TOP_K as u32).collect::<Vec<_>>())),
        counts: client.create_from_slice(u32::as_bytes(&[TOP_K as u32])),
        batch_counts: client.create_from_slice(u32::as_bytes(&[TOP_K as u32; MAX_DEFERRED_BATCH])) }))
}

pub struct Moe {
    pub(super) weights: Arc<Weights>,
    limits: Limits,
    admission: Admission,
    // One in-flight recovery bit, not model history or a commit protocol. Set
    // before dispatch so an unwind/uncertain completion cannot silently start
    // another call; reset only drains and acknowledges the failure. Result
    // errors conservatively require that same explicit acknowledgement even
    // when the attempted final fence succeeded. Cross-layer commit is external.
    poisoned: bool,
    /// Decode (t == 1) runs the selected experts as grouped launches from the
    /// bank. Tests turn it off to compare against the per-expert tiles.
    pub(super) grouped_decode: bool,
    /// Test seam: overwrite every router logit with this value (NaN, Inf,
    /// equal values for ties, -1000 for zero weights) on BOTH the per-layer
    /// and the deferred path, after the router projection.
    #[cfg(test)]
    router_override: Option<f32>,
    /// Test seam: fail between the grouped up and down launches.
    #[cfg(test)]
    pub(super) fail_between_grouped: bool,
}

fn bytes(dims: &[usize], width: usize) -> Result<usize> {
    dims.iter()
        .try_fold(width, |n, &d| {
            n.checked_mul(d)
                .filter(|&v| d > 0 && v <= u32::MAX as usize)
        })
        .ok_or("MoE empty/overflowing or excessive u32 buffer extent".into())
}
fn packed_bytes(n: usize, k: usize) -> Result<usize> {
    let count = bytes(&[n, k], 1)?;
    if k % 64 != 0 || n % 8 != 0 {
        return Err("MoE packed MMA geometry unsupported".into());
    }
    count
        .checked_div(2)
        .and_then(|v| v.checked_add(count / 16))
        .and_then(|v| v.checked_add(4))
        .ok_or("MoE packed length overflow".into())
}
/// Four device planes; the two trailing global scales remain host scalars.
pub(super) fn expert_device_bytes() -> Result<usize> {
    packed_bytes(INTERMEDIATE, LATENT)?
        .checked_sub(4)
        .and_then(|n| n.checked_mul(2))
        .ok_or("MoE expert device byte overflow".into())
}
pub(super) fn admission(limits: Limits) -> Result<Admission> {
    let fixed_bytes = bytes(&[EXPERTS, HIDDEN], 2)?
        + bytes(&[EXPERTS], 4)?
        + 2 * bytes(&[HIDDEN, LATENT], 2)?
        + 2 * packed_bytes(HIDDEN, SHARED)?;
    let bank_bytes = expert_device_bytes()?
        .checked_mul(EXPERTS)
        .ok_or("MoE expert bank byte overflow")?;
    if fixed_bytes
        .checked_add(bank_bytes)
        .is_none_or(|n| n > limits.max_resident_bytes)
    {
        return Err("MoE fixed/expert-bank logical resident budget exceeded".into());
    }
    Ok(Admission {
        fixed_bytes,
        bank_bytes,
    })
}
fn finite_bf16(data: &[u8], n: usize, k: usize) -> Result<()> {
    if data.len() != bytes(&[n, k], 2)?
        || data
            .chunks_exact(2)
            .any(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 == 0x7f80)
    {
        return Err("MoE BF16 weight shape/nonfinite refusal".into());
    }
    Ok(())
}
fn validate_packed(op: &PackedOperation<'_>, n: usize, k: usize) -> Result<()> {
    if op.payload.len() != packed_bytes(n, k)? {
        return Err("MoE packed weight length mismatch".into());
    }
    let end = op.payload.len() - 4;
    let global = f32::from_le_bytes(op.payload[end..].try_into().unwrap());
    calibrated_scale(op.input_scale, global).map_err(|e| e.to_string())?;
    if op.payload[n * k / 2..end].iter().any(|v| v & 0x7f == 0x7f) {
        return Err("MoE nonfinite E4M3 block scale".into());
    }
    Ok(())
}
fn validate_fixed(w: &FixedOperands<'_>) -> Result<()> {
    if w.correction_bias.len() != EXPERTS || w.correction_bias.iter().any(|v| !v.is_finite()) {
        return Err("MoE correction bias must be finite F32[512]".into());
    }
    finite_bf16(w.router_bf16, EXPERTS, HIDDEN)?;
    finite_bf16(w.fc1_bf16, LATENT, HIDDEN)?;
    finite_bf16(w.fc2_bf16, HIDDEN, LATENT)?;
    validate_packed(&w.shared_up, SHARED, HIDDEN)?;
    validate_packed(&w.shared_down, HIDDEN, SHARED)
}

/// Read, validate and upload ONE pair at bank construction. Both operands
/// are validated before either upload. The uploader seam lets host tests
/// check query/validation/materialization without CUDA calls.
fn load_expert<P: ExpertProvider, W>(
    provider: &P,
    index: usize,
    mut upload: impl FnMut(&PackedOperation<'_>, usize, usize) -> Result<W>,
) -> Result<(W, W)> {
    provider.with_expert(index, |pair| {
        if pair.index != index {
            return Err("MoE selected expert index mismatch".into());
        }
        validate_packed(&pair.up, INTERMEDIATE, LATENT)?;
        validate_packed(&pair.down, LATENT, INTERMEDIATE)?;
        let up = upload(&pair.up, INTERMEDIATE, LATENT)?;
        Ok((up, upload(&pair.down, LATENT, INTERMEDIATE)?))
    })
}
/// Every expert in ascending ID order; the first failure stops the bank.
fn load_bank<P: ExpertProvider, W>(
    provider: &P,
    mut upload: impl FnMut(&PackedOperation<'_>, usize, usize) -> Result<W>,
) -> Result<Vec<(W, W)>> {
    (0..EXPERTS).map(|index| load_expert(provider, index, &mut upload)).collect()
}

pub(super) fn working_bytes(t: usize) -> Result<usize> {
    if !(1..=MAX_CHUNK).contains(&t) {
        return Err("MoE requires B1/T1..256".into());
    }
    let p = t.div_ceil(16) * 16;
    let mut sum = 0usize;
    let mut add = |dims: &[usize], width| -> Result<()> {
        sum = sum
            .checked_add(bytes(dims, width)?)
            .ok_or("MoE working sum overflow")?;
        Ok(())
    };
    // Existing BF16 hand MMA pads M; F32 outputs stay padded until narrowed.
    for (k, n) in [(HIDDEN, EXPERTS), (HIDDEN, LATENT), (LATENT, HIDDEN)] {
        add(&[p, k], 2)?;
        add(&[p, n], 4)?;
    }
    add(&[t, ROUTE_WIDTH], 4)?;
    add(&[t, LATENT], 2)?; // fc1 narrowed
    add(&[t, LATENT], 2)?; // one expert gather
    add(&[t], 4)?; // one expert index upload
    for (k, n) in [
        (LATENT, INTERMEDIATE),
        (INTERMEDIATE, LATENT),
        (HIDDEN, SHARED),
        (SHARED, HIDDEN),
    ] {
        // Quantized activation codes+scales; direct BF16 MMA output (no F32 slab).
        add(&[t, k / 16], 9)?;
        add(&[t, n], 2)?;
    }
    add(&[t, INTERMEDIATE], 2)?;
    add(&[t, SHARED], 2)?; // ReLU2
    add(&[t, TOP_K, LATENT], 2)?; // staged selected expert down rows
    add(&[t, TOP_K], 8)?;
    add(&[t], 4)?; // scatter weights/rows/counts
    add(&[t, LATENT], 6)?; // F32 scatter and BF16 combine
    add(&[t, HIDDEN], 4)?; // fc2 narrow and final BF16 branch sum
    add(&[t], 4)?; // final finite flags
    Ok(sum)
}

fn fence(client: &ComputeClient<CudaRuntime>) -> Result<()> {
    cubecl::future::block_on(client.sync()).map_err(|e| format!("MoE CUDA completion: {e:?}"))
}
/// Free the host copies that this thread's uploads left queued, then fence.
/// create_from_slice copies each plane to a host buffer, and the stream's drop
/// queue keeps it until a flush. A flush frees only the batch of the PREVIOUS
/// flush (after syncing that batch's fence) and queues the current one, so
/// the second flush frees everything uploaded before the first. sync() never
/// flushes, and a load launches no kernels, so without this every uploaded
/// byte would stay in host memory until loading ends. The fence observes
/// completion and any queued upload error.
pub(super) fn release_uploads(
    client: &ComputeClient<CudaRuntime>,
) -> std::result::Result<(), cubecl::server::ServerError> {
    client.flush()?;
    client.flush()?;
    cubecl::future::block_on(client.sync())
}
/// After a failed upload whose owners are already dropped: drain, free the
/// host copies, and give back the device memory, so a refused load holds
/// nothing. The first drain may only report the stream's queued error; the
/// second then completes. The caller keeps its original error.
pub(super) fn abandon_uploads(client: &ComputeClient<CudaRuntime>) {
    if release_uploads(client).is_err() {
        let _ = release_uploads(client);
    }
    client.memory_cleanup();
    trim_host_heap();
}
/// Return freed host memory to the system. glibc keeps the freed ~1.4 MB
/// upload copies in its heap for reuse; once loading ends nothing reuses them.
pub(super) fn trim_host_heap() {
    // SAFETY: malloc_trim only gives back memory the allocator holds free.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}
fn finish<T>(result: Result<T>, completion: Result<()>) -> Result<T> {
    match (result, completion) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(fence)) => Err(format!("{error}; additionally {fence}")),
    }
}

impl Moe {
    /// Upload the fixed operands, then every expert pair from `provider` in
    /// ascending ID order, and fence. Completion (or the first queued upload
    /// error) is observed here, so the bank is resident before this returns.
    /// The provider is not retained: no later call can read or upload experts.
    pub fn upload<P: ExpertProvider>(
        device: CudaDevice,
        source: SourceBinding,
        fixed: FixedOperands<'_>,
        provider: &P,
        limits: Limits,
    ) -> Result<Self> {
        let admission = admission(limits)?;
        if provider.source() != source {
            return Err("MoE provider/source binding mismatch".into());
        }
        validate_fixed(&fixed)?; // All host geometry/finite/scale checks precede upload.
        let client = CudaRuntime::client(&device);
        let fixed_operations = [
            fixed.operations[0],
            fixed.operations[1],
            fixed.operations[2],
            fixed.operations[3],
            fixed.shared_up.operation,
            fixed.shared_down.operation,
        ];
        let uploaded = (|| -> Result<Weights> {
            let shared_up = PackedWeight::upload(&fixed.shared_up, SHARED, HIDDEN, &device)?;
            let shared_down = PackedWeight::upload(&fixed.shared_down, HIDDEN, SHARED, &device)?;
            let (experts, bank) = upload_bank(provider, &client, &device, [&shared_up, &shared_down])?;
            let weights = Weights {
                source,
                fixed_operations,
                router: client.create_from_slice(fixed.router_bf16),
                bias: client.create_from_slice(f32::as_bytes(fixed.correction_bias)),
                fc1: client.create_from_slice(fixed.fc1_bf16),
                fc2: client.create_from_slice(fixed.fc2_bf16),
                shared_up,
                shared_down,
                experts,
                bank,
                client: client.clone(),
                device,
            };
            // Bounds the host copies to one layer's uploads, and surfaces any
            // queued upload error before the owner escapes.
            release_uploads(&client).map_err(|e| format!("MoE CUDA completion: {e:?}"))?;
            Ok(weights)
        })();
        match uploaded {
            Ok(weights) => Ok(Self { weights: Arc::new(weights), limits, admission, poisoned: false, grouped_decode: true,
                #[cfg(test)] router_override: None, #[cfg(test)] fail_between_grouped: false }),
            // Every owner made above is already dropped.
            Err(error) => {
                abandon_uploads(&client);
                Err(error)
            }
        }
    }
    /// New private recovery state over the SAME resident operands and bank.
    /// No source payload is read or uploaded here.
    pub(super) fn from_weights(weights: Arc<Weights>, limits: Limits) -> Result<Self> {
        let admission = admission(limits)?;
        Ok(Self { weights, limits, admission, poisoned: false, grouped_decode: true,
            #[cfg(test)] router_override: None, #[cfg(test)] fail_between_grouped: false })
    }
    pub fn source(&self) -> SourceBinding {
        self.weights.source
    }
    pub fn fixed_operations(&self) -> [Id; 6] {
        self.weights.fixed_operations
    }
    pub fn admission(&self) -> Admission {
        self.admission
    }
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }
    pub fn invalidate(&mut self) {
        self.poisoned = true;
    }
    /// Drain uncertain work and clear the recovery bit. There is no MoE token
    /// history to clear; the resident weights are unchanged. The owning hybrid
    /// decides how to recover its separate attention/Mamba state.
    pub fn reset(&mut self) -> Result<()> {
        self.poisoned = true;
        fence(&self.weights.client)?;
        self.poisoned = false;
        Ok(())
    }
    fn tensor(&self, h: Handle, t: usize, n: usize, dtype: DType) -> CudaTensor {
        CudaTensor::new_contiguous(
            self.weights.client.clone(),
            self.weights.device.clone(),
            [1, t, n].into(),
            h,
            dtype,
        )
    }
    fn preflight(&self, x: &CudaTensor) -> Result<(usize, usize)> {
        if self.poisoned {
            return Err("MoE poisoned; successful drain/reset required".into());
        }
        self.check_input(x)
    }
    fn check_input(&self, x: &CudaTensor) -> Result<(usize, usize)> {
        let dims = x.meta.shape().as_slice();
        if dims.len() != 3
            || dims[0] != 1
            || dims[2] != HIDDEN
            || x.dtype != DType::BF16
            || x.qparams.is_some()
            || x.device != self.weights.device
            || !std::ptr::eq(x.client.properties(), self.weights.client.properties())
        {
            return Err("MoE expects BF16[1,T,4096] on its bound client/device".into());
        }
        let t = dims[1];
        let working = working_bytes(t)?;
        if working > self.limits.max_working_bytes {
            return Err("MoE working-byte budget exceeded".into());
        }
        let required = bytes(dims, 2)? as u64;
        let s = x.handle.offset_start.unwrap_or(0);
        let e = x.handle.offset_end.unwrap_or(0);
        if s != 0
            || s.checked_add(e).is_none_or(|v| v > x.handle.size())
            || x.handle.size() - s - e < required
            || x.meta.strides().len() != 3
            || x.meta.strides()[2] != 1
            || (t > 1 && x.meta.strides()[1] != HIDDEN)
        {
            return Err("MoE requires a covered contiguous aligned base allocation".into());
        }
        Ok((t, working))
    }
    fn linear(&self, x: &CudaTensor, weight: &Handle, k: usize, n: usize) -> CudaTensor {
        let t = x.meta.shape().as_slice()[1];
        if t == 1 && n % bf16gemm::NTILE == 0 && k % (bf16gemm::KTILE * bf16gemm::ROW_UNROLL) == 0
            && x.handle.offset_start.unwrap_or(0) == 0
        {
            // Decode: the one-row kernel, byte-identical to row 0 below.
            let out = bf16gemm::bf16_linear_row_launch(&self.weights.client, &x.handle, weight, k, n);
            return self.tensor(out, 1, n, DType::F32);
        }
        let p = t.div_ceil(16) * 16;
        let padded = bf16gemm::pad_bf16_launch(&self.weights.client, &x.handle, t * k, p * k);
        let out = bf16gemm::bf16_linear_launch(&self.weights.client, &padded, weight, p, k, n);
        self.tensor(out, t, n, DType::F32)
    }
    fn narrow(&self, x: &CudaTensor) -> CudaTensor {
        let s = x.meta.shape().as_slice();
        let out = bf16gemm::to_bf16_launch(&self.weights.client, &x.handle, s[1] * s[2], s[1] * s[2]);
        self.tensor(out, s[1], s[2], DType::BF16)
    }
    fn relu2(&self, x: &CudaTensor) -> CudaTensor {
        let s = x.meta.shape().as_slice();
        let count = s[1] * s[2];
        let out = self.weights.client.empty(count * 2);
        unsafe {
            relu2_kernel::launch_unchecked::<CudaRuntime>(
                &self.weights.client,
                CubeCount::new_1d(count.div_ceil(THREADS as usize) as u32),
                CubeDim::new_1d(THREADS),
                ArrayArg::from_raw_parts(x.handle.clone(), count),
                ArrayArg::from_raw_parts(out.clone(), count),
                count,
            );
        }
        self.tensor(out, s[1], s[2], DType::BF16)
    }

    /// Fully fenced mixer output. Input is immutable. Preflight refusals leave
    /// this owner usable; any later error keeps it poisoned until reset. The
    /// outer hybrid owns common attended-count publication, not GPU rollback.
    pub fn forward(&mut self, x: &CudaTensor) -> Result<Output> {
        self.forward_observed(x, &mut |_, _| Ok(()))
    }
    // Private diagnostic hook: tests save actual native stages for independent
    // GPU comparison. Production does no stage readback/copy through this hook.
    fn forward_observed(
        &mut self,
        x: &CudaTensor,
        observe: &mut impl FnMut(&str, &CudaTensor) -> Result<()>,
    ) -> Result<Output> {
        self.forward_inner(
            x,
            observe,
            #[cfg(feature = "nemotron-timing")]
            None,
        )
    }

    #[cfg(feature = "nemotron-timing")]
    pub(super) fn forward_timed(&mut self, x: &CudaTensor, timing: &mut Timings) -> Result<Output> {
        self.forward_inner(x, &mut |_, _| Ok(()), Some(timing))
    }

    fn forward_inner(
        &mut self,
        x: &CudaTensor,
        observe: &mut impl FnMut(&str, &CudaTensor) -> Result<()>,
        #[cfg(feature = "nemotron-timing")] mut timing: Option<&mut Timings>,
    ) -> Result<Output> {
        let (t, working) = self.preflight(x)?;
        self.poisoned = true;
        #[cfg(feature = "nemotron-timing")]
        let started = host_timing::clock(timing.as_deref());
        let result = self.run(
            x,
            t,
            working,
            observe,
            #[cfg(feature = "nemotron-timing")]
            timing.as_deref_mut(),
        );
        #[cfg(feature = "nemotron-timing")]
        let fence_started = host_timing::clock(timing.as_deref());
        let completion = fence(&self.weights.client);
        #[cfg(feature = "nemotron-timing")]
        host_timing::record(
            timing.as_deref_mut(),
            Phase::MixerFence,
            fence_started,
            0,
            completion.is_ok(),
        );
        let result = finish(result, completion);
        if result.is_ok() {
            self.poisoned = false;
        }
        #[cfg(feature = "nemotron-timing")]
        host_timing::record(timing, Phase::Mixer, started, 0, result.is_ok());
        result
    }

    fn run(
        &mut self,
        x: &CudaTensor,
        t: usize,
        working: usize,
        observe: &mut impl FnMut(&str, &CudaTensor) -> Result<()>,
        #[cfg(feature = "nemotron-timing")] mut timing: Option<&mut Timings>,
    ) -> Result<Output> {
        let (routing, latent) = self.route_tile(x, t, observe, None)?;
        let schedule = Schedule::new(&routing)?;
        let selected = if t == 1 && self.grouped_decode {
            self.grouped_experts(&routing, &latent)?
        } else {
            self.expert_tiles(&schedule, &latent, t, observe,
                #[cfg(feature = "nemotron-timing")] timing.as_deref_mut())?
        };
        let weights = self.weights
            .client
            .create_from_slice(f32::as_bytes(&schedule.weights));
        let row_ids = self.weights
            .client
            .create_from_slice(u32::as_bytes(&schedule.token_rows));
        let counts = vec![TOP_K as u32; t];
        let counts = self.weights.client.create_from_slice(u32::as_bytes(&counts));
        let combined = moegroup::scatter_weighted_bf16(
            &self.weights.client,
            &selected,
            &weights,
            &row_ids,
            &counts,
            t * TOP_K,
            t,
            LATENT,
            TOP_K,
        );
        let combined = self.tensor(combined, t, LATENT, DType::F32);
        observe("combined_f32", &combined)?;
        let combined = self.narrow(&combined);
        observe("combined_bf16", &combined)?;
        let values = self.finish_tile(x, &combined, t, observe, None)?;
        Ok(Output {
            values,
            routing,
            working_bytes: working,
        })
    }

    /// The per-expert tiles (any t): each selected expert's rows gathered,
    /// projected and staged into the selected slab in ascending expert order.
    fn expert_tiles(
        &self,
        schedule: &Schedule,
        latent: &CudaTensor,
        t: usize,
        observe: &mut impl FnMut(&str, &CudaTensor) -> Result<()>,
        #[cfg(feature = "nemotron-timing")] mut timing: Option<&mut Timings>,
    ) -> Result<Handle> {
        let selected = self.weights.client.empty(t * TOP_K * LATENT * 2);
        for (index, rows) in schedule.by_expert.iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            #[cfg(feature = "nemotron-timing")]
            let selected_started = host_timing::clock(timing.as_deref());
            // This immediate closure only collects Result returns for timing;
            // the existing per-expert and final fences remain on the same paths.
            let selected_result = (|| -> Result<()> {
                #[cfg(feature = "nemotron-timing")]
                let enqueue_started = host_timing::clock(timing.as_deref());
                let result = (|| {
                    let idx: Vec<i32> = rows.iter().map(|&(token, _)| token as i32).collect();
                    let idx = self.weights.client.create_from_slice(i32::as_bytes(&idx));
                    let gathered = moegroup::gather_grouped_bf16_from_bf16(
                        &self.weights.client,
                        &latent.handle,
                        &idx,
                        t,
                        rows.len(),
                        LATENT,
                    );
                    let gathered = self.tensor(gathered, rows.len(), LATENT, DType::BF16);
                    let (high, active, low) = self.project_expert(index, &gathered, None)?;
                    observe(&format!("expert{index}_input"), &gathered)?;
                    observe(&format!("expert{index}_up"), &high)?;
                    observe(&format!("expert{index}_relu2"), &active)?;
                    observe(&format!("expert{index}_down"), &low)?;
                    let len = rows.len() * LATENT;
                    unsafe {
                        copy_kernel::launch_unchecked::<CudaRuntime>(
                            &self.weights.client,
                            CubeCount::new_1d(len.div_ceil(THREADS as usize) as u32),
                            CubeDim::new_1d(THREADS),
                            ArrayArg::from_raw_parts(low.handle.clone(), len),
                            ArrayArg::from_raw_parts(selected.clone(), t * TOP_K * LATENT),
                            len,
                            schedule.offsets[index] * LATENT,
                        );
                    }
                    Ok(())
                })();
                #[cfg(feature = "nemotron-timing")]
                host_timing::record(
                    timing.as_deref_mut(),
                    Phase::Enqueue,
                    enqueue_started,
                    0,
                    result.is_ok(),
                );
                // No per-expert fence: the bank is resident, so an expert tile
                // only reads device memory and its scratch is reused in stream
                // order (one stream), never concurrently live. The mixer fence
                // in forward_inner still observes every expert's completion
                // before this call returns, and any queued failure there.
                result
            })();
            #[cfg(feature = "nemotron-timing")]
            host_timing::record(
                timing.as_deref_mut(),
                Phase::Selected,
                selected_started,
                0,
                selected_result.is_ok(),
            );
            selected_result?;
        }
        Ok(selected)
    }

    /// Decode (t == 1): all TOP_K selected experts in two grouped W4A4
    /// launches per side from the contiguous bank. Groups are in ascending
    /// expert ID, the same slot order as `Schedule` gives a one-token tile, so
    /// the slab feeds the unchanged weighted scatter. Per expert the
    /// arithmetic is exactly the per-expert tile's (same quantization, same
    /// block-scaled MMA, same f32 epilogue product).
    fn grouped_experts(&self, routing: &Routing, latent: &CudaTensor) -> Result<Handle> {
        let client = &self.weights.client;
        let mut ids: Vec<u32> = routing.ids[..TOP_K].iter().map(|&e| e as u32).collect();
        ids.sort_unstable();
        if ids.windows(2).any(|p| p[0] == p[1]) || ids.iter().any(|&e| e as usize >= EXPERTS) {
            return Err("MoE grouped decode needs distinct in-range expert IDs".into());
        }
        let ids = client.create_from_slice(u32::as_bytes(&ids));
        // forward() fences before returning, so these may go at its end.
        self.grouped_experts_on(&ids, latent, &mut Vec::new())
    }

    /// Keep a raw handle a queued launch uses, as a byte tensor.
    fn keep_one(&self, held: &mut Vec<CudaTensor>, h: Handle) {
        let bytes = h.size_in_used() as usize;
        held.push(self.tensor(h, 1, bytes, DType::U8));
    }
    fn keep(&self, held: &mut Vec<CudaTensor>, handles: Vec<Handle>) {
        for h in handles {
            self.keep_one(held, h);
        }
    }
    fn linear_rows(
        &self,
        x: &CudaTensor,
        weight: &Handle,
        k: usize,
        n: usize,
        held: &mut Vec<CudaTensor>,
    ) -> CudaTensor {
        let t = x.meta.shape().as_slice()[1];
        let out = if (1..=MAX_DEFERRED_BATCH).contains(&t)
            && n % bf16gemm::NTILE == 0
            && k % (bf16gemm::KTILE * bf16gemm::ROW_UNROLL) == 0
            && x.handle.offset_start.unwrap_or(0) == 0
        {
            bf16gemm::bf16_linear_rows_launch(&self.weights.client, &x.handle, weight, t, k, n)
        } else {
            let p = t.div_ceil(16) * 16;
            let padded = bf16gemm::pad_bf16_launch(&self.weights.client, &x.handle, t * k, p * k);
            self.keep_one(held, padded.clone());
            bf16gemm::bf16_linear_launch(&self.weights.client, &padded, weight, p, k, n)
        };
        let tensor = self.tensor(out, t, n, DType::F32);
        held.push(tensor.clone());
        tensor
    }

    /// The grouped decode experts for ascending, distinct, in-range device
    /// expert IDs `ids` (TOP_K of them); `held` keeps the intermediates.
    /// Every buffer a queued launch reads or writes is pushed to `held` the
    /// moment it exists, so an error or unwind between the launches cannot
    /// free one before the caller settles the queue.
    fn grouped_experts_on(&self, ids: &Handle, latent: &CudaTensor,
        held: &mut Vec<CudaTensor>) -> Result<Handle>
    {
        let client = &self.weights.client;
        let b = &self.weights.bank;
        let up = GroupedBank { codes: &b.up_codes, scales: &b.up_scales, input_scale: &b.up_input,
            alpha: &b.up_alpha, experts: EXPERTS, n: INTERMEDIATE, k: LATENT };
        let down = GroupedBank { codes: &b.down_codes, scales: &b.down_scales, input_scale: &b.down_input,
            alpha: &b.down_alpha, experts: EXPERTS, n: LATENT, k: INTERMEDIATE };
        let mut retain = Vec::new();
        let high = nvfp4_gemm::w4a4_grouped_bf16(client, &latent.handle, false, ids, TOP_K, &up, &mut retain);
        self.keep(held, std::mem::take(&mut retain));
        let high = self.tensor(high.map_err(|e| e.to_string())?, TOP_K, INTERMEDIATE, DType::BF16);
        held.push(high.clone());
        let active = self.relu2(&high);
        held.push(active.clone());
        #[cfg(test)]
        if self.fail_between_grouped {
            return Err("injected failure between the grouped expert launches".into());
        }
        let low = nvfp4_gemm::w4a4_grouped_bf16(client, &active.handle, true, ids, TOP_K, &down, &mut retain);
        self.keep(held, retain);
        let low = low.map_err(|e| e.to_string())?;
        held.push(self.tensor(low.clone(), TOP_K, LATENT, DType::BF16));
        Ok(low)
    }

    /// Decode (t == 1) with no host synchronisation at all: the route stays on
    /// the device (`schedule_kernel` turns the route record into ascending
    /// IDs and their weights, exactly the slot order and weights `Schedule`
    /// gives a one-token tile), the experts and shared expert run grouped, and
    /// the route record and the finite flag are written into the caller's
    /// `slot` (route record at word 0, flag at word ROUTE_WIDTH) for ONE
    /// readback per token, checked there by [`check_deferred`]. Every
    /// intermediate is pushed to `held`. The owner stays poisoned: only
    /// [`Moe::complete_deferred`], after the caller's fence and check, clears
    /// it. Values are byte-identical to `forward` on the same row.
    pub(super) fn forward_deferred(&mut self, x: &CudaTensor, slot: &Handle,
        held: &mut Vec<CudaTensor>) -> Result<CudaTensor>
    {
        let (t, _) = self.preflight(x)?;
        if t != 1 || !self.grouped_decode || x.handle.offset_start.unwrap_or(0) != 0 {
            return Err("deferred MoE takes one zero-offset token on the grouped path".into());
        }
        self.poisoned = true;
        let client = &self.weights.client;
        let route = slot.clone().offset_end(slot.size_in_used() - (ROUTE_WIDTH * 4) as u64);
        let flag = slot.clone().offset_start((ROUTE_WIDTH * 4) as u64);
        let logits = self.linear(x, &self.weights.router, HIDDEN, EXPERTS);
        #[cfg(test)]
        self.override_router(&logits, 1);
        held.push(logits.clone());
        // SAFETY: as route_tile with t = 1; `route` is ROUTE_WIDTH words of slot.
        unsafe {
            route_kernel::launch_unchecked::<CudaRuntime>(
                client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(EXPERTS as u32),
                ArrayArg::from_raw_parts(x.handle.clone(), HIDDEN),
                ArrayArg::from_raw_parts(logits.handle.clone(), EXPERTS),
                ArrayArg::from_raw_parts(self.weights.bias.clone(), EXPERTS),
                ArrayArg::from_raw_parts(route.clone(), ROUTE_WIDTH),
            );
        }
        let ids = client.empty(TOP_K * 4);
        held.push(self.tensor(ids.clone(), 1, TOP_K, DType::U32));
        let weights = client.empty(TOP_K * 4);
        held.push(self.tensor(weights.clone(), 1, TOP_K, DType::F32));
        // SAFETY: one unit reads the ROUTE_WIDTH-word record and writes TOP_K
        // IDs and weights into fresh buffers.
        unsafe {
            schedule_kernel::launch_unchecked::<CudaRuntime>(
                client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(1),
                ArrayArg::from_raw_parts(route.clone(), ROUTE_WIDTH),
                ArrayArg::from_raw_parts(ids.clone(), TOP_K),
                ArrayArg::from_raw_parts(weights.clone(), TOP_K),
            );
        }
        let latent_f32 = self.linear(x, &self.weights.fc1, HIDDEN, LATENT);
        held.push(latent_f32.clone());
        let latent = self.narrow(&latent_f32);
        held.push(latent.clone());
        let selected = self.grouped_experts_on(&ids, &latent, held)?;
        let b = &self.weights.bank;
        let combined = moegroup::scatter_weighted_bf16(client, &selected, &weights, &b.rows,
            &b.counts, TOP_K, 1, LATENT, TOP_K);
        let combined = self.tensor(combined, 1, LATENT, DType::F32);
        held.push(combined.clone());
        let combined = self.narrow(&combined);
        held.push(combined.clone());
        let expanded_f32 = self.linear(&combined, &self.weights.fc2, LATENT, HIDDEN);
        held.push(expanded_f32.clone());
        let expanded = self.narrow(&expanded_f32);
        held.push(expanded.clone());
        let (_up, _active, shared) = self.shared_decode(x, held)?;
        let out = self.sum_tile(&expanded, &shared, 1, &flag);
        let values = self.tensor(out, 1, HIDDEN, DType::BF16);
        held.push(values.clone());
        Ok(values)
    }

    /// Multi-session grouped decode (`1 <= N <= MAX_DEFERRED_BATCH`) with zero
    /// host synchronization: routes all `N` rows on device, compacts active
    /// experts via `schedule_batch_kernel`, runs multi-row grouped W4A4 up/down
    /// over `max_groups = (N * TOP_K).min(EXPERTS)` (loading each active
    /// expert's weight slab once per K-step for all `1..=16` rows in its
    /// group), scatters in canonical ascending expert order, runs batched
    /// `fc2` and shared expert, and writes route records into `routes_slot`
    /// and finite flags into `flags_slot` for post-step [`check_deferred_batch`].
    /// Every transient device buffer is pushed into `held` BEFORE any kernel
    /// reading or writing it is launched. Every participating `Moe` stays
    /// poisoned until [`Moe::complete_deferred`] after the step fence and check.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_deferred_batch(
        moes: &mut [&mut Moe],
        x: &CudaTensor,
        routes_slot: &Handle,
        flags_slot: &Handle,
        n_rows_handle: &Handle,
        held: &mut Vec<CudaTensor>,
    ) -> Result<CudaTensor> {
        let n = moes.len();
        if !(1..=MAX_DEFERRED_BATCH).contains(&n) {
            return Err("deferred batch MoE requires 1..=16 sessions".into());
        }
        let weights = moes[0].weights.clone();
        for m in moes.iter() {
            if !Arc::ptr_eq(&m.weights, &weights) {
                return Err("deferred batch MoE requires identical weight bank".into());
            }
            if m.poisoned {
                return Err("MoE poisoned; successful drain/reset required".into());
            }
            if !m.grouped_decode {
                return Err("deferred batch MoE requires grouped_decode enabled".into());
            }
        }
        let (t, _) = moes[0].check_input(x)?;
        if t != n || x.handle.offset_start.unwrap_or(0) != 0 {
            return Err("deferred batch MoE expects zero-offset BF16[1,N,4096]".into());
        }
        for m in moes.iter_mut() {
            m.poisoned = true;
        }
        let m0 = &*moes[0];
        let client = &weights.client;
        let b = &weights.bank;
        let total_slots = n * TOP_K;
        let max_groups = total_slots.min(EXPERTS);

        let logits = m0.linear_rows(x, &weights.router, HIDDEN, EXPERTS, held);
        #[cfg(test)]
        for (row, m) in moes.iter().enumerate() {
            if let Some(value) = m.router_override {
                let values = vec![value; EXPERTS];
                let src = client.create_from_slice(f32::as_bytes(&values));
                m0.keep_one(held, src.clone());
                unsafe {
                    copy_words_kernel::launch_unchecked::<CudaRuntime>(
                        client,
                        CubeCount::new_1d(1),
                        CubeDim::new_1d(EXPERTS as u32),
                        ArrayArg::from_raw_parts(src, EXPERTS),
                        ArrayArg::from_raw_parts(logits.handle.clone(), n * EXPERTS),
                        EXPERTS,
                        row * EXPERTS,
                    );
                }
            }
        }
        // SAFETY: x is [1, n, HIDDEN], logits is [1, n, EXPERTS], routes_slot
        // covers n * ROUTE_WIDTH f32 elements.
        unsafe {
            route_kernel::launch_unchecked::<CudaRuntime>(
                client,
                CubeCount::new_1d(n as u32),
                CubeDim::new_1d(EXPERTS as u32),
                ArrayArg::from_raw_parts(x.handle.clone(), n * HIDDEN),
                ArrayArg::from_raw_parts(logits.handle.clone(), n * EXPERTS),
                ArrayArg::from_raw_parts(weights.bias.clone(), EXPERTS),
                ArrayArg::from_raw_parts(routes_slot.clone(), n * ROUTE_WIDTH),
            );
        }

        let active_count = client.empty(4);
        m0.keep_one(held, active_count.clone());
        let group_expert = client.empty(max_groups * 4);
        m0.keep_one(held, group_expert.clone());
        let group_offset = client.empty(max_groups * 4);
        m0.keep_one(held, group_offset.clone());
        let group_len = client.empty(max_groups * 4);
        m0.keep_one(held, group_len.clone());
        let slot_token = client.empty(total_slots * 4);
        m0.keep_one(held, slot_token.clone());
        let slot_expert = client.empty(total_slots * 4);
        m0.keep_one(held, slot_expert.clone());
        let slot_weight = client.empty(total_slots * 4);
        m0.keep_one(held, slot_weight.clone());
        let tok_rows = client.empty(total_slots * 4);
        m0.keep_one(held, tok_rows.clone());
        // SAFETY: one cube of EXPERTS threads reads n * ROUTE_WIDTH records and
        // populates all group and flat-slot schedule arrays in bounds.
        unsafe {
            schedule_batch_kernel::launch_unchecked::<CudaRuntime>(
                client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(EXPERTS as u32),
                ArrayArg::from_raw_parts(routes_slot.clone(), n * ROUTE_WIDTH),
                ArrayArg::from_raw_parts(active_count.clone(), 1),
                ArrayArg::from_raw_parts(group_expert.clone(), max_groups),
                ArrayArg::from_raw_parts(group_offset.clone(), max_groups),
                ArrayArg::from_raw_parts(group_len.clone(), max_groups),
                ArrayArg::from_raw_parts(slot_token.clone(), total_slots),
                ArrayArg::from_raw_parts(slot_expert.clone(), total_slots),
                ArrayArg::from_raw_parts(slot_weight.clone(), total_slots),
                ArrayArg::from_raw_parts(tok_rows.clone(), total_slots),
                n,
            );
        }

        let latent_f32 = m0.linear_rows(x, &weights.fc1, HIDDEN, LATENT, held);
        let latent = m0.narrow(&latent_f32);
        held.push(latent.clone());

        let plan = GroupedBatchPlan {
            active_count: &active_count,
            group_expert: &group_expert,
            group_offset: &group_offset,
            group_len: &group_len,
            slot_src: &slot_token,
            slot_expert: &slot_expert,
            max_groups,
            total_slots,
        };
        let up = GroupedBank {
            codes: &b.up_codes,
            scales: &b.up_scales,
            input_scale: &b.up_input,
            alpha: &b.up_alpha,
            experts: EXPERTS,
            n: INTERMEDIATE,
            k: LATENT,
        };
        let down = GroupedBank {
            codes: &b.down_codes,
            scales: &b.down_scales,
            input_scale: &b.down_input,
            alpha: &b.down_alpha,
            experts: EXPERTS,
            n: LATENT,
            k: INTERMEDIATE,
        };
        let high = nvfp4_gemm::w4a4_grouped_batch_bf16(
            client,
            &latent.handle,
            n,
            false,
            &plan,
            &up,
            |h| m0.keep_one(held, h),
        )
        .map_err(|e| e.to_string())?;
        let high = m0.tensor(high, total_slots, INTERMEDIATE, DType::BF16);
        let active = m0.relu2(&high);
        held.push(active.clone());
        #[cfg(test)]
        if moes.iter().any(|m| m.fail_between_grouped) {
            return Err("injected failure between the grouped expert launches".into());
        }
        let low = nvfp4_gemm::w4a4_grouped_batch_bf16(
            client,
            &active.handle,
            total_slots,
            true,
            &plan,
            &down,
            |h| m0.keep_one(held, h),
        )
        .map_err(|e| e.to_string())?;

        let combined = moegroup::scatter_weighted_bf16(
            client,
            &low,
            &slot_weight,
            &tok_rows,
            &b.batch_counts,
            total_slots,
            n,
            LATENT,
            TOP_K,
        );
        let combined = m0.tensor(combined, n, LATENT, DType::F32);
        held.push(combined.clone());
        let combined = m0.narrow(&combined);
        held.push(combined.clone());

        let expanded_f32 = m0.linear_rows(&combined, &weights.fc2, LATENT, HIDDEN, held);
        let expanded = m0.narrow(&expanded_f32);
        held.push(expanded.clone());

        let (su, sd) = (&weights.shared_up.weight, &weights.shared_down.weight);
        let shared_up_bank = GroupedBank {
            codes: &su.codes,
            scales: &su.scales,
            input_scale: &b.shared_up_input,
            alpha: &b.shared_up_alpha,
            experts: 1,
            n: SHARED,
            k: HIDDEN,
        };
        let shared_down_bank = GroupedBank {
            codes: &sd.codes,
            scales: &sd.scales,
            input_scale: &b.shared_down_input,
            alpha: &b.shared_down_alpha,
            experts: 1,
            n: HIDDEN,
            k: SHARED,
        };
        let shared_high = nvfp4_gemm::w4a4_staged_rows_bf16(
            client,
            &x.handle,
            n,
            n_rows_handle,
            &b.one,
            &b.zero,
            weights.shared_up.input_scale,
            &shared_up_bank,
            |h| m0.keep_one(held, h),
        )
        .map_err(|e| e.to_string())?;
        let shared_high = m0.tensor(shared_high, n, SHARED, DType::BF16);
        let shared_active = m0.relu2(&shared_high);
        held.push(shared_active.clone());
        let shared = nvfp4_gemm::w4a4_staged_rows_bf16(
            client,
            &shared_active.handle,
            n,
            n_rows_handle,
            &b.one,
            &b.zero,
            weights.shared_down.input_scale,
            &shared_down_bank,
            |h| m0.keep_one(held, h),
        )
        .map_err(|e| e.to_string())?;
        let shared = m0.tensor(shared, n, HIDDEN, DType::BF16);

        let out = m0.sum_tile(&expanded, &shared, n, flags_slot);
        let values = m0.tensor(out, n, HIDDEN, DType::BF16);
        held.push(values.clone());
        Ok(values)
    }

    /// After the caller's fence and a successful [`check_deferred`] of this
    /// layer's slot: the deferred call is complete and the owner usable.
    pub(super) fn complete_deferred(&mut self) {
        self.poisoned = false;
    }

    #[cfg(test)]
    pub(super) fn set_router_override(&mut self, value: Option<f32>) {
        self.router_override = value;
    }
    #[cfg(test)]
    fn override_router(&self, logits: &CudaTensor, t: usize) {
        if let Some(value) = self.router_override {
            let client = &self.weights.client;
            let values = vec![value; t * EXPERTS];
            unsafe {
                copy_words_kernel::launch_unchecked::<CudaRuntime>(client,
                    CubeCount::new_1d(t as u32), CubeDim::new_1d(EXPERTS as u32),
                    ArrayArg::from_raw_parts(client.create_from_slice(f32::as_bytes(&values)), t * EXPERTS),
                    ArrayArg::from_raw_parts(logits.handle.clone(), t * EXPERTS), t * EXPERTS, 0);
            }
        }
    }

    /// Decode (t == 1): the shared expert's two projections as one-group
    /// launches of the staged grouped W4A4 kernel over a one-expert bank (the
    /// shared weight's own planes), byte-identical to `project_w4a4_scaled`
    /// on that row. Returns (up, ReLU2, down).
    fn shared_decode(&self, x: &CudaTensor, held: &mut Vec<CudaTensor>)
        -> Result<(CudaTensor, CudaTensor, CudaTensor)>
    {
        let client = &self.weights.client;
        let b = &self.weights.bank;
        let (su, sd) = (&self.weights.shared_up.weight, &self.weights.shared_down.weight);
        let up = GroupedBank { codes: &su.codes, scales: &su.scales, input_scale: &b.shared_up_input,
            alpha: &b.shared_up_alpha, experts: 1, n: SHARED, k: HIDDEN };
        let down = GroupedBank { codes: &sd.codes, scales: &sd.scales, input_scale: &b.shared_down_input,
            alpha: &b.shared_down_alpha, experts: 1, n: HIDDEN, k: SHARED };
        let mut retain = Vec::new();
        let high = nvfp4_gemm::w4a4_grouped_bf16(client, &x.handle, false, &b.zero, 1, &up, &mut retain);
        self.keep(held, std::mem::take(&mut retain));
        let high = self.tensor(high.map_err(|e| e.to_string())?, 1, SHARED, DType::BF16);
        held.push(high.clone());
        let active = self.relu2(&high);
        held.push(active.clone());
        let low = nvfp4_gemm::w4a4_grouped_bf16(client, &active.handle, true, &b.zero, 1, &down, &mut retain);
        self.keep(held, retain);
        let low = self.tensor(low.map_err(|e| e.to_string())?, 1, HIDDEN, DType::BF16);
        held.push(low.clone());
        Ok((high, active, low))
    }

    fn route_tile(&self, x: &CudaTensor, t: usize,
        observe: &mut impl FnMut(&str, &CudaTensor) -> Result<()>,
        mut held: Option<&mut Vec<CudaTensor>>) -> Result<(Routing, CudaTensor)>
    {
        let mut hold = |value: &CudaTensor| {
            if let Some(held) = held.as_deref_mut() { held.push(value.clone()); }
        };
        let logits = self.linear(x, &self.weights.router, HIDDEN, EXPERTS);
        #[cfg(test)]
        self.override_router(&logits, t);
        hold(&logits);
        let route = self.weights.client.empty(t * ROUTE_WIDTH * 4);
        hold(&self.tensor(route.clone(), t, ROUTE_WIDTH, DType::F32));
        unsafe {
            route_kernel::launch_unchecked::<CudaRuntime>(
                &self.weights.client,
                CubeCount::new_1d(t as u32),
                CubeDim::new_1d(EXPERTS as u32),
                ArrayArg::from_raw_parts(x.handle.clone(), t * HIDDEN),
                ArrayArg::from_raw_parts(logits.handle.clone(), t * EXPERTS),
                ArrayArg::from_raw_parts(self.weights.bias.clone(), EXPERTS),
                ArrayArg::from_raw_parts(route.clone(), t * ROUTE_WIDTH),
            );
        }
        // One bounded readback, including error flags, BEFORE any expert lookup.
        let raw = self.weights
            .client
            .read_one(route.clone())
            .map_err(|e| format!("MoE route read: {e:?}"))?;
        let routing = decode_routing(&raw, t)?;
        observe("router_logits", &logits)?;
        observe(
            "routing_record",
            &self.tensor(route, t, ROUTE_WIDTH, DType::F32),
        )?;
        let latent_f32 = self.linear(x, &self.weights.fc1, HIDDEN, LATENT);
        hold(&latent_f32);
        let latent = self.narrow(&latent_f32);
        hold(&latent);
        observe("latent", &latent)?;
        Ok((routing, latent))
    }
    fn project_expert(&self, index: usize, gathered: &CudaTensor,
        mut held: Option<&mut Vec<CudaTensor>>) -> Result<(CudaTensor, CudaTensor, CudaTensor)> {
        let (up, down) = &self.weights.experts[index];
        let high = up.project(gathered)?;
        if let Some(held) = held.as_deref_mut() { held.push(high.clone()); }
        let active = self.relu2(&high);
        if let Some(held) = held.as_deref_mut() { held.push(active.clone()); }
        let low = down.project(&active)?;
        if let Some(held) = held { held.push(low.clone()); }
        Ok((high, active, low))
    }
    fn finish_tile(&self, x: &CudaTensor, combined: &CudaTensor, t: usize,
        observe: &mut impl FnMut(&str, &CudaTensor) -> Result<()>,
        mut held: Option<&mut Vec<CudaTensor>>) -> Result<CudaTensor>
    {
        let mut hold = |value: &CudaTensor| {
            if let Some(held) = held.as_deref_mut() { held.push(value.clone()); }
        };
        let expanded_f32 = self.linear(combined, &self.weights.fc2, LATENT, HIDDEN);
        hold(&expanded_f32);
        let expanded = self.narrow(&expanded_f32);
        hold(&expanded);
        let (shared_up, shared_active, shared) = if t == 1 && self.grouped_decode
            && x.handle.offset_start.unwrap_or(0) == 0
        {
            // finish_tile reads the flags back (a fence) before these go.
            self.shared_decode(x, &mut Vec::new())?
        } else {
            let up = self.weights.shared_up.project(x)?;
            let active = self.relu2(&up);
            let down = self.weights.shared_down.project(&active)?;
            (up, active, down)
        };
        hold(&shared_up);
        hold(&shared_active);
        hold(&shared);
        observe("expanded", &expanded)?;
        observe("shared_up", &shared_up)?;
        observe("shared_relu2", &shared_active)?;
        observe("shared_down", &shared)?;
        let flags = self.weights.client.empty(t * 4);
        hold(&self.tensor(flags.clone(), t, 1, DType::U32));
        let out = self.sum_tile(&expanded, &shared, t, &flags);
        hold(&self.tensor(out.clone(), t, HIDDEN, DType::BF16));
        let status = self.weights
            .client
            .read_one(flags)
            .map_err(|e| format!("MoE finite read: {e:?}"))?;
        if !finite_flags_clear(&status, t) {
            return Err("MoE nonfinite mixer result".into());
        }
        let values = self.tensor(out, t, HIDDEN, DType::BF16);
        observe("output", &values)?;
        Ok(values)
    }

    /// The final branch sum and its per-token finite flags (into `flags`).
    fn sum_tile(&self, expanded: &CudaTensor, shared: &CudaTensor, t: usize, flags: &Handle) -> Handle {
        let out = self.weights.client.empty(t * HIDDEN * 2);
        unsafe {
            sum_kernel::launch_unchecked::<CudaRuntime>(
                &self.weights.client,
                CubeCount::new_1d(t as u32),
                CubeDim::new_1d(SUM_UNITS as u32),
                ArrayArg::from_raw_parts(expanded.handle.clone(), t * HIDDEN),
                ArrayArg::from_raw_parts(shared.handle.clone(), t * HIDDEN),
                ArrayArg::from_raw_parts(out.clone(), t * HIDDEN),
                ArrayArg::from_raw_parts(flags.clone(), t),
                t,
            );
        }
        out
    }

    // The ordinary Session owns whole-span availability. These internal tile
    // seams run only while that Session and this mixer are unavailable.
    pub(super) fn prefill_begin(&mut self) -> Result<()> {
        if self.poisoned {
            return Err("MoE prefill unavailable".into());
        }
        self.poisoned = true;
        Ok(())
    }
    pub(super) fn prefill_route(&self, x: &CudaTensor, held: &mut Vec<CudaTensor>)
        -> Result<(Routing, CudaTensor)>
    {
        let (t, _) = self.check_input(x)?;
        self.route_tile(x, t, &mut |_, _| Ok(()), Some(held))
    }
    pub(super) fn prefill_expert_tile(&self, expert: usize, latent: &CudaTensor,
        accumulator: &CudaTensor, rows: &[(i32, f32)], held: &mut Vec<CudaTensor>) -> Result<()>
    {
        let shape = latent.meta.shape().as_slice();
        if expert >= EXPERTS || shape.len() != 3 || shape[0] != 1 || shape[2] != LATENT
            || accumulator.meta.shape().as_slice() != shape || latent.dtype != DType::BF16
            || accumulator.dtype != DType::F32 || rows.is_empty() || rows.len() > MAX_CHUNK
            || latent.device != self.weights.device || accumulator.device != self.weights.device
            || !std::ptr::eq(latent.client.properties(), self.weights.client.properties())
            || !std::ptr::eq(accumulator.client.properties(), self.weights.client.properties())
            || shape[1].checked_mul(LATENT).is_none_or(|n| n > u32::MAX as usize)
            || rows.iter().any(|&(i, w)| i < 0 || i as usize >= shape[1] || !w.is_finite())
            || rows.windows(2).any(|pair| pair[0].0 >= pair[1].0)
        { return Err("MoE prefill expert tile binding/range/order mismatch".into()); }
        let indices: Vec<i32> = rows.iter().map(|r| r.0).collect();
        let weights: Vec<f32> = rows.iter().map(|r| r.1).collect();
        let idx = self.tensor(self.weights.client.create_from_slice(i32::as_bytes(&indices)),
            rows.len(), 1, DType::I32);
        held.push(idx.clone());
        let weight = self.tensor(self.weights.client.create_from_slice(f32::as_bytes(&weights)),
            rows.len(), 1, DType::F32);
        held.push(weight.clone());
        let gathered = moegroup::gather_grouped_bf16_from_bf16(&self.weights.client,
            &latent.handle, &idx.handle, shape[1], rows.len(), LATENT);
        let gathered = self.tensor(gathered, rows.len(), LATENT, DType::BF16);
        held.push(gathered.clone());
        let (_high, _active, low) = self.project_expert(expert, &gathered, Some(held))?;
        let len = rows.len() * LATENT;
        unsafe {
            ordered_update::launch_unchecked::<CudaRuntime>(&self.weights.client,
                CubeCount::new_1d(len.div_ceil(THREADS as usize) as u32), CubeDim::new_1d(THREADS),
                ArrayArg::from_raw_parts(low.handle.clone(), len),
                ArrayArg::from_raw_parts(idx.handle.clone(), rows.len()),
                ArrayArg::from_raw_parts(weight.handle.clone(), rows.len()),
                ArrayArg::from_raw_parts(accumulator.handle.clone(), shape[1] * LATENT), len,
            );
        }
        Ok(())
    }
    pub(super) fn prefill_finish(&self, x: &CudaTensor, accumulator: &CudaTensor,
        held: &mut Vec<CudaTensor>) -> Result<CudaTensor>
    {
        let (t, _) = self.check_input(x)?;
        if accumulator.meta.shape().as_slice() != [1, t, LATENT]
            || accumulator.dtype != DType::F32 || accumulator.device != self.weights.device
            || !std::ptr::eq(accumulator.client.properties(), self.weights.client.properties())
        { return Err("MoE prefill accumulator tile mismatch".into()); }
        let combined = self.narrow(accumulator);
        held.push(combined.clone());
        self.finish_tile(x, &combined, t, &mut |_, _| Ok(()), Some(held))
    }
    pub(super) fn prefill_done(&mut self) { self.poisoned = false; }

}

// Expert launches are ordered and each tile contains distinct token IDs.
// Preserve scatter_weighted_bf16's ascending-expert F32 FMA recurrence, with
// no separately rounded product and no atomic/reassociated contributions.
#[cube(launch_unchecked)]
fn ordered_update(y: &Array<bf16>, indices: &Array<i32>, weights: &Array<f32>,
    accumulator: &mut Array<f32>, len: usize)
{
    let i = ABSOLUTE_POS as usize;
    if i < len {
        let row = i / LATENT;
        let out = indices[row] as usize * LATENT + i % LATENT;
        accumulator[out] = fma(f32::cast_from(y[i]), weights[row], accumulator[out]);
    }
}

// All state below is ephemeral within one forward, never a parameter catalog.
struct Schedule {
    by_expert: Vec<Vec<(usize, f32)>>,
    offsets: Vec<usize>,
    weights: Vec<f32>,
    token_rows: Vec<u32>,
}
impl Schedule {
    fn new(r: &Routing) -> Result<Self> {
        let mut by_expert = vec![Vec::new(); EXPERTS];
        for t in 0..r.tokens {
            for j in 0..TOP_K {
                let i = t * TOP_K + j;
                by_expert[r.ids[i]].push((t, r.weights[i]));
            }
        }
        let mut offsets = Vec::with_capacity(EXPERTS);
        let mut weights = Vec::with_capacity(r.tokens * TOP_K);
        let mut token_rows = vec![0u32; r.tokens * TOP_K];
        let mut count = vec![0usize; r.tokens];
        for rows in &by_expert {
            offsets.push(weights.len());
            for &(t, weight) in rows {
                if count[t] == TOP_K {
                    return Err("MoE routing row overflow".into());
                }
                token_rows[t * TOP_K + count[t]] = weights.len() as u32;
                count[t] += 1;
                weights.push(weight);
            }
        }
        if count.iter().any(|&v| v != TOP_K) {
            return Err("MoE incomplete routing".into());
        }
        Ok(Self {
            by_expert,
            offsets,
            weights,
            token_rows,
        })
    }
}
fn decode_routing(raw: &[u8], t: usize) -> Result<Routing> {
    if raw.len() < t * ROUTE_WIDTH * 4 {
        return Err("short MoE routing readback".into());
    }
    let values: Vec<f32> = raw[..t * ROUTE_WIDTH * 4]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let mut result = Routing {
        tokens: t,
        ids: Vec::with_capacity(t * TOP_K),
        weights: Vec::with_capacity(t * TOP_K),
        cutoff_margins: Vec::with_capacity(t),
    };
    for row in values.chunks_exact(ROUTE_WIDTH) {
        if row[ROUTE_WIDTH - 1] != 0.0 || row.iter().any(|v| !v.is_finite()) {
            return Err("MoE nonfinite input/router or invalid route flag".into());
        }
        let mut seen = [false; EXPERTS];
        for j in 0..TOP_K {
            let id = row[j];
            if id < 0.0
                || id >= EXPERTS as f32
                || id.fract() != 0.0
                || seen[id as usize]
                || row[TOP_K + j] < 0.0
                || row[TOP_K + j] > 5.0
            {
                return Err("MoE invalid/duplicate selected expert or weight".into());
            }
            seen[id as usize] = true;
            result.ids.push(id as usize);
            result.weights.push(row[TOP_K + j]);
        }
        let margin = f64::from(row[2 * TOP_K]) - f64::from(row[2 * TOP_K + 1]);
        if margin < 0.0 {
            return Err("MoE negative cutoff margin".into());
        }
        result.cutoff_margins.push(margin);
    }
    Ok(result)
}

/// Bytes of one MoE layer's deferred slot: the route record, then the finite
/// flag, padded to keep every slot 256-byte aligned.
pub(super) const DEFERRED_SLOT_BYTES: usize = 256;
const _: () = assert!((ROUTE_WIDTH + 1) * 4 <= DEFERRED_SLOT_BYTES);

fn finite_flags_clear(status: &[u8], t: usize) -> bool {
    status.len() >= t * 4
        && status[..t * 4].chunks_exact(4).all(|b| u32::from_le_bytes(b.try_into().unwrap()) == 0)
}

/// Maximum concurrent sessions supported by one grouped deferred MoE batch
/// (every active expert group has `1..=16` rows, fitting one `MTILE=16` MMA).
pub(super) const MAX_DEFERRED_BATCH: usize = 16;

/// 256-byte aligned `(routes_bytes, flags_bytes, stride_bytes)` for one MoE
/// layer's deferred batch readback slice of `n` sessions.
pub(super) fn deferred_batch_layout(n: usize) -> (usize, usize, usize) {
    let routes = (n * ROUTE_WIDTH * 4).div_ceil(256) * 256;
    let flags = (n * 4).div_ceil(256) * 256;
    (routes, flags, routes + flags)
}

/// The checks `forward` makes at its two readbacks, on one deferred batch
/// layer's routes and finite flags for `n` sessions. Returns the decoded
/// [`Routing`] on success.
pub(super) fn check_deferred_batch(routes: &[u8], flags: &[u8], n: usize) -> Result<Routing> {
    if routes.len() < n * ROUTE_WIDTH * 4 || flags.len() < n * 4 {
        return Err("short MoE deferred batch readback".into());
    }
    let routing = decode_routing(routes, n)?;
    if !finite_flags_clear(flags, n) {
        return Err("MoE nonfinite mixer result".into());
    }
    Ok(routing)
}

/// Logical working bytes of one batched deferred MoE layer for `n` sessions.
pub(super) fn batch_working_bytes(n: usize) -> Result<usize> {
    if !(1..=MAX_DEFERRED_BATCH).contains(&n) {
        return Err("MoE deferred batch requires 1..=16 sessions".into());
    }
    let slots = n * TOP_K;
    let max_groups = slots.min(EXPERTS);
    let mut sum = 0usize;
    let mut add = |dims: &[usize], width| -> Result<()> {
        sum = sum
            .checked_add(bytes(dims, width)?)
            .ok_or("MoE batch working sum overflow")?;
        Ok(())
    };
    add(&[n, EXPERTS], 4)?; // router logits
    add(&[1], 4)?; // active_count
    add(&[max_groups], 12)?; // group_expert, group_offset, group_len
    add(&[slots], 16)?; // slot_token, slot_expert, slot_weight, tok_rows
    add(&[n, LATENT], 6)?; // fc1 f32 + bf16
    add(&[slots, LATENT / 16], 9)?; // up quant
    add(&[slots, INTERMEDIATE], 4)?; // up + relu2 bf16
    add(&[slots, INTERMEDIATE / 16], 9)?; // down quant
    add(&[slots, LATENT], 2)?; // down bf16
    add(&[n, LATENT], 6)?; // scatter f32 + bf16
    add(&[n, HIDDEN], 6)?; // fc2 f32 + bf16
    add(&[n, HIDDEN / 16], 9)?; // shared up quant
    add(&[n, SHARED], 4)?; // shared up + relu2 bf16
    add(&[n, SHARED / 16], 9)?; // shared down quant
    add(&[n, HIDDEN], 4)?; // shared down + sum bf16
    Ok(sum)
}

/// One cube of `EXPERTS` (= 512) threads turns `n_tokens` (`1..=16`) route
/// records into compact ascending-expert groups on device with zero host sync.
/// Every token's `TOP_K` picks are validated and sorted identically to
/// [`schedule_kernel`]; any flagged/invalid token falls back to IDs `0..TOP_K`
/// with zero weights so downstream grouped kernels stay in-bounds while
/// [`check_deferred_batch`] still rejects the step.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn schedule_batch_kernel(
    routes: &Array<f32>,
    active_count: &mut Array<u32>,
    group_expert: &mut Array<u32>,
    group_offset: &mut Array<u32>,
    group_len: &mut Array<u32>,
    slot_token: &mut Array<u32>,
    slot_expert: &mut Array<u32>,
    slot_weight: &mut Array<f32>,
    tok_rows: &mut Array<u32>,
    n_tokens: usize,
) {
    let u = UNIT_POS_X as usize;
    let mut tok_ids = SharedMemory::<u32>::new(comptime!(MAX_DEFERRED_BATCH * TOP_K));
    let mut tok_w = SharedMemory::<f32>::new(comptime!(MAX_DEFERRED_BATCH * TOP_K));
    let mut tok_slot_rank = SharedMemory::<u32>::new(comptime!(MAX_DEFERRED_BATCH * TOP_K));
    let mut exp_group = SharedMemory::<u32>::new(EXPERTS);
    let mut exp_offset = SharedMemory::<u32>::new(EXPERTS);

    if u < n_tokens {
        let base = u * ROUTE_WIDTH;
        let mut id = Array::<u32>::new(TOP_K);
        let mut w = Array::<f32>::new(TOP_K);
        let mut bad = routes[base + ROUTE_WIDTH - 1usize] != 0.0f32;
        for j in 0..TOP_K {
            let v = routes[base + j];
            let in_range = v >= 0.0f32 && v < (EXPERTS as f32) && v == v;
            bad = bad || !in_range;
            id[j] = select(in_range, u32::cast_from(v), 0u32);
            if in_range && f32::cast_from(id[j]) != v {
                bad = true;
            }
            w[j] = routes[base + TOP_K + j];
        }
        for _pass in 0..TOP_K {
            for j in 0..TOP_K - 1usize {
                if id[j] > id[j + 1usize] {
                    let (a, b) = (id[j], id[j + 1usize]);
                    id[j] = b;
                    id[j + 1usize] = a;
                    let (c, d) = (w[j], w[j + 1usize]);
                    w[j] = d;
                    w[j + 1usize] = c;
                }
            }
        }
        for j in 0..TOP_K - 1usize {
            if id[j] == id[j + 1usize] {
                bad = true;
            }
        }
        let dst = u * TOP_K;
        for j in 0..TOP_K {
            tok_ids[dst + j] = select(bad, j as u32, id[j]);
            tok_w[dst + j] = select(bad, 0.0f32, w[j]);
        }
    }
    sync_cube();

    let mut cnt = 0u32;
    for t in 0..n_tokens {
        let row = t * TOP_K;
        for j in 0..TOP_K {
            if tok_ids[row + j] == u as u32 {
                tok_slot_rank[row + j] = cnt;
                cnt += 1u32;
            }
        }
    }
    let act = select(cnt > 0u32, 1u32, 0u32);
    exp_group[u] = act;
    exp_offset[u] = cnt;
    sync_cube();

    let mut step = 1usize;
    while step < EXPERTS {
        let mut add_act = 0u32;
        let mut add_cnt = 0u32;
        if u >= step {
            add_act = exp_group[u - step];
            add_cnt = exp_offset[u - step];
        }
        sync_cube();
        if u >= step {
            exp_group[u] += add_act;
            exp_offset[u] += add_cnt;
        }
        sync_cube();
        step *= 2usize;
    }

    let g = exp_group[u] - act;
    let off = exp_offset[u] - cnt;
    if u == EXPERTS - 1usize {
        active_count[0usize] = exp_group[u];
    }
    if cnt > 0u32 {
        group_expert[g as usize] = u as u32;
        group_offset[g as usize] = off;
        group_len[g as usize] = cnt;
    }
    sync_cube();
    exp_offset[u] = off;
    sync_cube();

    if u < n_tokens * TOP_K {
        let t = u / TOP_K;
        let e = tok_ids[u] as usize;
        let slot = (exp_offset[e] + tok_slot_rank[u]) as usize;
        slot_token[slot] = t as u32;
        slot_expert[slot] = e as u32;
        slot_weight[slot] = tok_w[u];
        tok_rows[u] = slot as u32;
    }
}

/// The checks `forward` makes at its two readbacks, on one deferred slot.
pub(super) fn check_deferred(slot: &[u8]) -> Result<()> {
    if slot.len() < (ROUTE_WIDTH + 1) * 4 {
        return Err("short MoE deferred readback".into());
    }
    decode_routing(&slot[..ROUTE_WIDTH * 4], 1)?;
    if !finite_flags_clear(&slot[ROUTE_WIDTH * 4..], 1) {
        return Err("MoE nonfinite mixer result".into());
    }
    Ok(())
}

/// One unit turns a one-token route record into the grouped path's inputs:
/// the TOP_K expert IDs in ascending order and their weights in that order
/// (bit for bit the record's own F32 weights), which is what `Schedule` gives
/// a one-token tile. A record that is flagged, or whose IDs are not TOP_K
/// distinct in-range integers, yields IDs 0..TOP_K with zero weights instead:
/// never a sentinel, out-of-range or duplicate ID, so the grouped gathers
/// stay safe. The token is still rejected, by `check_deferred` on the record.
#[cube(launch_unchecked)]
fn schedule_kernel(route: &Array<f32>, ids: &mut Array<u32>, weights: &mut Array<f32>) {
    if UNIT_POS == 0u32 {
        let mut id = Array::<u32>::new(TOP_K);
        let mut w = Array::<f32>::new(TOP_K);
        let mut bad = route[ROUTE_WIDTH - 1] != 0.0f32;
        for j in 0..TOP_K {
            let v = route[j];
            let in_range = v >= 0.0f32 && v < (EXPERTS as f32) && v == v;
            bad = bad || !in_range;
            id[j] = select(in_range, u32::cast_from(v), 0u32);
            if in_range && f32::cast_from(id[j]) != v {
                bad = true;
            }
            w[j] = route[TOP_K + j];
        }
        // Ascending by ID (a fixed bubble pass count: TOP_K is 22).
        for _pass in 0..TOP_K {
            for j in 0..TOP_K - 1 {
                if id[j] > id[j + 1] {
                    let (a, b) = (id[j], id[j + 1]);
                    id[j] = b;
                    id[j + 1] = a;
                    let (c, d) = (w[j], w[j + 1]);
                    w[j] = d;
                    w[j + 1] = c;
                }
            }
        }
        for j in 0..TOP_K - 1 {
            if id[j] == id[j + 1] {
                bad = true;
            }
        }
        for j in 0..TOP_K {
            ids[j] = select(bad, j as u32, id[j]);
            weights[j] = select(bad, 0.0f32, w[j]);
        }
    }
}

#[cube]
fn finite(v: f32) -> bool {
    v == v && Abs::abs(v) <= 3.4028235e38f32
}

// One cube of EXPERTS units per token. Each of the TOP_K + 1 selection rounds
// is a shared-memory argmax over the experts not yet picked: higher biased
// score wins, exact ties go to the lower expert ID, exactly the rule of the
// ascending strict-greater scan this replaces (route_kernel_serial in tests).
// Sums and outputs are then written by unit 0 in the same order as before.
#[cube(launch_unchecked)]
fn route_kernel(input: &Array<bf16>, logits: &Array<f32>, bias: &Array<f32>, out: &mut Array<f32>) {
    let t = CUBE_POS_X as usize;
    let u = UNIT_POS_X as usize;
    let mut scores = SharedMemory::<f32>::new(EXPERTS);
    let mut bad = SharedMemory::<u32>::new(EXPERTS);
    let mut best_value = SharedMemory::<f32>::new(EXPERTS);
    let mut best_index = SharedMemory::<u32>::new(EXPERTS);
    let mut best_open = SharedMemory::<u32>::new(EXPERTS);
    let mut picked = SharedMemory::<u32>::new(TOP_K + 1);
    let mut cutoff = SharedMemory::<f32>::new(TOP_K + 1);
    let v = logits[t * EXPERTS + u];
    let score = 1.0f32 / (1.0f32 + Exp::exp(-v));
    let biased = score + bias[u];
    let mut invalid = !finite(v) || !finite(bias[u]) || !finite(score) || !finite(biased);
    for i in 0..8usize {
        invalid = invalid || !finite(f32::cast_from(input[t * HIDDEN + u + i * EXPERTS]));
    }
    bad[u] = select(invalid, 1u32, 0u32);
    scores[u] = score;
    let mut open = 1u32;
    for j in 0..TOP_K + 1 {
        best_value[u] = biased;
        best_index[u] = u as u32;
        best_open[u] = open;
        sync_cube();
        let mut step = 256usize; // EXPERTS / 2, as a runtime variable
        while step > 0usize {
            if u < step {
                let (a_open, b_open) = (best_open[u], best_open[u + step]);
                let (a, b) = (best_value[u], best_value[u + step]);
                let (a_index, b_index) = (best_index[u], best_index[u + step]);
                let take = b_open > a_open
                    || (b_open == a_open && (b > a || (b == a && b_index < a_index)));
                if take {
                    best_value[u] = b;
                    best_index[u] = b_index;
                    best_open[u] = b_open;
                }
            }
            sync_cube();
            step /= 2usize;
        }
        let winner = best_index[0usize];
        if u == 0usize {
            picked[j] = winner;
            cutoff[j] = best_value[0usize];
        }
        if winner == u as u32 {
            open = 0u32;
        }
        sync_cube();
    }
    if u == 0usize {
        let mut fail = 0u32;
        for e in 0..EXPERTS {
            fail += bad[e];
        }
        let base = t * ROUTE_WIDTH;
        if fail != 0 {
            for j in 0..ROUTE_WIDTH {
                out[base + j] = 0.0f32;
            }
            out[base + ROUTE_WIDTH - 1] = 1.0f32;
        } else {
            let mut sum = 0.0f32;
            for j in 0..TOP_K {
                sum += scores[picked[j] as usize];
            }
            out[base + 2 * TOP_K] = cutoff[TOP_K - 1];
            out[base + 2 * TOP_K + 1] = cutoff[TOP_K];
            let denominator = sum + 1e-20f32;
            for j in 0..TOP_K {
                out[base + j] = f32::cast_from(picked[j]);
                out[base + TOP_K + j] = (scores[picked[j] as usize] / denominator) * 5.0f32;
            }
            out[base + ROUTE_WIDTH - 1] = 0.0f32;
        }
    }
}
/// The original one-thread selection, kept as the test oracle for
/// route_kernel: both must write byte-identical route records.
#[cfg(test)]
#[cube(launch_unchecked)]
fn route_kernel_serial(input: &Array<bf16>, logits: &Array<f32>, bias: &Array<f32>, out: &mut Array<f32>) {
    let t = CUBE_POS_X as usize;
    let u = UNIT_POS_X as usize;
    let mut choice = SharedMemory::<f32>::new(EXPERTS);
    let mut scores = SharedMemory::<f32>::new(EXPERTS);
    let mut bad = SharedMemory::<u32>::new(EXPERTS);
    let v = logits[t * EXPERTS + u];
    let score = 1.0f32 / (1.0f32 + Exp::exp(-v));
    let biased = score + bias[u];
    let mut invalid = !finite(v) || !finite(bias[u]) || !finite(score) || !finite(biased);
    for i in 0..8usize {
        invalid = invalid || !finite(f32::cast_from(input[t * HIDDEN + u + i * EXPERTS]));
    }
    bad[u] = select(invalid, 1u32, 0u32);
    choice[u] = biased;
    scores[u] = score;
    sync_cube();
    if u == 0 {
        let mut fail = 0u32;
        for e in 0..EXPERTS {
            fail += bad[e];
        }
        let base = t * ROUTE_WIDTH;
        if fail != 0 {
            for j in 0..ROUTE_WIDTH {
                out[base + j] = 0.0f32;
            }
            out[base + ROUTE_WIDTH - 1] = 1.0f32;
        } else {
            let mut picked = Array::<u32>::new(TOP_K);
            let mut used = Array::<u32>::new(EXPERTS);
            for e in 0..EXPERTS {
                used[e] = 0u32;
            }
            let mut sum = 0.0f32;
            // One extra selection records the actual 22/23 cutoff, without
            // subtracting extreme finite scores in F32 (host uses F64).
            for j in 0..TOP_K + 1 {
                let mut have = false;
                let mut best = 0.0f32;
                let mut index = 0u32;
                for e in 0..EXPERTS {
                    if used[e] == 0u32 && (!have || choice[e] > best) {
                        have = true;
                        best = choice[e];
                        index = e as u32;
                    }
                }
                used[index as usize] = 1u32;
                if j < TOP_K {
                    picked[j] = index;
                    sum += scores[index as usize];
                }
                if j == TOP_K - 1 {
                    out[base + 2 * TOP_K] = best;
                }
                if j == TOP_K {
                    out[base + 2 * TOP_K + 1] = best;
                }
            }
            let denominator = sum + 1e-20f32;
            for j in 0..TOP_K {
                out[base + j] = f32::cast_from(picked[j]);
                out[base + TOP_K + j] = (scores[picked[j] as usize] / denominator) * 5.0f32;
            }
            out[base + ROUTE_WIDTH - 1] = 0.0f32;
        }
    }
}
#[cube(launch_unchecked)]
fn relu2_kernel(x: &Array<bf16>, out: &mut Array<bf16>, n: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < n {
        let v = f32::cast_from(x[i]);
        // Preserve NaN rather than max() quietly selecting its other operand.
        let positive = select(v < 0.0f32, 0.0f32, v);
        out[i] = bf16::cast_from(positive * positive);
    }
}
#[cube(launch_unchecked)]
fn copy_kernel(x: &Array<bf16>, out: &mut Array<bf16>, n: usize, offset: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < n {
        out[offset + i] = x[i];
    }
}
/// One cube of SUM_UNITS per token. Every output element is the same single
/// BF16(F32(a) + F32(b)) as before (elements are independent; there is no
/// cross-element sum), so the outputs are byte-identical; the per-token flag
/// is the OR of the units' nonfinite flags, written by unit 0.
#[cube(launch_unchecked)]
fn sum_kernel(
    a: &Array<bf16>,
    b: &Array<bf16>,
    out: &mut Array<bf16>,
    flags: &mut Array<u32>,
    t: usize,
) {
    let row = CUBE_POS_X as usize;
    let u = UNIT_POS_X as usize;
    let mut seen = SharedMemory::<u32>::new(SUM_UNITS);
    let mut bad = 0u32;
    if row < t {
        for j in 0..HIDDEN / SUM_UNITS {
            let at = row * HIDDEN + j * SUM_UNITS + u;
            let v = bf16::cast_from(f32::cast_from(a[at]) + f32::cast_from(b[at]));
            out[at] = v;
            if !finite(f32::cast_from(v)) {
                bad = 1u32;
            }
        }
    }
    seen[u] = bad;
    sync_cube();
    if u == 0usize && row < t {
        let mut any = 0u32;
        for i in 0..SUM_UNITS {
            any |= seen[i];
        }
        flags[row] = any;
    }
}
const SUM_UNITS: usize = 256;

/// The original one-thread-per-token sum, kept as the test oracle.
#[cfg(test)]
#[cube(launch_unchecked)]
fn sum_kernel_serial(
    a: &Array<bf16>,
    b: &Array<bf16>,
    out: &mut Array<bf16>,
    flags: &mut Array<u32>,
    t: usize,
) {
    let row = ABSOLUTE_POS as usize;
    if row < t {
        let mut bad = 0u32;
        for i in 0..HIDDEN {
            let at = row * HIDDEN + i;
            let v = bf16::cast_from(f32::cast_from(a[at]) + f32::cast_from(b[at]));
            out[at] = v;
            if !finite(f32::cast_from(v)) {
                bad = 1u32;
            }
        }
        flags[row] = bad;
    }
}

#[cfg(test)]
#[path = "moe_tests.rs"]
mod tests;
