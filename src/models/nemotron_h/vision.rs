//! Native CubeCL CUDA C-RADIO ViT-Huge vision encoder and `mlp1` projector for Nemotron-H.
//!
//! All neural-network arithmetic executes on CUDA in native BF16 (with F32 accumulation inside
//! tensor-core MMA, LayerNorm/RMSNorm variance, online FlashAttention softmax, exact-erf GELU,
//! and `pos_embed` bilinear interpolation before casting back to BF16). Weights are uploaded
//! directly from Slice 1's zero-copy [`VisionCompanionViews`] BF16 payloads without F32 upcasting.
//!
//! `video_patch_embedder` is intentionally not uploaded for this image-only tower; `input_norm_mean`
//! and `input_norm_std` are applied externally by [`super::vision_input::prepare_image`]
//! (mirroring `RadioModel::make_preprocessor_external`).

use super::{
    ingress::config::VisionCompanionConfig,
    moe::release_uploads,
    vision_input::PreparedVisionImage,
    vision_pile::{
        VisionCompanionViews, VisionLayerNormViews, VisionLinearBiasViews, VisionTensorDtype,
        VisionTensorView,
    },
};
use crate::models::inkling::bf16gemm::{self, Bf16W};
use anyhow::{Context, Result, bail, ensure};
use burn::tensor::DType;
use burn_cubecl::tensor::CubeTensor;
use cubecl::{
    cuda::{CudaDevice, CudaRuntime},
    prelude::*,
    server::Handle,
};
use half::bf16;

pub type CudaTensor = CubeTensor<CudaRuntime>;

const ELEMWISE_THREADS: u32 = 256;
const NORM_THREADS: usize = 128;
const NORM_WARPS: usize = NORM_THREADS / 32;
const ATTN_WARPS: usize = 4;
const ATTN_BK: usize = 32;
const ATTN_MAX_HEAD_DIM: usize = 256;
const NEG_INF: f32 = -3.4028235e38;

struct LayerNormWeights {
    weight: Handle,
    bias: Handle,
}

struct BiasedLinear {
    weight: Bf16W,
    bias: Handle,
}

struct VisionBlock {
    norm1: LayerNormWeights,
    attn_qkv: BiasedLinear,
    attn_proj: BiasedLinear,
    norm2: LayerNormWeights,
    mlp_fc1: BiasedLinear,
    mlp_fc2: BiasedLinear,
}

/// Device-resident BF16 C-RADIO vision tower and `mlp1` projector.
pub struct NemotronVisionTower {
    client: ComputeClient<CudaRuntime>,
    device: CudaDevice,
    config: VisionCompanionConfig,
    max_pos_side: usize,
    num_prefix: usize,
    num_heads: usize,
    head_dim: usize,
    mlp_hidden: usize,
    downsample_factor: usize,
    projector_in: usize,
    patch_embedder: Bf16W,
    pos_embed: Handle,
    cls_token: Handle,
    blocks: Vec<VisionBlock>,
    vision_final_layernorm: Option<LayerNormWeights>,
    mlp1_norm: Handle,
    mlp1_fc1: Bf16W,
    mlp1_fc2: Bf16W,
}

fn validate_bf16_view<'a>(view: &'a VisionTensorView, expected_shape: &[u64]) -> Result<&'a [u8]> {
    ensure!(
        view.dtype == VisionTensorDtype::Bf16,
        "vision tensor {:?} expected BF16, got {:?}",
        view.role,
        view.dtype
    );
    ensure!(
        view.view.dims() == expected_shape,
        "vision tensor {:?} shape mismatch: expected {:?}, got {:?}",
        view.role,
        expected_shape,
        view.view.dims()
    );
    let elems = expected_shape
        .iter()
        .try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|v| acc.checked_mul(v))
        })
        .context("vision tensor element count overflow")?;
    let expected_bytes = elems
        .checked_mul(2)
        .context("vision tensor byte length overflow")?;
    let payload = view.view.payload();
    ensure!(
        payload.len() == expected_bytes,
        "vision tensor {:?} byte length mismatch: expected {expected_bytes}, got {}",
        view.role,
        payload.len()
    );
    Ok(payload)
}

fn upload_bf16_vec(
    client: &ComputeClient<CudaRuntime>,
    view: &VisionTensorView,
    expected_len: usize,
) -> Result<Handle> {
    let payload = validate_bf16_view(view, &[expected_len as u64])?;
    Ok(client.create_from_slice(payload))
}

fn upload_bf16_matrix(
    client: &ComputeClient<CudaRuntime>,
    view: &VisionTensorView,
    out_dim: usize,
    in_dim: usize,
) -> Result<Bf16W> {
    let payload = validate_bf16_view(view, &[out_dim as u64, in_dim as u64])?;
    let h = client.create_from_slice(payload);
    Ok(Bf16W {
        h,
        n: out_dim,
        k: in_dim,
        align: bf16gemm::MIN_TUNED_ALIGN,
    })
}

fn upload_layernorm(
    client: &ComputeClient<CudaRuntime>,
    ln: &VisionLayerNormViews,
    dim: usize,
) -> Result<LayerNormWeights> {
    Ok(LayerNormWeights {
        weight: upload_bf16_vec(client, &ln.weight, dim)?,
        bias: upload_bf16_vec(client, &ln.bias, dim)?,
    })
}

fn upload_biased_linear(
    client: &ComputeClient<CudaRuntime>,
    lin: &VisionLinearBiasViews,
    out_dim: usize,
    in_dim: usize,
) -> Result<BiasedLinear> {
    Ok(BiasedLinear {
        weight: upload_bf16_matrix(client, &lin.weight, out_dim, in_dim)?,
        bias: upload_bf16_vec(client, &lin.bias, out_dim)?,
    })
}

fn checked_elem_count(dims: &[usize], elem_bytes: usize) -> Result<usize> {
    let elems = dims
        .iter()
        .try_fold(
            1usize,
            |acc, &d| if d == 0 { None } else { acc.checked_mul(d) },
        )
        .context("vision tensor empty or overflowing extent")?;
    let bytes = elems
        .checked_mul(elem_bytes)
        .context("vision tensor byte count overflow")?;
    ensure!(
        bytes <= u32::MAX as usize,
        "vision tensor byte extent {bytes} exceeds u32 addressing limit"
    );
    Ok(elems)
}

fn elemwise_grid(client: &ComputeClient<CudaRuntime>, len: usize) -> CubeCount {
    cubecl::calculate_cube_count_elemwise(client, len, CubeDim::new_1d(ELEMWISE_THREADS))
}

impl NemotronVisionTower {
    /// Upload all BF16 image-encoder and projector weights from zero-copy
    /// [`VisionCompanionViews`] onto `device` without upcasting to F32.
    ///
    /// `views.video_patch_embedder` is intentionally skipped on this image-only
    /// tower.
    pub fn from_views(views: &VisionCompanionViews, device: CudaDevice) -> Result<Self> {
        let config = &views.config;
        config.validate().map_err(anyhow::Error::msg)?;

        let h = config.vit_hidden_size;
        let num_heads = config.vision_config.num_attention_heads;
        let head_dim = h / num_heads;
        ensure!(
            head_dim > 0 && head_dim <= ATTN_MAX_HEAD_DIM,
            "vision attention head_dim {head_dim} outside supported range 1..={ATTN_MAX_HEAD_DIM}"
        );
        let patch_dim = config.patch_input_dim().map_err(anyhow::Error::msg)?;
        let cpe_tokens = config.cpe_grid_tokens().map_err(anyhow::Error::msg)?;
        let max_pos_side = config.vision_config.args.cpe_max_size / config.patch_size;
        ensure!(
            max_pos_side * max_pos_side == cpe_tokens,
            "cpe grid side {max_pos_side} inconsistent with cpe_tokens {cpe_tokens}"
        );
        let num_prefix = config.total_prefix_tokens().map_err(anyhow::Error::msg)?;
        let qkv_out = config.qkv_out_dim().map_err(anyhow::Error::msg)?;
        let mlp_hidden = config.mlp_hidden_dim().map_err(anyhow::Error::msg)?;
        let downsample_factor = config.downsample_factor().map_err(anyhow::Error::msg)?;
        let projector_in = config.projector_input_dim().map_err(anyhow::Error::msg)?;
        let projector_h = config.projector_hidden_size;
        let llm_h = config.llm_hidden_size;

        ensure!(
            views.blocks.len() == config.vision_config.num_hidden_layers,
            "vision block count mismatch: expected {}, got {}",
            config.vision_config.num_hidden_layers,
            views.blocks.len()
        );

        let client = CudaRuntime::client(&device);

        let patch_embedder = upload_bf16_matrix(&client, &views.patch_embedder, h, patch_dim)?;
        let pos_bytes = validate_bf16_view(&views.pos_embed, &[1, cpe_tokens as u64, h as u64])?;
        let pos_embed = client.create_from_slice(pos_bytes);
        let cls_bytes = validate_bf16_view(&views.cls_token, &[num_prefix as u64, h as u64])?;
        let cls_token = client.create_from_slice(cls_bytes);

        let mut blocks = Vec::with_capacity(views.blocks.len());
        for (expected_idx, blk) in views.blocks.iter().enumerate() {
            ensure!(
                blk.block_index == expected_idx,
                "vision block out of order: expected {expected_idx}, got {}",
                blk.block_index
            );
            blocks.push(VisionBlock {
                norm1: upload_layernorm(&client, &blk.norm1, h)?,
                attn_qkv: upload_biased_linear(&client, &blk.attn_qkv, qkv_out, h)?,
                attn_proj: upload_biased_linear(&client, &blk.attn_proj, h, h)?,
                norm2: upload_layernorm(&client, &blk.norm2, h)?,
                mlp_fc1: upload_biased_linear(&client, &blk.mlp_fc1, mlp_hidden, h)?,
                mlp_fc2: upload_biased_linear(&client, &blk.mlp_fc2, h, mlp_hidden)?,
            });
        }

        let vision_final_layernorm =
            match (config.vision_final_layernorm, &views.vision_final_layernorm) {
                (true, Some(ln)) => Some(upload_layernorm(&client, ln, h)?),
                (false, None) => None,
                (true, None) => {
                    bail!("vision_final_layernorm enabled in config but absent in views")
                }
                (false, Some(_)) => {
                    bail!("vision_final_layernorm disabled in config but present in views")
                }
            };

        let mlp1_norm = upload_bf16_vec(&client, &views.mlp1_norm, projector_in)?;
        let mlp1_fc1 = upload_bf16_matrix(&client, &views.mlp1_fc1, projector_h, projector_in)?;
        let mlp1_fc2 = upload_bf16_matrix(&client, &views.mlp1_fc2, llm_h, projector_h)?;

        release_uploads(&client)
            .map_err(|e| anyhow::anyhow!("vision tower CUDA upload completion: {e:?}"))?;

        Ok(Self {
            client,
            device,
            config: config.clone(),
            max_pos_side,
            num_prefix,
            num_heads,
            head_dim,
            mlp_hidden,
            downsample_factor,
            projector_in,
            patch_embedder,
            pos_embed,
            cls_token,
            blocks,
            vision_final_layernorm,
            mlp1_norm,
            mlp1_fc1,
            mlp1_fc2,
        })
    }

    pub fn config(&self) -> &VisionCompanionConfig {
        &self.config
    }

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }

    fn fence(&self) -> Result<()> {
        cubecl::future::block_on(self.client.sync())
            .map_err(|e| anyhow::anyhow!("vision CUDA sync failed: {e:?}"))
    }

    fn linear_no_bias(&self, x_bf16: &Handle, w: &Bf16W, rows: usize) -> Result<Handle> {
        let out_elems = checked_elem_count(&[rows, w.n], 2)?;
        let f32_out = bf16gemm::linear_bf16_narrow(&self.client, x_bf16, w, rows);
        let bf16_out = self.client.empty(out_elems * 2);
        // SAFETY: linear_bf16_narrow writes at least `rows * w.n` F32 values at offset 0;
        // bf16_out is freshly allocated for `out_elems` BF16 values.
        unsafe {
            cast_f32_to_bf16_kernel::launch_unchecked::<CudaRuntime>(
                &self.client,
                elemwise_grid(&self.client, out_elems),
                CubeDim::new_1d(ELEMWISE_THREADS),
                ArrayArg::from_raw_parts(f32_out, out_elems),
                ArrayArg::from_raw_parts(bf16_out.clone(), out_elems),
                out_elems,
            );
        }
        Ok(bf16_out)
    }

    fn linear_bias(&self, x_bf16: &Handle, lin: &BiasedLinear, rows: usize) -> Result<Handle> {
        let out_dim = lin.weight.n;
        let out_elems = checked_elem_count(&[rows, out_dim], 2)?;
        let f32_out = bf16gemm::linear_bf16_narrow(&self.client, x_bf16, &lin.weight, rows);
        let bf16_out = self.client.empty(out_elems * 2);
        // SAFETY: f32_out has at least `rows * out_dim` F32 entries, bias has `out_dim` BF16
        // entries, bf16_out is freshly allocated for `out_elems` BF16 values.
        unsafe {
            add_bias_f32_to_bf16_kernel::launch_unchecked::<CudaRuntime>(
                &self.client,
                elemwise_grid(&self.client, out_elems),
                CubeDim::new_1d(ELEMWISE_THREADS),
                ArrayArg::from_raw_parts(f32_out, out_elems),
                ArrayArg::from_raw_parts(lin.bias.clone(), out_dim),
                ArrayArg::from_raw_parts(bf16_out.clone(), out_elems),
                out_elems,
                out_dim,
            );
        }
        Ok(bf16_out)
    }

    fn layer_norm(
        &self,
        x_bf16: &Handle,
        ln: &LayerNormWeights,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<Handle> {
        let elems = checked_elem_count(&[rows, hidden], 2)?;
        let out = self.client.empty(elems * 2);
        // SAFETY: x_bf16 and out span `rows * hidden` BF16 elements, weight and bias span `hidden`.
        unsafe {
            layernorm_bf16_kernel::launch_unchecked::<CudaRuntime>(
                &self.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(NORM_THREADS as u32),
                ArrayArg::from_raw_parts(x_bf16.clone(), elems),
                ArrayArg::from_raw_parts(ln.weight.clone(), hidden),
                ArrayArg::from_raw_parts(ln.bias.clone(), hidden),
                ArrayArg::from_raw_parts(out.clone(), elems),
                hidden,
                eps,
            );
        }
        Ok(out)
    }

    fn rms_norm(
        &self,
        x_bf16: &Handle,
        weight: &Handle,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<Handle> {
        let elems = checked_elem_count(&[rows, hidden], 2)?;
        let out = self.client.empty(elems * 2);
        // SAFETY: x_bf16 and out span `rows * hidden` BF16 elements, weight spans `hidden`.
        unsafe {
            rmsnorm_bf16_kernel::launch_unchecked::<CudaRuntime>(
                &self.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(NORM_THREADS as u32),
                ArrayArg::from_raw_parts(x_bf16.clone(), elems),
                ArrayArg::from_raw_parts(weight.clone(), hidden),
                ArrayArg::from_raw_parts(out.clone(), elems),
                hidden,
                eps,
            );
        }
        Ok(out)
    }

    fn add_residual(&self, a: &Handle, b: &Handle, elems: usize) -> Handle {
        let out = self.client.empty(elems * 2);
        // SAFETY: a, b, and out each span `elems` BF16 values.
        unsafe {
            add_bf16_kernel::launch_unchecked::<CudaRuntime>(
                &self.client,
                elemwise_grid(&self.client, elems),
                CubeDim::new_1d(ELEMWISE_THREADS),
                ArrayArg::from_raw_parts(a.clone(), elems),
                ArrayArg::from_raw_parts(b.clone(), elems),
                ArrayArg::from_raw_parts(out.clone(), elems),
                elems,
            );
        }
        out
    }

    fn gelu(&self, x: &Handle, elems: usize) -> Handle {
        let out = self.client.empty(elems * 2);
        // SAFETY: x and out each span `elems` BF16 values.
        unsafe {
            gelu_erf_bf16_kernel::launch_unchecked::<CudaRuntime>(
                &self.client,
                elemwise_grid(&self.client, elems),
                CubeDim::new_1d(ELEMWISE_THREADS),
                ArrayArg::from_raw_parts(x.clone(), elems),
                ArrayArg::from_raw_parts(out.clone(), elems),
                elems,
            );
        }
        out
    }

    fn relu2(&self, x: &Handle, elems: usize) -> Handle {
        let out = self.client.empty(elems * 2);
        // SAFETY: x and out each span `elems` BF16 values.
        unsafe {
            relu2_bf16_kernel::launch_unchecked::<CudaRuntime>(
                &self.client,
                elemwise_grid(&self.client, elems),
                CubeDim::new_1d(ELEMWISE_THREADS),
                ArrayArg::from_raw_parts(x.clone(), elems),
                ArrayArg::from_raw_parts(out.clone(), elems),
                elems,
            );
        }
        out
    }

    /// Encode one host-prepared image on CUDA into `[num_image_tokens, llm_hidden_size]` BF16.
    pub fn encode_image(&self, input: &PreparedVisionImage) -> Result<CudaTensor> {
        let grid = input.grid;
        let expected_patch_dim = self.config.patch_input_dim().map_err(anyhow::Error::msg)?;
        ensure!(
            grid.patch_size == self.config.patch_size,
            "prepared image patch_size {} disagrees with tower patch_size {}",
            grid.patch_size,
            self.config.patch_size
        );
        ensure!(
            grid.downsample_factor == self.downsample_factor,
            "prepared image downsample_factor {} disagrees with tower downsample_factor {}",
            grid.downsample_factor,
            self.downsample_factor
        );
        ensure!(
            input.patch_input_dim == expected_patch_dim,
            "prepared image patch_input_dim {} disagrees with tower {expected_patch_dim}",
            input.patch_input_dim
        );
        ensure!(
            grid.patch_rows > 0
                && grid.patch_cols > 0
                && grid.patch_rows % self.downsample_factor == 0
                && grid.patch_cols % self.downsample_factor == 0,
            "prepared image grid {}x{} must be positive multiples of downsample_factor {}",
            grid.patch_rows,
            grid.patch_cols,
            self.downsample_factor
        );

        let num_patches = grid.num_patches();
        let expected_patch_elems = checked_elem_count(&[num_patches, expected_patch_dim], 4)?;
        ensure!(
            input.patches.len() == expected_patch_elems,
            "prepared image patch buffer length mismatch: expected {expected_patch_elems}, got {}",
            input.patches.len()
        );

        let seq_len = self
            .num_prefix
            .checked_add(num_patches)
            .context("vision sequence length overflow")?;
        let h = self.config.vit_hidden_size;
        let seq_elems = checked_elem_count(&[seq_len, h], 2)?;
        let patch_embed_elems = checked_elem_count(&[num_patches, h], 2)?;
        let _qkv_elems = checked_elem_count(&[seq_len, 3 * h], 4)?;
        let _mlp_elems = checked_elem_count(&[seq_len, self.mlp_hidden], 4)?;

        // 1. Upload normalized F32 patches and round to BF16 on device.
        let patches_f32 = self.client.create_from_slice(f32::as_bytes(&input.patches));
        let patches_bf16 = bf16gemm::to_bf16_launch(
            &self.client,
            &patches_f32,
            expected_patch_elems,
            expected_patch_elems,
        );
        drop(patches_f32);

        // 2. Patch embedder projection: [num_patches, patch_dim] -> [num_patches, H] BF16.
        let embedded = self.linear_no_bias(&patches_bf16, &self.patch_embedder, num_patches)?;
        drop(patches_bf16);

        // 3. Interpolate CPE pos_embed on GPU (square max_dim bilinear F32 -> BF16, cropped to
        //    patch_rows x patch_cols), add to patch embeddings, and prepend cls_register tokens.
        let pos_bf16 = launch_interpolate_pos_embed(
            &self.client,
            &self.pos_embed,
            self.max_pos_side,
            grid.patch_rows,
            grid.patch_cols,
            h,
        )?;
        let mut hidden = launch_prepend_cls_and_add_pos(
            &self.client,
            &self.cls_token,
            &embedded,
            &pos_bf16,
            self.num_prefix,
            num_patches,
            h,
        )?;
        drop(embedded);
        drop(pos_bf16);

        // 4. All C-RADIO ViT encoder blocks on GPU.
        let ln_eps = self.config.vision_config.layer_norm_eps as f32;
        let attn_scale = (self.head_dim as f32).powf(-0.5);
        for blk in &self.blocks {
            let n1 = self.layer_norm(&hidden, &blk.norm1, seq_len, h, ln_eps)?;
            let qkv = self.linear_bias(&n1, &blk.attn_qkv, seq_len)?;
            drop(n1);
            let attn = launch_noncausal_flash_attention(
                &self.client,
                &qkv,
                seq_len,
                self.num_heads,
                self.head_dim,
                attn_scale,
            )?;
            drop(qkv);
            let proj = self.linear_bias(&attn, &blk.attn_proj, seq_len)?;
            drop(attn);
            let after_attn = self.add_residual(&hidden, &proj, seq_elems);
            drop(hidden);
            drop(proj);

            let n2 = self.layer_norm(&after_attn, &blk.norm2, seq_len, h, ln_eps)?;
            let fc1 = self.linear_bias(&n2, &blk.mlp_fc1, seq_len)?;
            drop(n2);
            let act = self.gelu(&fc1, seq_len * self.mlp_hidden);
            drop(fc1);
            let fc2 = self.linear_bias(&act, &blk.mlp_fc2, seq_len)?;
            drop(act);
            hidden = self.add_residual(&after_attn, &fc2, seq_elems);
            drop(after_attn);
            drop(fc2);
        }

        // 5. Slice off CLS + register prefix tokens -> [num_patches, H] BF16.
        let features = launch_slice_rows(
            &self.client,
            &hidden,
            self.num_prefix,
            num_patches,
            h,
            patch_embed_elems,
        );
        drop(hidden);

        // 6. Optional vision_final_layernorm (when MTP layers are enabled in the checkpoint).
        let features = if let Some(ln) = &self.vision_final_layernorm {
            let normed = self.layer_norm(&features, ln, num_patches, h, ln_eps)?;
            drop(features);
            normed
        } else {
            features
        };

        // 7. Pixel shuffle v2 -> [num_image_tokens, projector_in] BF16.
        let num_tokens = grid.num_image_tokens();
        let shuffled = launch_pixel_shuffle_v2(
            &self.client,
            &features,
            grid.patch_rows,
            grid.patch_cols,
            self.downsample_factor,
            h,
        )?;
        drop(features);

        // 8. Projector mlp1: RMSNorm(eps) -> fc1 -> ReLU^2 -> fc2 -> [num_tokens, llm_hidden] BF16.
        let rms_eps = self.config.llm_layer_norm_epsilon as f32;
        let p_norm = self.rms_norm(
            &shuffled,
            &self.mlp1_norm,
            num_tokens,
            self.projector_in,
            rms_eps,
        )?;
        drop(shuffled);
        let p_fc1 = self.linear_no_bias(&p_norm, &self.mlp1_fc1, num_tokens)?;
        drop(p_norm);
        let p_act = self.relu2(&p_fc1, num_tokens * self.config.projector_hidden_size);
        drop(p_fc1);
        let out = self.linear_no_bias(&p_act, &self.mlp1_fc2, num_tokens)?;
        drop(p_act);

        self.fence()?;

        Ok(CubeTensor::new_contiguous(
            self.client.clone(),
            self.device.clone(),
            [num_tokens, self.config.llm_hidden_size].into(),
            out,
            DType::BF16,
        ))
    }
}

fn launch_interpolate_pos_embed(
    client: &ComputeClient<CudaRuntime>,
    pos_embed: &Handle,
    max_side: usize,
    patch_rows: usize,
    patch_cols: usize,
    hidden: usize,
) -> Result<Handle> {
    let in_elems = checked_elem_count(&[max_side, max_side, hidden], 2)?;
    let out_elems = checked_elem_count(&[patch_rows, patch_cols, hidden], 2)?;
    let max_dim = patch_rows.max(patch_cols);
    let out = client.empty(out_elems * 2);
    // SAFETY: pos_embed spans `max_side * max_side * hidden`, out spans `patch_rows * patch_cols * hidden`.
    unsafe {
        interpolate_pos_embed_kernel::launch_unchecked::<CudaRuntime>(
            client,
            elemwise_grid(client, out_elems),
            CubeDim::new_1d(ELEMWISE_THREADS),
            ArrayArg::from_raw_parts(pos_embed.clone(), in_elems),
            ArrayArg::from_raw_parts(out.clone(), out_elems),
            out_elems,
            max_side,
            max_dim,
            patch_cols,
            hidden,
        );
    }
    Ok(out)
}

fn launch_prepend_cls_and_add_pos(
    client: &ComputeClient<CudaRuntime>,
    cls_token: &Handle,
    patches: &Handle,
    pos_embed: &Handle,
    num_prefix: usize,
    num_patches: usize,
    hidden: usize,
) -> Result<Handle> {
    let cls_elems = checked_elem_count(&[num_prefix, hidden], 2)?;
    let patch_elems = checked_elem_count(&[num_patches, hidden], 2)?;
    let total_elems = checked_elem_count(&[num_prefix + num_patches, hidden], 2)?;
    let out = client.empty(total_elems * 2);
    // SAFETY: all input/output extents validated above; each thread owns one output element.
    unsafe {
        prepend_cls_and_add_pos_kernel::launch_unchecked::<CudaRuntime>(
            client,
            elemwise_grid(client, total_elems),
            CubeDim::new_1d(ELEMWISE_THREADS),
            ArrayArg::from_raw_parts(cls_token.clone(), cls_elems),
            ArrayArg::from_raw_parts(patches.clone(), patch_elems),
            ArrayArg::from_raw_parts(pos_embed.clone(), patch_elems),
            ArrayArg::from_raw_parts(out.clone(), total_elems),
            cls_elems,
            total_elems,
        );
    }
    Ok(out)
}

fn launch_slice_rows(
    client: &ComputeClient<CudaRuntime>,
    seq: &Handle,
    row_offset: usize,
    num_rows: usize,
    hidden: usize,
    out_elems: usize,
) -> Handle {
    let total_in_elems = (row_offset + num_rows) * hidden;
    let elem_offset = row_offset * hidden;
    let out = client.empty(out_elems * 2);
    // SAFETY: seq spans `(row_offset + num_rows) * hidden` BF16 elements; out spans `out_elems`.
    unsafe {
        slice_bf16_kernel::launch_unchecked::<CudaRuntime>(
            client,
            elemwise_grid(client, out_elems),
            CubeDim::new_1d(ELEMWISE_THREADS),
            ArrayArg::from_raw_parts(seq.clone(), total_in_elems),
            ArrayArg::from_raw_parts(out.clone(), out_elems),
            elem_offset,
            out_elems,
        );
    }
    out
}

fn launch_pixel_shuffle_v2(
    client: &ComputeClient<CudaRuntime>,
    features: &Handle,
    patch_rows: usize,
    patch_cols: usize,
    factor: usize,
    hidden: usize,
) -> Result<Handle> {
    let in_elems = checked_elem_count(&[patch_rows, patch_cols, hidden], 2)?;
    let token_rows = patch_rows / factor;
    let token_cols = patch_cols / factor;
    let out_dim = factor * factor * hidden;
    let out_elems = checked_elem_count(&[token_rows, token_cols, out_dim], 2)?;
    let out = client.empty(out_elems * 2);
    // SAFETY: `patch_rows` and `patch_cols` are divisible by `factor`; every index is in-bounds.
    unsafe {
        pixel_shuffle_v2_kernel::launch_unchecked::<CudaRuntime>(
            client,
            elemwise_grid(client, out_elems),
            CubeDim::new_1d(ELEMWISE_THREADS),
            ArrayArg::from_raw_parts(features.clone(), in_elems),
            ArrayArg::from_raw_parts(out.clone(), out_elems),
            out_elems,
            patch_cols,
            token_cols,
            factor,
            hidden,
            out_dim,
        );
    }
    Ok(out)
}

fn launch_noncausal_flash_attention(
    client: &ComputeClient<CudaRuntime>,
    qkv: &Handle,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Handle> {
    let hidden = num_heads * head_dim;
    let qkv_elems = checked_elem_count(&[seq_len, 3 * hidden], 2)?;
    let out_elems = checked_elem_count(&[seq_len, hidden], 2)?;
    let out = client.empty(out_elems * 2);
    let q_blocks = seq_len.div_ceil(ATTN_WARPS) as u32;
    // SAFETY: qkv holds `[seq_len, 3 * hidden]` BF16, out holds `[seq_len, hidden]` BF16,
    // head_dim <= ATTN_MAX_HEAD_DIM ensures shared memory fits within 48 KiB.
    unsafe {
        noncausal_flash_attention_kernel::launch_unchecked::<CudaRuntime>(
            client,
            CubeCount::Static(q_blocks, num_heads as u32, 1),
            CubeDim::new_1d((ATTN_WARPS * 32) as u32),
            ArrayArg::from_raw_parts(qkv.clone(), qkv_elems),
            ArrayArg::from_raw_parts(out.clone(), out_elems),
            seq_len,
            hidden,
            scale,
            head_dim,
        );
    }
    Ok(out)
}

#[cube(launch_unchecked)]
fn cast_f32_to_bf16_kernel(input: &Array<f32>, out: &mut Array<bf16>, len: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < len {
        out[i] = bf16::cast_from(input[i]);
    }
}

#[cube(launch_unchecked)]
fn add_bias_f32_to_bf16_kernel(
    input: &Array<f32>,
    bias: &Array<bf16>,
    out: &mut Array<bf16>,
    len: usize,
    cols: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i < len {
        let c = i % cols;
        out[i] = bf16::cast_from(input[i] + f32::cast_from(bias[c]));
    }
}

#[cube(launch_unchecked)]
fn add_bf16_kernel(a: &Array<bf16>, b: &Array<bf16>, out: &mut Array<bf16>, len: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < len {
        out[i] = bf16::cast_from(f32::cast_from(a[i]) + f32::cast_from(b[i]));
    }
}

#[cube(launch_unchecked)]
fn gelu_erf_bf16_kernel(x: &Array<bf16>, out: &mut Array<bf16>, len: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < len {
        let v = f32::cast_from(x[i]);
        let erf_v = cubecl::frontend::Erf::erf(v * 0.7071067811865475f32);
        out[i] = bf16::cast_from(0.5f32 * v * (1.0f32 + erf_v));
    }
}

#[cube(launch_unchecked)]
fn relu2_bf16_kernel(x: &Array<bf16>, out: &mut Array<bf16>, len: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < len {
        let mut v = f32::cast_from(x[i]);
        if v < 0.0f32 {
            v = 0.0f32;
        }
        out[i] = bf16::cast_from(v * v);
    }
}

#[cube(launch_unchecked)]
fn slice_bf16_kernel(input: &Array<bf16>, out: &mut Array<bf16>, offset: usize, len: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < len {
        out[i] = input[offset + i];
    }
}

/// Bilinearly interpolate `[max_side, max_side, hidden]` BF16 position embeddings in F32 to
/// square `(max_dim, max_dim)` (`align_corners = false`), crop to `(patch_rows, patch_cols)`,
/// and cast back to BF16.
#[cube(launch_unchecked)]
fn interpolate_pos_embed_kernel(
    pos_embed: &Array<bf16>,
    out: &mut Array<bf16>,
    out_len: usize,
    max_side: usize,
    max_dim: usize,
    patch_cols: usize,
    hidden: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i < out_len {
        let tok = i / hidden;
        let c = i % hidden;
        let oy = tok / patch_cols;
        let ox = tok % patch_cols;

        let scale = f32::cast_from(max_side) / f32::cast_from(max_dim);
        let mut sy = (f32::cast_from(oy) + 0.5f32) * scale - 0.5f32;
        let mut sx = (f32::cast_from(ox) + 0.5f32) * scale - 0.5f32;
        if sy < 0.0f32 {
            sy = 0.0f32;
        }
        if sx < 0.0f32 {
            sx = 0.0f32;
        }
        let max_idx = max_side - 1usize;
        let max_idx_f = f32::cast_from(max_idx);
        if sy > max_idx_f {
            sy = max_idx_f;
        }
        if sx > max_idx_f {
            sx = max_idx_f;
        }

        let y0 = usize::cast_from(sy.floor());
        let x0 = usize::cast_from(sx.floor());
        let y1 = if y0 < max_idx { y0 + 1usize } else { max_idx };
        let x1 = if x0 < max_idx { x0 + 1usize } else { max_idx };
        let ly = sy - f32::cast_from(y0);
        let lx = sx - f32::cast_from(x0);
        let hy = 1.0f32 - ly;
        let hx = 1.0f32 - lx;

        let v00 = f32::cast_from(pos_embed[(y0 * max_side + x0) * hidden + c]);
        let v01 = f32::cast_from(pos_embed[(y0 * max_side + x1) * hidden + c]);
        let v10 = f32::cast_from(pos_embed[(y1 * max_side + x0) * hidden + c]);
        let v11 = f32::cast_from(pos_embed[(y1 * max_side + x1) * hidden + c]);
        let interp = hy * (hx * v00 + lx * v01) + ly * (hx * v10 + lx * v11);
        out[i] = bf16::cast_from(interp);
    }
}

#[cube(launch_unchecked)]
fn prepend_cls_and_add_pos_kernel(
    cls_token: &Array<bf16>,
    patches: &Array<bf16>,
    pos_embed: &Array<bf16>,
    out: &mut Array<bf16>,
    cls_elems: usize,
    total_elems: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i < total_elems {
        if i < cls_elems {
            out[i] = cls_token[i];
        } else {
            let p = i - cls_elems;
            out[i] = bf16::cast_from(f32::cast_from(patches[p]) + f32::cast_from(pos_embed[p]));
        }
    }
}

#[cube(launch_unchecked)]
fn layernorm_bf16_kernel(
    x: &Array<bf16>,
    weight: &Array<bf16>,
    bias: &Array<bf16>,
    out: &mut Array<bf16>,
    hidden: usize,
    eps: f32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE;
    let warp = tid / 32usize;
    let row_off = row * hidden;
    let mut warp_buf = SharedMemory::<f32>::new(comptime!(NORM_WARPS));

    let mut local_sum = f32::new(0.0f32);
    let mut j = tid;
    while j < hidden {
        local_sum += f32::cast_from(x[row_off + j]);
        j += comptime!(NORM_THREADS);
    }
    let w_sum = plane_sum(local_sum);
    if lane == 0u32 {
        warp_buf[warp] = w_sum;
    }
    sync_cube();
    let total_sum = warp_buf[0usize] + warp_buf[1usize] + warp_buf[2usize] + warp_buf[3usize];
    let mean = total_sum / f32::cast_from(hidden);
    sync_cube();

    let mut local_var = f32::new(0.0f32);
    let mut j2 = tid;
    while j2 < hidden {
        let d = f32::cast_from(x[row_off + j2]) - mean;
        local_var += d * d;
        j2 += comptime!(NORM_THREADS);
    }
    let w_var = plane_sum(local_var);
    if lane == 0u32 {
        warp_buf[warp] = w_var;
    }
    sync_cube();
    let total_var = warp_buf[0usize] + warp_buf[1usize] + warp_buf[2usize] + warp_buf[3usize];
    let inv_std = 1.0f32 / (total_var / f32::cast_from(hidden) + eps).sqrt();

    let mut j3 = tid;
    while j3 < hidden {
        let v = (f32::cast_from(x[row_off + j3]) - mean) * inv_std;
        out[row_off + j3] =
            bf16::cast_from(v * f32::cast_from(weight[j3]) + f32::cast_from(bias[j3]));
        j3 += comptime!(NORM_THREADS);
    }
}

#[cube(launch_unchecked)]
fn rmsnorm_bf16_kernel(
    x: &Array<bf16>,
    weight: &Array<bf16>,
    out: &mut Array<bf16>,
    hidden: usize,
    eps: f32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE;
    let warp = tid / 32usize;
    let row_off = row * hidden;
    let mut warp_buf = SharedMemory::<f32>::new(comptime!(NORM_WARPS));

    let mut local_sq = f32::new(0.0f32);
    let mut j = tid;
    while j < hidden {
        let v = f32::cast_from(x[row_off + j]);
        local_sq += v * v;
        j += comptime!(NORM_THREADS);
    }
    let w_sq = plane_sum(local_sq);
    if lane == 0u32 {
        warp_buf[warp] = w_sq;
    }
    sync_cube();
    let total_sq = warp_buf[0usize] + warp_buf[1usize] + warp_buf[2usize] + warp_buf[3usize];
    let inv_rms = 1.0f32 / (total_sq / f32::cast_from(hidden) + eps).sqrt();

    let mut j2 = tid;
    while j2 < hidden {
        let v = f32::cast_from(x[row_off + j2]) * inv_rms;
        out[row_off + j2] = bf16::cast_from(v * f32::cast_from(weight[j2]));
        j2 += comptime!(NORM_THREADS);
    }
}

/// Pixel-shuffle v2 downsampling:
/// `Y[r_out * token_cols + c_out, (dr * f + dc) * hidden + d] =
///  X[(r_out * f + dr) * patch_cols + (c_out * f + dc), d]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pixel_shuffle_v2_kernel(
    input: &Array<bf16>,
    out: &mut Array<bf16>,
    out_len: usize,
    patch_cols: usize,
    token_cols: usize,
    factor: usize,
    hidden: usize,
    out_dim: usize,
) {
    let i = ABSOLUTE_POS as usize;
    if i < out_len {
        let tok = i / out_dim;
        let ch = i % out_dim;
        let r_out = tok / token_cols;
        let c_out = tok % token_cols;
        let sub = ch / hidden;
        let d = ch % hidden;
        let dr = sub / factor;
        let dc = sub % factor;
        let r_in = r_out * factor + dr;
        let c_in = c_out * factor + dc;
        out[i] = input[(r_in * patch_cols + c_in) * hidden + d];
    }
}

/// Tiled non-causal multi-head FlashAttention over fused `[seq_len, 3 * hidden]` BF16 QKV.
///
/// Online softmax runs in F32 with zero `[seq_len, seq_len]` materialization. Each warp owns one
/// query row; `ATTN_WARPS` warps per cube cooperatively stage `[ATTN_BK, head_dim]` K and V tiles
/// in shared memory. Supports arbitrary `head_dim` (including 80) and arbitrary `seq_len`.
#[cube(launch_unchecked)]
fn noncausal_flash_attention_kernel(
    qkv: &Array<bf16>,
    out: &mut Array<bf16>,
    seq_len: usize,
    hidden: usize,
    scale: f32,
    #[comptime] head_dim: usize,
) {
    let q_block = CUBE_POS_X as usize;
    let head = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE;
    let warp = tid / 32usize;
    let q_idx = q_block * comptime!(ATTN_WARPS) + warp;
    let live_q = q_idx < seq_len;

    let qkv_stride = 3usize * hidden;
    let head_off = head * head_dim;
    let d_per_lane = comptime!(head_dim.div_ceil(32));

    let mut q_reg = Array::<f32>::new(d_per_lane);
    let mut o_acc = Array::<f32>::new(d_per_lane);
    #[unroll]
    for r in 0..d_per_lane {
        let d = lane as usize + r * 32usize;
        let mut qv = f32::new(0.0f32);
        if live_q && d < head_dim {
            qv = f32::cast_from(qkv[q_idx * qkv_stride + head_off + d]);
        }
        q_reg[r] = qv;
        o_acc[r] = f32::new(0.0f32);
    }

    let mut m_running = f32::new(NEG_INF);
    let mut l_running = f32::new(0.0f32);

    let total_kv = comptime!(ATTN_BK * head_dim);
    let threads = comptime!(ATTN_WARPS * 32usize);
    let mut sk = SharedMemory::<bf16>::new(total_kv);
    let mut sv = SharedMemory::<bf16>::new(total_kv);

    let mut k_base = 0usize;
    while k_base < seq_len {
        let mut idx = tid;
        while idx < total_kv {
            let k_local = idx / head_dim;
            let d = idx % head_dim;
            let k_abs = k_base + k_local;
            if k_abs < seq_len {
                let row_base = k_abs * qkv_stride + head_off + d;
                sk[idx] = qkv[row_base + hidden];
                sv[idx] = qkv[row_base + 2usize * hidden];
            } else {
                sk[idx] = bf16::cast_from(0.0f32);
                sv[idx] = bf16::cast_from(0.0f32);
            }
            idx += threads;
        }
        sync_cube();

        let rem = seq_len - k_base;
        let mut tile_len = usize::new(ATTN_BK as i64);
        if rem < tile_len {
            tile_len = rem;
        }

        let mut my_score = f32::new(NEG_INF);
        for k in 0..tile_len {
            let k_row = k * head_dim;
            let mut part = f32::new(0.0f32);
            #[unroll]
            for r in 0..d_per_lane {
                let d = lane as usize + r * 32usize;
                if d < head_dim {
                    part += q_reg[r] * f32::cast_from(sk[k_row + d]);
                }
            }
            let dot = plane_sum(part) * scale;
            if lane == k as u32 {
                my_score = dot;
            }
        }

        let tile_max = plane_max(my_score);
        let new_m = max(m_running, tile_max);
        let mut rescale = f32::new(0.0f32);
        if m_running > f32::new(NEG_INF) {
            rescale = (m_running - new_m).exp();
        }
        #[unroll]
        for r in 0..d_per_lane {
            o_acc[r] = o_acc[r] * rescale;
        }

        let my_p = select(
            lane < tile_len as u32,
            (my_score - new_m).exp(),
            f32::new(0.0f32),
        );
        let tile_l = plane_sum(my_p);
        l_running = l_running * rescale + tile_l;
        m_running = new_m;

        for k in 0..tile_len {
            let p_k = plane_shuffle(my_p, k as u32);
            let v_row = k * head_dim;
            #[unroll]
            for r in 0..d_per_lane {
                let d = lane as usize + r * 32usize;
                if d < head_dim {
                    o_acc[r] += p_k * f32::cast_from(sv[v_row + d]);
                }
            }
        }

        sync_cube();
        k_base += comptime!(ATTN_BK);
    }

    if live_q {
        let inv_l = 1.0f32 / l_running;
        let out_row = q_idx * hidden + head_off;
        #[unroll]
        for r in 0..d_per_lane {
            let d = lane as usize + r * 32usize;
            if d < head_dim {
                out[out_row + d] = bf16::cast_from(o_acc[r] * inv_l);
            }
        }
    }
}

#[cfg(test)]
pub(in crate::models::nemotron_h) mod tests {
    use super::*;
    use crate::{
        format::attrs,
        jsonfacts, leaf,
        model_collection::{
            ModelPileSnapshot, model_collection_or_create, publish_model_fragment_into,
            snapshot_model_collection_local_latest,
        },
        models::nemotron_h::{
            ingress::config::{RadioVisionArgs, VisionConfig, VisionPreprocessorConfig},
            vision_input::{Pixels, Raster, prepare_image},
            vision_pile::{
                ROLE_BLOCK_ATTN_PROJ_BIAS, ROLE_BLOCK_ATTN_PROJ_WEIGHT, ROLE_BLOCK_ATTN_QKV_BIAS,
                ROLE_BLOCK_ATTN_QKV_WEIGHT, ROLE_BLOCK_MLP_FC1_BIAS, ROLE_BLOCK_MLP_FC1_WEIGHT,
                ROLE_BLOCK_MLP_FC2_BIAS, ROLE_BLOCK_MLP_FC2_WEIGHT, ROLE_BLOCK_NORM1_BIAS,
                ROLE_BLOCK_NORM1_WEIGHT, ROLE_BLOCK_NORM2_BIAS, ROLE_BLOCK_NORM2_WEIGHT,
                ROLE_CLS_TOKEN, ROLE_FINAL_LAYERNORM_BIAS, ROLE_FINAL_LAYERNORM_WEIGHT,
                ROLE_INPUT_NORM_MEAN, ROLE_INPUT_NORM_STD, ROLE_MLP1_FC1_WEIGHT,
                ROLE_MLP1_FC2_WEIGHT, ROLE_MLP1_NORM_WEIGHT, ROLE_PATCH_EMBEDDER, ROLE_POS_EMBED,
                ROLE_SUMMARY_IDXS, ROLE_VIDEO_PATCH_EMBEDDER, VISION_BLOCK, VISION_CONFIG,
                VISION_ROOT_KIND, load_vision_companion,
            },
        },
    };
    use ed25519_dalek::SigningKey;
    use std::time::Instant;
    use triblespace::core::blob::encodings::tensor::elements::{BF16, F32};
    use triblespace::prelude::*;

    fn test_device() -> (CudaDevice, ComputeClient<CudaRuntime>) {
        let dev = CudaDevice::default();
        let client = CudaRuntime::client(&dev);
        (dev, client)
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn read_bf16_vec(client: &ComputeClient<CudaRuntime>, h: &Handle) -> Vec<f32> {
        let raw = client.read_one(h.clone()).expect("GPU readback");
        raw.chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()
    }

    fn upload_bf16(client: &ComputeClient<CudaRuntime>, vals: &[f32]) -> Handle {
        client.create_from_slice(&bf16_bytes(vals))
    }

    fn store_bf16_op<const R: usize>(
        pile: &mut Pile,
        role: &str,
        dims: [u64; R],
        vals: &[f32],
    ) -> Fragment {
        let blob = leaf::leaf_blob::<BF16, R>(dims, bf16_bytes(vals).into()).unwrap();
        let handle = pile.put(blob).unwrap();
        let leaf_node = entity! { leaf::leaf::<BF16, R>(): handle };
        let leaf_id = leaf_node.root().unwrap();
        let mut frag = entity! { attrs::kind: role, attrs::weight: leaf_id };
        frag += leaf_node;
        frag
    }

    fn store_f32_op<const R: usize>(
        pile: &mut Pile,
        role: &str,
        dims: [u64; R],
        vals: &[f32],
    ) -> Fragment {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let blob = leaf::leaf_blob::<F32, R>(dims, bytes.into()).unwrap();
        let handle = pile.put(blob).unwrap();
        let leaf_node = entity! { leaf::leaf::<F32, R>(): handle };
        let leaf_id = leaf_node.root().unwrap();
        let mut frag = entity! { attrs::kind: role, attrs::weight: leaf_id };
        frag += leaf_node;
        frag
    }

    struct SyntheticSpec {
        hidden: usize,
        heads: usize,
        layers: usize,
        patch_size: usize,
        cpe_side: usize,
        min_patches: usize,
        max_patches: usize,
        num_cls: usize,
        num_registers: usize,
        projector_hidden: usize,
        llm_hidden: usize,
        final_ln: bool,
        cls_bias_value: f32,
    }

    fn make_config(spec: &SyntheticSpec) -> VisionCompanionConfig {
        let norm_mean = [0.5, 0.5, 0.5];
        let norm_std = [0.5, 0.5, 0.5];
        let cfg = VisionCompanionConfig {
            model_type: "nemotron_h_omni".into(),
            downsample_ratio: 0.5,
            ps_version: "v2".into(),
            patch_size: spec.patch_size,
            vit_hidden_size: spec.hidden,
            projector_hidden_size: spec.projector_hidden,
            llm_hidden_size: spec.llm_hidden,
            llm_layer_norm_epsilon: 1e-5,
            num_nextn_predict_layers: usize::from(spec.final_ln),
            vision_final_layernorm: spec.final_ln,
            img_context_token: "<image>".into(),
            img_context_token_id: 18,
            force_image_size: spec.patch_size * 2,
            image_tag_type: "internvl".into(),
            use_thumbnail: false,
            video_temporal_patch_size: 2,
            norm_mean,
            norm_std,
            vision_config: VisionConfig {
                model_type: "radio".into(),
                hidden_size: spec.hidden,
                num_hidden_layers: spec.layers,
                num_attention_heads: spec.heads,
                mlp_ratio: 4.0,
                patch_size: spec.patch_size,
                image_size: spec.patch_size * 2,
                max_img_size: spec.patch_size * spec.cpe_side,
                min_num_patches: spec.min_patches,
                max_num_patches: spec.max_patches,
                num_channels: 3,
                num_cls_tokens: spec.num_cls,
                num_registers: spec.num_registers,
                layer_norm_eps: 1e-6,
                layerscale_value: 1.0,
                drop_path_rate: 0.0,
                hidden_act: "gelu".into(),
                qkv_bias: true,
                use_swiglu_ffn: false,
                summary_idxs: vec![0, 1],
                video_temporal_patch_size: 2,
                norm_mean,
                norm_std,
                args: RadioVisionArgs {
                    cls_token_per_teacher: true,
                    cpe_max_size: spec.patch_size * spec.cpe_side,
                    max_num_patches: spec.max_patches,
                    min_num_patches: spec.min_patches,
                    model: "synthetic_radio".into(),
                    register_multiple: spec.num_cls + spec.num_registers,
                },
            },
            preprocessor: VisionPreprocessorConfig {
                downsample_factor: 2,
                downsample_ratio: 0.5,
                patch_size: spec.patch_size,
                min_num_patches: spec.min_patches,
                max_num_patches: spec.max_patches,
                norm_mean,
                norm_std,
                rescale_factor: 1.0 / 255.0,
                max_model_len: 16384,
                video_maintain_aspect_ratio: true,
                video_target_num_patches: spec.min_patches,
            },
        };
        cfg.validate().unwrap();
        cfg
    }

    struct TempVisionSnapshot {
        snapshot: ModelPileSnapshot,
        vision_root: Id,
        dir: std::path::PathBuf,
    }

    impl Drop for TempVisionSnapshot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn build_synthetic_companion_pile(spec: &SyntheticSpec) -> TempVisionSnapshot {
        let cfg = make_config(spec);
        let h = cfg.vit_hidden_size;
        let patch_dim = cfg.patch_input_dim().unwrap();
        let video_patch_dim = cfg.video_patch_input_dim().unwrap();
        let cpe_tokens = cfg.cpe_grid_tokens().unwrap();
        let prefix = cfg.total_prefix_tokens().unwrap();
        let qkv = cfg.qkv_out_dim().unwrap();
        let mlp = cfg.mlp_hidden_dim().unwrap();
        let proj_in = cfg.projector_input_dim().unwrap();
        let proj_h = cfg.projector_hidden_size;
        let llm_h = cfg.llm_hidden_size;

        let dir = std::env::temp_dir().join(format!(
            "mary_nemotron_vision_test_{}_{}",
            std::process::id(),
            rand::random::<u64>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let pile_path = dir.join("vision.pile");
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&pile_path)
            .unwrap();
        let mut pile = Pile::open(&pile_path).unwrap();
        let signer = SigningKey::generate(&mut rand::rngs::OsRng);
        let collection = model_collection_or_create(&mut pile, &signer).unwrap();

        let pattern = |len: usize, seed: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let x = ((i.wrapping_mul(37).wrapping_add(seed * 13)) % 29) as f32 - 14.0;
                    x * scale
                })
                .collect()
        };

        let mut members = Fragment::empty();
        members += store_f32_op(&mut pile, ROLE_INPUT_NORM_MEAN, [3, 1, 1], &[0.5, 0.5, 0.5]);
        members += store_f32_op(&mut pile, ROLE_INPUT_NORM_STD, [3, 1, 1], &[0.5, 0.5, 0.5]);
        members += store_bf16_op(
            &mut pile,
            ROLE_PATCH_EMBEDDER,
            [h as u64, patch_dim as u64],
            &pattern(h * patch_dim, 1, 0.02),
        );
        members += store_bf16_op(
            &mut pile,
            ROLE_VIDEO_PATCH_EMBEDDER,
            [h as u64, video_patch_dim as u64],
            &vec![0.0f32; h * video_patch_dim],
        );
        members += store_bf16_op(
            &mut pile,
            ROLE_POS_EMBED,
            [1, cpe_tokens as u64, h as u64],
            &pattern(cpe_tokens * h, 2, 0.01),
        );
        let cls_vals: Vec<f32> = (0..prefix * h)
            .map(|i| spec.cls_bias_value + ((i % 7) as f32 - 3.0) * 0.05)
            .collect();
        members += store_bf16_op(
            &mut pile,
            ROLE_CLS_TOKEN,
            [prefix as u64, h as u64],
            &cls_vals,
        );

        let mut summary_entries = Fragment::empty();
        for (idx, &v) in cfg.vision_config.summary_idxs.iter().enumerate() {
            summary_entries += entity! {
                attrs::index: idx as u64,
                jsonfacts::attrs::json_int: v,
            };
        }
        members += entity! { attrs::kind: ROLE_SUMMARY_IDXS, attrs::member*: summary_entries };

        if cfg.vision_final_layernorm {
            members += store_bf16_op(
                &mut pile,
                ROLE_FINAL_LAYERNORM_WEIGHT,
                [h as u64],
                &vec![1.0f32; h],
            );
            members += store_bf16_op(
                &mut pile,
                ROLE_FINAL_LAYERNORM_BIAS,
                [h as u64],
                &vec![0.0f32; h],
            );
        }

        members += store_bf16_op(
            &mut pile,
            ROLE_MLP1_NORM_WEIGHT,
            [proj_in as u64],
            &vec![1.0f32; proj_in],
        );
        members += store_bf16_op(
            &mut pile,
            ROLE_MLP1_FC1_WEIGHT,
            [proj_h as u64, proj_in as u64],
            &pattern(proj_h * proj_in, 10, 0.01),
        );
        members += store_bf16_op(
            &mut pile,
            ROLE_MLP1_FC2_WEIGHT,
            [llm_h as u64, proj_h as u64],
            &pattern(llm_h * proj_h, 11, 0.01),
        );

        for b in 0..cfg.vision_config.num_hidden_layers {
            let mut ops = Fragment::empty();
            ops += store_bf16_op(
                &mut pile,
                ROLE_BLOCK_NORM1_WEIGHT,
                [h as u64],
                &vec![1.0f32; h],
            );
            ops += store_bf16_op(
                &mut pile,
                ROLE_BLOCK_NORM1_BIAS,
                [h as u64],
                &vec![0.0f32; h],
            );
            ops += store_bf16_op(
                &mut pile,
                ROLE_BLOCK_ATTN_QKV_WEIGHT,
                [qkv as u64, h as u64],
                &pattern(qkv * h, 20 + b * 6, 0.015),
            );
            ops += store_bf16_op(
                &mut pile,
                ROLE_BLOCK_ATTN_QKV_BIAS,
                [qkv as u64],
                &pattern(qkv, 21 + b * 6, 0.01),
            );
            ops += store_bf16_op(
                &mut pile,
                ROLE_BLOCK_ATTN_PROJ_WEIGHT,
                [h as u64, h as u64],
                &pattern(h * h, 22 + b * 6, 0.015),
            );
            ops += store_bf16_op(
                &mut pile,
                ROLE_BLOCK_ATTN_PROJ_BIAS,
                [h as u64],
                &vec![0.0f32; h],
            );
            ops += store_bf16_op(
                &mut pile,
                ROLE_BLOCK_NORM2_WEIGHT,
                [h as u64],
                &vec![1.0f32; h],
            );
            ops += store_bf16_op(
                &mut pile,
                ROLE_BLOCK_NORM2_BIAS,
                [h as u64],
                &vec![0.0f32; h],
            );
            ops += store_bf16_op(
                &mut pile,
                ROLE_BLOCK_MLP_FC1_WEIGHT,
                [mlp as u64, h as u64],
                &pattern(mlp * h, 23 + b * 6, 0.015),
            );
            ops += store_bf16_op(
                &mut pile,
                ROLE_BLOCK_MLP_FC1_BIAS,
                [mlp as u64],
                &pattern(mlp, 24 + b * 6, 0.01),
            );
            ops += store_bf16_op(
                &mut pile,
                ROLE_BLOCK_MLP_FC2_WEIGHT,
                [h as u64, mlp as u64],
                &pattern(h * mlp, 25 + b * 6, 0.015),
            );
            ops += store_bf16_op(
                &mut pile,
                ROLE_BLOCK_MLP_FC2_BIAS,
                [h as u64],
                &vec![0.0f32; h],
            );
            members += entity! {
                attrs::kind: VISION_BLOCK,
                attrs::index: b as u64,
                attrs::member*: ops,
            };
        }

        let cfg_val = serde_json::to_value(&cfg).unwrap();
        let mut cfg_facts = Fragment::empty();
        let cfg_root = jsonfacts::save_json(&cfg_val, &mut pile, &mut cfg_facts).unwrap();
        let mut cfg_member = entity! { attrs::kind: VISION_CONFIG, attrs::member: cfg_root };
        cfg_member += cfg_facts;
        members += cfg_member;

        let text_root = ufoid();
        let mut root_frag = entity! { attrs::member*: members };
        let vision_root = root_frag.root().unwrap();
        root_frag += entity! {
            ExclusiveId::force_ref(&vision_root) @
                attrs::kind: VISION_ROOT_KIND,
                attrs::model_root: text_root,
        };
        publish_model_fragment_into(&mut pile, &signer, collection, root_frag).unwrap();
        pile.refresh().unwrap();
        let snapshot = snapshot_model_collection_local_latest(&mut pile).unwrap();
        pile.close().unwrap();
        TempVisionSnapshot {
            snapshot,
            vision_root,
            dir,
        }
    }

    #[test]
    fn pos_embed_bilinear_interpolation_and_crop_gpu() {
        let (_dev, client) = test_device();
        // 4x4 grid, hidden = 2: channel 0 = row index, channel 1 = col index.
        let max_side = 4usize;
        let hidden = 2usize;
        let mut grid = Vec::with_capacity(max_side * max_side * hidden);
        for r in 0..max_side {
            for c in 0..max_side {
                grid.push(r as f32);
                grid.push(c as f32);
            }
        }
        let pos_h = upload_bf16(&client, &grid);

        // 1. Identity (4x4 -> 4x4)
        let out_id = launch_interpolate_pos_embed(&client, &pos_h, max_side, 4, 4, hidden).unwrap();
        let got_id = read_bf16_vec(&client, &out_id);
        assert_eq!(got_id, grid);

        // 2. Rectangular downsample + crop: 4x4 -> square max_dim=2, cropped to 2x2 and 1x2.
        // At max_dim=2, scale=2.0: sy(0) = 0.5*2 - 0.5 = 0.5, sy(1) = 1.5*2 - 0.5 = 2.5.
        let out_rect =
            launch_interpolate_pos_embed(&client, &pos_h, max_side, 1, 2, hidden).unwrap();
        let got_rect = read_bf16_vec(&client, &out_rect);
        assert_eq!(got_rect.len(), 1 * 2 * 2);
        // (oy=0, ox=0) -> (sy=0.5, sx=0.5); (oy=0, ox=1) -> (sy=0.5, sx=2.5).
        assert!((got_rect[0] - 0.5).abs() < 1e-2);
        assert!((got_rect[1] - 0.5).abs() < 1e-2);
        assert!((got_rect[2] - 0.5).abs() < 1e-2);
        assert!((got_rect[3] - 2.5).abs() < 1e-2);

        // 3. Upsample + crop: 4x4 -> square max_dim=6, cropped to 2x6.
        // scale = 4/6: sy(0) = max(0, 0.5*4/6 - 0.5) = 0, sy(1) = 1.5*4/6 - 0.5 = 0.5.
        // sx(5) = min(3, 5.5*4/6 - 0.5) = 3.0.
        let out_up = launch_interpolate_pos_embed(&client, &pos_h, max_side, 2, 6, hidden).unwrap();
        let got_up = read_bf16_vec(&client, &out_up);
        assert!((got_up[0] - 0.0).abs() < 1e-2);
        assert!((got_up[1] - 0.0).abs() < 1e-2);
        // (oy=1, ox=5) is token 11
        assert!((got_up[11 * 2] - 0.5).abs() < 1e-2);
        assert!((got_up[11 * 2 + 1] - 3.0).abs() < 1e-2);
    }

    #[test]
    fn cls_token_prepend_and_slice_gpu() {
        let (_dev, client) = test_device();
        let cls = vec![10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0]; // [2, 4]
        let patches = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ]; // [3, 4]
        let pos = vec![0.5; 12];

        let cls_h = upload_bf16(&client, &cls);
        let p_h = upload_bf16(&client, &patches);
        let pos_h = upload_bf16(&client, &pos);

        let seq_h = launch_prepend_cls_and_add_pos(&client, &cls_h, &p_h, &pos_h, 2, 3, 4).unwrap();
        let seq = read_bf16_vec(&client, &seq_h);
        assert_eq!(&seq[..8], &cls[..]);
        for i in 0..12 {
            assert!((seq[8 + i] - (patches[i] + 0.5)).abs() < 1e-2);
        }

        let sliced_h = launch_slice_rows(&client, &seq_h, 2, 3, 4, 12);
        let sliced = read_bf16_vec(&client, &sliced_h);
        assert_eq!(&sliced[..], &seq[8..]);
    }

    #[test]
    fn pixel_shuffle_v2_axis_mapping_distinguishes_v2_from_v1_gpu() {
        let (_dev, client) = test_device();
        let patch_rows = 4usize;
        let patch_cols = 6usize;
        let factor = 2usize;
        let hidden = 2usize;
        let token_rows = patch_rows / factor; // 2
        let token_cols = patch_cols / factor; // 3
        let out_dim = factor * factor * hidden; // 8

        let mut input = Vec::with_capacity(patch_rows * patch_cols * hidden);
        for r in 0..patch_rows {
            for c in 0..patch_cols {
                for d in 0..hidden {
                    // Unique exact integer in BF16 range (< 256).
                    input.push((r * 32 + c * 4 + d + 1) as f32);
                }
            }
        }
        let in_h = upload_bf16(&client, &input);
        let out_h = launch_pixel_shuffle_v2(&client, &in_h, patch_rows, patch_cols, factor, hidden)
            .unwrap();
        let got = read_bf16_vec(&client, &out_h);
        assert_eq!(got.len(), token_rows * token_cols * out_dim);

        let mut expected_v2 = vec![0.0f32; got.len()];
        let mut expected_v1 = vec![0.0f32; got.len()];
        for r_out in 0..token_rows {
            for c_out in 0..token_cols {
                let tok_v2 = r_out * token_cols + c_out;
                let tok_v1 = c_out * token_rows + r_out;
                for dr in 0..factor {
                    for dc in 0..factor {
                        let r_in = r_out * factor + dr;
                        let c_in = c_out * factor + dc;
                        for d in 0..hidden {
                            let ch = (dr * factor + dc) * hidden + d;
                            let val = input[(r_in * patch_cols + c_in) * hidden + d];
                            expected_v2[tok_v2 * out_dim + ch] = val;
                            expected_v1[tok_v1 * out_dim + ch] = val;
                        }
                    }
                }
            }
        }
        assert_eq!(
            got, expected_v2,
            "pixel_shuffle output must match v2 exactly"
        );
        assert_ne!(
            got, expected_v1,
            "non-square test must distinguish v2 from transposed v1"
        );
    }

    #[test]
    fn layernorm_rmsnorm_gelu_relu2_gpu() {
        let (_dev, client) = test_device();
        // LayerNorm on 2 rows of width 4.
        // Row 0: [1, 3, 5, 7] -> mean=4, var=5, inv_std = 1/sqrt(5 + 1e-6).
        // Row 1: [-2, -2, 2, 2] -> mean=0, var=4, inv_std = 1/sqrt(4 + 1e-6) = 0.5.
        let x = vec![1.0, 3.0, 5.0, 7.0, -2.0, -2.0, 2.0, 2.0];
        let w = vec![2.0, 1.0, 0.5, 1.0];
        let b = vec![0.25, -0.5, 0.0, 1.0];
        let x_h = upload_bf16(&client, &x);
        let w_h = upload_bf16(&client, &w);
        let b_h = upload_bf16(&client, &b);
        let ln_out = client.empty(x.len() * 2);
        unsafe {
            layernorm_bf16_kernel::launch_unchecked::<CudaRuntime>(
                &client,
                CubeCount::Static(2, 1, 1),
                CubeDim::new_1d(NORM_THREADS as u32),
                ArrayArg::from_raw_parts(x_h.clone(), x.len()),
                ArrayArg::from_raw_parts(w_h.clone(), 4),
                ArrayArg::from_raw_parts(b_h.clone(), 4),
                ArrayArg::from_raw_parts(ln_out.clone(), x.len()),
                4,
                1e-6f32,
            );
        }
        let got_ln = read_bf16_vec(&client, &ln_out);
        let inv0 = 1.0f32 / (5.0f32 + 1e-6).sqrt();
        let want_ln = [
            (-3.0 * inv0) * 2.0 + 0.25,
            (-1.0 * inv0) * 1.0 - 0.5,
            (1.0 * inv0) * 0.5,
            (3.0 * inv0) * 1.0 + 1.0,
            -1.0 * 2.0 + 0.25,
            -1.0 * 1.0 - 0.5,
            1.0 * 0.5,
            1.0 * 1.0 + 1.0,
        ];
        for (i, (&g, &e)) in got_ln.iter().zip(want_ln.iter()).enumerate() {
            assert!((g - e).abs() < 2e-2, "ln[{i}]: got {g}, want {e}");
        }

        // RMSNorm on row [3, 4, 0, 0] -> mean_sq = 25/4 = 6.25 -> rms = 2.5 -> [1.2, 1.6, 0, 0] * w.
        let rx = vec![3.0, 4.0, 0.0, 0.0];
        let rx_h = upload_bf16(&client, &rx);
        let rms_out = client.empty(rx.len() * 2);
        unsafe {
            rmsnorm_bf16_kernel::launch_unchecked::<CudaRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(NORM_THREADS as u32),
                ArrayArg::from_raw_parts(rx_h, 4),
                ArrayArg::from_raw_parts(w_h, 4),
                ArrayArg::from_raw_parts(rms_out.clone(), 4),
                4,
                1e-5f32,
            );
        }
        let got_rms = read_bf16_vec(&client, &rms_out);
        assert!((got_rms[0] - 2.4).abs() < 2e-2);
        assert!((got_rms[1] - 1.6).abs() < 2e-2);
        assert_eq!(got_rms[2], 0.0);
        assert_eq!(got_rms[3], 0.0);

        // GELU (exact erf) and ReLU^2 on [-2.0, -1.0, 0.0, 1.0, 2.0].
        let act_in = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        let act_h = upload_bf16(&client, &act_in);
        let gelu_out = client.empty(act_in.len() * 2);
        let relu2_out = client.empty(act_in.len() * 2);
        unsafe {
            gelu_erf_bf16_kernel::launch_unchecked::<CudaRuntime>(
                &client,
                elemwise_grid(&client, act_in.len()),
                CubeDim::new_1d(ELEMWISE_THREADS),
                ArrayArg::from_raw_parts(act_h.clone(), act_in.len()),
                ArrayArg::from_raw_parts(gelu_out.clone(), act_in.len()),
                act_in.len(),
            );
            relu2_bf16_kernel::launch_unchecked::<CudaRuntime>(
                &client,
                elemwise_grid(&client, act_in.len()),
                CubeDim::new_1d(ELEMWISE_THREADS),
                ArrayArg::from_raw_parts(act_h, act_in.len()),
                ArrayArg::from_raw_parts(relu2_out.clone(), act_in.len()),
                act_in.len(),
            );
        }
        let got_gelu = read_bf16_vec(&client, &gelu_out);
        let want_gelu = [-0.04550026f32, -0.15865525, 0.0, 0.84134475, 1.9544997];
        for (i, (&g, &e)) in got_gelu.iter().zip(want_gelu.iter()).enumerate() {
            assert!((g - e).abs() < 2e-2, "gelu[{i}]: got {g}, want {e}");
        }
        let got_relu2 = read_bf16_vec(&client, &relu2_out);
        assert_eq!(got_relu2, vec![0.0, 0.0, 0.0, 1.0, 4.0]);
    }

    #[test]
    fn fused_qkv_tiled_noncausal_attention_gpu() {
        let (_dev, client) = test_device();

        // Case 1: small non-tile-aligned seq_len=5, heads=2, head_dim=4.
        // Head 0: all K equal -> uniform average of V across all 5 tokens (verifies non-causal!).
        // Head 1: Q[0] strongly selects K[4] (last token!), proving token 0 attends to token 4.
        let seq = 5usize;
        let heads = 2usize;
        let d = 4usize;
        let h = heads * d;
        let mut qkv = vec![0.0f32; seq * 3 * h];
        for s in 0..seq {
            // Head 0: Q=0, K=0, V[s] = [s+1, 2*(s+1), 0, -1]
            qkv[s * 3 * h + 2 * h] = (s + 1) as f32;
            qkv[s * 3 * h + 2 * h + 1] = 2.0 * (s + 1) as f32;
            qkv[s * 3 * h + 2 * h + 3] = -1.0;

            // Head 1: Q[s] = [10, 0, 0, 0]; K[4] = [10, 0, 0, 0], K[0..4] = [-10, 0, 0, 0].
            // V[4] = [7, 8, 9, 10], V[0..4] = [0, 0, 0, 0].
            qkv[s * 3 * h + d] = 10.0;
            qkv[s * 3 * h + h + d] = if s == 4 { 10.0 } else { -10.0 };
            if s == 4 {
                qkv[s * 3 * h + 2 * h + d] = 7.0;
                qkv[s * 3 * h + 2 * h + d + 1] = 8.0;
                qkv[s * 3 * h + 2 * h + d + 2] = 9.0;
                qkv[s * 3 * h + 2 * h + d + 3] = 10.0;
            }
        }
        let qkv_h = upload_bf16(&client, &qkv);
        let out_h =
            launch_noncausal_flash_attention(&client, &qkv_h, seq, heads, d, (d as f32).powf(-0.5))
                .unwrap();
        let got = read_bf16_vec(&client, &out_h);
        for s in 0..seq {
            // Head 0 mean of [1..=5] = 3.0, mean of [2,4,6,8,10] = 6.0.
            assert!((got[s * h] - 3.0).abs() < 2e-2);
            assert!((got[s * h + 1] - 6.0).abs() < 2e-2);
            assert!((got[s * h + 2] - 0.0).abs() < 1e-2);
            assert!((got[s * h + 3] + 1.0).abs() < 2e-2);
            // Head 1 attends exclusively to s=4 (including for s=0!).
            assert!((got[s * h + d] - 7.0).abs() < 2e-2);
            assert!((got[s * h + d + 1] - 8.0).abs() < 2e-2);
            assert!((got[s * h + d + 2] - 9.0).abs() < 2e-2);
            assert!((got[s * h + d + 3] - 10.0).abs() < 2e-2);
        }

        // Case 2: Production head_dim=80 (non-power-of-2), num_heads=16, seq_len=1034 (1024+10,
        // non-tile-aligned across multiple BK=32 tiles and ATTN_WARPS=4 query tiles).
        // Each head selects a distinct key `target_k = seq_len - 1 - head` so every query row must
        // attend past multiple tiles and recover V[target_k, head, :].
        let seq_prod = 1034usize;
        let heads_prod = 16usize;
        let d_prod = 80usize;
        let h_prod = heads_prod * d_prod;
        let mut qkv_prod = vec![0.0f32; seq_prod * 3 * h_prod];
        for head in 0..heads_prod {
            let target_k = seq_prod - 1 - head;
            for s in 0..seq_prod {
                let base = s * 3 * h_prod + head * d_prod;
                // Put signal on dim 79 (last dim of head_dim=80, spanning the 3rd lane pass!).
                qkv_prod[base + 79] = 16.0;
                qkv_prod[base + h_prod + 79] = if s == target_k { 16.0 } else { -16.0 };
                if s == target_k {
                    for j in 0..d_prod {
                        qkv_prod[base + 2 * h_prod + j] = (head + 1) as f32 + j as f32 * 0.25;
                    }
                }
            }
        }
        let qkv_prod_h = upload_bf16(&client, &qkv_prod);
        let out_prod_h = launch_noncausal_flash_attention(
            &client,
            &qkv_prod_h,
            seq_prod,
            heads_prod,
            d_prod,
            (d_prod as f32).powf(-0.5),
        )
        .unwrap();
        let got_prod = read_bf16_vec(&client, &out_prod_h);
        // Check first, middle, and last query rows across all 16 heads and all 80 dims.
        for &q_row in &[0usize, 517, 1033] {
            for head in 0..heads_prod {
                for j in 0..d_prod {
                    let want = (head + 1) as f32 + j as f32 * 0.25;
                    let g = got_prod[q_row * h_prod + head * d_prod + j];
                    assert!(
                        (g - want).abs() < 0.2,
                        "q={q_row} head={head} d={j}: got {g}, want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn end_to_end_synthetic_companion_pile_round_trip_gpu() {
        let (dev, client) = test_device();
        let base_spec = SyntheticSpec {
            hidden: 32,
            heads: 4,
            layers: 2,
            patch_size: 4,
            cpe_side: 4,
            min_patches: 4,
            max_patches: 16,
            num_cls: 2,
            num_registers: 2,
            projector_hidden: 64,
            llm_hidden: 16,
            final_ln: true,
            cls_bias_value: 0.1,
        };

        let fixture_a = build_synthetic_companion_pile(&base_spec);
        let views_a = load_vision_companion(&fixture_a.snapshot, fixture_a.vision_root).unwrap();
        let tower_a = NemotronVisionTower::from_views(&views_a, dev.clone()).unwrap();

        // 8x16 image with patch_size=4 -> 2x4 patches -> 1x2 = 2 image tokens.
        let mut rgb1 = vec![0u8; 8 * 16 * 3];
        for (i, px) in rgb1.iter_mut().enumerate() {
            *px = ((i * 19 + 7) % 256) as u8;
        }
        let prep1 = prepare_image(
            tower_a.config(),
            Raster {
                width: 16,
                height: 8,
                pixels: Pixels::Rgb8(&rgb1),
            },
        )
        .unwrap();
        assert_eq!((prep1.patch_rows(), prep1.patch_cols()), (2, 4));
        assert_eq!(prep1.num_image_tokens(), 2);

        let out1 = tower_a.encode_image(&prep1).unwrap();
        assert_eq!(out1.meta.shape().as_slice(), &[2, 16]);
        assert_eq!(out1.dtype, DType::BF16);
        let vals1 = read_bf16_vec(&client, &out1.handle);
        assert!(vals1.iter().all(|v| v.is_finite()));

        // Determinism: repeating on the same input gives bit-identical output.
        let out1_repeat = tower_a.encode_image(&prep1).unwrap();
        assert_eq!(vals1, read_bf16_vec(&client, &out1_repeat.handle));

        // Analytical sensitivity 1: changing an image pixel changes projected tokens.
        let mut rgb2 = rgb1.clone();
        rgb2[0] = rgb2[0].wrapping_add(120);
        rgb2[1] = rgb2[1].wrapping_add(90);
        let prep2 = prepare_image(
            tower_a.config(),
            Raster {
                width: 16,
                height: 8,
                pixels: Pixels::Rgb8(&rgb2),
            },
        )
        .unwrap();
        let out2 = tower_a.encode_image(&prep2).unwrap();
        let vals2 = read_bf16_vec(&client, &out2.handle);
        let max_diff_px = vals1
            .iter()
            .zip(vals2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_px > 1e-4,
            "modifying image pixels must change projected tokens (max_diff={max_diff_px})"
        );

        // Analytical sensitivity 2: changing cls_token affects projected tokens via self-attention
        // while keeping output count fixed at num_image_tokens (cls tokens are sliced off).
        let cls_spec = SyntheticSpec {
            cls_bias_value: 2.5,
            ..base_spec
        };
        let fixture_b = build_synthetic_companion_pile(&cls_spec);
        let views_b = load_vision_companion(&fixture_b.snapshot, fixture_b.vision_root).unwrap();
        let tower_b = NemotronVisionTower::from_views(&views_b, dev.clone()).unwrap();
        let out_cls = tower_b.encode_image(&prep1).unwrap();
        assert_eq!(out_cls.meta.shape().as_slice(), &[2, 16]);
        let vals_cls = read_bf16_vec(&client, &out_cls.handle);
        let max_diff_cls = vals1
            .iter()
            .zip(vals_cls.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_cls > 1e-4,
            "modifying cls_token must influence patches through self-attention (max_diff={max_diff_cls})"
        );

        // Also verify vision_final_layernorm = false path.
        let no_ln_spec = SyntheticSpec {
            final_ln: false,
            ..base_spec
        };
        let fixture_c = build_synthetic_companion_pile(&no_ln_spec);
        let views_c = load_vision_companion(&fixture_c.snapshot, fixture_c.vision_root).unwrap();
        let tower_c = NemotronVisionTower::from_views(&views_c, dev).unwrap();
        let out_noln = tower_c.encode_image(&prep1).unwrap();
        assert_eq!(out_noln.meta.shape().as_slice(), &[2, 16]);
        let vals_noln = read_bf16_vec(&client, &out_noln.handle);
        assert!(vals_noln.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn production_shape_vision_forward_smoke_gpu() {
        let (dev, client) = test_device();
        // Full production tensor widths (hidden=1280, heads=16, head_dim=80, mlp=5120,
        // cpe=128x128, prefix=10, projector_in=5120, projector_h=20480, llm_h=4096) with 2 ViT
        // blocks: exercises every production GEMM shape, head_dim=80 FlashAttention, 128x128 CPE
        // interpolation, pixel_shuffle v2, and full mlp1 projector without OOM or [S,S] blowup.
        let spec = SyntheticSpec {
            hidden: 1280,
            heads: 16,
            layers: 2,
            patch_size: 16,
            cpe_side: 128,
            min_patches: 1024,
            max_patches: 13312,
            num_cls: 3,
            num_registers: 7,
            projector_hidden: 20480,
            llm_hidden: 4096,
            final_ln: true,
            cls_bias_value: 0.05,
        };
        let fixture = build_synthetic_companion_pile(&spec);
        let views = load_vision_companion(&fixture.snapshot, fixture.vision_root).unwrap();
        let tower = NemotronVisionTower::from_views(&views, dev).unwrap();

        // Case A: 512x512 -> 32x32 = 1024 patches (S = 1034) -> [256, 4096] BF16.
        let rgb_sq: Vec<u8> = (0..512 * 512 * 3).map(|i| (i % 251) as u8).collect();
        let prep_sq = prepare_image(
            tower.config(),
            Raster {
                width: 512,
                height: 512,
                pixels: Pixels::Rgb8(&rgb_sq),
            },
        )
        .unwrap();
        assert_eq!((prep_sq.patch_rows(), prep_sq.patch_cols()), (32, 32));
        let t0 = Instant::now();
        let out_sq = tower.encode_image(&prep_sq).unwrap();
        let dt_sq_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(out_sq.meta.shape().as_slice(), &[256, 4096]);
        assert_eq!(out_sq.dtype, DType::BF16);
        let vals_sq = read_bf16_vec(&client, &out_sq.handle);
        assert!(vals_sq.iter().all(|v| v.is_finite()));

        // Case B: 1920x1080 -> 68x120 = 8160 patches (S = 8170) -> [2040, 4096] BF16.
        // Proves tiled FlashAttention handles high-resolution dynamic grids without [S,S] blowup.
        let rgb_hd: Vec<u8> = (0..1920 * 1080 * 3)
            .map(|i| ((i * 7) % 251) as u8)
            .collect();
        let prep_hd = prepare_image(
            tower.config(),
            Raster {
                width: 1920,
                height: 1080,
                pixels: Pixels::Rgb8(&rgb_hd),
            },
        )
        .unwrap();
        assert_eq!((prep_hd.patch_rows(), prep_hd.patch_cols()), (68, 120));
        assert_eq!(prep_hd.num_image_tokens(), 2040);
        let t1 = Instant::now();
        let out_hd = tower.encode_image(&prep_hd).unwrap();
        let dt_hd_ms = t1.elapsed().as_secs_f64() * 1e3;
        assert_eq!(out_hd.meta.shape().as_slice(), &[2040, 4096]);
        assert_eq!(out_hd.dtype, DType::BF16);
        let vals_hd = read_bf16_vec(&client, &out_hd.handle);
        assert!(vals_hd.iter().all(|v| v.is_finite()));

        eprintln!(
            "production_shape_vision_forward_smoke_gpu (2-block hidden=1280 heads=16 d=80): \
             512x512 (S=1034 -> [256,4096]) {:.1} ms; 1920x1080 (S=8170 -> [2040,4096]) {:.1} ms",
            dt_sq_ms, dt_hd_ms
        );
    }

    pub(in crate::models::nemotron_h) fn synthetic_tower_for_llm_hidden(
        device: CudaDevice,
        llm_hidden: usize,
    ) -> std::sync::Arc<NemotronVisionTower> {
        let spec = SyntheticSpec {
            hidden: 64,
            heads: 2,
            layers: 1,
            patch_size: 4,
            cpe_side: 8,
            min_patches: 4,
            max_patches: 16,
            num_cls: 2,
            num_registers: 2,
            projector_hidden: 128,
            llm_hidden,
            final_ln: false,
            cls_bias_value: 0.0,
        };
        let fixture = build_synthetic_companion_pile(&spec);
        let views = load_vision_companion(&fixture.snapshot, fixture.vision_root).unwrap();
        std::sync::Arc::new(NemotronVisionTower::from_views(&views, device).unwrap())
    }
}
