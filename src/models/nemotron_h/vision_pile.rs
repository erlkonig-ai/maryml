//! Native Nemotron-H vision companion graph reader over a frozen [`ModelSnapshot`].
//!
//! A vision companion is a separately loadable model root (`attrs::kind:
//! "nemotron-h-vision"`) explicitly linked to its paired Nemotron text
//! checkpoint root via `attrs::model_root`. Text-only roots and text-only
//! queries are unaffected.
//!
//! All tensor queries are open-world (`find!`/`pattern!`), strictly typed via
//! `leaf::leaf::<T, R>()`, and zero-copy (`TensorView` borrows the snapshot's
//! mapped blobs directly in native BF16/F32). Missing typed facts are negative
//! matches or explicit missing-role errors; a matched handle whose blob is
//! unavailable or corrupt is always an explicit error, never silently skipped.

use super::ingress::config::VisionCompanionConfig;
use crate::{format::attrs, jsonfacts, leaf, model_collection::ModelSnapshot};
use anyhow::{Context, Result, bail, ensure};
use triblespace::core::blob::{
    Blob,
    encodings::tensor::{
        MAX_RANK, TENSOR_HEADER_LEN, Tensor, TensorElement, TensorView,
        elements::{BF16, F32},
    },
};
use triblespace::prelude::*;

pub const VISION_ROOT_KIND: &str = "nemotron-h-vision";
pub const VISION_CONFIG: &str = "nemotron-h-vision-config";
pub const VISION_BLOCK: &str = "nemotron-h-vision-block";

pub const ROLE_INPUT_NORM_MEAN: &str = "vision.input_conditioner.norm_mean";
pub const ROLE_INPUT_NORM_STD: &str = "vision.input_conditioner.norm_std";
pub const ROLE_PATCH_EMBEDDER: &str = "vision.patch_generator.embedder.weight";
pub const ROLE_VIDEO_PATCH_EMBEDDER: &str = "vision.patch_generator.video_embedder.weight";
pub const ROLE_POS_EMBED: &str = "vision.patch_generator.pos_embed";
pub const ROLE_CLS_TOKEN: &str = "vision.patch_generator.cls_token";
pub const ROLE_SUMMARY_IDXS: &str = "vision.summary_idxs";
pub const ROLE_FINAL_LAYERNORM_WEIGHT: &str = "vision_projector.vision_final_layernorm.weight";
pub const ROLE_FINAL_LAYERNORM_BIAS: &str = "vision_projector.vision_final_layernorm.bias";
pub const ROLE_MLP1_NORM_WEIGHT: &str = "projector.mlp1.norm.weight";
pub const ROLE_MLP1_FC1_WEIGHT: &str = "projector.mlp1.fc1.weight";
pub const ROLE_MLP1_FC2_WEIGHT: &str = "projector.mlp1.fc2.weight";

pub const ROLE_BLOCK_NORM1_WEIGHT: &str = "vision.block.norm1.weight";
pub const ROLE_BLOCK_NORM1_BIAS: &str = "vision.block.norm1.bias";
pub const ROLE_BLOCK_ATTN_QKV_WEIGHT: &str = "vision.block.attn.qkv.weight";
pub const ROLE_BLOCK_ATTN_QKV_BIAS: &str = "vision.block.attn.qkv.bias";
pub const ROLE_BLOCK_ATTN_PROJ_WEIGHT: &str = "vision.block.attn.proj.weight";
pub const ROLE_BLOCK_ATTN_PROJ_BIAS: &str = "vision.block.attn.proj.bias";
pub const ROLE_BLOCK_NORM2_WEIGHT: &str = "vision.block.norm2.weight";
pub const ROLE_BLOCK_NORM2_BIAS: &str = "vision.block.norm2.bias";
pub const ROLE_BLOCK_MLP_FC1_WEIGHT: &str = "vision.block.mlp.fc1.weight";
pub const ROLE_BLOCK_MLP_FC1_BIAS: &str = "vision.block.mlp.fc1.bias";
pub const ROLE_BLOCK_MLP_FC2_WEIGHT: &str = "vision.block.mlp.fc2.weight";
pub const ROLE_BLOCK_MLP_FC2_BIAS: &str = "vision.block.mlp.fc2.bias";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionTensorDtype {
    Bf16,
    F32,
    I64,
}

/// One resolved dense vision/projector tensor borrowing its pile payload zero-copy.
#[derive(Debug)]
pub struct VisionTensorView {
    pub operation: Id,
    pub role: &'static str,
    pub dtype: VisionTensorDtype,
    pub view: TensorView,
}

#[derive(Debug)]
pub struct VisionLayerNormViews {
    pub weight: VisionTensorView,
    pub bias: VisionTensorView,
}

#[derive(Debug)]
pub struct VisionLinearBiasViews {
    pub weight: VisionTensorView,
    pub bias: VisionTensorView,
}

#[derive(Debug)]
pub struct VisionBlockViews {
    pub block_index: usize,
    pub block_id: Id,
    pub norm1: VisionLayerNormViews,
    pub attn_qkv: VisionLinearBiasViews,
    pub attn_proj: VisionLinearBiasViews,
    pub norm2: VisionLayerNormViews,
    pub mlp_fc1: VisionLinearBiasViews,
    pub mlp_fc2: VisionLinearBiasViews,
}

/// Native fact representation of `vision_model.summary_idxs` (`I64 [N]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionSummaryIdxsView {
    pub operation: Id,
    pub role: &'static str,
    pub values: Vec<i64>,
}

impl VisionSummaryIdxsView {
    pub fn shape(&self) -> [u64; 1] {
        [self.values.len() as u64]
    }

    pub fn byte_len(&self) -> usize {
        self.values.len() * std::mem::size_of::<i64>()
    }

    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len());
        for &value in &self.values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }
}

/// All validated zero-copy tensor views of one vision companion.
#[derive(Debug)]
pub struct VisionCompanionViews {
    pub vision_root: Id,
    pub config: VisionCompanionConfig,
    pub input_norm_mean: VisionTensorView,
    pub input_norm_std: VisionTensorView,
    pub patch_embedder: VisionTensorView,
    pub video_patch_embedder: VisionTensorView,
    pub pos_embed: VisionTensorView,
    pub cls_token: VisionTensorView,
    pub summary_idxs: VisionSummaryIdxsView,
    pub vision_final_layernorm: Option<VisionLayerNormViews>,
    pub mlp1_norm: VisionTensorView,
    pub mlp1_fc1: VisionTensorView,
    pub mlp1_fc2: VisionTensorView,
    pub blocks: Vec<VisionBlockViews>,
}

/// One resolved tensor entry in a companion manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionTensorManifestEntry {
    pub block_index: Option<usize>,
    pub role: &'static str,
    pub operation: Id,
    pub dtype: VisionTensorDtype,
    pub shape: Vec<u64>,
    pub byte_len: usize,
    pub safetensor_path: Option<String>,
}

/// Complete validated tensor manifest for one vision companion.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionCompanionManifest {
    pub vision_root: Id,
    pub text_roots: Vec<Id>,
    pub config: VisionCompanionConfig,
    pub entries: Vec<VisionTensorManifestEntry>,
}

/// Every vision companion explicitly paired with `text_root` via `attrs::model_root`.
pub fn vision_companions<S>(
    snapshot: &ModelSnapshot<S>,
    text_root: Id,
) -> impl Iterator<Item = Id> + '_ {
    find!(vision_root: Id, pattern!(snapshot.facts(), [
        { ?vision_root @ attrs::kind: VISION_ROOT_KIND, attrs::model_root: text_root }
    ]))
}

/// Every indexed ViT block container under `vision_root` at `index`.
pub fn vision_blocks<S>(
    snapshot: &ModelSnapshot<S>,
    vision_root: Id,
    index: u64,
) -> impl Iterator<Item = Id> + '_ {
    find!(block: Id, pattern!(snapshot.facts(), [
        { vision_root @ attrs::member: ?block },
        { ?block @ attrs::kind: VISION_BLOCK, attrs::index: index }
    ]))
}

/// Open-world iterator over all config members of `vision_root`.
pub fn vision_configs<'a, S: BlobStoreGet>(
    snapshot: &'a ModelSnapshot<S>,
    vision_root: Id,
) -> impl Iterator<Item = Result<VisionCompanionConfig>> + 'a {
    find!((member: Id, node: Id), pattern!(snapshot.facts(), [
        { vision_root @ attrs::member: ?member },
        { ?member @ attrs::kind: VISION_CONFIG, attrs::member: ?node }
    ]))
    .map(move |(_, node)| decode_vision_config(snapshot, node))
}

/// Deterministic reader policy selecting the minimum `(config_member, json_root)`
/// tuple under `vision_root` and validating the decoded [`VisionCompanionConfig`].
pub fn vision_config<S: BlobStoreGet>(
    snapshot: &ModelSnapshot<S>,
    vision_root: Id,
) -> Result<VisionCompanionConfig> {
    let (_, node) = find!((member: Id, node: Id), pattern!(snapshot.facts(), [
        { vision_root @ attrs::member: ?member },
        { ?member @ attrs::kind: VISION_CONFIG, attrs::member: ?node }
    ]))
    .min()
    .with_context(|| format!("vision companion {vision_root} missing {VISION_CONFIG} member"))?;
    decode_vision_config(snapshot, node)
}

fn decode_vision_config<S: BlobStoreGet>(
    snapshot: &ModelSnapshot<S>,
    node: Id,
) -> Result<VisionCompanionConfig> {
    let value = jsonfacts::load_json(snapshot.facts(), snapshot.store(), node)
        .map_err(|e| anyhow::anyhow!("load vision companion config {node}: {e}"))?;
    let config: VisionCompanionConfig =
        serde_json::from_value(value).context("decode vision companion config")?;
    config.validate().map_err(anyhow::Error::msg)?;
    Ok(config)
}

/// Open-world iterator over `vision.summary_idxs` operations on `vision_root`.
pub fn vision_summary_idxs<'a, S>(
    snapshot: &'a ModelSnapshot<S>,
    vision_root: Id,
) -> impl Iterator<Item = Result<VisionSummaryIdxsView>> + 'a {
    find!(op: Id, pattern!(snapshot.facts(), [
        { vision_root @ attrs::member: ?op },
        { ?op @ attrs::kind: ROLE_SUMMARY_IDXS }
    ]))
    .map(move |op| read_summary_idxs_op(snapshot.facts(), op))
}

fn read_summary_idxs_op(facts: &TribleSet, op: Id) -> Result<VisionSummaryIdxsView> {
    let member_count = find!(entry: Id, pattern!(facts, [{ op @ attrs::member: ?entry }])).count();
    let mut indexed: Vec<(u64, Id, i64)> = find!(
        (entry: Id, index: u64, value: i64),
        pattern!(facts, [
            { op @ attrs::member: ?entry },
            { ?entry @ attrs::index: ?index, jsonfacts::attrs::json_int: ?value }
        ])
    )
    .map(|(entry, index, value)| (index, entry, value))
    .collect();
    ensure!(
        indexed.len() == member_count,
        "vision summary_idxs op {op} has {member_count} members, only {} valid (index, json_int) entries",
        indexed.len()
    );
    indexed.sort_by_key(|(index, entry, _)| (*index, *entry));
    let mut values = Vec::with_capacity(indexed.len());
    for (want, (got, _, value)) in indexed.into_iter().enumerate() {
        ensure!(
            got == want as u64,
            "vision summary_idxs op {op} indices are not contiguous 0..n: saw {got} at position {want}"
        );
        values.push(value);
    }
    Ok(VisionSummaryIdxsView {
        operation: op,
        role: ROLE_SUMMARY_IDXS,
        values,
    })
}

fn read_tensor_blob<T: TensorElement, const R: usize>(
    store: &impl BlobStoreGet,
    handle: Inline<inlineencodings::Handle<Tensor<T, R>>>,
) -> Result<TensorView> {
    let blob: Blob<Tensor<T, R>> = store
        .get(handle)
        .map_err(|e| anyhow::anyhow!("read native vision tensor: {e}"))?;
    ensure!(
        R <= MAX_RANK && blob.bytes.len() >= TENSOR_HEADER_LEN,
        "invalid native vision tensor header"
    );
    let dims = blob.bytes[..R * 8]
        .chunks_exact(8)
        .map(|d| u64::from_le_bytes(d.try_into().expect("eight-byte dimension")))
        .collect::<Vec<_>>();
    let elements = if dims.contains(&0) {
        0u64
    } else {
        dims.iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d))
            .context("native vision tensor dimension product overflow")?
    };
    let elements = usize::try_from(elements).context("native vision tensor extent overflow")?;
    T::payload_len(elements).context("native vision tensor byte length overflow")?;
    leaf::read_leaf(blob)
}

fn read_typed_tensor<T: TensorElement, const R: usize, S: BlobStoreGet>(
    snapshot: &ModelSnapshot<S>,
    parent: Id,
    role: &'static str,
    dtype: VisionTensorDtype,
    expected_dims: [u64; R],
) -> Result<VisionTensorView> {
    let (operation, handle) = find!(
        (op: Id, w: Inline<inlineencodings::Handle<Tensor<T, R>>>),
        pattern!(snapshot.facts(), [
            { parent @ attrs::member: ?op },
            { ?op @ attrs::kind: role, attrs::weight: _?leaf },
            { _?leaf @ leaf::leaf::<T, R>(): ?w }
        ])
    )
    .min()
    .with_context(|| {
        format!("missing typed {dtype:?} rank-{R} vision tensor for role {role:?} under {parent}")
    })?;
    let view = read_tensor_blob(snapshot.store(), handle)
        .with_context(|| format!("read vision tensor {role:?} (op {operation})"))?;
    ensure!(
        view.dims() == expected_dims,
        "vision tensor {role:?} shape mismatch: expected {expected_dims:?}, got {:?}",
        view.dims()
    );
    Ok(VisionTensorView {
        operation,
        role,
        dtype,
        view,
    })
}

fn read_safetensor_path<S: BlobStoreGet>(
    snapshot: &ModelSnapshot<S>,
    operation: Id,
) -> Result<Option<String>> {
    let Some(handle) = find!(
        h: Inline<inlineencodings::Handle<blobencodings::UTF8String>>,
        pattern!(snapshot.facts(), [{ operation @ attrs::safetensor_path: ?h }])
    )
    .min() else {
        return Ok(None);
    };
    let path: anybytes::View<str> = snapshot
        .store()
        .get(handle)
        .map_err(|e| anyhow::anyhow!("read safetensor_path for op {operation}: {e}"))?;
    Ok(Some(path.to_string()))
}

/// Load and validate all 12 BF16 tensor views for one ViT block `block_index`.
pub fn load_vision_block<S: BlobStoreGet>(
    snapshot: &ModelSnapshot<S>,
    vision_root: Id,
    config: &VisionCompanionConfig,
    block_index: usize,
) -> Result<VisionBlockViews> {
    config.validate().map_err(anyhow::Error::msg)?;
    ensure!(
        block_index < config.vision_config.num_hidden_layers,
        "vision block index {block_index} out of range (num_hidden_layers={})",
        config.vision_config.num_hidden_layers
    );
    let block_id = vision_blocks(snapshot, vision_root, block_index as u64)
        .min()
        .with_context(|| format!("vision companion {vision_root} missing block {block_index}"))?;

    let h = config.vit_hidden_size as u64;
    let qkv = config.qkv_out_dim().map_err(anyhow::Error::msg)? as u64;
    let mlp = config.mlp_hidden_dim().map_err(anyhow::Error::msg)? as u64;

    let norm1 = VisionLayerNormViews {
        weight: read_typed_tensor::<BF16, 1, _>(
            snapshot,
            block_id,
            ROLE_BLOCK_NORM1_WEIGHT,
            VisionTensorDtype::Bf16,
            [h],
        )?,
        bias: read_typed_tensor::<BF16, 1, _>(
            snapshot,
            block_id,
            ROLE_BLOCK_NORM1_BIAS,
            VisionTensorDtype::Bf16,
            [h],
        )?,
    };
    let attn_qkv = VisionLinearBiasViews {
        weight: read_typed_tensor::<BF16, 2, _>(
            snapshot,
            block_id,
            ROLE_BLOCK_ATTN_QKV_WEIGHT,
            VisionTensorDtype::Bf16,
            [qkv, h],
        )?,
        bias: read_typed_tensor::<BF16, 1, _>(
            snapshot,
            block_id,
            ROLE_BLOCK_ATTN_QKV_BIAS,
            VisionTensorDtype::Bf16,
            [qkv],
        )?,
    };
    let attn_proj = VisionLinearBiasViews {
        weight: read_typed_tensor::<BF16, 2, _>(
            snapshot,
            block_id,
            ROLE_BLOCK_ATTN_PROJ_WEIGHT,
            VisionTensorDtype::Bf16,
            [h, h],
        )?,
        bias: read_typed_tensor::<BF16, 1, _>(
            snapshot,
            block_id,
            ROLE_BLOCK_ATTN_PROJ_BIAS,
            VisionTensorDtype::Bf16,
            [h],
        )?,
    };
    let norm2 = VisionLayerNormViews {
        weight: read_typed_tensor::<BF16, 1, _>(
            snapshot,
            block_id,
            ROLE_BLOCK_NORM2_WEIGHT,
            VisionTensorDtype::Bf16,
            [h],
        )?,
        bias: read_typed_tensor::<BF16, 1, _>(
            snapshot,
            block_id,
            ROLE_BLOCK_NORM2_BIAS,
            VisionTensorDtype::Bf16,
            [h],
        )?,
    };
    let mlp_fc1 = VisionLinearBiasViews {
        weight: read_typed_tensor::<BF16, 2, _>(
            snapshot,
            block_id,
            ROLE_BLOCK_MLP_FC1_WEIGHT,
            VisionTensorDtype::Bf16,
            [mlp, h],
        )?,
        bias: read_typed_tensor::<BF16, 1, _>(
            snapshot,
            block_id,
            ROLE_BLOCK_MLP_FC1_BIAS,
            VisionTensorDtype::Bf16,
            [mlp],
        )?,
    };
    let mlp_fc2 = VisionLinearBiasViews {
        weight: read_typed_tensor::<BF16, 2, _>(
            snapshot,
            block_id,
            ROLE_BLOCK_MLP_FC2_WEIGHT,
            VisionTensorDtype::Bf16,
            [h, mlp],
        )?,
        bias: read_typed_tensor::<BF16, 1, _>(
            snapshot,
            block_id,
            ROLE_BLOCK_MLP_FC2_BIAS,
            VisionTensorDtype::Bf16,
            [h],
        )?,
    };

    Ok(VisionBlockViews {
        block_index,
        block_id,
        norm1,
        attn_qkv,
        attn_proj,
        norm2,
        mlp_fc1,
        mlp_fc2,
    })
}

/// Load and validate the entire vision companion (config, conditioner,
/// patch/pos/cls/summary_idxs, all ViT blocks, optional final layernorm, and
/// `mlp1` projector) as zero-copy views over `snapshot`.
pub fn load_vision_companion<S: BlobStoreGet>(
    snapshot: &ModelSnapshot<S>,
    vision_root: Id,
) -> Result<VisionCompanionViews> {
    ensure!(
        exists!(pattern!(snapshot.facts(), [
            { vision_root @ attrs::kind: VISION_ROOT_KIND }
        ])),
        "entity {vision_root} does not carry attrs::kind {VISION_ROOT_KIND:?}"
    );
    let config = vision_config(snapshot, vision_root)?;

    let h = config.vit_hidden_size as u64;
    let c = config.vision_config.num_channels as u64;
    let patch_dim = config.patch_input_dim().map_err(anyhow::Error::msg)? as u64;
    let video_patch_dim = config.video_patch_input_dim().map_err(anyhow::Error::msg)? as u64;
    let cpe_tokens = config.cpe_grid_tokens().map_err(anyhow::Error::msg)? as u64;
    let prefix_tokens = config.total_prefix_tokens().map_err(anyhow::Error::msg)? as u64;
    let proj_in = config.projector_input_dim().map_err(anyhow::Error::msg)? as u64;
    let proj_h = config.projector_hidden_size as u64;
    let llm_h = config.llm_hidden_size as u64;

    let input_norm_mean = read_typed_tensor::<F32, 3, _>(
        snapshot,
        vision_root,
        ROLE_INPUT_NORM_MEAN,
        VisionTensorDtype::F32,
        [c, 1, 1],
    )?;
    let input_norm_std = read_typed_tensor::<F32, 3, _>(
        snapshot,
        vision_root,
        ROLE_INPUT_NORM_STD,
        VisionTensorDtype::F32,
        [c, 1, 1],
    )?;
    let patch_embedder = read_typed_tensor::<BF16, 2, _>(
        snapshot,
        vision_root,
        ROLE_PATCH_EMBEDDER,
        VisionTensorDtype::Bf16,
        [h, patch_dim],
    )?;
    let video_patch_embedder = read_typed_tensor::<BF16, 2, _>(
        snapshot,
        vision_root,
        ROLE_VIDEO_PATCH_EMBEDDER,
        VisionTensorDtype::Bf16,
        [h, video_patch_dim],
    )?;
    let pos_embed = read_typed_tensor::<BF16, 3, _>(
        snapshot,
        vision_root,
        ROLE_POS_EMBED,
        VisionTensorDtype::Bf16,
        [1, cpe_tokens, h],
    )?;
    let cls_token = read_typed_tensor::<BF16, 2, _>(
        snapshot,
        vision_root,
        ROLE_CLS_TOKEN,
        VisionTensorDtype::Bf16,
        [prefix_tokens, h],
    )?;

    let summary_op = find!(op: Id, pattern!(snapshot.facts(), [
        { vision_root @ attrs::member: ?op },
        { ?op @ attrs::kind: ROLE_SUMMARY_IDXS }
    ]))
    .min()
    .with_context(|| format!("vision companion {vision_root} missing {ROLE_SUMMARY_IDXS}"))?;
    let summary_idxs = read_summary_idxs_op(snapshot.facts(), summary_op)?;
    ensure!(
        summary_idxs.values == config.vision_config.summary_idxs,
        "vision summary_idxs {:?} disagrees with companion config {:?}",
        summary_idxs.values,
        config.vision_config.summary_idxs
    );

    let vision_final_layernorm = if config.vision_final_layernorm {
        Some(VisionLayerNormViews {
            weight: read_typed_tensor::<BF16, 1, _>(
                snapshot,
                vision_root,
                ROLE_FINAL_LAYERNORM_WEIGHT,
                VisionTensorDtype::Bf16,
                [h],
            )?,
            bias: read_typed_tensor::<BF16, 1, _>(
                snapshot,
                vision_root,
                ROLE_FINAL_LAYERNORM_BIAS,
                VisionTensorDtype::Bf16,
                [h],
            )?,
        })
    } else {
        None
    };

    let mlp1_norm = read_typed_tensor::<BF16, 1, _>(
        snapshot,
        vision_root,
        ROLE_MLP1_NORM_WEIGHT,
        VisionTensorDtype::Bf16,
        [proj_in],
    )?;
    let mlp1_fc1 = read_typed_tensor::<BF16, 2, _>(
        snapshot,
        vision_root,
        ROLE_MLP1_FC1_WEIGHT,
        VisionTensorDtype::Bf16,
        [proj_h, proj_in],
    )?;
    let mlp1_fc2 = read_typed_tensor::<BF16, 2, _>(
        snapshot,
        vision_root,
        ROLE_MLP1_FC2_WEIGHT,
        VisionTensorDtype::Bf16,
        [llm_h, proj_h],
    )?;

    let mut blocks = Vec::with_capacity(config.vision_config.num_hidden_layers);
    for block_index in 0..config.vision_config.num_hidden_layers {
        blocks.push(load_vision_block(
            snapshot,
            vision_root,
            &config,
            block_index,
        )?);
    }

    Ok(VisionCompanionViews {
        vision_root,
        config,
        input_norm_mean,
        input_norm_std,
        patch_embedder,
        video_patch_embedder,
        pos_embed,
        cls_token,
        summary_idxs,
        vision_final_layernorm,
        mlp1_norm,
        mlp1_fc1,
        mlp1_fc2,
        blocks,
    })
}

impl VisionCompanionViews {
    /// Build a flat manifest describing every resolved tensor role, shape,
    /// dtype, byte length, and optional source provenance.
    pub fn manifest<S: BlobStoreGet>(
        &self,
        snapshot: &ModelSnapshot<S>,
    ) -> Result<VisionCompanionManifest> {
        let mut text_roots: Vec<Id> = find!(
            text_root: Id,
            pattern!(snapshot.facts(), [{ self.vision_root @ attrs::model_root: ?text_root }])
        )
        .collect();
        text_roots.sort();

        let expected = self
            .config
            .expected_tensor_count()
            .map_err(anyhow::Error::msg)?;
        let mut entries = Vec::with_capacity(expected);
        let push_tensor = |entries: &mut Vec<VisionTensorManifestEntry>,
                           block_index: Option<usize>,
                           t: &VisionTensorView|
         -> Result<()> {
            entries.push(VisionTensorManifestEntry {
                block_index,
                role: t.role,
                operation: t.operation,
                dtype: t.dtype,
                shape: t.view.dims().to_vec(),
                byte_len: t.view.payload().len(),
                safetensor_path: read_safetensor_path(snapshot, t.operation)?,
            });
            Ok(())
        };

        for tensor in [
            &self.input_norm_mean,
            &self.input_norm_std,
            &self.patch_embedder,
            &self.video_patch_embedder,
            &self.pos_embed,
            &self.cls_token,
        ] {
            push_tensor(&mut entries, None, tensor)?;
        }

        entries.push(VisionTensorManifestEntry {
            block_index: None,
            role: self.summary_idxs.role,
            operation: self.summary_idxs.operation,
            dtype: VisionTensorDtype::I64,
            shape: self.summary_idxs.shape().to_vec(),
            byte_len: self.summary_idxs.byte_len(),
            safetensor_path: read_safetensor_path(snapshot, self.summary_idxs.operation)?,
        });

        if let Some(ln) = &self.vision_final_layernorm {
            push_tensor(&mut entries, None, &ln.weight)?;
            push_tensor(&mut entries, None, &ln.bias)?;
        }

        for tensor in [&self.mlp1_norm, &self.mlp1_fc1, &self.mlp1_fc2] {
            push_tensor(&mut entries, None, tensor)?;
        }

        for block in &self.blocks {
            let idx = Some(block.block_index);
            for tensor in [
                &block.norm1.weight,
                &block.norm1.bias,
                &block.attn_qkv.weight,
                &block.attn_qkv.bias,
                &block.attn_proj.weight,
                &block.attn_proj.bias,
                &block.norm2.weight,
                &block.norm2.bias,
                &block.mlp_fc1.weight,
                &block.mlp_fc1.bias,
                &block.mlp_fc2.weight,
                &block.mlp_fc2.bias,
            ] {
                push_tensor(&mut entries, idx, tensor)?;
            }
        }

        if entries.len() != expected {
            bail!(
                "vision companion manifest count mismatch: built {}, config expects {expected}",
                entries.len()
            );
        }

        Ok(VisionCompanionManifest {
            vision_root: self.vision_root,
            text_roots,
            config: self.config.clone(),
            entries,
        })
    }
}

/// Validate a vision companion and return its complete manifest.
pub fn vision_manifest<S: BlobStoreGet>(
    snapshot: &ModelSnapshot<S>,
    vision_root: Id,
) -> Result<VisionCompanionManifest> {
    let views = load_vision_companion(snapshot, vision_root)?;
    views.manifest(snapshot)
}
