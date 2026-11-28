//! One-shot, shard-1-only ingress of the Nemotron-H vision encoder and projector
//! companion from a local HF checkpoint directory.
//!
//! Stores a separately loadable companion root (`attrs::kind: "nemotron-h-vision"`)
//! in the caller's explicit model collection and links it to an exact Nemotron
//! text checkpoint root via `attrs::model_root` (non-core annotation, matching
//! Mary's member-only identity convention).
//!
//! Trained precision is preserved losslessly: all 393 vision/projector weights
//! and biases remain native BF16 (`Tensor<BF16, R>`), the 2 input-conditioner
//! vectors remain native F32 (`Tensor<F32, 3>`), and `vision_model.summary_idxs`
//! (`I64 [N]`) is stored as ordered native `(attrs::index, json_int)` facts.
//!
//! Two-pass validation: Pass 1 (`dry_run`) verifies writer admission, config and
//! preprocessor agreement, unquantized vision/projector scope across both
//! `config.json` and `hf_quant_config.json`, safe shard paths, exact tensor
//! inventory (missing or unknown vision tensors), exact safetensors dtypes and
//! shapes, and `summary_idxs` values BEFORE putting any blobs into the pile.
//! Shards holding only language-model tensors are never opened.

use super::{
    config::{
        HfQuantConfig, VisionCheckpointConfig, VisionCompanionConfig, VisionPreprocessorConfig,
        is_vision_tensor,
    },
    native,
};
use crate::{
    format::attrs,
    jsonfacts,
    model_collection::{self, ModelCollection},
    models::nemotron_h::vision_pile::{
        ROLE_BLOCK_ATTN_PROJ_BIAS, ROLE_BLOCK_ATTN_PROJ_WEIGHT, ROLE_BLOCK_ATTN_QKV_BIAS,
        ROLE_BLOCK_ATTN_QKV_WEIGHT, ROLE_BLOCK_MLP_FC1_BIAS, ROLE_BLOCK_MLP_FC1_WEIGHT,
        ROLE_BLOCK_MLP_FC2_BIAS, ROLE_BLOCK_MLP_FC2_WEIGHT, ROLE_BLOCK_NORM1_BIAS,
        ROLE_BLOCK_NORM1_WEIGHT, ROLE_BLOCK_NORM2_BIAS, ROLE_BLOCK_NORM2_WEIGHT, ROLE_CLS_TOKEN,
        ROLE_FINAL_LAYERNORM_BIAS, ROLE_FINAL_LAYERNORM_WEIGHT, ROLE_INPUT_NORM_MEAN,
        ROLE_INPUT_NORM_STD, ROLE_MLP1_FC1_WEIGHT, ROLE_MLP1_FC2_WEIGHT, ROLE_MLP1_NORM_WEIGHT,
        ROLE_PATCH_EMBEDDER, ROLE_POS_EMBED, ROLE_SUMMARY_IDXS, ROLE_VIDEO_PATCH_EMBEDDER,
        VISION_BLOCK, VISION_CONFIG, VISION_ROOT_KIND,
    },
};
use anybytes::Bytes;
use anyhow::{Context, Result, bail, ensure};
use ed25519_dalek::SigningKey;
use safetensors::{Dtype, SafeTensors, tensor::Metadata};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    path::{Component, Path},
};
use triblespace::{core::collection::CollectionCommit, prelude::*};

pub use super::checkpoint::{REVISION, SOURCE};

pub struct ImportedVisionCompanion {
    pub root: Id,
    pub text_root: Id,
    pub commit: CollectionCommit,
    pub operations: usize,
}

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

fn read_json(directory: &Path, name: &str) -> Result<Value> {
    serde_json::from_slice(&std::fs::read(directory.join(name))?)
        .with_context(|| format!("decode {name}"))
}

struct SourceTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Bytes,
}

/// Maps only shards referenced by selected vision/projector tensors.
struct Shards<'a> {
    directory: &'a Path,
    index: &'a Index,
    headers: BTreeMap<String, (usize, Metadata)>,
    current: Option<(String, Bytes)>,
}

impl Shards<'_> {
    fn tensor(&mut self, name: &str) -> Result<SourceTensor> {
        let file = self
            .index
            .weight_map
            .get(name)
            .with_context(|| format!("incomplete vision import: missing {name}"))?;
        if self.current.as_ref().map(|(n, _)| n) != Some(file) {
            let handle = File::open(self.directory.join(file))
                .with_context(|| format!("open vision shard {file}"))?;
            // Source checkpoint is immutable for the duration of import.
            let mapped = unsafe { memmap2::Mmap::map(&handle) }?;
            let bytes = Bytes::from_source(mapped);
            if !self.headers.contains_key(file) {
                self.headers
                    .insert(file.clone(), SafeTensors::read_metadata(&bytes)?);
            }
            self.current = Some((file.clone(), bytes));
        }
        let (header, metadata) = &self.headers[file];
        let info = metadata
            .info(name)
            .with_context(|| format!("index names absent vision tensor {name} in {file}"))?;
        let bytes = &self.current.as_ref().expect("mapped shard").1;
        let start = header
            .checked_add(8)
            .and_then(|n| n.checked_add(info.data_offsets.0))
            .context("vision tensor offset overflow")?;
        let end = header
            .checked_add(8)
            .and_then(|n| n.checked_add(info.data_offsets.1))
            .context("vision tensor offset overflow")?;
        ensure!(
            start <= end && end <= bytes.len(),
            "vision shard bounds invalid or changed during import: {file}"
        );
        Ok(SourceTensor {
            dtype: info.dtype,
            shape: info.shape.clone(),
            bytes: bytes.slice(start..end),
        })
    }
}

fn expected_byte_len(dtype: Dtype, shape: &[usize]) -> Result<usize> {
    let elem_bytes = match dtype {
        Dtype::BF16 => 2usize,
        Dtype::F32 => 4usize,
        Dtype::I64 => 8usize,
        other => bail!("unsupported vision tensor dtype {other:?}"),
    };
    let elems = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .context("vision tensor element count overflow")?;
    elems
        .checked_mul(elem_bytes)
        .context("vision tensor byte length overflow")
}

struct VisionImporter<'a> {
    pile: &'a mut Pile,
    shards: Shards<'a>,
    config: &'a VisionCompanionConfig,
    consumed: BTreeSet<String>,
    dry_run: bool,
    operations: usize,
}

impl VisionImporter<'_> {
    fn dense_tensor(
        &mut self,
        source: &str,
        role: &str,
        expected_dtype: Dtype,
        expected_shape: &[usize],
    ) -> Result<Fragment> {
        ensure!(
            self.shards.index.weight_map.contains_key(source),
            "incomplete vision import: missing {source}"
        );
        self.consumed.insert(source.to_owned());
        let tensor = self.shards.tensor(source)?;
        ensure!(
            tensor.dtype == expected_dtype,
            "{source}: expected dtype {expected_dtype:?}, got {:?}",
            tensor.dtype
        );
        ensure!(
            tensor.shape == expected_shape,
            "{source}: expected shape {expected_shape:?}, got {:?}",
            tensor.shape
        );
        let expected_bytes = expected_byte_len(expected_dtype, expected_shape)?;
        ensure!(
            tensor.bytes.len() == expected_bytes,
            "{source}: expected {expected_bytes} bytes, got {}",
            tensor.bytes.len()
        );
        self.operations += 1;
        if self.dry_run {
            return Ok(Fragment::empty());
        }

        macro_rules! store_rank {
            ($rank:literal) => {{
                let dims: [u64; $rank] = expected_shape
                    .iter()
                    .map(|&n| n as u64)
                    .collect::<Vec<_>>()
                    .try_into()
                    .expect("matched rank");
                match expected_dtype {
                    Dtype::BF16 => native::store_bf16(self.pile, role, dims, tensor.bytes)?,
                    Dtype::F32 => native::store_f32(self.pile, role, dims, tensor.bytes)?,
                    other => bail!("{source}: unsupported dense vision dtype {other:?}"),
                }
            }};
        }

        let mut operation = match expected_shape.len() {
            1 => store_rank!(1),
            2 => store_rank!(2),
            3 => store_rank!(3),
            rank => bail!("{source}: unsupported vision tensor rank {rank}"),
        };
        let root = operation.root().expect("vision operation root");
        operation += entity! { ExclusiveId::force_ref(&root) @ attrs::safetensor_path: source };
        Ok(operation)
    }

    fn summary_idxs(&mut self) -> Result<Fragment> {
        let source = "vision_model.summary_idxs";
        ensure!(
            self.shards.index.weight_map.contains_key(source),
            "incomplete vision import: missing {source}"
        );
        self.consumed.insert(source.to_owned());
        let expected_shape = [self.config.vision_config.summary_idxs.len()];
        let tensor = self.shards.tensor(source)?;
        ensure!(
            tensor.dtype == Dtype::I64,
            "{source}: expected dtype I64, got {:?}",
            tensor.dtype
        );
        ensure!(
            tensor.shape == expected_shape,
            "{source}: expected shape {expected_shape:?}, got {:?}",
            tensor.shape
        );
        let expected_bytes = expected_byte_len(Dtype::I64, &expected_shape)?;
        ensure!(
            tensor.bytes.len() == expected_bytes,
            "{source}: expected {expected_bytes} bytes, got {}",
            tensor.bytes.len()
        );
        let values: Vec<i64> = tensor
            .bytes
            .chunks_exact(8)
            .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("8-byte i64")))
            .collect();
        ensure!(
            values == self.config.vision_config.summary_idxs,
            "{source}: tensor values {values:?} disagree with vision_config.summary_idxs {:?}",
            self.config.vision_config.summary_idxs
        );
        self.operations += 1;
        if self.dry_run {
            return Ok(Fragment::empty());
        }

        let mut entries = Fragment::empty();
        for (index, &value) in values.iter().enumerate() {
            entries += entity! {
                attrs::index: index as u64,
                jsonfacts::attrs::json_int: value,
            };
        }
        let mut operation = entity! { attrs::kind: ROLE_SUMMARY_IDXS, attrs::member*: entries };
        let root = operation.root().expect("summary_idxs operation root");
        operation += entity! { ExclusiveId::force_ref(&root) @ attrs::safetensor_path: source };
        Ok(operation)
    }

    fn graph(&mut self) -> Result<Fragment> {
        let h = self.config.vit_hidden_size;
        let c = self.config.vision_config.num_channels;
        let patch_dim = self.config.patch_input_dim().map_err(anyhow::Error::msg)?;
        let video_patch_dim = self
            .config
            .video_patch_input_dim()
            .map_err(anyhow::Error::msg)?;
        let cpe_tokens = self.config.cpe_grid_tokens().map_err(anyhow::Error::msg)?;
        let prefix_tokens = self
            .config
            .total_prefix_tokens()
            .map_err(anyhow::Error::msg)?;
        let qkv = self.config.qkv_out_dim().map_err(anyhow::Error::msg)?;
        let mlp = self.config.mlp_hidden_dim().map_err(anyhow::Error::msg)?;
        let proj_in = self
            .config
            .projector_input_dim()
            .map_err(anyhow::Error::msg)?;
        let proj_h = self.config.projector_hidden_size;
        let llm_h = self.config.llm_hidden_size;

        let mut members = Fragment::empty();
        members += self.dense_tensor(
            "vision_model.radio_model.input_conditioner.norm_mean",
            ROLE_INPUT_NORM_MEAN,
            Dtype::F32,
            &[c, 1, 1],
        )?;
        members += self.dense_tensor(
            "vision_model.radio_model.input_conditioner.norm_std",
            ROLE_INPUT_NORM_STD,
            Dtype::F32,
            &[c, 1, 1],
        )?;
        members += self.dense_tensor(
            "vision_model.radio_model.model.patch_generator.embedder.weight",
            ROLE_PATCH_EMBEDDER,
            Dtype::BF16,
            &[h, patch_dim],
        )?;
        members += self.dense_tensor(
            "vision_model.radio_model.model.patch_generator.video_embedder.weight",
            ROLE_VIDEO_PATCH_EMBEDDER,
            Dtype::BF16,
            &[h, video_patch_dim],
        )?;
        members += self.dense_tensor(
            "vision_model.radio_model.model.patch_generator.pos_embed",
            ROLE_POS_EMBED,
            Dtype::BF16,
            &[1, cpe_tokens, h],
        )?;
        members += self.dense_tensor(
            "vision_model.radio_model.model.patch_generator.cls_token.token",
            ROLE_CLS_TOKEN,
            Dtype::BF16,
            &[prefix_tokens, h],
        )?;
        members += self.summary_idxs()?;

        if self.config.vision_final_layernorm {
            members += self.dense_tensor(
                "vision_projector.vision_final_layernorm.weight",
                ROLE_FINAL_LAYERNORM_WEIGHT,
                Dtype::BF16,
                &[h],
            )?;
            members += self.dense_tensor(
                "vision_projector.vision_final_layernorm.bias",
                ROLE_FINAL_LAYERNORM_BIAS,
                Dtype::BF16,
                &[h],
            )?;
        }

        members += self.dense_tensor(
            "mlp1.0.weight",
            ROLE_MLP1_NORM_WEIGHT,
            Dtype::BF16,
            &[proj_in],
        )?;
        members += self.dense_tensor(
            "mlp1.1.weight",
            ROLE_MLP1_FC1_WEIGHT,
            Dtype::BF16,
            &[proj_h, proj_in],
        )?;
        members += self.dense_tensor(
            "mlp1.3.weight",
            ROLE_MLP1_FC2_WEIGHT,
            Dtype::BF16,
            &[llm_h, proj_h],
        )?;

        for block in 0..self.config.vision_config.num_hidden_layers {
            let prefix = format!("vision_model.radio_model.model.blocks.{block}");
            let mut ops = Fragment::empty();
            for (suffix, role, shape) in [
                ("norm1.weight", ROLE_BLOCK_NORM1_WEIGHT, vec![h]),
                ("norm1.bias", ROLE_BLOCK_NORM1_BIAS, vec![h]),
                ("attn.qkv.weight", ROLE_BLOCK_ATTN_QKV_WEIGHT, vec![qkv, h]),
                ("attn.qkv.bias", ROLE_BLOCK_ATTN_QKV_BIAS, vec![qkv]),
                ("attn.proj.weight", ROLE_BLOCK_ATTN_PROJ_WEIGHT, vec![h, h]),
                ("attn.proj.bias", ROLE_BLOCK_ATTN_PROJ_BIAS, vec![h]),
                ("norm2.weight", ROLE_BLOCK_NORM2_WEIGHT, vec![h]),
                ("norm2.bias", ROLE_BLOCK_NORM2_BIAS, vec![h]),
                ("mlp.fc1.weight", ROLE_BLOCK_MLP_FC1_WEIGHT, vec![mlp, h]),
                ("mlp.fc1.bias", ROLE_BLOCK_MLP_FC1_BIAS, vec![mlp]),
                ("mlp.fc2.weight", ROLE_BLOCK_MLP_FC2_WEIGHT, vec![h, mlp]),
                ("mlp.fc2.bias", ROLE_BLOCK_MLP_FC2_BIAS, vec![h]),
            ] {
                ops +=
                    self.dense_tensor(&format!("{prefix}.{suffix}"), role, Dtype::BF16, &shape)?;
            }
            if !self.dry_run {
                members += entity! {
                    attrs::kind: VISION_BLOCK,
                    attrs::index: block as u64,
                    attrs::member*: ops,
                };
            }
        }
        Ok(members)
    }
}

/// Import all selected vision + projector tensors and companion config from a
/// local checkpoint directory, linking the published `nemotron-h-vision` root
/// explicitly to `text_root` via `format::attrs::model_root`.
///
/// Only shards referenced by vision/projector tensors are opened. All dry-run
/// validations run before any blob is written into `pile`.
pub fn import_vision_companion_into(
    pile: &mut Pile,
    signer: &SigningKey,
    collection: ModelCollection,
    directory: &Path,
    text_root: Id,
    source_name: &str,
) -> Result<ImportedVisionCompanion> {
    model_collection::require_model_writer(pile, signer, collection)?;

    let config_value = read_json(directory, "config.json")?;
    let checkpoint_config: VisionCheckpointConfig =
        serde_json::from_value(config_value).context("decode vision fields from config.json")?;
    let hf_quant: HfQuantConfig =
        serde_json::from_value(read_json(directory, "hf_quant_config.json")?)
            .context("decode hf_quant_config.json")?;
    let preprocessor: VisionPreprocessorConfig =
        serde_json::from_value(read_json(directory, "preprocessor_config.json")?)
            .context("decode preprocessor_config.json")?;

    checkpoint_config
        .quantization_config
        .ensure_unquantized_vision()
        .map_err(anyhow::Error::msg)?;
    hf_quant
        .quantization
        .ensure_unquantized_vision()
        .map_err(anyhow::Error::msg)?;

    let companion_config =
        VisionCompanionConfig::from_checkpoint(&checkpoint_config, &preprocessor)
            .map_err(anyhow::Error::msg)?;

    let index: Index =
        serde_json::from_value(read_json(directory, "model.safetensors.index.json")?)
            .context("decode model.safetensors.index.json")?;

    for (name, file) in &index.weight_map {
        if !is_vision_tensor(name) {
            continue;
        }
        ensure!(
            Path::new(file)
                .components()
                .all(|c| matches!(c, Component::Normal(_)))
                && Path::new(file)
                    .extension()
                    .is_some_and(|s| s == "safetensors"),
            "unsafe vision shard path {file}"
        );
    }

    let companion_config_json =
        serde_json::to_value(&companion_config).context("serialize vision companion config")?;

    let mut importer = VisionImporter {
        pile,
        shards: Shards {
            directory,
            index: &index,
            headers: BTreeMap::new(),
            current: None,
        },
        config: &companion_config,
        consumed: BTreeSet::new(),
        dry_run: true,
        operations: 0,
    };

    // Pass 1: validate every expected tensor's index entry, shard header,
    // exact dtype, exact shape, byte extent, and summary_idxs before any write.
    importer.graph()?;

    for name in index.weight_map.keys().filter(|n| is_vision_tensor(n)) {
        ensure!(
            importer.consumed.contains(name),
            "unsupported selected vision tensor {name}"
        );
    }
    for (shard, (_, metadata)) in &importer.shards.headers {
        for name in metadata.tensors().keys() {
            if is_vision_tensor(name) {
                ensure!(
                    importer.consumed.contains(name),
                    "unsupported vision tensor {name} in shard {shard}"
                );
            }
        }
    }

    // Pass 2: stream validated tensors into the pile without upcasting.
    importer.dry_run = false;
    importer.operations = 0;
    let mut members = importer.graph()?;
    let operations = importer.operations;
    drop(importer);

    let mut config_facts = Fragment::empty();
    let config_root = jsonfacts::save_json(&companion_config_json, pile, &mut config_facts)
        .map_err(|e| anyhow::anyhow!("vision companion config: {e}"))?;
    let mut config_member = entity! { attrs::kind: VISION_CONFIG, attrs::member: config_root };
    config_member += config_facts;
    members += config_member;

    let mut fragment = entity! { attrs::member*: members };
    let root = fragment.root().expect("vision companion root");
    fragment += entity! {
        ExclusiveId::force_ref(&root) @
            attrs::kind: VISION_ROOT_KIND,
            attrs::model_root: text_root,
            attrs::source: source_name,
    };
    let commit = model_collection::publish_model_fragment_into(pile, signer, collection, fragment)?;
    Ok(ImportedVisionCompanion {
        root,
        text_root,
        commit,
        operations,
    })
}
