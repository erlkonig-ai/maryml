//! Synthetic shard-1-only ingress and round-trip gate for Nemotron-H vision
//! companions (`nemotron-h-vision`). No GPU or multi-gigabyte shard downloads.
#![cfg(feature = "import")]

use anyhow::Result;
use ed25519_dalek::SigningKey;
use mary::models::nemotron_h::{
    ingress::{
        config::{
            HfQuantConfig, VisionCheckpointConfig, VisionCompanionConfig, VisionPreprocessorConfig,
            is_vision_tensor,
        },
        vision as vision_ingress,
    },
    pile::{self, VisionTensorDtype, VisionTensorView, vision},
};
use mary::{format::attrs, model_collection};
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize_to_file},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};
use triblespace::{
    core::collection::{AdmissionPolicy, CollectionPolicy, CollectionStoreExt},
    prelude::*,
};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("nemotron-vision-ingress-{}", genid()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_json(path: &Path, value: &Value) {
    std::fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

struct FixtureTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// Deterministic non-trivial byte payload preserving edge bit patterns
/// (including BF16 signed zero/NaN patterns and distinct bytes per tensor).
fn deterministic_bytes(name: &str, dtype: Dtype, shape: &[usize]) -> Vec<u8> {
    let count: usize = shape.iter().product();
    let seed = name
        .bytes()
        .fold(0x5au8, |acc, b| acc.wrapping_mul(31).wrapping_add(b));
    match dtype {
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(count * 2);
            for i in 0..count {
                if i == 0 {
                    // -0.0 in BF16 (0x8000 LE)
                    out.extend_from_slice(&[0x00, 0x80]);
                } else if i == 1 {
                    // quiet NaN payload in BF16 (0x7fc1 LE)
                    out.extend_from_slice(&[0xc1, 0x7f]);
                } else {
                    let lo = seed.wrapping_add((i & 0xff) as u8);
                    let hi = seed.wrapping_mul(3).wrapping_add(((i >> 8) & 0xff) as u8);
                    out.extend_from_slice(&[lo, hi]);
                }
            }
            out
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(count * 4);
            for i in 0..count {
                let v = if i == 0 {
                    [0x00, 0x00, 0x00, 0x80] // -0.0f32
                } else {
                    (0.25f32 + (i as f32) * 0.125 + f32::from(seed) * 0.001).to_le_bytes()
                };
                out.extend_from_slice(&v);
            }
            out
        }
        _ => unreachable!("handled explicitly"),
    }
}

/// Build a synthetic checkpoint directory with ALL 396 exact pinned vision +
/// projector tensor names in `model-00001-of-00088.safetensors` (scaled dims,
/// all 32 ViT blocks), plus 14 ignored text backbone tensors in shard 1 and
/// absent shards 2..=88 in `model.safetensors.index.json`.
fn build_396_vision_fixture(dir: &Path) -> BTreeMap<String, FixtureTensor> {
    // Scaled geometry preserving every architectural ratio and all 32 ViT blocks.
    let h = 16usize;
    let num_layers = 32usize;
    let num_heads = 4usize;
    let mlp_ratio = 4.0f64;
    let mlp_h = 64usize;
    let qkv_h = 3 * h;
    let patch_size = 4usize;
    let cpe_max_size = 16usize; // (16/4)^2 = 16 grid tokens
    let cpe_tokens = (cpe_max_size / patch_size) * (cpe_max_size / patch_size);
    let num_channels = 3usize;
    let patch_dim = num_channels * patch_size * patch_size; // 48
    let video_temporal = 2usize;
    let video_patch_dim = patch_dim * video_temporal; // 96
    let num_cls = 3usize;
    let num_reg = 7usize;
    let prefix_tokens = num_cls + num_reg; // 10
    let downsample_ratio = 0.5f64;
    let downsample_factor = 2usize;
    let proj_in = h * downsample_factor * downsample_factor; // 64
    let proj_h = 32usize;
    let llm_h = 16usize;
    let summary_idxs: [i64; 2] = [0, 1];
    let norm_mean = [0.48145466, 0.4578275, 0.40821073];
    let norm_std = [0.26862954, 0.26130258, 0.27577711];

    let mut vision_tensors = BTreeMap::<String, FixtureTensor>::new();
    let mut add = |name: String, dtype: Dtype, shape: Vec<usize>| {
        let bytes = deterministic_bytes(&name, dtype, &shape);
        vision_tensors.insert(
            name,
            FixtureTensor {
                dtype,
                shape,
                bytes,
            },
        );
    };

    // 12 non-block vision + projector tensors.
    add(
        "vision_model.radio_model.input_conditioner.norm_mean".into(),
        Dtype::F32,
        vec![num_channels, 1, 1],
    );
    add(
        "vision_model.radio_model.input_conditioner.norm_std".into(),
        Dtype::F32,
        vec![num_channels, 1, 1],
    );
    add(
        "vision_model.radio_model.model.patch_generator.embedder.weight".into(),
        Dtype::BF16,
        vec![h, patch_dim],
    );
    add(
        "vision_model.radio_model.model.patch_generator.video_embedder.weight".into(),
        Dtype::BF16,
        vec![h, video_patch_dim],
    );
    add(
        "vision_model.radio_model.model.patch_generator.pos_embed".into(),
        Dtype::BF16,
        vec![1, cpe_tokens, h],
    );
    add(
        "vision_model.radio_model.model.patch_generator.cls_token.token".into(),
        Dtype::BF16,
        vec![prefix_tokens, h],
    );
    add(
        "vision_projector.vision_final_layernorm.weight".into(),
        Dtype::BF16,
        vec![h],
    );
    add(
        "vision_projector.vision_final_layernorm.bias".into(),
        Dtype::BF16,
        vec![h],
    );
    add("mlp1.0.weight".into(), Dtype::BF16, vec![proj_in]);
    add("mlp1.1.weight".into(), Dtype::BF16, vec![proj_h, proj_in]);
    add("mlp1.3.weight".into(), Dtype::BF16, vec![llm_h, proj_h]);

    // 32 ViT blocks * 12 BF16 tensors = 384 tensors.
    for block in 0..num_layers {
        let p = format!("vision_model.radio_model.model.blocks.{block}");
        add(format!("{p}.norm1.weight"), Dtype::BF16, vec![h]);
        add(format!("{p}.norm1.bias"), Dtype::BF16, vec![h]);
        add(format!("{p}.attn.qkv.weight"), Dtype::BF16, vec![qkv_h, h]);
        add(format!("{p}.attn.qkv.bias"), Dtype::BF16, vec![qkv_h]);
        add(format!("{p}.attn.proj.weight"), Dtype::BF16, vec![h, h]);
        add(format!("{p}.attn.proj.bias"), Dtype::BF16, vec![h]);
        add(format!("{p}.norm2.weight"), Dtype::BF16, vec![h]);
        add(format!("{p}.norm2.bias"), Dtype::BF16, vec![h]);
        add(format!("{p}.mlp.fc1.weight"), Dtype::BF16, vec![mlp_h, h]);
        add(format!("{p}.mlp.fc1.bias"), Dtype::BF16, vec![mlp_h]);
        add(format!("{p}.mlp.fc2.weight"), Dtype::BF16, vec![h, mlp_h]);
        add(format!("{p}.mlp.fc2.bias"), Dtype::BF16, vec![h]);
    }
    vision_tensors.insert(
        "vision_model.summary_idxs".into(),
        FixtureTensor {
            dtype: Dtype::I64,
            shape: vec![summary_idxs.len()],
            bytes: summary_idxs.iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
    );
    assert_eq!(vision_tensors.len(), 396);

    // Extra 14 language_model tensors residing in shard 1 (must be ignored cleanly).
    let mut shard1_extra = BTreeMap::<String, FixtureTensor>::new();
    for (name, dtype, shape) in [
        (
            "language_model.backbone.embeddings.weight",
            Dtype::BF16,
            vec![16, llm_h],
        ),
        (
            "language_model.backbone.layers.0.mixer.A_log",
            Dtype::BF16,
            vec![4],
        ),
        (
            "language_model.backbone.layers.0.mixer.D",
            Dtype::BF16,
            vec![4],
        ),
        (
            "language_model.backbone.layers.0.mixer.conv1d.bias",
            Dtype::BF16,
            vec![8],
        ),
        (
            "language_model.backbone.layers.0.mixer.conv1d.weight",
            Dtype::BF16,
            vec![8, 1, 4],
        ),
        (
            "language_model.backbone.layers.0.mixer.dt_bias",
            Dtype::BF16,
            vec![4],
        ),
        (
            "language_model.backbone.layers.0.mixer.in_proj.input_scale",
            Dtype::F32,
            vec![1],
        ),
        (
            "language_model.backbone.layers.0.mixer.in_proj.weight",
            Dtype::F8_E4M3,
            vec![16, llm_h],
        ),
        (
            "language_model.backbone.layers.0.mixer.in_proj.weight_scale",
            Dtype::F32,
            vec![],
        ),
        (
            "language_model.backbone.layers.0.mixer.norm.weight",
            Dtype::BF16,
            vec![8],
        ),
        (
            "language_model.backbone.layers.0.mixer.out_proj.input_scale",
            Dtype::F32,
            vec![1],
        ),
        (
            "language_model.backbone.layers.0.mixer.out_proj.weight",
            Dtype::F8_E4M3,
            vec![llm_h, 8],
        ),
        (
            "language_model.backbone.layers.0.mixer.out_proj.weight_scale",
            Dtype::F32,
            vec![],
        ),
        (
            "language_model.backbone.layers.0.norm.weight",
            Dtype::BF16,
            vec![llm_h],
        ),
    ] {
        let count: usize = shape.iter().product();
        let bpe = match dtype {
            Dtype::BF16 => 2,
            Dtype::F32 => 4,
            Dtype::F8_E4M3 => 1,
            _ => unreachable!(),
        };
        shard1_extra.insert(
            name.to_owned(),
            FixtureTensor {
                dtype,
                shape,
                bytes: vec![0x38; count * bpe],
            },
        );
    }

    let shard1_name = "model-00001-of-00088.safetensors";
    let mut weight_map = serde_json::Map::new();
    let mut views = Vec::new();
    for (name, t) in vision_tensors.iter().chain(shard1_extra.iter()) {
        weight_map.insert(name.clone(), Value::from(shard1_name));
        views.push((
            name.clone(),
            TensorView::new(t.dtype, t.shape.clone(), &t.bytes).unwrap(),
        ));
    }
    serialize_to_file(views, &None, &dir.join(shard1_name)).unwrap();

    // Unreferenced shards 2..=88 listed in index.json but deliberately ABSENT on disk.
    for shard_idx in 2..=88usize {
        weight_map.insert(
            format!("language_model.backbone.layers.{shard_idx}.norm.weight"),
            Value::from(format!("model-{shard_idx:05}-of-00088.safetensors")),
        );
    }

    let quant_layers = json!({
        "language_model.backbone.layers.0.mixer.in_proj": {"quant_algo": "FP8"},
        "language_model.backbone.layers.0.mixer.out_proj": {"quant_algo": "FP8"},
        "language_model.lm_head": {"quant_algo": "FP8"},
    });
    let quant_cfg = json!({
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": quant_layers,
        "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"}
    });
    let vision_args_json = json!({
        "cls_token_per_teacher": true,
        "cpe_max_size": cpe_max_size,
        "max_num_patches": 16,
        "min_num_patches": 4,
        "model": "vit_huge_patch16_224",
        "register_multiple": 10
    });
    let vision_config_json = json!({
        "model_type": "radio",
        "hidden_size": h,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "mlp_ratio": mlp_ratio,
        "patch_size": patch_size,
        "image_size": 16,
        "max_img_size": cpe_max_size,
        "min_num_patches": 4,
        "max_num_patches": 16,
        "num_channels": num_channels,
        "num_cls_tokens": num_cls,
        "num_registers": num_reg,
        "layer_norm_eps": 1e-6,
        "layerscale_value": 1.0,
        "drop_path_rate": 0.0,
        "hidden_act": "gelu",
        "qkv_bias": true,
        "use_swiglu_ffn": false,
        "summary_idxs": summary_idxs,
        "video_temporal_patch_size": video_temporal,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "args": vision_args_json
    });
    let config_json = json!({
        "model_type": "nemotron_h_omni",
        "downsample_ratio": downsample_ratio,
        "ps_version": "v2",
        "patch_size": patch_size,
        "vit_hidden_size": h,
        "projector_hidden_size": proj_h,
        "img_context_token": "<image>",
        "img_context_token_id": 18,
        "force_image_size": 32,
        "image_tag_type": "internvl",
        "use_thumbnail": false,
        "video_temporal_patch_size": video_temporal,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "llm_config": {
            "hidden_size": llm_h,
            "layer_norm_epsilon": 1e-5,
            "num_nextn_predict_layers": 1
        },
        "vision_config": vision_config_json,
        "quantization_config": quant_cfg
    });
    write_json(&dir.join("config.json"), &config_json);

    let mut hf_quant = json!({"quantization": quant_cfg});
    hf_quant["quantization"]["quantized_layers"]["language_model.mtp.layers.1.mixer.experts"] =
        json!({"quant_algo": "NVFP4", "group_size": 16});
    write_json(&dir.join("hf_quant_config.json"), &hf_quant);

    let preprocessor_json = json!({
        "_downsample_factor": downsample_factor,
        "downsample_ratio": downsample_ratio,
        "patch_size": patch_size,
        "min_num_patches": 4,
        "max_num_patches": 16,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "rescale_factor": 0.00392156862745098,
        "max_model_len": 16384,
        "video_maintain_aspect_ratio": true,
        "video_target_num_patches": 16
    });
    write_json(&dir.join("preprocessor_config.json"), &preprocessor_json);

    write_json(
        &dir.join("model.safetensors.index.json"),
        &json!({"weight_map": weight_map}),
    );

    vision_tensors
}

fn destination(
    dir: &Path,
) -> Result<(PathBuf, Pile, SigningKey, model_collection::ModelCollection)> {
    let file = dir.join("model.pile");
    std::fs::File::create(&file)?;
    let mut pile = Pile::open(&file)?;
    let signer = SigningKey::generate(&mut rand::rngs::OsRng);
    let policy = CollectionPolicy::new(
        AdmissionPolicy::direct(signer.verifying_key()),
        AdmissionPolicy::direct(signer.verifying_key()),
    );
    let collection = pile.collection("vision-fixture", policy)?;
    pile.flush()?;
    Ok((file, pile, signer, collection))
}

#[test]
fn shard_1_only_396_tensor_round_trip_and_manifest() -> Result<()> {
    let dir = Scratch::new();
    let expected = build_396_vision_fixture(&dir.0);
    let (pile_path, mut pile, key, collection) = destination(&dir.0)?;
    let text_root = genid().id;
    let other_text_root = genid().id;

    let imported = vision_ingress::import_vision_companion_into(
        &mut pile,
        &key,
        collection,
        &dir.0,
        text_root,
        "synthetic-vision-fixture",
    )?;
    assert_eq!(imported.operations, 396);
    assert_eq!(imported.text_root, text_root);

    // Source label is non-core: relabeling preserves companion root identity.
    let relabeled = vision_ingress::import_vision_companion_into(
        &mut pile,
        &key,
        collection,
        &dir.0,
        text_root,
        "relabeled-provenance",
    )?;
    assert_eq!(imported.root, relabeled.root);

    pile.flush()?;
    pile.close()?;

    let mut reopened = Pile::new(triblespace::core::repo::pile::PileFile::open_read_only(
        &pile_path,
    )?);
    reopened.refresh()?;
    let store = reopened.snapshot()?;
    let collection = model_collection::open_model_collection(&store, collection.handle())?;
    let snapshot = model_collection::snapshot_model_collection_for(&store, collection)?;

    // Pairing resolution: exact text_root matches; unrelated text_root matches nothing.
    assert_eq!(
        pile::vision_companions(&snapshot, text_root).collect::<Vec<_>>(),
        vec![imported.root]
    );
    assert_eq!(
        pile::vision_companions(&snapshot, other_text_root).count(),
        0
    );

    let views = pile::load_vision_companion(&snapshot, imported.root)?;
    assert_eq!(views.config.downsample_ratio, 0.5);
    assert_eq!(views.config.ps_version, "v2");
    assert_eq!(views.config.num_nextn_predict_layers, 1);
    assert!(views.config.vision_final_layernorm);
    assert_eq!(views.config.img_context_token_id, 18);
    assert_eq!(views.config.vision_config.num_hidden_layers, 32);
    assert_eq!(views.blocks.len(), 32);

    let manifest = views.manifest(&snapshot)?;
    assert_eq!(manifest.entries.len(), 396);
    assert_eq!(manifest.text_roots, vec![text_root]);
    assert_eq!(manifest, pile::vision_manifest(&snapshot, imported.root)?);

    let bf16_count = manifest
        .entries
        .iter()
        .filter(|e| e.dtype == VisionTensorDtype::Bf16)
        .count();
    let f32_count = manifest
        .entries
        .iter()
        .filter(|e| e.dtype == VisionTensorDtype::F32)
        .count();
    let i64_count = manifest
        .entries
        .iter()
        .filter(|e| e.dtype == VisionTensorDtype::I64)
        .count();
    assert_eq!((bf16_count, f32_count, i64_count), (393, 2, 1));

    // Verify exact raw byte equality for EVERY SINGLE ONE of the 396 tensors.
    let assert_dense = |name: &str, v: &VisionTensorView, want_dtype: VisionTensorDtype| {
        let src = &expected[name];
        assert_eq!(v.dtype, want_dtype, "{name}");
        let want_shape: Vec<u64> = src.shape.iter().map(|&d| d as u64).collect();
        assert_eq!(v.view.dims(), &want_shape[..], "{name}");
        assert_eq!(&v.view.payload()[..], &src.bytes[..], "{name}");
    };

    assert_dense(
        "vision_model.radio_model.input_conditioner.norm_mean",
        &views.input_norm_mean,
        VisionTensorDtype::F32,
    );
    assert_dense(
        "vision_model.radio_model.input_conditioner.norm_std",
        &views.input_norm_std,
        VisionTensorDtype::F32,
    );
    assert_dense(
        "vision_model.radio_model.model.patch_generator.embedder.weight",
        &views.patch_embedder,
        VisionTensorDtype::Bf16,
    );
    assert_dense(
        "vision_model.radio_model.model.patch_generator.video_embedder.weight",
        &views.video_patch_embedder,
        VisionTensorDtype::Bf16,
    );
    assert_dense(
        "vision_model.radio_model.model.patch_generator.pos_embed",
        &views.pos_embed,
        VisionTensorDtype::Bf16,
    );
    assert_dense(
        "vision_model.radio_model.model.patch_generator.cls_token.token",
        &views.cls_token,
        VisionTensorDtype::Bf16,
    );

    assert_eq!(
        views.summary_idxs.to_le_bytes(),
        expected["vision_model.summary_idxs"].bytes
    );

    let final_ln = views
        .vision_final_layernorm
        .as_ref()
        .expect("vision_final_layernorm active");
    assert_dense(
        "vision_projector.vision_final_layernorm.weight",
        &final_ln.weight,
        VisionTensorDtype::Bf16,
    );
    assert_dense(
        "vision_projector.vision_final_layernorm.bias",
        &final_ln.bias,
        VisionTensorDtype::Bf16,
    );
    assert_dense("mlp1.0.weight", &views.mlp1_norm, VisionTensorDtype::Bf16);
    assert_dense("mlp1.1.weight", &views.mlp1_fc1, VisionTensorDtype::Bf16);
    assert_dense("mlp1.3.weight", &views.mlp1_fc2, VisionTensorDtype::Bf16);

    for (idx, block) in views.blocks.iter().enumerate() {
        assert_eq!(block.block_index, idx);
        let p = format!("vision_model.radio_model.model.blocks.{idx}");
        assert_dense(
            &format!("{p}.norm1.weight"),
            &block.norm1.weight,
            VisionTensorDtype::Bf16,
        );
        assert_dense(
            &format!("{p}.norm1.bias"),
            &block.norm1.bias,
            VisionTensorDtype::Bf16,
        );
        assert_dense(
            &format!("{p}.attn.qkv.weight"),
            &block.attn_qkv.weight,
            VisionTensorDtype::Bf16,
        );
        assert_dense(
            &format!("{p}.attn.qkv.bias"),
            &block.attn_qkv.bias,
            VisionTensorDtype::Bf16,
        );
        assert_dense(
            &format!("{p}.attn.proj.weight"),
            &block.attn_proj.weight,
            VisionTensorDtype::Bf16,
        );
        assert_dense(
            &format!("{p}.attn.proj.bias"),
            &block.attn_proj.bias,
            VisionTensorDtype::Bf16,
        );
        assert_dense(
            &format!("{p}.norm2.weight"),
            &block.norm2.weight,
            VisionTensorDtype::Bf16,
        );
        assert_dense(
            &format!("{p}.norm2.bias"),
            &block.norm2.bias,
            VisionTensorDtype::Bf16,
        );
        assert_dense(
            &format!("{p}.mlp.fc1.weight"),
            &block.mlp_fc1.weight,
            VisionTensorDtype::Bf16,
        );
        assert_dense(
            &format!("{p}.mlp.fc1.bias"),
            &block.mlp_fc1.bias,
            VisionTensorDtype::Bf16,
        );
        assert_dense(
            &format!("{p}.mlp.fc2.weight"),
            &block.mlp_fc2.weight,
            VisionTensorDtype::Bf16,
        );
        assert_dense(
            &format!("{p}.mlp.fc2.bias"),
            &block.mlp_fc2.bias,
            VisionTensorDtype::Bf16,
        );
    }

    // Every manifest entry records exact safetensor_path provenance matching the 396 source keys.
    let manifest_paths: std::collections::BTreeSet<String> = manifest
        .entries
        .iter()
        .map(|e| e.safetensor_path.clone().expect("safetensor_path"))
        .collect();
    let expected_paths: std::collections::BTreeSet<String> = expected.keys().cloned().collect();
    assert_eq!(manifest_paths, expected_paths);

    // Every non-block role matches the canonical vision role constants.
    assert_eq!(views.input_norm_mean.role, vision::ROLE_INPUT_NORM_MEAN);
    assert_eq!(views.mlp1_fc2.role, vision::ROLE_MLP1_FC2_WEIGHT);

    Ok(())
}

#[test]
fn unexpected_vision_quantization_refuses_without_writing_blobs() -> Result<()> {
    for (file, field, offending) in [
        (
            "config.json",
            "quantization_config",
            "vision_model.radio_model.model.blocks.0.attn.qkv",
        ),
        ("hf_quant_config.json", "quantization", "mlp1.1"),
        (
            "hf_quant_config.json",
            "quantization",
            "vision_projector.vision_final_layernorm",
        ),
    ] {
        let dir = Scratch::new();
        build_396_vision_fixture(&dir.0);
        let path = dir.0.join(file);
        let mut value: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        value[field]["quantized_layers"][offending] = json!({"quant_algo": "FP8"});
        write_json(&path, &value);

        let (pile_path, mut pile, key, collection) = destination(&dir.0)?;
        let len_before = std::fs::metadata(&pile_path)?.len();
        let err = vision_ingress::import_vision_companion_into(
            &mut pile,
            &key,
            collection,
            &dir.0,
            genid().id,
            "synthetic",
        )
        .err()
        .expect("must refuse quantized vision layer");
        assert!(
            err.to_string().contains("unexpected quantization")
                && err.to_string().contains(offending),
            "{err:#}"
        );
        pile.flush()?;
        let len_after = std::fs::metadata(&pile_path)?.len();
        assert_eq!(
            len_before, len_after,
            "zero blobs written on dry-run refusal"
        );
        let snapshot =
            model_collection::snapshot_model_collection_for(&pile.snapshot()?, collection)?;
        assert!(!exists!(pattern!(snapshot.facts(), [
            { _?r @ attrs::kind: pile::VISION_ROOT_KIND }
        ])));
    }
    Ok(())
}

#[test]
fn dry_run_refuses_bad_dtype_shape_missing_and_extra_vision_tensors_without_writing_blobs()
-> Result<()> {
    enum Mutation {
        BadDtypeF16,
        BadDtypeF32ForBf16,
        BadDtypeBf16ForF32,
        BadDtypeSummaryU32,
        WrongShape,
        MissingFromIndex,
        MissingFromShard,
        ExtraInIndexAndShard,
        ExtraOnlyInShard,
        SummaryValueMismatch,
    }

    for mutation in [
        Mutation::BadDtypeF16,
        Mutation::BadDtypeF32ForBf16,
        Mutation::BadDtypeBf16ForF32,
        Mutation::BadDtypeSummaryU32,
        Mutation::WrongShape,
        Mutation::MissingFromIndex,
        Mutation::MissingFromShard,
        Mutation::ExtraInIndexAndShard,
        Mutation::ExtraOnlyInShard,
        Mutation::SummaryValueMismatch,
    ] {
        let dir = Scratch::new();
        let mut tensors = build_396_vision_fixture(&dir.0);
        let shard1 = dir.0.join("model-00001-of-00088.safetensors");
        let index_path = dir.0.join("model.safetensors.index.json");
        let mut index_val: Value = serde_json::from_slice(&std::fs::read(&index_path)?)?;

        match mutation {
            Mutation::BadDtypeF16 => {
                let t = tensors.get_mut("mlp1.1.weight").unwrap();
                t.dtype = Dtype::F16;
            }
            Mutation::BadDtypeF32ForBf16 => {
                let t = tensors
                    .get_mut("vision_model.radio_model.model.blocks.31.mlp.fc2.weight")
                    .unwrap();
                t.dtype = Dtype::F32;
                t.bytes = vec![0u8; t.shape.iter().product::<usize>() * 4];
            }
            Mutation::BadDtypeBf16ForF32 => {
                let t = tensors
                    .get_mut("vision_model.radio_model.input_conditioner.norm_mean")
                    .unwrap();
                t.dtype = Dtype::BF16;
                t.bytes = vec![0u8; t.shape.iter().product::<usize>() * 2];
            }
            Mutation::BadDtypeSummaryU32 => {
                let t = tensors.get_mut("vision_model.summary_idxs").unwrap();
                t.dtype = Dtype::U32;
                t.bytes = vec![0u8; 8];
            }
            Mutation::WrongShape => {
                let t = tensors.get_mut("mlp1.3.weight").unwrap();
                t.shape.reverse();
            }
            Mutation::MissingFromIndex => {
                index_val["weight_map"]
                    .as_object_mut()
                    .unwrap()
                    .remove("vision_model.radio_model.model.blocks.15.norm2.bias");
            }
            Mutation::MissingFromShard => {
                tensors.remove("vision_model.radio_model.model.blocks.15.norm2.bias");
            }
            Mutation::ExtraInIndexAndShard => {
                let extra = "vision_model.radio_model.model.extra_probe.weight".to_owned();
                tensors.insert(
                    extra.clone(),
                    FixtureTensor {
                        dtype: Dtype::BF16,
                        shape: vec![16],
                        bytes: vec![0u8; 32],
                    },
                );
                index_val["weight_map"]
                    .as_object_mut()
                    .unwrap()
                    .insert(extra, json!("model-00001-of-00088.safetensors"));
            }
            Mutation::ExtraOnlyInShard => {
                tensors.insert(
                    "vision_model.radio_model.model.unlisted_extra.weight".to_owned(),
                    FixtureTensor {
                        dtype: Dtype::BF16,
                        shape: vec![16],
                        bytes: vec![0u8; 32],
                    },
                );
            }
            Mutation::SummaryValueMismatch => {
                let t = tensors.get_mut("vision_model.summary_idxs").unwrap();
                t.bytes = [0i64, 2i64].iter().flat_map(|v| v.to_le_bytes()).collect();
            }
        }

        // Rewrite shard1 and index.json with the mutated tensors.
        let views = tensors
            .iter()
            .map(|(name, t)| {
                (
                    name.clone(),
                    TensorView::new(t.dtype, t.shape.clone(), &t.bytes).unwrap(),
                )
            })
            .collect::<Vec<_>>();
        serialize_to_file(views, &None, &shard1)?;
        write_json(&index_path, &index_val);

        let (pile_path, mut pile, key, collection) = destination(&dir.0)?;
        let len_before = std::fs::metadata(&pile_path)?.len();
        let res = vision_ingress::import_vision_companion_into(
            &mut pile,
            &key,
            collection,
            &dir.0,
            genid().id,
            "mutated-fixture",
        );
        assert!(res.is_err(), "expected dry-run failure");
        pile.flush()?;
        let len_after = std::fs::metadata(&pile_path)?.len();
        assert_eq!(
            len_before, len_after,
            "pile grew during failed dry-run ({len_before} -> {len_after})"
        );
    }

    // Unadmitted signer must also fail cleanly before writing any blobs.
    let dir = Scratch::new();
    build_396_vision_fixture(&dir.0);
    let (pile_path, mut pile, _owner, collection) = destination(&dir.0)?;
    let len_before = std::fs::metadata(&pile_path)?.len();
    let stranger = SigningKey::generate(&mut rand::rngs::OsRng);
    let err = vision_ingress::import_vision_companion_into(
        &mut pile,
        &stranger,
        collection,
        &dir.0,
        genid().id,
        "unadmitted",
    )
    .err()
    .expect("stranger must be refused");
    assert!(err.to_string().contains("not admitted"), "{err:#}");
    pile.flush()?;
    assert_eq!(len_before, std::fs::metadata(&pile_path)?.len());
    Ok(())
}

#[cfg(feature = "tokenizer")]
#[test]
fn co_resident_text_and_vision_companion_share_collection_cleanly() -> Result<()> {
    use mary::models::nemotron_h::ingress::checkpoint;

    let text_dir = Scratch::new();
    // Minimal synthetic text checkpoint (same 3-layer mamba/moe/attention topology).
    let mut text_tensors = BTreeMap::<String, FixtureTensor>::new();
    let mut quant = serde_json::Map::new();
    let mut add_text = |name: String, shape: Vec<usize>, mode: &str| {
        let count: usize = shape.iter().product();
        let (dtype, stored_shape, bytes) = match mode {
            "FP8" => (Dtype::F8_E4M3, shape.clone(), vec![0x38; count]),
            "NVFP4" => (
                Dtype::U8,
                vec![shape[0], shape[1] / 2],
                vec![0x21; count / 2],
            ),
            "F32" => (
                Dtype::F32,
                shape.clone(),
                0.5f32.to_le_bytes().repeat(count),
            ),
            _ => (Dtype::BF16, shape.clone(), [0x00, 0x80].repeat(count)),
        };
        text_tensors.insert(
            name.clone(),
            FixtureTensor {
                dtype,
                shape: stored_shape,
                bytes,
            },
        );
        if mode == "FP8" || mode == "NVFP4" {
            let module = name.strip_suffix(".weight").unwrap();
            quant.insert(
                module.to_owned(),
                if mode == "FP8" {
                    json!({"quant_algo": "FP8"})
                } else {
                    json!({"quant_algo": "NVFP4", "group_size": 16})
                },
            );
            let (sdtype, sshape, sbytes) = if mode == "FP8" {
                (Dtype::F32, vec![], 0.5f32.to_le_bytes().to_vec())
            } else {
                (
                    Dtype::F8_E4M3,
                    vec![shape[0], shape[1] / 16],
                    vec![0x38; count / 16],
                )
            };
            text_tensors.insert(
                format!("{module}.weight_scale"),
                FixtureTensor {
                    dtype: sdtype,
                    shape: sshape,
                    bytes: sbytes,
                },
            );
            text_tensors.insert(
                format!("{module}.input_scale"),
                FixtureTensor {
                    dtype: Dtype::F32,
                    shape: vec![1],
                    bytes: 2.0f32.to_le_bytes().to_vec(),
                },
            );
            if mode == "NVFP4" {
                text_tensors.insert(
                    format!("{module}.weight_scale_2"),
                    FixtureTensor {
                        dtype: Dtype::F32,
                        shape: vec![],
                        bytes: 0.25f32.to_le_bytes().to_vec(),
                    },
                );
            }
        }
    };
    add_text(
        "language_model.backbone.embeddings.weight".into(),
        vec![16, 16],
        "BF16",
    );
    add_text(
        "language_model.backbone.norm_f.weight".into(),
        vec![16],
        "BF16",
    );
    add_text("language_model.lm_head.weight".into(), vec![16, 16], "FP8");
    for layer in 0..3 {
        add_text(
            format!("language_model.backbone.layers.{layer}.norm.weight"),
            vec![16],
            "BF16",
        );
    }
    for (name, shape, mode) in [
        ("in_proj.weight", vec![37, 16], "FP8"),
        ("out_proj.weight", vec![16, 16], "FP8"),
        ("conv1d.weight", vec![20, 1, 4], "BF16"),
        ("conv1d.bias", vec![20], "BF16"),
        ("norm.weight", vec![16], "BF16"),
        ("A_log", vec![1], "F32"),
        ("D", vec![1], "BF16"),
        ("dt_bias", vec![1], "F32"),
    ] {
        add_text(
            format!("language_model.backbone.layers.0.mixer.{name}"),
            shape,
            mode,
        );
    }
    for (name, shape) in [
        ("gate.weight", vec![2, 16]),
        ("gate.e_score_correction_bias", vec![2]),
        ("fc1_latent_proj.weight", vec![16, 16]),
        ("fc2_latent_proj.weight", vec![16, 16]),
    ] {
        add_text(
            format!("language_model.backbone.layers.1.mixer.{name}"),
            shape,
            "BF16",
        );
    }
    for expert in ["shared_experts", "experts.0", "experts.1"] {
        for proj in ["up_proj", "down_proj"] {
            add_text(
                format!("language_model.backbone.layers.1.mixer.{expert}.{proj}.weight"),
                vec![16, 16],
                "NVFP4",
            );
        }
    }
    for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        add_text(
            format!("language_model.backbone.layers.2.mixer.{proj}.weight"),
            vec![16, 16],
            "FP8",
        );
    }
    let mut weight_map = serde_json::Map::new();
    let views = text_tensors
        .iter()
        .map(|(name, t)| {
            weight_map.insert(name.clone(), json!("text.safetensors"));
            (
                name.clone(),
                TensorView::new(t.dtype, t.shape.clone(), &t.bytes).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    serialize_to_file(views, &None, &text_dir.0.join("text.safetensors"))?;
    let llm_config: Value = serde_json::from_str(
        r#"{"model_type":"nemotron_h","layers_block_type":["mamba","moe","attention"],
        "hidden_size":16,"vocab_size":16,"max_position_embeddings":128,"layer_norm_epsilon":0.00001,
        "residual_in_fp32":true,"rescale_prenorm_residual":false,"tie_word_embeddings":false,
        "bos_token_id":0,"eos_token_id":11,"pad_token_id":11,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":16,"attention_bias":false,"sliding_window":null,
        "conv_kernel":4,"expand":1,"mamba_head_dim":16,"mamba_num_heads":1,"mamba_hidden_act":"silu","mamba_proj_bias":false,"mamba_ssm_cache_dtype":"float32","use_bias":false,"use_conv_bias":true,"ssm_state_size":2,"n_groups":1,"chunk_size":4,
        "time_step_limit":[0,{"__float__":"Infinity"}],"time_step_min":0.001,"time_step_max":0.1,"time_step_floor":0.0001,
        "intermediate_size":16,"mlp_hidden_act":"relu2","mlp_bias":false,"moe_intermediate_size":16,"moe_latent_size":16,"moe_shared_expert_intermediate_size":16,"moe_shared_expert_overlap":true,"n_routed_experts":2,"n_shared_experts":1,"num_experts_per_tok":1,"norm_topk_prob":true,"routed_scaling_factor":1.0,"n_group":1,"topk_group":1}"#,
    )?;
    let q = json!({"quant_algo":"MIXED_PRECISION","quantized_layers":quant,"kv_cache_scheme":{"dynamic":false,"num_bits":8,"type":"float"}});
    write_json(
        &text_dir.0.join("config.json"),
        &json!({"model_type":"nemotron_h","llm_config":llm_config,"quantization_config":q}),
    );
    write_json(
        &text_dir.0.join("hf_quant_config.json"),
        &json!({"quantization":q}),
    );
    write_json(
        &text_dir.0.join("model.safetensors.index.json"),
        &json!({"weight_map":weight_map}),
    );
    write_json(
        &text_dir.0.join("tokenizer.json"),
        &json!({"version":"1.0","truncation":null,"padding":null,"normalizer":null,
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":"\\S+|\\s+"},"behavior":"Isolated","invert":false},
                {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]},
            "post_processor":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},
            "decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
            "model":{"type":"BPE","dropout":null,"unk_token":"[UNK]","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true,
                "vocab":{"[BOS]":0,"[UNK]":1,"[EOS]":2,"a":3,"<|im_end|>":11},"merges":[]},
            "added_tokens":[
                {"id":0,"content":"[BOS]","special":true,"normalized":false,"single_word":false,"lstrip":false,"rstrip":false},
                {"id":1,"content":"[UNK]","special":true,"normalized":false,"single_word":false,"lstrip":false,"rstrip":false},
                {"id":2,"content":"[EOS]","special":true,"normalized":false,"single_word":false,"lstrip":false,"rstrip":false},
                {"id":11,"content":"<|im_end|>","special":true,"normalized":false,"single_word":false,"lstrip":false,"rstrip":false}]}),
    );
    write_json(
        &text_dir.0.join("tokenizer_config.json"),
        &json!({"bos_token":"[BOS]","eos_token":"<|im_end|>","pad_token":"<|im_end|>","unk_token":"[UNK]","padding_side":"left","model_max_length":128}),
    );
    write_json(
        &text_dir.0.join("generation_config.json"),
        &json!({"bos_token_id":0,"eos_token_id":[2,11],"pad_token_id":0,"do_sample":true,"temperature":0.8,"top_p":0.9}),
    );

    let vision_dir = Scratch::new();
    build_396_vision_fixture(&vision_dir.0);

    let (pile_path, mut pile, key, collection) = destination(&vision_dir.0)?;
    let text_imported = checkpoint::import_checkpoint_into(
        &mut pile,
        &key,
        collection,
        &text_dir.0,
        "text-fixture",
    )?;
    let vision_imported = vision_ingress::import_vision_companion_into(
        &mut pile,
        &key,
        collection,
        &vision_dir.0,
        text_imported.root,
        "vision-fixture",
    )?;
    assert_ne!(text_imported.root, vision_imported.root);
    pile.flush()?;
    pile.close()?;

    let mut reopened = Pile::new(triblespace::core::repo::pile::PileFile::open_read_only(
        &pile_path,
    )?);
    reopened.refresh()?;
    let store = reopened.snapshot()?;
    let collection = model_collection::open_model_collection(&store, collection.handle())?;
    let snapshot = model_collection::snapshot_model_collection_for(&store, collection)?;

    // Text-only queries remain completely unaffected by the paired vision companion.
    let layer0 = pile::layers(&snapshot, text_imported.root, 0)
        .next()
        .unwrap();
    let in_proj = pile::fp8(&snapshot, layer0, "mamba.in_proj")
        .next()
        .unwrap()?;
    assert_eq!(in_proj.weight.dims(), [37, 16]);
    assert_eq!(pile::layers(&snapshot, vision_imported.root, 0).count(), 0);

    // Explicit pairing resolves only from the exact text root.
    assert_eq!(
        pile::vision_companions(&snapshot, text_imported.root).collect::<Vec<_>>(),
        vec![vision_imported.root]
    );
    assert_eq!(pile::vision_companions(&snapshot, genid().id).count(), 0);
    let manifest = pile::vision_manifest(&snapshot, vision_imported.root)?;
    assert_eq!(manifest.entries.len(), 396);
    assert_eq!(manifest.text_roots, vec![text_imported.root]);
    Ok(())
}

/// Optional metadata-only check against the pinned public HF metadata JSONs
/// (no multi-gigabyte safetensors shards required).
#[test]
#[ignore = "set NEMOTRON_METADATA to the pinned public metadata directory"]
fn pinned_vision_metadata_and_396_index_inventory() -> Result<()> {
    let metadata = PathBuf::from(std::env::var("NEMOTRON_METADATA")?);
    let config_val: Value = serde_json::from_slice(&std::fs::read(metadata.join("config.json"))?)?;
    let checkpoint: VisionCheckpointConfig = serde_json::from_value(config_val)?;
    let hf_quant: HfQuantConfig =
        serde_json::from_slice(&std::fs::read(metadata.join("hf_quant_config.json"))?)?;
    let preprocessor: VisionPreprocessorConfig =
        serde_json::from_slice(&std::fs::read(metadata.join("preprocessor_config.json"))?)?;

    checkpoint
        .quantization_config
        .ensure_unquantized_vision()
        .map_err(anyhow::Error::msg)?;
    hf_quant
        .quantization
        .ensure_unquantized_vision()
        .map_err(anyhow::Error::msg)?;

    let companion = VisionCompanionConfig::from_checkpoint(&checkpoint, &preprocessor)
        .map_err(anyhow::Error::msg)?;
    assert_eq!(companion.expected_tensor_count().unwrap(), 396);
    assert_eq!(companion.vit_hidden_size, 1280);
    assert_eq!(companion.projector_hidden_size, 20480);
    assert_eq!(companion.llm_hidden_size, 4096);
    assert_eq!(companion.vision_config.num_hidden_layers, 32);
    assert_eq!(companion.img_context_token_id, 18);
    assert!(companion.vision_final_layernorm);

    let index: Value = serde_json::from_slice(&std::fs::read(
        metadata.join("model.safetensors.index.json"),
    )?)?;
    let weight_map = index["weight_map"].as_object().unwrap();
    let vision_keys: Vec<_> = weight_map
        .iter()
        .filter(|(k, _)| is_vision_tensor(k))
        .collect();
    assert_eq!(vision_keys.len(), 396);
    for (k, shard) in &vision_keys {
        assert_eq!(
            shard.as_str(),
            Some("model-00001-of-00088.safetensors"),
            "unexpected shard for {k}"
        );
    }

    // Dry-run stops right at opening shard 1 (never touching shards 2..88).
    let dir = Scratch::new();
    let (_pile_path, mut pile, key, collection) = destination(&dir.0)?;
    let err = vision_ingress::import_vision_companion_into(
        &mut pile,
        &key,
        collection,
        &metadata,
        genid().id,
        "pinned-metadata-only",
    )
    .err()
    .expect("shard 1 absent in metadata-only dir");
    assert!(
        err.to_string()
            .contains("open vision shard model-00001-of-00088.safetensors"),
        "{err:#}"
    );
    Ok(())
}
