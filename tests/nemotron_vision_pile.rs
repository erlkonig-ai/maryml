//! Default-feature tests for Nemotron-H vision companion config validation,
//! native pile queries, manifest generation, and corrupt/missing blob errors.

use anybytes::Bytes;
use anyhow::Result;
use ed25519_dalek::SigningKey;
use mary::models::nemotron_h::{
    ingress::{
        config::{
            QuantizationConfig, RadioVisionArgs, VisionCompanionConfig, VisionConfig,
            VisionPreprocessorConfig, is_vision_or_projector_module, is_vision_tensor,
        },
        native,
    },
    pile::{self, vision},
};
use mary::{format::attrs, jsonfacts, leaf, model_collection};
use triblespace::{
    core::{
        blob::{
            Blob,
            encodings::tensor::{TENSOR_HEADER_LEN, Tensor, elements::BF16},
        },
        collection::{AdmissionPolicy, CollectionPolicy, CollectionStoreExt},
    },
    prelude::*,
};

struct Scratch(std::path::PathBuf);
impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("nemotron-vision-pile-{}.pile", genid()));
        std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .unwrap();
        Self(path)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn scaled_companion_config(num_layers: usize) -> VisionCompanionConfig {
    let mean = [0.48145466, 0.4578275, 0.40821073];
    let std = [0.26862954, 0.26130258, 0.27577711];
    VisionCompanionConfig {
        model_type: "nemotron_h_omni".to_owned(),
        downsample_ratio: 0.5,
        ps_version: "v2".to_owned(),
        patch_size: 2,
        vit_hidden_size: 8,
        projector_hidden_size: 16,
        llm_hidden_size: 12,
        llm_layer_norm_epsilon: 1e-5,
        num_nextn_predict_layers: 1,
        vision_final_layernorm: true,
        img_context_token: "<image>".to_owned(),
        img_context_token_id: 18,
        force_image_size: 16,
        image_tag_type: "internvl".to_owned(),
        use_thumbnail: false,
        video_temporal_patch_size: 2,
        norm_mean: mean,
        norm_std: std,
        vision_config: VisionConfig {
            model_type: "radio".to_owned(),
            hidden_size: 8,
            num_hidden_layers: num_layers,
            num_attention_heads: 2,
            mlp_ratio: 2.0,
            patch_size: 2,
            image_size: 8,
            max_img_size: 8,
            min_num_patches: 4,
            max_num_patches: 16,
            num_channels: 3,
            num_cls_tokens: 1,
            num_registers: 2,
            layer_norm_eps: 1e-6,
            layerscale_value: 1.0,
            drop_path_rate: 0.0,
            hidden_act: "gelu".to_owned(),
            qkv_bias: true,
            use_swiglu_ffn: false,
            summary_idxs: vec![0, -1],
            video_temporal_patch_size: 2,
            norm_mean: mean,
            norm_std: std,
            args: RadioVisionArgs {
                cls_token_per_teacher: true,
                cpe_max_size: 8,
                max_num_patches: 16,
                min_num_patches: 4,
                model: "vit_huge_patch16_224".to_owned(),
                register_multiple: 3,
            },
        },
        preprocessor: VisionPreprocessorConfig {
            downsample_factor: 2,
            downsample_ratio: 0.5,
            patch_size: 2,
            min_num_patches: 4,
            max_num_patches: 16,
            norm_mean: mean,
            norm_std: std,
            rescale_factor: 1.0 / 255.0,
            max_model_len: 1024,
            video_maintain_aspect_ratio: true,
            video_target_num_patches: 16,
        },
    }
}

fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i.wrapping_mul(37) ^ (i >> 3)) as u8))
        .collect()
}

fn publish_synthetic_companion(
    pile: &mut Pile,
    signer: &SigningKey,
    collection: model_collection::ModelCollection,
    config: &VisionCompanionConfig,
    text_root: Id,
) -> Result<Id> {
    let h = config.vit_hidden_size as u64;
    let c = config.vision_config.num_channels as u64;
    let patch_dim = config.patch_input_dim().unwrap() as u64;
    let video_patch_dim = config.video_patch_input_dim().unwrap() as u64;
    let cpe_tokens = config.cpe_grid_tokens().unwrap() as u64;
    let prefix_tokens = config.total_prefix_tokens().unwrap() as u64;
    let qkv = config.qkv_out_dim().unwrap() as u64;
    let mlp = config.mlp_hidden_dim().unwrap() as u64;
    let proj_in = config.projector_input_dim().unwrap() as u64;
    let proj_h = config.projector_hidden_size as u64;
    let llm_h = config.llm_hidden_size as u64;

    let mut members = Fragment::empty();
    members += native::store_f32(
        pile,
        vision::ROLE_INPUT_NORM_MEAN,
        [c, 1, 1],
        Bytes::from_source(pattern_bytes((c * 4) as usize, 1)),
    )?;
    members += native::store_f32(
        pile,
        vision::ROLE_INPUT_NORM_STD,
        [c, 1, 1],
        Bytes::from_source(pattern_bytes((c * 4) as usize, 2)),
    )?;
    members += native::store_bf16(
        pile,
        vision::ROLE_PATCH_EMBEDDER,
        [h, patch_dim],
        Bytes::from_source(pattern_bytes((h * patch_dim * 2) as usize, 3)),
    )?;
    members += native::store_bf16(
        pile,
        vision::ROLE_VIDEO_PATCH_EMBEDDER,
        [h, video_patch_dim],
        Bytes::from_source(pattern_bytes((h * video_patch_dim * 2) as usize, 4)),
    )?;
    members += native::store_bf16(
        pile,
        vision::ROLE_POS_EMBED,
        [1, cpe_tokens, h],
        Bytes::from_source(pattern_bytes((cpe_tokens * h * 2) as usize, 5)),
    )?;
    members += native::store_bf16(
        pile,
        vision::ROLE_CLS_TOKEN,
        [prefix_tokens, h],
        Bytes::from_source(pattern_bytes((prefix_tokens * h * 2) as usize, 6)),
    )?;

    let mut summary_entries = Fragment::empty();
    for (idx, &val) in config.vision_config.summary_idxs.iter().enumerate() {
        summary_entries += entity! {
            attrs::index: idx as u64,
            jsonfacts::attrs::json_int: val,
        };
    }
    members += entity! { attrs::kind: vision::ROLE_SUMMARY_IDXS, attrs::member*: summary_entries };

    if config.vision_final_layernorm {
        members += native::store_bf16(
            pile,
            vision::ROLE_FINAL_LAYERNORM_WEIGHT,
            [h],
            Bytes::from_source(pattern_bytes((h * 2) as usize, 7)),
        )?;
        members += native::store_bf16(
            pile,
            vision::ROLE_FINAL_LAYERNORM_BIAS,
            [h],
            Bytes::from_source(pattern_bytes((h * 2) as usize, 8)),
        )?;
    }

    members += native::store_bf16(
        pile,
        vision::ROLE_MLP1_NORM_WEIGHT,
        [proj_in],
        Bytes::from_source(pattern_bytes((proj_in * 2) as usize, 9)),
    )?;
    members += native::store_bf16(
        pile,
        vision::ROLE_MLP1_FC1_WEIGHT,
        [proj_h, proj_in],
        Bytes::from_source(pattern_bytes((proj_h * proj_in * 2) as usize, 10)),
    )?;
    members += native::store_bf16(
        pile,
        vision::ROLE_MLP1_FC2_WEIGHT,
        [llm_h, proj_h],
        Bytes::from_source(pattern_bytes((llm_h * proj_h * 2) as usize, 11)),
    )?;

    for block in 0..config.vision_config.num_hidden_layers {
        let seed = (20 + block * 12) as u8;
        let mut ops = Fragment::empty();
        ops += native::store_bf16(
            pile,
            vision::ROLE_BLOCK_NORM1_WEIGHT,
            [h],
            Bytes::from_source(pattern_bytes((h * 2) as usize, seed)),
        )?;
        ops += native::store_bf16(
            pile,
            vision::ROLE_BLOCK_NORM1_BIAS,
            [h],
            Bytes::from_source(pattern_bytes((h * 2) as usize, seed + 1)),
        )?;
        ops += native::store_bf16(
            pile,
            vision::ROLE_BLOCK_ATTN_QKV_WEIGHT,
            [qkv, h],
            Bytes::from_source(pattern_bytes((qkv * h * 2) as usize, seed + 2)),
        )?;
        ops += native::store_bf16(
            pile,
            vision::ROLE_BLOCK_ATTN_QKV_BIAS,
            [qkv],
            Bytes::from_source(pattern_bytes((qkv * 2) as usize, seed + 3)),
        )?;
        ops += native::store_bf16(
            pile,
            vision::ROLE_BLOCK_ATTN_PROJ_WEIGHT,
            [h, h],
            Bytes::from_source(pattern_bytes((h * h * 2) as usize, seed + 4)),
        )?;
        ops += native::store_bf16(
            pile,
            vision::ROLE_BLOCK_ATTN_PROJ_BIAS,
            [h],
            Bytes::from_source(pattern_bytes((h * 2) as usize, seed + 5)),
        )?;
        ops += native::store_bf16(
            pile,
            vision::ROLE_BLOCK_NORM2_WEIGHT,
            [h],
            Bytes::from_source(pattern_bytes((h * 2) as usize, seed + 6)),
        )?;
        ops += native::store_bf16(
            pile,
            vision::ROLE_BLOCK_NORM2_BIAS,
            [h],
            Bytes::from_source(pattern_bytes((h * 2) as usize, seed + 7)),
        )?;
        ops += native::store_bf16(
            pile,
            vision::ROLE_BLOCK_MLP_FC1_WEIGHT,
            [mlp, h],
            Bytes::from_source(pattern_bytes((mlp * h * 2) as usize, seed + 8)),
        )?;
        ops += native::store_bf16(
            pile,
            vision::ROLE_BLOCK_MLP_FC1_BIAS,
            [mlp],
            Bytes::from_source(pattern_bytes((mlp * 2) as usize, seed + 9)),
        )?;
        ops += native::store_bf16(
            pile,
            vision::ROLE_BLOCK_MLP_FC2_WEIGHT,
            [h, mlp],
            Bytes::from_source(pattern_bytes((h * mlp * 2) as usize, seed + 10)),
        )?;
        ops += native::store_bf16(
            pile,
            vision::ROLE_BLOCK_MLP_FC2_BIAS,
            [h],
            Bytes::from_source(pattern_bytes((h * 2) as usize, seed + 11)),
        )?;
        members += entity! {
            attrs::kind: pile::VISION_BLOCK,
            attrs::index: block as u64,
            attrs::member*: ops,
        };
    }

    let mut cfg_facts = Fragment::empty();
    let cfg_root = jsonfacts::save_json(&serde_json::to_value(config)?, pile, &mut cfg_facts)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut cfg_member = entity! { attrs::kind: pile::VISION_CONFIG, attrs::member: cfg_root };
    cfg_member += cfg_facts;
    members += cfg_member;

    let mut root_frag = entity! { attrs::member*: members };
    let root = root_frag.root().expect("vision root");
    root_frag += entity! {
        ExclusiveId::force_ref(&root) @
            attrs::kind: pile::VISION_ROOT_KIND,
            attrs::model_root: text_root,
            attrs::source: "synthetic-vision-pile",
    };
    model_collection::publish_model_fragment_into(pile, signer, collection, root_frag)?;
    Ok(root)
}

#[test]
fn vision_config_scope_and_dimension_validation() {
    assert!(is_vision_or_projector_module(
        "vision_model.radio_model.model.blocks.0.attn.qkv"
    ));
    assert!(is_vision_or_projector_module(
        "vision_projector.vision_final_layernorm"
    ));
    assert!(is_vision_or_projector_module("mlp1.1"));
    assert!(!is_vision_or_projector_module(
        "language_model.backbone.layers.0.mixer.in_proj"
    ));
    assert!(is_vision_tensor("vision_model.summary_idxs"));
    assert!(is_vision_tensor("mlp1.0.weight"));
    assert!(!is_vision_tensor("language_model.lm_head.weight"));

    let mut cfg = scaled_companion_config(32);
    cfg.validate().unwrap();
    assert_eq!(cfg.expected_tensor_count().unwrap(), 396);
    assert_eq!(cfg.downsample_factor().unwrap(), 2);

    cfg.preprocessor.patch_size = 4;
    assert!(cfg.validate().is_err());

    let quant: QuantizationConfig = serde_json::from_str(
        r#"{
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "language_model.lm_head": {"quant_algo": "FP8"},
                "mlp1.1": {"quant_algo": "FP8"}
            }
        }"#,
    )
    .unwrap();
    assert!(quant.ensure_unquantized_vision().is_err());
}

#[test]
fn native_vision_pile_round_trip_pairing_and_manifest() -> Result<()> {
    let scratch = Scratch::new();
    let mut pile = Pile::open(&scratch.0)?;
    let signer = SigningKey::generate(&mut rand::rngs::OsRng);
    let policy = CollectionPolicy::new(
        AdmissionPolicy::direct(signer.verifying_key()),
        AdmissionPolicy::direct(signer.verifying_key()),
    );
    let collection = pile.collection("vision-pile-fixture", policy)?;
    let config = scaled_companion_config(2);
    let text_root = genid().id;
    let other_text_root = genid().id;

    let vision_root =
        publish_synthetic_companion(&mut pile, &signer, collection, &config, text_root)?;
    pile.close()?;

    let mut reopened = Pile::new(triblespace::core::repo::pile::PileFile::open_read_only(
        &scratch.0,
    )?);
    reopened.refresh()?;
    let store = reopened.snapshot()?;
    let collection = model_collection::open_model_collection(&store, collection.handle())?;
    let snapshot = model_collection::snapshot_model_collection_for(&store, collection)?;

    assert_eq!(
        pile::vision_companions(&snapshot, text_root).collect::<Vec<_>>(),
        vec![vision_root]
    );
    assert_eq!(
        pile::vision_companions(&snapshot, other_text_root).count(),
        0
    );

    let views = pile::load_vision_companion(&snapshot, vision_root)?;
    assert_eq!(views.config, config);
    assert_eq!(views.blocks.len(), 2);
    assert_eq!(views.summary_idxs.values, vec![0, -1]);
    assert_eq!(
        views.summary_idxs.to_le_bytes(),
        [0i64.to_le_bytes(), (-1i64).to_le_bytes()].concat()
    );
    assert_eq!(
        &views.input_norm_mean.view.payload()[..],
        pattern_bytes(12, 1)
    );
    assert_eq!(
        &views.mlp1_fc2.view.payload()[..],
        pattern_bytes(12 * 16 * 2, 11)
    );

    let manifest = views.manifest(&snapshot)?;
    assert_eq!(
        manifest.entries.len(),
        config.expected_tensor_count().unwrap()
    );
    assert_eq!(manifest.text_roots, vec![text_root]);
    assert_eq!(manifest, pile::vision_manifest(&snapshot, vision_root)?);
    Ok(())
}

#[test]
fn corrupt_or_missing_vision_blobs_error_explicitly() -> Result<()> {
    let mut repo = MemoryRepo::default();
    let signer = SigningKey::generate(&mut rand::rngs::OsRng);
    let policy = CollectionPolicy::new(
        AdmissionPolicy::direct(signer.verifying_key()),
        AdmissionPolicy::direct(signer.verifying_key()),
    );
    let collection: model_collection::ModelCollection =
        repo.collection("vision-corrupt-fixture", policy)?;
    let config = scaled_companion_config(1);

    // 1. Missing blob handle on a required BF16 block weight.
    let absent_blob = leaf::leaf_blob::<BF16, 1>([8], Bytes::from_source(vec![0u8; 16]))?;
    let missing_leaf = entity! { leaf::leaf::<BF16, 1>(): absent_blob.get_handle() };
    let bad_norm =
        entity! { attrs::kind: vision::ROLE_BLOCK_NORM1_WEIGHT, attrs::weight*: missing_leaf };
    let block =
        entity! { attrs::kind: pile::VISION_BLOCK, attrs::index: 0u64, attrs::member*: bad_norm };
    let mut cfg_facts = Fragment::empty();
    let cfg_root = jsonfacts::save_json(&serde_json::to_value(&config)?, &mut repo, &mut cfg_facts)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut cfg_member = entity! { attrs::kind: pile::VISION_CONFIG, attrs::member: cfg_root };
    cfg_member += cfg_facts;
    let mut root_frag = entity! { attrs::member*: block + cfg_member };
    let root_missing = root_frag.root().unwrap();
    root_frag +=
        entity! { ExclusiveId::force_ref(&root_missing) @ attrs::kind: pile::VISION_ROOT_KIND };

    // 2. Corrupt/overflowing tensor header blob stored in repo.
    let mut bad_bytes = vec![0u8; TENSOR_HEADER_LEN];
    bad_bytes[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    let corrupt_blob: Blob<Tensor<BF16, 1>> = Blob::new(Bytes::from_source(bad_bytes));
    let corrupt_handle = repo.put(corrupt_blob)?;
    let corrupt_leaf = entity! { leaf::leaf::<BF16, 1>(): corrupt_handle };
    let corrupt_op =
        entity! { attrs::kind: vision::ROLE_BLOCK_NORM1_WEIGHT, attrs::weight*: corrupt_leaf };
    let corrupt_block =
        entity! { attrs::kind: pile::VISION_BLOCK, attrs::index: 0u64, attrs::member*: corrupt_op };
    let mut root_corrupt_frag = entity! { attrs::member*: corrupt_block };
    let root_corrupt = root_corrupt_frag.root().unwrap();
    root_corrupt_frag +=
        entity! { ExclusiveId::force_ref(&root_corrupt) @ attrs::kind: pile::VISION_ROOT_KIND };

    // 3. Malformed summary_idxs with non-contiguous index (gap at 0).
    let bad_summary_entry = entity! { attrs::index: 1u64, jsonfacts::attrs::json_int: 0i64 };
    let bad_summary_op =
        entity! { attrs::kind: vision::ROLE_SUMMARY_IDXS, attrs::member*: bad_summary_entry };
    let mut root_summary_frag = entity! { attrs::member*: bad_summary_op };
    let root_summary = root_summary_frag.root().unwrap();
    root_summary_frag +=
        entity! { ExclusiveId::force_ref(&root_summary) @ attrs::kind: pile::VISION_ROOT_KIND };

    repo.commit(
        collection,
        &signer,
        root_frag + root_corrupt_frag + root_summary_frag,
    )?;
    let snapshot = model_collection::snapshot_model_collection_for(&repo.snapshot()?, collection)?;

    let err_missing = pile::load_vision_block(&snapshot, root_missing, &config, 0).unwrap_err();
    assert!(
        format!("{err_missing:#}").contains("read vision tensor"),
        "{err_missing:#}"
    );

    let err_corrupt = pile::load_vision_block(&snapshot, root_corrupt, &config, 0).unwrap_err();
    assert!(
        format!("{err_corrupt:#}").contains("overflow")
            || format!("{err_corrupt:#}").contains("read vision tensor"),
        "{err_corrupt:#}"
    );

    let err_summary = pile::vision_summary_idxs(&snapshot, root_summary)
        .next()
        .unwrap()
        .unwrap_err();
    assert!(
        format!("{err_summary:#}").contains("not contiguous"),
        "{err_summary:#}"
    );

    // 4. Stored tensor whose shape disagrees with companion config fails loudly.
    let wrong_shape_blob = leaf::leaf_blob::<BF16, 1>([7], Bytes::from_source(vec![0u8; 14]))?;
    let wrong_shape_handle = repo.put(wrong_shape_blob)?;
    let wrong_shape_leaf = entity! { leaf::leaf::<BF16, 1>(): wrong_shape_handle };
    let wrong_shape_op =
        entity! { attrs::kind: vision::ROLE_BLOCK_NORM1_WEIGHT, attrs::weight*: wrong_shape_leaf };
    let wrong_shape_block = entity! { attrs::kind: pile::VISION_BLOCK, attrs::index: 0u64, attrs::member*: wrong_shape_op };
    let mut root_shape_frag = entity! { attrs::member*: wrong_shape_block };
    let root_shape = root_shape_frag.root().unwrap();
    root_shape_frag +=
        entity! { ExclusiveId::force_ref(&root_shape) @ attrs::kind: pile::VISION_ROOT_KIND };

    // 5. Stored tensor with wrong dtype (F32 where BF16 expected) fails loudly.
    let wrong_dtype_blob = leaf::leaf_blob::<
        triblespace::core::blob::encodings::tensor::elements::F32,
        1,
    >([8], Bytes::from_source(vec![0u8; 32]))?;
    let wrong_dtype_handle = repo.put(wrong_dtype_blob)?;
    let wrong_dtype_leaf = entity! {
        leaf::leaf::<triblespace::core::blob::encodings::tensor::elements::F32, 1>(): wrong_dtype_handle
    };
    let wrong_dtype_op =
        entity! { attrs::kind: vision::ROLE_BLOCK_NORM1_WEIGHT, attrs::weight*: wrong_dtype_leaf };
    let wrong_dtype_block = entity! { attrs::kind: pile::VISION_BLOCK, attrs::index: 0u64, attrs::member*: wrong_dtype_op };
    let mut root_dtype_frag = entity! { attrs::member*: wrong_dtype_block };
    let root_dtype = root_dtype_frag.root().unwrap();
    root_dtype_frag +=
        entity! { ExclusiveId::force_ref(&root_dtype) @ attrs::kind: pile::VISION_ROOT_KIND };

    repo.commit(collection, &signer, root_shape_frag + root_dtype_frag)?;
    let snapshot2 = model_collection::snapshot_model_collection_for(&repo.snapshot()?, collection)?;

    let err_shape = pile::load_vision_block(&snapshot2, root_shape, &config, 0).unwrap_err();
    assert!(
        format!("{err_shape:#}").contains("shape mismatch"),
        "{err_shape:#}"
    );
    let err_dtype = pile::load_vision_block(&snapshot2, root_dtype, &config, 0).unwrap_err();
    assert!(
        format!("{err_dtype:#}").contains("missing typed Bf16 rank-1"),
        "{err_dtype:#}"
    );
    Ok(())
}
