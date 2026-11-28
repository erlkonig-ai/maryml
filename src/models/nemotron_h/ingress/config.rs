//! Checkpoint input decoding, not a retained model-graph representation.
//!
//! Contract: NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 at
//! da5b2650a835292c678994a1fa3fb653250fb508. Only the text backbone and
//! lm_head are in scope. Unknown JSON fields (including vision/MTP metadata)
//! are ignored; ordered text layers and explicit quantization selectors are not.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LayerKind {
    Mamba,
    Moe,
    Attention,
}

/// ModelOpt serializes an infinite timestep bound as a tagged JSON object.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeStepBound(pub f64);

impl<'de> Deserialize<'de> for TimeStepBound {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Bound {
            Finite(f64),
            Tagged { __float__: String },
        }
        match Bound::deserialize(deserializer)? {
            Bound::Finite(value) => Ok(Self(value)),
            Bound::Tagged { __float__ } if __float__ == "Infinity" => Ok(Self(f64::INFINITY)),
            Bound::Tagged { .. } => Err(serde::de::Error::custom("unsupported timestep bound")),
        }
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct TextConfig {
    pub model_type: String,
    pub layers_block_type: Vec<LayerKind>,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_epsilon: f64,
    pub residual_in_fp32: bool,
    pub rescale_prenorm_residual: bool,
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub attention_bias: bool,
    pub sliding_window: Option<usize>,
    pub conv_kernel: usize,
    pub expand: usize,
    pub mamba_head_dim: usize,
    pub mamba_num_heads: usize,
    pub mamba_hidden_act: String,
    pub mamba_proj_bias: bool,
    pub mamba_ssm_cache_dtype: String,
    pub use_bias: bool,
    pub use_conv_bias: bool,
    pub ssm_state_size: usize,
    pub n_groups: usize,
    pub chunk_size: usize,
    pub time_step_limit: [TimeStepBound; 2],
    pub time_step_min: f64,
    pub time_step_max: f64,
    pub time_step_floor: f64,
    pub intermediate_size: usize,
    pub mlp_hidden_act: String,
    pub mlp_bias: bool,
    pub moe_intermediate_size: usize,
    pub moe_latent_size: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub moe_shared_expert_overlap: bool,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f64,
    /// Router grouping; distinct from Mamba's `n_groups`.
    pub n_group: usize,
    pub topk_group: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CheckpointConfig {
    pub model_type: String,
    pub llm_config: TextConfig,
    pub quantization_config: QuantizationConfig,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(tag = "quant_algo")]
pub enum LinearQuantization {
    #[serde(rename = "FP8")]
    Fp8,
    #[serde(rename = "NVFP4")]
    Nvfp4 { group_size: usize },
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    pub quant_algo: String,
    /// Metadata only: decoding it does not choose a runtime KV/cache policy.
    pub kv_cache_quant_algo: Option<String>,
    pub quantized_layers: BTreeMap<String, LinearQuantization>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HfQuantConfig {
    pub quantization: QuantizationConfig,
}

/// Checkpoint *module* name, without `.weight` or companion scale suffixes.
/// No MTP, vision, wildcard expansion or implicit precision fallback.
pub fn is_text_module(name: &str) -> bool {
    name.starts_with("language_model.backbone.") || name == "language_model.lm_head"
}

/// Checkpoint *module* name belonging to the vision encoder or projector.
pub fn is_vision_or_projector_module(name: &str) -> bool {
    name.starts_with("vision_model.")
        || name == "vision_model"
        || name.starts_with("vision_projector.")
        || name == "vision_projector"
        || name.starts_with("mlp1.")
        || name == "mlp1"
}

/// Checkpoint *tensor* name belonging to the vision encoder or projector.
pub fn is_vision_tensor(name: &str) -> bool {
    name.starts_with("vision_model.")
        || name.starts_with("vision_projector.")
        || name.starts_with("mlp1.")
}

impl QuantizationConfig {
    pub fn text_linear(&self, module: &str) -> Result<Option<&LinearQuantization>, String> {
        if !is_text_module(module) {
            return Ok(None);
        }
        let quant = self.quantized_layers.get(module);
        if let Some(LinearQuantization::Nvfp4 { group_size }) = quant {
            if *group_size != 16 {
                return Err(format!(
                    "{module}: NVFP4 group size {group_size}, expected 16"
                ));
            }
        }
        Ok(quant)
    }

    /// Vision and projector layers are trained and served in native BF16; refuse
    /// any quantization selector targeting them.
    pub fn ensure_unquantized_vision(&self) -> Result<(), String> {
        if let Some(module) = self
            .quantized_layers
            .keys()
            .find(|name| is_vision_or_projector_module(name))
        {
            return Err(format!(
                "unexpected quantization selector for vision/projector module {module}"
            ));
        }
        Ok(())
    }
}

/// Preserve scalar-vs-list EOS syntax without conflating it with tokenizer IDs.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum TokenIds {
    One(u32),
    Many(Vec<u32>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct GenerationConfig {
    pub bos_token_id: u32,
    pub eos_token_id: TokenIds,
    pub pad_token_id: u32,
    pub do_sample: bool,
    pub temperature: f64,
    pub top_p: f64,
}

/// Token spellings are not IDs. Resolving them requires tokenizer.json;
/// generation pad=0 must not overwrite tokenizer pad="<|im_end|>" (ID 11).
#[derive(Debug, Clone, Deserialize)]
pub struct TokenizerConfig {
    pub bos_token: String,
    pub eos_token: String,
    pub pad_token: String,
    pub unk_token: String,
    pub padding_side: String,
    pub model_max_length: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct RadioVisionArgs {
    pub cls_token_per_teacher: bool,
    pub cpe_max_size: usize,
    pub max_num_patches: usize,
    pub min_num_patches: usize,
    pub model: String,
    pub register_multiple: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct VisionConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub mlp_ratio: f64,
    pub patch_size: usize,
    pub image_size: usize,
    pub max_img_size: usize,
    pub min_num_patches: usize,
    pub max_num_patches: usize,
    pub num_channels: usize,
    pub num_cls_tokens: usize,
    pub num_registers: usize,
    pub layer_norm_eps: f64,
    pub layerscale_value: f64,
    pub drop_path_rate: f64,
    pub hidden_act: String,
    pub qkv_bias: bool,
    pub use_swiglu_ffn: bool,
    pub summary_idxs: Vec<i64>,
    pub video_temporal_patch_size: usize,
    pub norm_mean: [f64; 3],
    pub norm_std: [f64; 3],
    pub args: RadioVisionArgs,
}

/// Minimal text-backbone fields needed to validate the vision projector output
/// geometry and optional `vision_final_layernorm`.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct VisionLlmLinkConfig {
    pub hidden_size: usize,
    pub layer_norm_epsilon: f64,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
}

/// Top-level `config.json` view for vision companion ingress.
#[derive(Debug, Clone, Deserialize)]
pub struct VisionCheckpointConfig {
    pub model_type: String,
    pub downsample_ratio: f64,
    pub ps_version: String,
    pub patch_size: usize,
    pub vit_hidden_size: usize,
    pub projector_hidden_size: usize,
    pub img_context_token: String,
    pub img_context_token_id: u32,
    pub force_image_size: usize,
    pub image_tag_type: String,
    pub use_thumbnail: bool,
    pub video_temporal_patch_size: usize,
    pub norm_mean: [f64; 3],
    pub norm_std: [f64; 3],
    pub llm_config: VisionLlmLinkConfig,
    pub vision_config: VisionConfig,
    pub quantization_config: QuantizationConfig,
}

/// Image preprocessing sidecar (`preprocessor_config.json`).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct VisionPreprocessorConfig {
    #[serde(rename = "_downsample_factor")]
    pub downsample_factor: usize,
    pub downsample_ratio: f64,
    pub patch_size: usize,
    pub min_num_patches: usize,
    pub max_num_patches: usize,
    pub norm_mean: [f64; 3],
    pub norm_std: [f64; 3],
    pub rescale_factor: f64,
    pub max_model_len: usize,
    pub video_maintain_aspect_ratio: bool,
    pub video_target_num_patches: usize,
}

/// Validated companion configuration stored in the pile via `jsonfacts` and
/// decoded directly by the native vision reader.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct VisionCompanionConfig {
    pub model_type: String,
    pub downsample_ratio: f64,
    pub ps_version: String,
    pub patch_size: usize,
    pub vit_hidden_size: usize,
    pub projector_hidden_size: usize,
    pub llm_hidden_size: usize,
    pub llm_layer_norm_epsilon: f64,
    pub num_nextn_predict_layers: usize,
    pub vision_final_layernorm: bool,
    pub img_context_token: String,
    pub img_context_token_id: u32,
    pub force_image_size: usize,
    pub image_tag_type: String,
    pub use_thumbnail: bool,
    pub video_temporal_patch_size: usize,
    pub norm_mean: [f64; 3],
    pub norm_std: [f64; 3],
    pub vision_config: VisionConfig,
    pub preprocessor: VisionPreprocessorConfig,
}

impl VisionCompanionConfig {
    pub fn from_checkpoint(
        checkpoint: &VisionCheckpointConfig,
        preprocessor: &VisionPreprocessorConfig,
    ) -> Result<Self, String> {
        let config = Self {
            model_type: checkpoint.model_type.clone(),
            downsample_ratio: checkpoint.downsample_ratio,
            ps_version: checkpoint.ps_version.clone(),
            patch_size: checkpoint.patch_size,
            vit_hidden_size: checkpoint.vit_hidden_size,
            projector_hidden_size: checkpoint.projector_hidden_size,
            llm_hidden_size: checkpoint.llm_config.hidden_size,
            llm_layer_norm_epsilon: checkpoint.llm_config.layer_norm_epsilon,
            num_nextn_predict_layers: checkpoint.llm_config.num_nextn_predict_layers,
            vision_final_layernorm: checkpoint.llm_config.num_nextn_predict_layers > 0,
            img_context_token: checkpoint.img_context_token.clone(),
            img_context_token_id: checkpoint.img_context_token_id,
            force_image_size: checkpoint.force_image_size,
            image_tag_type: checkpoint.image_tag_type.clone(),
            use_thumbnail: checkpoint.use_thumbnail,
            video_temporal_patch_size: checkpoint.video_temporal_patch_size,
            norm_mean: checkpoint.norm_mean,
            norm_std: checkpoint.norm_std,
            vision_config: checkpoint.vision_config.clone(),
            preprocessor: preprocessor.clone(),
        };
        config.validate()?;
        Ok(config)
    }

    pub fn downsample_factor(&self) -> Result<usize, String> {
        if !self.downsample_ratio.is_finite() || self.downsample_ratio <= 0.0 {
            return Err(format!(
                "invalid downsample_ratio {}",
                self.downsample_ratio
            ));
        }
        let inv = 1.0 / self.downsample_ratio;
        let factor = inv.round();
        if !factor.is_finite()
            || factor < 1.0
            || (inv - factor).abs() > 1e-9
            || factor > usize::MAX as f64
        {
            return Err(format!(
                "downsample_ratio {} does not invert to a positive integer factor",
                self.downsample_ratio
            ));
        }
        Ok(factor as usize)
    }

    pub fn patch_input_dim(&self) -> Result<usize, String> {
        self.vision_config
            .num_channels
            .checked_mul(self.patch_size)
            .and_then(|n| n.checked_mul(self.patch_size))
            .ok_or_else(|| "patch input dimension overflow".to_owned())
    }

    pub fn video_patch_input_dim(&self) -> Result<usize, String> {
        self.patch_input_dim()?
            .checked_mul(self.video_temporal_patch_size)
            .ok_or_else(|| "video patch input dimension overflow".to_owned())
    }

    pub fn cpe_grid_tokens(&self) -> Result<usize, String> {
        let cpe = self.vision_config.args.cpe_max_size;
        if self.patch_size == 0 || cpe == 0 || cpe % self.patch_size != 0 {
            return Err(format!(
                "cpe_max_size {cpe} is not a positive multiple of patch_size {}",
                self.patch_size
            ));
        }
        let side = cpe / self.patch_size;
        side.checked_mul(side)
            .ok_or_else(|| "cpe grid token count overflow".to_owned())
    }

    pub fn total_prefix_tokens(&self) -> Result<usize, String> {
        let count = self
            .vision_config
            .num_cls_tokens
            .checked_add(self.vision_config.num_registers)
            .ok_or_else(|| "prefix token count overflow".to_owned())?;
        if count == 0 {
            return Err("vision prefix token count must be positive".to_owned());
        }
        Ok(count)
    }

    pub fn mlp_hidden_dim(&self) -> Result<usize, String> {
        let ratio = self.vision_config.mlp_ratio;
        if !ratio.is_finite() || ratio <= 0.0 {
            return Err(format!("invalid vision mlp_ratio {ratio}"));
        }
        let exact = self.vit_hidden_size as f64 * ratio;
        let rounded = exact.round();
        if !rounded.is_finite()
            || rounded < 1.0
            || (exact - rounded).abs() > 1e-6
            || rounded > usize::MAX as f64
        {
            return Err(format!(
                "vision mlp_ratio {ratio} * hidden_size {} is not a positive integer",
                self.vit_hidden_size
            ));
        }
        Ok(rounded as usize)
    }

    pub fn projector_input_dim(&self) -> Result<usize, String> {
        let factor = self.downsample_factor()?;
        self.vit_hidden_size
            .checked_mul(factor)
            .and_then(|n| n.checked_mul(factor))
            .ok_or_else(|| "projector input dimension overflow".to_owned())
    }

    pub fn qkv_out_dim(&self) -> Result<usize, String> {
        self.vit_hidden_size
            .checked_mul(3)
            .ok_or_else(|| "vision QKV output dimension overflow".to_owned())
    }

    pub fn expected_tensor_count(&self) -> Result<usize, String> {
        let block_tensors = self
            .vision_config
            .num_hidden_layers
            .checked_mul(12)
            .ok_or_else(|| "vision block tensor count overflow".to_owned())?;
        let non_block = if self.vision_final_layernorm { 12 } else { 10 };
        block_tensors
            .checked_add(non_block)
            .ok_or_else(|| "vision tensor count overflow".to_owned())
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.model_type != "nemotron_h_omni" {
            return Err(format!(
                "unsupported vision checkpoint model_type {:?}",
                self.model_type
            ));
        }
        if self.vision_config.model_type != "radio" {
            return Err(format!(
                "unsupported vision_config.model_type {:?}",
                self.vision_config.model_type
            ));
        }
        if self.ps_version != "v2" {
            return Err(format!(
                "unsupported pixel shuffle version {:?}",
                self.ps_version
            ));
        }
        if self.img_context_token != "<image>" {
            return Err(format!(
                "unsupported img_context_token {:?}",
                self.img_context_token
            ));
        }
        if self.vit_hidden_size == 0 || self.vit_hidden_size != self.vision_config.hidden_size {
            return Err(format!(
                "vit_hidden_size {} disagrees with vision_config.hidden_size {}",
                self.vit_hidden_size, self.vision_config.hidden_size
            ));
        }
        if self.patch_size == 0 || self.patch_size != self.vision_config.patch_size {
            return Err(format!(
                "patch_size {} disagrees with vision_config.patch_size {}",
                self.patch_size, self.vision_config.patch_size
            ));
        }
        if self.vision_config.num_hidden_layers == 0 {
            return Err("vision_config.num_hidden_layers must be positive".to_owned());
        }
        if self.vision_config.num_attention_heads == 0
            || self.vit_hidden_size % self.vision_config.num_attention_heads != 0
        {
            return Err(format!(
                "vit_hidden_size {} is not divisible by num_attention_heads {}",
                self.vit_hidden_size, self.vision_config.num_attention_heads
            ));
        }
        if self.vision_config.num_channels != 3 {
            return Err(format!(
                "unsupported vision_config.num_channels {} (expected 3)",
                self.vision_config.num_channels
            ));
        }
        if self.video_temporal_patch_size == 0
            || self.video_temporal_patch_size != self.vision_config.video_temporal_patch_size
        {
            return Err(format!(
                "video_temporal_patch_size {} disagrees with vision_config.video_temporal_patch_size {}",
                self.video_temporal_patch_size, self.vision_config.video_temporal_patch_size
            ));
        }
        if self.vision_config.args.cpe_max_size != self.vision_config.max_img_size {
            return Err(format!(
                "vision_config.args.cpe_max_size {} disagrees with vision_config.max_img_size {}",
                self.vision_config.args.cpe_max_size, self.vision_config.max_img_size
            ));
        }
        if !self.vision_config.qkv_bias {
            return Err("unsupported vision_config.qkv_bias=false".to_owned());
        }
        if self.vision_config.use_swiglu_ffn {
            return Err("unsupported vision_config.use_swiglu_ffn=true".to_owned());
        }
        if self.vision_config.hidden_act != "gelu" {
            return Err(format!(
                "unsupported vision_config.hidden_act {:?}",
                self.vision_config.hidden_act
            ));
        }
        if self.vision_config.layerscale_value != 1.0 {
            return Err(format!(
                "unsupported vision_config.layerscale_value {} (expected 1.0)",
                self.vision_config.layerscale_value
            ));
        }
        if self.vision_config.drop_path_rate != 0.0 {
            return Err(format!(
                "unsupported vision_config.drop_path_rate {} (expected 0.0)",
                self.vision_config.drop_path_rate
            ));
        }
        if !self.vision_config.layer_norm_eps.is_finite()
            || self.vision_config.layer_norm_eps <= 0.0
        {
            return Err(format!(
                "invalid vision_config.layer_norm_eps {}",
                self.vision_config.layer_norm_eps
            ));
        }
        if !self.llm_layer_norm_epsilon.is_finite() || self.llm_layer_norm_epsilon <= 0.0 {
            return Err(format!(
                "invalid llm_layer_norm_epsilon {}",
                self.llm_layer_norm_epsilon
            ));
        }
        if self.projector_hidden_size == 0 || self.llm_hidden_size == 0 {
            return Err("projector_hidden_size and llm_hidden_size must be positive".to_owned());
        }
        if self.vision_final_layernorm != (self.num_nextn_predict_layers > 0) {
            return Err(format!(
                "vision_final_layernorm {} disagrees with num_nextn_predict_layers {}",
                self.vision_final_layernorm, self.num_nextn_predict_layers
            ));
        }
        if self.vision_config.min_num_patches == 0
            || self.vision_config.min_num_patches > self.vision_config.max_num_patches
        {
            return Err(format!(
                "invalid patch range {}..={}",
                self.vision_config.min_num_patches, self.vision_config.max_num_patches
            ));
        }
        if self.vision_config.args.min_num_patches != self.vision_config.min_num_patches
            || self.vision_config.args.max_num_patches != self.vision_config.max_num_patches
        {
            return Err("vision_config.args patch limits disagree with vision_config".to_owned());
        }
        if self.norm_mean != self.vision_config.norm_mean
            || self.norm_std != self.vision_config.norm_std
        {
            return Err("top-level norm_mean/norm_std disagree with vision_config".to_owned());
        }
        if !self.norm_mean.iter().all(|v| v.is_finite())
            || !self.norm_std.iter().all(|v| v.is_finite() && *v > 0.0)
        {
            return Err(
                "norm_mean must be finite and norm_std must be finite and positive".to_owned(),
            );
        }

        let factor = self.downsample_factor()?;
        let _ = self.patch_input_dim()?;
        let _ = self.video_patch_input_dim()?;
        let _ = self.cpe_grid_tokens()?;
        let _ = self.total_prefix_tokens()?;
        let _ = self.mlp_hidden_dim()?;
        let _ = self.projector_input_dim()?;
        let _ = self.qkv_out_dim()?;
        let _ = self.expected_tensor_count()?;

        if self.preprocessor.patch_size != self.patch_size
            || self.preprocessor.downsample_ratio != self.downsample_ratio
            || self.preprocessor.downsample_factor != factor
            || self.preprocessor.min_num_patches != self.vision_config.min_num_patches
            || self.preprocessor.max_num_patches != self.vision_config.max_num_patches
            || self.preprocessor.norm_mean != self.norm_mean
            || self.preprocessor.norm_std != self.norm_std
        {
            return Err(
                "preprocessor_config.json disagrees with config.json vision parameters".to_owned(),
            );
        }
        if !self.preprocessor.rescale_factor.is_finite() || self.preprocessor.rescale_factor <= 0.0
        {
            return Err(format!(
                "invalid preprocessor rescale_factor {}",
                self.preprocessor.rescale_factor
            ));
        }
        Ok(())
    }
}
