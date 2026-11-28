//! Native Nemotron-H components and typed ingress. No assembled model or CPU fallback.
pub mod chat;
pub mod ingress;
pub mod mamba2;
#[path = "pile.rs"]
mod text_pile;
pub mod vision_input;
pub mod vision_pile;
pub mod pile {
    #[allow(unused_imports)]
    pub(super) use super::text_pile::nvfp4_expert_minimum_with_attributes;
    pub use super::text_pile::*;
    pub use super::vision_pile as vision;
    pub use super::vision_pile::{
        VISION_BLOCK, VISION_CONFIG, VISION_ROOT_KIND, VisionBlockViews, VisionCompanionManifest,
        VisionCompanionViews, VisionLayerNormViews, VisionLinearBiasViews, VisionSummaryIdxsView,
        VisionTensorDtype, VisionTensorManifestEntry, VisionTensorView, load_vision_block,
        load_vision_companion, vision_blocks, vision_companions, vision_config, vision_configs,
        vision_manifest, vision_summary_idxs,
    };
}
#[cfg(feature = "nemotron-cuda")]
pub mod attention;
#[cfg(feature = "nemotron-cuda")]
pub mod attention_mma;
#[cfg(feature = "nemotron-cuda")]
pub mod fp8;
#[cfg(all(feature = "nemotron-cuda", feature = "tokenizer"))]
pub mod generation;
#[cfg(feature = "nemotron-timing")]
mod host_timing;
#[cfg(feature = "nemotron-cuda")]
pub mod moe;
#[cfg(feature = "nemotron-prefill-timing")]
pub mod prefill_timing;
#[cfg(feature = "nemotron-cuda")]
pub mod session;
#[cfg(feature = "nemotron-cuda")]
pub mod vision;
