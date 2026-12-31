//! Pixtral front end. Input is patch-major normalized BF16 CHW, in row-major
//! grid order. The 2x2 merger interleaves four patches per channel.
use super::*;

impl DeviceModel {
    pub(super) fn vision(&self, patches: &[u16], width: usize, height: usize) -> Result<Handle> {
        ensure!(
            self.has_vision(),
            "Nano DeviceModel ({:?}) does not hold Pixtral vision weights",
            self.loaded_scope
        );
        let g = &self.g;
        let n = width * height;
        let linear = |key: &str, x: &Handle, rows| {
            let mat = &self.matrices[key];
            mat.dense_out(g, x, rows, ProjOut::Bf16)
        };
        let norm = |key: &str, x: &Handle| {
            let y = g.buf(n * 4096);
            g.run("patch_norm", n, 1, 32, &[x, &self.vectors[key], &y], &[]);
            y
        };
        let input = g.upload(
            &patches
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let patch = g.buf(n * 2048 * 2);
        if n > 16 {
            g.run(
                "dense_m64_bf",
                32,
                n.div_ceil(64),
                256,
                &[
                    &input,
                    &self.vectors["vision_encoder.patch_conv.weight"],
                    &patch,
                ],
                &[588, 2048, n],
            );
        } else {
            g.run(
                "dense_bf",
                32,
                n.div_ceil(16),
                256,
                &[
                    &input,
                    &self.vectors["vision_encoder.patch_conv.weight"],
                    &patch,
                ],
                &[588, 2048, n],
            );
        }
        let mut x = norm("vision_encoder.ln_pre.weight", &patch);
        for i in 0..30 {
            let p = format!("vision_encoder.transformer.layers.{i}");
            let a = norm(&format!("{p}.attention_norm.weight"), &x);
            let [q, k, v] =
                ["wq", "wk", "wv"].map(|s| linear(&format!("{p}.attention.{s}"), &a, n));
            for h in [&q, &k] {
                g.run("rotate2d", 4 * n, 1, 256, &[h], &[width]);
            }
            let attn = g.buf(n * 4096);
            g.run(
                "vision_attn",
                n.div_ceil(64),
                16,
                128,
                &[&q, &k, &v, &attn],
                &[n],
            );
            x = g.add(
                &x,
                &linear(&format!("{p}.attention.wo"), &attn, n),
                2048 * n,
            );
            let f = norm(&format!("{p}.ffn_norm.weight"), &x);
            let [gate, up] = ["w1", "w3"].map(|s| linear(&format!("{p}.feed_forward.{s}"), &f, n));
            g.run("swiglu", 24 * n, 1, 256, &[&gate, &up], &[]);
            x = g.add(
                &x,
                &linear(&format!("{p}.feed_forward.w2"), &gate, n),
                2048 * n,
            );
        }
        let merged = g.buf(n * 4096);
        g.run(
            "merge_patches",
            8 * n,
            1,
            256,
            &[&norm("pre_mm_projector_norm.weight", &x), &merged],
            &[width],
        );
        let h = linear("patch_merger.merging_layer", &merged, n / 4);
        let h = linear("vision_language_adapter.w_in", &h, n / 4);
        g.run("gelu", 3 * n, 1, 256, &[&h], &[]);
        Ok(linear("vision_language_adapter.w_out", &h, n / 4))
    }

    /// Project one Pixtral patch-major BF16 image (`patch_width` and `patch_height`
    /// even, `patches.len() == patch_width * patch_height * 588`) through the 30-layer
    /// Pixtral ViT + 2×2 patch merger + vision-language adapter and return the
    /// `[(patch_height / 2) * (patch_width / 2) * 3072]` `f32` visual token grid on host.
    ///
    /// Runs strictly on the already-resident Pixtral weights without allocating a
    /// resident KV session slot or running any LLM layer.
    pub fn project_image_patches_f32(
        &self,
        patches: &[u16],
        patch_width: usize,
        patch_height: usize,
    ) -> Result<Vec<f32>> {
        let h = self.project_image_patches(patches, patch_width, patch_height)?;
        let raw = self.g.0.read_one(h).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let expected_vals =
            (patch_height / 2) * (patch_width / 2) * crate::models::nano::visual_memory::NANO_VISUAL_HIDDEN;
        ensure!(
            raw.len() == expected_vals * 2,
            "projected Pixtral visual byte count {} != {}",
            raw.len(),
            expected_vals * 2
        );
        let out: Vec<f32> = raw
            .chunks_exact(2)
            .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect();
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "projected Pixtral visual features contained non-finite values"
        );
        Ok(out)
    }

    /// Whether this loaded `DeviceModel` holds the early Sparse Attention layers
    /// (`0..=30`) needed for cue-guided attention-picked visual impressions.
    pub fn can_extract_cued_visual_impression(&self) -> bool {
        matches!(
            self.loaded_scope,
            LoadedScope::Full
                | LoadedScope::Prefix {
                    max_slot: 30..,
                    include_vision: true
                }
        )
    }

    /// Encode one Pixtral patch-major BF16 image through the 30-layer Vision
    /// Encoder and compress its `[height/2, width/2, 3072]` projected tokens
    /// into a compact NVFP4 [`crate::models::nano::visual_memory::VisualImpression`]
    /// (`<= config.max_tokens`, default `16` tokens = `27.0 KiB`), optionally guided
    /// by a verbal recollection `cue` through Mistral 5 Nano's `*30` specialist MQA
    /// attention cluster (`NANO_GAZE_LOC_HEADS_S30`).
    ///
    /// Returns `(impression, used_attended_selection)`:
    /// * `used_attended_selection == true` ONLY when `cue` is non-empty, the model
    ///   holds slots `0..=30` + ViT, `gh * gw > config.max_tokens`, and hybrid
    ///   attention-picked selection actually ran.
    /// * Falls back cleanly to wordless `SpatialPool` (`used_attended_selection == false`)
    ///   when `cue` is `None`/whitespace, on `VisionOnly` / `< *30` prefixes, or when
    ///   the image already fits within `config.max_tokens` (retained verbatim).
    ///
    /// Strictly stateless: zero resident sessions, zero KV cache, zero sampled tokens.
    pub fn extract_visual_impression_cued(
        &self,
        patches: &[u16],
        width: usize,
        height: usize,
        cue: Option<&str>,
        config: crate::models::nano::visual_memory::ImpressionConfig,
    ) -> Result<(crate::models::nano::visual_memory::VisualImpression, bool)> {
        use crate::models::nano::cuda::attn_probe::{NANO_GAZE_LOC_HEADS_S30, mean_head_cluster};
        use crate::models::nano::visual_memory::{
            NANO_VISUAL_HIDDEN, encode_cued_impression_rows, hybrid_detail_budget,
        };
        const MAX_CUE_TOKENS: usize = 256;
        const TOK_BOS: u32 = 1;
        const TOK_BEGIN_INST: u32 = 3;
        const TOK_END_INST: u32 = 4;

        config.validate()?;
        ensure!(
            (2..=110).contains(&width)
                && (2..=110).contains(&height)
                && width % 2 == 0
                && height % 2 == 0
                && patches.len() == width * height * 588,
            "invalid image patch grid"
        );
        let gh = height / 2;
        let gw = width / 2;
        let n = gh * gw;
        let features = self.vision(patches, width, height)?;
        let feats_f32 = self.download_image_features_f32(&features, n)?;

        let trimmed_cue = cue.map(str::trim).filter(|s| !s.is_empty());
        let k_detail = hybrid_detail_budget((gh, gw), config)?;
        let scores = if k_detail > 0 && self.can_extract_cued_visual_impression() {
            if let Some(cue_text) = trimmed_cue {
                let mut suffix_ids = self.tokenizer.encode(&format!("\n{cue_text}"), false);
                if suffix_ids.len() > MAX_CUE_TOKENS {
                    suffix_ids.truncate(MAX_CUE_TOKENS);
                }
                if !suffix_ids.is_empty() {
                    let qr = 0..suffix_ids.len();
                    suffix_ids.push(TOK_END_INST);
                    let maps = self.probe_image_attention_prefix(
                        &[TOK_BOS, TOK_BEGIN_INST],
                        &features,
                        gh,
                        gw,
                        &suffix_ids,
                        std::slice::from_ref(&qr),
                        30,
                    )?;
                    let (loc_map, _img_mass) =
                        mean_head_cluster(&maps, NANO_GAZE_LOC_HEADS_S30, 0)?;
                    Some(loc_map)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        drop(features);
        self.g.0.memory_cleanup();
        encode_cued_impression_rows(&feats_f32, (gh, gw), NANO_VISUAL_HIDDEN, scores.as_deref(), config)
    }

    /// Encode one Pixtral patch-major BF16 image through the 30-layer Vision
    /// Encoder and compress its `[height/2, width/2, 3072]` projected tokens
    /// into a compact wordless NVFP4 [`crate::models::nano::visual_memory::VisualImpression`]
    /// (`<= config.max_tokens`, default `16` tokens = `27.0 KiB`).
    ///
    /// Runs completely statelessly (zero resident sessions, zero KV cache,
    /// zero LLM layers needed — works on both full and `upload_vision_only` models).
    pub fn extract_visual_impression(
        &self,
        patches: &[u16],
        width: usize,
        height: usize,
        config: crate::models::nano::visual_memory::ImpressionConfig,
    ) -> Result<crate::models::nano::visual_memory::VisualImpression> {
        self.extract_visual_impression_cued(patches, width, height, None, config)
            .map(|(imp, _)| imp)
    }
}
impl<M: std::ops::Deref<Target = DeviceModel>> Session<M> {
    fn attend_visual_features(
        &mut self,
        features: &Handle,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>> {
        let total = rows * (cols + 1);
        ensure!(total <= self.capacity - self.pos, "image exceeds capacity");
        let final_pos = self.pos + total;
        self.ensure_private_sparse_rows(final_pos.saturating_sub(self.shared_prefix_position()));
        self.ensure_private_draft_rows(
            final_pos
                .saturating_sub(1)
                .saturating_sub(self.draft_prefix_len()),
        );
        let dummy_ids = vec![10u32; total.min(PREFILL_BATCH)];
        let score_cap = self.capacity;
        let mut off = 0;
        while off < total {
            let chunk = (total - off).min(PREFILL_BATCH);
            Self::forward_chunk_with_final(
                &mut [(self, &dummy_ids[..chunk])],
                false,
                score_cap,
                Some(ImageGridSlice {
                    features,
                    start_tok: off,
                    cols,
                    rows,
                }),
                &[off + chunk >= total],
                &mut |_, _, _| {},
            )?;
            off += chunk;
            if off < total {
                self.model
                    .g
                    .0
                    .flush()
                    .map_err(|e| anyhow::anyhow!("image prefill flush: {e:?}"))?;
            }
        }
        self.model.logits(self.last.as_ref().unwrap())
    }

    /// Insert projected patches at IMG positions, followed by IMG_BREAK
    /// after every merged row except the last, which takes IMG_END.
    pub fn append_image(
        &mut self,
        patches: &[u16],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>> {
        ensure!(
            self.pending.is_none(),
            "uncommitted speculative verification batch"
        );
        ensure!(
            (2..=110).contains(&width)
                && (2..=110).contains(&height)
                && width % 2 == 0
                && height % 2 == 0
                && patches.len() == width * height * 588,
            "invalid image patch grid"
        );
        let rows = height / 2;
        let cols = width / 2;
        ensure!(rows * (cols + 1) <= self.capacity - self.pos, "image exceeds capacity");
        let features = self.model.vision(patches, width, height)?;
        self.attend_visual_features(&features, rows, cols)
    }

    /// Attend pre-projected BF16 `[rows * cols, 3072]` visual token rows
    /// directly without re-running the 30-layer Pixtral Vision Encoder.
    pub fn append_visual_features(
        &mut self,
        features_bf16: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>> {
        use crate::models::nano::visual_memory::NANO_VISUAL_HIDDEN;
        ensure!(
            self.pending.is_none(),
            "uncommitted speculative verification batch"
        );
        ensure!(
            (1..=55).contains(&rows) && (1..=55).contains(&cols),
            "invalid visual feature grid ({rows}x{cols}); expected 1..=55 per side"
        );
        let expected = rows * cols * NANO_VISUAL_HIDDEN;
        ensure!(
            features_bf16.len() == expected,
            "visual feature len {} != expected {expected} ({rows}x{cols}x{NANO_VISUAL_HIDDEN})",
            features_bf16.len()
        );
        ensure!(rows * (cols + 1) <= self.capacity - self.pos, "image exceeds capacity");
        let bytes: Vec<u8> = features_bf16
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect();
        let features = self.model.g.upload(&bytes);
        self.attend_visual_features(&features, rows, cols)
    }

    /// Decode a compact NVFP4 visual memory impression (`1..=16` tokens,
    /// `1,728 B/tok`) and attend it as a `1 x K` grid (`K` `[IMG]` + `[IMG_END]`).
    pub fn append_visual_impression(&mut self, payload: &[u8]) -> Result<Vec<f32>> {
        use crate::models::nano::visual_memory::{
            NANO_VISUAL_HIDDEN, decode_visual_impression_bf16,
        };
        let (features_bf16, tokens) = decode_visual_impression_bf16(payload, NANO_VISUAL_HIDDEN)?;
        self.append_visual_features(&features_bf16, 1, tokens)
    }
}

