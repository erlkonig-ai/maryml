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
        use crate::models::nano::visual_memory::{
            NANO_VISUAL_HIDDEN, pack_visual_impression_nvfp4, select_wordless_rows,
        };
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
        let features = self.vision(patches, width, height)?;
        let raw = self
            .g
            .0
            .read_one(features)
            .map_err(|e| anyhow::anyhow!("read Nano vision features: {e:?}"))?;
        let expected_bytes = gh * gw * NANO_VISUAL_HIDDEN * 2;
        ensure!(
            raw.len() == expected_bytes,
            "unexpected Nano vision feature bytes: got {}, expected {expected_bytes}",
            raw.len()
        );
        let feats_f32: Vec<f32> = raw
            .chunks_exact(2)
            .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        let (selected, _count) = select_wordless_rows(&feats_f32, (gh, gw), NANO_VISUAL_HIDDEN, config)?;
        self.g.0.memory_cleanup();
        pack_visual_impression_nvfp4(&selected, NANO_VISUAL_HIDDEN)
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
            Self::forward_chunk(
                &mut [(self, &dummy_ids[..chunk])],
                false,
                score_cap,
                Some(ImageGridSlice {
                    features,
                    start_tok: off,
                    cols,
                    rows,
                }),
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
