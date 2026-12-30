//! Pixtral front end. Input is patch-major normalized BF16 CHW, in row-major
//! grid order. The 2x2 merger interleaves four patches per channel.
use super::*;

impl DeviceModel {
    pub(super) fn vision(&self, patches: &[u16], width: usize, height: usize) -> Result<Handle> {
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
}
impl<M: std::ops::Deref<Target = DeviceModel>> Session<M> {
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
        let total = rows * (cols + 1);
        ensure!(total <= self.capacity - self.pos, "image exceeds capacity");
        let features = self.model.vision(patches, width, height)?;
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
                    features: &features,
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
}
