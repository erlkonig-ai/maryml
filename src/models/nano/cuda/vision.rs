//! Pixtral front end. Input is patch-major normalized BF16 CHW, in row-major
//! grid order. The 2x2 merger interleaves four patches per channel.
use super::*;

impl DeviceModel {
    fn vision(&self, patches: &[u16], width: usize, height: usize) -> Result<Handle> {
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
        let patch = g.buf(n * 2048 * 4);
        g.run(
            "dense",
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
        let mut x = norm(
            "vision_encoder.ln_pre.weight",
            &g.cast(&patch, n * 2048, Activation::Identity),
        );
        for i in 0..30 {
            let p = format!("vision_encoder.transformer.layers.{i}");
            let a = norm(&format!("{p}.attention_norm.weight"), &x);
            let [q, k, v] =
                ["wq", "wk", "wv"].map(|s| linear(&format!("{p}.attention.{s}"), &a, n));
            for h in [&q, &k] {
                g.run("rotate2d", 4 * n, 1, 256, &[h], &[width]);
            }
            let attn = g.buf(n * 4096);
            g.run("vision_attn", 2 * n, 1, 256, &[&q, &k, &v, &attn], &[n]);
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
        ensure!(
            rows * (cols + 1) <= self.capacity - self.pos,
            "image exceeds capacity"
        );
        let features = self.model.vision(patches, width, height)?;
        let ids = vec![10; cols];
        let score_cap = self.capacity;
        for row in 0..rows {
            Self::forward_chunk(
                &mut [(self, &ids)], false, score_cap, Some((&features, row * cols)),
                &mut |_, _, _| {},
            )?;
            let marker = if row + 1 == rows { 13 } else { 12 };
            Self::forward_chunk(&mut [(self, &[marker])], false, score_cap, None, &mut |_, _, _| {})?;
        }
        self.model.logits(self.last.as_ref().unwrap())
    }
}
