//! Single-sequence forward on GB10. A DeviceModel can be shared across
//! sequences. Mutable convolution, GDP and sparse attention state cannot.
use super::*;
use crate::nn::raw_cuda::{RawArgs, RawCudaKernel};
use cubecl::{
    client::ComputeClient,
    cuda::{CudaDevice, CudaRuntime},
    prelude::*,
    server::Handle,
};

mod vision;
const SOURCE: &str = include_str!("decode.cu");

enum Activation {
    Identity,
    Shared,
    Routed,
}

struct Gpu(ComputeClient<CudaRuntime>);
impl Gpu {
    // All callers are private, with sizes determined by the verified layout.
    // Buffer order and scalar ABI match the same-named entry in decode.cu.
    fn run(
        &self,
        name: &str,
        blocks: usize,
        batch: usize,
        threads: u32,
        bufs: &[&Handle],
        params: &[usize],
    ) {
        let mut args = RawArgs::new();
        for v in bufs {
            args = args.buffer(v);
        }
        for &v in params {
            args = args.u32(v.try_into().unwrap());
        }
        unsafe {
            RawCudaKernel::new(name, SOURCE, CubeDim::new_1d(threads)).launch(
                &self.0,
                CubeCount::Static(blocks.try_into().unwrap(), batch as u32, 1),
                args,
            );
        }
    }
    fn buf(&self, n: usize) -> Handle {
        self.0.empty(n)
    }
    fn upload(&self, x: &[u8]) -> Handle {
        self.0.create_from_slice(x)
    }
    fn pack(&self, x: &Handle, n: usize, scale: Option<&Handle>) -> (Handle, Handle) {
        let (w, s) = (self.buf(n), self.buf(n / 32));
        if let Some(q) = scale {
            self.run(
                "fixed_quant",
                n.div_ceil(1024),
                1,
                256,
                &[x, q, &w, &s],
                &[n],
            );
        } else {
            self.run("quant", n.div_ceil(256), 1, 256, &[x, &w, &s], &[n]);
        }
        (w, s)
    }
    fn cast(&self, x: &Handle, n: usize, activation: Activation) -> Handle {
        let y = self.buf(n * 2);
        self.run(
            "cast_row",
            n.div_ceil(256),
            1,
            256,
            &[x, &y],
            &[n, activation as usize],
        );
        y
    }
    fn add(&self, x: &Handle, y: &Handle, n: usize) -> Handle {
        let out = self.buf(2 * n);
        self.run("plus_rows", n / 256, 1, 256, &[x, y, &out], &[]);
        out
    }
    fn norm(
        &self,
        x: &Handle,
        w: &Handle,
        bias: Option<&Handle>,
        n: usize,
        groups: usize,
    ) -> Handle {
        let y = self.buf(2 * n * groups);
        self.run(
            "normalize",
            groups,
            1,
            32,
            &[x, w, bias.unwrap_or(w), &y],
            &[n, bias.is_some() as usize],
        );
        y
    }
}

struct Matrix {
    w: Handle,
    s: Option<Handle>,
    n: usize,
    k: usize,
}
impl Matrix {
    fn dense(&self, g: &Gpu, x: &Handle, rows: usize) -> Handle {
        assert!(self.s.is_none());
        let y = g.buf(rows * self.n * 4);
        g.run(
            "dense",
            self.n.div_ceil(64),
            rows.div_ceil(16),
            256,
            &[x, &self.w, &y],
            &[self.k, self.n, rows],
        );
        y
    }
    fn apply(&self, g: &Gpu, x: &Handle, mode: usize, route: Option<&Handle>) -> Handle {
        if self.s.is_none() {
            assert_eq!(mode, 0);
            return self.dense(g, x, 1);
        }
        let (x, xs) = g.pack(x, self.k * if mode == 2 { 10 } else { 1 }, None);
        let batch = if mode == 0 { 1 } else { 10 };
        let y = g.buf(batch * self.n * 4);
        g.run(
            "linear",
            self.n.div_ceil(64),
            batch,
            256,
            &[
                &x,
                &xs,
                &self.w,
                self.s.as_ref().unwrap(),
                route.unwrap_or(&x),
                &y,
            ],
            &[self.k, self.n, mode],
        );
        y
    }
}

pub struct DeviceModel {
    g: Gpu,
    vectors: HashMap<String, Handle>,
    matrices: HashMap<String, Matrix>,
    pub tokenizer: crate::tiktoken::Tiktoken,
}

/// Configure before the first CubeCL CUDA client in a dedicated model host.
/// The largest source tensor is a 1.5 GiB BF16 table. Provision the
/// host copy separately from the weight bank and sequence storage.
pub struct Loader(Gpu);
impl Loader {
    pub fn new(device: CudaDevice) -> Result<Self> {
        cubecl::cuda::configure_bounded_host_uploads(
            std::num::NonZeroUsize::new(2usize << 30).unwrap(),
        )?;
        let client = CudaRuntime::client(&device);
        let probe = client.create_from_slice(&[0; 4]);
        client
            .read_one(probe)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(Self(Gpu(client)))
    }
    /// Upload once. Transpose nothing. Scaled projections use the checkpoint
    /// scales. Unscaled projections keep BF16 operands.
    pub fn upload(self, source: Nano) -> Result<DeviceModel> {
        validate(&source.weights)?;
        let g = self.0;
        let mut vectors = HashMap::new();
        let mut matrices = HashMap::new();
        let weights = source.weights;
        for (name, leaf) in &weights {
            if name.contains(".experts.") || name.ends_with("qscale_weight") {
                continue;
            }
            let h = g.upload(leaf.payload());
            if let [n, k] = leaf.shape()[..]
                && k % 32 == 0
                && name != "tok_embeddings.weight"
            {
                let key = name.strip_suffix(".weight").context("matrix name")?;
                let q = weights
                    .get(&format!("{key}.qscale_weight"))
                    .map(|v| g.upload(v.payload()));
                let (w, s) = if let Some(sc) = q {
                    let (w, s) = g.pack(&h, n * k, Some(&sc));
                    (w, Some(s))
                } else {
                    (h, None)
                };
                matrices.insert(key.to_string(), Matrix { w, s, n, k });
            } else {
                vectors.insert(name.clone(), h);
            }
        }
        for prefix in slots()
            .filter(|s| s.2)
            .map(|(i, _, _)| format!("layers.{i}"))
            .chain(["mtp_layers.0".to_owned()])
        {
            for (name, n, k) in [("w1", 4096, 768), ("w2", 768, 4096)] {
                let bank = |suffix: &str| {
                    let mut bytes =
                        Vec::with_capacity(n * k * 512 / if suffix == "weight" { 2 } else { 32 });
                    for i in 0..512 {
                        bytes.extend_from_slice(
                            weights[&format!("{prefix}.experts.{i}.{name}.{suffix}")].payload(),
                        );
                    }
                    g.upload(&bytes)
                };
                matrices.insert(
                    format!("{prefix}.experts.{name}"),
                    Matrix {
                        w: bank("weight"),
                        s: Some(bank("weight_scale")),
                        n,
                        k,
                    },
                );
            }
        }
        g.0.finish_bounded_host_uploads()
            .map_err(|e| anyhow::anyhow!("drain Nano uploads: {e:?}"))?;
        Ok(DeviceModel {
            g,
            vectors,
            matrices,
            tokenizer: source.tokenizer,
        })
    }
}
impl DeviceModel {
    fn project(&self, key: &str, x: &Handle, relu: bool) -> Handle {
        let m = &self.matrices[key];
        self.g.cast(
            &m.apply(&self.g, x, 0, None),
            m.n,
            if relu {
                Activation::Shared
            } else {
                Activation::Identity
            },
        )
    }
    fn read(&self, x: &Handle, key: &str, norm: &str) -> Handle {
        let y = self.g.buf(6144);
        self.g
            .run("read_wide", 12, 1, 256, &[x, &self.vectors[key], &y], &[]);
        self.g.norm(&y, &self.vectors[norm], None, 3072, 1)
    }
    fn write(&self, x: &Handle, p: &str, y: &Handle) {
        self.g.run(
            "write_wide",
            36,
            1,
            256,
            &[
                x,
                &self.vectors[&format!("{p}.write_logit")],
                &self.vectors[&format!("{p}.discount.retention_logit")],
                y,
            ],
            &[],
        );
    }
    fn moe(&self, p: &str, shortcut: &Handle, ffn: &Handle) -> Handle {
        let g = &self.g;
        let logits = self.matrices[&format!("{p}.gate")].apply(g, shortcut, 0, None);
        let route = g.buf(80);
        g.run(
            "select_route",
            1,
            1,
            1,
            &[
                &logits,
                &self.vectors[&format!("{p}.router_biases")],
                &route,
            ],
            &[],
        );
        let x = self.project(&format!("{p}.routed_expert_down_proj"), shortcut, false);
        let x = self.matrices[&format!("{p}.experts.w1")].apply(g, &x, 1, Some(&route));
        let x = g.cast(&x, 40960, Activation::Routed);
        let x = self.matrices[&format!("{p}.experts.w2")].apply(g, &x, 2, Some(&route));
        let sum = g.buf(1536);
        g.run("combine", 3, 1, 256, &[&x, &route, &sum], &[]);
        let sum = g.norm(
            &sum,
            &self.vectors[&format!("{p}.routed_expert_norm.weight")],
            None,
            768,
            1,
        );
        let y = self.project(&format!("{p}.routed_expert_up_proj"), &sum, false);
        let shared = self.project(&format!("{p}.shared_experts.w1"), ffn, true);
        g.add(
            &y,
            &self.project(&format!("{p}.shared_experts.w2"), &shared, false),
            3072,
        )
    }
    fn product(&self, p: &str, x: &Handle, state: &[Handle]) -> Handle {
        let g = &self.g;
        let proj = |key: &str| self.project(&format!("{p}.{key}"), x, false);
        let w = |key: &str| &self.vectors[&format!("{p}.{key}")];
        let conv = |key: &str, n: usize, i: usize| {
            let y = proj(&format!("w{key}"));
            g.run(
                "conv",
                n / 256,
                1,
                256,
                &[&y, w(&format!("{key}_conv1d.weight")), &state[i]],
                &[],
            );
            y
        };
        let y = g.buf(3072);
        g.run(
            "product",
            192,
            1,
            256,
            &[
                &conv("q", 3072, 0),
                &conv("k", 9216, 1),
                &conv("v", 4608, 2),
                &proj("w_decay"),
                &proj("w_beta"),
                w("decay.A_log"),
                w("decay.dt_bias"),
                &proj("wo_gate"),
                &state[3],
                &y,
            ],
            &[],
        );
        let y = g.norm(&y, w("o_norm.weight"), None, 64, 24);
        self.project(&format!("{p}.wo"), &y, false)
    }
    fn sparse(&self, p: &str, x: &Handle, cache: &Handle, pos: usize) -> Handle {
        let g = &self.g;
        let draft = usize::from(p == "mtp_layers.0.attention");
        let proj = |key: &str| self.project(&format!("{p}.{key}"), x, false);
        let norm = |h: &Handle, key: &str, n| {
            g.norm(
                h,
                &self.vectors[&format!("{p}.indexer.{key}.weight")],
                Some(&self.vectors[&format!("{p}.indexer.{key}.bias")]),
                n,
                1,
            )
        };
        let ik = norm(&proj("indexer.wk"), "k_norm", 128);
        g.run(
            "cache_row",
            5,
            1,
            32,
            &[&proj("wk"), &proj("wv"), &ik, cache],
            &[pos, draft],
        );
        let n = pos + 1;
        let scores = g.buf(n * 4);
        let ids = g.buf(2048 * 4);
        if n > 2048 {
            let iq = self.project(
                &format!("{p}.indexer.wq_b"),
                &norm(x, "q_input_norm", 3072),
                false,
            );
            g.run(
                "index_scores",
                n.div_ceil(8),
                1,
                256,
                &[&iq, &proj("indexer.weights_proj"), cache, &scores],
                &[n, draft],
            );
        }
        g.run("choose", 1, 1, 256, &[&scores, &ids], &[n]);
        let y = g.buf(8192);
        g.run(
            "attend",
            16,
            1,
            256,
            &[&proj("wq"), cache, &ids, &y],
            &[n.min(2048), draft],
        );
        self.project(&format!("{p}.wo"), &y, false)
    }
    pub fn session(&self, capacity: usize) -> Result<Session<'_>> {
        ensure!(
            (1..=CONTEXT).contains(&capacity),
            "invalid sequence capacity"
        );
        let state = slots()
            .map(|(_, kind, _)| match kind {
                Mixer::Product => [3072 * 6, 9216 * 6, 4608 * 6, 1536 * 128 * 4]
                    .map(|size| self.g.upload(&vec![0; size]))
                    .to_vec(),
                Mixer::Sparse => vec![self.g.buf(capacity * 660)],
                Mixer::Dense => vec![],
            })
            .collect();
        Ok(Session {
            model: self,
            state,
            pos: 0,
            last: None,
            draft_cache: self.g.buf(capacity * 1156),
            capacity,
        })
    }
}

pub struct Session<'a> {
    model: &'a DeviceModel,
    state: Vec<Vec<Handle>>,
    pos: usize,
    last: Option<Handle>,
    draft_cache: Handle,
    capacity: usize,
}
impl Session<'_> {
    pub fn position(&self) -> usize {
        self.pos
    }
    /// Teacher-forced input only. Read back the last row of logits, never sample.
    pub fn append(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.append_inner(ids, None)?;
        self.model.logits(self.last.as_ref().unwrap())
    }
    fn append_inner(&mut self, ids: &[u32], image: Option<(&Handle, usize)>) -> Result<()> {
        ensure!(
            !ids.is_empty()
                && ids.len() <= self.capacity - self.pos
                && ids.iter().all(|&id| id < VOCAB as u32),
            "invalid Nano input"
        );
        let m = self.model;
        let g = &m.g;
        let x = g.buf(3 * 6144);
        for (row, &id) in ids.iter().enumerate() {
            if let Some((features, start)) = image {
                g.run("image_row", 36, 1, 256, &[features, &x], &[start + row]);
            } else {
                g.run(
                    "embed",
                    36,
                    1,
                    256,
                    &[&m.vectors["tok_embeddings.weight"], &x],
                    &[id as usize],
                );
            }
            if let Some(previous) = self.last.as_ref() {
                let _ = m.draft_step(&x, previous, &self.draft_cache, self.pos - 1);
            }
            for ((i, kind, experts), state) in slots().zip(&self.state) {
                let p = format!("layers.{i}");
                let read = |b: &str| {
                    m.read(
                        &x,
                        &format!("{p}.{b}_connection.reader.read_logit"),
                        &format!("{p}.{b}_norm.weight"),
                    )
                };
                let shortcut = experts.then(|| {
                    m.read(
                        &x,
                        &format!("{p}.shortcut_moe_reader.read_logit"),
                        &format!("{p}.shortcut_moe_pre_norm.weight"),
                    )
                });
                if kind != Mixer::Dense {
                    let h = read("attention");
                    let a = format!("{p}.attention");
                    let y = if kind == Mixer::Product {
                        m.product(&a, &h, state)
                    } else {
                        m.sparse(&a, &h, &state[0], self.pos)
                    };
                    m.write(&x, &format!("{p}.attention_connection.writer"), &y);
                }
                if kind == Mixer::Dense || experts {
                    let h = read("ffn");
                    let y = if let Some(s) = shortcut {
                        m.moe(&p, &s, &h)
                    } else {
                        let h = m.project(&format!("{p}.ffn.ffn.w1"), &h, true);
                        m.project(&format!("{p}.ffn.ffn.w2"), &h, false)
                    };
                    m.write(&x, &format!("{p}.ffn_connection.writer"), &y);
                }
            }
            self.last = Some(m.read(&x, "wide_residual_readout.read_logit", "norm.weight"));
            self.pos += 1;
        }
        Ok(())
    }
}
impl DeviceModel {
    fn logits(&self, h: &Handle) -> Result<Vec<f32>> {
        let m = self;
        let g = &m.g;
        let logits = m.matrices["output"].apply(g, h, 0, None);
        let bytes = g.0.read_one(logits).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let values: Vec<_> = bytes
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        ensure!(
            values.len() == VOCAB && values.iter().all(|x| x.is_finite()),
            "invalid logits"
        );
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "GB10"]
    fn native_operands_and_sparse_ties() {
        let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
        let ones = g.upload(&0x3f80u16.to_le_bytes().repeat(32));
        let weights = g.upload(&0x3f80u16.to_le_bytes().repeat(32 * 8));
        let dense = Matrix {
            w: weights.clone(),
            s: None,
            n: 8,
            k: 32,
        }
        .dense(&g, &ones, 1);
        assert_eq!(
            &g.0.read_one(dense).unwrap()[..],
            32f32.to_le_bytes().repeat(8)
        );
        let (w, s) = g.pack(&weights, 32 * 8, None);
        let y = Matrix {
            w,
            s: Some(s),
            n: 8,
            k: 32,
        }
        .apply(&g, &ones, 0, None);
        assert_eq!(&g.0.read_one(y).unwrap()[..], 32f32.to_le_bytes().repeat(8));
        let w = g.upload(&[0x22; 128]);
        let s = g.upload(&[127; 8]);
        let route = g.upload(&[0; 80]);
        let y = Matrix {
            w,
            s: Some(s),
            n: 8,
            k: 32,
        }
        .apply(&g, &ones, 1, Some(&route));
        assert_eq!(
            &g.0.read_one(y).unwrap()[..],
            32f32.to_le_bytes().repeat(80)
        );
        let mut scores = vec![0u8; 2049 * 4];
        scores[8192..].copy_from_slice(&1f32.to_le_bytes());
        let ids = g.buf(8192);
        g.run("choose", 1, 1, 256, &[&g.upload(&scores), &ids], &[2049]);
        let bytes = g.0.read_one(ids).unwrap();
        let indices: Vec<_> = bytes
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        assert_eq!(
            indices,
            std::iter::once(2048).chain(0..2047).collect::<Vec<_>>()
        );
    }
}

impl DeviceModel {
    // MTP shares one SparseMQA + shortcut MoE block across the three steps.
    fn draft_step(
        &self,
        embedding: &Handle,
        previous: &Handle,
        cache: &Handle,
        pos: usize,
    ) -> Handle {
        let g = &self.g;
        let norm = |h: &Handle, n: &str| g.norm(h, &self.vectors[n], None, 3072, 1);
        let input = g.buf(12288);
        g.run(
            "concat_rows",
            12,
            1,
            256,
            &[
                &norm(embedding, "mtp_norm_e.weight"),
                &norm(previous, "mtp_norm_h.weight"),
                &input,
            ],
            &[],
        );
        let x = self.project("mtp_linear", &input, false);
        let a = self.sparse(
            "mtp_layers.0.attention",
            &norm(&x, "mtp_layers.0.attention_norm.weight"),
            cache,
            pos,
        );
        let h = g.add(&x, &a, 3072);
        let y = self.moe(
            "mtp_layers.0",
            &norm(&x, "mtp_layers.0.shortcut_moe_pre_norm.weight"),
            &norm(&h, "mtp_layers.0.ffn_norm.weight"),
        );
        norm(&g.add(&h, &y, 3072), "mtp_norm.weight")
    }
}

impl Session<'_> {
    /// Score three supplied continuations. Only the draft cache suffix is
    /// overwritten. The next accepted token replaces its first speculative row.
    pub fn draft_logits(&mut self, ids: [u32; 3]) -> Result<Vec<Vec<f32>>> {
        ensure!(
            self.capacity - self.pos >= 3 && ids.iter().all(|&x| x < VOCAB as u32),
            "invalid draft positions"
        );
        let m = self.model;
        let mut h = self.last.clone().context("missing target row")?;
        let mut out = Vec::new();
        for (i, id) in ids.into_iter().enumerate() {
            let e = m.g.buf(6144);
            m.g.run(
                "embed",
                12,
                1,
                256,
                &[&m.vectors["tok_embeddings.weight"], &e],
                &[id as usize],
            );
            h = m.draft_step(&e, &h, &self.draft_cache, self.pos - 1 + i);
            out.push(m.logits(&h)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
#[test]
#[ignore = "GB10 and the isolated Nano pile"]
fn checkpoint_forward() -> Result<()> {
    let path = std::env::var("NANO_PILE")?;
    let loader = Loader::new(CudaDevice::default())?;
    eprintln!("CUDA context ready");
    let store = crate::persist::read_model_pile_snapshot_read_only(std::path::Path::new(&path))?;
    let snap = crate::model_collection::snapshot_model_collection_in(&store)?;
    let root = crate::selection::select_model_root(
        snap.facts(),
        snap.store(),
        crate::selection::ModelSelector::Only,
    )?;
    eprintln!("opening root={root:X}, facts={}", snap.facts().len());
    let nano = Nano::from_snapshot(&snap, root)?;
    let text = "Café 1234567 猫";
    let encoded = nano.tokenizer.encode_ordinary(text);
    ensure!(
        nano.tokenizer.decode(&encoded) == text && nano.tokenizer.special_id("[IMG]") == Some(10),
        "Tekken roundtrip"
    );
    eprintln!(
        "reloaded {} tensors and {} tokens, roundtrip={encoded:?}",
        nano.weights.len(),
        nano.tokenizer.n_vocab()
    );
    let ids = nano.tokenizer.encode_ordinary("2 + 3 =");
    eprintln!("input {ids:?} root={root:X}");
    let m = loader.upload(nano)?;
    eprintln!("upload complete");
    let mut session = m.session(CONTEXT)?;
    let logits = session.append(&ids)?;
    ensure!(logits.windows(2).any(|p| p[0] != p[1]), "flat logits");
    eprintln!("text rows={} logits={}", ids.len(), logits.len());
    let pos = session.position();
    let draft = session.draft_logits([1032, 1053, 1046])?;
    ensure!(
        session.position() == pos && draft.len() == 3,
        "draft moved target"
    );
    let mut alternative = m.session(16)?;
    alternative.append(&ids)?;
    let other = alternative.append_image(&[0xbe80; 4 * 588], 2, 2)?;
    let image = session.append_image(&[0x3e80; 4 * 588], 2, 2)?;
    ensure!(
        image != other && image != logits && session.position() == pos + 2,
        "image path"
    );
    eprintln!(
        "draft rows={} final position={}",
        draft.len(),
        session.position()
    );
    Ok(())
}

#[test]
#[ignore = "GB10"]
fn both_cache_formats_at_sparse_boundary() {
    let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
    let ones = 0x3f80u16.to_le_bytes().repeat(4096);
    let input = g.upload(&ones);
    for draft in 0..=1 {
        let cache = g.buf(2049 * if draft == 0 { 660 } else { 1156 });
        // Only position 2048 is initialized. Check that the selected row
        // is actually read via the position, including the last value.
        g.run(
            "cache_row",
            5,
            1,
            32,
            &[&input, &input, &input, &cache],
            &[2048, draft],
        );
        let ids = g.upload(&2048u32.to_le_bytes());
        let y = g.buf(8192);
        g.run(
            "attend",
            16,
            1,
            256,
            &[&input, &cache, &ids, &y],
            &[1, draft],
        );
        assert_eq!(&g.0.read_one(y).unwrap()[..], ones.as_slice());
        g.run(
            "cache_row",
            5,
            1,
            32,
            &[&input, &input, &input, &cache],
            &[0, draft],
        );
        let scores = g.buf(4);
        g.run(
            "index_scores",
            1,
            1,
            256,
            &[&input, &input, &cache, &scores],
            &[1, draft],
        );
        assert_eq!(&g.0.read_one(scores).unwrap()[..], 512f32.to_le_bytes());
    }
}

#[test]
#[ignore = "GB10"]
fn product_decays_once_then_updates_three_times() {
    let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
    let one = 0x3f80u16.to_le_bytes();
    let mut keys = vec![0; 9216 * 2];
    for key in keys.chunks_exact_mut(256) {
        key[..2].copy_from_slice(&one);
    }
    let k = g.upload(&keys);
    let zeros = g.upload(&[0; 144]);
    let v = g.upload(&one.repeat(4608));
    let state = g.upload(&2f32.to_le_bytes().repeat(1536 * 128));
    let y = g.buf(3072);
    // Initial value 2 decays to 1. Three updates toward zero at beta=1/2
    // should leave 1/8 along the first key and 1 elsewhere.
    let values = g.upload(&[0; 9216]);
    g.run(
        "product",
        192,
        1,
        256,
        &[
            &k, &k, &values, &zeros, &zeros, &zeros, &zeros, &v, &state, &y,
        ],
        &[],
    );
    let bytes = g.0.read_one(state).unwrap();
    for row in bytes.chunks_exact(512) {
        let first = f32::from_le_bytes(row[..4].try_into().unwrap());
        assert!((first - 0.125).abs() < 0.00001);
        assert_eq!(row[4..8], 1f32.to_le_bytes());
    }
}

#[test]
#[ignore = "GB10"]
fn fragments_preserve_row_scales_nibbles_and_routed_inputs() {
    // All values are exact in E4M3. Single-coordinate rows make each answer
    // a known lookup, including both halves of K and both nibble positions.
    let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
    let row: Vec<f32> = (1..=16)
        .map(|i| i as f32)
        .chain((1..=16).map(|i| -(i as f32)))
        .collect();
    let bf = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
    let inputs: Vec<_> = (0..10)
        .flat_map(|i| row.iter().flat_map(move |v| bf(v * 2f32.powi(i))))
        .collect();
    let x = g.upload(&inputs);
    let columns = [0usize, 5, 10, 15, 16, 21, 26, 31];
    let mut dense = vec![0u8; 8 * 32 * 2];
    let mut packed = vec![0u8; 10 * 8 * 16];
    let mut scales = vec![0u8; 10 * 8];
    let mut ids = [0u8; 80];
    for (r, k) in columns.into_iter().enumerate() {
        let at = (32 * r + k) * 2;
        dense[at..at + 2].copy_from_slice(&bf(2f32.powi(r as i32)));
        for e in 0..10 {
            scales[e * 8 + r] = 127 + r as u8;
            packed[(8 * e + r) * 16 + k / 2] = (if e % 2 == 0 { 2 } else { 10 }) << (4 * (k % 2));
            ids[e * 4] = (9 - e) as u8;
        }
    }
    let dense = g.upload(&dense);
    let y = Matrix {
        w: dense.clone(),
        s: None,
        n: 8,
        k: 32,
    }
    .dense(&g, &x, 1);
    let expected = [1f32, 12., 44., 128., -16., -192., -704., -2048.];
    let bytes = expected.map(f32::to_le_bytes).concat();
    assert_eq!(&g.0.read_one(y).unwrap()[..], bytes);
    let (w, s) = g.pack(&dense, 256, None);
    let y = Matrix {
        w,
        s: Some(s),
        n: 8,
        k: 32,
    }
    .apply(&g, &x, 0, None);
    assert_eq!(&g.0.read_one(y).unwrap()[..], bytes);
    let y = Matrix {
        w: g.upload(&packed),
        s: Some(g.upload(&scales)),
        n: 8,
        k: 32,
    }
    .apply(&g, &x, 2, Some(&g.upload(&ids)));
    let data = g.0.read_one(y).unwrap();
    for (i, chunk) in data.chunks_exact(32).enumerate() {
        let factor = if i % 2 == 0 { -1. } else { 1. } * 2f32.powi(i as i32);
        assert_eq!(
            chunk,
            expected.map(|v| (v * factor).to_le_bytes()).concat(),
            "route {i}"
        );
    }
}

#[test]
#[ignore = "GB10"]
fn finite_negative_router_tail() {
    let g = Gpu(CudaRuntime::client(&CudaDevice::default()));
    for v in [-90f32, -200f32] {
        let logits = g.upload(&v.to_le_bytes().repeat(512));
        let bias = g.upload(&[0; 2048]);
        let route = g.buf(80);
        g.run("select_route", 1, 1, 1, &[&logits, &bias, &route], &[]);
        let bytes = g.0.read_one(route).unwrap();
        for (i, pair) in bytes[..40]
            .chunks_exact(4)
            .zip(bytes[40..].chunks_exact(4))
            .enumerate()
        {
            assert_eq!(u32::from_le_bytes(pair.0.try_into().unwrap()), i as u32);
            assert!((f32::from_le_bytes(pair.1.try_into().unwrap()) - 0.316).abs() < 1e-6);
        }
    }
}
