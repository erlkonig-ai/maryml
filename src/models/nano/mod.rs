//! Mistral 5 Nano preview. Physical names retain Megatron slot numbers.
//! E belongs to the previous mixer. The three MTP steps reuse a single block.
use crate::leaf::{Elem, Leaf};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;

#[cfg(feature = "k3tok")]
pub mod chat;
#[cfg(feature = "nano-cuda")]
pub mod cuda;
#[cfg(feature = "nano-cuda")]
pub use cuda::immune_watcher;
#[cfg(feature = "nano-import")]
pub mod import;
pub mod pilot;
pub mod steer;
pub mod visual_memory;

pub const REVISION: &str = "001e8a39c5a0559a4da5683056bcc5547f0a2a18";
pub const PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
pub const CONTEXT: usize = 1 << 20;
pub const VOCAB: usize = 262144;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mixer {
    Product,
    Sparse,
    Dense,
}

pub fn slots() -> impl Iterator<Item = (usize, Mixer, bool)> {
    PATTERN.bytes().enumerate().filter_map(|(i, c)| {
        let kind = match c {
            b'M' => Mixer::Product,
            b'*' => Mixer::Sparse,
            b'-' => Mixer::Dense,
            b'E' => return None,
            _ => unreachable!(),
        };
        Some((i, kind, PATTERN.as_bytes().get(i + 1) == Some(&b'E')))
    })
}

// Enumerate independently of the checkpoint. A missing scale, wrong rank
// or shifted expert prefix must fail even when the file count still agrees.
fn layout(mut visit: impl FnMut(&str, Elem, &[usize]) -> Result<()>) -> Result<()> {
    use Elem::{Bf16, F32, U8};
    for (name, shape) in [
        ("tok_embeddings", &[VOCAB, 3072][..]),
        ("output", &[VOCAB, 3072]),
        ("norm", &[3072]),
        ("mtp_norm", &[3072]),
        ("mtp_norm_e", &[3072]),
        ("mtp_norm_h", &[3072]),
        ("mtp_linear", &[3072, 6144]),
        ("vision_encoder.ln_pre", &[2048]),
        ("vision_encoder.patch_conv", &[2048, 3, 14, 14]),
        ("patch_merger.merging_layer", &[2048, 8192]),
        ("pre_mm_projector_norm", &[2048]),
        ("vision_language_adapter.w_in", &[3072, 2048]),
        ("vision_language_adapter.w_out", &[3072, 3072]),
    ] {
        visit(&format!("{name}.weight"), Bf16, shape)?;
    }
    visit("mtp_linear.qscale_weight", F32, &[3072, 192])?;
    visit("wide_residual_readout.read_logit", Bf16, &[3])?;
    for i in 0..30 {
        for (name, shape) in [
            ("attention_norm", &[2048][..]),
            ("ffn_norm", &[2048]),
            ("attention.wq", &[2048, 2048]),
            ("attention.wk", &[2048, 2048]),
            ("attention.wv", &[2048, 2048]),
            ("attention.wo", &[2048, 2048]),
            ("feed_forward.w1", &[6144, 2048]),
            ("feed_forward.w2", &[2048, 6144]),
            ("feed_forward.w3", &[6144, 2048]),
        ] {
            visit(
                &format!("vision_encoder.transformer.layers.{i}.{name}.weight"),
                Bf16,
                shape,
            )?;
        }
    }
    for (prefix, kind, experts, mtp) in slots()
        .map(|(i, k, e)| (format!("layers.{i}"), k, e, false))
        .chain([(String::from("mtp_layers.0"), Mixer::Sparse, true, true)])
    {
        let mut add = |n: &str, t, s: &[usize]| visit(&format!("{prefix}.{n}"), t, s);
        let mut branches = Vec::new();
        if kind != Mixer::Dense {
            branches.push("attention");
        }
        if experts || kind == Mixer::Dense {
            branches.push("ffn");
        }
        for b in branches {
            add(&format!("{b}_norm.weight"), Bf16, &[3072])?;
            if !mtp {
                for p in [
                    "reader.read_logit",
                    "writer.discount.retention_logit",
                    "writer.write_logit",
                ] {
                    add(&format!("{b}_connection.{p}"), Bf16, &[3])?;
                }
            }
        }
        let mut scaled = Vec::new();
        match kind {
            Mixer::Product => {
                for (n, shape) in [
                    ("decay.A_log", &[24][..]),
                    ("decay.dt_bias", &[24]),
                    ("q_conv1d.weight", &[3072, 4]),
                    ("k_conv1d.weight", &[9216, 4]),
                    ("v_conv1d.weight", &[4608, 4]),
                    ("o_norm.weight", &[1536]),
                    ("w_beta.weight", &[72, 3072]),
                    ("w_decay.weight", &[24, 3072]),
                    ("wq.weight", &[3072, 3072]),
                    ("wk.weight", &[9216, 3072]),
                    ("wv.weight", &[4608, 3072]),
                    ("wo.weight", &[3072, 1536]),
                    ("wo_gate.weight", &[1536, 3072]),
                ] {
                    add(&format!("attention.{n}"), Bf16, shape)?;
                }
            }
            Mixer::Sparse => {
                scaled.extend([
                    ("attention.wq", 4096, 3072),
                    ("attention.wk", 256, 3072),
                    ("attention.wv", 256, 3072),
                    ("attention.wo", 3072, 4096),
                    ("attention.indexer.wq_b", 512, 3072),
                ]);
                for (n, d) in [("k_norm", 128), ("q_input_norm", 3072)] {
                    for p in ["weight", "bias"] {
                        add(&format!("attention.indexer.{n}.{p}"), Bf16, &[d])?;
                    }
                }
                add("attention.indexer.wk.weight", Bf16, &[128, 3072])?;
                add("attention.indexer.weights_proj.weight", Bf16, &[4, 3072])?;
            }
            Mixer::Dense => {
                scaled.extend([("ffn.ffn.w1", 12288, 3072), ("ffn.ffn.w2", 3072, 12288)])
            }
        }
        if experts {
            if !mtp {
                add("shortcut_moe_reader.read_logit", Bf16, &[3])?;
            }
            add("shortcut_moe_pre_norm.weight", Bf16, &[3072])?;
            add("gate.weight", Bf16, &[512, 3072])?;
            add("router_biases", F32, &[512])?;
            add("routed_expert_down_proj.weight", Bf16, &[768, 3072])?;
            add("routed_expert_norm.weight", Bf16, &[768])?;
            add("routed_expert_up_proj.weight", Bf16, &[3072, 768])?;
            scaled.extend([
                ("shared_experts.w1", 4096, 3072),
                ("shared_experts.w2", 3072, 4096),
            ]);
            for i in 0..512 {
                for (w, out, input) in [("w1", 4096, 768), ("w2", 768, 4096)] {
                    add(&format!("experts.{i}.{w}.weight"), U8, &[out, input / 2])?;
                    add(
                        &format!("experts.{i}.{w}.weight_scale"),
                        U8,
                        &[out, input / 32],
                    )?;
                }
            }
        }
        for (w, out, input) in scaled {
            add(&format!("{w}.weight"), Bf16, &[out, input])?;
            add(&format!("{w}.qscale_weight"), F32, &[out, input / 32])?;
        }
    }
    Ok(())
}

pub fn validate(weights: &HashMap<String, Leaf>) -> Result<()> {
    let mut count = 0;
    layout(|name, ty, shape| {
        let leaf = weights
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            leaf.elem() == ty
                && leaf
                    .dims()
                    .iter()
                    .copied()
                    .eq(shape.iter().map(|&d| d as u64)),
            "wrong type or shape for {name}"
        );
        count += 1;
        Ok(())
    })?;
    ensure!(weights.len() == count, "unexpected members");
    Ok(())
}

/// Validate graph-resolved typed handles against the exact Nano layout (names,
/// element formats, ranks, and exact member count) without touching tensor bytes.
pub fn validate_handles(handles: &HashMap<String, crate::leaf::TypedLeafRef>) -> Result<()> {
    let mut count = 0;
    layout(|name, ty, shape| {
        let r = handles
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            r.elem == ty && r.rank == shape.len(),
            "wrong type or rank for {name}"
        );
        count += 1;
        Ok(())
    })?;
    ensure!(handles.len() == count, "unexpected members");
    Ok(())
}

/// Expected `(elem, dims)` table for every Nano tensor, keyed by safetensor name.
pub(crate) fn expected_shapes() -> HashMap<String, (Elem, Vec<u64>)> {
    let mut map = HashMap::with_capacity(61_000);
    layout(|name, ty, shape| {
        map.insert(
            name.to_owned(),
            (ty, shape.iter().map(|&d| d as u64).collect()),
        );
        Ok(())
    })
    .expect("infallible layout walk");
    map
}

#[test]
fn release_geometry() -> Result<()> {
    let mut names = std::collections::HashSet::new();
    let mut bytes = 0u64;
    layout(|n, t, s| {
        assert!(names.insert(n.to_string()));
        bytes += s.iter().product::<usize>() as u64
            * match t {
                Elem::F32 => 4,
                Elem::Bf16 => 2,
                Elem::U8 => 1,
                _ => unreachable!(),
            };
        Ok(())
    })?;
    assert_eq!((names.len(), bytes), (60861, 63283851710));
    assert!(names.contains("layers.5.experts.511.w2.weight_scale"));
    assert!(!names.iter().any(|n| n.starts_with("layers.6.")));
    Ok(())
}

#[cfg(feature = "k3tok")]
#[derive(Clone, Copy, Debug, Default)]
pub struct SnapshotTiming {
    pub config_s: f64,
    pub tokenizer_s: f64,
    pub graph_index_s: f64,
    pub layout_check_s: f64,
}

#[cfg(feature = "k3tok")]
pub struct Nano<S = triblespace::core::repo::pile::PileSnapshot> {
    pub store: S,
    pub handles: HashMap<String, crate::leaf::TypedLeafRef>,
    pub tokenizer: crate::tiktoken::Tiktoken,
    /// Deterministic BLAKE3 digest over the exact selected Nano content
    /// (canonical config JSON, tokenizer pattern/ranks/specials, and sorted
    /// `(name, elem, rank, blob_handle)` tensor table). Invariant to unrelated
    /// commits in a shared model collection and sensitive to any change under
    /// the selected root.
    pub content_digest: [u8; 32],
}

#[cfg(feature = "k3tok")]
fn load_tokenizer_parts<B: triblespace::prelude::BlobStoreGet + Sync>(
    facts: &impl triblespace::core::query::TriblePattern,
    store: &B,
    root: triblespace::prelude::Id,
) -> Result<(String, Vec<(Vec<u8>, u64)>, Vec<(String, u64)>)> {
    use crate::tokenizer::*;
    let parts = crate::selection::model_root_parts(facts, root)?;
    let id = parts.tokenizer.context("missing tokenizer")?;
    let pattern =
        load_pre_tokenizer_pattern(facts, store, id).context("missing Tekken pattern")?;
    let ranks = load_tiktoken_ranks_par(facts, store, id);
    let special = load_added(facts, store, id);
    ensure!(
        special.len() == 1000 && special.iter().enumerate().all(|(i, (_, n))| *n == i as u64),
        "invalid specials"
    );
    ensure!(
        ranks.iter().all(|(_, n)| (1000..VOCAB as u64).contains(n)),
        "invalid rank"
    );
    Ok((pattern, ranks, special))
}

/// Load only the Mistral 5 Nano Tekken tokenizer from a model graph without
/// indexing or loading any weight tensors.
#[cfg(feature = "k3tok")]
pub fn load_tokenizer_from_graph<B: triblespace::prelude::BlobStoreGet + Sync>(
    facts: &impl triblespace::core::query::TriblePattern,
    store: &B,
    root: triblespace::prelude::Id,
) -> Result<crate::tiktoken::Tiktoken> {
    let (pattern, ranks, special) = load_tokenizer_parts(facts, store, root)?;
    let tokenizer = crate::tiktoken::Tiktoken::new(
        ranks.into_iter().map(|(b, n)| (b, n as u32)),
        special.into_iter().map(|(s, n)| (s, n as u32)),
        &pattern,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(tokenizer.n_vocab() == VOCAB, "incomplete tokenizer");
    Ok(tokenizer)
}

#[cfg(feature = "k3tok")]
impl<S: triblespace::prelude::BlobStoreGet + Clone + Sync> Nano<S> {
    pub fn from_graph(
        facts: &impl triblespace::core::query::TriblePattern,
        store: &S,
        root: triblespace::prelude::Id,
    ) -> Result<Self> {
        Self::from_graph_timed(facts, store, root).map(|(nano, _)| nano)
    }

    pub fn from_graph_timed(
        facts: &impl triblespace::core::query::TriblePattern,
        store: &S,
        root: triblespace::prelude::Id,
    ) -> Result<(Self, SnapshotTiming)> {
        use std::time::Instant;
        let mut timing = SnapshotTiming::default();

        let t0 = Instant::now();
        let parts = crate::selection::model_root_parts(facts, root)?;
        let params =
            crate::jsonfacts::load_json(facts, store, parts.config.context("missing config")?)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        check_config(&params)?;
        timing.config_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let (pattern, ranks, special) = load_tokenizer_parts(facts, store, root)?;
        let tokenizer_load = t1.elapsed();

        let t2 = Instant::now();
        let handles = crate::selection::index_typed_handles_for_root(facts, store, root)?;
        timing.graph_index_s = t2.elapsed().as_secs_f64();

        let t3 = Instant::now();
        validate_handles(&handles)?;
        let content_digest =
            selected_content_digest(&params, &pattern, &ranks, &special, &handles);
        timing.layout_check_s = t3.elapsed().as_secs_f64();

        let t1b = Instant::now();
        let tokenizer = crate::tiktoken::Tiktoken::new(
            ranks.into_iter().map(|(b, n)| (b, n as u32)),
            special.into_iter().map(|(s, n)| (s, n as u32)),
            &pattern,
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        ensure!(tokenizer.n_vocab() == VOCAB, "incomplete tokenizer");
        timing.tokenizer_s = (tokenizer_load + t1b.elapsed()).as_secs_f64();

        Ok((
            Self {
                store: store.clone(),
                handles,
                tokenizer,
                content_digest,
            },
            timing,
        ))
    }

    pub fn from_snapshot(
        snapshot: &crate::model_collection::ModelSnapshot<S>,
        root: triblespace::prelude::Id,
    ) -> Result<Self> {
        Self::from_graph(snapshot.facts(), snapshot.store(), root)
    }

    pub fn from_snapshot_timed(
        snapshot: &crate::model_collection::ModelSnapshot<S>,
        root: triblespace::prelude::Id,
    ) -> Result<(Self, SnapshotTiming)> {
        Self::from_graph_timed(snapshot.facts(), snapshot.store(), root)
    }

    pub fn tensor_count(&self) -> usize {
        self.handles.len()
    }

    /// Fetch and verify every tensor blob (BLAKE3 + exact element type & dims)
    /// in parallel across CPU cores, dropping each view immediately.
    pub fn validate_all_blobs(&self) -> Result<()> {
        let shapes = expected_shapes();
        let items: Vec<(&str, crate::leaf::TypedLeafRef, &(Elem, Vec<u64>))> = self
            .handles
            .iter()
            .map(|(name, &r)| (name.as_str(), r, &shapes[name]))
            .collect();
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 12))
            .unwrap_or(4);
        let chunk = items.len().div_ceil(threads).max(1);
        let results: Vec<Result<()>> = std::thread::scope(|s| {
            let mut workers = Vec::new();
            for slice in items.chunks(chunk) {
                let store = &self.store;
                workers.push(s.spawn(move || {
                    for &(name, r, (ty, dims)) in slice {
                        let leaf = r
                            .load(store)
                            .with_context(|| format!("load Nano tensor {name}"))?;
                        ensure!(
                            leaf.elem() == *ty && leaf.dims() == dims.as_slice(),
                            "wrong type or shape for {name}"
                        );
                    }
                    Ok(())
                }));
            }
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });
        for res in results {
            res?;
        }
        Ok(())
    }
}

#[cfg(feature = "k3tok")]
fn check_config(p: &serde_json::Value) -> Result<()> {
    ensure!(
        p["hybrid_layer_pattern"] == PATTERN
            && p["dim"] == 3072
            && p["n_layers"] == 72
            && p["max_position_embeddings"] == CONTEXT
            && p["vocab_size"] == VOCAB
            && p["gdp"]["num_householder"] == 3
            && p["residual"]["wide_residual"]["num_residuals"] == 3
            && p["moe"]["num_experts_per_tok"] == 10
            && p["moe"]["expert_latent_dim"] == 768
            && p["moe"]["experts_fake_quant"] == "mxfp4"
            && p["converted"]["PackMxfp4RoutedExperts"] == true
            && p["quantization"]["block_size_in"] == 32
            && p["quantization"]["qformat_weight"] == "fp8_e4m3"
            && p["dsa"]["topk"] == 2048
            && p["dsa"]["fp8_kv_cache"] == true
            && p["mtp"]["depth"] == 3
            && p["mtp"]["n_layers"] == 1
            && p["vision_encoder"]["num_hidden_layers"] == 30,
        "unsupported Nano configuration"
    );
    Ok(())
}

#[cfg(feature = "k3tok")]
fn hash_bytes(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

#[cfg(feature = "k3tok")]
fn hash_json(hasher: &mut blake3::Hasher, value: &serde_json::Value) {
    match value {
        serde_json::Value::Null => {
            hasher.update(&[0]);
        }
        serde_json::Value::Bool(b) => {
            hasher.update(&[1, u8::from(*b)]);
        }
        serde_json::Value::Number(n) => {
            hasher.update(&[2]);
            hash_bytes(hasher, n.to_string().as_bytes());
        }
        serde_json::Value::String(s) => {
            hasher.update(&[3]);
            hash_bytes(hasher, s.as_bytes());
        }
        serde_json::Value::Array(items) => {
            hasher.update(&[4]);
            hasher.update(&(items.len() as u64).to_le_bytes());
            for item in items {
                hash_json(hasher, item);
            }
        }
        serde_json::Value::Object(map) => {
            hasher.update(&[5]);
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort_unstable();
            hasher.update(&(keys.len() as u64).to_le_bytes());
            for key in keys {
                hash_bytes(hasher, key.as_bytes());
                hash_json(hasher, &map[key]);
            }
        }
    }
}

#[cfg(feature = "k3tok")]
fn elem_tag(elem: Elem) -> u8 {
    match elem {
        Elem::F32 => 1,
        Elem::F16 => 2,
        Elem::Bf16 => 3,
        Elem::Nvfp4 => 4,
        Elem::U8 => 5,
        Elem::E4m3 => 6,
    }
}

/// Deterministic BLAKE3 digest over every piece of selected Nano data read from
/// a `ModelSnapshot`: canonical config JSON, Tekken pattern/ranks/specials, and
/// sorted `(name, elem, rank, blob_handle)` tensor table.
#[cfg(feature = "k3tok")]
pub fn selected_content_digest(
    params: &serde_json::Value,
    pattern: &str,
    ranks: &[(Vec<u8>, u64)],
    special: &[(String, u64)],
    handles: &HashMap<String, crate::leaf::TypedLeafRef>,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hash_bytes(&mut hasher, b"mary.nano.selected_content.v1");
    hash_json(&mut hasher, params);
    hash_bytes(&mut hasher, pattern.as_bytes());

    let mut sorted_ranks: Vec<(u64, &[u8])> =
        ranks.iter().map(|(b, r)| (*r, b.as_slice())).collect();
    sorted_ranks.sort_unstable();
    hasher.update(&(sorted_ranks.len() as u64).to_le_bytes());
    for (rank, bytes) in sorted_ranks {
        hasher.update(&rank.to_le_bytes());
        hash_bytes(&mut hasher, bytes);
    }

    let mut sorted_special: Vec<(u64, &str)> =
        special.iter().map(|(s, id)| (*id, s.as_str())).collect();
    sorted_special.sort_unstable();
    hasher.update(&(sorted_special.len() as u64).to_le_bytes());
    for (id, spelling) in sorted_special {
        hasher.update(&id.to_le_bytes());
        hash_bytes(&mut hasher, spelling.as_bytes());
    }

    let mut sorted_handles: Vec<(&str, crate::leaf::TypedLeafRef)> =
        handles.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    sorted_handles.sort_unstable_by_key(|(k, _)| *k);
    hasher.update(&(sorted_handles.len() as u64).to_le_bytes());
    for (name, leaf) in sorted_handles {
        hash_bytes(&mut hasher, name.as_bytes());
        hasher.update(&[elem_tag(leaf.elem)]);
        hasher.update(&(leaf.rank as u64).to_le_bytes());
        hasher.update(&leaf.raw_handle());
    }

    *hasher.finalize().as_bytes()
}

#[cfg(all(test, feature = "k3tok"))]
mod content_digest_tests {
    use super::*;
    use crate::leaf::TypedLeafRef;

    #[test]
    fn selected_content_digest_is_order_independent_and_sensitive_to_any_selected_change() {
        let params_a = serde_json::json!({"dim": 3072, "n_layers": 72});
        let params_b = serde_json::json!({"n_layers": 72, "dim": 3072});
        let params_diff = serde_json::json!({"dim": 3072, "n_layers": 73});
        let ranks_a = vec![(vec![65], 1000u64), (vec![66], 1001u64)];
        let ranks_b = vec![(vec![66], 1001u64), (vec![65], 1000u64)];
        let ranks_diff = vec![(vec![65], 1000u64), (vec![67], 1001u64)];
        let special = vec![("<s>".to_owned(), 1u64)];
        let mut h1 = HashMap::new();
        h1.insert("a".to_owned(), TypedLeafRef::for_test(Elem::F32, 1, [1u8; 32]));
        h1.insert("b".to_owned(), TypedLeafRef::for_test(Elem::Bf16, 2, [2u8; 32]));
        let mut h2 = HashMap::new();
        h2.insert("b".to_owned(), TypedLeafRef::for_test(Elem::Bf16, 2, [2u8; 32]));
        h2.insert("a".to_owned(), TypedLeafRef::for_test(Elem::F32, 1, [1u8; 32]));
        let mut h_diff_blob = h1.clone();
        h_diff_blob.insert("a".to_owned(), TypedLeafRef::for_test(Elem::F32, 1, [9u8; 32]));
        let mut h_diff_elem = h1.clone();
        h_diff_elem.insert("a".to_owned(), TypedLeafRef::for_test(Elem::Bf16, 1, [1u8; 32]));
        let mut h_diff_rank = h1.clone();
        h_diff_rank.insert("a".to_owned(), TypedLeafRef::for_test(Elem::F32, 2, [1u8; 32]));

        let d1 = selected_content_digest(&params_a, r"[\s\S]", &ranks_a, &special, &h1);
        let d2 = selected_content_digest(&params_b, r"[\s\S]", &ranks_b, &special, &h2);
        assert_eq!(d1, d2, "ordering must not affect selected_content_digest");
        assert_ne!(
            d1,
            selected_content_digest(&params_diff, r"[\s\S]", &ranks_a, &special, &h1)
        );
        assert_ne!(
            d1,
            selected_content_digest(&params_a, r"\w+", &ranks_a, &special, &h1)
        );
        assert_ne!(
            d1,
            selected_content_digest(&params_a, r"[\s\S]", &ranks_diff, &special, &h1)
        );
        assert_ne!(
            d1,
            selected_content_digest(&params_a, r"[\s\S]", &ranks_a, &special, &h_diff_blob)
        );
        assert_ne!(
            d1,
            selected_content_digest(&params_a, r"[\s\S]", &ranks_a, &special, &h_diff_elem)
        );
        assert_ne!(
            d1,
            selected_content_digest(&params_a, r"[\s\S]", &ranks_a, &special, &h_diff_rank)
        );
    }

    #[cfg(feature = "k3tok")]
    fn valid_test_config() -> serde_json::Value {
        let cfg = serde_json::json!({
            "hybrid_layer_pattern": PATTERN,
            "dim": 3072,
            "n_layers": 72,
            "max_position_embeddings": CONTEXT,
            "vocab_size": VOCAB,
            "gdp": { "num_householder": 3 },
            "residual": { "wide_residual": { "num_residuals": 3 } },
            "moe": {
                "num_experts_per_tok": 10,
                "expert_latent_dim": 768,
                "experts_fake_quant": "mxfp4"
            },
            "converted": { "PackMxfp4RoutedExperts": true },
            "quantization": { "block_size_in": 32, "qformat_weight": "fp8_e4m3" },
            "dsa": { "topk": 2048, "fp8_kv_cache": true },
            "mtp": { "depth": 3, "n_layers": 1 },
            "vision_encoder": { "num_hidden_layers": 30 }
        });
        check_config(&cfg).expect("valid_test_config must satisfy check_config");
        cfg
    }

    #[cfg(feature = "k3tok")]
    #[test]
    fn nano_graph_readers_work_on_succinct_and_union_archives_with_unrelated_facts() {
        use crate::format::attrs;
        use crate::leaf::leaf;
        use crate::tokenizer as tok;
        use triblespace::core::blob::encodings::succinctarchive::{
            OrderedUniverse, SuccinctArchive, UnionArchive,
        };
        use triblespace::core::blob::encodings::tensor::elements::{BF16, F32, U8};
        use triblespace::core::blob::encodings::tensor::Tensor;
        use triblespace::core::id::{ExclusiveId, ufoid};
        use triblespace::core::metadata;
        use triblespace::core::repo::memoryrepo::MemoryRepo;
        use triblespace::core::repo::{BlobStorePut, SnapshotSource};
        use triblespace::core::trible::TribleSet;
        use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
        use triblespace::prelude::inlineencodings::Handle;
        use triblespace::prelude::*;

        let mut repo = MemoryRepo::default();
        let mut facts = TribleSet::new();
        let root_ex = ufoid();
        let root = *root_ex;

        let cfg = valid_test_config();
        let mut cfg_frag = triblespace::prelude::Fragment::empty();
        let cfg_id = crate::jsonfacts::save_json(&cfg, &mut repo, &mut cfg_frag).unwrap();
        facts += cfg_frag;

        let tok_ex = ufoid();
        let tok_id = *tok_ex;
        let pre_ex = ufoid();
        let pat_h: Inline<Handle<UTF8String>> = repo.put(r"[\s\S]".to_owned()).unwrap();
        facts += entity! { &pre_ex @ tok::attrs::pattern: pat_h };
        facts += entity! { &tok_ex @
            metadata::tag: tok::ty::TIKTOKEN,
            tok::attrs::pre_tokenizer: *pre_ex,
        };

        let mut added_ids = Vec::new();
        for (idx, marker) in crate::models::nano::chat::Marker::ALL.iter().enumerate() {
            let h: Inline<Handle<UTF8String>> = repo.put(marker.spelling().to_owned()).unwrap();
            let e = ufoid();
            added_ids.push(*e);
            facts += entity! { &e @
                tok::attrs::piece: h,
                tok::attrs::token_id: marker.expected_id() as u64,
                tok::attrs::index: idx as u64,
            };
        }
        facts += entity! { ExclusiveId::force_ref(&tok_id) @ tok::attrs::added*: added_ids.iter() };

        let mut vocab_ids = Vec::new();
        for i in 0..8u64 {
            let h: Inline<Handle<RawBytes>> =
                repo.put::<RawBytes, _>(vec![(b'a' + i as u8)]).unwrap();
            let e = ufoid();
            vocab_ids.push(*e);
            facts += entity! { &e @
                tok::attrs::piece_bytes: h,
                tok::attrs::token_id: 1000 + i,
            };
        }
        facts += entity! { ExclusiveId::force_ref(&tok_id) @ tok::attrs::vocab*: vocab_ids.iter() };

        let mut member_ids = Vec::new();
        for (name, kind) in [
            ("tok_embeddings.weight", 0u8),
            ("norm.weight", 1u8),
            ("layers.0.feed_forward.w1.weight_scale", 2u8),
        ] {
            let name_h: Inline<Handle<UTF8String>> = repo.put(name.to_owned()).unwrap();
            let m_ex = ufoid();
            let w_ex = ufoid();
            member_ids.push(*m_ex);
            facts += entity! { &m_ex @
                attrs::safetensor_path: name_h,
                attrs::weight: *w_ex,
            };
            let raw = [0x11u8 + kind; 32];
            match kind {
                0 => {
                    let h: Inline<Handle<Tensor<BF16, 2>>> = Inline::new(raw);
                    facts += entity! { &w_ex @ leaf::<BF16, 2>(): h };
                }
                1 => {
                    let h: Inline<Handle<Tensor<F32, 1>>> = Inline::new(raw);
                    facts += entity! { &w_ex @ leaf::<F32, 1>(): h };
                }
                _ => {
                    let h: Inline<Handle<Tensor<U8, 2>>> = Inline::new(raw);
                    facts += entity! { &w_ex @ leaf::<U8, 2>(): h };
                }
            }
        }
        facts += entity! { &root_ex @
            tok::attrs::tokenizer: tok_id,
            attrs::config: cfg_id,
            attrs::member*: member_ids.iter(),
        };

        let mut noise = TribleSet::new();
        for i in 0..200u64 {
            let e = ufoid();
            let txt: Inline<Handle<UTF8String>> =
                repo.put(format!("unrelated-workspace-note-{i}")).unwrap();
            noise += entity! { &e @ attrs::safetensor_path: txt };
        }

        let store = SnapshotSource::snapshot(&mut repo).unwrap();
        let mut combined = facts.clone();
        combined += noise.clone();
        let succinct: SuccinctArchive<OrderedUniverse> = (&combined).into();
        let shard_model: SuccinctArchive<OrderedUniverse> = (&facts).into();
        let shard_noise: SuccinctArchive<OrderedUniverse> = (&noise).into();
        let union = UnionArchive::new(vec![shard_model, shard_noise]);

        let expected_handles =
            crate::selection::index_typed_handles_for_root(&combined, &store, root).unwrap();
        for (label, archive_handles, parts, loaded_cfg, pat, added, ranks) in [
            (
                "SuccinctArchive",
                crate::selection::index_typed_handles_for_root(&succinct, &store, root).unwrap(),
                crate::selection::model_root_parts(&succinct, root).unwrap(),
                crate::jsonfacts::load_json(&succinct, &store, cfg_id).unwrap(),
                tok::load_pre_tokenizer_pattern(&succinct, &store, tok_id),
                tok::load_added(&succinct, &store, tok_id),
                tok::load_tiktoken_ranks_par(&succinct, &store, tok_id),
            ),
            (
                "UnionArchive",
                crate::selection::index_typed_handles_for_root(&union, &store, root).unwrap(),
                crate::selection::model_root_parts(&union, root).unwrap(),
                crate::jsonfacts::load_json(&union, &store, cfg_id).unwrap(),
                tok::load_pre_tokenizer_pattern(&union, &store, tok_id),
                tok::load_added(&union, &store, tok_id),
                tok::load_tiktoken_ranks_par(&union, &store, tok_id),
            ),
        ] {
            assert_eq!(archive_handles, expected_handles, "{label} handles");
            assert_eq!(parts.config, Some(cfg_id), "{label} config id");
            assert_eq!(parts.tokenizer, Some(tok_id), "{label} tokenizer id");
            check_config(&loaded_cfg).unwrap();
            assert_eq!(pat.as_deref(), Some(r"[\s\S]"), "{label} pattern");
            assert_eq!(added.len(), crate::models::nano::chat::Marker::ALL.len(), "{label} added");
            assert_eq!(ranks.len(), 8, "{label} ranks");
        }
    }

    #[cfg(feature = "k3tok")]
    #[test]
    #[ignore = "heavy 262k-vocab + 60,861-tensor fixture; run with --release -- --ignored"]
    fn nano_from_graph_and_tokenizer_read_succinct_and_union_archives_with_unrelated_facts() {
        use crate::format::attrs;
        use crate::leaf::leaf;
        use crate::model_collection::ModelSnapshot;
        use crate::models::nano::chat::Marker;
        use triblespace::core::blob::encodings::succinctarchive::{
            OrderedUniverse, SuccinctArchive, UnionArchive,
        };
        use triblespace::core::blob::encodings::tensor::elements::{BF16, F32, U8};
        use triblespace::core::blob::encodings::tensor::Tensor;
        use triblespace::core::collection::{
            AdmissionPolicy, CollectionPolicy, CollectionStoreExt, Support,
        };
        use triblespace::core::id::{ExclusiveId, ufoid};
        use triblespace::core::metadata;
        use triblespace::core::repo::memoryrepo::MemoryRepo;
        use triblespace::core::repo::{BlobStorePut, SnapshotSource};
        use triblespace::core::trible::TribleSet;
        use triblespace::prelude::blobencodings::{RawBytes, UTF8String};
        use triblespace::prelude::inlineencodings::Handle;
        use triblespace::prelude::*;

        let cfg = valid_test_config();
        let mut marker_by_id: HashMap<u64, &'static str> = HashMap::new();
        for marker in Marker::ALL {
            marker_by_id.insert(marker.expected_id() as u64, marker.spelling());
        }

        let mut repo = MemoryRepo::default();
        let mut facts = TribleSet::new();
        let root_ex = ufoid();
        let root = *root_ex;

        let mut cfg_frag = triblespace::prelude::Fragment::empty();
        let cfg_id = crate::jsonfacts::save_json(&cfg, &mut repo, &mut cfg_frag).unwrap();
        facts += cfg_frag;

        let tok_ex = ufoid();
        let tok_id = *tok_ex;
        let pre_ex = ufoid();
        let pat_h: Inline<Handle<UTF8String>> = repo.put(r"[\s\S]".to_owned()).unwrap();
        facts += entity! { &pre_ex @ crate::tokenizer::attrs::pattern: pat_h };
        facts += entity! { &tok_ex @
            metadata::tag: crate::tokenizer::ty::TIKTOKEN,
            crate::tokenizer::attrs::pre_tokenizer: *pre_ex,
        };
        let mut special_ids = Vec::with_capacity(1000);
        for i in 0..1000u64 {
            let text = marker_by_id
                .get(&i)
                .map(|s| (*s).to_owned())
                .unwrap_or_else(|| format!("<|sp_{i}|>"));
            let h: Inline<Handle<UTF8String>> = repo.put(text).unwrap();
            let e = ufoid();
            special_ids.push(*e);
            facts += entity! { &e @
                crate::tokenizer::attrs::piece: h,
                crate::tokenizer::attrs::token_id: i,
                crate::tokenizer::attrs::index: i,
            };
        }
        facts += entity! { ExclusiveId::force_ref(&tok_id) @
            crate::tokenizer::attrs::added*: special_ids.iter(),
        };
        let mut rank_ids = Vec::with_capacity(VOCAB - 1000);
        for i in 1000..VOCAB {
            let bytes = if i < 1256 {
                vec![(i - 1000) as u8]
            } else {
                format!("t{i}").into_bytes()
            };
            let h: Inline<Handle<RawBytes>> = repo.put::<RawBytes, _>(bytes).unwrap();
            let e = ufoid();
            rank_ids.push(*e);
            facts += entity! { &e @
                crate::tokenizer::attrs::piece_bytes: h,
                crate::tokenizer::attrs::token_id: i as u64,
            };
        }
        facts += entity! { ExclusiveId::force_ref(&tok_id) @
            crate::tokenizer::attrs::vocab*: rank_ids.iter(),
        };

        let dummy_raw = [0x42u8; 32];
        let mut member_ids = Vec::with_capacity(60_861);
        layout(|name, elem, dims| {
            let name_h: Inline<Handle<UTF8String>> = repo.put(name.to_owned()).unwrap();
            let m_ex = ufoid();
            let w_ex = ufoid();
            member_ids.push(*m_ex);
            facts += entity! { &m_ex @
                attrs::safetensor_path: name_h,
                attrs::weight: *w_ex,
            };
            macro_rules! add_leaf {
                ($el:ty, $rk:literal) => {{
                    let h: Inline<Handle<Tensor<$el, $rk>>> = Inline::new(dummy_raw);
                    facts += entity! { &w_ex @ leaf::<$el, $rk>(): h };
                }};
            }
            match (elem, dims.len()) {
                (Elem::F32, 1) => add_leaf!(F32, 1),
                (Elem::F32, 2) => add_leaf!(F32, 2),
                (Elem::Bf16, 1) => add_leaf!(BF16, 1),
                (Elem::Bf16, 2) => add_leaf!(BF16, 2),
                (Elem::Bf16, 4) => add_leaf!(BF16, 4),
                (Elem::U8, 2) => add_leaf!(U8, 2),
                other => anyhow::bail!("unexpected nano test leaf {other:?}"),
            }
            Ok(())
        })
        .unwrap();
        facts += entity! { &root_ex @
            crate::tokenizer::attrs::tokenizer: tok_id,
            attrs::config: cfg_id,
            attrs::member*: member_ids.iter(),
        };

        let mut noise = TribleSet::new();
        for i in 0..500u64 {
            let e = ufoid();
            let txt: Inline<Handle<UTF8String>> =
                repo.put(format!("unrelated-workspace-note-{i}")).unwrap();
            noise += entity! { &e @ attrs::safetensor_path: txt };
        }

        let col = repo
            .collection(
                "nano-from-graph-fixture",
                CollectionPolicy::new(AdmissionPolicy::Open, AdmissionPolicy::Open),
            )
            .unwrap();
        let support: Support = col.cover([]);
        let store = SnapshotSource::snapshot(&mut repo).unwrap();
        let mut combined = facts.clone();
        combined += noise.clone();
        let succinct: SuccinctArchive<OrderedUniverse> = (&combined).into();
        let shard_model: SuccinctArchive<OrderedUniverse> = (&facts).into();
        let shard_noise: SuccinctArchive<OrderedUniverse> = (&noise).into();
        let union = UnionArchive::new(vec![shard_model, shard_noise]);

        let snap = ModelSnapshot::new(combined, support, store.clone());
        let nano_snap = Nano::from_snapshot(&snap, root).expect("from_snapshot");
        let (nano_succ, t_succ) =
            Nano::from_graph_timed(&succinct, &store, root).expect("from_graph SuccinctArchive");
        let (nano_union, t_union) =
            Nano::from_graph_timed(&union, &store, root).expect("from_graph UnionArchive");
        assert_eq!(nano_succ.tensor_count(), 60_861);
        assert_eq!(nano_succ.tensor_count(), nano_snap.tensor_count());
        assert_eq!(nano_union.tensor_count(), nano_snap.tensor_count());
        assert_eq!(nano_succ.content_digest, nano_snap.content_digest);
        assert_eq!(nano_union.content_digest, nano_snap.content_digest);

        let tok_succ =
            load_tokenizer_from_graph(&succinct, &store, root).expect("tok SuccinctArchive");
        let codec_union = crate::models::nano::chat::ChatCodec::from_graph(&union, &store, root)
            .expect("codec UnionArchive");
        assert_eq!(tok_succ.n_vocab(), VOCAB);
        let _ = codec_union;
        eprintln!(
            "nano_from_graph_timed: succinct={t_succ:?} union={t_union:?}"
        );
    }
}
