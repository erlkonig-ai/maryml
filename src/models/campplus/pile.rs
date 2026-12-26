//! Import once into a models collection. Runtime needs only typed tensor leaves.
use super::CampPlus;
use anyhow::{Context, Result, ensure};
use burn::prelude::Backend;
use triblespace::prelude::*;

impl<B: Backend> CampPlus<B> {
    /// Open a standalone single-model pile read-only. BF16 is storage only.
    pub fn from_pile(device: &B::Device, path: &std::path::Path) -> Result<Self> {
        let source = crate::persist::read_model_pile_read_only(path)?;
        let root = crate::selection::select_model_root(
            &source.facts,
            &source.store,
            crate::selection::ModelSelector::Only,
        )?;
        Self::from_graph(device, &source.facts, &source.store, root)
    }

    /// Load one explicit root from the caller's existing snapshot.
    pub fn from_graph(
        device: &B::Device,
        facts: &TribleSet,
        blobs: &impl BlobStoreGet,
        root: Id,
    ) -> Result<Self> {
        let mut leaves = crate::selection::index_keymap_for_root(facts, blobs, root)?;
        Self::load(device, |name, dims| {
            let leaf = leaves
                .remove(name)
                .with_context(|| format!("missing CAM++ tensor {name}"))?;
            ensure!(
                matches!(
                    leaf.elem(),
                    crate::leaf::Elem::F32 | crate::leaf::Elem::Bf16
                ) && leaf.shape() == dims,
                "unexpected CAM++ tensor {name}: {:?} {:?}, expected F32/BF16 {dims:?}",
                leaf.elem(),
                leaf.dims()
            );
            Ok(leaf.to_f32())
        })
    }
}

/// Decode a FunASR checkpoint once. Publish the returned fragment with
/// model_collection::publish_model_fragment. BF16 explicitly rounds F32 weights.
#[cfg(feature = "import")]
pub fn import_checkpoint(
    path: &std::path::Path,
    blobs: &mut impl BlobStorePut,
    dtype: crate::ingest::LeafDtype,
) -> Result<Fragment> {
    let tensors = crate::formats::pickle::extract_tensors(path)?;
    ensure!(
        tensors.len() == 815,
        "expected 815 CAM++ float tensors, found {}",
        tensors.len()
    );
    store(tensors, blobs, dtype)
}

#[cfg(feature = "import")]
fn store(
    tensors: Vec<(String, Vec<f32>, Vec<usize>)>,
    blobs: &mut impl BlobStorePut,
    dtype: crate::ingest::LeafDtype,
) -> Result<Fragment> {
    use crate::{format::attrs, ingest::LeafDtype};
    use blobencodings::UTF8String;
    let label = match dtype {
        LeafDtype::F32 => "F32",
        LeafDtype::Bf16 => "BF16",
        _ => anyhow::bail!("CAM++ storage requires F32 or BF16"),
    };
    let mut members = Vec::new();
    let mut facts = Fragment::empty();
    let mut names = std::collections::BTreeSet::new();
    for (name, data, shape) in tensors {
        ensure!(names.insert(name.clone()), "duplicate tensor {name}");
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "nonfinite tensor {name}"
        );
        let dims: Vec<_> = shape.iter().map(|&x| x as u64).collect();
        let (elem, bytes) = if dtype == LeafDtype::Bf16 {
            let rounded: Vec<_> = data.into_iter().map(half::bf16::from_f32).collect();
            ensure!(
                rounded.iter().all(|v| v.is_finite()),
                "BF16 overflow in {name}"
            );
            (
                crate::leaf::Elem::Bf16,
                anybytes::Bytes::from_source(rounded),
            )
        } else {
            (crate::leaf::Elem::F32, anybytes::Bytes::from_source(data))
        };
        let leaf = crate::leaf::put_leaf(blobs, elem, &dims, bytes, &name)?;
        let weight = leaf.root().context("missing leaf")?;
        facts += leaf;
        let kind = match dims.len() {
            1 => "vector",
            2 => "matrix",
            3 => "conv",
            _ => "tensor",
        };
        let kind = blobs.put::<UTF8String, _>(kind.to_owned())?;
        let path = blobs.put::<UTF8String, _>(name)?;
        let member =
            entity! {_ @ attrs::kind:kind,attrs::safetensor_path:path,attrs::weight:weight};
        members.push(member.root().context("missing module")?);
        facts += member;
    }
    crate::ingest::build_model_root(
        blobs,
        "funasr/campplus",
        label,
        members,
        facts,
        &["campplus_cn_common.bin".into()],
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

#[cfg(all(test, feature = "import"))]
#[test]
fn typed_storage_round_trip() -> Result<()> {
    use crate::ingest::LeafDtype;
    use triblespace::core::blob::MemoryBlobStore;
    let mut blobs = MemoryBlobStore::new();
    let tensor = ("head.conv1.weight".to_owned(), vec![1.001, 2.0], vec![1, 2]);
    for dtype in [LeafDtype::F32, LeafDtype::Bf16] {
        let frag = store(vec![tensor.clone()], &mut blobs, dtype)?;
        let root = frag.root().unwrap();
        let facts = frag.into_facts();
        let reader = SnapshotSource::snapshot(&mut blobs).unwrap();
        let leaves = crate::selection::index_keymap_for_root(&facts, &reader, root)?;
        let leaf = &leaves[&tensor.0];
        assert_eq!(leaf.shape(), tensor.2);
        assert_eq!(
            leaf.to_f32(),
            if dtype == LeafDtype::F32 {
                tensor.1.clone()
            } else {
                vec![1., 2.]
            }
        );
        assert!(
            CampPlus::<burn_ndarray::NdArray<f32>>::from_graph(
                &Default::default(),
                &facts,
                &reader,
                root
            )
            .is_err()
        );
    }
    assert!(store(vec![tensor.clone(), tensor], &mut blobs, LeafDtype::F32).is_err());
    Ok(())
}
