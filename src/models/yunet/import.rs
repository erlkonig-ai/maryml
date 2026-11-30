//! Import only the pinned YuNet export into Mary's existing typed model graph.
//! Protobuf is a container reader, never an inference engine. The digest binds
//! this fixed architecture to exactly the graph whose initializers we consume.
use anyhow::{Context, ensure};
use prost::Message;
use sha2::{Digest, Sha256};
use triblespace::prelude::*;
pub const SHA256: &str = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0";
#[derive(Clone, PartialEq, Message)]
struct Model {
    #[prost(message, optional, tag = "7")]
    graph: Option<Graph>,
}
#[derive(Clone, PartialEq, Message)]
struct Graph {
    #[prost(message, repeated, tag = "5")]
    tensors: Vec<Weight>,
}
#[derive(Clone, PartialEq, Message)]
struct Weight {
    #[prost(int64, repeated, tag = "1")]
    dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    dtype: i32,
    #[prost(float, repeated, tag = "4")]
    floats: Vec<f32>,
    #[prost(string, tag = "8")]
    name: String,
    #[prost(bytes = "vec", tag = "9")]
    raw: Vec<u8>,
}
/// Writes blobs and returns an unpublished rooted Fragment. The caller owns
/// collection admission, the commit, and the pile durability boundary.
pub fn ingest(bytes: &[u8], pile: &mut Pile) -> anyhow::Result<Fragment> {
    ensure!(
        format!("{:x}", Sha256::digest(bytes)) == SHA256,
        "not the pinned face_detection_yunet_2026may.onnx; check its graph before porting another export"
    );
    let graph = Model::decode(bytes)?.graph.context("ONNX has no graph")?;
    let mut tensors = Vec::new();
    for name in super::network::CONVS
        .iter()
        .flat_map(|(w, b, _, _, _)| [*w, *b])
    {
        let t = graph
            .tensors
            .iter()
            .find(|t| t.name == name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(t.dtype == 1, "{name} is not F32");
        let shape: Vec<usize> = t
            .dims
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<Result<_, _>>()?;
        let data = if t.raw.is_empty() {
            t.floats.clone()
        } else {
            ensure!(t.raw.len() % 4 == 0, "unaligned F32 {name}");
            t.raw
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect()
        };
        ensure!(
            shape.iter().product::<usize>() == data.len(),
            "shape mismatch {name}"
        );
        tensors.push((name.to_string(), data, shape));
    }
    let (members, facts) =
        crate::ingest::ingest_tensors(tensors.into_iter(), pile, crate::ingest::LeafDtype::F32)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    crate::ingest::build_model_root(
        pile,
        super::SOURCE,
        "native",
        members,
        facts,
        &[format!("face_detection_yunet_2026may.onnx sha256:{SHA256}")],
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}
