//! Import the pinned four shards without decoding or transposing their payloads.
use super::*;
use crate::ingest::{self, native::*};
use crate::models::voxtral::tokenizer::TekkenSource;
use sha2::{Digest, Sha256};
use std::path::Path;
use triblespace::core::repo::pile::Pile;
use triblespace::prelude::*;

const MODEL: &str = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
const SHARDS: [(&str, &str); 4] = [
    (
        "consolidated-00001-of-00004.safetensors",
        "f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e",
    ),
    (
        "consolidated-00002-of-00004.safetensors",
        "6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e",
    ),
    (
        "consolidated-00003-of-00004.safetensors",
        "c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5",
    ),
    (
        "consolidated-00004-of-00004.safetensors",
        "259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54",
    ),
];

fn verify(name: &str, data: &[u8], hash: &str) -> Result<()> {
    ensure!(
        format!("{:x}", Sha256::digest(data)) == hash,
        "wrong SHA256 for {name}"
    );
    Ok(())
}

/// Check the entire name, shard, dtype and geometry mapping before reading weights.
pub fn inspect(dir: &Path) -> Result<serde_json::Value> {
    let bytes = std::fs::read(dir.join("params.json"))?;
    verify(
        "params.json",
        &bytes,
        "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297",
    )?;
    let params = serde_json::from_slice(&bytes)?;
    check_config(&params)?;
    let index = std::fs::read(dir.join("consolidated.safetensors.index.json"))?;
    verify(
        "index",
        &index,
        "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c",
    )?;
    let index: serde_json::Value = serde_json::from_slice(&index)?;
    let map = index["weight_map"]
        .as_object()
        .context("missing weight_map")?;
    ensure!(
        map.len() == 60861 && index["metadata"]["total_size"] == 63283851710u64,
        "wrong inventory"
    );
    let mut headers = HashMap::new();
    for (name, _) in SHARDS {
        for (k, v) in crate::models::inkling2_loop::checkpoint::read_header(&dir.join(name))
            .map_err(anyhow::Error::msg)?
        {
            ensure!(
                map.get(&k).and_then(|v| v.as_str()) == Some(name),
                "wrong shard for {k}"
            );
            ensure!(headers.insert(k, v).is_none(), "duplicate tensor");
        }
    }
    layout(|n, t, s| {
        let entry = headers.remove(n).with_context(|| format!("missing {n}"))?;
        let dtype = match t {
            Elem::Bf16 => "BF16",
            Elem::F32 => "F32",
            Elem::U8 => "U8",
            _ => unreachable!(),
        };
        ensure!(
            entry.shape == s && entry.dtype == dtype,
            "{n}: expected {dtype}{s:?}, found {entry:?}"
        );
        Ok(())
    })?;
    ensure!(headers.is_empty(), "unmapped tensors");
    Ok(params)
}

/// Build the unpublished root. Source files must stay immutable during import.
pub fn ingest_checkpoint(pile: &mut Pile, dir: &Path) -> Result<Fragment> {
    let params = inspect(dir)?;
    let bytes = std::fs::read(dir.join("tekken.json"))?;
    verify(
        "tekken",
        &bytes,
        "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c",
    )?;
    let source = TekkenSource::parse(&bytes)?;
    ensure!(
        source.piece_ids() == (1000..VOCAB as u32),
        "wrong Tekken vocabulary"
    );
    let mut files = Vec::new();
    for (name, hash) in SHARDS {
        let file = open_safetensors(dir, name)?;
        verify(name, &file.bytes, hash)?;
        files.push(file);
    }
    let mut facts = source.to_fragment(MODEL, pile)?;
    let tokenizer = facts.root().context("tokenizer root")?;
    let config = crate::jsonfacts::save_json(&params, pile, &mut facts)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut members = Vec::new();
    for file in files {
        let (ids, fragment, _) = ingest_file(pile, &file)?;
        members.extend(ids);
        facts += fragment;
    }
    ensure!(members.len() == 60861, "incomplete checkpoint");
    ingest::build_model_root_with(
        pile,
        &format!("{MODEL}@{REVISION}"),
        crate::persist::QUANTIZATION_NATIVE,
        members,
        facts,
        &SHARDS.map(|(n, _)| n.to_owned()),
        ingest::RootParts {
            tokenizer: Some(tokenizer),
            config: Some(config),
            chat_template: None,
        },
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}
