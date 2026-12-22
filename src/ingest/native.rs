//! Lossless safetensors to native typed members, shared across importers.
use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors};
use std::path::Path;
use triblespace::core::repo::pile::Pile;
use triblespace::prelude::*;

fn mapped(path: &Path) -> Result<anybytes::Bytes> {
    let file = std::fs::File::open(path).with_context(|| format!("open {path:?}"))?;
    // SAFETY: the caller keeps the checkpoint files immutable during import.
    // The digest is taken over this same mapping, so a changed file shows up
    // as a digest mismatch rather than as silently different leaves.
    let mmap = unsafe { memmap2::Mmap::map(&file) }.with_context(|| format!("map {path:?}"))?;
    Ok(anybytes::Bytes::from_source(mmap))
}

/// Map a safetensors dtype to the leaf element that stores it unchanged.
pub fn elem_of(dtype: Dtype) -> Option<crate::leaf::Elem> {
    use crate::leaf::Elem;
    match dtype {
        Dtype::BF16 => Some(Elem::Bf16),
        Dtype::F32 => Some(Elem::F32),
        Dtype::U8 => Some(Elem::U8),
        Dtype::F8_E4M3 => Some(Elem::E4m3),
        _ => None,
    }
}

/// One safetensors file: its header bytes, and checks that its tensors tile
/// it exactly, so the leaves plus the header are the whole file.
pub(crate) struct SourceFile {
    pub(crate) name: &'static str,
    pub(crate) bytes: anybytes::Bytes,
    pub(crate) header: String,
    pub(crate) tensors: usize,
}

pub(crate) fn open_safetensors(directory: &Path, name: &'static str) -> Result<SourceFile> {
    let bytes = mapped(&directory.join(name))?;
    ensure!(bytes.len() >= 8, "{name}: shorter than a safetensors length prefix");
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header_end = 8usize.checked_add(n).context("header length overflow")?;
    ensure!(header_end <= bytes.len(), "{name}: header runs past the file");
    let header = std::str::from_utf8(&bytes[8..header_end])
        .with_context(|| format!("{name}: header is not UTF-8"))?
        .to_owned();
    let tensors = SafeTensors::deserialize(&bytes)?;
    let mut ranges: Vec<(usize, usize, String)> = Vec::new();
    for (key, view) in tensors.tensors() {
        ensure!(
            elem_of(view.dtype()).is_some(),
            "{name}:{key}: dtype {:?} has no leaf element; refusing rather than dropping it",
            view.dtype()
        );
        let start = view.data().as_ptr() as usize - bytes.as_ptr() as usize;
        ranges.push((start, start + view.data().len(), key));
    }
    ranges.sort();
    let mut at = header_end;
    for (start, end, key) in &ranges {
        ensure!(
            *start == at,
            "{name}:{key}: data starts at {start}, the previous range ended at {at}; \
             the leaves would not cover the file"
        );
        at = *end;
    }
    ensure!(
        at == bytes.len(),
        "{name}: tensors end at {at} of {} bytes",
        bytes.len()
    );
    Ok(SourceFile {
        name,
        bytes,
        header,
        tensors: ranges.len(),
    })
}

/// Store every tensor of `file` as a member module with its leaf.
pub(crate) fn ingest_file(pile: &mut Pile, file: &SourceFile) -> Result<(Vec<Id>, Fragment, u64)> {
    let tensors = SafeTensors::deserialize(&file.bytes)?;
    let mut names = tensors.names();
    names.sort();
    let kind = pile.put::<blobencodings::UTF8String, _>("tensor".to_owned())?;
    let (mut members, mut facts, mut parameters) = (Vec::new(), Fragment::empty(), 0u64);
    for name in names {
        let tensor = tensors.tensor(name)?;
        let elem = elem_of(tensor.dtype()).expect("checked by open_safetensors");
        let start = tensor.data().as_ptr() as usize - file.bytes.as_ptr() as usize;
        let payload = file.bytes.slice(start..start + tensor.data().len());
        let shape: Vec<u64> = tensor.shape().iter().map(|&x| x as u64).collect();
        parameters += shape.iter().product::<u64>();
        let what = format!("{}:{name}", file.name);
        let leaf = crate::leaf::put_leaf(pile, elem, &shape, payload, &what)?;
        let weight = leaf.root().context("leaf root absent")?;
        facts += leaf;
        let path = pile.put::<blobencodings::UTF8String, _>(name.to_owned())?;
        let member = entity! { _ @ crate::format::attrs::safetensor_path: path,
            crate::format::attrs::kind: kind, crate::format::attrs::weight: weight };
        members.push(member.root().context("member root absent")?);
        facts += member;
    }
    Ok((members, facts, parameters))
}
