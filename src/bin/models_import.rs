//! Import into an explicit existing model collection: Flint GGUF -> native typed
//! leaves on the host, Nemotron-H vision/projector companion from a local HF
//! checkpoint directory, or Breeze/Voxtral/WeMM native piles -> device-gated NVFP4.
//!
//! Flint's source is GGUF and Nemotron vision's source is a local checkpoint
//! directory; neither is opened as a pile. Other sources are existing native
//! model piles, opened read-only. The destination is a pile holding the target
//! collection's descriptor (`trible pile collection init <PILE> models ...`),
//! named by its exact handle. The signer must be admitted by that descriptor's
//! WRITE policy, which is checked before anything is written.
//!
//! For Breeze/Voxtral the `nvfp4` root holds: every linear projection the runtime used to
//! quantize at load, stored as a `Tensor<NVFP4, 2>` leaf packed on the host by
//! `nvfp4::pack_nearest` and gated byte for byte against the device quantizer
//! on the same 16-bit values (Breeze: `Generator::export_projections`,
//! Voxtral: `fast::export_nvfp4_projections`, which stores the fused, folded
//! QKV and gate/up the folded lane multiplies). Every other tensor is copied
//! unchanged at its source precision. Configs, tokenizer and documents travel
//! with it, labelled as before.
//!
//!   models_import breeze --source <model.pile> --source-root HEX \
//!     --pile <dest.pile> --key <signing.key> --collection blake3:HEX
//!   models_import voxtral --source <voxtral.pile> --source-root HEX \
//!     --tekken <tekken.json> --pile <dest.pile> --key <signing.key> --collection blake3:HEX
//!   models_import wemm --source <self.pile> --source-root HEX --assets <dir> \
//!     --pile <dest.pile> --key <signing.key> --collection blake3:HEX
//!   models_import flint --source <flint.gguf> \
//!     --pile <existing.pile> --key <signing.key> --collection blake3:HEX
//!   models_import nemotron-vision --source <checkpoint-dir> --text-root HEX \
//!     --pile <existing.pile> --key <signing.key> --collection blake3:HEX
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use mary::model_collection::{self, ModelCollection};
use std::path::{Path, PathBuf};
use std::time::Instant;
use triblespace::core::collection::CollectionHandle;
use triblespace::core::repo::pile::Pile;
use triblespace::core::signing_key_file;
use triblespace::prelude::*;

#[cfg(feature = "import")]
fn parse_id(raw: &str) -> std::result::Result<Id, String> {
    Id::from_hex(raw).ok_or_else(|| format!("must be a non-nil 32-hex id, got {raw:?}"))
}

#[derive(Parser)]
#[command(
    about = "Import a model checkpoint or repack an enabled native model into an explicit existing collection"
)]
struct Args {
    #[command(subcommand)]
    model: Model,
    /// Flint GGUF, local HF checkpoint directory (Nemotron vision), or an existing native model pile; read only.
    #[arg(long, global = true)]
    source: Option<PathBuf>,
    /// The source model root (32 hex): Breeze's native root, Voxtral's f16 root, or WeMM's native root.
    #[arg(long, global = true)]
    source_root: Option<String>,
    /// Destination pile holding the target collection's descriptor.
    #[arg(long, global = true)]
    pile: Option<PathBuf>,
    /// Existing signing key the target collection's WRITE policy admits.
    #[arg(long, global = true)]
    key: Option<PathBuf>,
    /// Exact target collection descriptor handle (`blake3:HEX`).
    #[arg(long, global = true)]
    collection: Option<String>,
}

#[derive(Subcommand)]
enum Model {
    #[cfg(feature = "tokenizer")]
    Flint,
    /// Nemotron-H vision encoder and projector companion from a local HF
    /// checkpoint directory, paired with an existing Nemotron text root.
    #[cfg(feature = "import")]
    NemotronVision {
        /// Exact 32-hex ID of the Nemotron text checkpoint root to pair with.
        #[arg(long, value_parser = parse_id)]
        text_root: Id,
        /// Optional override for the recorded `attrs::source` string.
        #[arg(long)]
        source_name: Option<String>,
        /// Skip verifying that `--text-root` exists with a `nemotron-h-config`
        /// member in the destination collection (for staging before merge).
        #[arg(long)]
        allow_missing_text_root: bool,
    },
    #[cfg(feature = "breeze-cuda")]
    Breeze,
    #[cfg(feature = "voxtral-cuda")]
    Voxtral {
        /// The checkpoint's tekken.json, gated piece for piece against the
        /// tokenizer the source pile already holds.
        #[arg(long)]
        tekken: PathBuf,
    },
    /// WeMM-Embedding-9B: the 248 decoder projections as NVFP4 leaves, and
    /// with `--vision-nvfp4` the 83 vision linears too.
    #[cfg(feature = "wemm-input")]
    Wemm {
        /// The checkpoint's assets directory. Only its tokenizer.json is
        /// read, and refused unless it is the source root's own tokenizer;
        /// the configuration and chat template come from the source root.
        #[arg(long)]
        assets: PathBuf,
        /// Also store the vision tower's 83 NVFP4-capable linears
        /// (`gdn_mixer::is_vision_nvfp4_linear`) as NVFP4 leaves: another
        /// root, for a kernel profile that runs them so. Without it the root
        /// is the decoder-only one, exactly as before.
        #[arg(long)]
        vision_nvfp4: bool,
    },
}

impl Args {
    fn check_source_kind(&self) -> Result<()> {
        match &self.model {
            #[cfg(feature = "tokenizer")]
            Model::Flint => ensure!(
                self.source_root.is_none(),
                "Flint --source is GGUF; --source-root is not used"
            ),
            #[cfg(feature = "import")]
            Model::NemotronVision { .. } => ensure!(
                self.source_root.is_none(),
                "Nemotron vision --source is a checkpoint directory; --source-root is not used (use --text-root)"
            ),
            #[cfg(feature = "breeze-cuda")]
            Model::Breeze => ensure!(self.source_root.is_some(), "--source-root is required"),
            #[cfg(feature = "voxtral-cuda")]
            Model::Voxtral { .. } => {
                ensure!(self.source_root.is_some(), "--source-root is required")
            }
            #[cfg(feature = "wemm-input")]
            Model::Wemm { .. } => ensure!(self.source_root.is_some(), "--source-root is required"),
        }
        Ok(())
    }
}

// Existing native-source repacking is absent from the host-only Flint build.
#[cfg(any(
    feature = "breeze-cuda",
    feature = "voxtral-cuda",
    feature = "wemm-input"
))]
mod native {
    use super::*;
    use mary::{format::attrs, leaf::Leaf, nvfp4::StoredProjection};
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use triblespace::core::{metadata, repo::pile::PileSnapshot};

    /// The source pile's one observation and the explicit root being converted.
    pub(super) struct Source {
        facts: TribleSet,
        store: PileSnapshot,
        root: Id,
        models: model_collection::ModelPileSnapshot,
    }

    pub(super) fn open_source(path: &Path, root: &str) -> Result<Source> {
        let root = Id::from_hex(root).context("--source-root must be a 32-hex id")?;
        let store = mary::persist::read_model_pile_snapshot_read_only(path)?;
        let models = model_collection::snapshot_model_collection_in(&store)
            .context("discover the source pile's model collection")?;
        ensure!(
            exists!(pattern!(models.facts(), [{ root @ attrs::member: _?member }])),
            "source root {root} has no members in {path:?}"
        );
        Ok(Source {
            facts: models.facts().clone(),
            store: models.store().clone(),
            root,
            models,
        })
    }

    /// `name -> leaf` for the tensor members of `root`. A member that is not a
    /// tensor (Breeze's main root lists its codec root as a member) is not one of
    /// its tensors and is left alone.
    pub(super) fn tensors(
        facts: &TribleSet,
        store: &impl BlobStoreGet,
        root: Id,
    ) -> Result<HashMap<String, Leaf>> {
        let mut map = HashMap::new();
        for (path, weight) in find!(
            (path: Inline<inlineencodings::Handle<blobencodings::UTF8String>>, weight: Id),
            pattern!(facts, [
                { root @ attrs::member: _?member },
                { _?member @ attrs::safetensor_path: ?path, attrs::weight: ?weight },
            ])
        ) {
            let name: anybytes::View<str> = store
                .get(path)
                .map_err(|e| anyhow::anyhow!("tensor name: {e}"))?;
            let leaf = mary::leaf::resolve(facts, store, weight)?
                .with_context(|| format!("{}: no readable leaf", &*name))?;
            ensure!(
                map.insert(name.to_string(), leaf).is_none(),
                "{} named twice under {root}",
                &*name
            );
        }
        ensure!(!map.is_empty(), "root {root} has no tensor members");
        Ok(map)
    }

    fn text(
        pile: &mut Pile,
        value: &str,
    ) -> Result<Inline<inlineencodings::Handle<blobencodings::UTF8String>>> {
        pile.put::<blobencodings::UTF8String, _>(value.to_owned())
            .map_err(|e| anyhow::anyhow!("store text: {e}"))
    }

    /// Copy `index` into `pile` as model members, replacing the leaves named in
    /// `stored` by their NVFP4 payloads and leaving out `dropped`. Returns the
    /// members, their facts, and the bytes written for dense and packed leaves.
    fn members(
        pile: &mut Pile,
        index: &HashMap<String, Leaf>,
        stored: &BTreeMap<String, StoredProjection>,
        dropped: &BTreeSet<String>,
    ) -> Result<(Vec<Id>, Fragment, u64, u64)> {
        let mut names: Vec<&String> = index.keys().chain(stored.keys()).collect();
        names.sort();
        names.dedup();
        let kind = text(pile, "tensor")?;
        let (mut members, mut facts, mut dense, mut packed) =
            (Vec::new(), Fragment::empty(), 0u64, 0u64);
        for name in names {
            let leaf = if let Some(projection) = stored.get(name) {
                packed += projection.payload.len() as u64;
                mary::leaf::put_leaf(
                    pile,
                    mary::leaf::Elem::Nvfp4,
                    &projection.shape,
                    anybytes::Bytes::from_source(projection.payload.clone()),
                    name,
                )?
            } else if dropped.contains(name) {
                continue;
            } else {
                let leaf = &index[name];
                dense += leaf.payload().len() as u64;
                mary::leaf::put_leaf(pile, leaf.elem(), leaf.dims(), leaf.payload().clone(), name)?
            };
            let weight = leaf.root().context("leaf root")?;
            facts += leaf;
            let path = text(pile, name)?;
            let member = entity! { _ @ attrs::safetensor_path: path, attrs::kind: kind, attrs::weight: weight };
            members.push(member.root().context("member root")?);
            facts += member;
        }
        Ok((members, facts, dense, packed))
    }

    /// The source root's provenance names (`model_name`), carried over.
    fn provenance(source: &Source) -> Result<Vec<String>> {
        let mut names = Vec::new();
        for (handle,) in find!(
            (handle: Inline<inlineencodings::Handle<blobencodings::UTF8String>>),
            pattern!(&source.facts, [{ source.root @ attrs::model_name: ?handle }])
        ) {
            let name: anybytes::View<str> = source
                .store
                .get(handle)
                .map_err(|e| anyhow::anyhow!("source provenance name: {e}"))?;
            names.push(name.to_string());
        }
        names.sort();
        Ok(names)
    }

    /// Name `asset` under `model_root` in `fragment`.
    fn label(
        pile: &mut Pile,
        fragment: &mut Fragment,
        asset: Id,
        name: &str,
        model_root: Id,
    ) -> Result<()> {
        let name = text(pile, name)?;
        *fragment += entity! { ExclusiveId::force_ref(&asset) @ metadata::name: name, attrs::model_root: model_root };
        Ok(())
    }

    fn derivation(
        pile: &mut Pile,
        fragment: &mut Fragment,
        model_root: Id,
        source: &Source,
        source_path: &Path,
        projections: usize,
        packed: u64,
    ) -> Result<()> {
        let value = serde_json::json!({
            "derivation": "nvfp4 storage of the projections the runtime quantized at load",
            "source_pile": source_path.file_name().map(|n| n.to_string_lossy().into_owned()),
            "source_root": format!("{:X}", source.root),
            "projections": projections,
            "packed_bytes": packed,
            "packer": "mary nvfp4::pack_nearest, gated byte for byte against nn::nvfp4_gemv::Nvfp4::quantize on the same 16-bit values",
            "other_tensors": "copied unchanged at source precision",
        });
        let root = mary::jsonfacts::save_json(&value, pile, fragment)
            .map_err(|e| anyhow::anyhow!("derivation facts: {e}"))?;
        label(pile, fragment, root, "nvfp4-derivation", model_root)
    }

    #[cfg(feature = "breeze-cuda")]
    pub(super) fn breeze(
        args: &Args,
        source: &Source,
        source_path: &Path,
        pile: &mut Pile,
    ) -> Result<(Id, Fragment, serde_json::Value)> {
        use mary::models::breeze::{
            REVISION, SOURCE,
            generator::Generator,
            load::{Artifacts, Assets},
        };
        let ids = Artifacts::from_root(&source.facts, source.root)?;
        let assets = Assets::from_frozen(&source.facts, &source.store, ids)?;
        let started = Instant::now();
        let exported = Generator::export_projections(
            &source.facts,
            &source.store,
            source.root,
            assets.config,
            &cubecl::cuda::CudaDevice { index: 0 },
        )?;
        let export_seconds = started.elapsed().as_secs_f64();
        eprintln!(
            "[breeze] {} projections packed and gated in {export_seconds:.1}s",
            exported.len()
        );
        let stored: BTreeMap<String, StoredProjection> =
            exported.into_iter().map(|p| (p.name.clone(), p)).collect();

        // The external codec: copied unchanged as its own native root.
        let codec_index = tensors(&source.facts, &source.store, ids.external_codec_root)?;
        let (codec_members, codec_facts, codec_bytes, _) =
            members(pile, &codec_index, &BTreeMap::new(), &BTreeSet::new())?;
        let codec = mary::ingest::build_model_root(
            pile,
            &format!("{SOURCE}@{REVISION}/audio_tokenizer"),
            mary::persist::QUANTIZATION_NATIVE,
            codec_members,
            codec_facts,
            &["audio_tokenizer/model.safetensors".to_owned()],
        )
        .map_err(|e| anyhow::anyhow!("codec root: {e}"))?;
        let codec_root = codec.root().context("codec root")?;

        let index = tensors(&source.facts, &source.store, source.root)?;
        for name in stored.keys() {
            ensure!(
                index.contains_key(name),
                "exported {name} is not a source tensor"
            );
        }
        let (mut main_members, mut facts, dense, packed) =
            members(pile, &index, &stored, &BTreeSet::new())?;
        // The source root also lists the codec root as a member; it is rebuilt
        // above, not copied as a tensor.
        main_members.push(codec_root);
        facts += codec;
        let mut fragment = mary::ingest::build_model_root(
            pile,
            &format!("{SOURCE}@{REVISION}"),
            mary::persist::QUANTIZATION_NVFP4,
            main_members,
            facts,
            &provenance(source)?,
        )
        .map_err(|e| anyhow::anyhow!("model root: {e}"))?;
        let model_root = fragment.root().context("model root")?;

        for (asset, name) in [
            (ids.config_root, "config.json"),
            (
                ids.external_codec_config_root,
                "audio_tokenizer/config.json",
            ),
        ] {
            let value = mary::jsonfacts::load_json(&source.facts, &source.store, asset)
                .map_err(|e| anyhow::anyhow!("source {name}: {e}"))?;
            let root = mary::jsonfacts::save_json(&value, pile, &mut fragment)
                .map_err(|e| anyhow::anyhow!("{name} facts: {e}"))?;
            label(pile, &mut fragment, root, name, model_root)?;
        }
        // The native import's provenance manifest, a JSON document, carried over.
        let wanted: Blob<blobencodings::UTF8String> = "native-source-manifest".to_owned().to_blob();
        let wanted = wanted.get_handle();
        let manifests: BTreeSet<Id> = find!(
            (asset: Id),
            pattern!(&source.facts, [{ ?asset @
                attrs::model_root: source.root,
                metadata::name: wanted,
                metadata::tag: mary::jsonfacts::ty::JSON_OBJECT,
            }])
        )
        .map(|(asset,)| asset)
        .collect();
        for manifest in manifests {
            let value = mary::jsonfacts::load_json(&source.facts, &source.store, manifest)
                .map_err(|e| anyhow::anyhow!("source manifest: {e}"))?;
            let root = mary::jsonfacts::save_json(&value, pile, &mut fragment)
                .map_err(|e| anyhow::anyhow!("manifest facts: {e}"))?;
            label(
                pile,
                &mut fragment,
                root,
                "native-source-manifest",
                model_root,
            )?;
        }
        label(
            pile,
            &mut fragment,
            codec_root,
            "audio_tokenizer",
            model_root,
        )?;

        // Every text document under the source root, by its name.
        let mut documents = 0usize;
        for (asset, name, handle) in find!(
            (asset: Id, name: Inline<inlineencodings::Handle<blobencodings::UTF8String>>, handle: Inline<inlineencodings::Handle<blobencodings::UTF8String>>),
            pattern!(&source.facts, [{ ?asset @ attrs::model_root: source.root, metadata::name: ?name, mary::dataset::text: ?handle }])
        ) {
            let _ = asset;
            let name: anybytes::View<str> = source
                .store
                .get(name)
                .map_err(|e| anyhow::anyhow!("document name: {e}"))?;
            let body: anybytes::View<str> = source
                .store
                .get(handle)
                .map_err(|e| anyhow::anyhow!("document {}: {e}", &*name))?;
            let body = pile.put::<blobencodings::UTF8String, _>(body.to_string())?;
            let document = entity! { _ @ mary::dataset::text: body };
            let id = document.root().context("document root")?;
            fragment += document;
            label(pile, &mut fragment, id, &name, model_root)?;
            documents += 1;
        }
        ensure!(documents > 0, "the source root carries no documents");
        derivation(
            pile,
            &mut fragment,
            model_root,
            source,
            source_path,
            stored.len(),
            packed,
        )?;
        let _ = args;
        Ok((
            model_root,
            fragment,
            serde_json::json!({
                "model": "breeze", "model_root": format!("{model_root:X}"), "codec_root": format!("{codec_root:X}"),
                "projections": stored.len(), "packed_bytes": packed, "dense_bytes": dense, "codec_bytes": codec_bytes,
                "documents": documents, "export_seconds": export_seconds,
            }),
        ))
    }

    #[cfg(feature = "voxtral-cuda")]
    pub(super) fn voxtral(
        tekken: &Path,
        source: &Source,
        source_path: &Path,
        pile: &mut Pile,
    ) -> Result<(Id, Fragment, serde_json::Value)> {
        use mary::models::voxtral::{
            SOURCE, fast,
            tokenizer::{Tekken, TekkenSource},
        };
        let index = tensors(&source.facts, &source.store, source.root)?;
        for (name, leaf) in &index {
            ensure!(
                leaf.elem() == mary::leaf::Elem::F16,
                "Voxtral source tensor {name:?} is not F16"
            );
        }
        let started = Instant::now();
        let loader = mary::nn::weight_loader::WeightLoader::Typed(index.clone());
        let device = mary::nn::backend::hear::Device::default();
        let mut stored = BTreeMap::new();
        let mut dropped = BTreeSet::new();
        fast::export_nvfp4_projections(&loader, &device, |projection, replaces| {
            dropped.extend(replaces);
            stored.insert(projection.name.clone(), projection);
            Ok(())
        })?;
        drop(loader);
        let export_seconds = started.elapsed().as_secs_f64();
        eprintln!(
            "[voxtral] {} projections packed and gated in {export_seconds:.1}s",
            stored.len()
        );
        for name in &dropped {
            ensure!(
                index.contains_key(name),
                "replaced {name} is not a source tensor"
            );
        }
        let (members, facts, dense, packed) = members(pile, &index, &stored, &dropped)?;
        let mut fragment = mary::ingest::build_model_root(
            pile,
            SOURCE,
            mary::persist::QUANTIZATION_NVFP4,
            members,
            facts,
            &provenance(source)?,
        )
        .map_err(|e| anyhow::anyhow!("model root: {e}"))?;
        let model_root = fragment.root().context("model root")?;

        // The tokenizer from its source file, gated against the one the source
        // pile holds: every id the file gives bytes decodes to exactly those.
        let tekken_source = TekkenSource::parse(&std::fs::read(tekken)?)?;
        let held = Tekken::from_snapshot(&source.models)?;
        for id in tekken_source.piece_ids() {
            ensure!(
                tekken_source.piece(id) == Some(held.piece(id)),
                "Tekken piece {id} differs between {tekken:?} and the source pile"
            );
        }
        ensure!(
            held.len() == tekken_source.piece_ids().len(),
            "Tekken piece counts differ"
        );
        fragment += tekken_source.to_fragment(SOURCE, pile)?;
        derivation(
            pile,
            &mut fragment,
            model_root,
            source,
            source_path,
            stored.len(),
            packed,
        )?;
        Ok((
            model_root,
            fragment,
            serde_json::json!({
                "model": "voxtral", "model_root": format!("{model_root:X}"), "projections": stored.len(),
                "replaced_tensors": dropped.len(), "packed_bytes": packed, "dense_bytes": dense,
                "tekken_pieces": held.len(), "export_seconds": export_seconds,
            }),
        ))
    }

    /// WeMM's `nvfp4` root: every decoder linear projection
    /// (`gdn_mixer::is_decoder_projection`, 248 tensors) packed as a
    /// `Tensor<NVFP4, 2>` leaf by `gdn_mixer::pack_projection_for_storage`, which
    /// gates the host packing byte for byte against the device quantizer the
    /// runtime's load-time NVFP4 path runs; every other tensor (vision tower,
    /// token table, norms, conv, DeltaNet parameters) copied unchanged in BF16.
    /// With `vision` the 83 vision linears of `gdn_mixer::is_vision_nvfp4_linear`
    /// are packed the same way (331 in all), and the blocks' fc2, the patch
    /// convolution and the rest of the tower stay BF16.
    /// The root's parts are the SOURCE ROOT's own: its configuration and chat
    /// template are read from its core and stored again, and the tokenizer is
    /// stored from `--assets`'s tokenizer.json only once that file rebuilds,
    /// through the tokenizer graph, exactly the tokenizer the source root's graph
    /// rebuilds ([`source_parts`]). A wrong directory is refused before any
    /// weight is packed, instead of minting a plausible root that frames text
    /// differently.
    #[cfg(feature = "wemm-input")]
    pub(super) fn wemm(
        assets: &Path,
        vision: bool,
        source: &Source,
        source_path: &Path,
        pile: &mut Pile,
    ) -> Result<(Id, Fragment, serde_json::Value)> {
        use mary::models::qwen3_5::gdn_mixer::{
            is_decoder_projection, is_vision_nvfp4_linear, pack_projection_for_storage,
        };
        let index = tensors(&source.facts, &source.store, source.root)?;
        // The runtime binds 759 of them; any other tensor member (open world) is
        // carried over unchanged with the rest.
        eprintln!(
            "[wemm] source root {:X}: {} tensor members",
            source.root,
            index.len()
        );
        let mut sources: Vec<String> = Vec::new();
        for (handle,) in find!(
            (handle: Inline<inlineencodings::Handle<blobencodings::UTF8String>>),
            pattern!(&source.facts, [{ source.root @ attrs::source: ?handle }])
        ) {
            let label: anybytes::View<str> = source
                .store
                .get(handle)
                .map_err(|e| anyhow::anyhow!("source label: {e}"))?;
            sources.push(label.to_string());
        }
        sources.sort();
        let source_label = sources
            .first()
            .cloned()
            .unwrap_or_else(|| "WeMM-Embedding-9B".to_owned());
        let (tokenizer_json, config, template) = source_parts(source, assets, &source_label)?;
        eprintln!(
            "[wemm] parts: configuration and chat template from the source root; {} matches its tokenizer",
            assets.join("tokenizer.json").display()
        );
        let device = cubecl::cuda::CudaDevice { index: 0 };
        let started = Instant::now();
        let mut stored = BTreeMap::new();
        for (name, leaf) in &index {
            if !(is_decoder_projection(name) || vision && is_vision_nvfp4_linear(name)) {
                continue;
            }
            ensure!(
                leaf.elem() == mary::leaf::Elem::Bf16 && leaf.dims().len() == 2,
                "{name}: not a BF16 matrix"
            );
            let dims = [leaf.dims()[0], leaf.dims()[1]];
            let projection =
                pack_projection_for_storage(name, leaf.payload().as_ref(), dims, &device)
                    .map_err(anyhow::Error::msg)?;
            stored.insert(name.clone(), projection);
        }
        let decoder = stored
            .keys()
            .filter(|name| is_decoder_projection(name))
            .count();
        ensure!(decoder == 248, "{decoder} decoder projections, not 248");
        let vision_linears = stored.len() - decoder;
        ensure!(
            vision_linears == if vision { 83 } else { 0 },
            "{vision_linears} vision linears packed"
        );
        let export_seconds = started.elapsed().as_secs_f64();
        eprintln!(
            "[wemm] {} projections packed and gated in {export_seconds:.1}s",
            stored.len()
        );
        let (members, mut facts, dense, packed) = members(pile, &index, &stored, &BTreeSet::new())?;

        let tokenizer = mary::tokenizer::save_tokenizer_json(&tokenizer_json, &source_label, pile)
            .map_err(|e| anyhow::anyhow!("store the tokenizer: {e}"))?;
        let tokenizer_id = tokenizer.root();
        facts += tokenizer;
        let config_id = mary::jsonfacts::save_json(&config, pile, &mut facts)
            .map_err(|e| anyhow::anyhow!("store the configuration: {e}"))?;
        let template = pile
            .put::<blobencodings::UTF8String, _>(template)
            .map_err(|e| anyhow::anyhow!("store the chat template: {e}"))?;
        let mut fragment = mary::ingest::build_model_root_with(
            pile,
            &source_label,
            mary::persist::QUANTIZATION_NVFP4,
            members,
            facts,
            &provenance(source)?,
            mary::ingest::RootParts {
                tokenizer: tokenizer_id,
                config: Some(config_id),
                chat_template: Some(template),
            },
        )
        .map_err(|e| anyhow::anyhow!("model root: {e}"))?;
        let model_root = fragment.root().context("model root")?;
        derivation(
            pile,
            &mut fragment,
            model_root,
            source,
            source_path,
            stored.len(),
            packed,
        )?;
        Ok((
            model_root,
            fragment,
            serde_json::json!({
                "model": "wemm", "model_root": format!("{model_root:X}"), "source_root": format!("{:X}", source.root),
                "projections": stored.len(), "vision_projections": vision_linears, "packed_bytes": packed, "dense_bytes": dense,
                "tensors": index.len(), "export_seconds": export_seconds,
            }),
        ))
    }

    /// The source root's parts for its NVFP4 root: (tokenizer.json bytes, the
    /// configuration, the chat template). The configuration and template are
    /// the source root's own facts and blob. The tokenizer graph has no inverse
    /// to tokenizer.json, so `assets/tokenizer.json` is taken only when the
    /// tokenizer it saves to rebuilds to the same tokenizer (serialized) as the
    /// source root's graph; anything else is refused, naming the difference.
    #[cfg(feature = "wemm-input")]
    fn source_parts(
        source: &Source,
        assets: &Path,
        label: &str,
    ) -> Result<(Vec<u8>, serde_json::Value, String)> {
        use triblespace::core::blob::MemoryBlobStore;
        use triblespace::core::repo::SnapshotSource;
        let parts = mary::selection::model_root_parts(&source.facts, source.root)?;
        let missing =
            |what: &str| anyhow::anyhow!("source root {:X} has no {what} in its core", source.root);
        let config = mary::jsonfacts::load_json(
            &source.facts,
            &source.store,
            parts.config.ok_or_else(|| missing("configuration"))?,
        )
        .map_err(|e| anyhow::anyhow!("read the source root's configuration: {e}"))?;
        let template: anybytes::View<str> = source
            .store
            .get(
                parts
                    .chat_template
                    .ok_or_else(|| missing("chat template"))?,
            )
            .map_err(|e| anyhow::anyhow!("read the source root's chat template: {e}"))?;
        let theirs = mary::tokenizer::build_tokenizer(
            &source.facts,
            &source.store,
            parts.tokenizer.ok_or_else(|| missing("tokenizer"))?,
        )
        .map_err(|e| anyhow::anyhow!("rebuild the source root's tokenizer: {e}"))?;
        let path = assets.join("tokenizer.json");
        let json = std::fs::read(&path).with_context(|| format!("{}", path.display()))?;
        let mut scratch = MemoryBlobStore::new();
        let saved = mary::tokenizer::save_tokenizer_json(&json, label, &mut scratch)
            .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let id = saved.root().context("tokenizer root")?;
        let facts: TribleSet = saved.into();
        let reader = SnapshotSource::snapshot(&mut scratch)
            .map_err(|e| anyhow::anyhow!("scratch tokenizer store: {e:?}"))?;
        let ours = mary::tokenizer::build_tokenizer(&facts, &reader, id)
            .map_err(|e| anyhow::anyhow!("rebuild {}'s tokenizer: {e}", path.display()))?;
        let serialized = |t: &tokenizers::Tokenizer| {
            t.to_string(false)
                .map_err(|e| anyhow::anyhow!("serialize a tokenizer: {e}"))
        };
        let (theirs, ours) = (serialized(&theirs)?, serialized(&ours)?);
        if theirs != ours {
            let at = theirs
                .bytes()
                .zip(ours.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            let near = |s: &str| {
                s.get(at.saturating_sub(40)..(at + 40).min(s.len()))
                    .unwrap_or("")
                    .to_owned()
            };
            anyhow::bail!(
                "{} is not the source root {:X}'s tokenizer: rebuilt through the tokenizer graph they first differ at byte {at} (source {:?}, file {:?}); give --assets the directory of the checkpoint this root was imported from",
                path.display(),
                source.root,
                near(&theirs),
                near(&ours)
            );
        }
        Ok((json, config, template.to_string()))
    }
} // native

#[cfg(feature = "tokenizer")]
fn flint(source_path: &Path, pile: &mut Pile) -> Result<(Id, Fragment, serde_json::Value)> {
    use mary::formats::gguf::index::{MetadataLimits, SelectedMetadata};
    use mary::models::flint::{pile::import, tokenizer, weights::GgufWeights};
    let mut source = GgufWeights::open_block(source_path, 0)?;
    let (identity, metadata) = SelectedMetadata::open(
        source_path,
        tokenizer::METADATA_KEYS,
        MetadataLimits::TOKENIZER,
    )?;
    ensure!(
        identity == source.file.identity,
        "tokenizer and weights are different source observations"
    );
    source.file.check_identity()?;
    // full() validates all block configs and the actual tokenizer before its
    // first leaf write; the destination writer has already been admitted.
    let (fragment, summary) = import::full(&mut source, pile, &metadata.entries)?;
    source.file.check_identity()?;
    let root = fragment.root().context("Flint model root")?;
    Ok((
        root,
        fragment,
        serde_json::json!({
            "model": "flint", "source_identity": source.file.identity,
            "source_gguf": source_path.file_name().map(|n| n.to_string_lossy().into_owned()),
            "whole_model_freshly_hashed": false, "metadata_end": source.file.index.metadata_end,
            "tokenizer_metadata_end": metadata.end, "import": summary,
            "layout": "native BF16/F32/NVFP4 Tensor leaves; indexed rank2 experts; separate post-matmul scales",
        }),
    ))
}

fn format_collection_handle(handle: CollectionHandle) -> String {
    handle.raw.iter().map(|b| format!("{b:02x}")).collect()
}

/// Open an existing destination pile, verify the target model collection and
/// WRITE admission before invoking `action`, and close the pile without
/// swallowing either the action error or a close error.
fn with_admitted_destination<T>(
    dest: &Path,
    key: &ed25519_dalek::SigningKey,
    handle: CollectionHandle,
    action: impl FnOnce(&mut Pile, ModelCollection) -> Result<T>,
) -> Result<T> {
    ensure!(
        std::fs::metadata(dest)
            .with_context(|| format!("existing destination {dest:?}"))?
            .is_file(),
        "destination must be an existing pile file"
    );
    let mut pile = Pile::open(&dest).map_err(|e| anyhow::anyhow!("open {dest:?}: {e:?}"))?;
    let result = (|| -> Result<T> {
        pile.refresh().context("refresh destination")?;
        let collection: ModelCollection = {
            let snapshot = pile.snapshot().context("freeze destination")?;
            model_collection::open_model_collection(&snapshot, handle)?
        };
        // Before any weight is written: a refused signer must cost nothing.
        model_collection::require_model_writer(&mut pile, key, collection)?;
        action(&mut pile, collection)
    })();
    let close = pile
        .close()
        .map_err(|e| anyhow::anyhow!("close {dest:?}: {e:?}"));
    match (result, close) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), _) | (Ok(_), Err(error)) => Err(error),
    }
}

/// Existing destination transaction, factored so synthetic tests can verify
/// that a refused writer never reaches the leaf-producing callback. Not a
/// descriptor creator, transfer operation or alternative import framework.
fn publish_into(
    dest: &Path,
    key: &ed25519_dalek::SigningKey,
    handle: CollectionHandle,
    import: impl FnOnce(&mut Pile) -> Result<(Id, Fragment, serde_json::Value)>,
) -> Result<(Id, serde_json::Value)> {
    with_admitted_destination(dest, key, handle, |pile, collection| {
        // The model's root is explicit: native fragments can export additional
        // document/tokenizer roots without changing the model being published.
        let (root, fragment, mut receipt) = import(pile)?;
        let commit =
            model_collection::publish_model_fragment_into(pile, key, collection, fragment)?;
        receipt["model_root"] = serde_json::json!(format!("{root:X}"));
        receipt["collection"] = serde_json::json!(format_collection_handle(handle));
        receipt["commit"] = serde_json::json!(
            triblespace::core::collection::CollectionRecord::Commit(commit)
                .fingerprint()
                .to_string()
        );
        Ok((root, receipt))
    })
}

/// Import a Nemotron-H vision/projector companion from a local HF checkpoint
/// directory into an existing destination model collection, pairing it with
/// `text_root`.
#[cfg(feature = "import")]
fn publish_vision_companion_into(
    dest: &Path,
    key: &ed25519_dalek::SigningKey,
    handle: CollectionHandle,
    source_dir: &Path,
    text_root: Id,
    source_name: Option<&str>,
    allow_missing_text_root: bool,
) -> Result<(Id, serde_json::Value)> {
    use mary::{
        format::attrs,
        models::nemotron_h::{
            ingress::{checkpoint::CONFIG, vision},
            vision_pile::VISION_ROOT_KIND,
        },
    };
    let source_name = source_name.unwrap_or(vision::SOURCE);
    with_admitted_destination(dest, key, handle, |pile, collection| {
        ensure!(
            std::fs::metadata(source_dir)
                .with_context(|| format!("checkpoint directory {source_dir:?}"))?
                .is_dir(),
            "Nemotron vision --source must be an existing checkpoint directory: {source_dir:?}"
        );
        if !allow_missing_text_root {
            let snapshot = pile.snapshot().context("freeze destination")?;
            let models = model_collection::snapshot_model_collection_for(&snapshot, collection)?;
            ensure!(
                exists!(pattern!(models.facts(), [
                    { text_root @ attrs::member: _?c },
                    { _?c @ attrs::kind: CONFIG, attrs::member: _?cfg }
                ])),
                "text root {text_root:X} with {CONFIG:?} member not found in destination collection (pass --allow-missing-text-root to stage before merge)"
            );
        }
        let imported = vision::import_vision_companion_into(
            pile,
            key,
            collection,
            source_dir,
            text_root,
            source_name,
        )?;
        let receipt = serde_json::json!({
            "model": VISION_ROOT_KIND,
            "model_root": format!("{:X}", imported.root),
            "vision_root": format!("{:X}", imported.root),
            "text_root": format!("{:X}", imported.text_root),
            "source_name": source_name,
            "collection": format_collection_handle(handle),
            "commit": triblespace::core::collection::CollectionRecord::Commit(imported.commit)
                .fingerprint()
                .to_string(),
            "operations": imported.operations,
        });
        Ok((imported.root, receipt))
    })
}

#[cfg(feature = "import")]
fn verify_vision_companion_readback(
    models: &model_collection::ModelPileSnapshot,
    model_root: Id,
    text_root: Id,
    receipt: &mut serde_json::Value,
) -> Result<()> {
    use mary::models::nemotron_h::vision_pile;
    ensure!(
        vision_pile::vision_companions(models, text_root).any(|id| id == model_root),
        "readback failed: vision companion {model_root:X} not paired with text root {text_root:X}"
    );
    let views = vision_pile::load_vision_companion(models, model_root)?;
    let manifest = vision_pile::vision_manifest(models, model_root)?;
    let total_bytes: u64 = manifest
        .entries
        .iter()
        .map(|entry| entry.byte_len as u64)
        .sum();
    receipt["readback_tensors"] = serde_json::json!(manifest.entries.len());
    receipt["readback_total_bytes"] = serde_json::json!(total_bytes);
    receipt["readback_blocks"] = serde_json::json!(views.blocks.len());
    receipt["readback_paired_text_root"] = serde_json::json!(format!("{text_root:X}"));
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    args.check_source_kind()?;
    let need =
        |v: &Option<PathBuf>, n: &str| v.clone().with_context(|| format!("--{n} is required"));
    let source_path = need(&args.source, "source")?;
    let dest = need(&args.pile, "pile")?;
    let key =
        signing_key_file::load_existing(&need(&args.key, "key")?).context("load signing key")?;
    let handle = model_collection::parse_collection_handle(
        args.collection
            .as_deref()
            .context("--collection is required")?,
    )?;
    let started = Instant::now();
    let size_before = std::fs::metadata(&dest)
        .with_context(|| format!("{dest:?}"))?
        .len();
    let (model_root, mut receipt) = match &args.model {
        #[cfg(feature = "import")]
        Model::NemotronVision {
            text_root,
            source_name,
            allow_missing_text_root,
        } => publish_vision_companion_into(
            &dest,
            &key,
            handle,
            &source_path,
            *text_root,
            source_name.as_deref(),
            *allow_missing_text_root,
        )?,
        _ => publish_into(&dest, &key, handle, |pile| match &args.model {
            #[cfg(feature = "tokenizer")]
            Model::Flint => flint(&source_path, pile),
            #[cfg(feature = "breeze-cuda")]
            Model::Breeze => {
                let source = native::open_source(
                    &source_path,
                    args.source_root
                        .as_deref()
                        .context("--source-root is required")?,
                )?;
                native::breeze(&args, &source, &source_path, pile)
            }
            #[cfg(feature = "voxtral-cuda")]
            Model::Voxtral { tekken } => {
                let source = native::open_source(
                    &source_path,
                    args.source_root
                        .as_deref()
                        .context("--source-root is required")?,
                )?;
                native::voxtral(tekken, &source, &source_path, pile)
            }
            #[cfg(feature = "wemm-input")]
            Model::Wemm {
                assets,
                vision_nvfp4,
            } => {
                let source = native::open_source(
                    &source_path,
                    args.source_root
                        .as_deref()
                        .context("--source-root is required")?,
                )?;
                native::wemm(assets, *vision_nvfp4, &source, &source_path, pile)
            }
            #[cfg(feature = "import")]
            Model::NemotronVision { .. } => unreachable!("handled above"),
        })?,
    };

    // Read it back the way the runtime will: the collection by handle, Flint's
    // explicit root, or the existing native readers' model labels.
    let store = mary::persist::read_model_pile_snapshot_read_only(&dest)?;
    let collection = model_collection::open_model_collection(&store, handle)?;
    let models = model_collection::snapshot_model_collection_for(&store, collection)?;
    match &args.model {
        #[cfg(feature = "tokenizer")]
        Model::Flint => {
            let mut weights =
                mary::models::flint::pile::PileWeights::from_snapshot(models, model_root)?;
            for block in 0..49 {
                weights.select_block(block)?;
            }
            weights.tokenizer()?;
            receipt["readback"] = serde_json::json!(
                "all49 block bindings and root-linked tokenizer in explicit frozen collection"
            );
            receipt["support_handles"] = serde_json::json!(weights.support_handles());
        }
        #[cfg(feature = "import")]
        Model::NemotronVision { text_root, .. } => {
            verify_vision_companion_readback(&models, model_root, *text_root, &mut receipt)?;
        }
        #[cfg(feature = "breeze-cuda")]
        Model::Breeze => {
            let ids = mary::models::breeze::load::Artifacts::select(
                models.facts(),
                models.store(),
                mary::persist::QUANTIZATION_NVFP4,
            )?;
            mary::models::breeze::load::Assets::from_frozen(models.facts(), models.store(), ids)?;
            let index = native::tensors(models.facts(), models.store(), ids.model_root)?;
            receipt["readback_nvfp4_leaves"] = serde_json::json!(
                index
                    .values()
                    .filter(|l| l.elem() == mary::leaf::Elem::Nvfp4)
                    .count()
            );
            receipt["readback_tensors"] = serde_json::json!(index.len());
        }
        #[cfg(feature = "wemm-input")]
        Model::Wemm { .. } => {
            mary::models::qwen3_5::native::Assets::from_model_root(
                models.facts(),
                models.store(),
                model_root,
            )
            .map_err(anyhow::Error::msg)?;
            let index = native::tensors(models.facts(), models.store(), model_root)?;
            receipt["readback_nvfp4_leaves"] = serde_json::json!(
                index
                    .values()
                    .filter(|l| l.elem() == mary::leaf::Elem::Nvfp4)
                    .count()
            );
            receipt["readback_tensors"] = serde_json::json!(index.len());
            receipt["readback_assets"] =
                serde_json::json!("tokenizer, config and template from the root's facts");
        }
        #[cfg(feature = "voxtral-cuda")]
        Model::Voxtral { .. } => {
            let model = mary::models::voxtral::VoxtralNvfp4::from_snapshot(&models)?;
            mary::models::voxtral::tokenizer::Tekken::from_snapshot(&models)?;
            receipt["readback_nvfp4_leaves"] = serde_json::json!(model.nvfp4_count());
        }
    }
    let size_after = std::fs::metadata(&dest)?.len();
    receipt["pile_bytes_added"] = serde_json::json!(size_after - size_before);
    receipt["seconds"] = serde_json::json!(started.elapsed().as_secs_f64());
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mary::{format::attrs, leaf};
    use triblespace::core::{
        blob::encodings::tensor::elements::F32,
        collection::{AdmissionPolicy, CollectionPolicy},
        metadata,
    };

    // One-operation synthetic fixture; public deterministic key, no key file.
    fn destination() -> Result<(PathBuf, ed25519_dalek::SigningKey, CollectionHandle, Id)> {
        let path = std::env::temp_dir().join(format!("mary-models-import-{}.pile", fucid().id));
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        let mut pile = Pile::open(&path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let key = ed25519_dalek::SigningKey::from_bytes(&[71; 32]);
        let policy = CollectionPolicy::new(
            AdmissionPolicy::direct(key.verifying_key()),
            AdmissionPolicy::direct(key.verifying_key()),
        );
        let collection = pile.collection("models", policy)?;
        let existing = entity! {metadata::name:"unrelated existing model"};
        let root = existing.root().context("fixture root")?;
        model_collection::publish_model_fragment_into(&mut pile, &key, collection, existing)?;
        pile.close().map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok((path, key, collection.handle(), root))
    }

    #[cfg(feature = "tokenizer")]
    #[test]
    fn flint_cli_uses_gguf_without_source_root() -> Result<()> {
        let args = Args::try_parse_from([
            "models_import",
            "flint",
            "--source",
            "input.gguf",
            "--pile",
            "existing.pile",
            "--key",
            "existing.key",
            "--collection",
            &"ab".repeat(32),
        ])?;
        args.check_source_kind()?;
        assert!(args.source_root.is_none());
        assert_eq!(args.source.as_deref(), Some(Path::new("input.gguf")));
        let wrong = Args::try_parse_from([
            "models_import",
            "flint",
            "--source-root",
            "0123456789abcdef0123456789abcdef",
        ])?;
        assert!(wrong.check_source_kind().is_err());
        #[cfg(not(feature = "breeze-cuda"))]
        assert!(Args::try_parse_from(["models_import", "breeze"]).is_err());
        #[cfg(not(feature = "voxtral-cuda"))]
        assert!(
            Args::try_parse_from(["models_import", "voxtral", "--tekken", "tekken.json"]).is_err()
        );
        Ok(())
    }

    #[test]
    fn refused_writer_never_reaches_leaf_writes_and_missing_pile_is_not_created() -> Result<()> {
        let (path, key, handle, _) = destination()?;
        let before = std::fs::metadata(&path)?.len();
        let outsider = ed25519_dalek::SigningKey::from_bytes(&[72; 32]);
        let mut called = false;
        let error = publish_into(&path, &outsider, handle, |_| {
            called = true;
            anyhow::bail!("unreachable leaf writes")
        })
        .unwrap_err();
        assert!(!called);
        assert!(error.to_string().contains("not admitted"), "{error:#}");
        assert_eq!(std::fs::metadata(&path)?.len(), before);
        let absent = path.with_extension("absent");
        assert!(
            publish_into(&absent, &key, handle, |_| panic!(
                "missing destination reached importer"
            ))
            .is_err()
        );
        assert!(!absent.exists());
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn admitted_publication_reopens_explicit_collection_and_preserves_existing_facts() -> Result<()>
    {
        let (path, key, handle, existing) = destination()?;
        let (root, receipt) = publish_into(&path, &key, handle, |pile| {
            let blob = leaf::leaf_blob::<F32, 1>(
                [1],
                anybytes::Bytes::from_source(1.25f32.to_le_bytes().to_vec()),
            )?;
            let weight = pile.put(blob)?;
            let leaf = entity! {leaf::leaf::<F32,1>():weight};
            let mut fragment = entity! {attrs::member*:leaf,metadata::name:"typed import fixture"};
            let root = fragment.root().context("typed fixture root")?;
            fragment += entity! {metadata::name:"another exported document root"};
            Ok((root, fragment, serde_json::json!({})))
        })?;
        assert_eq!(receipt["model_root"], format!("{root:X}"));
        let store = mary::persist::read_model_pile_snapshot_read_only(&path)?;
        let collection = model_collection::open_model_collection(&store, handle)?;
        let models = model_collection::snapshot_model_collection_for(&store, collection)?;
        assert!(exists!(
            pattern!(models.facts(),[{existing @ metadata::name:"unrelated existing model"}])
        ));
        let weight = find!(w:Id,pattern!(models.facts(),[{root @ attrs::member:?w}]))
            .next()
            .context("typed leaf missing")?;
        let leaf = leaf::resolve(models.facts(), models.store(), weight)?
            .context("typed leaf unreadable")?;
        assert_eq!(&leaf.payload()[..], 1.25f32.to_le_bytes());
        assert_eq!(models.support().collection().handle(), handle);
        drop(leaf);
        drop(models);
        drop(store);
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[cfg(feature = "tokenizer")]
    #[test]
    fn invalid_gguf_ingress_does_not_publish_or_write_leaves() -> Result<()> {
        use std::io::Write;
        let (path, key, handle, _) = destination()?;
        let source = path.with_extension("gguf");
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&source)?
            .write_all(b"not a GGUF")?;
        let before = std::fs::metadata(&path)?.len();
        assert!(publish_into(&path, &key, handle, |pile| flint(&source, pile)).is_err());
        assert_eq!(std::fs::metadata(&path)?.len(), before);
        std::fs::remove_file(source)?;
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[cfg(feature = "import")]
    struct TempDir(PathBuf);

    #[cfg(feature = "import")]
    impl TempDir {
        fn new(prefix: &str) -> Result<Self> {
            let path = std::env::temp_dir().join(format!("{prefix}-{}", fucid().id));
            std::fs::create_dir(&path)?;
            Ok(Self(path))
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    #[cfg(feature = "import")]
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(feature = "import")]
    fn build_tiny_vision_checkpoint(dir: &Path) -> Result<(usize, u64)> {
        use safetensors::{
            Dtype,
            tensor::{TensorView, serialize_to_file},
        };
        use std::collections::BTreeMap;

        let h = 8usize;
        let num_layers = 1usize;
        let num_heads = 2usize;
        let mlp_ratio = 2.0f64;
        let mlp_h = 16usize;
        let qkv_h = 3 * h;
        let patch_size = 4usize;
        let cpe_max_size = 8usize;
        let cpe_tokens = (cpe_max_size / patch_size) * (cpe_max_size / patch_size);
        let num_channels = 3usize;
        let patch_dim = num_channels * patch_size * patch_size;
        let video_temporal = 2usize;
        let video_patch_dim = patch_dim * video_temporal;
        let num_cls = 1usize;
        let num_reg = 1usize;
        let prefix_tokens = num_cls + num_reg;
        let downsample_ratio = 0.5f64;
        let downsample_factor = 2usize;
        let proj_in = h * downsample_factor * downsample_factor;
        let proj_h = 8usize;
        let llm_h = 8usize;
        let summary_idxs: [i64; 2] = [0, 1];
        let norm_mean = [0.48145466, 0.4578275, 0.40821073];
        let norm_std = [0.26862954, 0.26130258, 0.27577711];

        let mut tensors = BTreeMap::<String, (Dtype, Vec<usize>, Vec<u8>)>::new();
        let mut add = |name: String, dtype: Dtype, shape: Vec<usize>| {
            let count: usize = shape.iter().product();
            let bytes = match dtype {
                Dtype::BF16 => (0..count)
                    .flat_map(|i| [((i * 7 + 3) & 0xff) as u8, 0x3f])
                    .collect(),
                Dtype::F32 => (0..count)
                    .flat_map(|i| (0.25f32 + i as f32 * 0.125).to_le_bytes())
                    .collect(),
                _ => unreachable!("handled explicitly"),
            };
            tensors.insert(name, (dtype, shape, bytes));
        };

        add(
            "vision_model.radio_model.input_conditioner.norm_mean".into(),
            Dtype::F32,
            vec![num_channels, 1, 1],
        );
        add(
            "vision_model.radio_model.input_conditioner.norm_std".into(),
            Dtype::F32,
            vec![num_channels, 1, 1],
        );
        add(
            "vision_model.radio_model.model.patch_generator.embedder.weight".into(),
            Dtype::BF16,
            vec![h, patch_dim],
        );
        add(
            "vision_model.radio_model.model.patch_generator.video_embedder.weight".into(),
            Dtype::BF16,
            vec![h, video_patch_dim],
        );
        add(
            "vision_model.radio_model.model.patch_generator.pos_embed".into(),
            Dtype::BF16,
            vec![1, cpe_tokens, h],
        );
        add(
            "vision_model.radio_model.model.patch_generator.cls_token.token".into(),
            Dtype::BF16,
            vec![prefix_tokens, h],
        );
        add(
            "vision_projector.vision_final_layernorm.weight".into(),
            Dtype::BF16,
            vec![h],
        );
        add(
            "vision_projector.vision_final_layernorm.bias".into(),
            Dtype::BF16,
            vec![h],
        );
        add("mlp1.0.weight".into(), Dtype::BF16, vec![proj_in]);
        add("mlp1.1.weight".into(), Dtype::BF16, vec![proj_h, proj_in]);
        add("mlp1.3.weight".into(), Dtype::BF16, vec![llm_h, proj_h]);

        for block in 0..num_layers {
            let p = format!("vision_model.radio_model.model.blocks.{block}");
            add(format!("{p}.norm1.weight"), Dtype::BF16, vec![h]);
            add(format!("{p}.norm1.bias"), Dtype::BF16, vec![h]);
            add(format!("{p}.attn.qkv.weight"), Dtype::BF16, vec![qkv_h, h]);
            add(format!("{p}.attn.qkv.bias"), Dtype::BF16, vec![qkv_h]);
            add(format!("{p}.attn.proj.weight"), Dtype::BF16, vec![h, h]);
            add(format!("{p}.attn.proj.bias"), Dtype::BF16, vec![h]);
            add(format!("{p}.norm2.weight"), Dtype::BF16, vec![h]);
            add(format!("{p}.norm2.bias"), Dtype::BF16, vec![h]);
            add(format!("{p}.mlp.fc1.weight"), Dtype::BF16, vec![mlp_h, h]);
            add(format!("{p}.mlp.fc1.bias"), Dtype::BF16, vec![mlp_h]);
            add(format!("{p}.mlp.fc2.weight"), Dtype::BF16, vec![h, mlp_h]);
            add(format!("{p}.mlp.fc2.bias"), Dtype::BF16, vec![h]);
        }

        tensors.insert(
            "vision_model.summary_idxs".into(),
            (
                Dtype::I64,
                vec![summary_idxs.len()],
                summary_idxs.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        );

        let tensor_count = tensors.len();
        let total_bytes: u64 = tensors.values().map(|(_, _, b)| b.len() as u64).sum();

        let shard1_name = "model-00001-of-00002.safetensors";
        let extra_text_bytes = vec![0x3cu8; 4 * llm_h * 2];
        let mut weight_map = serde_json::Map::new();
        let mut views = Vec::new();
        for (name, (dtype, shape, bytes)) in &tensors {
            weight_map.insert(name.clone(), serde_json::Value::from(shard1_name));
            views.push((name.clone(), TensorView::new(*dtype, shape.clone(), bytes)?));
        }
        weight_map.insert(
            "language_model.backbone.embeddings.weight".into(),
            serde_json::Value::from(shard1_name),
        );
        views.push((
            "language_model.backbone.embeddings.weight".into(),
            TensorView::new(Dtype::BF16, vec![4, llm_h], &extra_text_bytes)?,
        ));
        serialize_to_file(views, &None, &dir.join(shard1_name))?;

        // Shard 2 is intentionally absent on disk: vision ingress must never open it.
        weight_map.insert(
            "language_model.backbone.layers.1.norm.weight".into(),
            serde_json::Value::from("model-00002-of-00002.safetensors"),
        );

        let quant_cfg = serde_json::json!({
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "language_model.lm_head": {"quant_algo": "FP8"}
            },
            "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"}
        });
        let vision_args_json = serde_json::json!({
            "cls_token_per_teacher": true,
            "cpe_max_size": cpe_max_size,
            "max_num_patches": 4,
            "min_num_patches": 1,
            "model": "vit_huge_patch16_224",
            "register_multiple": 2
        });
        let vision_config_json = serde_json::json!({
            "model_type": "radio",
            "hidden_size": h,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_heads,
            "mlp_ratio": mlp_ratio,
            "patch_size": patch_size,
            "image_size": 8,
            "max_img_size": cpe_max_size,
            "min_num_patches": 1,
            "max_num_patches": 4,
            "num_channels": num_channels,
            "num_cls_tokens": num_cls,
            "num_registers": num_reg,
            "layer_norm_eps": 1e-6,
            "layerscale_value": 1.0,
            "drop_path_rate": 0.0,
            "hidden_act": "gelu",
            "qkv_bias": true,
            "use_swiglu_ffn": false,
            "summary_idxs": summary_idxs,
            "video_temporal_patch_size": video_temporal,
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "args": vision_args_json
        });
        let config_json = serde_json::json!({
            "model_type": "nemotron_h_omni",
            "downsample_ratio": downsample_ratio,
            "ps_version": "v2",
            "patch_size": patch_size,
            "vit_hidden_size": h,
            "projector_hidden_size": proj_h,
            "img_context_token": "<image>",
            "img_context_token_id": 18,
            "force_image_size": 8,
            "image_tag_type": "internvl",
            "use_thumbnail": false,
            "video_temporal_patch_size": video_temporal,
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "llm_config": {
                "hidden_size": llm_h,
                "layer_norm_epsilon": 1e-5,
                "num_nextn_predict_layers": 1
            },
            "vision_config": vision_config_json,
            "quantization_config": quant_cfg
        });
        let hf_quant = serde_json::json!({"quantization": quant_cfg});
        let preprocessor = serde_json::json!({
            "_downsample_factor": downsample_factor,
            "downsample_ratio": downsample_ratio,
            "patch_size": patch_size,
            "min_num_patches": 1,
            "max_num_patches": 4,
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "rescale_factor": 0.00392156862745098,
            "max_model_len": 1024,
            "video_maintain_aspect_ratio": true,
            "video_target_num_patches": 4
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&config_json)?)?;
        std::fs::write(
            dir.join("hf_quant_config.json"),
            serde_json::to_vec(&hf_quant)?,
        )?;
        std::fs::write(
            dir.join("preprocessor_config.json"),
            serde_json::to_vec(&preprocessor)?,
        )?;
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map": weight_map}))?,
        )?;
        Ok((tensor_count, total_bytes))
    }

    #[cfg(feature = "import")]
    fn destination_with_nemotron_text_root(
        dir: &Path,
    ) -> Result<(PathBuf, ed25519_dalek::SigningKey, CollectionHandle, Id, Id)> {
        use mary::models::nemotron_h::ingress::checkpoint::CONFIG;

        let path = dir.join("dest.pile");
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        let mut pile = Pile::open(&path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let key = ed25519_dalek::SigningKey::from_bytes(&[73; 32]);
        let policy = CollectionPolicy::new(
            AdmissionPolicy::direct(key.verifying_key()),
            AdmissionPolicy::direct(key.verifying_key()),
        );
        let collection = pile.collection("models", policy)?;

        let existing = entity! { metadata::name: "unrelated existing model" };
        let existing_root = existing.root().context("unrelated fixture root")?;
        model_collection::publish_model_fragment_into(&mut pile, &key, collection, existing)?;

        let mut config_facts = Fragment::empty();
        let config_node = mary::jsonfacts::save_json(
            &serde_json::json!({"text": {"hidden_size": 8}}),
            &mut pile,
            &mut config_facts,
        )
        .map_err(|e| anyhow::anyhow!("synthetic text config: {e}"))?;
        let mut config_member = entity! { attrs::kind: CONFIG, attrs::member: config_node };
        config_member += config_facts;
        let text_fragment = entity! { attrs::member*: config_member };
        let text_root = text_fragment.root().context("synthetic text root")?;
        model_collection::publish_model_fragment_into(&mut pile, &key, collection, text_fragment)?;

        pile.close().map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok((path, key, collection.handle(), existing_root, text_root))
    }

    #[cfg(feature = "import")]
    #[test]
    fn nemotron_vision_cli_parses_flags_and_rejects_source_root_or_bad_text_root() -> Result<()> {
        let valid_hex = "0123456789abcdef0123456789abcdef";
        let expected_id = Id::from_hex(valid_hex).expect("valid non-nil 32-hex id");

        let args = Args::try_parse_from([
            "models_import",
            "nemotron-vision",
            "--source",
            "checkpoint-dir",
            "--text-root",
            valid_hex,
            "--pile",
            "existing.pile",
            "--key",
            "existing.key",
            "--collection",
            &"cd".repeat(32),
        ])?;
        args.check_source_kind()?;
        assert_eq!(args.source.as_deref(), Some(Path::new("checkpoint-dir")));
        assert!(args.source_root.is_none());
        match args.model {
            Model::NemotronVision {
                text_root,
                source_name,
                allow_missing_text_root,
            } => {
                assert_eq!(text_root, expected_id);
                assert!(source_name.is_none());
                assert!(!allow_missing_text_root);
            }
            _ => panic!("expected Model::NemotronVision"),
        }

        let with_opts = Args::try_parse_from([
            "models_import",
            "nemotron-vision",
            "--source",
            "checkpoint-dir",
            "--text-root",
            valid_hex,
            "--source-name",
            "custom/nemotron-vl",
            "--allow-missing-text-root",
        ])?;
        with_opts.check_source_kind()?;
        match with_opts.model {
            Model::NemotronVision {
                text_root,
                source_name,
                allow_missing_text_root,
            } => {
                assert_eq!(text_root, expected_id);
                assert_eq!(source_name.as_deref(), Some("custom/nemotron-vl"));
                assert!(allow_missing_text_root);
            }
            _ => panic!("expected Model::NemotronVision"),
        }

        let wrong_source_root = Args::try_parse_from([
            "models_import",
            "nemotron-vision",
            "--text-root",
            valid_hex,
            "--source-root",
            valid_hex,
        ])?;
        assert!(wrong_source_root.check_source_kind().is_err());

        for bad_hex in [
            "abcd",
            &"z".repeat(32),
            &"0".repeat(32),
            "0123456789abcdef0123456789abcde",
        ] {
            assert!(
                Args::try_parse_from(["models_import", "nemotron-vision", "--text-root", bad_hex,])
                    .is_err(),
                "malformed --text-root {bad_hex:?} must be rejected"
            );
        }
        Ok(())
    }

    #[cfg(feature = "import")]
    #[test]
    fn nemotron_vision_refused_writer_writes_nothing_and_missing_pile_is_not_created() -> Result<()>
    {
        let scratch = TempDir::new("mary-models-import-nv-refused")?;
        let checkpoint_dir = scratch.path().join("checkpoint");
        std::fs::create_dir(&checkpoint_dir)?;
        let _ = build_tiny_vision_checkpoint(&checkpoint_dir)?;
        let (pile_path, key, handle, _, text_root) =
            destination_with_nemotron_text_root(scratch.path())?;

        let before = std::fs::metadata(&pile_path)?.len();
        let outsider = ed25519_dalek::SigningKey::from_bytes(&[74; 32]);
        let err = publish_vision_companion_into(
            &pile_path,
            &outsider,
            handle,
            &checkpoint_dir,
            text_root,
            None,
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("not admitted"), "{err:#}");
        assert_eq!(std::fs::metadata(&pile_path)?.len(), before);

        let absent = scratch.path().join("absent.pile");
        assert!(
            publish_vision_companion_into(
                &absent,
                &key,
                handle,
                &checkpoint_dir,
                text_root,
                None,
                false,
            )
            .is_err()
        );
        assert!(!absent.exists());
        Ok(())
    }

    #[cfg(feature = "import")]
    #[test]
    fn nemotron_vision_missing_text_root_refused_unless_allowed() -> Result<()> {
        let scratch = TempDir::new("mary-models-import-nv-missing-root")?;
        let checkpoint_dir = scratch.path().join("checkpoint");
        std::fs::create_dir(&checkpoint_dir)?;
        let (expected_tensors, expected_bytes) = build_tiny_vision_checkpoint(&checkpoint_dir)?;
        let (pile_path, key, handle, unrelated_root, _) =
            destination_with_nemotron_text_root(scratch.path())?;

        let absent_text_root = Id::from_hex("fedcba9876543210fedcba9876543210")
            .expect("valid absent synthetic text root");
        let before = std::fs::metadata(&pile_path)?.len();

        // Default check refuses an absent text root before writing any blobs.
        let err = publish_vision_companion_into(
            &pile_path,
            &key,
            handle,
            &checkpoint_dir,
            absent_text_root,
            None,
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("nemotron-h-config"), "{err:#}");
        assert_eq!(std::fs::metadata(&pile_path)?.len(), before);

        // An existing unrelated entity without a nemotron-h-config member is also refused.
        let err_unrelated = publish_vision_companion_into(
            &pile_path,
            &key,
            handle,
            &checkpoint_dir,
            unrelated_root,
            None,
            false,
        )
        .unwrap_err();
        assert!(
            err_unrelated.to_string().contains("nemotron-h-config"),
            "{err_unrelated:#}"
        );
        assert_eq!(std::fs::metadata(&pile_path)?.len(), before);

        // With allow_missing_text_root = true, staging succeeds and reads back cleanly.
        let (vision_root, mut receipt) = publish_vision_companion_into(
            &pile_path,
            &key,
            handle,
            &checkpoint_dir,
            absent_text_root,
            Some("staged/nemotron-vl"),
            true,
        )?;
        assert!(std::fs::metadata(&pile_path)?.len() > before);
        assert_eq!(receipt["source_name"], "staged/nemotron-vl");
        assert_eq!(receipt["text_root"], format!("{absent_text_root:X}"));

        let store = mary::persist::read_model_pile_snapshot_read_only(&pile_path)?;
        let collection = model_collection::open_model_collection(&store, handle)?;
        let models = model_collection::snapshot_model_collection_for(&store, collection)?;
        verify_vision_companion_readback(&models, vision_root, absent_text_root, &mut receipt)?;
        assert_eq!(receipt["readback_tensors"], expected_tensors);
        assert_eq!(receipt["readback_total_bytes"], expected_bytes);
        assert_eq!(receipt["readback_blocks"], 1);
        assert_eq!(
            receipt["readback_paired_text_root"],
            format!("{absent_text_root:X}")
        );
        Ok(())
    }

    #[cfg(feature = "import")]
    #[test]
    fn nemotron_vision_synthetic_checkpoint_round_trip_preserves_existing_model() -> Result<()> {
        use mary::models::nemotron_h::{ingress::vision, vision_pile};

        let scratch = TempDir::new("mary-models-import-nv-roundtrip")?;
        let checkpoint_dir = scratch.path().join("checkpoint");
        std::fs::create_dir(&checkpoint_dir)?;
        let (expected_tensors, expected_bytes) = build_tiny_vision_checkpoint(&checkpoint_dir)?;
        let (pile_path, key, handle, existing_root, text_root) =
            destination_with_nemotron_text_root(scratch.path())?;

        // Passing a file instead of a directory must fail before writing any bytes.
        let not_a_dir = scratch.path().join("plain.file");
        std::fs::write(&not_a_dir, b"not a checkpoint dir")?;
        let before = std::fs::metadata(&pile_path)?.len();
        assert!(
            publish_vision_companion_into(
                &pile_path, &key, handle, &not_a_dir, text_root, None, false,
            )
            .is_err()
        );
        assert_eq!(std::fs::metadata(&pile_path)?.len(), before);

        let (vision_root, mut receipt) = publish_vision_companion_into(
            &pile_path,
            &key,
            handle,
            &checkpoint_dir,
            text_root,
            None,
            false,
        )?;
        assert!(std::fs::metadata(&pile_path)?.len() > before);
        assert_eq!(receipt["model"], vision_pile::VISION_ROOT_KIND);
        assert_eq!(receipt["model_root"], format!("{vision_root:X}"));
        assert_eq!(receipt["vision_root"], format!("{vision_root:X}"));
        assert_eq!(receipt["text_root"], format!("{text_root:X}"));
        assert_eq!(receipt["source_name"], vision::SOURCE);
        assert_eq!(receipt["collection"], format_collection_handle(handle));
        assert!(receipt["commit"].as_str().is_some_and(|s| !s.is_empty()));
        assert_eq!(receipt["operations"], expected_tensors);

        let store = mary::persist::read_model_pile_snapshot_read_only(&pile_path)?;
        let collection = model_collection::open_model_collection(&store, handle)?;
        let models = model_collection::snapshot_model_collection_for(&store, collection)?;
        assert!(exists!(pattern!(
            models.facts(),
            [{ existing_root @ metadata::name: "unrelated existing model" }]
        )));
        verify_vision_companion_readback(&models, vision_root, text_root, &mut receipt)?;
        assert_eq!(receipt["readback_tensors"], expected_tensors);
        assert_eq!(receipt["readback_total_bytes"], expected_bytes);
        assert_eq!(receipt["readback_blocks"], 1);
        assert_eq!(
            receipt["readback_paired_text_root"],
            format!("{text_root:X}")
        );

        let companions: Vec<Id> = vision_pile::vision_companions(&models, text_root).collect();
        assert_eq!(companions, vec![vision_root]);
        let views = vision_pile::load_vision_companion(&models, vision_root)?;
        assert_eq!(views.blocks.len(), 1);
        let manifest = vision_pile::vision_manifest(&models, vision_root)?;
        assert_eq!(manifest.entries.len(), expected_tensors);
        assert_eq!(manifest.text_roots, vec![text_root]);
        Ok(())
    }
}
