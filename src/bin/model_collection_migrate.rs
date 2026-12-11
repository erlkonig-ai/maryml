//! Give an existing model pile its one `models` collection, or carry one
//! model from another pile into a pile's `models` collection.
//!
//!   model_collection_migrate <model.pile> <signing-key>
//!   model_collection_migrate <target.pile> <signing-key> --from <source.pile>
//!       (--archive <64-hex> ... | --archives-file <path>) --assets <dir>
//!       [--root <32-hex>] [--batch-mib <N>] [--source-label <text>]
//!       [--quantization <text>] [--include-sidecars]
//!
//! The second form is described under [`carry`]. The rest of this text is the
//! first form.
//!
//! Before mary had one model collection it had two shapes. `mary-model-graph`
//! held model fact archives directly. `mary-model-bundles` held one signed
//! token per model, a single `(root, metadata::archive, H)` row naming the
//! complete fact archive `H`. Mary now reads only `models`, whose members are
//! model fact archives, so this tool makes the archives the old collections
//! held members of `models`: every admitted graph member, and for every
//! admitted bundle token the archive `H` it names. The token itself is not
//! carried; `H` becomes a member directly.
//!
//! When the pile already has a `models` collection (a working pile whose voice
//! models live there, say), the archives join THAT collection, under its own
//! descriptor and policy, and its other members stay as they are; the signer
//! must be admitted by its WRITE policy. No second `models` descriptor is ever
//! created. Only when the pile has none does the tool found one, and then with
//! the old collections' own READ/WRITE policy (refused if graph and bundles
//! differ), never one rooted at whoever runs it: two machines migrating the
//! same synced pile found the same descriptor.
//!
//! What it writes, and nothing else: that descriptor (with its name and policy
//! definitions) when the pile has none, and one COMMIT per (member, metadata)
//! pair not already present (counting only commits by admitted writers),
//! signed by the signer, naming the member archive that is already in the pile
//! and the metadata archive its admitted old COMMIT carried. No archive, tensor or other blob is rewritten or copied, and the
//! old collections and their records stay exactly as they were. The pile is
//! only appended to.
//!
//! Bundle-token rows other than `metadata::archive` are skipped and counted
//! (open world). Each token NAMED its root; the archive alone does not. So the
//! tool refuses a bundle whose archive states another root with the named
//! root's source and quantization: selection by source would then be
//! ambiguous without the token.
//!
//! It refuses, before writing anything, when the pile has no old collection,
//! has two current descriptors under one name, a member archive is not
//! resident, a bundle would become ambiguous as above, or the signer is not
//! admitted (by the existing `models` WRITE policy, or by the old collections'
//! when founding).
//! After writing it proves the result from a fresh observation: the old
//! collections read exactly as before; the `models` members are exactly its
//! members before plus the planned set; its facts are exactly its facts
//! before unioned with the facts unioned from the old collections (one
//! identical TribleSet); there is still one `models` descriptor; and the
//! ordinary loader (`persist::read_model_pile`) selects it and returns those
//! facts. Model ids are content of those facts, so equal facts are equal
//! model identity.
//!
//! An interrupted run leaves a partial set of members that the loader would
//! read as a partial model. Running the tool again completes it: commits
//! already present are not appended twice, and the proof runs again.
//!
//! Never point this at a pile that other machines replicate without deciding
//! that separately: the appended commits replicate too.
use anyhow::{Context, Result, bail, ensure};
use ed25519_dalek::{SigningKey, VerifyingKey};
use mary::format::attrs;
use mary::model_collection::{self, ModelCollection};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use triblespace::core::blob::encodings::simplearchive::SimpleArchive;
use triblespace::core::collection::records::empty_metadata_handle;
use triblespace::core::collection::{
    CollectionCommit, CollectionPolicy, CollectionRecord, CollectionStore,
};
use triblespace::core::metadata;
use triblespace::core::repo::StoreRead;
use triblespace::core::repo::pile::Pile;
use triblespace::core::signing_key_file;
use triblespace::prelude::*;

const LEGACY_GRAPH: &str = "mary-model-graph";
const LEGACY_BUNDLES: &str = "mary-model-bundles";

type Archive = Inline<inlineencodings::Handle<SimpleArchive>>;

/// What the old collections hold, read from one frozen observation.
#[derive(Debug, PartialEq)]
struct Plan {
    graph: Option<ModelCollection>,
    bundles: Option<ModelCollection>,
    /// Member archive -> every metadata archive an ADMITTED old COMMIT carried for it.
    members: BTreeMap<Archive, BTreeSet<Archive>>,
    /// The union of every member archive's facts, exactly as stored.
    facts: TribleSet,
    /// Bundle-token rows other than `metadata::archive` (open world: skipped).
    skipped_token_rows: usize,
}

fn hex(raw: &[u8; 32]) -> String {
    raw.iter().map(|b| format!("{b:02x}")).collect()
}

fn sole(store: &impl StoreRead, name: &str) -> Result<Option<ModelCollection>> {
    match model_collection::collections_named_in(store, name)?.as_slice() {
        [] => Ok(None),
        [one] => Ok(Some(*one)),
        many => bail!(
            "{} current descriptors are named {name:?}; refusing to choose",
            many.len()
        ),
    }
}

/// Whether `signer` is admitted by `collection`'s WRITE policy in `store`.
fn admitted(
    store: &impl StoreRead,
    collection: ModelCollection,
    signer: [u8; 32],
    known: &mut BTreeMap<([u8; 32], [u8; 32]), bool>,
) -> Result<bool> {
    if let Some(&answer) = known.get(&(collection.handle().raw, signer)) {
        return Ok(answer);
    }
    let answer = match VerifyingKey::from_bytes(&signer) {
        Ok(key) => collection.writer_is_admitted(store, key).map_err(|error| {
            anyhow::anyhow!("check WRITE admission of {}: {error:?}", hex(&signer))
        })?,
        Err(_) => false,
    };
    known.insert((collection.handle().raw, signer), answer);
    Ok(answer)
}

/// (collection, data) -> metadata of every COMMIT an admitted writer signed,
/// for the given collections.
fn admitted_commits(
    store: &impl StoreRead,
    collections: &[ModelCollection],
) -> Result<BTreeMap<([u8; 32], [u8; 32]), BTreeSet<Archive>>> {
    let mut known = BTreeMap::new();
    let mut commits: BTreeMap<([u8; 32], [u8; 32]), BTreeSet<Archive>> = BTreeMap::new();
    for record in store.records().context("read collection records")? {
        if let CollectionRecord::Commit(commit) = record.context("decode collection record")? {
            let Some(&collection) = collections
                .iter()
                .find(|c| c.handle() == commit.collection())
            else {
                continue;
            };
            if admitted(store, collection, commit.public_key().raw, &mut known)? {
                commits
                    .entry((commit.collection().raw, commit.data().raw))
                    .or_default()
                    .insert(commit.metadata());
            }
        }
    }
    Ok(commits)
}

fn plan(store: &impl StoreRead) -> Result<Plan> {
    let graph = sole(store, LEGACY_GRAPH)?;
    let bundles = sole(store, LEGACY_BUNDLES)?;
    ensure!(
        graph.is_some() || bundles.is_some(),
        "no {LEGACY_GRAPH:?} or {LEGACY_BUNDLES:?} collection in this pile: nothing to migrate"
    );
    let old: Vec<ModelCollection> = [graph, bundles].into_iter().flatten().collect();
    let carried = admitted_commits(store, &old)?;
    let metadata_of = |collection: ModelCollection, data: Archive| {
        carried
            .get(&(collection.handle().raw, data.raw))
            .cloned()
            // A member no admitted COMMIT names directly (a merge result) gets none.
            .unwrap_or_else(|| BTreeSet::from([empty_metadata_handle()]))
    };
    let mut members: BTreeMap<Archive, BTreeSet<Archive>> = BTreeMap::new();
    let mut facts = TribleSet::new();
    let mut skipped_token_rows = 0;
    if let Some(graph) = graph {
        // The collection view reads every admitted member; one not resident fails here.
        let snapshot = model_collection::snapshot_model_collection_for(store, graph)
            .context("read the old graph collection")?;
        for member in snapshot.support().members() {
            members
                .entry(member)
                .or_default()
                .extend(metadata_of(graph, member));
        }
        facts += snapshot.into_facts();
    }
    if let Some(bundles) = bundles {
        let snapshot = model_collection::snapshot_model_collection_for(store, bundles)
            .context("read the old bundle collection")?;
        for token_handle in snapshot.support().members() {
            let token = archive_facts(store, token_handle, "bundle token")?;
            for row in token.iter() {
                if row.a() != &metadata::archive.id() {
                    skipped_token_rows += 1;
                    continue;
                }
                let root = *row.e();
                let archive: Archive = *row.v::<inlineencodings::Handle<SimpleArchive>>();
                let h = archive_facts(store, archive, "bundle archive")?;
                // The token named `root`. Without it, a selector by source and
                // quantization must not find a second root in the same archive.
                let rivals: BTreeSet<Id> = find!(
                    (other: Id),
                    pattern!(&h, [
                        { root @ attrs::source: _?s, attrs::quantization: _?q },
                        { ?other @ attrs::source: _?s, attrs::quantization: _?q }
                    ])
                )
                .map(|(other,)| other)
                .filter(|other| *other != root)
                .collect();
                ensure!(
                    rivals.is_empty(),
                    "bundle token {} names root {root:X}, but its archive {} also states {} other \
                     root(s) with the same source and quantization ({rivals:X?}); without the token, \
                     selecting by source would be ambiguous. Refusing before writing.",
                    hex(&token_handle.raw),
                    hex(&archive.raw),
                    rivals.len()
                );
                facts += h;
                members
                    .entry(archive)
                    .or_default()
                    .extend(metadata_of(bundles, token_handle));
            }
        }
    }
    Ok(Plan {
        graph,
        bundles,
        members,
        facts,
        skipped_token_rows,
    })
}

fn archive_facts(store: &impl StoreRead, member: Archive, what: &str) -> Result<TribleSet> {
    store
        .get::<TribleSet, SimpleArchive>(member)
        .map_err(|error| {
            anyhow::anyhow!("{what} {} is not readable here: {error}", hex(&member.raw))
        })
}

#[derive(Debug, PartialEq)]
struct Outcome {
    collection: ModelCollection,
    members: usize,
    facts: usize,
    commits_appended: usize,
    skipped_token_rows: usize,
}

fn migrate(path: &Path, key: &SigningKey) -> Result<Outcome> {
    let before_len = std::fs::metadata(path)
        .with_context(|| format!("stat {path:?}"))?
        .len();
    let mut pile = Pile::open(path).map_err(|error| anyhow::anyhow!("open {path:?}: {error}"))?;
    let result = migrate_open(&mut pile, key);
    let close = pile
        .close()
        .map_err(|error| anyhow::anyhow!("close {path:?}: {error}"));
    let (mut outcome, facts) = result?;
    close?;
    // The ordinary loader now selects `models` and reads the same facts.
    let loaded = mary::persist::read_model_pile(path)?;
    ensure!(
        loaded.collection == outcome.collection,
        "the loader selected a different collection"
    );
    outcome.facts = facts.len();
    ensure!(
        loaded.facts == model_collection::project_legacy_model_attributes(&facts).facts,
        "the loader's facts differ from the migrated collection's facts"
    );
    ensure!(
        std::fs::metadata(path)?.len() >= before_len,
        "the pile shrank"
    );
    Ok(outcome)
}

/// The descriptor the archives go into: the pile's `models` when it has one,
/// otherwise the one founded with the old collections' own READ/WRITE policy
/// (so every machine migrating the same pile founds the same descriptor).
enum Target {
    Join(ModelCollection),
    Found(CollectionPolicy),
}

fn migrate_open(pile: &mut Pile, key: &SigningKey) -> Result<(Outcome, TribleSet)> {
    pile.refresh().context("refresh the pile")?;
    let before = pile.snapshot().context("freeze the pile")?;
    let planned = plan(&before)?;
    let signer = key.verifying_key();
    let old: Vec<ModelCollection> = [planned.graph, planned.bundles]
        .into_iter()
        .flatten()
        .collect();
    let target = match sole(&before, model_collection::model_collection_name())? {
        Some(existing) => {
            ensure!(
                existing
                    .writer_is_admitted(&before, signer)
                    .map_err(|error| anyhow::anyhow!("check WRITE admission: {error:?}"))?,
                "signer {} is not admitted by the WRITE policy of the existing models collection {}; \
                 nothing written",
                hex(&signer.to_bytes()),
                hex(&existing.handle().raw)
            );
            Target::Join(existing)
        }
        None => {
            let policies = old
                .iter()
                .map(|c| {
                    c.policy(&before).map_err(|error| {
                        anyhow::anyhow!("read the policy of {}: {error:?}", hex(&c.handle().raw))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            ensure!(
                policies
                    .windows(2)
                    .all(|p| p[0].fragment().facts() == p[1].fragment().facts()),
                "{LEGACY_GRAPH:?} and {LEGACY_BUNDLES:?} have different READ/WRITE policies; \
                 refusing to choose one for the new models collection"
            );
            for collection in &old {
                ensure!(
                    collection
                        .writer_is_admitted(&before, signer)
                        .map_err(|error| anyhow::anyhow!("check WRITE admission: {error:?}"))?,
                    "signer {} is not admitted by the WRITE policy of {}; nothing written",
                    hex(&signer.to_bytes()),
                    hex(&collection.handle().raw)
                );
            }
            Target::Found(
                policies
                    .into_iter()
                    .next()
                    .expect("at least one old collection"),
            )
        }
    };
    // What `models` already holds, if the pile has one: it is kept as it is.
    let (held_before, facts_before, done) = match &target {
        Target::Join(existing) => {
            let held = model_collection::snapshot_model_collection_for(&before, *existing)?;
            let members: BTreeSet<Archive> = held.support().members().collect();
            let done = admitted_commits(&before, &[*existing])?;
            (members, held.into_facts(), done)
        }
        Target::Found(_) => (BTreeSet::new(), TribleSet::new(), BTreeMap::new()),
    };
    drop(before);
    let collection = match target {
        Target::Join(existing) => existing,
        Target::Found(policy) => pile
            .collection(model_collection::model_collection_name(), policy)
            .map_err(|error| anyhow::anyhow!("found the models collection: {error}"))?,
    };
    let todo: Vec<(Archive, Archive)> = planned
        .members
        .iter()
        .flat_map(|(m, metas)| metas.iter().map(|meta| (*m, *meta)))
        .filter(|(m, meta)| {
            !done
                .get(&(collection.handle().raw, m.raw))
                .is_some_and(|metas| metas.contains(meta))
        })
        .collect();
    for &(member, meta) in &todo {
        let data = inlineencodings::Handle::<SimpleArchive>::to_hash(member);
        pile.insert(CollectionRecord::Commit(CollectionCommit::sign(
            key,
            collection.handle(),
            data,
            meta,
        )))
        .map_err(|error| {
            anyhow::anyhow!("append models commit for {}: {error}", hex(&member.raw))
        })?;
    }
    pile.refresh().context("refresh after appending")?;
    let after = pile.snapshot().context("freeze the migrated pile")?;
    // The proof, from the new observation.
    let replanned = plan(&after)?;
    let unchanged = replanned == planned;
    drop(replanned);
    ensure!(
        unchanged,
        "the old collections changed while migrating (a live sync?); {} commits were appended, \
         rerun to complete",
        todo.len()
    );
    ensure!(
        model_collection::collections_named_in(&after, model_collection::model_collection_name())?
            == vec![collection],
        "the pile no longer has exactly one models collection"
    );
    let new = model_collection::snapshot_model_collection_for(&after, collection)?;
    let held: BTreeSet<Archive> = new.support().members().collect();
    let wanted: BTreeSet<Archive> = planned.members.keys().copied().collect();
    let expected: BTreeSet<Archive> = held_before.union(&wanted).copied().collect();
    ensure!(
        held == expected,
        "models holds {} members, expected its {} before plus the old collections' {}; \
         rerun to complete",
        held.len(),
        held_before.len(),
        wanted.len()
    );
    let facts = facts_before + planned.facts;
    ensure!(
        new.facts() == &facts,
        "models facts differ from its facts before unioned with the old collections' facts"
    );
    Ok((
        Outcome {
            collection,
            members: held.len(),
            facts: 0,
            commits_appended: todo.len(),
            skipped_token_rows: planned.skipped_token_rows,
        },
        facts,
    ))
}

/// One model to carry from another pile (see [`carry`]).
struct Carry {
    /// The pile the model lives in now. Opened read-only, never written.
    source: std::path::PathBuf,
    /// The model's fact archive(s) in `source`, named by handle (unioned).
    /// The source's own COMMIT need not be readable: dedicated piles in retired
    /// framings are skipped by current readers while their archives remain
    /// ordinary resident blobs.
    archives: Vec<Archive>,
    /// `tokenizer.json`, `config.json` and `chat_template.jinja` of the model.
    assets: std::path::PathBuf,
    /// The member-only root to complete; by default the archive's only root.
    root: Option<Id>,
    /// Optional per-lock byte ceiling for copying blobs in short batches so a
    /// live target pile stays responsive to concurrent writers.
    batch_bytes: Option<u64>,
    /// Optional `attrs::source` annotation attached when absent on the old root.
    source_label: Option<String>,
    /// Optional `attrs::quantization` annotation attached when absent on the old root.
    quantization: Option<String>,
    /// Also store present companion UTF-8 checkpoint files from `assets`
    /// (`hf_quant_config.json`, `processor_config.json`, `special_tokens_map.json`,
    /// `tokenizer_config.json`, `model.safetensors.index.json`, `README.md`,
    /// `tiktoken/tokenizer.model`) linked to the new root.
    include_sidecars: bool,
}

const SIDECAR_FILES: &[&str] = &[
    "hf_quant_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "README.md",
    "tiktoken/tokenizer.model",
];

/// Anchored native Inkling weight attribute family (`models::inkling::pile::attrs::WEIGHT_ANCHOR`).
fn inkling_weight_attr<
    T: triblespace::core::blob::encodings::tensor::TensorElement,
    const RANK: usize,
>() -> triblespace::core::attribute::Attribute<
    inlineencodings::Handle<triblespace::core::blob::encodings::tensor::Tensor<T, RANK>>,
> {
    triblespace::core::attribute::Attribute::anchored(triblespace::core::id_hex!(
        "0B51DA3E67216213871743E045590DBC"
    ))
}

/// Count native Inkling tensor leaves attached to `root` whose blobs are
/// resident in `blobs`. Returns `Ok(0)` when `root` does not use the native
/// Inkling weight attribute family, and errors if a native Inkling leaf names
/// a blob absent from `blobs`.
fn count_native_inkling_tensors(
    facts: &TribleSet,
    blobs: &impl StoreRead,
    root: Id,
) -> Result<usize> {
    use triblespace::core::blob::encodings::tensor::Tensor;
    use triblespace::core::blob::encodings::tensor::elements::{BF16, F32, NVFP4};
    let mut matched_members = BTreeSet::new();
    macro_rules! sweep {
        ($elem:ty, $rank:literal) => {{
            let attr = inkling_weight_attr::<$elem, $rank>();
            for (member, handle) in find!(
                (m: Id, h: Inline<inlineencodings::Handle<Tensor<$elem, $rank>>>),
                pattern!(facts, [
                    { root @ attrs::member: ?m },
                    { ?m @ (attr): ?h },
                ])
            ) {
                ensure!(
                    blobs
                        .contains_blob(handle)
                        .map_err(|e| anyhow::anyhow!("check inkling leaf residency: {e}"))?,
                    "native inkling member {member:X} names missing blob {}",
                    hex(&handle.raw)
                );
                matched_members.insert(member);
            }
        }};
    }
    sweep!(NVFP4, 2);
    sweep!(BF16, 0);
    sweep!(BF16, 1);
    sweep!(BF16, 2);
    sweep!(BF16, 3);
    sweep!(BF16, 4);
    sweep!(BF16, 5);
    sweep!(F32, 0);
    sweep!(F32, 1);
    sweep!(F32, 2);
    sweep!(F32, 3);
    sweep!(F32, 4);
    sweep!(F32, 5);
    Ok(matched_members.len())
}

#[derive(Debug, PartialEq)]
struct Carried {
    collection: ModelCollection,
    source_blobs: usize,
    blobs_copied: usize,
    bytes_copied: u64,
    blobs_already: usize,
    commits_appended: usize,
    old_root: Id,
    new_root: Id,
    archive: Archive,
    facts: usize,
    tensors: usize,
    projected_aliases: usize,
    carried_annotations: usize,
    sidecars_stored: usize,
}

fn parse_archive(text: &str) -> Result<Archive> {
    let handle = model_collection::parse_collection_handle(text)
        .with_context(|| format!("--archive {text:?}"))?;
    Ok(Inline::new(handle.raw))
}

fn parse_archives_file(path: &Path) -> Result<Vec<Archive>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read --archives-file {path:?}"))?;
    let mut out = Vec::new();
    for (line_no, raw) in text.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        out.push(
            parse_archive(trimmed)
                .with_context(|| format!("{path:?}: line {}", line_no + 1))?,
        );
    }
    ensure!(!out.is_empty(), "{path:?} lists no archive handles");
    Ok(out)
}

/// Carry one model from a dedicated model pile into `target`'s existing
/// `models` collection, and complete its root.
///
/// 1. Every resident blob of the source pile is put into the target through
///    the ordinary pile writer. Copying all of them, rather than walking the
///    model's facts for the handles it names, preserves every reference the
///    facts make, including ones no schema here knows about, which is what
///    makes it safe for a pile that holds one model. A blob the target already
///    holds is not appended again (the writer returns the resident handle;
///    the copy also checks first, to count). Source records other than blobs
///    (its descriptor's COMMIT) are not copied: the model joins the target's
///    collection instead.
/// 2. The model's facts are read from `archive`, its member-only root is
///    selected (`--root`, or the archive's only model root), and the root is
///    rebuilt as a COMPLETE root ([`mary::ingest::build_model_root_with`]):
///    the same members, the tokenizer from `tokenizer.json` stored as facts,
///    the configuration from `config.json` stored as facts, and the chat
///    template as a `UTF8String` blob; every other fact the old root stated
///    (its labels, whatever they are) is carried over onto the new root
///    unchanged. The old root's
///    own facts are left out of the new archive, so `models` holds one root
///    for this model; they stay in the old archive, which step 1 copied.
/// 3. That archive is appended as one COMMIT to the target's sole `models`
///    collection, signed by `key`, which its WRITE policy must admit; it is
///    never founded here. An admitted COMMIT of the same archive already
///    present is not appended again.
/// 4. The result is proven from a fresh snapshot: every source blob is
///    resident, there is still one `models` descriptor, its facts are its
///    facts before plus the new archive, the new root names all three parts
///    and every one of its tensor leaves resolves, and the old root is not a
///    root in `models`.
///
/// Every refusal (unreadable source or archive, no or several `models`, an
/// unadmitted signer, a missing asset, an ambiguous root, the old root
/// already being a root in `models`) happens before anything is written.
fn carry(target: &Path, key: &SigningKey, request: &Carry) -> Result<Carried> {
    ensure!(
        !request.archives.is_empty(),
        "at least one --archive is required"
    );
    let source = mary::persist::read_model_pile_snapshot_read_only(&request.source)
        .with_context(|| format!("open the source pile {:?} read-only", request.source))?;
    let mut stored = TribleSet::new();
    for &archive in &request.archives {
        stored += archive_facts(&source, archive, "source archive")?;
    }
    // A pile written before the anchored-attribute epoch states historical
    // attribute ids. The new archive is written in canonical spellings only.
    let projection = model_collection::project_legacy_model_attributes(&stored);
    let projected_aliases = projection.aliases_added;
    let facts = if projected_aliases == 0 {
        stored
    } else {
        mary::persist::strip_projected_legacy_attributes(&projection.facts)?.0
    };
    let old_root = match request.root {
        Some(root) => match mary::selection::select_model_root(
            &facts,
            &source,
            mary::selection::ModelSelector::Root(root),
        ) {
            Ok(selected) => selected,
            Err(_) if count_native_inkling_tensors(&facts, &source, root)? > 0 => root,
            Err(error) => return Err(error),
        },
        None => mary::selection::select_model_root(
            &facts,
            &source,
            mary::selection::ModelSelector::Only,
        )
        .context("select the archive's model root (name one with --root)")?,
    };
    let members: Vec<Id> = find!(
        (m: Id),
        pattern!(&facts, [{ old_root @ attrs::member: ?m }])
    )
    .map(|(m,)| m)
    .collect();
    ensure!(!members.is_empty(), "selected root {old_root:X} has no members");
    // The label the tokenizer is saved under: explicit --source-label, or the
    // old root's sole `source` (an annotation of the tokenizer, not identity).
    let sources: Vec<String> = find!((h,), pattern!(&facts, [{ old_root @ attrs::source: ?h }]))
        .filter_map(|(h,)| {
            source
                .get::<anybytes::View<str>, blobencodings::UTF8String>(h)
                .ok()
                .map(|v| v.to_string())
        })
        .collect();
    let source_label = match (&request.source_label, sources.as_slice()) {
        (Some(explicit), _) => explicit.clone(),
        (None, [one]) => one.clone(),
        _ => "tokenizer.json".to_owned(),
    };
    let read = |name: &str| {
        std::fs::read(request.assets.join(name))
            .with_context(|| format!("read asset {:?}", request.assets.join(name)))
    };
    let tokenizer_json = read("tokenizer.json")?;
    let config: serde_json::Value =
        serde_json::from_slice(&read("config.json")?).context("parse config.json")?;
    let template = String::from_utf8(read("chat_template.jinja")?)
        .context("chat_template.jinja is not UTF-8")?;
    let mut sidecars: Vec<(String, String)> = Vec::new();
    if request.include_sidecars {
        for &rel in SIDECAR_FILES {
            let path = request.assets.join(rel);
            if path.is_file() {
                let text = std::fs::read_to_string(&path)
                    .with_context(|| format!("read UTF-8 sidecar {path:?}"))?;
                sidecars.push((rel.to_owned(), text));
            }
        }
    }
    // Parse the tokenizer before writing anything: an unsupported one refuses here.
    mary::tokenizer::save_tokenizer_json(
        &tokenizer_json,
        &source_label,
        &mut triblespace::core::blob::MemoryBlobStore::new(),
    )
    .map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;

    let before_len = std::fs::metadata(target)?.len();

    // Pre-flight check on target BEFORE copying any blobs in batched mode,
    // preserving the "refusals write nothing" guarantee.
    let (pre_copied, pre_bytes) = if let Some(batch_bytes) = request.batch_bytes {
        ensure!(batch_bytes > 0, "--batch-mib must be positive");
        preflight_target(target, key, old_root)?;
        copy_blobs_batched(target, &source, batch_bytes)?
    } else {
        (0, 0)
    };

    let mut pile =
        Pile::open(target).map_err(|error| anyhow::anyhow!("open {target:?}: {error}"))?;
    let result = carry_open(
        &mut pile,
        key,
        &source,
        facts,
        old_root,
        members,
        &source_label,
        request.source_label.as_deref(),
        request.quantization.as_deref(),
        &tokenizer_json,
        &config,
        template,
        &sidecars,
        &request.archives,
        pre_copied,
        pre_bytes,
    );
    let close = pile
        .close()
        .map_err(|error| anyhow::anyhow!("close {target:?}: {error}"));
    let mut outcome = result?;
    close?;
    ensure!(
        std::fs::metadata(target)?.len() >= before_len,
        "the pile shrank"
    );
    outcome.projected_aliases = projected_aliases;
    Ok(outcome)
}

fn preflight_target(target: &Path, key: &SigningKey, old_root: Id) -> Result<()> {
    let before = mary::persist::read_model_pile_snapshot_read_only(target)
        .with_context(|| format!("open target {target:?} read-only for preflight"))?;
    let collection = sole(&before, model_collection::model_collection_name())?.with_context(
        || "the target has no models collection; carry joins an existing one and never founds it",
    )?;
    let signer = key.verifying_key();
    ensure!(
        collection
            .writer_is_admitted(&before, signer)
            .map_err(|error| anyhow::anyhow!("check WRITE admission: {error:?}"))?,
        "signer {} is not admitted by the WRITE policy of the models collection {}; nothing written",
        hex(&signer.to_bytes()),
        hex(&collection.handle().raw)
    );
    let held = model_collection::snapshot_model_collection_for(&before, collection)?;
    let facts_before = held.into_facts();
    ensure!(
        !exists!(pattern!(&facts_before, [{ old_root @ attrs::member: _?m }])),
        "the old member-only root {old_root:X} is already a root in the models collection {}; \
         adding its complete root would leave two roots for one model. Nothing written",
        hex(&collection.handle().raw)
    );
    Ok(())
}

/// Copy missing resident blobs from `source` to `target` in bounded lock
/// windows of at most `batch_bytes` each so concurrent writers on `target`
/// stay responsive.
fn copy_blobs_batched(
    target: &Path,
    source: &triblespace::core::repo::pile::PileSnapshot,
    batch_bytes: u64,
) -> Result<(usize, u64)> {
    use triblespace::core::blob::Blob;
    use triblespace::core::blob::encodings::UnknownBlob;
    use triblespace::core::repo::{BlobStoreList, BlobStorePut};

    let initial = mary::persist::read_model_pile_snapshot_read_only(target)
        .with_context(|| format!("open target {target:?} read-only for blob diff"))?;
    let mut missing = Vec::new();
    for info in source.blobs() {
        let info = info.map_err(|e| anyhow::anyhow!("list source blobs: {e}"))?;
        if !initial
            .contains_blob(info.handle)
            .map_err(|e| anyhow::anyhow!("check target residency: {e}"))?
        {
            missing.push(info.handle);
        }
    }
    drop(initial);
    if missing.is_empty() {
        return Ok((0, 0));
    }

    let total_missing = missing.len();
    let mut copied = 0usize;
    let mut total_bytes = 0u64;
    let mut batch_idx = 0usize;
    let mut idx = 0usize;
    while idx < total_missing {
        batch_idx += 1;
        let mut pile =
            Pile::open(target).map_err(|error| anyhow::anyhow!("open {target:?}: {error}"))?;
        pile.refresh().context("refresh target for blob batch")?;
        let snap = pile.snapshot().context("snapshot target for blob batch")?;
        let mut this_bytes = 0u64;
        let mut this_count = 0usize;
        while idx < total_missing {
            let handle = missing[idx];
            idx += 1;
            if snap
                .contains_blob(handle)
                .map_err(|e| anyhow::anyhow!("check target residency: {e}"))?
            {
                continue;
            }
            let blob: Blob<UnknownBlob> = source
                .get(handle)
                .map_err(|e| anyhow::anyhow!("read source blob {}: {e}", hex(&handle.raw)))?;
            let length = blob.bytes.len() as u64;
            let put: Inline<inlineencodings::Handle<UnknownBlob>> = pile
                .put(blob)
                .map_err(|e| anyhow::anyhow!("copy blob {}: {e}", hex(&handle.raw)))?;
            ensure!(
                put == handle,
                "blob {} changed handle when copied",
                hex(&handle.raw)
            );
            copied += 1;
            this_count += 1;
            this_bytes += length;
            total_bytes += length;
            if this_bytes >= batch_bytes {
                break;
            }
        }
        drop(snap);
        pile.close()
            .map_err(|error| anyhow::anyhow!("close {target:?} after batch {batch_idx}: {error}"))?;
        if batch_idx % 20 == 0 || idx == total_missing {
            eprintln!(
                "[carry] batch {batch_idx}: +{this_count} blobs ({:.2} GiB total, {idx}/{total_missing} checked)",
                total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        if idx < total_missing {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
    Ok((copied, total_bytes))
}

#[allow(clippy::too_many_arguments)]
fn carry_open(
    pile: &mut Pile,
    key: &SigningKey,
    source: &triblespace::core::repo::pile::PileSnapshot,
    facts: TribleSet,
    old_root: Id,
    members: Vec<Id>,
    tokenizer_source_label: &str,
    explicit_source_label: Option<&str>,
    explicit_quantization: Option<&str>,
    tokenizer_json: &[u8],
    config: &serde_json::Value,
    template: String,
    sidecars: &[(String, String)],
    source_archives: &[Archive],
    pre_copied: usize,
    pre_bytes: u64,
) -> Result<Carried> {
    use triblespace::core::blob::Blob;
    use triblespace::core::blob::encodings::UnknownBlob;
    use triblespace::core::repo::{BlobStoreList, BlobStorePut};

    pile.refresh().context("refresh the target")?;
    let before = pile.snapshot().context("freeze the target")?;
    let collection = sole(&before, model_collection::model_collection_name())?.with_context(
        || "the target has no models collection; carry joins an existing one and never founds it",
    )?;
    let signer = key.verifying_key();
    ensure!(
        collection
            .writer_is_admitted(&before, signer)
            .map_err(|error| anyhow::anyhow!("check WRITE admission: {error:?}"))?,
        "signer {} is not admitted by the WRITE policy of the models collection {}; nothing written",
        hex(&signer.to_bytes()),
        hex(&collection.handle().raw)
    );
    let held = model_collection::snapshot_model_collection_for(&before, collection)?;
    let facts_before = held.into_facts();
    let done = admitted_commits(&before, &[collection])?;
    // The old member-only root already in `models` would leave two roots for
    // one model once the complete one joins (the collection is append-only);
    // refuse before writing anything.
    ensure!(
        !exists!(pattern!(&facts_before, [{ old_root @ attrs::member: _?m }])),
        "the old member-only root {old_root:X} is already a root in the models collection {}; \
         adding its complete root would leave two roots for one model. Nothing written",
        hex(&collection.handle().raw)
    );

    // 1. Every resident source blob.
    let mut source_blobs = 0usize;
    let mut blobs_copied = pre_copied;
    let mut bytes_copied = pre_bytes;
    let mut blobs_already = 0usize;
    for info in source.blobs() {
        let info = info.map_err(|e| anyhow::anyhow!("list source blobs: {e}"))?;
        source_blobs += 1;
        if before
            .contains_blob(info.handle)
            .map_err(|e| anyhow::anyhow!("check target residency: {e}"))?
        {
            blobs_already += 1;
            continue;
        }
        let blob: Blob<UnknownBlob> = source
            .get(info.handle)
            .map_err(|e| anyhow::anyhow!("read source blob {}: {e}", hex(&info.handle.raw)))?;
        let length = blob.bytes.len() as u64;
        let put: Inline<inlineencodings::Handle<UnknownBlob>> = pile
            .put(blob)
            .map_err(|e| anyhow::anyhow!("copy blob {}: {e}", hex(&info.handle.raw)))?;
        ensure!(
            put == info.handle,
            "blob {} changed handle when copied",
            hex(&info.handle.raw)
        );
        blobs_copied += 1;
        bytes_copied += length;
    }
    blobs_already = blobs_already.saturating_sub(pre_copied);
    drop(before);

    // 2. The complete root: the old root's members and the three parts in
    // its core, and every other fact the old root stated (its labels, open
    // world: whatever they are) carried over unchanged onto the new root.
    let (annotations, mut facts): (Vec<_>, Vec<_>) = facts
        .iter()
        .copied()
        .partition(|trible| trible.e() == &old_root);
    let mut facts: TribleSet = facts.drain(..).collect();
    let tokenizer =
        mary::tokenizer::save_tokenizer_json(tokenizer_json, tokenizer_source_label, pile)
            .map_err(|e| anyhow::anyhow!("store the tokenizer: {e}"))?;
    let tokenizer_id = tokenizer.root();
    facts += tokenizer.into_facts();
    // `carry` signs its own COMMIT with the empty metadata archive, and its
    // rerun check keys on exactly that pair, so only the facts are kept here.
    let mut config_fragment = Fragment::empty();
    let config_id = mary::jsonfacts::save_json(config, pile, &mut config_fragment)
        .map_err(|e| anyhow::anyhow!("store the configuration: {e}"))?;
    facts += config_fragment.into_facts();
    let template = pile
        .put::<blobencodings::UTF8String, _>(template)
        .map_err(|e| anyhow::anyhow!("store the chat template: {e}"))?;
    let core = mary::ingest::model_root_core(
        &members,
        mary::ingest::RootParts {
            tokenizer: tokenizer_id,
            config: Some(config_id),
            chat_template: Some(template),
        },
    );
    let new_root = core.root().expect("model root");
    facts += core.into_facts();
    let mut carried_annotations = 0usize;
    let mut has_source = false;
    let mut has_quant = false;
    for trible in &annotations {
        if trible.a() == &attrs::member.id() {
            continue;
        }
        if trible.a() == &attrs::source.id() {
            has_source = true;
        }
        if trible.a() == &attrs::quantization.id() {
            has_quant = true;
        }
        let value: &Inline<triblespace::core::inline::encodings::UnknownInline> = trible.v();
        facts.insert(&triblespace::core::trible::Trible::force(
            &new_root,
            trible.a(),
            value,
        ));
        carried_annotations += 1;
    }
    if let Some(label) = explicit_source_label
        && !has_source
    {
        let h = pile
            .put::<blobencodings::UTF8String, _>(label.to_owned())
            .map_err(|e| anyhow::anyhow!("store source label: {e}"))?;
        facts += entity! { ExclusiveId::force_ref(&new_root) @ attrs::source: h }.into_facts();
        carried_annotations += 1;
    }
    if let Some(quant) = explicit_quantization
        && !has_quant
    {
        let h = pile
            .put::<blobencodings::UTF8String, _>(quant.to_owned())
            .map_err(|e| anyhow::anyhow!("store quantization label: {e}"))?;
        facts +=
            entity! { ExclusiveId::force_ref(&new_root) @ attrs::quantization: h }.into_facts();
        carried_annotations += 1;
    }
    let mut sidecars_stored = 0usize;
    for (rel, text) in sidecars {
        let text_h = pile
            .put::<blobencodings::UTF8String, _>(text.clone())
            .map_err(|e| anyhow::anyhow!("store sidecar {rel}: {e}"))?;
        let name_h = pile
            .put::<blobencodings::UTF8String, _>(rel.clone())
            .map_err(|e| anyhow::anyhow!("store sidecar name {rel}: {e}"))?;
        let doc = entity! { _ @ mary::dataset::text: text_h };
        let doc_id = doc.root().expect("document root");
        facts += doc.into_facts();
        facts += entity! { ExclusiveId::force_ref(&doc_id) @
            metadata::name: name_h,
            attrs::model_root: new_root,
        }
        .into_facts();
        sidecars_stored += 1;
    }

    // 3. One COMMIT of the archive, unless an admitted one is present.
    let archive: Archive = pile
        .put::<SimpleArchive, _>(facts.clone().to_blob())
        .map_err(|e| anyhow::anyhow!("store the model archive: {e}"))?;
    let present = done
        .get(&(collection.handle().raw, archive.raw))
        .is_some_and(|metas| metas.contains(&empty_metadata_handle()));
    let mut commits_appended = 0;
    if !present {
        let data = inlineencodings::Handle::<SimpleArchive>::to_hash(archive);
        pile.insert(CollectionRecord::Commit(CollectionCommit::sign(
            key,
            collection.handle(),
            data,
            empty_metadata_handle(),
        )))
        .map_err(|error| anyhow::anyhow!("append the models commit: {error}"))?;
        commits_appended = 1;
    }

    // 4. The proof, from a fresh observation.
    pile.refresh().context("refresh after appending")?;
    let after = pile.snapshot().context("freeze the result")?;
    for info in source.blobs() {
        let info = info.map_err(|e| anyhow::anyhow!("list source blobs: {e}"))?;
        ensure!(
            after
                .contains_blob(info.handle)
                .map_err(|e| anyhow::anyhow!("check target residency: {e}"))?,
            "source blob {} is not resident in the target",
            hex(&info.handle.raw)
        );
    }
    for &source_archive in source_archives {
        ensure!(
            after
                .contains_blob(source_archive)
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            "the source archive {} is not resident in the target",
            hex(&source_archive.raw)
        );
    }
    ensure!(
        model_collection::collections_named_in(&after, model_collection::model_collection_name())?
            == vec![collection],
        "the target no longer has exactly one models collection"
    );
    let new = model_collection::snapshot_model_collection_for(&after, collection)?;
    ensure!(
        new.support().members().any(|member| member == archive),
        "the new archive is not a member of models; rerun to complete"
    );
    ensure!(
        new.facts() == &(facts_before + facts.clone()),
        "models facts differ from its facts before plus the new archive (a concurrent write?); rerun"
    );
    let parts = mary::selection::model_root_parts(new.facts(), new_root)?;
    ensure!(
        parts.tokenizer.is_some() && parts.config.is_some() && parts.chat_template.is_some(),
        "the new root does not state all three parts"
    );
    let tensors = match mary::selection::index_keymap_for_root(new.facts(), &after, new_root) {
        Ok(index) if !index.is_empty() => index.len(),
        _ => {
            let native = count_native_inkling_tensors(new.facts(), &after, new_root)?;
            ensure!(
                native == members.len() && native > 0,
                "the new root resolves {native} native inkling tensors, expected {}",
                members.len()
            );
            native
        }
    };
    ensure!(
        !exists!(pattern!(new.facts(), [{ old_root @ attrs::member: _?m }])),
        "the old member-only root {old_root:X} is still a root in models"
    );
    Ok(Carried {
        collection,
        source_blobs,
        blobs_copied,
        bytes_copied,
        blobs_already,
        commits_appended,
        old_root,
        new_root,
        archive,
        facts: facts.len(),
        tensors,
        projected_aliases: 0,
        carried_annotations,
        sidecars_stored,
    })
}

fn main() -> Result<()> {
    let usage = "usage: model_collection_migrate <model.pile> <signing-key>\n       \
        model_collection_migrate <target.pile> <signing-key> --from <source.pile> \
        (--archive <64-hex> ... | --archives-file <path>) --assets <dir> \
        [--root <32-hex>] [--batch-mib <N>] [--source-label <text>] \
        [--quantization <text>] [--include-sidecars]";
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (pile, key, rest) = match args.as_slice() {
        [pile, key, rest @ ..] => (pile, key, rest),
        _ => bail!("{usage}"),
    };
    let key = signing_key_file::load_existing(Path::new(key))
        .with_context(|| format!("load existing signing key {key:?}"))?;
    if !rest.is_empty() {
        let mut from = None;
        let mut archives = Vec::new();
        let mut assets = None;
        let mut root = None;
        let mut batch_bytes = None;
        let mut source_label = None;
        let mut quantization = None;
        let mut include_sidecars = false;
        let mut flags = rest.iter();
        while let Some(flag) = flags.next() {
            if flag == "--include-sidecars" {
                include_sidecars = true;
                continue;
            }
            let value = flags
                .next()
                .with_context(|| format!("{flag} needs a value\n{usage}"))?;
            match flag.as_str() {
                "--from" => from = Some(Path::new(value).to_path_buf()),
                "--archive" => archives.push(parse_archive(value)?),
                "--archives-file" => archives.extend(parse_archives_file(Path::new(value))?),
                "--assets" => assets = Some(Path::new(value).to_path_buf()),
                "--root" => {
                    root = Some(Id::from_hex(value).with_context(|| format!("--root {value:?}"))?)
                }
                "--batch-mib" => {
                    let mib: u64 = value
                        .parse()
                        .with_context(|| format!("--batch-mib {value:?}"))?;
                    ensure!(mib > 0, "--batch-mib must be positive");
                    batch_bytes = Some(mib * 1024 * 1024);
                }
                "--source-label" => source_label = Some(value.clone()),
                "--quantization" => quantization = Some(value.clone()),
                other => bail!("unknown flag {other}\n{usage}"),
            }
        }
        ensure!(
            !archives.is_empty(),
            "at least one --archive or --archives-file is required\n{usage}"
        );
        let request = Carry {
            source: from.with_context(|| format!("--from is required\n{usage}"))?,
            archives,
            assets: assets.with_context(|| format!("--assets is required\n{usage}"))?,
            root,
            batch_bytes,
            source_label,
            quantization,
            include_sidecars,
        };
        let outcome = carry(Path::new(pile), &key, &request)?;
        println!(
            "models {} source_blobs {} blobs_copied {} bytes_copied {} blobs_already_resident {} \
             commits_appended {} old_root {:X} new_root {:X} archive {} facts {} tensors {} \
             projected_aliases {} carried_annotations {} sidecars_stored {}",
            hex(&outcome.collection.handle().raw),
            outcome.source_blobs,
            outcome.blobs_copied,
            outcome.bytes_copied,
            outcome.blobs_already,
            outcome.commits_appended,
            outcome.old_root,
            outcome.new_root,
            hex(&outcome.archive.raw),
            outcome.facts,
            outcome.tensors,
            outcome.projected_aliases,
            outcome.carried_annotations,
            outcome.sidecars_stored,
        );
        println!(
            "proof: every source blob resident in the target; models (one descriptor) facts == \
             its facts before + the new archive; new root states tokenizer, config and chat \
             template and indexes {} tensors with resident leaves; old root not in models",
            outcome.tensors
        );
        return Ok(());
    }
    let outcome = migrate(Path::new(pile), &key)?;
    println!(
        "models {} members {} facts {} commits_appended {} skipped_token_rows {}",
        hex(&outcome.collection.handle().raw),
        outcome.members,
        outcome.facts,
        outcome.commits_appended,
        outcome.skipped_token_rows
    );
    println!(
        "proof: models facts == its facts before + union of {LEGACY_GRAPH} and {LEGACY_BUNDLES} archives \
         (old collections unchanged), members exact, one descriptor, loader agrees"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use triblespace::core::collection::{AdmissionPolicy, CollectionPolicy};

    struct TempPile(PathBuf);
    impl TempPile {
        fn new(label: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "model-collection-migrate-{label}-{}-{nanos}.pile",
                std::process::id()
            ));
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .unwrap();
            Self(path)
        }
    }
    impl Drop for TempPile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn policy(key: &SigningKey) -> CollectionPolicy {
        CollectionPolicy::new(
            AdmissionPolicy::direct(key.verifying_key()),
            AdmissionPolicy::direct(key.verifying_key()),
        )
    }

    /// One model root whose facts name blobs (a stand-in for tensor leaves).
    fn model(label: &str) -> Fragment {
        entity! { _ @ mary::format::attrs::kind: "probe-model",
        metadata::name: label.to_owned(), mary::format::attrs::source: format!("{label} tensor bytes") }
    }

    fn write_graph(pile: &mut Pile, key: &SigningKey, fragments: Vec<Fragment>) {
        let graph = pile.collection(LEGACY_GRAPH, policy(key)).unwrap();
        for fragment in fragments {
            pile.commit(graph, key, fragment).unwrap();
        }
    }

    /// The retired bundle writer, reproduced: H is the canonical archive of
    /// the model's facts, the COMMIT data is a one-row token naming it.
    fn write_bundle(pile: &mut Pile, key: &SigningKey, fragment: Fragment) -> (Id, Archive) {
        let bundles = pile.collection(LEGACY_BUNDLES, policy(key)).unwrap();
        let root = fragment.root().unwrap();
        let (_, facts, metafacts, blobs) = fragment.into_parts();
        let mut token = Fragment::empty();
        token.blobs_mut().union(blobs);
        let h = token.put::<SimpleArchive, _>(facts.to_blob());
        token += entity! { ExclusiveId::force_ref(&root) @ metadata::archive: h };
        *token.metafacts_mut() += metafacts;
        pile.commit(bundles, key, token).unwrap();
        (root, h)
    }

    fn old_facts(path: &Path) -> TribleSet {
        let mut pile = Pile::open(path).unwrap();
        let facts = plan(&pile.snapshot().unwrap()).unwrap().facts;
        pile.close().unwrap();
        facts
    }

    fn run(
        label: &str,
        build: impl FnOnce(&mut Pile, &SigningKey),
    ) -> (TempPile, Outcome, TribleSet, Vec<u8>) {
        let path = TempPile::new(label);
        let author = SigningKey::from_bytes(&[0x51; 32]);
        let mut pile = Pile::open(&path.0).unwrap();
        build(&mut pile, &author);
        pile.close().unwrap();
        let before = std::fs::read(&path.0).unwrap();
        let facts = old_facts(&path.0);
        // The founded `models` takes the old collections' policy, so their
        // own writer migrates.
        let outcome = migrate(&path.0, &author).unwrap();
        let after = std::fs::read(&path.0).unwrap();
        assert!(
            after.len() > before.len() && after.starts_with(&before),
            "append-only: the old bytes are a prefix"
        );
        // A second run appends nothing and proves the same.
        let again = migrate(&path.0, &author).unwrap();
        assert_eq!(again.commits_appended, 0);
        assert_eq!(std::fs::read(&path.0).unwrap(), after);
        (path, outcome, facts, before)
    }

    fn loaded(path: &Path) -> mary::persist::ModelPileSource {
        mary::persist::read_model_pile(path).unwrap()
    }

    #[test]
    fn graph_pile_members_become_models_members() {
        let (a, b) = (model("alpha"), model("tokenizer"));
        let roots = [a.root().unwrap(), b.root().unwrap()];
        let archives: BTreeSet<Archive> = [&a, &b]
            .iter()
            .map(|f| f.facts().clone().to_blob().get_handle())
            .collect();
        let (path, outcome, facts, _) =
            run("graph", |pile, key| write_graph(pile, key, vec![a, b]));
        assert_eq!((outcome.members, outcome.commits_appended), (2, 2));
        let source = loaded(&path.0);
        assert_eq!(source.facts, facts);
        let mut pile = Pile::open(&path.0).unwrap();
        let snap = pile.snapshot().unwrap();
        let members: BTreeSet<Archive> =
            model_collection::snapshot_model_collection_for(&snap, outcome.collection)
                .unwrap()
                .support()
                .members()
                .collect();
        assert_eq!(
            members, archives,
            "the graph's own archives, not re-encoded ones"
        );
        // Founded with the old graph's READ/WRITE policy, never the migrator's key.
        let graph = sole(&snap, LEGACY_GRAPH).unwrap().unwrap();
        assert_eq!(
            outcome.collection.policy(&snap).unwrap().fragment().facts(),
            graph.policy(&snap).unwrap().fragment().facts()
        );
        for root in roots {
            assert!(
                source.facts.iter().any(|t| t.e() == &root),
                "model identity {root:X} kept"
            );
        }
        drop(snap);
        pile.close().unwrap();
    }

    #[test]
    fn bundle_archive_itself_becomes_the_member() {
        let fragment = model("bundled");
        let mut h = None;
        let (path, outcome, facts, _) = run("bundle", |pile, key| {
            h = Some(write_bundle(pile, key, fragment))
        });
        let (root, h) = h.unwrap();
        assert_eq!(outcome.members, 1);
        let mut pile = Pile::open(&path.0).unwrap();
        let snap = pile.snapshot().unwrap();
        let new =
            model_collection::snapshot_model_collection_for(&snap, outcome.collection).unwrap();
        assert_eq!(new.support().members().collect::<Vec<_>>(), vec![h]);
        assert_eq!(new.complete_image(), Some(h));
        assert!(
            new.facts().iter().all(|t| t.a() != &metadata::archive.id()),
            "no token row survives"
        );
        assert_eq!(new.facts(), &facts);
        assert!(facts.iter().any(|t| t.e() == &root));
        drop(new);
        drop(snap);
        pile.close().unwrap();
        assert_eq!(loaded(&path.0).facts, facts);
    }

    #[test]
    fn mixed_pile_unions_both_shapes() {
        let (weights, tokenizer) = (model("weights"), model("tokenizer"));
        let mut h = None;
        let (path, outcome, facts, _) = run("mixed", |pile, key| {
            h = Some(write_bundle(pile, key, weights));
            write_graph(pile, key, vec![tokenizer]);
        });
        assert_eq!(outcome.members, 2);
        assert!(facts.len() > 0);
        let source = loaded(&path.0);
        assert_eq!(source.facts, facts);
        assert_eq!(source.collection, outcome.collection);
        let mut pile = Pile::open(&path.0).unwrap();
        let snap = pile.snapshot().unwrap();
        let members: Vec<Archive> =
            model_collection::snapshot_model_collection_for(&snap, outcome.collection)
                .unwrap()
                .support()
                .members()
                .collect();
        assert!(members.contains(&h.unwrap().1));
        drop(snap);
        pile.close().unwrap();
    }

    #[test]
    fn refusals_append_nothing() {
        let key = SigningKey::from_bytes(&[0x53; 32]);
        // Nothing to migrate.
        let empty = TempPile::new("empty");
        assert!(
            migrate(&empty.0, &key)
                .unwrap_err()
                .to_string()
                .contains("nothing to migrate")
        );
        assert_eq!(std::fs::metadata(&empty.0).unwrap().len(), 0);
        // Old graph and bundles under different policies: no policy to found with.
        let split = TempPile::new("split-policy");
        let other = SigningKey::from_bytes(&[0x56; 32]);
        let mut pile = Pile::open(&split.0).unwrap();
        write_graph(&mut pile, &key, vec![model("graph")]);
        write_bundle(&mut pile, &other, model("bundle"));
        pile.close().unwrap();
        let before = std::fs::read(&split.0).unwrap();
        assert!(
            format!("{:#}", migrate(&split.0, &key).unwrap_err())
                .contains("different READ/WRITE policies")
        );
        assert_eq!(std::fs::read(&split.0).unwrap(), before);
        // A signer the old policy does not admit founds nothing.
        let stranger = SigningKey::from_bytes(&[0x57; 32]);
        let lone = TempPile::new("stranger");
        let mut pile = Pile::open(&lone.0).unwrap();
        write_graph(&mut pile, &key, vec![model("graph")]);
        pile.close().unwrap();
        let before = std::fs::read(&lone.0).unwrap();
        assert!(format!("{:#}", migrate(&lone.0, &stranger).unwrap_err()).contains("not admitted"));
        assert_eq!(std::fs::read(&lone.0).unwrap(), before);
        // A bundle whose archive states a second root with the token root's
        // source and quantization: only the token told them apart.
        let twin = TempPile::new("two-roots");
        let mut named = entity! { _ @ attrs::kind: "probe-model",
        attrs::source: "nvidia/personaplex-7b-v1", attrs::quantization: "native",
        metadata::name: "named" };
        let named_root = named.root().unwrap();
        named += entity! { _ @ attrs::kind: "probe-model",
        attrs::source: "nvidia/personaplex-7b-v1", attrs::quantization: "native",
        metadata::name: "ambient" };
        let (_, facts, metafacts, blobs) = named.into_parts();
        let named = Fragment::rooted_from_parts(named_root, facts, metafacts, blobs);
        let mut pile = Pile::open(&twin.0).unwrap();
        write_bundle(&mut pile, &key, named);
        pile.close().unwrap();
        let before = std::fs::read(&twin.0).unwrap();
        let error = format!("{:#}", migrate(&twin.0, &key).unwrap_err());
        assert!(
            error.contains("ambiguous") && error.contains("Refusing before writing"),
            "{error}"
        );
        assert_eq!(std::fs::read(&twin.0).unwrap(), before);
        // An existing models collection whose WRITE policy does not admit the signer.
        let foreign = TempPile::new("foreign");
        let owner = SigningKey::from_bytes(&[0x54; 32]);
        let mut pile = Pile::open(&foreign.0).unwrap();
        write_graph(&mut pile, &key, vec![model("old")]);
        let models = pile
            .collection(model_collection::model_collection_name(), policy(&owner))
            .unwrap();
        pile.commit(models, &owner, model("voice")).unwrap();
        pile.close().unwrap();
        let before = std::fs::read(&foreign.0).unwrap();
        assert!(format!("{:#}", migrate(&foreign.0, &key).unwrap_err()).contains("not admitted"));
        assert_eq!(std::fs::read(&foreign.0).unwrap(), before);
    }

    /// A working pile's `models` collection with unrelated members gains the
    /// old archives under its own descriptor; nothing else in it moves.
    #[test]
    fn existing_models_collection_gains_the_archives_under_its_own_descriptor() {
        let path = TempPile::new("existing-models");
        let owner = SigningKey::from_bytes(&[0x55; 32]);
        let (breeze, voxtral) = (model("breeze"), model("voxtral"));
        let unrelated: BTreeSet<Archive> = [&breeze, &voxtral]
            .iter()
            .map(|f| f.facts().clone().to_blob().get_handle())
            .collect();
        let mut pile = Pile::open(&path.0).unwrap();
        let models = pile
            .collection(model_collection::model_collection_name(), policy(&owner))
            .unwrap();
        pile.commit(models, &owner, breeze).unwrap();
        pile.commit(models, &owner, voxtral).unwrap();
        let (_, h) = write_bundle(&mut pile, &owner, model("bundled"));
        let tokenizer = model("tokenizer");
        let graph_member: Archive = tokenizer.facts().clone().to_blob().get_handle();
        write_graph(&mut pile, &owner, vec![tokenizer]);
        let snap = pile.snapshot().unwrap();
        let facts_before = model_collection::snapshot_model_collection_for(&snap, models)
            .unwrap()
            .facts()
            .clone();
        drop(snap);
        pile.close().unwrap();
        let old = old_facts(&path.0);
        let bytes_before = std::fs::read(&path.0).unwrap();

        let outcome = migrate(&path.0, &owner).unwrap();
        assert_eq!(outcome.collection, models, "joined, not founded");
        assert_eq!((outcome.members, outcome.commits_appended), (4, 2));
        let bytes_after = std::fs::read(&path.0).unwrap();
        assert!(bytes_after.starts_with(&bytes_before));
        let mut pile = Pile::open(&path.0).unwrap();
        let snap = pile.snapshot().unwrap();
        assert_eq!(
            model_collection::collections_named_in(
                &snap,
                model_collection::model_collection_name()
            )
            .unwrap(),
            vec![models],
            "no second models descriptor"
        );
        let new = model_collection::snapshot_model_collection_for(&snap, models).unwrap();
        let members: BTreeSet<Archive> = new.support().members().collect();
        let expected: BTreeSet<Archive> =
            unrelated.iter().copied().chain([h, graph_member]).collect();
        assert_eq!(members, expected);
        assert_eq!(new.facts(), &(facts_before + old.clone()));
        drop(new);
        drop(snap);
        pile.close().unwrap();
        let source = loaded(&path.0);
        assert_eq!(source.collection, models);
        assert!(
            old.iter().all(|t| source.facts.contains(t)),
            "every old fact is read"
        );
        let again = migrate(&path.0, &owner).unwrap();
        assert_eq!(again.commits_appended, 0);
        assert_eq!(std::fs::read(&path.0).unwrap(), bytes_after);
    }

    /// Open world: a token row other than `metadata::archive` is skipped and
    /// counted, and the archive it sits beside still migrates.
    #[test]
    fn bundle_token_with_an_extra_row_migrates() {
        let path = TempPile::new("extra-row");
        let key = SigningKey::from_bytes(&[0x58; 32]);
        let fragment = model("bundled");
        let root = fragment.root().unwrap();
        let (_, facts, metafacts, blobs) = fragment.into_parts();
        let mut token = Fragment::empty();
        token.blobs_mut().union(blobs);
        let h = token.put::<SimpleArchive, _>(facts.clone().to_blob());
        token += entity! { ExclusiveId::force_ref(&root) @ metadata::archive: h,
        metadata::name: "an annotation the old writer never made" };
        *token.metafacts_mut() += metafacts;
        let mut pile = Pile::open(&path.0).unwrap();
        let bundles = pile.collection(LEGACY_BUNDLES, policy(&key)).unwrap();
        pile.commit(bundles, &key, token).unwrap();
        pile.close().unwrap();
        let outcome = migrate(&path.0, &key).unwrap();
        assert_eq!((outcome.members, outcome.skipped_token_rows), (1, 1));
        assert_eq!(
            loaded(&path.0).facts,
            model_collection::project_legacy_model_attributes(&facts).facts
        );
    }

    /// Commits by writers the policy does not admit neither count as already
    /// present nor carry metadata.
    #[test]
    fn unadmitted_commits_are_not_counted() {
        let path = TempPile::new("unadmitted");
        let owner = SigningKey::from_bytes(&[0x59; 32]);
        let outsider = SigningKey::from_bytes(&[0x5a; 32]);
        let mut pile = Pile::open(&path.0).unwrap();
        let graph = pile.collection(LEGACY_GRAPH, policy(&owner)).unwrap();
        let commit = pile.commit(graph, &owner, model("weights")).unwrap();
        let models = pile
            .collection(model_collection::model_collection_name(), policy(&owner))
            .unwrap();
        // An outsider claims the member is already in models (same metadata),
        // and attaches other metadata to it in the old graph.
        for (collection, meta) in [
            (models, commit.metadata()),
            (graph, empty_metadata_handle()),
        ] {
            pile.insert(CollectionRecord::Commit(CollectionCommit::sign(
                &outsider,
                collection.handle(),
                commit.data(),
                meta,
            )))
            .unwrap();
        }
        pile.close().unwrap();
        let outcome = migrate(&path.0, &owner).unwrap();
        assert_eq!(outcome.collection, models);
        assert_eq!(
            (outcome.members, outcome.commits_appended),
            (1, 1),
            "one admitted pair"
        );
    }

    const CARRY_TOKENIZER: &str = r###"{"version": "1.0", "added_tokens": [
        {"id": 3, "content": "<embedding>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
      "normalizer": null, "pre_tokenizer": {"type": "BertPreTokenizer"},
      "post_processor": {"type": "TemplateProcessing",
        "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "<embedding>", "type_id": 0}}],
        "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
        "special_tokens": {"<embedding>": {"id": "<embedding>", "ids": [3], "tokens": ["<embedding>"]}}},
      "decoder": null,
      "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100, "vocab": {"[UNK]": 0, "a": 1, "b": 2}}}"###;

    /// A dedicated source pile with one member-only model in a graph
    /// collection; returns its archive handle and root.
    fn carry_source(path: &Path, key: &SigningKey) -> (Archive, Id) {
        let mut pile = Pile::open(path).unwrap();
        let leaf = mary::format::put_raw(&mut pile, &[1.0, 2.0, 3.0], &[3]).unwrap();
        let leaf_id = leaf.root().unwrap();
        let mut facts = leaf;
        let kind = pile
            .put::<blobencodings::UTF8String, _>("vector".to_owned())
            .unwrap();
        let name = pile
            .put::<blobencodings::UTF8String, _>("w.bias".to_owned())
            .unwrap();
        let module =
            entity! { _ @ attrs::kind: kind, attrs::safetensor_path: name, attrs::weight: leaf_id };
        let members = vec![module.root().unwrap()];
        facts += module;
        let root = mary::ingest::build_model_root(
            &mut pile,
            "org/carry",
            "native",
            members,
            facts,
            &["model.safetensors".into()],
        )
        .unwrap();
        let root_id = root.root().unwrap();
        let (_, facts, _, _) = root.into_parts();
        let archive: Archive = facts.clone().to_blob().get_handle();
        // An unrelated blob no fact names: carried anyway.
        pile.put::<blobencodings::UTF8String, _>("unreferenced".to_owned())
            .unwrap();
        let graph = pile.collection(LEGACY_GRAPH, policy(key)).unwrap();
        pile.commit(graph, key, Fragment::rooted(root_id, facts))
            .unwrap();
        pile.close().unwrap();
        (archive, root_id)
    }

    fn carry_assets(label: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "model-collection-carry-{label}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), CARRY_TOKENIZER).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"hidden_size": 4, "eps": 1e-06}"#,
        )
        .unwrap();
        std::fs::write(dir.join("chat_template.jinja"), "{{ messages }}\n").unwrap();
        dir
    }

    #[test]
    fn carry_copies_every_blob_and_completes_the_root_in_the_target_models() {
        let source = TempPile::new("carry-source");
        let target = TempPile::new("carry-target");
        let author = SigningKey::from_bytes(&[0x61; 32]);
        let operator = SigningKey::from_bytes(&[0x62; 32]);
        let (archive, old_root) = carry_source(&source.0, &author);
        // The target's models collection, admitting the operator, with another model in it.
        let mut pile = Pile::open(&target.0).unwrap();
        let models = pile.collection("models", policy(&operator)).unwrap();
        pile.commit(models, &operator, model("resident")).unwrap();
        pile.close().unwrap();
        let assets = carry_assets("ok");
        let request = Carry {
            source: source.0.clone(),
            archives: vec![archive],
            assets: assets.clone(),
            root: None,
            batch_bytes: None,
            source_label: None,
            quantization: None,
            include_sidecars: false,
        };
        let source_bytes = std::fs::read(&source.0).unwrap();

        let outcome = carry(&target.0, &operator, &request).unwrap();
        assert_eq!(
            std::fs::read(&source.0).unwrap(),
            source_bytes,
            "the source is never written"
        );
        assert_eq!(outcome.collection, models);
        assert_eq!(outcome.commits_appended, 1);
        assert_eq!(outcome.old_root, old_root);
        assert_ne!(outcome.new_root, old_root);
        assert_eq!(outcome.tensors, 1);
        assert!(
            outcome.blobs_copied > 0
                && outcome.blobs_copied == outcome.source_blobs - outcome.blobs_already
        );
        let after = std::fs::read(&target.0).unwrap();

        // The ordinary reader sees one complete root for the model, with its parts.
        let loaded = mary::persist::read_model_pile(&target.0).unwrap();
        assert_eq!(loaded.collection, models);
        let parts = mary::selection::model_root_parts(&loaded.facts, outcome.new_root).unwrap();
        let config =
            mary::jsonfacts::load_json(&loaded.facts, &loaded.store, parts.config.unwrap())
                .unwrap();
        assert_eq!(config, serde_json::json!({"hidden_size": 4, "eps": 1e-06}));
        let template: anybytes::View<str> = loaded.store.get(parts.chat_template.unwrap()).unwrap();
        assert_eq!(&*template, "{{ messages }}\n");
        assert!(parts.tokenizer.is_some());
        let roots = mary::selection::select_model_roots(
            &loaded.facts,
            &loaded.store,
            mary::selection::ModelSelector::Source {
                source: "org/carry",
                quantization: "native",
            },
        )
        .unwrap();
        assert_eq!(roots, vec![outcome.new_root], "one root for the model");

        // A rerun copies nothing, appends nothing, and proves the same.
        let again = carry(&target.0, &operator, &request).unwrap();
        assert_eq!((again.blobs_copied, again.commits_appended), (0, 0));
        assert_eq!(again.new_root, outcome.new_root);
        assert_eq!(std::fs::read(&target.0).unwrap(), after);

        // Refusals write nothing: an unadmitted signer, a target without models.
        assert!(carry(&target.0, &author, &request).is_err());
        assert_eq!(std::fs::read(&target.0).unwrap(), after);
        // A target whose models already holds the old member-only root.
        let doubled = TempPile::new("carry-doubled");
        let mut pile = Pile::open(&doubled.0).unwrap();
        let models = pile.collection("models", policy(&operator)).unwrap();
        let old = mary::persist::read_model_pile_snapshot_read_only(&source.0).unwrap();
        let old: TribleSet = old.get::<TribleSet, SimpleArchive>(archive).unwrap();
        pile.commit(models, &operator, Fragment::rooted(old_root, old))
            .unwrap();
        pile.close().unwrap();
        let doubled_bytes = std::fs::read(&doubled.0).unwrap();
        let refused = carry(&doubled.0, &operator, &request)
            .unwrap_err()
            .to_string();
        assert!(refused.contains("already a root"), "{refused}");
        assert_eq!(std::fs::read(&doubled.0).unwrap(), doubled_bytes);
        let bare = TempPile::new("carry-bare");
        assert!(carry(&bare.0, &operator, &request).is_err());
        assert_eq!(std::fs::metadata(&bare.0).unwrap().len(), 0);
        let _ = std::fs::remove_dir_all(assets);
    }

    #[test]
    fn carry_multi_archive_native_inkling_batched_with_sidecars_and_idempotent_rerun() {
        use triblespace::core::blob::encodings::tensor::{
            elements::{BF16, NVFP4},
            tensor_blob,
        };

        let source = TempPile::new("carry-inkling-src");
        let target = TempPile::new("carry-inkling-dst");
        let operator = SigningKey::from_bytes(&[0x71; 32]);

        // Build a synthetic native Inkling source split across two SimpleArchive blobs:
        // archive 1 holds a dense BF16 leaf + an NVFP4 expert leaf; archive 2 holds the root.
        let mut sp = Pile::open(&source.0).unwrap();
        let dense_blob =
            tensor_blob::<BF16, 1>([4], anybytes::Bytes::from_source(vec![0u8; 8])).unwrap();
        let dense_h = sp.put(dense_blob).unwrap();
        let dense_name = sp
            .put::<blobencodings::UTF8String, _>("model.llm.norm.weight".to_owned())
            .unwrap();
        let w_bf16_1 = inkling_weight_attr::<BF16, 1>();
        let dense_ent = entity! { _ @ (w_bf16_1): dense_h, metadata::name: dense_name };
        let dense_id = dense_ent.root().unwrap();

        // NVFP4 rank-2 [16, 16]: 256 elems -> 128 code bytes + 16 scale bytes + 4 global scale bytes = 148 bytes.
        let exp_blob =
            tensor_blob::<NVFP4, 2>([16, 16], anybytes::Bytes::from_source(vec![0u8; 148]))
                .unwrap();
        let exp_h = sp.put(exp_blob).unwrap();
        let exp_name = sp
            .put::<blobencodings::UTF8String, _>("model.llm.layers.1.mlp.w13_dn.weight".to_owned())
            .unwrap();
        let w_nvfp4_2 = inkling_weight_attr::<NVFP4, 2>();
        let exp_ent = entity! { _ @ (w_nvfp4_2): exp_h, metadata::name: exp_name };
        let exp_id = exp_ent.root().unwrap();

        let mut leaf_facts = TribleSet::new();
        leaf_facts += dense_ent.into_facts();
        leaf_facts += exp_ent.into_facts();
        let arch1: Archive = sp.put::<SimpleArchive, _>(leaf_facts.to_blob()).unwrap();

        let model_name_h = sp
            .put::<blobencodings::UTF8String, _>("inkling-small".to_owned())
            .unwrap();
        let members = vec![dense_id, exp_id];
        let root_frag = entity! { _ @ attrs::member*: &members, attrs::model_name: model_name_h };
        let old_root = root_frag.root().unwrap();
        let arch2: Archive = sp
            .put::<SimpleArchive, _>(root_frag.into_facts().to_blob())
            .unwrap();
        sp.close().unwrap();

        // Target has an existing `models` collection.
        let mut tp = Pile::open(&target.0).unwrap();
        let models = tp.collection("models", policy(&operator)).unwrap();
        tp.commit(models, &operator, model("resident-mini")).unwrap();
        tp.close().unwrap();

        // Assets dir with sidecars including tiktoken/tokenizer.model.
        let assets = carry_assets("inkling");
        std::fs::write(assets.join("hf_quant_config.json"), r#"{"group_size": 16}"#).unwrap();
        std::fs::create_dir_all(assets.join("tiktoken")).unwrap();
        std::fs::write(assets.join("tiktoken/tokenizer.model"), "IQ== 0\n").unwrap();

        let request = Carry {
            source: source.0.clone(),
            archives: vec![arch1, arch2],
            assets: assets.clone(),
            root: Some(old_root),
            batch_bytes: Some(64), // force multiple lock-yielding batches
            source_label: Some("thinkingmachines/inkling-small-nvfp4".to_owned()),
            quantization: Some("nvfp4".to_owned()),
            include_sidecars: true,
        };

        let outcome = carry(&target.0, &operator, &request).unwrap();
        assert_eq!(outcome.collection, models);
        assert_eq!(outcome.commits_appended, 1);
        assert_eq!(outcome.tensors, 2);
        assert_eq!(outcome.sidecars_stored, 2);
        assert_ne!(outcome.new_root, old_root);

        // Verify readback: config, tokenizer, chat_template, source/quant labels, and sidecars.
        let loaded = mary::persist::read_model_pile(&target.0).unwrap();
        let parts = mary::selection::model_root_parts(&loaded.facts, outcome.new_root).unwrap();
        assert!(
            parts.tokenizer.is_some() && parts.config.is_some() && parts.chat_template.is_some()
        );
        let sidecar_names: BTreeSet<String> = find!(
            (doc: Id, nh: Inline<inlineencodings::Handle<blobencodings::UTF8String>>),
            pattern!(&loaded.facts, [{ ?doc @
                attrs::model_root: outcome.new_root,
                metadata::name: ?nh,
                mary::dataset::text: _?th,
            }])
        )
        .map(|(_, nh)| loaded.store.get::<anybytes::View<str>, _>(nh).unwrap().to_string())
        .collect();
        assert_eq!(
            sidecar_names,
            BTreeSet::from([
                "hf_quant_config.json".to_owned(),
                "tiktoken/tokenizer.model".to_owned(),
            ])
        );

        // Idempotent rerun writes zero blobs and zero commits.
        let before_rerun = std::fs::read(&target.0).unwrap();
        let again = carry(&target.0, &operator, &request).unwrap();
        assert_eq!((again.blobs_copied, again.commits_appended), (0, 0));
        assert_eq!(again.new_root, outcome.new_root);
        assert_eq!(std::fs::read(&target.0).unwrap(), before_rerun);
        let _ = std::fs::remove_dir_all(assets);
    }
}
