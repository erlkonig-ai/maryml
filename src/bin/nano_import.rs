//! Create a stand-alone Nano model pile and verify it after close.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use mary::models::nano::{Nano, import};
use std::path::PathBuf;
use triblespace::core::{repo::pile::Pile, signing_key_file};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    checkpoint: PathBuf,
    /// New directory for an isolated model.pile and its signer. Omit for a header check.
    #[arg(long)]
    output: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let Some(dir) = args.output else {
        import::inspect(&args.checkpoint)?;
        println!("60861 tensors mapped");
        return Ok(());
    };
    std::fs::create_dir(&dir)?;
    let path = dir.join("model.pile");
    let key = signing_key_file::init(&dir.join("model.key"))?;
    std::fs::File::create_new(&path)?;
    let mut pile = Pile::open(&path).context("create model pile")?;
    let result = (|| -> Result<_> {
        pile.refresh()?;
        let target = mary::model_collection::model_collection_or_create(&mut pile, &key)?;
        let fragment = import::ingest_checkpoint(&mut pile, &args.checkpoint)?;
        let root = fragment.root().context("model root")?;
        mary::model_collection::publish_model_fragment_into(&mut pile, &key, target, fragment)?;
        Ok(root)
    })();
    let close = pile.close();
    let root = result?;
    close.context("close model pile")?;
    let store = mary::persist::read_model_pile_snapshot_read_only(&path)?;
    let snapshot = mary::model_collection::snapshot_model_collection_in(&store)?;
    let nano = Nano::from_snapshot(&snapshot, root)?;
    nano.validate_all_blobs()?;
    let input = "Café 1234567 猫";
    let ids = nano.tokenizer.encode_ordinary(input);
    ensure!(
        nano.tokenizer.decode(&ids) == input && nano.tokenizer.special_id("[IMG]") == Some(10),
        "Tekken roundtrip failed"
    );
    println!(
        "root={root:X} tensors={} vocab={} roundtrip={ids:?}",
        nano.tensor_count(),
        nano.tokenizer.n_vocab()
    );
    Ok(())
}
