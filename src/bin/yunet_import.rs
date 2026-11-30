//! Explicit destination and key only: never derives a write target from PILE.
use clap::Parser;
use std::path::PathBuf;
use triblespace::prelude::*;
#[derive(Parser)]
struct Args {
    #[arg(long)]
    onnx: PathBuf,
    #[arg(long)]
    pile: PathBuf,
    /// Existing TribleSpace signing-key file (private, 64 hex seed characters).
    #[arg(long)]
    key: PathBuf,
}
fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let signer = triblespace::core::signing_key_file::load_existing(&args.key)?;
    let bytes = std::fs::read(args.onnx)?;
    let mut pile = Pile::open(&args.pile)?;
    let result = (|| {
        pile.refresh()?;
        // Resolve writer admission BEFORE even writing content-addressed blobs.
        let collection = mary::model_collection::model_collection_or_create(&mut pile, &signer)?;
        let fragment = mary::models::yunet::import::ingest(&bytes, &mut pile)?;
        let root = fragment.root().expect("model root");
        use triblespace::core::collection::CollectionStoreExt;
        pile.commit(collection, &signer, fragment)?;
        println!("model_root {root:X}");
        Ok::<_, anyhow::Error>(())
    })();
    let close = pile.close();
    result?;
    close?;
    Ok(())
}
