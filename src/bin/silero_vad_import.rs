//! Import the one pinned upstream Silero VAD v5 ONNX graph into a standalone pile.
use anyhow::Context;
use clap::Parser;
use ed25519_dalek::SigningKey;
use std::path::PathBuf;
use triblespace::prelude::*;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    onnx: PathBuf,
    #[arg(long)]
    pile: PathBuf,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    anyhow::ensure!(
        !args.pile.exists(),
        "refusing to append to existing pile {}",
        args.pile.display()
    );
    let bytes = std::fs::read(&args.onnx)?;
    let signer = SigningKey::from_bytes(&[0x53; 32]);
    std::fs::File::create(&args.pile)?;
    let mut pile = Pile::open(&args.pile)?;
    let result = (|| {
        let fragment = mary::models::silero_vad::import::ingest_onnx(&bytes, &mut pile)?;
        let root = fragment.root().context("Silero model root missing")?;
        mary::model_collection::publish_model_fragment(&mut pile, &signer, fragment)?;
        println!("model_root {root:X}");
        Ok::<_, anyhow::Error>(())
    })();
    let close = pile.close();
    result?;
    close?;
    Ok(())
}
