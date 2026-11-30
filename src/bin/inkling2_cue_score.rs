//! Conditional scoring of fixed synthetic text and images. Never samples tokens.
use anyhow::{anyhow, ensure, Result};
use image::{Rgb, RgbImage};
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::{
    chat::{check_template, ChatCodec, Effort, History, ImagePart, Marker, Message, Part, Tools},
    layout::{self, Precisions},
    pile::MiniRoot,
    session::{Logits, MiniModel, MiniSession, Rows},
    vision_input::{preprocess, Geometry, ImageTokens, Pixels, Raster},
    Inkling2LoopConfig,
};
use serde_json::json;
use std::{path::Path, sync::Arc};
use triblespace::prelude::Id;

const SYSTEM: &str = "Report the side of the object named in the latest instruction. Answer with exactly left or right, in lowercase, without punctuation.";
const SIDES: [&str; 2] = ["left", "right"];
const COLORS: [&str; 2] = ["red", "blue"];

#[path = "inkling2_cue_score/two_view.rs"]
mod two_view;

fn fixture(swapped: bool) -> RgbImage {
    // Entire objects are translated, retaining shape, colour and vertical position.
    RgbImage::from_fn(320, 200, |x, y| {
        let (red, blue) = if swapped { (240, 80) } else { (80, 240) };
        let dx = x as i32 - blue;
        let dy = y as i32 - 100;
        if (x as i32 - red).abs() < 32 && (y as i32 - 100).abs() < 32 {
            Rgb([255, 0, 0])
        } else if dx * dx + dy * dy < 32 * 32 {
            Rgb([0, 0, 255])
        } else {
            Rgb([240, 240, 240])
        }
    })
}
fn image(g: Geometry, rgb: &RgbImage) -> Result<ImageTokens> {
    preprocess(
        g,
        Raster {
            width: 320,
            height: 200,
            pixels: Pixels::Rgb8(rgb.as_raw()),
        },
    )
    .map_err(|e| anyhow!(e))
}
fn correct(swapped: bool, color: usize) -> usize {
    color ^ usize::from(swapped)
}
fn history(part: ImagePart, swapped: bool, first: usize, stage: &str) -> History {
    let mut messages = vec![Message::UserParts(vec![
        Part::Image(part),
        Part::Text(format!("Look at the {} one.", COLORS[first])),
    ])];
    if stage != "direct" {
        // Supplied ground truth, not a generated answer. The hold control has
        // the identical predecessor as reversal and changes only the new cue.
        messages.push(Message::Assistant {
            reasoning: String::new(),
            answer: SIDES[correct(swapped, first)].into(),
            tool_calls: vec![],
        });
        let next = if stage == "reverse" { 1 - first } else { first };
        messages.push(Message::User(format!(
            "Now look at the {} one.",
            COLORS[next]
        )));
    }
    History {
        system: SYSTEM.into(),
        rendered_opening: None,
        messages,
    }
}
// CPU scalar reduction of returned logits is measurement, not model arithmetic.
fn logp(logits: &Logits, id: u32) -> Result<f64> {
    let row = logits.last();
    ensure!(
        !row.is_empty() && row.iter().all(|x| x.is_finite()),
        "invalid logits"
    );
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z = max
        + row
            .iter()
            .map(|&x| (x as f64 - max).exp())
            .sum::<f64>()
            .ln();
    Ok(*row
        .get(id as usize)
        .ok_or_else(|| anyhow!("answer id outside logits"))? as f64
        - z)
}
fn score(base: &MiniSession, initial: &Logits, ids: &[u32]) -> Result<Vec<f64>> {
    let mut session = base.fork()?;
    let mut logits = initial.clone();
    let mut probs = Vec::with_capacity(ids.len());
    for (i, &id) in ids.iter().enumerate() {
        probs.push(logp(&logits, id)?);
        if i + 1 < ids.len() {
            logits = session.append(&[id], Rows::Last)?;
        }
    }
    Ok(probs)
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() >= 5
            && args[5..]
                .iter()
                .all(|s| s == "--preflight" || s == "--two-passes" || s == "--two-view"),
        "usage: inkling2_cue_score PILE COLLECTION ROOT OUTPUT_DIR [--preflight] [--two-passes | --two-view]"
    );
    ensure!(
        std::env::var_os("MINI_PROFILE").is_none(),
        "MINI_PROFILE must be unset"
    );
    let output = Path::new(&args[4]);
    std::fs::create_dir_all(output)?;
    let root = MiniRoot::open(
        args[1].as_ref(),
        parse_collection_handle(&args[2])?,
        Id::from_hex(&args[3]).ok_or_else(|| anyhow!("root hex"))?,
    )?;
    let cfg = Inkling2LoopConfig::from_json(&root.config()?.to_string()).map_err(|e| anyhow!(e))?;
    check_template(&root.chat_template()?)?;
    let codec = ChatCodec::from_graph(
        root.facts(),
        root.store(),
        root.tokenizer_root(),
        Tools::default(),
        Effort::None,
    )?;
    let precision = Precisions::from_hf_quant_config(&root.document("hf_quant_config.json")?)
        .map_err(|e| anyhow!(e))?;
    let mut count = 0;
    for (slot, expected) in layout::expected(&cfg, &precision).map_err(|e| anyhow!(e))? {
        let (dtype, shape, bytes) = root.tensor(&slot.tensor_name()).map_err(|e| anyhow!(e))?;
        ensure!(
            dtype == expected.dtype
                && expected.shape.as_ref().is_none_or(|s| s == &shape)
                && !bytes.is_empty(),
            "tensor {}",
            slot.tensor_name()
        );
        count += 1;
    }
    let g = Geometry::of(&cfg.vision_config).map_err(|e| anyhow!(e))?;
    if args[5..].iter().any(|s| s == "--two-view") {
        ensure!(
            !args[5..].iter().any(|s| s == "--two-passes"),
            "two-view uses three passes"
        );
        return two_view::run(
            root,
            codec,
            g,
            output,
            count,
            args[5..].iter().any(|s| s == "--preflight"),
        );
    }
    let rgbs = [fixture(false), fixture(true)];
    let images = [image(g, &rgbs[0])?, image(g, &rgbs[1])?];
    let parts = [
        ImagePart::of(*blake3::hash(rgbs[0].as_raw()).as_bytes(), &images[0])?,
        ImagePart::of(*blake3::hash(rgbs[1].as_raw()).as_bytes(), &images[1])?,
    ];
    let answers: Vec<Vec<u32>> = SIDES
        .iter()
        .map(|s| codec.encode_content(s))
        .collect::<Result<_>>()?;
    ensure!(answers.iter().all(|ids| !ids.is_empty()), "empty answer");
    let mut manifest = Vec::new();
    for layout in 0..2 {
        rgbs[layout].save(output.join(format!("layout-{}.png", layout)))?;
        for first in 0..2 {
            for stage in ["direct", "hold", "reverse"] {
                let mut rendered =
                    codec.render(&history(parts[layout], layout == 1, first, stage))?;
                ensure!(
                    rendered.images.len() == 1 && rendered.images[0].image == parts[layout],
                    "image identity"
                );
                rendered
                    .token_ids
                    .extend([Marker::MessageModel.id(), Marker::ContentText.id()]);
                rendered.text.push_str(Marker::MessageModel.spelling());
                rendered.text.push_str(Marker::ContentText.spelling());
                let name = format!("layout-{layout}-first-{}-{stage}", COLORS[first]);
                std::fs::write(output.join(format!("{name}.txt")), &rendered.text)?;
                manifest.push(json!({"name":name,"layout":layout,"first":COLORS[first],"stage":stage,
                    "prompt":rendered.text,"ids":rendered.token_ids,"image_raw_rgb_blake3":blake3::hash(rgbs[layout].as_raw()).to_hex().to_string(),
                    "image_tokens":images[layout].tokens(),"answers":SIDES,"answer_content_ids":answers,
                    "terminator_ids":[Marker::EndMessage.id(),Marker::EndSampling.id()]}));
            }
        }
    }
    std::fs::write(
        output.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    println!(
        "PREFLIGHT_OK tensors={count} prompts={} answer_ids={answers:?} zero_cuda=true",
        manifest.len()
    );
    if args[5..].iter().any(|s| s == "--preflight") {
        return Ok(());
    }
    println!("FRAMING conditional scoring only; no sampling; fixed fixture history; text-answer header forced; content and complete reply scores both reported; ordinary mixed-image append API; same precision as source model");
    let mut model = MiniModel::from_root(root)?;
    let features = model.project_images(&images)?;
    ensure!(features.len() == 2, "feature count");
    let mut rows = 0;
    let depths: &[usize] = if args[5..].iter().any(|s| s == "--two-passes") {
        &[2]
    } else {
        &[1, 3]
    };
    for &passes in depths {
        model.timing_passes(passes);
        let shared = Arc::new(model);
        for layout in 0..2 {
            for first in 0..2 {
                for stage in ["direct", "hold", "reverse"] {
                    let rendered =
                        codec.render(&history(parts[layout], layout == 1, first, stage))?;
                    let mut ids = rendered.token_ids;
                    ids.extend([Marker::MessageModel.id(), Marker::ContentText.id()]);
                    let mut base = MiniSession::new(Arc::clone(&shared));
                    let logits =
                        base.append_with_image_rows(&ids, &features[layout].values, Rows::Last)?;
                    let target = if stage == "reverse" { 1 - first } else { first };
                    let correct = correct(layout == 1, target);
                    let mut content = [0.; 2];
                    let mut complete = [0.; 2];
                    let mut token_scores = Vec::new();
                    for side in 0..2 {
                        let mut candidate = answers[side].clone();
                        candidate.extend([Marker::EndMessage.id(), Marker::EndSampling.id()]);
                        let scores = score(&base, &logits, &candidate)?;
                        content[side] = scores[..answers[side].len()].iter().sum();
                        complete[side] = scores.iter().sum();
                        token_scores.push(scores);
                    }
                    println!(
                        "SCORE {}",
                        json!({"layout":layout,"passes":passes,"first":COLORS[first],"stage":stage,"cue":COLORS[target],
                        "correct":SIDES[correct],"prompt_tokens":ids.len(),"content_logp_left_right":content,"complete_logp_left_right":complete,
                        "content_correct_minus_wrong":content[correct]-content[1-correct],"complete_correct_minus_wrong":complete[correct]-complete[1-correct],
                        "token_logps_left_right":token_scores})
                    );
                    rows += 1;
                }
            }
        }
        model = Arc::try_unwrap(shared).map_err(|_| anyhow!("outstanding model owner"))?;
    }
    ensure!(rows == 12 * depths.len(), "row count");
    println!("SCORING_COMPLETE rows={rows} sampled_tokens=0");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layouts_swap_whole_halves_and_cues_flip_side() {
        let a = fixture(false);
        let b = fixture(true);
        for y in 0..200 {
            for x in 0..320 {
                assert_eq!(a.get_pixel(x, y), b.get_pixel((x + 160) % 320, y));
            }
        }
        for swapped in [false, true] {
            assert_ne!(correct(swapped, 0), correct(swapped, 1));
        }
    }
    #[test]
    fn log_probability_uses_whole_vocabulary() -> Result<()> {
        let logits = Logits {
            rows: 1,
            vocab: 3,
            values: vec![0., 0., 0.],
        };
        assert!((logp(&logits, 0)? + 3f64.ln()).abs() < 1e-12);
        Ok(())
    }
}
