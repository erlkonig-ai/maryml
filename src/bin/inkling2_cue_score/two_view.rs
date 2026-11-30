//! Fixed fine-detail scenes through the existing multi-image chat path.
use super::*;
use burn::backend::cuda::CudaDevice;
use burn::tensor::{backend::Backend, Tensor, TensorData};
use mary::models::inkling::seam::Bk;
use std::time::Instant;

const DETAILS: [&str; 2] = ["horizontal", "vertical"];
const ARMS: [&str; 6] = [
    "coarse",
    "both_crops",
    "both_crops_reversed",
    "cued_crop",
    "left_crop",
    "native",
];
const DETAIL_SYSTEM: &str = "Report the side in the whole scene of the object named in the latest instruction. The objects differ only in stripe orientation. Additional images, when present, are fixture-selected crops, with their positions stated explicitly. Answer with exactly left or right, in lowercase, without punctuation.";

fn scene(swapped: bool) -> RgbImage {
    // The 64x64 detail is aligned to the exact 4x4 box filter. Every block
    // contains eight black and eight white pixels in either orientation.
    RgbImage::from_fn(1280, 720, |x, y| {
        for (side, cx) in [320i32, 960].into_iter().enumerate() {
            let dx = x as i32 - cx;
            let dy = y as i32 - 360;
            if (-48..48).contains(&dx) && (-48..48).contains(&dy) {
                if (-32..32).contains(&dx) && (-32..32).contains(&dy) {
                    let detail = side ^ usize::from(swapped);
                    let axis = if detail == 0 { y } else { x };
                    return Rgb([if axis % 4 < 2 { 0 } else { 255 }; 3]);
                }
                return Rgb([100; 3]);
            }
        }
        Rgb([240; 3])
    })
}
fn coarse(full: &RgbImage) -> RgbImage {
    // Exact area downscale, then the declared aspect adjustment to 320x200.
    // The second operation cannot recover the removed orientation information.
    let small = RgbImage::from_fn(320, 180, |x, y| {
        let mut sum = [0u32; 3];
        for dy in 0..4 {
            for dx in 0..4 {
                for (c, sum) in sum.iter_mut().enumerate() {
                    *sum += full.get_pixel(x * 4 + dx, y * 4 + dy)[c] as u32;
                }
            }
        }
        Rgb(sum.map(|s| (s / 16) as u8))
    });
    image::imageops::resize(&small, 320, 200, image::imageops::FilterType::Triangle)
}
fn crop(full: &RgbImage, side: usize) -> RgbImage {
    image::imageops::crop_imm(full, [240, 880][side], 280, 160, 160).to_image()
}
fn views(full: &RgbImage, arm: &str, target_side: usize) -> Vec<RgbImage> {
    match arm {
        "native" => vec![full.clone()],
        "coarse" => vec![coarse(full)],
        "both_crops" => vec![coarse(full), crop(full, 0), crop(full, 1)],
        "both_crops_reversed" => vec![coarse(full), crop(full, 1), crop(full, 0)],
        "cued_crop" => vec![coarse(full), crop(full, target_side)],
        "left_crop" => vec![coarse(full), crop(full, 0)],
        _ => unreachable!(),
    }
}
fn prepare(g: Geometry, rgbs: &[RgbImage]) -> Result<Vec<ImageTokens>> {
    rgbs.iter()
        .map(|rgb| {
            preprocess(
                g,
                Raster {
                    width: rgb.width() as usize,
                    height: rgb.height() as usize,
                    pixels: Pixels::Rgb8(rgb.as_raw()),
                },
            )
            .map_err(|e| anyhow!(e))
        })
        .collect()
}
fn detail_history(
    parts: &[ImagePart],
    arm: &str,
    layout: usize,
    first: usize,
    stage: &str,
) -> History {
    let cue = if stage == "reverse" { 1 - first } else { first };
    let side = correct(layout == 1, cue);
    let mut messages = Vec::new();
    if stage != "direct" {
        // Fixed historical answer. The current observation is supplied only
        // afterwards, identically for hold and reverse except the named cue.
        messages.push(Message::User(format!(
            "Look at the object with {} stripes.",
            DETAILS[first]
        )));
        messages.push(Message::Assistant {
            reasoning: String::new(),
            answer: SIDES[correct(layout == 1, first)].into(),
            tool_calls: vec![],
        });
    }
    let mut observed = vec![Part::Text("Whole scene:".into()), Part::Image(parts[0])];
    for (i, part) in parts.iter().enumerate().skip(1) {
        let crop_side = if arm == "both_crops" {
            i - 1
        } else if arm == "both_crops_reversed" {
            2 - i
        } else if arm == "cued_crop" {
            side
        } else {
            0
        };
        observed.push(Part::Text(format!(
            "Detail crop from the {} object in the whole scene:",
            SIDES[crop_side]
        )));
        observed.push(Part::Image(*part));
    }
    observed.push(Part::Text(format!(
        "{}look at the object with {} stripes.",
        if stage == "direct" { "Please " } else { "Now " },
        DETAILS[cue]
    )));
    messages.push(Message::UserParts(observed));
    History {
        system: DETAIL_SYSTEM.into(),
        rendered_opening: None,
        messages,
    }
}
fn sync() {
    <Bk as Backend>::sync(&CudaDevice::default()).expect("CUDA sync");
}

// Same boundary as inkling2_gaze_latency: decoded RGB (here full frame,
// including downscale/crop), vision host readback/re-upload, image-only core
// prefill, fixed ID 42, synchronized device logits. No chat or answer scoring.
fn time_arm(
    model: &Arc<MiniModel>,
    g: Geometry,
    full: &RgbImage,
    arm: &str,
    target: usize,
) -> Result<Vec<f64>> {
    let mut samples = Vec::new();
    for repetition in 0..6 {
        let mut session = MiniSession::new(Arc::clone(model));
        sync();
        let start = Instant::now();
        let rgbs = views(full, arm, target);
        let images = prepare(g, &rgbs)?;
        let features = model.project_images(&images)?;
        let tokens = images.iter().map(ImageTokens::tokens).sum::<usize>();
        let values: Vec<f32> = features.into_iter().flat_map(|f| f.values).collect();
        let device = Tensor::<Bk, 2>::from_data(
            TensorData::new(values, [tokens, model.config().hidden_size]),
            &CudaDevice::default(),
        );
        let prefill = session.timing_append(&vec![model.image_token_id(); tokens], Some(device))?;
        let logits = session.timing_append(&[42], None)?;
        sync();
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        for tensor in [prefill, logits] {
            let v = tensor
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .map_err(|e| anyhow!("readback: {e:?}"))?;
            ensure!(
                !v.is_empty() && v.iter().all(|x| x.is_finite()),
                "timing output finite"
            );
        }
        session.timing_check_fault();
        println!(
            "TWO_VIEW_TIME {}",
            json!({"arm":arm,"layout":0,"target_side":SIDES[target],"repetition":repetition,"ms":elapsed,"image_tokens":tokens,"image_count":images.len(),"passes":3,"prior_tokens":0})
        );
        if repetition > 0 {
            samples.push(elapsed);
        }
    }
    Ok(samples)
}
pub(super) fn run(
    root: MiniRoot,
    codec: ChatCodec,
    g: Geometry,
    output: &Path,
    tensor_count: usize,
    preflight: bool,
) -> Result<()> {
    let scenes = [scene(false), scene(true)];
    ensure!(
        coarse(&scenes[0]) == coarse(&scenes[1]),
        "coarse scene must lose orientation exactly"
    );
    let answers: Vec<Vec<u32>> = SIDES
        .iter()
        .map(|s| codec.encode_content(s))
        .collect::<Result<_>>()?;
    ensure!(
        answers.iter().all(|a| a.len() == 1),
        "singleton side answers"
    );
    let mut manifest = Vec::new();
    for layout in 0..2 {
        scenes[layout].save(output.join(format!("detail-native-{layout}.png")))?;
        coarse(&scenes[layout]).save(output.join(format!("detail-coarse-{layout}.png")))?;
        for side in 0..2 {
            crop(&scenes[layout], side)
                .save(output.join(format!("detail-crop-{layout}-{side}.png")))?;
        }
        for arm in ARMS {
            for first in 0..2 {
                for stage in ["direct", "hold", "reverse"] {
                    let cue = if stage == "reverse" { 1 - first } else { first };
                    let target = correct(layout == 1, cue);
                    let rgbs = views(&scenes[layout], arm, target);
                    let images = prepare(g, &rgbs)?;
                    let parts: Vec<_> = rgbs
                        .iter()
                        .zip(&images)
                        .map(|(rgb, im)| ImagePart::of(*blake3::hash(rgb.as_raw()).as_bytes(), im))
                        .collect::<Result<_>>()?;
                    let mut rendered =
                        codec.render(&detail_history(&parts, arm, layout, first, stage))?;
                    ensure!(
                        rendered
                            .images
                            .iter()
                            .map(|s| s.image)
                            .eq(parts.iter().copied()),
                        "ordered image spans"
                    );
                    rendered
                        .token_ids
                        .extend([Marker::MessageModel.id(), Marker::ContentText.id()]);
                    rendered.text.push_str(Marker::MessageModel.spelling());
                    rendered.text.push_str(Marker::ContentText.spelling());
                    let name = format!("{arm}-layout-{layout}-{}-{stage}", DETAILS[first]);
                    std::fs::write(output.join(format!("{name}.txt")), &rendered.text)?;
                    manifest.push(json!({"name":name,"arm":arm,"layout":layout,"first":DETAILS[first],"stage":stage,"cue":DETAILS[cue],"target_side":SIDES[target],"prompt":rendered.text,"ids":rendered.token_ids,"images":rgbs.iter().zip(&images).map(|(rgb,im)|json!({"size":[rgb.width(),rgb.height()],"raw_rgb_blake3":blake3::hash(rgb.as_raw()).to_hex().to_string(),"tokens":im.tokens()})).collect::<Vec<_>>(),"answer_content_ids":answers,"terminator_ids":[Marker::EndMessage.id(),Marker::EndSampling.id()]}));
                }
            }
        }
    }
    std::fs::write(
        output.join("manifest-two-view.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    println!("PREFLIGHT_OK tensors={tensor_count} prompts={} zero_cuda=true coarse_layouts_byte_identical=true",manifest.len());
    if preflight {
        return Ok(());
    }
    println!("FRAMING zero sampling; conditional scoring; supplied historical answer; current images after history; cued_crop is an answer-leaking oracle; left_crop is cue-independent; frame timing excludes chat and logits readback");
    let mut model = MiniModel::from_root(root)?;
    model.timing_passes(3);
    let model = Arc::new(model);
    let mut rows = 0;
    for arm in ARMS {
        let samples = time_arm(&model, g, &scenes[0], arm, 0)?;
        let mut sorted = samples.clone();
        sorted.sort_by(f64::total_cmp);
        println!(
            "TWO_VIEW_TIMING {}",
            json!({"arm":arm,"samples_ms":samples,"median_ms":sorted[2],"min_ms":sorted[0],"max_ms":sorted[4],"fits_100ms":sorted[2]<=100.,"budget_ms":100.})
        );
        for layout in 0..2 {
            for first in 0..2 {
                for stage in ["direct", "hold", "reverse"] {
                    let cue = if stage == "reverse" { 1 - first } else { first };
                    let target = correct(layout == 1, cue);
                    let rgbs = views(&scenes[layout], arm, target);
                    let images = prepare(g, &rgbs)?;
                    let parts: Vec<_> = rgbs
                        .iter()
                        .zip(&images)
                        .map(|(rgb, im)| ImagePart::of(*blake3::hash(rgb.as_raw()).as_bytes(), im))
                        .collect::<Result<_>>()?;
                    let rendered =
                        codec.render(&detail_history(&parts, arm, layout, first, stage))?;
                    let mut ids = rendered.token_ids;
                    ids.extend([Marker::MessageModel.id(), Marker::ContentText.id()]);
                    let features = model.project_images(&images)?;
                    let values: Vec<f32> = features.into_iter().flat_map(|f| f.values).collect();
                    let mut base = MiniSession::new(Arc::clone(&model));
                    let logits = base.append_with_image_rows(&ids, &values, Rows::Last)?;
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
                        "TWO_VIEW_SCORE {}",
                        json!({"arm":arm,"passes":3,"layout":layout,"first":DETAILS[first],"stage":stage,"cue":DETAILS[cue],"correct":SIDES[target],"prompt_tokens":ids.len(),"image_tokens":images.iter().map(ImageTokens::tokens).collect::<Vec<_>>(),"image_count":images.len(),"content_logp_left_right":content,"complete_logp_left_right":complete,"content_correct_minus_wrong":content[target]-content[1-target],"complete_correct_minus_wrong":complete[target]-complete[1-target],"token_logps_left_right":token_scores})
                    );
                    rows += 1;
                }
            }
        }
    }
    ensure!(rows == 72, "row count");
    println!("SCORING_COMPLETE rows={rows} sampled_tokens=0");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn downscale_erases_detail_but_crops_preserve_it() {
        let a = scene(false);
        let b = scene(true);
        assert_ne!(a, b);
        assert_eq!(coarse(&a), coarse(&b));
        assert_eq!(crop(&a, 0), crop(&b, 1));
        assert_eq!(crop(&a, 1), crop(&b, 0));
        assert_ne!(crop(&a, 0), crop(&a, 1));
    }
}
