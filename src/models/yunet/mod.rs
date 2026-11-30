//! YuNet 2026may face detector. F32 weights in the models collection, Burn
//! inference and decoding on the selected device, host-side thresholding/NMS.
//! See `docs/yunet.md` for the input contract and pinned upstream sources.
use crate::selection::ModelSelector;
use anyhow::{Context, ensure};
use burn::prelude::*;
use burn::tensor::activation::sigmoid;
use std::path::Path;
#[cfg(feature = "yunet-import")]
pub mod import;
mod network;

pub const SOURCE: &str = "opencv/face_detection_yunet_2026may";

pub struct YuNet<B: Backend> {
    convs: Vec<network::Conv<B>>,
}
impl<B: Backend> YuNet<B> {
    /// Select one model explicitly; unrelated models in this pile are not loaded.
    pub fn from_pile(
        path: &Path,
        selector: ModelSelector<'_>,
        device: &B::Device,
    ) -> anyhow::Result<Self> {
        let snapshot = crate::model_collection::load_model_collection_local_latest(path)?;
        let map =
            crate::selection::load_keymap_from_graph(snapshot.facts(), snapshot.store(), selector)?;
        let mut convs = Vec::new();
        for &(w, b, stride, pad, groups) in network::CONVS {
            let (weights, shape) = map.get(w).with_context(|| format!("YuNet weight {w}"))?;
            let (bias, bs) = map.get(b).with_context(|| format!("YuNet bias {b}"))?;
            ensure!(
                shape.len() == 4 && bs == &[shape[0]],
                "invalid YuNet convolution shape: {w}"
            );
            convs.push(network::Conv {
                weight: Tensor::from_data(TensorData::new(weights.clone(), shape.clone()), device),
                bias: Tensor::from_data(TensorData::new(bias.clone(), bs.clone()), device),
                stride,
                pad,
                groups,
            });
        }
        Ok(Self { convs })
    }
}

/// Raw heads, before their sigmoid and NHWC reshape.
pub struct Level<B: Backend> {
    pub cls: Tensor<B, 4>,
    pub obj: Tensor<B, 4>,
    pub bbox: Tensor<B, 4>,
    pub kps: Tensor<B, 4>,
    pub stride: usize,
}

/// Returns N x 15: x, y, width, height, five (x,y) landmarks, score.
/// All exp, sigmoid, product, sqrt and coordinate arithmetic run on B's device.
pub fn decode<B: Backend>(levels: [Level<B>; 3]) -> Tensor<B, 2> {
    let mut decoded = Vec::new();
    for level in levels {
        let [_, _, h, w] = level.cls.dims();
        let n = h * w;
        let device = level.cls.device();
        let grid_x = Tensor::<B, 1, Int>::arange(0..w as i64, &device)
            .float()
            .reshape([1, w])
            .repeat_dim(0, h)
            .reshape([n, 1]);
        let grid_y = Tensor::<B, 1, Int>::arange(0..h as i64, &device)
            .float()
            .reshape([h, 1])
            .repeat_dim(1, w)
            .reshape([n, 1]);
        let grid = Tensor::cat(vec![grid_x, grid_y], 1);
        let bbox = level.bbox.permute([0, 2, 3, 1]).reshape([n, 4]);
        let center = (bbox.clone().slice([0..n, 0..2]) + grid.clone()) * level.stride as f32;
        let size = bbox.slice([0..n, 2..4]).exp() * level.stride as f32;
        let top_left = center - size.clone() * 0.5;
        let kps = (level.kps.permute([0, 2, 3, 1]).reshape([n, 5, 2]) + grid.unsqueeze_dim(1))
            .mul_scalar(level.stride as f32)
            .reshape([n, 10]);
        let score = (sigmoid(level.cls).reshape([n, 1]).clamp(0.0, 1.0)
            * sigmoid(level.obj).reshape([n, 1]).clamp(0.0, 1.0))
        .sqrt();
        decoded.push(Tensor::cat(vec![top_left, size, kps, score], 1));
    }
    Tensor::cat(decoded, 0)
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Face {
    pub bbox: [f32; 4],
    pub landmarks: [[f32; 2]; 5],
    pub score: f32,
}
impl Face {
    /// Pinhole approximation, positive to the image's right. FOV must be
    /// calibrated for the actual crop; this is not a lens-distortion correction.
    pub fn bearing_degrees(&self, width: u32, horizontal_fov: f32) -> f32 {
        let x = self.bbox[0] + self.bbox[2] * 0.5;
        ((2.0 * x / width as f32 - 1.0) * (horizontal_fov.to_radians() * 0.5).tan())
            .atan()
            .to_degrees()
    }
}
/// Host control plane: threshold, top-k, greedy floating-box IoU suppression.
/// Unlike OpenCV's integer Rect conversion, no subpixel coordinates are lost.
pub fn suppress(rows: &[f32], threshold: f32, iou_threshold: f32, top_k: usize) -> Vec<Face> {
    let mut candidates: Vec<_> = rows
        .chunks_exact(15)
        .filter(|r| {
            r.iter().all(|x| x.is_finite()) && r[14] >= threshold && r[2] > 0.0 && r[3] > 0.0
        })
        .map(|r| Face {
            bbox: r[..4].try_into().unwrap(),
            landmarks: std::array::from_fn(|i| [r[4 + 2 * i], r[5 + 2 * i]]),
            score: r[14],
        })
        .collect();
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    candidates.truncate(top_k);
    let mut kept: Vec<Face> = Vec::new();
    for face in candidates {
        if kept.iter().all(|other| iou(&face, other) <= iou_threshold) {
            kept.push(face);
        }
    }
    kept
}
fn iou(a: &Face, b: &Face) -> f32 {
    let [ax, ay, aw, ah] = a.bbox;
    let [bx, by, bw, bh] = b.bbox;
    let overlap = (f32::min(ax + aw, bx + bw) - f32::max(ax, bx)).max(0.0)
        * (f32::min(ay + ah, by + bh) - f32::max(ay, by)).max(0.0);
    overlap / (aw * ah + bw * bh - overlap)
}

/// JPEG decode is a codec on the host. This packs BGR NCHW without scaling,
/// padding only bottom/right with zero to the next multiple of 32.
pub fn input<B: Backend>(rgb: &image::RgbImage, device: &B::Device) -> Tensor<B, 4> {
    let (w, h) = rgb.dimensions();
    let pw = (w as usize).div_ceil(32) * 32;
    let ph = (h as usize).div_ceil(32) * 32;
    let mut pixels = vec![0f32; 3 * pw * ph];
    for (x, y, p) in rgb.enumerate_pixels() {
        for c in 0..3 {
            pixels[c * pw * ph + y as usize * pw + x as usize] = p[2 - c] as f32;
        }
    }
    Tensor::from_data(TensorData::new(pixels, [1, 3, ph, pw]), device)
}
