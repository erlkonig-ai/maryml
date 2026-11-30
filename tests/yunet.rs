#![cfg(feature = "yunet-probe")]
use burn::prelude::*;
use mary::models::yunet::{self, Level};
type B = burn::backend::Cuda<f32, i32>;

#[test]
fn device_decode_grid_scales_and_jpeg_channel_contract() {
    let device = Default::default();
    let levels = [8, 16, 32].map(|stride| Level {
        cls: Tensor::<B, 4>::zeros([1, 1, 2, 3], &device),
        obj: Tensor::<B, 4>::zeros([1, 1, 2, 3], &device),
        bbox: Tensor::<B, 4>::zeros([1, 4, 2, 3], &device),
        kps: Tensor::<B, 4>::zeros([1, 10, 2, 3], &device),
        stride,
    });
    let data = yunet::decode(levels).into_data();
    let rows = data.as_slice::<f32>().unwrap();
    assert_eq!(rows.len(), 18 * 15);
    for (level, stride) in [8., 16., 32.].into_iter().enumerate() {
        // A non-square grid catches row/column and NCHW/NHWC confusion.
        let row = &rows[(level * 6 + 5) * 15..][..15];
        assert_eq!(&row[..4], &[1.5 * stride, 0.5 * stride, stride, stride]);
        for landmark in row[4..14].chunks_exact(2) {
            assert_eq!(landmark, &[2. * stride, stride]);
        }
        assert!((row[14] - 0.5).abs() < 1e-6); // sqrt(.5 * .5), not .25.
    }
    let rgb = image::RgbImage::from_pixel(33, 1, image::Rgb([11, 22, 33]));
    let packed = yunet::input::<B>(&rgb, &device);
    assert_eq!(packed.dims(), [1, 3, 32, 64]);
    let data = packed.into_data();
    let values = data.as_slice::<f32>().unwrap();
    assert_eq!((values[0], values[2048], values[4096]), (33., 22., 11.));
    assert_eq!(values[32], 33.);
    assert_eq!(values[33], 0.);
    assert_eq!(values[64], 0.);
}

#[test]
fn suppression_filters_invalid_and_overlapping_faces() {
    let mut rows = Vec::new();
    for (x, score) in [(10., 0.9), (11., 0.8), (70., 0.7), (f32::NAN, 1.)] {
        rows.extend([
            x, 10., 20., 20., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., score,
        ]);
    }
    let faces = yunet::suppress(&rows, 0.6, 0.3, 5000);
    assert_eq!(faces.len(), 2);
    assert!((faces[0].bearing_degrees(80, 90.) + 26.56505).abs() < 0.001);
    assert!(yunet::suppress(&rows, 0.95, 0.3, 5000).is_empty());
}
