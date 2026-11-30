//! Direct translation of the 2026may ONNX graph; no ONNX runtime or sidecar weights.
use super::*;
use burn::tensor::activation::relu;
use burn::tensor::module::{conv2d, interpolate, max_pool2d};
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions};

pub(super) const CONVS: &[(&str, &str, usize, usize, usize)] = &[
    ("420", "421", 2, 1, 1),
    (
        "backbone.model0.conv2.conv1.weight",
        "backbone.model0.conv2.conv1.bias",
        1,
        0,
        1,
    ),
    ("423", "424", 1, 1, 16),
    (
        "backbone.model1.conv1.conv1.weight",
        "backbone.model1.conv1.conv1.bias",
        1,
        0,
        1,
    ),
    ("426", "427", 1, 1, 16),
    (
        "backbone.model1.conv2.conv1.weight",
        "backbone.model1.conv2.conv1.bias",
        1,
        0,
        1,
    ),
    ("429", "430", 1, 1, 32),
    (
        "backbone.model2.conv1.conv1.weight",
        "backbone.model2.conv1.conv1.bias",
        1,
        0,
        1,
    ),
    ("432", "433", 1, 1, 32),
    (
        "backbone.model2.conv2.conv1.weight",
        "backbone.model2.conv2.conv1.bias",
        1,
        0,
        1,
    ),
    ("435", "436", 1, 1, 64),
    (
        "backbone.model3.conv1.conv1.weight",
        "backbone.model3.conv1.conv1.bias",
        1,
        0,
        1,
    ),
    ("438", "439", 1, 1, 64),
    (
        "backbone.model3.conv2.conv1.weight",
        "backbone.model3.conv2.conv1.bias",
        1,
        0,
        1,
    ),
    ("441", "442", 1, 1, 64),
    (
        "backbone.model4.conv1.conv1.weight",
        "backbone.model4.conv1.conv1.bias",
        1,
        0,
        1,
    ),
    ("444", "445", 1, 1, 64),
    (
        "backbone.model4.conv2.conv1.weight",
        "backbone.model4.conv2.conv1.bias",
        1,
        0,
        1,
    ),
    ("447", "448", 1, 1, 64),
    (
        "backbone.model5.conv1.conv1.weight",
        "backbone.model5.conv1.conv1.bias",
        1,
        0,
        1,
    ),
    ("450", "451", 1, 1, 64),
    (
        "backbone.model5.conv2.conv1.weight",
        "backbone.model5.conv2.conv1.bias",
        1,
        0,
        1,
    ),
    ("453", "454", 1, 1, 64),
    (
        "neck.lateral_convs.2.conv1.weight",
        "neck.lateral_convs.2.conv1.bias",
        1,
        0,
        1,
    ),
    ("456", "457", 1, 1, 64),
    (
        "neck.lateral_convs.1.conv1.weight",
        "neck.lateral_convs.1.conv1.bias",
        1,
        0,
        1,
    ),
    ("459", "460", 1, 1, 64),
    (
        "neck.lateral_convs.0.conv1.weight",
        "neck.lateral_convs.0.conv1.bias",
        1,
        0,
        1,
    ),
    ("462", "463", 1, 1, 64),
    (
        "bbox_head.multi_level_cls.0.conv1.weight",
        "bbox_head.multi_level_cls.0.conv1.bias",
        1,
        0,
        1,
    ),
    (
        "bbox_head.multi_level_cls.0.conv2.weight",
        "bbox_head.multi_level_cls.0.conv2.bias",
        1,
        1,
        1,
    ),
    (
        "bbox_head.multi_level_cls.1.conv1.weight",
        "bbox_head.multi_level_cls.1.conv1.bias",
        1,
        0,
        1,
    ),
    (
        "bbox_head.multi_level_cls.1.conv2.weight",
        "bbox_head.multi_level_cls.1.conv2.bias",
        1,
        1,
        1,
    ),
    (
        "bbox_head.multi_level_cls.2.conv1.weight",
        "bbox_head.multi_level_cls.2.conv1.bias",
        1,
        0,
        1,
    ),
    (
        "bbox_head.multi_level_cls.2.conv2.weight",
        "bbox_head.multi_level_cls.2.conv2.bias",
        1,
        1,
        1,
    ),
    (
        "bbox_head.multi_level_bbox.0.conv1.weight",
        "bbox_head.multi_level_bbox.0.conv1.bias",
        1,
        0,
        1,
    ),
    (
        "bbox_head.multi_level_bbox.0.conv2.weight",
        "bbox_head.multi_level_bbox.0.conv2.bias",
        1,
        1,
        4,
    ),
    (
        "bbox_head.multi_level_bbox.1.conv1.weight",
        "bbox_head.multi_level_bbox.1.conv1.bias",
        1,
        0,
        1,
    ),
    (
        "bbox_head.multi_level_bbox.1.conv2.weight",
        "bbox_head.multi_level_bbox.1.conv2.bias",
        1,
        1,
        4,
    ),
    (
        "bbox_head.multi_level_bbox.2.conv1.weight",
        "bbox_head.multi_level_bbox.2.conv1.bias",
        1,
        0,
        1,
    ),
    (
        "bbox_head.multi_level_bbox.2.conv2.weight",
        "bbox_head.multi_level_bbox.2.conv2.bias",
        1,
        1,
        4,
    ),
    (
        "bbox_head.multi_level_obj.0.conv1.weight",
        "bbox_head.multi_level_obj.0.conv1.bias",
        1,
        0,
        1,
    ),
    (
        "bbox_head.multi_level_obj.0.conv2.weight",
        "bbox_head.multi_level_obj.0.conv2.bias",
        1,
        1,
        1,
    ),
    (
        "bbox_head.multi_level_obj.1.conv1.weight",
        "bbox_head.multi_level_obj.1.conv1.bias",
        1,
        0,
        1,
    ),
    (
        "bbox_head.multi_level_obj.1.conv2.weight",
        "bbox_head.multi_level_obj.1.conv2.bias",
        1,
        1,
        1,
    ),
    (
        "bbox_head.multi_level_obj.2.conv1.weight",
        "bbox_head.multi_level_obj.2.conv1.bias",
        1,
        0,
        1,
    ),
    (
        "bbox_head.multi_level_obj.2.conv2.weight",
        "bbox_head.multi_level_obj.2.conv2.bias",
        1,
        1,
        1,
    ),
    (
        "bbox_head.multi_level_kps.0.conv1.weight",
        "bbox_head.multi_level_kps.0.conv1.bias",
        1,
        0,
        1,
    ),
    (
        "bbox_head.multi_level_kps.0.conv2.weight",
        "bbox_head.multi_level_kps.0.conv2.bias",
        1,
        1,
        10,
    ),
    (
        "bbox_head.multi_level_kps.1.conv1.weight",
        "bbox_head.multi_level_kps.1.conv1.bias",
        1,
        0,
        1,
    ),
    (
        "bbox_head.multi_level_kps.1.conv2.weight",
        "bbox_head.multi_level_kps.1.conv2.bias",
        1,
        1,
        10,
    ),
    (
        "bbox_head.multi_level_kps.2.conv1.weight",
        "bbox_head.multi_level_kps.2.conv1.bias",
        1,
        0,
        1,
    ),
    (
        "bbox_head.multi_level_kps.2.conv2.weight",
        "bbox_head.multi_level_kps.2.conv2.bias",
        1,
        1,
        10,
    ),
];

pub(super) struct Conv<B: Backend> {
    pub weight: Tensor<B, 4>,
    pub bias: Tensor<B, 1>,
    pub stride: usize,
    pub pad: usize,
    pub groups: usize,
}
impl<B: Backend> Conv<B> {
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        conv2d(
            x,
            self.weight.clone(),
            Some(self.bias.clone()),
            ConvOptions::new([self.stride; 2], [self.pad; 2], [1; 2], self.groups),
        )
    }
}
fn upsample<B: Backend>(x: Tensor<B, 4>) -> Tensor<B, 4> {
    let [_, _, h, w] = x.dims();
    interpolate(
        x,
        [h * 2, w * 2],
        InterpolateOptions::new(InterpolateMode::Nearest),
    )
}
impl<B: Backend> YuNet<B> {
    /// Padded NCHW BGR pixels, 0..255, no mean subtraction or scaling.
    /// Width and height must be positive multiples of 32; batch is one.
    pub fn forward(&self, x: Tensor<B, 4>) -> [Level<B>; 3] {
        let [n, c, h, w] = x.dims();
        assert!(n == 1 && c == 3 && h > 0 && w > 0 && h % 32 == 0 && w % 32 == 0);
        let x419 = self.convs[0].forward(x);
        let x184 = relu(x419);
        let x185 = self.convs[1].forward(x184);
        let x422 = self.convs[2].forward(x185);
        let x188 = relu(x422);
        let x189 = max_pool2d(x188, [2, 2], [2, 2], [0, 0], [1, 1], false);
        let x190 = self.convs[3].forward(x189);
        let x425 = self.convs[4].forward(x190);
        let x193 = relu(x425);
        let x194 = self.convs[5].forward(x193);
        let x428 = self.convs[6].forward(x194);
        let x197 = relu(x428);
        let x198 = self.convs[7].forward(x197);
        let x431 = self.convs[8].forward(x198);
        let x201 = relu(x431);
        let x202 = self.convs[9].forward(x201);
        let x434 = self.convs[10].forward(x202);
        let x205 = relu(x434);
        let x206 = max_pool2d(x205, [2, 2], [2, 2], [0, 0], [1, 1], false);
        let x207 = self.convs[11].forward(x206);
        let x437 = self.convs[12].forward(x207);
        let x210 = relu(x437);
        let x211 = self.convs[13].forward(x210);
        let x440 = self.convs[14].forward(x211);
        let x214 = relu(x440);
        let x215 = max_pool2d(x214.clone(), [2, 2], [2, 2], [0, 0], [1, 1], false);
        let x216 = self.convs[15].forward(x215);
        let x443 = self.convs[16].forward(x216);
        let x219 = relu(x443);
        let x220 = self.convs[17].forward(x219);
        let x446 = self.convs[18].forward(x220);
        let x223 = relu(x446);
        let x224 = max_pool2d(x223.clone(), [2, 2], [2, 2], [0, 0], [1, 1], false);
        let x225 = self.convs[19].forward(x224);
        let x449 = self.convs[20].forward(x225);
        let x228 = relu(x449);
        let x229 = self.convs[21].forward(x228);
        let x452 = self.convs[22].forward(x229);
        let x232 = relu(x452);
        let x233 = self.convs[23].forward(x232);
        let x455 = self.convs[24].forward(x233);
        let x236 = relu(x455);
        let x241 = upsample(x236.clone());
        let x242 = x223 + x241;
        let x243 = self.convs[25].forward(x242);
        let x458 = self.convs[26].forward(x243);
        let x246 = relu(x458);
        let x251 = upsample(x246.clone());
        let x252 = x214 + x251;
        let x253 = self.convs[27].forward(x252);
        let x461 = self.convs[28].forward(x253);
        let x256 = relu(x461);
        let x257 = self.convs[29].forward(x256.clone());
        let x258 = self.convs[30].forward(x257);
        let x259 = self.convs[31].forward(x246.clone());
        let x260 = self.convs[32].forward(x259);
        let x261 = self.convs[33].forward(x236.clone());
        let x262 = self.convs[34].forward(x261);
        let x263 = self.convs[35].forward(x256.clone());
        let x264 = self.convs[36].forward(x263);
        let x265 = self.convs[37].forward(x246.clone());
        let x266 = self.convs[38].forward(x265);
        let x267 = self.convs[39].forward(x236.clone());
        let x268 = self.convs[40].forward(x267);
        let x269 = self.convs[41].forward(x256.clone());
        let x270 = self.convs[42].forward(x269);
        let x271 = self.convs[43].forward(x246.clone());
        let x272 = self.convs[44].forward(x271);
        let x273 = self.convs[45].forward(x236.clone());
        let x274 = self.convs[46].forward(x273);
        let x275 = self.convs[47].forward(x256);
        let x276 = self.convs[48].forward(x275);
        let x277 = self.convs[49].forward(x246);
        let x278 = self.convs[50].forward(x277);
        let x279 = self.convs[51].forward(x236);
        let x280 = self.convs[52].forward(x279);
        [
            Level {
                cls: x258,
                obj: x270,
                bbox: x264,
                kps: x276,
                stride: 8,
            },
            Level {
                cls: x260,
                obj: x272,
                bbox: x266,
                kps: x278,
                stride: 16,
            },
            Level {
                cls: x262,
                obj: x274,
                bbox: x268,
                kps: x280,
                stride: 32,
            },
        ]
    }
}
