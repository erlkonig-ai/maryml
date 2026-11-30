# YuNet face detector

`mary::models::yunet` is a backend-generic Burn network and device-side decoder.
`yunet_probe` uses CubeCL/CUDA with F32 weights and activations. Host code decodes
JPEG, packs BGR, selects candidates and runs greedy NMS. It performs no model
matmul or convolution on the CPU.

## Model and weights

The pinned model is OpenCV Zoo's `face_detection_yunet_2026may.onnx`, SHA256
`ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0`.
The [upstream README](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
says this is the dynamic-height/width re-export of the 2023mar weights.
The model is [MIT licensed](licenses/yunet-MIT.txt).

Mary's existing ingestion path stores each tensor as a typed F32 leaf and builds
a model-root graph in the `models` collection. For example, `smolvla_persist` imports F32 leaves through `persist`, whose
container readers feed this same `ingest_tensors` / `build_model_root` path.
The YuNet source selector is `opencv/face_detection_yunet_2026may`, quantization
`native`. Convolution weights keep their ONNX initializer names, including the
numeric names of fused batch-normalization weights. The runtime opens the models
collection and selects this graph; it never reads ONNX or sidecar weight files.

The import-only protobuf reader accepts only the pinned digest. Its purpose is to
extract initializers into the existing graph representation. There is no ONNX
runtime dependency. The graph has Conv, Relu, MaxPool, Resize, Add, Transpose,
Reshape and Sigmoid; all are listed as supported by
[burn-onnx v0.21](https://github.com/tracel-ai/burn-onnx/blob/v0.21.0/SUPPORTED-ONNX-OPS.md),
the Burn version Mary pins. A direct native graph avoids generated record files
and gives the model the same weight lifecycle as the rest of Mary.

Build with `cargo build --release --features yunet-import,yunet-probe --bin yunet_import --bin yunet_probe`.
Import explicitly, with a destination pile and an existing private TribleSpace signing-key file (64 hex seed characters):

```sh
yunet_import --onnx /absolute/face_detection_yunet_2026may.onnx \
  --pile /absolute/models.pile --key /absolute/signing-seed
```

The pile file must already exist (create an empty file for a scratch import).
No path or key is inferred from the environment. Resolve admission before writing
blobs. A successful import prints the model root. Importing into an existing
collection requires a key admitted there. The validation uses a separate scratch
pile and disposable seed, never the live models collection.

## Frame contract

Input is RGB from the JPEG codec, packed to BGR NCHW F32 in the range 0..255,
with no normalization or mean subtraction. Pad only bottom/right to multiples
of 32. The public network accepts batch 1 and these padded dimensions.

The decoder follows [OpenCV's FaceDetectorYN implementation](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/face_detect.cpp):
strides 8, 16, 32; prior-free centres; exponential width/height; five landmarks;
confidence `sqrt(clamp(cls) * clamp(obj))` after sigmoid. The square root matters
for threshold semantics. Output rows hold x, y, width, height, five landmark
pairs and confidence, all in original pixel coordinates. Landmark order is right
eye, left eye, nose, right mouth corner, left mouth corner.

Host NMS uses floating boxes, rather than OpenCV's integer `Rect` conversion.
It filters invalid boxes, applies a score threshold, takes the best 5,000 and
suppresses IoU above the threshold. Default score/IoU thresholds are 0.6/0.3.

`yunet_probe --pile ... --input frame.jpg --output faces.png --horizontal-fov 120`
prints boxes, landmarks, confidence and centre bearing. Bearings use a pinhole
approximation with positive angles to image right. Supply the FOV for the actual
crop; this does not correct wide-angle lens distortion.

`--input http://HOST:PORT/camera/stream` instead uses `soma_client::camera` to read
one JPEG from the held timestamped stream. It verifies the stream epoch and prints
capture timestamps and sequence continuity. No motor or robot daemon endpoint is
used. Reading a camera stream is optional; file input exercises the same decoder.

## Measurement

The probe warms up ten frames and measures at least 100 frames per arm.
`device_resident_forward_decode_ms` measures synchronized wall time for network
and device box decoding from an already resident input. It includes dispatch and
synchronization; it is not kernel-only time.
`jpeg_to_faces_ms` starts with JPEG bytes already in memory and includes JPEG
decoding, BGR packing, upload, network, box decoding, readback and NMS. It excludes
model loading, file/network read, PNG drawing and printing. Optional `--width` and
`--height` prepare a resized JPEG before timing. Frames repeat identical pixels;
this measures a warm fixed-shape workload, not accuracy over a video sequence.

For kernel-only measurements, build with `yunet-profile` instead of
`yunet-probe`. This adds NVTX ranges around the synchronized resident-input frames.
Run the same probe under `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none`,
then read `nsys stats --report nvtx_gpu_proj_sum` on its report. That gives, per
`yunet_device_frame` range, the GPU span from the first to the last device activity,
which includes any gaps between kernels and so bounds the summed kernel time from
above. The kernel figures below were taken with a small trace reader that summed
CUDA activity durations inside each range instead; it stays on the branch
`lane/yunet-gaze-20261130` (commit c9dd64e4, `scripts/yunet-profile.py`) and is not
part of main. Profiler-enabled wall time is not the unprofiled end-to-end timing.

Upstream repository HEAD observed on 30 November 2026:
`48b10fa505aeb51fbd127fc60a5c660040e823b7`. The importer pins file bytes rather
than following that repository's moving default.

## GB10 observations, 30 November 2026

Stars, NVIDIA GB10, driver 580.178.04, F32 CubeCL/CUDA. Each row uses 100 timed
frames after ten warmups. The input is OpenCV's `messi5.jpg`, resized and JPEG
encoded before timing. There was one surviving face per frame. The 720-pixel
height is padded to 736 internally. These are fixed-frame latency observations,
not a video accuracy evaluation or a robot control-loop measurement.

| JPEG size | Kernel sum median / p95 | JPEG-to-faces median / p95 |
|---|---:|---:|
| 640 × 480 | 2.055 / 2.117 ms | 8.237 / 8.475 ms |
| 1280 × 720 | 6.087 / 6.125 ms | 21.902 / 22.825 ms |

Kernel figures come from Nsight Systems 2025.3.2 CUDA activity timestamps inside
100 NVTX ranges: exactly 242 kernels per frame, on one stream. End-to-end figures
come from separate unprofiled runs. The synchronized resident-input wall timings
were 3.609 / 3.788 ms and 7.570 / 7.930 ms respectively; dispatch and synchronization
explain why those are different quantities from summed kernel work.

Visual checks at score threshold 0.6, IoU threshold 0.3:

- OpenCV `lena.jpg`: one face, score 0.909; box and landmarks align with the face.
- OpenCV `messi5.jpg`: one face, score 0.915; the small foreground face is found.
- OpenCV Extra `detect.jpg`: one face, score 0.946; the large close-up is found.
- OpenCV Extra `david1.jpg`: one face, score 0.919; the low-resolution face with glasses is found.
- OpenCV `fruits.jpg`: no detections.
- Zoo `example_outputs/largest_selfie.jpg`: 138 detections. This source already
  contains green boxes and colored landmarks. Our cyan rectangles/red landmarks
  find many foreground faces, but many background faces are absent. The altered
  input makes this a smoke test, not a clean recall comparison with the upstream
  output. No exhaustive annotation or accuracy metric was performed.

The two integration tests exercise the CUDA grid/stride/score decode, BGR packing
and asymmetric padding, invalid/overlapping-box suppression and bearing geometry.
The probe's HTTP path also consumed one local Soma-wire fixture with a real JPEG:
its epoch, sequence and two capture times survived; its PNG was byte-identical to
file input of the same JPEG. This does not establish live Wireless camera behavior.
No robot motors, live pile import, CPU model reference, or Python inference were
used. The model-loading time and cold CUDA compilation/autotuning are outside the
warm-frame measurements. A profiler build on these hosts needed
`BINDGEN_EXTRA_CLANG_ARGS='-isystem /usr/lib/gcc/aarch64-linux-gnu/13/include'` because
the installed libclang had no resource header directory; that host path is not
part of the model or default build.
