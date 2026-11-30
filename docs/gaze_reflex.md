# Camera-to-gaze reflex

`gaze_reflex` consumes Soma's held JPEG camera stream, detects faces with YuNet
on CUDA, and sends interruptible head gotos. Images live only in memory. It never
writes to a pile. Its model source is an explicit model pile, imported with
`yunet_import` as described in [yunet.md](yunet.md).

This binary belongs beside `yunet_probe`: Mary owns the learned detector and GPU
runtime; Soma owns device IO, interpolation and workspace checks. A cognitive
process can start or stop this reflex without receiving every frame. There is no
attention-selection API yet; the reflex follows the largest face initially and
then the face closest to the previous world bearing. After losing it for the
configured timeout, selection starts over.

```sh
cargo build --release --locked --features yunet-probe --bin gaze_reflex
# Example: a separately started loopback Soma mock, never a default robot.
target/release/gaze_reflex --pile /scratch/yunet.pile \
  --soma http://127.0.0.1:18081 --horizontal-fov 120 --vertical-fov 90 \
  --hz 10 --seconds 12.1 --trace
```

The FOV flags are only the fallback for a Soma that serves no calibration (see
"The lens" below).

JPEG decoding, suppression, face selection and control arithmetic run on the CPU.
Every learned convolution/matrix operation runs on CUDA (`Cuda<f32, i32>`).
There is no CPU model fallback. The binary uses the existing `yunet-probe` feature
and adds no dependencies.

The held stream is drained independently into a latest-only slot. A separate
100 Hz state reader keeps a bounded pose history. The camera ray is rotated into
the world using an interpolated pose at capture time; otherwise the moving head
would masquerade as a moving face. The convention is camera forward +X, image
right -Y, image down -Z.
Pose samples use Soma's own encoder-read timestamp (`joints.t`), not the
client request midpoint. Interpolation between samples remains an approximation. Cross-host use
requires synchronized wall clocks. Real camera extrinsics (the camera's offset
and tilt in the head) are not modelled: the camera ray is treated as the head's.

## The lens

At startup the reflex reads `GET /camera/calibration` from Soma
(`soma_client::camera_model`): OpenCV's pinhole `K` and up to twelve distortion
coefficients, already carried onto the stream's frame size. A face's pixel centre
is turned into a ray by iterative undistortion (damped Newton, checked against
the model's fold), so bearings follow the real lens. It prints which lens it uses
on one stderr line (`gaze_reflex lens: ...`) and as a `lens` trace event:

- 200: the calibration. Every frame's size must equal the calibration's, or the
  reflex stops: a calibration is never rescaled silently.
- 404: Soma has none (its body says why). The reflex falls back to a linear
  field of view, `--horizontal-fov` and `--vertical-fov`, and says so. Without
  those flags it refuses to start.
- 503 means no frame has fixed the size yet; the reflex retries for 15 s.
- `--ignore-calibration` forces the linear model, for comparisons.

A face whose pixel has no trustworthy ray (beyond the distortion model's fold,
possible only in the corners of a view wider than the calibration image) is not
an observation.

On the Reachy Mini Wireless at 1280x720, libcamera streams the IMX708's 2x2-binned
mode cropped to the sensor's central 3072x1728. A linear FOV there is off by up to
1.2 degrees at the frame's corners, most of it the principal point sitting 13.7 px
below the centre. Getting the sensor mode wrong costs far more: the binned
full-field reading differs by up to 13 degrees at the edges. See Soma's
`deploy/reachy-mini-wireless/README.md`.

At each command period, the reflex fits world angular velocity over the last
three detections. It aims 1.5 periods ahead, including observed capture age, and
caps each angular speed at twice `--face-speed-deg` (30 degrees/s by default).
Each goto lasts two periods. Soma carries the interrupted motion's velocity;
there is no separate velocity field in the request. This follows the experiments
in Soma's `tests/control.rs`. Yaw and pitch bounds are explicit arguments.
The reflex preserves translation, body yaw and antenna position; it owns head
orientation, including setting roll to zero. Soma still checks reachability.

Soma's goto reply waits for completion. The reflex keeps at most four requests
in flight, accepting only successful responses and the two expected 409s: an
interruption by a newer goto, and a refusal at admission (below). Unexpected
errors stop the process. It never retries a motion request. A goto is sent only
when an observation newer than the last sent one exists, so while the face is
missing the last bounded goto settles and the head holds; after `--lost-after`
seconds without a face (default 0.3) the predictor starts over. Frames
older than `--max-frame-age` (default 0.25 seconds), future frames and stale state
cannot command motion. A failed/ended camera or state stream ends the process;
there is no automatic reconnection. A stalled camera stops movement through the
frame-age limit. Application shutdown finishes pending requests; stream-reader
threads end with the process.

Every goto names its `basis`, the `epoch` and `capture_mono_ns` of the frame it
was derived from, and `max_age_ms` (`--max-frame-age`, 250 ms by default). Soma
admits it only if that frame is newer, on the robot's monotonic clock, than the
frame of the last admitted goto, and no older than `max_age_ms` when Soma's
control loop takes it; a refused goto changes no motion and answers 409 with a
`rejected` reason (`soma_client::motion`). So a goto delayed on the network
behind a newer one cannot pull the head back, and the freshness check needs no
clock synchronisation. With `--trace`, refusals appear as `refused` events.

`--trace` emits scalar observations and command targets only. The optional
`camera_seq`, `capture_mono_ns`, and `capture_unix_ns` fields on each goto carry
observation provenance. Normal Soma ignores those fields. Its `gaze_mock`
example validates them against actually published frames to measure capture to
HTTP receipt on one host. No image, face crop or embedding is archived.

## Mock validation

Soma's `examples/gaze_mock.rs` uses a caller-supplied real face photograph,
projected relative to the observed mock head. Its ordinary router and actual
50 Hz motor loop run over `MockMotorBus`. The fixture records a 30-degree/s
triangle sweep, a 50-degree jump, and blank frames. See Soma's
`docs/gaze_mock.md` for the measurement definitions. In particular, actual timer
jitter affects finite-difference jerk; it is not the deterministic plan jerk.

Unit tests cover camera-motion compensation and timestamped bounded prediction.
The mock exercise qualifies pipeline/control integration, not face-recognition
quality, physical motor dynamics, clock synchronization or a real camera mount.
Run the physical trial separately with someone present.

The current shared model loader opens the file with append permission, even
though this reader performs no writes. It therefore needs a writable file;
this is not an operating-system read-only capability.

Ordering and freshness are checked by Soma at admission, as described above;
Soma's `gaze_mock` has a seam (`--delay-at-s`, `--delay-ms`) that holds one goto
so newer ones overtake it, and a control (`--delay-strip-basis`) that shows the
pull-back without admission. A request that is delayed past `max_age_ms` is
refused even when nothing newer arrived. This is loopback evidence, not a
measurement of a physical network.
