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

JPEG decoding, suppression, face selection and control arithmetic run on the CPU.
Every learned convolution/matrix operation runs on CUDA (`Cuda<f32, i32>`).
There is no CPU model fallback. The binary uses the existing `yunet-probe` feature
and adds no dependencies.

The held stream is drained independently into a latest-only slot. A separate
100 Hz state reader keeps a bounded pose history. The camera ray is rotated into
the world using an interpolated pose at capture time; otherwise the moving head
would masquerade as a moving face. The convention is camera forward +X, image
right -Y, image down -Z, with a pinhole field of view specified by the caller.
Pose samples use Soma's own encoder-read timestamp (`joints.t`), not the
client request midpoint. Interpolation between samples remains an approximation. Cross-host use
requires synchronized wall clocks. Real camera extrinsics and lens distortion
have not been calibrated by the mock run.

At each command period, the reflex fits world angular velocity over the last
three detections. It aims 1.5 periods ahead, including observed capture age, and
caps each angular speed at twice `--face-speed-deg` (30 degrees/s by default).
Each goto lasts two periods. Soma carries the interrupted motion's velocity;
there is no separate velocity field in the request. This follows the experiments
in Soma's `tests/control.rs`. Yaw and pitch bounds are explicit arguments.
The reflex preserves translation, body yaw and antenna position; it owns head
orientation, including setting roll to zero. Soma still checks reachability.

Soma's goto reply waits for completion. The reflex keeps at most four requests
in flight, accepting only successful responses and the specific expected 409
interruption response. Unexpected errors stop the process. It never retries a
motion request. It stops issuing commands after `--lost-after` seconds without
a face (default 0.3); the last bounded goto settles, then the head holds. Frames
older than `--max-frame-age` (default 0.25 seconds), future frames and stale state
cannot command motion. A failed/ended camera or state stream ends the process;
there is no automatic reconnection. A stalled camera stops movement through the
frame-age limit. Application shutdown finishes pending requests; stream-reader
threads end with the process.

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

Concurrent gotos are not an ordered, freshness-checked command protocol. On a
network with asymmetric delay, an older request could reach Soma after a newer
one and supersede it, or arrive after the reflex stops issuing commands. The
mock run exercises loopback only. Ordered command admission with capture-age
checks at Soma remains necessary before relying on this across a physical
network. The current per-request timeout bounds waiting, not server admission.
