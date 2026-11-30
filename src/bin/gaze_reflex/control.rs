//! Small CPU control plane. No learned arithmetic lives here.
use std::collections::VecDeque;

pub type Pose = [[f64; 4]; 4];

/// How the reflex turns a pixel into a ray.
pub enum Lens {
    /// The camera's own calibration, as Soma serves it on /camera/calibration.
    Calibrated(soma_client::camera_model::CameraCalibration),
    /// A linear field-of-view guess, full horizontal and vertical, radians.
    Linear([f64; 2]),
}

impl Lens {
    /// The head-frame ray (forward, left, up) through `xy`, given in the
    /// frame's continuous pixel coordinates (the left edge of pixel 0 is 0).
    /// `Ok(None)` where a calibrated lens has no trustworthy ray (beyond the
    /// model's fold); `Err` when a calibration is for another frame size.
    pub fn head_ray(&self, xy: [f64; 2], size: [u32; 2]) -> anyhow::Result<Option<[f64; 3]>> {
        match self {
            Lens::Linear(fov) => Ok(Some([
                1.0,
                -(2.0 * xy[0] / size[0] as f64 - 1.0) * (fov[0] / 2.0).tan(),
                -(2.0 * xy[1] / size[1] as f64 - 1.0) * (fov[1] / 2.0).tan(),
            ])),
            Lens::Calibrated(c) => {
                anyhow::ensure!(
                    [c.width, c.height] == size,
                    "camera calibration is for {}x{} frames, this frame is {}x{}",
                    c.width,
                    c.height,
                    size[0],
                    size[1]
                );
                // OpenCV puts pixel centres on integers; its ray is (right, down, 1).
                Ok(c.unproject(xy[0] - 0.5, xy[1] - 0.5)
                    .map(|p| [1.0, -p[0], -p[1]]))
            }
        }
    }
}

/// Soma's neutral optical axis is +X; image right is -Y, down is -Z.
/// Rotate the camera ray into the world before estimating target velocity:
/// otherwise the head's own motion becomes fictitious face velocity.
pub fn bearing(pose: &Pose, ray: [f64; 3]) -> [f64; 2] {
    let world: [f64; 3] = std::array::from_fn(|r| (0..3).map(|c| pose[r][c] * ray[c]).sum());
    [
        world[1].atan2(world[0]),
        (-world[2]).atan2(world[0].hypot(world[1])),
    ]
}

/// Rz(yaw) Ry(pitch), preserving the translation. Gaze owns orientation only.
pub fn orient(mut pose: Pose, angles: [f64; 2]) -> Pose {
    let (sy, cy) = angles[0].sin_cos();
    let (sp, cp) = angles[1].sin_cos();
    let rotation = [
        [cy * cp, -sy, cy * sp],
        [sy * cp, cy, sy * sp],
        [-sp, 0.0, cp],
    ];
    for r in 0..3 {
        pose[r][..3].copy_from_slice(&rotation[r]);
    }
    pose
}

#[derive(Default)]
pub struct Predictor {
    samples: VecDeque<(f64, [f64; 2])>,
}
impl Predictor {
    pub fn clear(&mut self) {
        self.samples.clear();
    }
    pub fn observe(&mut self, t: f64, a: [f64; 2]) {
        if self.samples.back().is_some_and(|s| t <= s.0) {
            return;
        }
        self.samples.push_back((t, a));
        if self.samples.len() > 3 {
            self.samples.pop_front();
        }
    }
    pub fn last(&self) -> Option<(f64, [f64; 2])> {
        self.samples.back().copied()
    }
    pub fn aim(&self, now: f64, lead: f64, max_speed: f64, limits: [f64; 2]) -> Option<[f64; 2]> {
        let n = self.samples.len() as f64;
        if n == 0.0 {
            return None;
        }
        let tm = self.samples.iter().map(|s| s.0).sum::<f64>() / n;
        let variance = self.samples.iter().map(|s| (s.0 - tm).powi(2)).sum::<f64>();
        Some(std::array::from_fn(|axis| {
            let mean = self.samples.iter().map(|s| s.1[axis]).sum::<f64>() / n;
            let v = if variance > 0.0 {
                self.samples
                    .iter()
                    .map(|s| (s.0 - tm) * (s.1[axis] - mean))
                    .sum::<f64>()
                    / variance
            } else {
                0.0
            };
            (mean + v.clamp(-max_speed, max_speed) * (now + lead - tm))
                .clamp(-limits[axis], limits[axis])
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const ID: Pose = [
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 1., 0.],
        [0., 0., 0., 1.],
    ];
    #[test]
    fn camera_motion_is_not_target_motion() {
        let world = [0.3_f64, -0.08_f64];
        let target = [
            world[1].cos() * world[0].cos(),
            world[1].cos() * world[0].sin(),
            -world[1].sin(),
        ];
        for head in [[0., 0.], [0.2, 0.1], [-0.4, -0.2]] {
            let pose = orient(ID, head);
            let ray: [f64; 3] =
                std::array::from_fn(|c| (0..3).map(|r| pose[r][c] * target[r]).sum());
            let xy = [(1. - ray[1] / ray[0]) * 320., (1. - ray[2] / ray[0]) * 240.];
            let lens = Lens::Linear([std::f64::consts::FRAC_PI_2; 2]);
            let got = bearing(&pose, lens.head_ray(xy, [640, 480]).unwrap().unwrap());
            for i in 0..2 {
                assert!((got[i] - world[i]).abs() < 1e-12);
            }
            // The same linear camera as a calibration gives the same bearing.
            let c = soma_client::camera_model::CameraCalibration::pinhole(
                640,
                480,
                std::f64::consts::FRAC_PI_2,
                std::f64::consts::FRAC_PI_2,
                "t",
            );
            let got = bearing(
                &pose,
                Lens::Calibrated(c)
                    .head_ray(xy, [640, 480])
                    .unwrap()
                    .unwrap(),
            );
            for i in 0..2 {
                assert!((got[i] - world[i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn calibration_for_another_size_is_refused() {
        let c = soma_client::camera_model::CameraCalibration::pinhole(640, 480, 1.0, 1.0, "t");
        assert!(
            Lens::Calibrated(c)
                .head_ray([1.0, 1.0], [1280, 720])
                .is_err()
        );
    }
    #[test]
    fn fit_uses_time_and_caps_jump_velocity() {
        let mut p = Predictor::default();
        for t in [0., 0.08, 0.2] {
            p.observe(t, [t * 0.5, -t * 0.1]);
        }
        let a = p.aim(0.22, 0.15, 1., [1., 1.]).unwrap();
        assert!((a[0] - 0.185).abs() < 1e-12);
        p.observe(0.3, [0.7, 0.]);
        let a = p.aim(0.3, 0.15, 0.1, [0.4, 0.2]).unwrap();
        assert!(a[0] <= 0.4);
        p.clear();
        assert!(p.aim(0.4, 0.15, 1., [1., 1.]).is_none());
    }
}
