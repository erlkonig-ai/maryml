//! On-device upload and row-scoped CUDA steering kernels for Mistral 5 Nano (`6064dc82`).

use anyhow::Result;
use cubecl::server::Handle;

pub use super::super::steer::{NANO_HIDDEN, NANO_WIDE_DIM, NanoSteerGate, NanoSteerSpec};
use super::DeviceModel;

pub(super) struct DeviceSteer {
    pub(super) spec: NanoSteerSpec,
    /// `None` when `spec.strength == 0.0` so a sham spec allocates and uploads zero GPU bytes.
    delta_dev: Option<Handle>,
    gate_w_dev: Option<Handle>,
    gate_bias: f32,
}

impl DeviceSteer {
    pub(super) fn from_spec(model: &DeviceModel, spec: &NanoSteerSpec) -> Result<Self> {
        spec.validate()?;
        if !spec.is_nonzero() {
            return Ok(Self {
                spec: spec.clone(),
                delta_dev: None,
                gate_w_dev: None,
                gate_bias: 0.0,
            });
        }
        let wide_d = spec.wide_delta();
        let d_bytes: Vec<u8> = wide_d.iter().flat_map(|v| v.to_le_bytes()).collect();
        let delta_dev = Some(model.g.upload(&d_bytes));
        let (gate_w_dev, gate_bias) = match spec.wide_gate() {
            Some((w, b)) => {
                let w_bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
                (Some(model.g.upload(&w_bytes)), b)
            }
            None => (None, 0.0),
        };
        Ok(Self {
            spec: spec.clone(),
            delta_dev,
            gate_w_dev,
            gate_bias,
        })
    }

    #[cfg(test)]
    pub(super) fn has_device_buffers(&self) -> bool {
        self.delta_dev.is_some() || self.gate_w_dev.is_some()
    }

    /// Apply this session's steering strictly to `x[row_start .. row_start + row_count]`.
    pub(super) fn apply_rows(
        &self,
        model: &DeviceModel,
        x: &Handle,
        row_start: usize,
        row_count: usize,
    ) {
        let Some(delta_dev) = &self.delta_dev else {
            return;
        };
        if row_count == 0 || !self.spec.is_nonzero() {
            return;
        }
        let strength_bits = self.spec.strength.to_bits() as usize;
        if let Some(gate_w) = &self.gate_w_dev {
            let bias_bits = self.gate_bias.to_bits() as usize;
            model.g.run(
                "add_steer_gated_wide",
                row_count,
                1,
                256,
                &[x, delta_dev, gate_w],
                &[row_start, row_count, strength_bits, bias_bits],
            );
        } else {
            let total = row_count * NANO_WIDE_DIM;
            model.g.run(
                "add_steer_wide",
                total.div_ceil(256),
                1,
                256,
                &[x, delta_dev],
                &[row_start, row_count, strength_bits],
            );
        }
    }
}
