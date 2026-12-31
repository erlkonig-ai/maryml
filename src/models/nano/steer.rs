//! Live per-session residual activation steering specification for Mistral 5 Nano (`6064dc82`).
//!
//! Pure data and validation types live here unconditionally (no CUDA dependency) so
//! CPU-only `drive` builds and cross-platform callers share the exact spec type.
//! Device upload and CUDA kernels live in `mary::models::nano::cuda::steer`.
//!
//! Honoring JP's non-negative steering boundary (`wiki 39e4f833`), `strength` must be
//! finite and `>= 0.0` (`0.0` is a zero-overhead sham no-op). Analog touch-to-alpha
//! mapping reuses `soma-client::tactile::CtAfferentFilter` rather than duplicating
//! a second C-tactile filter here.

use anyhow::{Result, ensure};

use super::slots;

pub const NANO_HIDDEN: usize = 3072;
pub const NANO_WIDE_DIM: usize = 3 * NANO_HIDDEN; // 9216 BF16 elements per token row

/// Optional on-device closed-loop linear gate `g(h) = sigmoid(h · weight + bias)`
/// evaluated directly on the live wide residual `x` at [`NanoSteerSpec::target_slot`]
/// before adding `strength * g(h) * delta` (`0` extra passes, `0` CPU syncs).
#[derive(Clone, Debug, PartialEq)]
pub struct NanoSteerGate {
    /// Gate weight vector of length `3072` (averaged across the 3 residual streams)
    /// or `9216` (per-stream wide residual weights).
    pub weight: Vec<f32>,
    /// Scalar gate bias.
    pub bias: f32,
}

/// Live per-session activation steering specification for Mistral 5 Nano.
#[derive(Clone, Debug, PartialEq)]
pub struct NanoSteerSpec {
    /// Physical Nano slot index after whose completion `delta` is added
    /// (must be one of `slots()`, e.g. `21`, `30`, `39`, `48`).
    pub target_slot: usize,
    /// Additive perturbation of length `3072` (broadcast identically across all 3
    /// residual streams) or `9216` (explicit 3-stream wide residual vector).
    pub delta: Vec<f32>,
    /// Non-negative scalar gain (`>= 0.0`; `0.0` is a zero-overhead sham no-op).
    pub strength: f32,
    /// When `true`: during non-verify `append`/`append_image`, applies only to the
    /// final token of the final chunk; during `speculative_verify`, applies to every
    /// candidate decode row in the speculative batch so partial acceptance
    /// (`commit_speculative(k)`) matches serial `append([tok])` bit-for-bit.
    /// When `false`: broadcasts across all tokens of every chunk.
    pub last_token_only: bool,
    /// Optional closed-loop on-device linear gate modulating `delta` by `sigmoid(h · w + b)`.
    pub gate: Option<NanoSteerGate>,
}

impl NanoSteerSpec {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            slots().any(|(i, _, _)| i == self.target_slot),
            "invalid Nano steer target_slot {}",
            self.target_slot
        );
        ensure!(
            self.delta.len() == NANO_HIDDEN || self.delta.len() == NANO_WIDE_DIM,
            "NanoSteerSpec delta len {} must be {NANO_HIDDEN} or {NANO_WIDE_DIM}",
            self.delta.len()
        );
        ensure!(
            self.delta.iter().all(|v| v.is_finite()),
            "NanoSteerSpec delta contains non-finite values"
        );
        ensure!(
            self.strength.is_finite() && self.strength >= 0.0,
            "NanoSteerSpec strength ({}) must be finite and >= 0.0",
            self.strength
        );
        if let Some(gate) = &self.gate {
            ensure!(
                gate.weight.len() == NANO_HIDDEN || gate.weight.len() == NANO_WIDE_DIM,
                "NanoSteerGate weight len {} must be {NANO_HIDDEN} or {NANO_WIDE_DIM}",
                gate.weight.len()
            );
            ensure!(
                gate.weight.iter().all(|v| v.is_finite()) && gate.bias.is_finite(),
                "NanoSteerGate contains non-finite values"
            );
        }
        Ok(())
    }

    /// True iff `strength > 0.0` (so steering will actually modify activations).
    pub fn is_nonzero(&self) -> bool {
        self.strength > 0.0
    }

    /// Expand `delta` (`3072` broadcast or `9216` wide) to a contiguous `9216` f32 vector.
    pub fn wide_delta(&self) -> Vec<f32> {
        if self.delta.len() == NANO_WIDE_DIM {
            self.delta.clone()
        } else {
            let mut out = Vec::with_capacity(NANO_WIDE_DIM);
            for _ in 0..3 {
                out.extend_from_slice(&self.delta);
            }
            out
        }
    }

    /// Expand optional gate weights (`3072` mean-across-3-streams or `9216` wide) to `9216` f32s.
    pub fn wide_gate(&self) -> Option<(Vec<f32>, f32)> {
        self.gate.as_ref().map(|gate| {
            let w = if gate.weight.len() == NANO_WIDE_DIM {
                gate.weight.clone()
            } else {
                let mut out = Vec::with_capacity(NANO_WIDE_DIM);
                let inv3 = 1.0f32 / 3.0f32;
                for _ in 0..3 {
                    out.extend(gate.weight.iter().map(|&v| v * inv3));
                }
                out
            };
            (w, gate.bias)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steer_spec_validates_slots_dims_finiteness_and_non_negative_strength() {
        let ok = NanoSteerSpec {
            target_slot: 30,
            delta: vec![0.1; NANO_HIDDEN],
            strength: 0.5,
            last_token_only: true,
            gate: Some(NanoSteerGate {
                weight: vec![0.2; NANO_WIDE_DIM],
                bias: -0.5,
            }),
        };
        assert!(ok.validate().is_ok());
        assert!(ok.is_nonzero());
        assert_eq!(ok.wide_delta().len(), NANO_WIDE_DIM);

        let mut sham = ok.clone();
        sham.strength = 0.0;
        assert!(sham.validate().is_ok());
        assert!(!sham.is_nonzero());

        let mut neg = ok.clone();
        neg.strength = -0.01;
        assert!(neg.validate().is_err(), "negative strength must be rejected");

        let mut bad_slot = ok.clone();
        bad_slot.target_slot = 999;
        assert!(bad_slot.validate().is_err());

        let mut bad_dim = ok.clone();
        bad_dim.delta = vec![0.1; 100];
        assert!(bad_dim.validate().is_err());

        let mut nan_delta = ok.clone();
        nan_delta.delta[0] = f32::NAN;
        assert!(nan_delta.validate().is_err());

        let mut bad_gate = ok;
        bad_gate.gate = Some(NanoSteerGate {
            weight: vec![0.1; 7],
            bias: 0.0,
        });
        assert!(bad_gate.validate().is_err());
    }
}
