//! Zero-training shared-ear prosody projection (`TokAdd_Unif`) for Inkling 2 Mini.
//!
//! Aligns active-speech mid-depth `Vox_L16` encoder frames (`[n_frames, 1280]`, captured
//! from the same single Voxtral streaming pass via `mary::hear::Ears::listen_with_prosody`)
//! onto the transcript's Mini token span and projects them on the device through a
//! deterministic, norm-matched semi-orthogonal isometry `Q_iso: [1280, 2304]`
//! (`Q Q^T = I`) for additive modulation `E_mini(tok_i) + alpha * Q_iso(frame_i)`
//! with zero extra KV-cache tokens, zero trained parameters, and zero CPU matmuls
//! (Goal `e97f1ce7`, Wiki `89576676`).

use anyhow::{Result, ensure};
use burn::tensor::{Tensor, TensorData, backend::Backend};

/// Canonical Voxtral `FastEncoder` hidden dimension (`Vox_L16`).
pub const VOXTRAL_ENC_DIM: usize = 1280;
/// Canonical Inkling 2 Mini hidden dimension.
pub const MINI_HIDDEN_DIM: usize = 2304;
/// Deterministic seed for the canonical Voxtral -> Mini semi-orthogonal basis.
pub const CANONICAL_SEED: u64 = 0x5EED_0EA2_2026_1215;

/// Number of device Newton-Schulz polar iterations (`X_{k+1} = 0.5 * (3I - X_k X_k^T) X_k`)
/// from `X_0 = G / ||G||_F`. Since `0 < sigma_max(X_0) <= 1 < sqrt(3)`, 20 iterations
/// drive every singular value of `1280 x 2304` (and square well-conditioned) Gaussian
/// draws to `1.0` within `f32` precision directly on the device.
const NEWTON_SCHULZ_ITERS: usize = 20;

/// Parse little-endian raw `f32` bytes into `(frames, n_frames)` for
/// [`VOXTRAL_ENC_DIM`]-wide active-speech `Vox_L16` prosody frames, rejecting
/// empty payloads, misaligned widths, and non-finite values.
pub fn parse_voxtral_prosody_f32_bytes(bytes: &[u8]) -> Result<(Vec<f32>, usize)> {
    let stride = VOXTRAL_ENC_DIM * 4;
    ensure!(
        !bytes.is_empty() && bytes.len() % stride == 0,
        "Voxtral prosody payload of {} bytes is not a non-empty multiple of {stride}",
        bytes.len()
    );
    let n_frames = bytes.len() / stride;
    let mut frames = Vec::with_capacity(n_frames * VOXTRAL_ENC_DIM);
    for chunk in bytes.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        ensure!(v.is_finite(), "Voxtral prosody payload contains non-finite value");
        frames.push(v);
    }
    Ok((frames, n_frames))
}

/// Deterministic norm-matched semi-orthogonal linear map `R^{in_dim} -> R^{out_dim}`
/// (`in_dim <= out_dim`, orthonormal rows `Q Q^T = I_{in_dim}` held on device `B`,
/// scaled so unit-RMS inputs map to `target_rms` output RMS).
#[derive(Clone, Debug)]
pub struct OrthoIsometry<B: Backend> {
    in_dim: usize,
    out_dim: usize,
    target_rms: f32,
    device: B::Device,
    /// Device-resident `[in_dim, out_dim]` orthonormal basis (`Q Q^T = I`).
    basis: Tensor<B, 2>,
}

impl<B: Backend> OrthoIsometry<B> {
    /// Construct a deterministic semi-orthogonal `[in_dim, out_dim]` basis on `device`
    /// via seeded Box-Muller Gaussian draws followed by device-side Newton-Schulz
    /// polar orthonormalization (`Q Q^T = I_{in_dim}`, zero CPU matmuls).
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        target_rms: f32,
        seed: u64,
        device: B::Device,
    ) -> Result<Self> {
        ensure!(
            in_dim > 0 && in_dim <= out_dim,
            "OrthoIsometry requires 0 < in_dim ({in_dim}) <= out_dim ({out_dim})"
        );
        ensure!(
            target_rms.is_finite() && target_rms > 0.0,
            "OrthoIsometry requires finite positive target_rms, got {target_rms}"
        );
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_u = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        };
        let mut next_gauss = || -> f64 {
            let u1 = next_u().max(1e-12);
            let u2 = next_u();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };

        let n = in_dim * out_dim;
        let mut raw = Vec::with_capacity(n);
        let mut frob_sq = 0.0f64;
        for _ in 0..n {
            let g = next_gauss();
            frob_sq += g * g;
            raw.push(g);
        }
        let frob = frob_sq.sqrt();
        ensure!(frob > 1e-10, "degenerate Gaussian draw");
        let init: Vec<f32> = raw.into_iter().map(|v| (v / frob) as f32).collect();

        let mut three_eye_flat = vec![0.0f32; in_dim * in_dim];
        for i in 0..in_dim {
            three_eye_flat[i * in_dim + i] = 3.0;
        }
        let three_eye = Tensor::<B, 2>::from_data(
            TensorData::new(three_eye_flat, [in_dim, in_dim]),
            &device,
        );
        let mut x = Tensor::<B, 2>::from_data(TensorData::new(init, [in_dim, out_dim]), &device);

        for _ in 0..NEWTON_SCHULZ_ITERS {
            let gram = x.clone().matmul(x.clone().transpose());
            x = (three_eye.clone() - gram).matmul(x).mul_scalar(0.5);
        }

        Ok(Self {
            in_dim,
            out_dim,
            target_rms,
            device,
            basis: x,
        })
    }

    /// Canonical Voxtral `L16` (`1280`) -> Inkling 2 Mini (`2304`) isometry on `device`.
    pub fn voxtral_to_mini(target_rms: f32, device: B::Device) -> Result<Self> {
        Self::new(
            VOXTRAL_ENC_DIM,
            MINI_HIDDEN_DIM,
            target_rms,
            CANONICAL_SEED,
            device,
        )
    }

    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    pub fn target_rms(&self) -> f32 {
        self.target_rms
    }

    /// Device-resident `[in_dim, out_dim]` orthonormal basis tensor (`Q Q^T = I`).
    pub fn basis(&self) -> &Tensor<B, 2> {
        &self.basis
    }

    /// Linearly align `n_frames` active-speech frames (`[n_frames, in_dim]`) onto
    /// `n_tokens` transcript tokens (`TokAdd_Unif`), RMS-normalize each aligned frame,
    /// upload `[n_tokens, in_dim]` to `self.device`, and project on the device by
    /// `alpha * Q_iso` into `[n_tokens, out_dim]`.
    pub fn align_and_project(
        &self,
        frames: &[f32],
        n_frames: usize,
        n_tokens: usize,
        alpha: f32,
    ) -> Result<Tensor<B, 2>> {
        self.align_and_project_slice(frames, n_frames, n_tokens, 0, n_tokens, alpha)
    }

    /// Compute rows `slice_start..slice_start + slice_len` of the full
    /// `total_tokens`-wide `TokAdd_Unif` alignment on `self.device`. Because each
    /// aligned row depends only on its token index inside `0..total_tokens`,
    /// splitting a spoken utterance across chunk boundaries or an interrupted
    /// resume yields the exact same projection as projecting it whole.
    pub fn align_and_project_slice(
        &self,
        frames: &[f32],
        n_frames: usize,
        total_tokens: usize,
        slice_start: usize,
        slice_len: usize,
        alpha: f32,
    ) -> Result<Tensor<B, 2>> {
        ensure!(total_tokens > 0, "align_and_project_slice requires total_tokens > 0");
        ensure!(slice_len > 0, "align_and_project_slice requires slice_len > 0");
        ensure!(
            slice_start
                .checked_add(slice_len)
                .is_some_and(|end| end <= total_tokens),
            "slice {}..+{} exceeds total_tokens {total_tokens}",
            slice_start,
            slice_len
        );
        ensure!(alpha.is_finite(), "alpha must be finite, got {alpha}");
        ensure!(
            frames.len() == n_frames.saturating_mul(self.in_dim),
            "frames len {} != n_frames ({n_frames}) * in_dim ({})",
            frames.len(),
            self.in_dim
        );
        if alpha == 0.0 || n_frames == 0 {
            return Ok(Tensor::zeros([slice_len, self.out_dim], &self.device));
        }
        ensure!(
            frames.iter().all(|v| v.is_finite()),
            "frames contains non-finite values"
        );

        // If input x has unit RMS (||x||_2 = sqrt(in_dim)), then since Q Q^T = I,
        // ||x Q||_2 = sqrt(in_dim), so RMS(x Q) = sqrt(in_dim / out_dim).
        // Multiply by target_rms * sqrt(out_dim / in_dim) to match target_rms exactly.
        let scale = alpha * self.target_rms * (self.out_dim as f32 / self.in_dim as f32).sqrt();
        let mut aligned = vec![0.0f32; slice_len * self.in_dim];

        for local_i in 0..slice_len {
            let ti = slice_start + local_i;
            let pos = if total_tokens == 1 || n_frames == 1 {
                0.0f32
            } else {
                ti as f32 * (n_frames - 1) as f32 / (total_tokens - 1) as f32
            };
            let lo = (pos.floor() as usize).min(n_frames - 1);
            let hi = (lo + 1).min(n_frames - 1);
            let w = pos - lo as f32;
            let a = &frames[lo * self.in_dim..(lo + 1) * self.in_dim];
            let b = &frames[hi * self.in_dim..(hi + 1) * self.in_dim];
            let dst = &mut aligned[local_i * self.in_dim..(local_i + 1) * self.in_dim];
            let mut sq = 0.0f64;
            for j in 0..self.in_dim {
                let v = a[j] * (1.0 - w) + b[j] * w;
                dst[j] = v;
                sq += (v as f64) * (v as f64);
            }
            let rms = (sq / self.in_dim as f64).sqrt() as f32;
            if rms < 1e-8 {
                dst.fill(0.0);
            } else {
                let coeff = scale / rms;
                for v in dst.iter_mut() {
                    *v *= coeff;
                }
            }
        }

        let x = Tensor::<B, 2>::from_data(
            TensorData::new(aligned, [slice_len, self.in_dim]),
            &self.device,
        );
        Ok(x.matmul(self.basis.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::{NdArray, NdArrayDevice};

    type Cpu = NdArray<f32>;

    #[test]
    fn ortho_isometry_preserves_orthonormality_and_target_rms() {
        let dev = NdArrayDevice::Cpu;
        let iso = OrthoIsometry::<Cpu>::new(16, 32, 0.75, 42, dev).unwrap();
        // Verify Q Q^T = I_16 via device matmul
        let gram: Vec<f32> = iso
            .basis
            .clone()
            .matmul(iso.basis.clone().transpose())
            .into_data()
            .to_vec()
            .unwrap();
        for i in 0..16 {
            for j in 0..16 {
                let dot = gram[i * 16 + j];
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot - want).abs() < 1e-4, "Q Q^T[{i},{j}]={dot}");
            }
        }
        // Two frames -> 3 tokens at alpha=1.0 must each have RMS == 0.75
        let frames: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.37).sin() + 0.1).collect();
        let proj: Vec<f32> = iso
            .align_and_project(&frames, 2, 3, 1.0)
            .unwrap()
            .into_data()
            .to_vec()
            .unwrap();
        assert_eq!(proj.len(), 3 * 32);
        for t in 0..3 {
            let row = &proj[t * 32..(t + 1) * 32];
            let rms = (row.iter().map(|v| v * v).sum::<f32>() / 32.0).sqrt();
            assert!((rms - 0.75).abs() < 1e-4, "tok {t} rms={rms}");
        }
        // alpha == 0.0 yields exact zeros
        let zeros: Vec<f32> = iso
            .align_and_project(&frames, 2, 3, 0.0)
            .unwrap()
            .into_data()
            .to_vec()
            .unwrap();
        assert!(zeros.iter().all(|&v| v == 0.0));
        // Single-token / single-frame edge cases
        let one: Vec<f32> = iso
            .align_and_project(&frames[..16], 1, 1, 0.5)
            .unwrap()
            .into_data()
            .to_vec()
            .unwrap();
        let rms1 = (one.iter().map(|v| v * v).sum::<f32>() / 32.0).sqrt();
        assert!((rms1 - 0.375).abs() < 1e-4, "single rms={rms1}");
    }

    #[test]
    fn ortho_isometry_slice_matches_full_projection_exactly() {
        let dev = NdArrayDevice::Cpu;
        let iso = OrthoIsometry::<Cpu>::new(16, 32, 0.9, 7, dev).unwrap();
        let frames: Vec<f32> = (0..7 * 16).map(|i| ((i as f32) * 0.23).cos() + 0.05).collect();
        let full: Vec<f32> = iso
            .align_and_project(&frames, 7, 12, 0.5)
            .unwrap()
            .into_data()
            .to_vec()
            .unwrap();
        let head: Vec<f32> = iso
            .align_and_project_slice(&frames, 7, 12, 0, 5, 0.5)
            .unwrap()
            .into_data()
            .to_vec()
            .unwrap();
        let tail: Vec<f32> = iso
            .align_and_project_slice(&frames, 7, 12, 5, 7, 0.5)
            .unwrap()
            .into_data()
            .to_vec()
            .unwrap();
        let mut combined = head;
        combined.extend_from_slice(&tail);
        assert_eq!(combined.len(), full.len());
        let max_diff = combined
            .iter()
            .zip(&full)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "slice vs full max_diff={max_diff}");
        assert!(iso.align_and_project_slice(&frames, 7, 12, 8, 5, 0.5).is_err());
        assert!(iso.align_and_project_slice(&frames, 7, 12, 0, 0, 0.5).is_err());
    }

    #[test]
    fn parse_voxtral_prosody_f32_bytes_validates_geometry_and_finiteness() {
        assert!(parse_voxtral_prosody_f32_bytes(&[]).is_err());
        assert!(parse_voxtral_prosody_f32_bytes(&[0u8; 16]).is_err());
        let mut good = vec![0u8; 2 * VOXTRAL_ENC_DIM * 4];
        good[0..4].copy_from_slice(&1.25f32.to_le_bytes());
        let (frames, n) = parse_voxtral_prosody_f32_bytes(&good).unwrap();
        assert_eq!(n, 2);
        assert_eq!(frames.len(), 2 * VOXTRAL_ENC_DIM);
        assert_eq!(frames[0], 1.25);
        good[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(parse_voxtral_prosody_f32_bytes(&good).is_err());
    }

    #[test]
    fn ortho_isometry_rejects_bad_geometry() {
        let dev = NdArrayDevice::Cpu;
        assert!(OrthoIsometry::<Cpu>::new(32, 16, 1.0, 1, dev).is_err());
        assert!(OrthoIsometry::<Cpu>::new(0, 16, 1.0, 1, dev).is_err());
        assert!(OrthoIsometry::<Cpu>::new(8, 16, 0.0, 1, dev).is_err());
        let iso = OrthoIsometry::<Cpu>::new(8, 16, 1.0, 1, dev).unwrap();
        assert!(iso.align_and_project(&[1.0; 8], 1, 0, 1.0).is_err());
        assert!(iso.align_and_project(&[1.0; 7], 1, 2, 1.0).is_err());
        assert!(iso.align_and_project(&[f32::NAN; 8], 1, 2, 1.0).is_err());
    }
}
