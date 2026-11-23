//! Throwaway operand toggles.
use crate::models::inkling::seam::Bk;
use burn::prelude::*;
use burn::tensor::{DType, Distribution};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
pub const KERNEL: usize = 0; // long calls: 0 mma, 1 tiled, 2 flash
pub const QL: usize = 1; // long calls Q: 0 f32, 1 bf16 (tiled, flash)
pub const QS: usize = 2; // short calls Q: 0 f32, 1 bf16
pub const KVT: usize = 3; // 0 bf16, 1 f32 (tiled, flash)
pub const P: usize = 4; // mma 0 split, 1 one bf16; tiled 0 f32, 1 bf16
pub const BIAS: usize = 5; // 0 burn matmul, 1 f32 elementwise, 2 that in bf16
pub const MMX: usize = 6; // tiled products: 0 burn matmul, 1 f32 elementwise
pub const NOISE: usize = 7; // seed, 0 off: Q * (1 + 1e-6 N)
static T: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];
pub fn get(i: usize) -> usize {
    static ENV: std::sync::Once = std::sync::Once::new();
    ENV.call_once(|| {
        if let Ok(v) = std::env::var("MINI_ARM") {
            set(&v);
        }
    });
    T[i].load(SeqCst)
}
pub fn set(spec: &str) {
    for (i, v) in spec.split('.').enumerate() {
        T[i].store(v.parse().expect("arm"), SeqCst);
    }
}
pub fn bf<const D: usize>(t: Tensor<Bk, D>, on: bool) -> Tensor<Bk, D> {
    if on { t.cast(DType::BF16).cast(DType::F32) } else { t }
}
/// `a @ b` with f32 elementwise products and an f32 reduction.
pub fn exact2(a: Tensor<Bk, 2>, b: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
    let [m, k] = a.dims();
    let [_, n] = b.dims();
    let mut acc: Tensor<Bk, 2> = Tensor::zeros([m, n], &a.device());
    for i in 0..k {
        acc = acc + a.clone().slice([0..m, i..i + 1]).matmul_outer(b.clone().slice([i..i + 1, 0..n]));
    }
    acc
}
pub trait Outer {
    fn matmul_outer(self, b: Tensor<Bk, 2>) -> Tensor<Bk, 2>;
}
impl Outer for Tensor<Bk, 2> {
    fn matmul_outer(self, b: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
        self * b // [m,1] * [1,n] broadcast
    }
}
pub fn exact3(a: Tensor<Bk, 3>, b: Tensor<Bk, 3>) -> Tensor<Bk, 3> {
    let [g, m, k] = a.dims();
    let [_, _, n] = b.dims();
    let mut acc: Tensor<Bk, 3> = Tensor::zeros([g, m, n], &a.device());
    for i in 0..k {
        acc = acc + a.clone().slice([0..g, 0..m, i..i + 1]) * b.clone().slice([0..g, i..i + 1, 0..n]);
    }
    acc
}
pub fn mm3(a: Tensor<Bk, 3>, b: Tensor<Bk, 3>) -> Tensor<Bk, 3> {
    if get(MMX) == 1 { exact3(a, b) } else { a.matmul(b) }
}
pub fn bias(rel: Tensor<Bk, 2>, proj: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
    match get(BIAS) {
        0 => rel.matmul(proj),
        1 => exact2(rel, proj),
        _ => bf(exact2(rel, proj), true),
    }
}
pub fn noise(q: Tensor<Bk, 3>) -> Tensor<Bk, 3> {
    let s = get(NOISE);
    if s == 0 {
        return q;
    }
    use std::sync::atomic::AtomicU64;
    static N: AtomicU64 = AtomicU64::new(0);
    static LAST: AtomicU64 = AtomicU64::new(0);
    if LAST.swap(s as u64, SeqCst) != s as u64 {
        N.store(0, SeqCst);
    }
    let mut x = (s as u64) << 32 | N.fetch_add(1, SeqCst);
    let n = q.dims().iter().product::<usize>();
    // 16-bit LCG uniforms on the host, scaled to +-1e-6
    let v: Vec<f32> = (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            1.0 + ((x >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * 1e-6
        })
        .collect();
    let dims = q.dims();
    let m = Tensor::<Bk, 1>::from_data(TensorData::new(v, [n]), &q.device()).reshape(dims);
    let _ = Distribution::Default;
    q * m
}
