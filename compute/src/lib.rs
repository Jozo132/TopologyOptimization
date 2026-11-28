//! Original matrix-free structured elasticity, Galerkin multigrid and SIMP backend.
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod fields;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub mod gpu;
mod grid;
mod multigrid;
mod operator;
mod optimize;
pub mod request;
mod solve;
mod support;
pub use fields::von_mises;
pub use grid::{Grid, Material};
pub use operator::{Boundary, Operator};
pub use optimize::{History, OptimizeOptions, Optimized, optimize};
pub use solve::{Control, Event, PreparedSolver, Solution, SolveOptions, solve};
pub type Result<T> = std::result::Result<T, String>;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;

/// Reference corner order shared with the versioned structured-grid protocol.
pub fn corner(index: usize) -> [usize; 3] {
    grid::CORNERS.get(index).copied().unwrap_or([0; 3])
}

// Four fixed reduction lanes expose SIMD without fast-math, FMA or unsafe code.
#[inline]
pub(crate) fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let (aa, at) = a.as_chunks::<4>();
    let (bb, bt) = b.as_chunks::<4>();
    let mut lane = [0.; 4];
    for (a, b) in aa.iter().zip(bb) {
        lane[0] += a[0] * b[0];
        lane[1] += a[1] * b[1];
        lane[2] += a[2] * b[2];
        lane[3] += a[3] * b[3];
    }
    (lane[0] + lane[1]) + (lane[2] + lane[3]) + at.iter().zip(bt).map(|(a, b)| a * b).sum::<f64>()
}
