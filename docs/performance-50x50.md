# 50 × 50 embedded FieldCraft optimization

Measured 2026-11-27 on Linux x86_64, AMD Ryzen 9 7900X (24 logical CPUs),
SolidCraft CLI 0.50.0, Wasmtime/Wasm. Native application and solver sources were
not rebuilt or modified. Load averages stayed below 1. GPU rendering was excluded.

The production 0.6.0 package refuses this grid before solving: the mesher accepts
2,048 cells and the topology wrapper accepts 1,024. The baseline measurement
changes only those plugin guards to admit 50 × 50; it retains the old solve loop.
The comparison uses the cached assembly/constraint workflow in 0.6.1. Both use
the identical vendored FieldCraft source, 128 MiB, 30 s and 500 billion fuel.

## Case and protocol

`tests/integrated-2d-50x50.json`, with visualization disabled for timing: 100 × 60 × 3 mm
plate, left edge fixed, 100 N downward force shared over the right edge, E=70,000 MPa,
nu=0.33, 2,500 quad4 cells, 2,601 nodes / 5,202 DOFs before supports, volume fraction
0.6, sensitivity radius 1.5 cells, cut threshold 0.25, 20 density updates. Both
actually complete all 20 updates (iteration limit, not convergence), 23 FEA solves
including the original baseline and retained-solid verification.

One warm-up per package, then three alternating before/after runs, same fixture,
separate scratch installation profiles. Times below are `plugin.run` command ms
from installed CLI `run --results --timings`; installation time is excluded.

| Run | Uncapped old loop (ms) | Cached FieldCraft loop (ms) |
| --- | ---: | ---: |
| 1 | 4614.563 | 2375.699 |
| 2 | 4515.759 | 2423.056 |
| 3 | 4585.484 | 2432.323 |
| Median | 4585.484 | 2423.056 |
| Range | 4515.759–4614.563 | 2375.699–2432.323 |

The measured median is 47.2% lower (1.89× throughput). This measures one case, not
a guarantee for other grids, materials or machines. Main meshing and final
verification remain full embedded FieldCraft operations.

## Numerical and geometry equivalence

Both remove the same 904 cell labels and retain the same 1,596; maximum per-cell
density difference is 2.089e-10. Verified compliance is 1.63991196746037 N·mm
(equal within 1e-8 relative). Resultant imbalance is below 3e-10 N per component.
The exact CAD body is unchanged in both runs. Identical retained cell labels and
coordinates produce identical display topology; no model decision was skipped.

The loop reuses cached element matrices, CSR scatter indices, the node graph,
loads and FieldCraft constraint reduction. Spatial bins replace the all-pairs
filter search without changing neighbors or their summation order. Each update
still performs FieldCraft sparse reduction and Cholesky factorization. FieldCraft's
public API does not expose symbolic refactorization reuse; this change does not
claim to cache that part. No per-cell material definitions or unused stress
recovery are rebuilt per density update. Full static FEA independently verifies
the retained mesh and supplies its plotted stresses.

Regression tests compare heterogeneous-density cached solves with complete
FieldCraft solves in 2D and 3D, with fixed and inclined-roller restraints, and
compare local filter neighborhoods against an exhaustive reference on
anisotropic grids with holes. Host cases cover 50 × 50 FEA and rendered topology.
The raw paired timing summary is in `performance-50x50.json`.
