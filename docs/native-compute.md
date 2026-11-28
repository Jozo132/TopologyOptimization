# Native compute backend 0.8.0

The normal entry point is the bundled Topology Setup GUI. It manages user-local
installation, authenticated plugin approval, an engine supervisor and login startup.
Automatic mode delegates to that managed engine. The supervisor heartbeat is used to verify startup; the plugin does not probe unapproved folders.
The package also contains an optional separate worker archive for advanced use.

The plugin is the small Wasm frontend. A separately distributed Rust worker reads
versioned numeric requests from the user's explicitly granted `compute` directory.
It uses FieldCraft quad4 plane-stress/hex8 stiffness and Gauss-point stress kernels,
without FieldCraft's desktop UI. The original embedded backend stays available.

## Numerical method and scaling

Fine operators store one element template and one stiffness factor per cell.
Disjoint output-node slabs evaluate element products in parallel without atomics.
All coarse operators are Galerkin products with bilinear/trilinear transfer;
coarse local matrices are stored explicitly. Symmetric block-Jacobi Chebyshev
smoothing and a small Cholesky coarse solve form the PCG preconditioner. True
residuals are recomputed before convergence. Constraint projectors support inclined
rollers and prescribed displacement. Units are mm / N / MPa throughout.

SIMP uses density cubed, a small ersatz stiffness, local cone sensitivity filtering
and optimality-criteria updates. The prepared hierarchy, transfer and large buffers
are reused; displacement is warm-started. The final density is solved before reporting
metrics. Thresholding physically removes elements. A separate retained-solid solve
(with zero stiffness in removed cells) verifies stress/displacement and force balance.
Protected load/fixture cells cannot be removed. Rigid-mode rank checks reject
insufficiently restrained components; only unloaded, fixture-free floating islands
are pruned. Compliance optimization currently accepts force loading with zero
prescribed fixture displacement; nonzero prescribed displacement works in analysis.

Memory is linear in cells/DOFs, including dense per-element coarse operators.
Requests preflight a conservative estimate and native Linux available RAM. Limits:
512 cells/axis, 8 million cells, default 4096 MiB/job (128–32768 configurable).
Sparse irregular domains can converge differently from the uniform benchmark.

## Measured benchmark

2026-11-28, AMD Ryzen 9 7900X, Linux x86_64, Rust release, 12 CPU threads.
`topology-worker benchmark 100 --threads 12` creates a 100×100×100 structured Hex8
cantilever with 3:1:1 aspect ratio, uniform density 0.6, E=70000 MPa, nu=0.3,
fixed left face and a total 100 N bending load on the right face.

| Quantity | Measured |
| --- | --- |
| Cells / DOFs | 1,000,000 / 3,090,903 |
| Wall time | 17.574 s |
| Peak RSS (`/usr/bin/time -v`) | 1,026,016 KiB |
| PCG iterations / multigrid levels | 48 / 7 |
| Verified relative residual | 7.323707036e-7 |
| Compliance | 0.759327981636184 N mm |

This measures one FEA solve including hierarchy preparation, not stress/preview
output or an optimization run. It ran under the mandatory 60-second test watchdog.
Each optimization adds repeated solves, filtering, updates and final verification.
Numerical checkpoint/restart is not implemented; interrupted requests restart from input.

## Complete optimization checks

These are measured end-to-end worker jobs, including baseline FEA, every density
update, retained-solid FEA, stress, binary fields and preview output. All completed
within their individual 60-second watchdog limits; the worker's own deadline was
55 seconds. They reached the requested update limit, not density convergence.
Some ran concurrently with integration checks, so these are individual validation
timings rather than controlled speedup comparisons.

| Grid | Density updates | CPU threads | Worker time | Final true residual |
| --- | --- | --- | --- | --- |
| 50×50 (2D) | 20 | 1 | 0.996 s | 4.16e-7 |
| 50×50 (2D) | 20 | 12 | 1.104 s | 4.16e-7 |
| 32³ (3D) | 20 | 12 | 10.724 s | 8.56e-7 |
| 64³ (3D) | 5 | 12 | 40.556 s | 9.87e-7 |

Full reports, including iteration histories and reaction balance, are in
[native-performance.json](native-performance.json). The 64³ test validates five
updates; it does not establish time to a converged design. Tiny jobs can gain
little from extra threads.

Reproduce with:

```sh
python3 tests/native_scaling.py /path/to/topology-worker --dimension 2 --cells 50 --iterations 20 --threads 1
python3 tests/native_scaling.py /path/to/topology-worker --cells 32 --iterations 20 --threads 12
python3 tests/native_scaling.py /path/to/topology-worker --cells 64 --iterations 5 --threads 12
python3 tools/test_timeout.py /path/to/topology-worker benchmark 100 --threads 12
```

Captured native results: [2D](screenshots/native-optimized-2d.png),
[3D with saved conditions](screenshots/native-optimized-3d.png).

## Files and protocol

`compute/src/request.rs` is the authoritative serde schema (unknown fields rejected).
Protocol 1 contains ASCII job ID, body/source key, grid, material, domain (box,
plate polygons or triangulated mesh), region conditions, solver/optimization options,
display and memory limits. A request is at most 16 MiB in the worker; the Wasm
frontend further limits messages to fit host command bounds. Inputs are numeric data.
3D CAD meshes are voxelized using a projected BVH and scanlines. This creates an
analysis mesh body; it does not make exact CAD modeling decisions.

The frontend writes JOB.status.json then JOB.request.json. The worker atomically
claims the request as JOB.running.json, writes periodic status checkpoints, and
publishes JOB.fields.bin and JOB.preview.json before marking complete. Completed
input is kept as JOB.done.json. Failed/cancelled states keep the last checkpoint.
JOB.cancel requests cancellation. `--rerun JOB.running.json` restarts interrupted
input from scratch. Duplicate queued/completed IDs are rejected.

Binary fields are little endian: 8 bytes `TOPOFEA\0`, u32 protocol, u32 dimension,
3×u32 cell counts, 3×f64 origin, 3×f64 size, then 3×u64 lengths (displacements,
densities, stress). The header is 100 bytes. Payload: f64 nodal displacements,
f64 cell densities, f32 maximum Gauss-point von Mises stress, u8 retained mask.
Coordinates/cells/nodes are x-fast; displacements interleave spatial components.
The payload remains full resolution; preview LOD is display only (<=10000 triangles,
<=500 KB), with eight contour bands and optional deformed geometry/glyphs.

Import checks job identity and geometry/setup fingerprints, rejects stale or invalid
previews and uses normal SolidCraft timeline operations. Clear Results restores the
source body's appearance. Source hashing excludes colors so reimporting is possible.

## Verification and deadlines

The build runs core comparisons against FieldCraft's assembled solver, analytic
stress/displacement and prescribed displacement checks, Galerkin/symmetry tests,
thread determinism, warm starts, floating-component checks and SIMP tests. Real-host
checks exercise queue/worker/import, binary output, deformation, cancellation and
hostile input. Every test subprocess is capped at 60 seconds through
`tools/test_timeout.py`; timeout evidence survives in `dist/test-timeout.json`.
Production worker deadlines are independent (default one hour).

## Portable GPU execution and setup

`compute/src/gpu.rs` and the original `gpu.wgsl` implement GPU-resident MGPCG:
matrix-free fine-grid products, dense local Galerkin coarse operators, restriction,
prolongation, block Chebyshev smoothing, coarse inverse, PCG updates and dot reductions.
Native wgpu selects a high-performance adapter and refuses software adapters for
GPU-required mode. See [wgpu](https://wgpu.rs/doc/wgpu/index.html) for native backend support.
FP32 device solves are embedded in CPU FP64 true-residual iterative refinement;
completion still requires the requested true residual and final support reactions.
Automatic mode uses the CPU for fewer than 50000 DOFs and can fall back on GPU
unavailability or solve failure. Cancellation/deadlines propagate, not fall back.

An individual RTX 5060 Ti 100³ solve measured 5.306 s, 74 inner iterations,
true relative residual 4.9729e-8 and compliance 0.7593279813204676 N mm.
Complete 32³/20-update and 64³/5-update jobs measured 6.276 and 12.431 seconds.
A 100³/5-update job reached final verification before its 55-second job deadline;
it is not a completed optimization result. These are validation measurements,
not controlled median speedup claims. The field/density iterations on the CPU
and GPU agree within solver tolerance.

The supervisor installs only per user, chooses standard OS app-data locations,
and holds an exclusive lock so concurrent login/GUI launches cannot duplicate it.
It uses Linux desktop autostart, a macOS LaunchAgent, or Windows HKCU Run.
Installation requires the stock SolidCraft app to be open; no source rebuild is used.
It calls `plugin.install` over the existing token-authenticated loopback API, so the
host persists the exact package's folder/fuel approvals. No preferences-file patching.
The GUI explicitly describes this approval before Install is clicked.

The installer can auto-import completed results through the same local API, only
when the current document's latest queued ID matches and visualization was requested.
Native import still checks geometry and saved-condition fingerprints. Disabling
this checkbox preserves manual status/import operation. The worker's configured
`--device auto|gpu|cpu` option is independent of the Wasm frontend's embedded option.

Windows/macOS source paths and package builders are provided; their execution and
GPU backends require native CI/hardware validation. Local tests cover Linux/Vulkan.
The browser-hosted SolidCraft app cannot run this native companion integration.
