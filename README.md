# Topology Optimization for SolidCraft

Rust plugin for **SolidCraft 0.50.0+**, version **0.8.0**, with a managed GPU/CPU
compute engine. SolidCraft and FieldCraft do not need to be built from source.

## Install and use

Open your installed SolidCraft app, open **Topology Setup**, and click **Install / Update**.
The setup program contains the plugin and compute engine. It chooses a private user-data
folder, installs the plugin through SolidCraft's authenticated local API, approves
that plugin's access to the managed folder, and starts the engine. No terminal,
manual extraction or invented exchange-folder path is part of this workflow.

Leave **Compute backend / Optimization engine** on **Automatic**. This delegates to the managed engine, which chooses GPU compute for larger jobs and CPU for small jobs or
when GPU compute is unavailable. The completed result reports the device actually
used. Automatic result import is enabled in Setup; it only imports the latest job
for the matching open design and rechecks geometry and fixture/load fingerprints.
Turn it off to use **Native job status** and **Import native results** manually.

Setup offers **Start the engine automatically when I sign in**, **GPU required**,
and **CPU** options. Reopen Setup to update, inspect the managed location or stop
the engine. GPU-required mode returns a clear error if the device or solve cannot
meet the requirements; Automatic can fall back to the CPU.

Native code and original WGSL compute shaders use **wgpu**: Vulkan on Linux,
DirectX 12 on Windows and Metal on macOS. One Rust implementation supports those
platforms; installers are built separately for each OS/architecture. The local
Linux build and RTX 5060 Ti have been tested. Windows/macOS packaging must pass
the native build matrix before those artifacts can be considered verified.
Packages are unsigned (macOS bundles use ad-hoc signing), not notarized.

The Wasm-only `dist/topology-optimization-0.8.0.zip` also works without Setup for
small embedded analyses. Install it in **Preferences > Plugins > Install plugin…**.
Choose **Embedded** (or **FieldCraft** in optimization) explicitly in this standalone mode. Its embedded solver retains the limits below. Advanced worker commands and protocol
are in [native-compute.md](docs/native-compute.md).

See the [updated SolidCraft API audit](docs/solidcraft-plugin-audit.md) for new workspace, panel and settings capabilities.

## GPU computation

The accelerated solver keeps its PCG iteration vectors, reductions, multigrid
transfers, smoothers and coarse solve on the GPU. CPU preparation builds the Galerkin
hierarchy; mixed-precision refinement checks true residuals using double precision
on the CPU. Optimization reuses the hierarchy, warm-starts successive solves,
filters sensitivities and removes material. A separate retained-solid solve verifies
the final geometry before reporting stress/displacement. CPU-side filtering, density
updates, geometry mapping and output remain CPU tasks.

Observed validation runs on a Ryzen 9 7900X / RTX 5060 Ti:

| Case | GPU worker time | Scope |
| --- | --- | --- |
| 100³ cells / 3,090,903 DOFs | 5.53 s | One uniform-density FEA solve, true residual 4.97e-8 |
| 32³ cells, 20 density updates | 6.28 s | Complete optimization and final verification/output |
| 64³ cells, 5 density updates | 12.43 s | Complete optimization and final verification/output |

These are individual validation timings, not guaranteed speedups or times to a
converged design. A 100³ five-update optimization reached retained-solid verification
but did not finish within the 55-second production deadline used by the test.
Its checkpoint was preserved. All tests have a strict 60-second ceiling.

Full-resolution binary fields stay in the managed folder. SolidCraft receives a
bounded surface preview with stress/displacement contours, optional deformation,
force/fixture glyphs and a legend. Preview simplification never reduces the compute grid.

## Set up fixtures and forces

1. Use **Add/Edit Fixture** once for each support group. Select one or more faces,
   edges or sketch points, or choose an XYZ location. Choose fixed translations,
   an X/Y/Z roller, a planar face-normal roller, custom held axes or prescribed
   displacement on held axes. Solid elements have translational degrees of freedom;
   these controls do not introduce rotational joints.
2. Use **Add/Edit Force** for each load group. Enter global XYZ components in N,
   or magnitude with azimuth in the global XY plane and elevation above that plane.
   Choose a total resultant shared across selected nodes, or a full vector per picked
   location. Several fixture and force groups act together in the same solve.
3. Choose **FieldCraft FEA 2D** (select the plate face and thickness) or **FieldCraft
   FEA 3D**. Leave **Boundary conditions** on **Saved setup** and select the mesh
   resolution and result display. The design body comes from the saved setup.

Blank names create new groups. Reusing an existing name replaces that entire group's
settings and selections; enter all its settings when editing. **Remove Fixture/Force**
removes one named group. **Clear FEA Setup** removes the complete setup.
The setup belongs to one design body and is saved inside the SolidCraft document.
Clear it before choosing another body. Limits are 32 groups, 64 picks per group and
48 KB of setup data.

**Region** applies to an entire picked planar face or straight edge. **Picked points**
uses each picked face/edge location or sketch point. For several independently
pickable points on the same face, create distinct sketch points, or add multiple
named **XYZ point** groups. XYZ coordinates stay fixed in world space; persistent
face, edge and sketch-point references are resolved again before solving. Distributed
curved surfaces and curved edges are currently unsupported; use point loads there.
Points snap to nearby analysis nodes, so refine the mesh to check their placement.
The reply reports mapped node counts and the resultant force for each group.

Orange-red arrows show force direction; cyan crosses and axis bars mark fixtures.
They appear when conditions are added, before solving, and remain visible with the
contour plot. **Refresh Setup Markers** rebuilds them after geometry changes. Marker
size can be automatic or entered in mm. These are saved display mesh bodies; use
the original CAD body for manufacturing export. Ten distinct icons identify the
analysis, optimization, force, fixture and cleanup commands.

**Quick setup** in the FEA forms retains the former single bottom/top 3D and fixed/
loaded boundary-edge 2D workflow. Its optional arrows/crosses appear with results.
The **optimize / optimize-3d** commands now use FieldCraft by default and share the
FEA load/fixture controls. Choose **Legacy** with **Quick setup** to use the former
local solver and native CAD-cut workflow.
For direct command API calls, explicitly send `setup_mode` and, when adding a group,
`placement`, so the host retains the corresponding conditional form fields.

2D solves plane stress in a face-local frame and projects global saved vectors into
that plane; out-of-plane forces are rejected. Prescribed displacement directions
must align with the local analysis axes. Fully restrain rigid-body motion; incomplete
supports are reported as solver errors.

The FEA commands solve inside SolidCraft and show a completed contour plot in the
viewport by default, while also returning the numerical result in the command reply. They report maximum
displacement in mm, maximum nodal von Mises stress in MPa, the node labels at those
maxima, compliance in N·mm, total applied/reaction forces in N, force imbalance,
mesh counts, coordinate frame and solver warnings. **Include nodal results** also
returns each solved node's position, displacement, stress and reaction. The reply
is bounded; reduce the grid or use summary results if full output is too large.

## Optimize with FieldCraft FEA

Use the existing saved fixture/force setup, then either choose **Operation > Optimize**
in **FieldCraft FEA 2D/3D**, or run **optimize / optimize-3d** with the **FieldCraft**
engine. A 50 × 50 plate mesh is supported. Start with a 50 × 50 plate or a 6 × 6 × 6 solid mesh, 20 density updates,
50–70% target material, filter radius 1.5 cells and removal threshold 0.35.

The loop uses SIMP compliance minimization: each update solves FieldCraft linear
static FEA, computes element strain-energy sensitivities using FieldCraft's own
quad4/hex8 stiffness matrices, filters sensitivities and redistributes material
under the volume constraint. Stiffness is interpolated as
`E = E0 * (1e-6 + (1 - 1e-6) * density^3)`. Low-density cells stay weakly elastic
during iteration, allowing material to recover without repeated CAD cuts or
remeshing. The loop caches FieldCraft element matrices, sparse assembly indices, loads and boundary reduction; each density update assembles new values and runs FieldCraft Cholesky, without rebuilding material definitions or recovering unused stresses. Filter neighborhoods use a local spatial index. Baseline and retained-solid verification still use full FieldCraft static solves. This is an original implementation of the established
[SIMP / optimality-criteria method](https://doi.org/10.1007/S001580050176), not a port
of external application code.

Cells touching any fixture or load node remain solid. These protected cells count
against the target material; an infeasible target is refused. All saved groups act
simultaneously in one load case. Zero-displacement fixed, roller and custom supports
are supported. Nonzero prescribed displacements remain available in **Analyze**;
they are refused for this force-driven compliance objective.

After the density updates finish, cells below the removal threshold are actually
removed from the analysis model. FieldCraft runs a separate verification solve on
only the retained cells at full material stiffness, using the same forces and
fixtures. The displayed stress/displacement contours come from that verification,
not from the weak-material density model. A disconnected or singular retained model
is refused; lower the threshold or increase retained material and rerun.

The result is a **topology analysis mesh** with force/fixture markers and contours.
The original CAD body is preserved. In 2D this is a plane-stress surface with the
specified physical thickness, not a newly manufactured solid. Native CAD cuts are
currently available through the separate Legacy engine. **Clear FEA results** removes
the optimized display and restores the original appearance, as for ordinary FEA.
Rerunning starts from the original design domain and saved conditions.

The reply distinguishes the full-material baseline, final density-model compliance
and verified retained-solid compliance. It includes iteration history, per-element
density, protected/removed status, target density fraction, actual retained-cell
fraction, force balance and convergence status. The thresholded material fraction
can differ from the density target. **Maximum density updates** bounds runtime;
**Density change tolerance** enables early stopping after at least five updates.
An iteration-limit result is reported explicitly and is not called converged.

Iterative FEA is capped at 4,096 plate cells / 200,000 cell-updates or 4,096 solid cells /
160,000 cell-updates, within the existing sandbox budget. The optimizer minimizes
compliance at a material target; it does not enforce a stress, buckling, contact,
minimum manufacturing thickness or safety-factor constraint. Check the verified
stress/displacement and mesh refinement before using a candidate.

## Visualize the result

Leave **Show results on model** checked in either FieldCraft FEA entry. Choose
**Contour field**: `von_mises` (nodally averaged stress in MPa) or `displacement`
(displacement magnitude in mm). Eight colour bands interpolate nodal values across
the analysis surface triangles. The legend beside the part shows the band upper
bounds and units. Use Fit (F) if the result or legend is outside the current view.

Enable **Show deformed shape** to displace the displayed analysis surface. Set
**Deformation magnification** to 0 for automatic scaling (largest displacement shown
as 10% of the model diagonal, capped at one million), or enter an explicit factor.
The legend shows `DEF x...`; `x0` means the undeformed shape. This magnification
changes only the display, not the calculated stress/displacement.

SolidCraft 0.50.0 has no plugin viewport-overlay API. The plot therefore consists of
separate coloured **mesh bodies** in a single FEA Results timeline feature, including
its model-space legend. The exact CAD body keeps its geometry. With **Hide original
while showing results**, the plugin temporarily makes the original body's appearance
and any explicit face appearances fully transparent so they cannot cover the plot.
**Clear FEA results** removes only the plugin's tagged result feature and restores the
previous appearances; Undo also reverts the run. Existing body visibility is preserved.
A subsequent visualized analysis replaces the previous plot. Results are saved with
the design as a snapshot, so rerun after editing the source model; they do not
recalculate when parameters change. Do not use the display meshes as manufacturing
geometry; select the original CAD bodies when exporting a part.

Disable **Show results on model** for the previous JSON-only, non-editing behaviour.
This leaves any earlier displayed plot alone. **Include nodal results** controls the
command reply independently of visualization. The FieldCraft desktop UI is not needed.

## Build

Requires Rust 1.95+ with Rustfmt and Clippy, Python 3.11+, `wasm-tools`, and the CLI
from an installed SolidCraft 0.50.0+ release. The FieldCraft core source is vendored
and pinned; neither SolidCraft nor the FieldCraft desktop application is built.

```sh
rustup component add rustfmt clippy
rustup target add wasm32-unknown-unknown
cargo install wasm-tools --locked
python3 build.py
```

Use `python3 build.py --cli /path/to/solidcraft-cli` or set `SOLIDCRAFT_CLI` if the
CLI is not on PATH. `CARGO_TARGET_DIR` is respected. On Windows use `python`.
For an AppImage without FUSE, extract it and point `--cli` at
`squashfs-root/usr/bin/solidcraft-cli`.

The build verifies the vendored source hashes, checks formatting and Clippy, runs
native tests and the installer lifecycle, builds and validates the Wasm component, and runs the plugin tests
on the real installed host, including iterative FEA and final retained-solid verification. Only then does it publish the local outputs:

```text
dist/topology-optimization-0.8.0.zip
dist/topology-optimization-0.8.0.zip.sha256
dist/topology-worker-0.8.0-linux-x86_64.tar.gz
dist/topology-worker-0.8.0-linux-x86_64.tar.gz.sha256
dist/Topology-Setup-0.8.0-linux-x86_64.run
```

The package contains the manifest, component, documentation and licence notices.
It contains no executables, source tree, legacy application or test fixtures.

## Limits and current scope

The analysis uses a structured cell-centre plate mesh or a voxel solid mesh. These
are approximations of the selected design, not FieldCraft's automatic CAD remesher.
The 2D analysis runs in its local XY frame; the reply records how that frame maps
to the original face. The 3D analysis preserves world coordinates.

Embedded analysis grids are bounded to 4,096 cells in 2D and 4,096 in 3D. The embedded solver also caps
the model at 6,000 nodes / 18,000 degrees of freedom and one million Cholesky-factor
entries. A grid may be refused by the factor-storage cap before reaching the cell
limit; use a smaller grid. SolidCraft additionally enforces 128 MiB memory,
30 seconds and 500 billion fuel instructions. Host cancellation or a budget
exhaustion discards the run. The plugin reports stages before and after the solver;
it does not stream internal solver progress or partial results.

Native analytic tests check cube compression against FL/(EA) and F/A, force
balance, and linear displacement/quadratic compliance scaling with load. Real-host
tests exercise the plate and cube in the Wasm sandbox. These checks do not establish
the suitability of a particular mesh or design for engineering use. The plugin's
exposed FEA workflow is linear static elasticity; nonlinear/contact/dynamics and
the legacy webapp's advanced solvers are not ported.

## Manual releases

Development commits may be ahead of the latest release. Builds, pushes and tags
never automatically publish releases.

1. Update the plugin version in `Cargo.toml` and `plugin.json`, then run
   `cargo check` to update `Cargo.lock`.
2. Run `python3 build.py` and review the installable ZIP and test results.
3. Commit the intended revision, manually create its version tag and GitHub Release,
   and attach the plugin ZIP and checksum. Review and publish manually.
4. Use a new version for subsequent changes; do not replace a published package.

## Source and licences

- `src/`: original plugin, geometry adapter and embedded FieldCraft integration.
- `vendor/fieldcraft/`: five minimal FieldCraft 0.8.1 core crates, pinned to
  `c1bec5b74f666f40b2fa45db89ff2aeccbe61431`; source hashes in `UPSTREAM.json`.
  Rust source and material-library data are unmodified. The reduced workspace
  manifests omit the desktop/geometry dependencies and solver mesher-only dev dependency.
- `tests/`: integration cases; native analytic and contour tests live beside the adapter. The build also checks result replacement, cleanup, Undo and original appearance restoration on the real host.
- [`legacy-webapp/`](legacy-webapp/): the original webapp, preserved under its original licence.
   [View the legacy showcase on GitHub Pages](https://jozo132.github.io/TopologyOptimization/legacy-webapp/).
- `legacy-hybrid/`: retired 0.2.0 companion source and build/test reference material.

The plugin and FieldCraft core use **MIT OR Apache-2.0**. Original FieldCraft
licences and notices are included in every package, with notices for the Rust
dependencies. See `ATTRIBUTION.md`, `LICENSE-MIT`, `LICENSE-APACHE`, and `third-party/`.
No FieldCraft or SolidCraft brand-licensed UI crate is linked.

All subprocess test runs have a hard **60-second ceiling**. On timeout the watchdog
kills the process group and records elapsed time, output and the latest reported
checkpoint in `dist/test-timeout.json`; temporary test directories can then be
removed without losing the timeout evidence. Production worker jobs use a separate
configurable deadline (default one hour).
