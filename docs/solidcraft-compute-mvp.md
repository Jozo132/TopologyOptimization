# In-process SolidCraft GPU compute MVP

Build the SolidCraft application from the isolated `codex/plugin-compute-contract`
worktree. This feature branch exposes the experimental `gpu-compute@0.1`
capability to approved Wasm command plugins.

```sh
cd /mnt/data700/Documents/GitHub/solidcraft-plugin-compute
cargo build --locked --release -p solidcraft
./target/release/solidcraft --new-instance
```

Build the experimental plugin ZIP from this repository with Python 3.11+,
the Rust wasm32-unknown-unknown target and wasm-tools on PATH.

```sh
python3 tools/build_compute_mvp.py
```

In SolidCraft Preferences → Plugins, install
`dist/topology-optimization-0.8.0-compute-mvp.zip`. Review the GPU compute
permission and click Install. Open **GPU Check** in the Plugins menu or
ribbon. Run with the defaults and look for the verification message in the log.

The check uploads one f32 vector, updates a second zero-initialized vector in
batches, reads it back once and verifies every value against the expected result.
The default workload is 65,536 values and 32 iterations. SolidCraft owns the GPU
device and temporary storage. The Wasm guest uses handles and binary transfers
through the Rust/Wasm component interface. This package uses embedded FEA for
analysis and optimization. The GPU vector check is the first supported workload.

On Linux, the GUI smoke test runs under Xvfb with a fresh test directory and a
60-second watchdog. It checks consent refusal followed by the approved GPU run.

```sh
python3 tools/test_timeout.py xvfb-run -a python3 tests/compute_mvp_smoke.py \
  /mnt/data700/Documents/GitHub/solidcraft-plugin-compute/target/release/solidcraft \
  dist/topology-optimization-0.8.0-compute-mvp.zip \
  "$(mktemp -d /tmp/topology-compute-smoke.XXXXXX)"
```

## Analysis controls and curved geometry

The MVP package labels the two optimization commands **Optimize 2D** and
**Optimize 3D**. FEA and optimization run as long jobs, so editing the form
does not start a solve. The 3D optimizer admits up to 4096 active cells and
160000 cell-iterations. The solver's factor, memory, fuel and convergence
budgets still apply. GPU Check verifies the resident compute path separately.

Rebuild the matching SolidCraft branch for curved-edge sampling. Planar domain
loops use bounded edge polylines from model.edges, including closed edges and
holes. Curved edge loads and fixtures follow the sample segments. The underlying
analysis still uses a uniform grid.

SolidCraft's canvas.insert places a file-based image on a model plane. It
requires file permission and a path. It does not provide an in-memory
screen-space overlay for plugin results. This package keeps the model-space
legend, which works with the ZIP alone and is removed by Clear Plot.

## Reusable tetrahedral meshes

Run **Create Mesh** and select the design body before running **FEA 3D** or
**Optimize 3D**. High Quality creates Tet10 elements with four corners and six
shared midside nodes. Draft Quality creates Tet4 elements. Element size 0 chooses
an automatic body-relative size. A positive size sets the target edge length in
millimetres. Surface chord tolerance controls the CAD boundary tessellation.
FieldCraft's constrained Delaunay and quality stages apply curvature and proximity
sizing, refine and improve elements, and validate the resulting mesh.

The mesh is saved in the design's plugin data. **Show Mesh** displays its boundary
edges and **Hide Mesh** removes that display. The plugin panel reports its order
and counts. Saved boundary conditions can be edited independently. Select the
Prepared analysis mesh in FEA 3D or Optimize 3D to reuse its nodes and elements.
A changed body invalidates the saved mesh and requires Create Mesh again.

Analytic planes and cylinders exposed by SolidCraft are used for boundary
projection, including quadratic midside nodes. Other surfaces follow the CAD
surface tessellation. FieldCraft can straighten a curved edge if projection would
invalidate an element. Meshing warnings are returned with the result.

The embedded solver budgets still apply, including 32,768 nodes and 65,536 elements. The 1 MiB command transfer limit and available solver memory can impose lower practical limits.
Tetrahedral meshing does not add a dynamic study or a GPU FEA implementation.
The optimization volume constraint is weighted by element measure for graded
meshes. Final topology is checked by another FEA solve.
