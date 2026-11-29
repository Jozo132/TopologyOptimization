# Attribution

| Files | Origin | Licence |
| --- | --- | --- |
| `src/lib.rs`, `tests/fixtures/`, initial `tests/*.json`, manifest structure | Local SolidCraft topology-optimization experiment, supplied by the repository owner, in `examples/plugins/topology-optimization` | MIT OR Apache-2.0, under the SolidCraft source tree's licences |
| `wit/plugin.wit` | SolidCraft `craft:plugin@0.1.0` command interface | MIT OR Apache-2.0 |
| `build.py` packaging conventions | Independently implemented after consulting [solidcraft-woodwork](https://github.com/TomasDJo/solidcraft-woodwork/blob/main/build.py) (MIT); no source copied | MIT OR Apache-2.0 |
| New plugin source and documentation | Original work for this repository | MIT OR Apache-2.0 |

The archived `legacy-webapp/` is separate software with its original licence and files.
It is excluded from the Rust crate and every plugin package. No legacy application source
is incorporated into the plugin.

## Embedded FieldCraft core

The plugin vendors `fieldcraft-model`, `fieldcraft-fem`, `fieldcraft-solver`,
`fieldcraft-parallel`, `fieldcraft-decks`, and `fieldcraft-mesh` from FieldCraft **0.8.1**, source tag
`v0.8.1`, commit `c1bec5b74f666f40b2fa45db89ff2aeccbe61431`.
Source: https://github.com/tangency-labs/fieldcraft/tree/v0.8.1.
Licence: MIT OR Apache-2.0; original notices are in `third-party/fieldcraft/` and
`vendor/fieldcraft/`. FieldCraft's original Rust source and the model material-library
data are unmodified; per-file SHA-256 values are in `vendor/fieldcraft/UPSTREAM.json`
and checked on every build. The reduced vendor workspace manifest retains only these
six crates; the solver's mesher-only development dependency is omitted from its manifest.
Their own in-source tests remain upstream reference material; the plugin runs its
integration and analytic regression tests against the linked core.

| Files | Origin | Licence |
| --- | --- | --- |
| `vendor/fieldcraft/crates/*/src/**` | Unmodified FieldCraft 0.8.1 solver/core/deck-reader/mesher source | MIT OR Apache-2.0 |
| `vendor/fieldcraft/crates/model/data/**` | Unmodified FieldCraft 0.8.1 material-library data | MIT OR Apache-2.0 |
| `src/fieldcraft.rs` | Original adapter to the embedded FieldCraft model and solver APIs | MIT OR Apache-2.0 |

No FieldCraft desktop UI, renderer, geometry kernel, executable or brand-licensed UI
crate is linked or shipped in this plugin. The former native companion is retained
as historical source in `legacy-hybrid/`, excluded from the active build and package.

## Results display

`src/results.rs` contains original display-only contour clipping, frame mapping,
colour-band meshes and a model-space legend. Its 5x7 bitmap glyph table and data
colour palette are original code for this plugin, MIT OR Apache-2.0. No external
font or image is bundled for the legend. The existing SolidCraft `mesh_import`
feature format and command APIs are used without changes to the host.

## Boundary-condition display and command icons

`src/conditions.rs` contains original setup, mesh-mapping and force/fixture glyph
code, MIT OR Apache-2.0. The following original SVG masters use SolidCraft's
openly licensed canonical slab/cube geometry and palette conventions as reference
(SolidCraft `crates/look/icons/design`, MIT OR Apache-2.0); no finished icon is copied.

| File | Origin | Licence |
| --- | --- | --- |
| `icons/analyze_2d.svg` | Original command artwork for this plugin; SolidCraft geometry/palette reference | MIT OR Apache-2.0 |
| `icons/analyze_3d.svg` | Original command artwork for this plugin; SolidCraft geometry/palette reference | MIT OR Apache-2.0 |
| `icons/clear_results.svg` | Original command artwork for this plugin; SolidCraft geometry/palette reference | MIT OR Apache-2.0 |
| `icons/clear_setup.svg` | Original command artwork for this plugin; SolidCraft geometry/palette reference | MIT OR Apache-2.0 |
| `icons/fixture.svg` | Original command artwork for this plugin; SolidCraft geometry/palette reference | MIT OR Apache-2.0 |
| `icons/force.svg` | Original command artwork for this plugin; SolidCraft geometry/palette reference | MIT OR Apache-2.0 |
| `icons/markers.svg` | Original command artwork for this plugin; SolidCraft geometry/palette reference | MIT OR Apache-2.0 |
| `icons/optimize_2d.svg` | Original command artwork for this plugin; SolidCraft geometry/palette reference | MIT OR Apache-2.0 |
| `icons/optimize_3d.svg` | Original command artwork for this plugin; SolidCraft geometry/palette reference | MIT OR Apache-2.0 |
| `icons/remove.svg` | Original command artwork for this plugin; SolidCraft geometry/palette reference | MIT OR Apache-2.0 |

## FieldCraft-driven topology optimization

`src/topology.rs` is original SIMP, sensitivity-filter and optimality-criteria
workflow code, MIT OR Apache-2.0. Element stiffness matrices and all structural
solutions use the unmodified embedded FieldCraft APIs. Mathematical background:
Ole Sigmund, *A 99 line topology optimization code written in Matlab* (2001),
[DOI](https://doi.org/10.1007/S001580050176). No external Matlab code was copied.

## Native compute backend

| Files | Origin | Licence |
| --- | --- | --- |
| `compute/src/**`, `worker/src/**`, `src/native.rs` | Original matrix-free FEM, Galerkin multigrid, PCG, SIMP, protocol, geometry mapping and display integration; FieldCraft element/stress APIs used as dependencies | MIT OR Apache-2.0 |

The owner authorized reading their GPL legacy webapp as algorithmic reference.
No legacy source was copied into this backend. Its archived licence remains in
`legacy-webapp/LICENSE`. FieldCraft's desktop UI is not included. Native parallelism
uses Rayon/crossbeam through FieldCraft; their licence texts are in `third-party/rust`.

## Managed GPU compute and installer

| Files/assets | Origin | Licence |
| --- | --- | --- |
| `compute/src/gpu.rs`, `compute/src/gpu.wgsl` | Original portable MGPCG kernels and mixed-precision refinement adapter | MIT OR Apache-2.0 |
| `installer/**`, `tools/package_setup.py` | Original setup UI, local control adapter, supervisor and OS packaging | MIT OR Apache-2.0 |
| `docs/screenshots/native-optimized-*.png` | Captures of this plugin's original result geometry on installed SolidCraft | MIT OR Apache-2.0 |

GPU access uses wgpu 30.0.1 (MIT OR Apache-2.0); the setup UI uses eframe/egui
0.37.0 (MIT OR Apache-2.0). Bundled font and Rust dependency licence texts are
in `third-party/rust/`, with versions and selected licence alternatives in its index.
No SolidCraft or FieldCraft desktop source is linked into the companion installer.
