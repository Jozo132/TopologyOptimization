# Topology Optimization for SolidCraft

A Rust command plugin for **SolidCraft 0.50.0 or later**. It runs bounded SIMP
compliance optimization on an existing body and creates native sketch extrusion cuts.
The plugin version is **0.2.0**, independent of the host application's version.

This is the initial plugin migration, based on the owner's local Rust experiment.
The former browser application is preserved in [`legacy-webapp/`](legacy-webapp/).
Its GPU, nonlinear, dynamics, fracture and adaptive-mesh features have not been ported.

## Build

Prerequisites: Rust (edition 2024), Python 3.11+, `wasm-tools`, and the CLI from
an installed SolidCraft 0.50.0+ release. SolidCraft source is reference material only.

```sh
rustup component add rustfmt clippy
rustup target add wasm32-unknown-unknown
cargo install wasm-tools --locked
python3 build.py
```

If the CLI is outside PATH, use `python3 build.py --cli /path/to/solidcraft-cli`
or set `SOLIDCRAFT_CLI`. `CARGO_TARGET_DIR` is respected. On Windows use `python`.
For an AppImage on a Linux system without FUSE, extract the release AppImage and
point `--cli` at its `squashfs-root/usr/bin/solidcraft-cli` executable.

The build checks formatting and Clippy, runs Rust tests, builds a WebAssembly component,
validates the ZIP with the installed CLI, and runs all host integration cases. Only
after those pass does it write:

```text
dist/topology-optimization-0.2.0.zip
dist/topology-optimization-0.2.0.zip.sha256
```

The installable ZIP contains only the component, manifest, documentation and licence notices.
The build also produces a native companion ZIP for the current OS and architecture; without
`--fieldcraft-archive` it requires an installed FieldCraft 0.8.1 release.
It needs no Node tooling, SolidCraft checkout or SolidCraft source build.

## Hybrid FieldCraft FEA and UI

The hybrid is a SolidCraft Wasm plugin plus a native Rust companion and the **unmodified
FieldCraft 0.8.1** solver/UI. The FieldCraft licence notices are accepted for this integration
and preserved in `third-party/fieldcraft/` and every bundled runtime. SolidCraft source
is not built. FieldCraft's full interface runs in its own window: mesh, properties,
loads/BCs, solving, results, probing, contours and deformed shapes.

For a self-contained Linux x86_64 bundle, download the official
[FieldCraft 0.8.1 tar.gz](https://github.com/tangency-labs/fieldcraft/releases/download/v0.8.1/fieldcraft-0.8.1-linux-x86_64.tar.gz)
and run:

```sh
python3 build.py --fieldcraft-archive /path/to/fieldcraft-0.8.1-linux-x86_64.tar.gz
```

The build checks the pinned official SHA-256, retains the complete runtime and licence
notices, and runs real 2D/3D handoff/solve/reopen tests including support-force balance.
It writes `dist/topology-optimization-0.2.0-linux-x86_64-hybrid.zip` alongside the portable
installable plugin ZIP. Extract the hybrid ZIP and run its companion:

```sh
./topology-fieldcraft-bridge --exchange /absolute/path/to/analysis-exchange
```

On other platforms build the native companion locally with `python3 build.py` and supply
executables from your installed FieldCraft **0.8.1**:

```sh
topology-fieldcraft-bridge --exchange /absolute/path/to/analysis-exchange \
  --fieldcraft-cli /path/to/fieldcraft-cli --fieldcraft /path/to/fieldcraft
```

The companion watches that folder. In SolidCraft, install the inner plugin ZIP and
approve its `fieldcraft` read/write folder grant to **the same exchange directory**.
Choose **FieldCraft FEA 2D** or **FieldCraft FEA 3D** from the plugin menu, pick geometry,
and enter a unique analysis name. The companion solves the queued job and opens the
result in FieldCraft's full UI. **FieldCraft analysis status** returns queued/running/
complete/failed and result paths; an error includes its solver log location.

Each `<analysis>.results/` holds the input mesh, request, FieldCraft command script,
solver log, solved `analysis.fieldcraft`, contour `preview.png`, support `reactions.csv`,
and `results.vtu`. Saved results and the named results view reopen without another solve.
For batch use add `--no-ui` instead of `--fieldcraft`; `--once` processes pending jobs
and exits. Completed requests remain to prevent an accidental duplicate. Choose a new
analysis name after a failure. A single watcher owns `.fieldcraft-bridge.lock`; after
an unclean exit, verify no watcher is running before removing that stale lock.

The 2D handoff is a **CPS4 plane-stress cell mesh** of a straight-edged plate with its
measured thickness; force angles use the deterministic local frame stored in the job
metadata (+X follows global X for a horizontal face). It does not add sketches or cut
the CAD body. The 3D handoff is a **C3D8 voxel mesh**, restricted to the horizontal
bottom support and top load faces of one body, with the entire bottom/top node layers
supported/loaded. Both use N, mm and MPa; the total force is split across loaded nodes.
These meshes are approximations, not a transfer of the native B-rep or an automatic
FieldCraft remesh. FieldCraft 0.8.1 reads older SolidCraft designs than our format-59
fixtures; the supported mesh deck handoff avoids changing file-format version numbers.

FieldCraft performs the new linear static FEA. The existing `optimize`/`optimize-3d`
SIMP loops still use the experimental local solver: they have not yet been replaced
by FieldCraft's solver, nor do the new entries automatically optimize. This provides
an independently solved baseline and a full results UI to build the next integration on.
The current 0.8.1 pin is deliberate: upgrades require replaying the integration checks.
The plugin can still run local SIMP without starting the companion.

## Install and use

In SolidCraft choose **Preferences > Plugins > Install plugin...**, then select the ZIP.
The entries appear in Plugins and the Model ribbon. Runs report progress, support
cancellation, and become a single undo step. The new FieldCraft entries request read/write access to one named exchange folder.
The local SIMP entries need no files; the plugin has no network or process access.

- **optimize (2D):** select one planar face on a uniform-thickness plate with straight
  polygonal boundary edges, then select fixed boundary edges and loaded boundary edges
  on that face. Both in-plane displacement components are fixed on the support edges.
  Enter the plate's measured thickness. The force is a total resultant, shared among
  loaded nodes; its angle uses the attached face sketch's axes, in degrees.
- **optimize-3d:** select a horizontal bottom support face and a horizontal top load
  face on the same solid. The bottom is fixed in all three directions; the total
  force acts downward. A voxel analysis produces native cuts through interior slices,
  preserving the outside cell band and top/bottom skins.

For the supplied 100 × 60 × 3 mm plate fixture, a small example uses 16 × 8 elements,
10 iterations, 100 N at −90°, density fraction 0.4, and cut threshold 0.35.
The integration tests contain complete parameters and design fixtures.

The 2D grid is limited to 2,048 cells, with at most
100 iterations. The 3D grid is limited to 4,096 cells and 50 iterations. Runtime ceilings
are 128 MiB memory, 30 seconds, and 100 billion Wasm fuel instructions. Demanding inputs
can exhaust these ceilings; use smaller grids or fewer iterations.

This is an educational exploration tool, not validated FEA. The analysis discretizes the
design; output uses thresholded densities and protected bands, so the final CAD volume
can exceed the requested density fraction. Check `thresholded_grid_solid_fraction`
and independently measure and validate the resulting part. The initial plugin does not
evaluate buckling, fatigue, contact, plasticity or stress allowables.

## Manual releases

Repository development may be ahead of the latest release. A push or tag does not publish
anything; there is no automatic release workflow.

1. Choose a plugin version and update `Cargo.toml`, `plugin.json`, and `Cargo.lock`
   (`cargo check` updates the lockfile). Keep the two declared versions equal.
2. Run `python3 build.py` against SolidCraft 0.50.0+ and review the result.
3. Commit the intended release revision. Manually create its version tag and a GitHub
   Release targeting that revision, then upload the portable plugin ZIP, the platform hybrid ZIP, and their `.sha256` files.
4. Review the release notes and assets, then publish manually. Do not replace an already
   published version; use a new version for subsequent changes.

Until a release exists, install the locally built ZIP. GitHub's source-code ZIP is not
an installable plugin. Future development commits can continue without a release.

## Layout and licences

`src/` is the Rust plugin, `wit/` its host ABI, `plugin.json` its dialogs and command
allowlist, `tests/` real-host cases, and `build.py` the local build/package entry point.
The packaging layout follows [solidcraft-woodwork](https://github.com/TomasDJo/solidcraft-woodwork).

The plugin is MIT OR Apache-2.0; see `LICENSE-MIT`, `LICENSE-APACHE`, and `ATTRIBUTION.md`.
The legacy webapp retains its original separate licence under `legacy-webapp/`.
