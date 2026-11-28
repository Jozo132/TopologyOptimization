# SolidCraft plugin API audit

Checked 2026-11-28 against the local SolidCraft reference checkout at
`de047d181b` (workspace version 0.51.2), the `v0.51.1` source tag and the
installed CLI (0.51.1). SolidCraft was not built or modified.

| Facility | Benefit to topology optimization | Compatibility |
| --- | --- | --- |
| Host-drawn docked panels (`ui@0.1`) | A job table, loads/fixtures list, progress and result controls inside SolidCraft | Present in the 0.51.1 contract; requires the 0.2 command/panel component |
| Plugin workspaces | A Topology workspace with its own ribbon, panels and retained Browser | Switcher/ribbon integration landed after v0.51.1; use a verified 0.51.2 app before depending on it |
| Per-user settings (`user-storage@0.1`) | Device preferences, material presets and setup state outside design files | Present in v0.51.1; 128 keys / 64 KiB; no implicit file permissions |
| Design tokens and expected-design preconditions | Refuse an outdated result import atomically, including across undo/redo and tab changes | Present in v0.51.1; token identity is separate from `document.revision` |
| Design-change listeners | Invalidate cached analyses when the design changes | Read-only, short-lived callbacks; cannot launch jobs or edit a design |
| Long jobs (`job: true`) | Better embedded CPU fallback with a progress/cancel operation row | Present in v0.51.1; up to 600 s of guest computation; test processes still capped at 60 s |
| Larger approved budgets | A scalable Wasm CPU solver could request more memory/fuel | Up to 4 GiB memory32 and 10 trillion approved fuel; does not make GPU access available |
| Persistent grant store / `--keep-plugin-approvals` | CLI/headless sessions can retain the same approved setup as the desktop | Present in the updated source; reduces repeated approval setup |
| Exact point classification and boundary normals | More accurate CAD region queries and support/load mapping | `inspect.classify_points`, in bounded batches; separate from compute-grid meshing |
| Dialog button rows/toggles and hooks | Clearer fixture types, device choices and context-aware controls | Newer UI improvements; do not require replacing the numerical backend |

The most useful UI follow-up is a host-drawn Topology workspace with editable
condition and job tables, followed by per-user settings and design-token import
preconditions. These need a modern component/API target; importing their 0.2 WIT
interfaces into the current 0.1 component would drop SolidCraft 0.50 compatibility.
The 0.51 host still serves frozen 0.1 components, so the current compute/installer
work can continue without a SolidCraft source build or forcing that migration now.

## GPU and process boundary

The current WIT has no general compute-device, storage-buffer, compute-dispatch,
subprocess or socket interface. The host rejects unsupported imports and never
falls back to launching an executable. View shader support provides declared view
background/tint effects; it is not an FEA compute API. Therefore the portable GPU
engine still needs the separately installed, automatically managed companion.

File permission refusals poison the transaction even when guest code catches the
error. A plugin must not probe an unapproved folder to discover whether Setup is
installed. Automatic mode delegates to the managed engine; users running only the
Wasm ZIP choose Embedded/FieldCraft explicitly. Setup owns and approves the managed
folder. A future modern per-user handshake must still respect the actual folder
approval and package hash.

## Reference locations

These are reference code/documentation, not dependencies of this plugin:

- `solidcraft/crates/craft-plugin/wit/plugin.wit`: current 0.2 contract.
- `solidcraft/crates/craft-plugin/wit-0.1/plugin.wit`: frozen compatibility contract.
- `solidcraft/crates/craft-plugin/wit-host/plugin.wit`: requested API capability negotiation, not file grants.
- `solidcraft/docs/plugins.md`: docked panels, workspaces, settings, revisions and jobs.
- `solidcraft/docs/plugin-runtime.md`: guest limits, permissions and execution boundary.
- `solidcraft/crates/craft-plugin-wasm/src/native.rs`: file-denial transaction behavior.

The portable GPU implementation remains original Rust/WGSL using wgpu; it does not
link SolidCraft's or FieldCraft's desktop application.
