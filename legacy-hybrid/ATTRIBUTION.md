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

## FieldCraft hybrid backend

The native companion uses unmodified official FieldCraft **0.8.1** release binaries,
source tag `v0.8.1`, commit `c1bec5b74f666f40b2fa45db89ff2aeccbe61431`.
FieldCraft is MIT OR Apache-2.0. Its notices and licence texts are retained in
`third-party/fieldcraft/`; bundled runtimes also retain the complete original
`share/doc/fieldcraft/` directory, including third-party licences.

Linux x86_64 archive: `fieldcraft-0.8.1-linux-x86_64.tar.gz`.
SHA-256: `987be64ed96f168d6e7224a8b3ddcac02aa3c17f448f6490c88b3868378e1708`.
Source and releases: https://github.com/tangency-labs/fieldcraft/releases/tag/v0.8.1.

FieldCraft's desktop distribution includes its upstream-approved use of SolidCraft's
brand-licensed UI crates. This integration launches the published FieldCraft application;
it does not copy, rebrand, link or relicense those UI crates into our plugin or companion.
The companion is original Rust code and calls the public FieldCraft CLI. No FieldCraft
solver or UI source is copied into our application. The original FieldCraft application
and all its notices remain identifiable in a bundled hybrid package.
