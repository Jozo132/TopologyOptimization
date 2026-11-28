# Embedded dependency notices

The plugin includes FieldCraft core 0.8.1, MIT OR Apache-2.0. Original FieldCraft
licence texts and NOTICE are beside this file in `fieldcraft/`. Its desktop app,
geometry kernel and UI libraries are not part of this package.

Other Rust dependencies use these licences (exact versions: Cargo.lock):

| Dependency | Licence | Source |
| --- | --- | --- |
| serde, serde_core, serde_derive, serde_json | MIT OR Apache-2.0 | https://github.com/serde-rs |
| thiserror, thiserror-impl | MIT OR Apache-2.0 | https://github.com/dtolnay/thiserror |
| libm | MIT | https://github.com/rust-lang/compiler-builtins/tree/HEAD/libm |
| itoa, memchr | MIT OR Apache-2.0 | https://github.com/dtolnay/itoa and https://github.com/BurntSushi/memchr |
| zmij | MIT | https://github.com/dtolnay/zmij |
| wit-bindgen and generated bindings | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | https://github.com/bytecodealliance/wit-bindgen |

Rayon, rayon-core, either and crossbeam are MIT OR Apache-2.0 dependencies of the
native worker through FieldCraft's parallel layer;
they are excluded from its Wasm build. Build-time procedural macros and WIT tools
are recorded in Cargo.lock and are not shipped as native programs in the plugin.
