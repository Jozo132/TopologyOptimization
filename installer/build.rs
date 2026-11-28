use std::{env, fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut source = String::new();
    for (key, name) in [
        ("TOPOLOGY_SETUP_WORKER", "WORKER"),
        ("TOPOLOGY_SETUP_PLUGIN", "PLUGIN"),
    ] {
        println!("cargo:rerun-if-env-changed={key}");
        if let Ok(path) = env::var(key) {
            let path = PathBuf::from(path).canonicalize()?;
            println!("cargo:rerun-if-changed={}", path.display());
            source.push_str(&format!(
                "pub static {name}: &[u8] = include_bytes!({:?});\n",
                path
            ));
        } else {
            source.push_str(&format!("pub static {name}: &[u8] = &[];\n"));
        }
    }
    fs::write(
        PathBuf::from(env::var("OUT_DIR")?).join("payload.rs"),
        source,
    )?;
    Ok(())
}
