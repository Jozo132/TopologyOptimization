"""Build the experimental in-process GPU probe ZIP for the SolidCraft feature app."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    if not target.is_absolute():
        target = ROOT / target
    subprocess.run(
        ["cargo", "build", "--locked", "--release", "--target", "wasm32-unknown-unknown",
         "-p", "solidcraft-topology-optimization", "--features", "solidcraft-compute-mvp"],
        cwd=ROOT, check=True,
    )
    manifest = json.loads((ROOT / "plugin.json").read_text())
    manifest["version"] += "-compute-mvp"
    manifest["capabilities"] = ["commands@0.2", "storage@0.1", "gpu-compute@0.1", "ui@0.1"]
    manifest["description"] = "Topology Optimization with an experimental in-process resident GPU verification command."
    runtime = manifest["runtime"]
    runtime["ui"] = json.loads((ROOT / "panel.json").read_text())
    runtime["commands"].append("plugin.preview")
    runtime["limits"]["fuel"] = 2_000_000_000_000
    runtime["limits"]["memory_mib"] = 512
    runtime["permissions"] = {"command_groups": ["gpu-compute"]}
    runtime["entries"] = [entry for entry in runtime["entries"] if not entry["name"].startswith("native-")]
    labels = {
        "prepare-mesh": "Create Mesh", "show-mesh": "Show Mesh", "hide-mesh": "Hide Mesh",
        "optimize": "Optimize 2D", "optimize-3d": "Optimize 3D",
        "fieldcraft-2d": "FEA 2D", "fieldcraft-3d": "FEA 3D",
        "add-fixture": "Fixture", "add-force": "Force", "remove-condition": "Remove BC",
        "show-setup": "Markers", "clear-setup": "Clear BCs", "clear-results": "Clear Plot",
    }
    long_jobs = {"prepare-mesh","optimize", "optimize-3d", "fieldcraft-2d", "fieldcraft-3d"}
    for entry in runtime["entries"]:
        entry.pop("label", None)
        for slot in entry.get("slots", []):
            slot["label"] = labels[entry["name"]]
        if entry["name"] in long_jobs:
            entry["job"] = True
        fields = entry["input_schema"].get("properties", {})
        for key in list(fields):
            if key.startswith("native_"):
                del fields[key]
        fields.pop("compute_backend", None)
        if entry["name"] in {"fieldcraft-3d", "optimize-3d"}:
            fields["mesh_source"] = {"type":"string", "title":"Analysis mesh", "enum":["prepared", "grid"], "default":"prepared"}
            for key in ["elements_x", "elements_y", "elements_z"]:
                if key in fields:
                    fields[key]["x-solidcraft-visible-when"] = {"field":"mesh_source", "in":["grid"]}

        if "backend" in fields:
            fields["backend"].update(
                enum=["fieldcraft", "legacy"], default="fieldcraft",
                description="Choose the embedded FEA optimizer or the legacy solver.",
            )
    runtime["entries"].append({
        "name": "gpu-compute-demo",
        "effect": "read",
        "input_schema": {
            "type": "object",
            "properties": {
                "gpu_elements": {"title": "Array elements", "type": "integer", "minimum": 2, "maximum": 262144, "default": 65536},
                "gpu_iterations": {"title": "Resident iterations", "type": "integer", "minimum": 2, "maximum": 64, "default": 32},
            },
        },
        "slots": [{"kind": "menu", "name": "GPU Check", "label": "GPU Check"}, {"kind": "ribbon", "name": "GPU Check", "label": "GPU Check"}],
    })
    prefix = manifest["id"]
    filename = output / f"{prefix}-{manifest['version']}.zip"
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        component = Path(temporary) / runtime["module"]
        module = target / "wasm32-unknown-unknown/release/solidcraft_topology_optimization.wasm"
        subprocess.run(["wasm-tools", "component", "new", module, "-o", component], check=True)
        subprocess.run(["wasm-tools", "validate", component], check=True)
        archive = Path(temporary) / filename.name
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
            package.writestr(f"{prefix}/plugin.json", json.dumps(manifest, separators=(",", ":")))
            package.write(component, f"{prefix}/{runtime['module']}")
            for name in ("ATTRIBUTION.md", "LICENSE-MIT", "LICENSE-APACHE", "third-party/RUST-LICENSES.txt",
                         "third-party/fieldcraft/LICENSE-APACHE", "third-party/fieldcraft/LICENSE-MIT",
                         "third-party/fieldcraft/NOTICE"):
                package.write(ROOT / name, f"{prefix}/{name}")
            for icon in sorted((ROOT / "icons").glob("*.svg")):
                package.write(icon, f"{prefix}/icons/{icon.name}")
        archive.replace(filename)
    filename.with_name(f"{filename.name}.sha256").write_text(f"{hashlib.sha256(filename.read_bytes()).hexdigest()}  {filename.name}\n")
    print(filename)


if __name__ == "__main__":
    main()
