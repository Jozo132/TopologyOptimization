"""Build a locally validated plugin ZIP; publishing is always manual."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tomllib
import zipfile
import platform
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
MIN_SOLIDCRAFT = (0, 50, 0)


def run(*args):
    print("+", *map(str, args), flush=True)
    return subprocess.run(list(map(str, args)), cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default=os.environ.get("SOLIDCRAFT_CLI", "solidcraft-cli"),
                        help="path to the installed SolidCraft CLI (or SOLIDCRAFT_CLI)")
    parser.add_argument("--fieldcraft-archive", type=Path,
                        help="official FieldCraft 0.8.1 Linux x86_64 tar.gz; verifies checksum, bundles runtime and runs hybrid tests")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    plugin_id, version = manifest["id"], manifest["version"]
    companion = tomllib.loads((ROOT / "companion/Cargo.toml").read_text(encoding="utf-8"))
    if version != cargo["package"]["version"] or version != companion["package"]["version"]:
        raise ValueError("Plugin, companion and manifest versions must match")
    if not re.fullmatch(r"[a-z0-9-]+", plugin_id) or not re.fullmatch(r"[0-9A-Za-z.+-]+", version):
        raise ValueError("invalid package id or version")
    cli = shutil.which(args.cli)
    if cli is None:
        raise ValueError("solidcraft-cli is required; install SolidCraft 0.50.0+ or set SOLIDCRAFT_CLI")
    installed = subprocess.check_output([cli, "--version"], text=True)
    match = re.search(r"solidcraft-cli (\d+)\.(\d+)\.(\d+)", installed)
    if match is None or tuple(map(int, match.groups())) < MIN_SOLIDCRAFT:
        raise ValueError(f"requires SolidCraft 0.50.0+; got {installed.strip()}")
    run("cargo", "fmt", "--all", "--check")
    run("cargo", "clippy", "--locked", "--workspace", "--all-targets", "--", "-D", "warnings")
    run("cargo", "test", "--locked", "--workspace")
    run("cargo", "build", "--locked", "--release", "-p", "topology-fieldcraft-bridge")
    run("cargo", "build", "--locked", "--release", "--target", "wasm32-unknown-unknown")
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    if not target.is_absolute():
        target = ROOT / target
    module = target / "wasm32-unknown-unknown/release/solidcraft_topology_optimization.wasm"
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    # Only promote a ZIP after the component and real-host tests pass.
    with tempfile.TemporaryDirectory(prefix="build-", dir=dist) as temporary:
        package = Path(temporary) / plugin_id
        package.mkdir()
        run("wasm-tools", "component", "new", module, "-o", package / manifest["runtime"]["module"])
        run("wasm-tools", "validate", package / manifest["runtime"]["module"])
        (package / "plugin.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
        names = ["plugin.json", manifest["runtime"]["module"], "README.md", "ATTRIBUTION.md",
                 "LICENSE-MIT", "LICENSE-APACHE"]
        for name in names[2:]:
            shutil.copyfile(ROOT / name, package / name)
        archive = Path(temporary) / f"{plugin_id}-{version}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
            for name in sorted(names):
                info = zipfile.ZipInfo(f"{plugin_id}/{name}", date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                output.writestr(info, (package / name).read_bytes())
        run(cli, "plugin", "check", archive)
        shutil.copytree(ROOT / "tests", package / "tests")
        run(cli, "plugin", "test", package, "--require-cases")
        final = dist / archive.name
        archive.replace(final)
        checksum = hashlib.sha256(final.read_bytes()).hexdigest()
        (dist / f"{final.name}.sha256").write_text(f"{checksum}  {final.name}\n", encoding="utf-8")
    print(f"Built and validated {final}\nSHA-256: {checksum}")
    bridge = target / "release" / ("topology-fieldcraft-bridge.exe" if os.name == "nt" else "topology-fieldcraft-bridge")
    with tempfile.TemporaryDirectory(prefix="hybrid-", dir=dist) as temporary:
        bundle = Path(temporary) / "topology-optimization"
        bundle.mkdir()
        shutil.copy2(bridge, bundle / bridge.name)
        shutil.copy2(final, bundle / final.name)
        for name in ("README.md", "ATTRIBUTION.md", "LICENSE-MIT", "LICENSE-APACHE"):
            shutil.copy2(ROOT / name, bundle / name)
        shutil.copytree(ROOT / "third-party", bundle / "third-party")
        if args.fieldcraft_archive:
            if sys.platform != "linux" or platform.machine() != "x86_64":
                raise ValueError("the pinned bundled runtime is Linux x86_64; use the native bridge with your installed FieldCraft on other platforms")
            expected = "987be64ed96f168d6e7224a8b3ddcac02aa3c17f448f6490c88b3868378e1708"
            if hashlib.sha256(args.fieldcraft_archive.read_bytes()).hexdigest() != expected:
                raise ValueError("FieldCraft archive SHA-256 does not match the pinned official 0.8.1 release")
            unpacked = Path(temporary) / "runtime"
            with tarfile.open(args.fieldcraft_archive) as runtime:
                runtime.extractall(unpacked, filter="data")
            runtime = unpacked / "fieldcraft-0.8.1-linux-x86_64"
            for name in ("LICENSE-MIT", "LICENSE-APACHE", "NOTICE", "THIRD-PARTY-LICENSES.txt"):
                if not (runtime / "share/doc/fieldcraft" / name).is_file():
                    raise ValueError(f"FieldCraft runtime is missing {name}")
            shutil.move(runtime, bundle / "fieldcraft")
            sys.path.insert(0, str(ROOT / "tests"))
            from hybrid_smoke import run as hybrid_smoke
            smoke = Path(temporary) / "smoke"
            smoke.mkdir()
            hybrid_smoke(ROOT, final, bundle / bridge.name, cli, bundle / "fieldcraft/bin/fieldcraft-cli", smoke)
        kind = "hybrid" if args.fieldcraft_archive else "companion"
        name = f"topology-optimization-{version}-{sys.platform}-{platform.machine()}-{kind}"
        made = shutil.make_archive(str(Path(temporary) / name), "zip", Path(temporary), bundle.name)
        hybrid = dist / f"{name}.zip"
        Path(made).replace(hybrid)
        digest = hashlib.sha256(hybrid.read_bytes()).hexdigest()
        (dist / f"{hybrid.name}.sha256").write_text(f"{digest}  {hybrid.name}\n", encoding="utf-8")
        print(f"Built {hybrid} ({'bundled FieldCraft 0.8.1; hybrid tests passed' if args.fieldcraft_archive else 'requires an installed FieldCraft 0.8.1'})")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Build failed: {error}") from error
