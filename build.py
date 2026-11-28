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
import tarfile
import platform
import tomllib
import zipfile
import sys
from tools.test_timeout import run as run_test

ROOT = Path(__file__).resolve().parent
MIN_SOLIDCRAFT = (0, 50, 0)


def run(*args):
    print("+", *map(str, args), flush=True)
    if (args[0] == "cargo" and args[1] == "test") or (len(args)>2 and args[1:3] == ("plugin","test")):
        return run_test(args, cwd=ROOT)
    return subprocess.run(list(map(str, args)), cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default=os.environ.get("SOLIDCRAFT_CLI", "solidcraft-cli"),
                        help="path to the installed SolidCraft CLI (or SOLIDCRAFT_CLI)")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    plugin_id, version = manifest["id"], manifest["version"]
    if version != cargo["package"]["version"]:
        raise ValueError("Cargo.toml and plugin.json versions must match")
    upstream = json.loads((ROOT / "vendor/fieldcraft/UPSTREAM.json").read_text(encoding="utf-8"))
    for name, digest in upstream["source_sha256"].items():
        if hashlib.sha256((ROOT / "vendor/fieldcraft" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"vendored FieldCraft source differs from the pinned upstream: {name}")
    if not re.fullmatch(r"[a-z0-9-]+", plugin_id) or not re.fullmatch(r"[0-9A-Za-z.+-]+", version):
        raise ValueError("invalid package id or version")
    cli = shutil.which(args.cli)
    if cli is None:
        raise ValueError("solidcraft-cli is required; install SolidCraft 0.50.0+ or set SOLIDCRAFT_CLI")
    installed = subprocess.check_output([cli, "--version"], text=True)
    match = re.search(r"solidcraft-cli (\d+)\.(\d+)\.(\d+)", installed)
    if match is None or tuple(map(int, match.groups())) < MIN_SOLIDCRAFT:
        raise ValueError(f"requires SolidCraft 0.50.0+; got {installed.strip()}")
    run("cargo", "fmt", "--package", "solidcraft-topology-optimization", "--package", "topology-compute", "--package", "topology-worker", "--package", "topology-setup", "--check")
    from tools.collect_licenses import collect
    collect(ROOT)
    run("cargo", "clippy", "--locked", "--workspace", "--all-targets", "--", "-D", "warnings")
    run_test([sys.executable, "tests/test_timeouts.py"], cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)))
    # Compile the native products separately so cold GUI/GPU dependencies do not
    # consume the individual test process's mandatory one-minute budget.
    run("cargo", "build", "--locked", "--package", "topology-worker", "--package", "topology-setup")
    run("cargo", "test", "--locked", "--workspace", "--no-run")
    run("cargo", "test", "--locked", "--workspace")
    run("cargo", "build", "--locked", "--release", "--target", "wasm32-unknown-unknown")
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    if not target.is_absolute():
        target = ROOT / target
    run("cargo", "build", "--locked", "--release", "--package", "topology-worker")
    worker = target / "release" / ("topology-worker.exe" if os.name == "nt" else "topology-worker")
    module = target / "wasm32-unknown-unknown/release/solidcraft_topology_optimization.wasm"
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    # Only promote a ZIP after the component and real-host tests pass.
    with tempfile.TemporaryDirectory(prefix="build-", dir=dist) as temporary:
        package = Path(temporary) / plugin_id
        package.mkdir()
        run("wasm-tools", "component", "new", module, "-o", package / manifest["runtime"]["module"])
        component = package / manifest["runtime"]["module"]
        if component.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("component exceeds SolidCraft's 16 MiB plugin limit")
        run("wasm-tools", "validate", component)
        (package / "plugin.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
        names = ["plugin.json", manifest["runtime"]["module"], "README.md", "ATTRIBUTION.md",
                 "LICENSE-MIT", "LICENSE-APACHE", "third-party/fieldcraft/LICENSE-MIT",
                 "third-party/fieldcraft/LICENSE-APACHE", "third-party/fieldcraft/NOTICE",
                 "third-party/NOTICE.md"]
        names += ["docs/native-compute.md", "docs/native-performance.json", "docs/solidcraft-plugin-audit.md", "docs/screenshots/topology-setup.png", "attribution/pending/gpu-installer-evidence.md"]
        names += ["third-party/RUST-LICENSES.txt", "third-party/rust/INDEX.md"]
        names += [str(p.relative_to(ROOT)).replace(os.sep, "/") for p in sorted((ROOT / "icons").glob("*.svg"))]
        for name in names[2:]:
            (package / name).parent.mkdir(parents=True, exist_ok=True)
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
        sys.path.insert(0, str(ROOT / "tests"))
        from visualization_smoke import run as visualization_smoke
        visualization_smoke(ROOT, archive, package, cli, Path(temporary) / "lifecycle")
        from boundary_smoke import run as boundary_smoke
        boundary_smoke(ROOT, archive, package, cli, Path(temporary) / "boundaries")
        from native_smoke import run as native_smoke
        native_smoke(ROOT, archive, package, cli, worker, Path(temporary) / "native")
        setup_env=dict(os.environ, TOPOLOGY_SETUP_WORKER=str(worker.resolve()), TOPOLOGY_SETUP_PLUGIN=str(archive.resolve()))
        subprocess.run(["cargo", "build", "--locked", "--release", "--package", "topology-setup"], cwd=ROOT, env=setup_env, check=True)
        setup=target / "release" / ("topology-setup.exe" if os.name=="nt" else "topology-setup")
        from installer_smoke import run as installer_smoke
        installer_smoke(ROOT,setup,worker,archive,Path(temporary)/"installer")
        from tools.package_setup import package_setup
        setup_artifact=package_setup(ROOT,setup,version,Path(temporary))
        setup_final=dist/setup_artifact.name
        setup_artifact.replace(setup_final)
        (dist/f"{setup_final.name}.sha256").write_text(f"{hashlib.sha256(setup_final.read_bytes()).hexdigest()}  {setup_final.name}\n")
        worker_archive = Path(temporary) / f"topology-worker-{version}-{platform.system().lower()}-{platform.machine().lower()}.tar.gz"
        with tarfile.open(worker_archive, "w:gz") as output:
            prefix = f"topology-worker-{version}"
            output.add(worker, arcname=f"{prefix}/{worker.name}")
            output.add(ROOT / "worker/README.md", arcname=f"{prefix}/README.md")
            for name in ["LICENSE-MIT", "LICENSE-APACHE", "ATTRIBUTION.md", "third-party", "docs/native-compute.md", "docs/native-performance.json"]:
                output.add(ROOT / name, arcname=f"{prefix}/{name}")
        worker_final = dist / worker_archive.name
        worker_archive.replace(worker_final)
        worker_checksum = hashlib.sha256(worker_final.read_bytes()).hexdigest()
        (dist / f"{worker_final.name}.sha256").write_text(f"{worker_checksum}  {worker_final.name}\n", encoding="utf-8")
        final = dist / archive.name
        archive.replace(final)
        checksum = hashlib.sha256(final.read_bytes()).hexdigest()
        (dist / f"{final.name}.sha256").write_text(f"{checksum}  {final.name}\n", encoding="utf-8")
    print(f"Built managed installer: {setup_final} ({setup_final.stat().st_size:,} bytes)")
    print(f"Built native worker: {worker_final} ({worker_final.stat().st_size:,} bytes)")
    print(f"Built and validated {final} ({final.stat().st_size:,} bytes)\nSHA-256: {checksum}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, RuntimeError) as error:
        raise SystemExit(f"Build failed: {error}") from error
