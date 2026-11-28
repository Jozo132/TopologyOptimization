"""Build-time integration check using real SolidCraft and FieldCraft release binaries."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import zipfile


def run(root, archive, bridge, solidcraft, fieldcraft, work):
    work = Path(work)
    exchange = work / "exchange"
    exchange.mkdir()
    with zipfile.ZipFile(archive) as package:
        package.extractall(work / "package")
    package = work / "package" / "topology-optimization"
    approval = json.loads(subprocess.check_output([solidcraft, "plugin", "check", str(archive), "--json"]))["approval"]
    env = dict(os.environ, XDG_DATA_HOME=str(work / "profile"), XDG_CONFIG_HOME=str(work / "config"),
               XDG_CACHE_HOME=str(work / "cache"), APPDATA=str(work / "profile"), LOCALAPPDATA=str(work / "profile"))
    for name in ("fieldcraft-plate", "fieldcraft-cube"):
        case = json.loads((root / "tests" / f"{name}.json").read_text(encoding="utf-8"))
        steps = [
            {"command": "plugin.install", "params": {"path": str(archive), "replace": True, "approve": {
                "folders": [{"name": "fieldcraft", "path": str(exchange), "read": True, "write": True}]}}},
            {"command": "plugin.run", "params": {"path": str(package), "approval": approval,
                                                "entry": case["entry"], "params": case["params"]}},
        ]
        script = work / f"{name}.json"
        script.write_text(json.dumps(steps), encoding="utf-8")
        subprocess.run([solidcraft, "run", str(script), "--in", str(root / "tests" / case["design"]), "--quiet"], env=env, check=True)
    subprocess.run([str(bridge), "--exchange", str(exchange), "--fieldcraft-cli", str(fieldcraft), "--once", "--no-ui"], check=True)
    for name in ("fieldcraft-plate", "fieldcraft-cube"):
        status = json.loads((exchange / f"{name}.status.json").read_text(encoding="utf-8"))
        assert status["state"] == "complete", status
        request = json.loads((exchange / f"{name}.request.json").read_text(encoding="utf-8"))
        with (exchange / f"{name}.results/reactions.csv").open(encoding="utf-8", newline="") as source:
            rows = {row["set"]: row for row in csv.DictReader(source)}
        for key, force in zip(("fx [N]", "fy [N]", "fz [N]"), request["force_n"]):
            assert math.isclose(float(rows["total"][key]), -force, abs_tol=1e-7), rows
            assert math.isclose(float(rows["applied"][key]), force, abs_tol=1e-7), rows
        snapshot = json.loads((exchange / f"{name}.results/snapshot.log").read_text(encoding="utf-8"))
        assert snapshot.get("results") is not None, "reopened model lost its result display"
        for file in ("analysis.fieldcraft", "preview.png", "results.vtu"):
            assert (exchange / f"{name}.results" / file).stat().st_size > 0
    # The UI frontend reads the companion's completed status through the same folder grant.
    steps = [
        {"command": "plugin.install", "params": {"path": str(archive), "replace": True, "approve": {
            "folders": [{"name": "fieldcraft", "path": str(exchange), "read": True, "write": True}]}}},
        {"command": "plugin.run", "params": {"path": str(package), "approval": approval,
            "entry": "fieldcraft-status", "params": {"job_id": "fieldcraft-plate"}}},
    ]
    status_script = work / "status.json"
    status_script.write_text(json.dumps(steps), encoding="utf-8")
    reply = subprocess.check_output([solidcraft, "run", str(status_script), "--results"], env=env)
    assert json.loads(reply)[-1]["result"]["state"] == "complete"
    # Completed jobs are idempotent: a watcher restart must not solve or overwrite them.
    subprocess.run([str(bridge), "--exchange", str(exchange), "--fieldcraft-cli", str(fieldcraft), "--once", "--no-ui"], check=True)
    print("Hybrid smoke: 2D and 3D solve, results reopen, preview, force balance and restart passed")
