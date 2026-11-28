"""Build-time checks of result replacement, cleanup, visibility and undo on the real host."""
import json
import os
from pathlib import Path
import subprocess
from tools.test_timeout import run as run_test, capture


def run(root, archive, package, cli, work):
    work = Path(work)
    work.mkdir()
    env = dict(os.environ, XDG_DATA_HOME=str(work / "profile"), XDG_CONFIG_HOME=str(work / "config"),
               XDG_CACHE_HOME=str(work / "cache"), APPDATA=str(work / "profile"), LOCALAPPDATA=str(work / "profile"))
    approval = json.loads(capture([cli, "plugin", "check", str(archive), "--json"]))["approval"]
    case = json.loads((root / "tests/visualized-plate.json").read_text(encoding="utf-8"))
    analyze = {"command": "plugin.run", "params": {"path": str(package), "approval": approval,
               "entry": "fieldcraft-2d", "params": case["params"]}}
    inspect = {"command": "document.inspect", "params": {}}
    clear = {"command": "plugin.run", "params": {"path": str(package), "approval": approval,
             "entry": "clear-results", "params": {}}}
    other = {"command": "timeline.add", "params": {"feature": {"type": "mesh_import", "name": "Unrelated mesh",
             "file": "user-created", "meshes": [{"name": "Reference triangle", "positions": [0,0,20, 1,0,20, 0,1,20], "triangles": [0,1,2]}]}}}
    steps = [
        {"command": "plugin.install", "params": {"path": str(archive), "approve": {"fuel": json.loads((root / "plugin.json").read_text())["runtime"]["limits"]["fuel"]}}},
        other, analyze, inspect, analyze, inspect, clear, inspect,
        {"command": "edit.undo", "params": {}}, inspect, clear,
        {"command": "browser.visibility", "params": {"items": ["Plate"], "visible": False}},
        analyze, clear, inspect,
    ]
    script, results = work / "script.json", work / "results.json"
    script.write_text(json.dumps(steps), encoding="utf-8")
    run_test([cli, "run", str(script), "--in", str(root / "tests" / case["design"]),
                    "--quiet", "--results", "--json-out", str(results)], env=env, check=True, stdout=subprocess.DEVNULL)
    replies = json.loads(results.read_text(encoding="utf-8"))
    for index in (3, 5, 9):
        bodies = replies[index]["bodies"]
        assert len(bodies) == 14, (index, bodies)
        assert next(b for b in bodies if b["name"] == "Plate")["visible"] is True
    for index, visible in ((7, True), (14, False)):
        bodies = replies[index]["bodies"]
        assert len(bodies) == 2, bodies
        assert next(b for b in bodies if b["name"] == "Plate")["visible"] is visible
        assert any(b["name"] == "Reference triangle" for b in bodies)
    assert replies[6]["result"]["removed_features"] == 1
    # Appearance changes, unlike transient viewport visibility, survive plugin transactions.
    checks = [steps[0], {"command":"appearance.assign","params":{"bodies":["Plate"],"color":"#123456","opacity":0.8}},
        {"command":"appearance.assign","params":{"body":"Plate","faces":[[50,30,3]],"color":"#abcdef","opacity":0.6}},
        analyze, {"command":"appearance.list","params":{"body":"Plate"}}, clear,
        {"command":"appearance.list","params":{"body":"Plate"}}]
    checks[0]["params"]["replace"]=True
    script.write_text(json.dumps(checks),encoding="utf-8")
    run_test([cli,"run",str(script),"--in",str(root/"tests"/case["design"]),"--quiet","--results","--json-out",str(results)],env=env,check=True,stdout=subprocess.DEVNULL)
    looks=json.loads(results.read_text(encoding="utf-8"))
    assert looks[4]["bodies"]["Plate"]["opacity"]==0
    assert looks[6]["bodies"]["Plate"]["color"]=="#123456"
    assert looks[6]["bodies"]["Plate"]["opacity"]==0.8
    face=next(f for f in looks[6]["faces"] if f["body"]=="Plate")
    assert face["appearance"]["color"]=="#abcdef" and face["appearance"]["opacity"]==0.6
    print("Visualization lifecycle: replacement, clear, undo, original visibility and unrelated meshes passed")
