"""Real-host multi-support, angled/multipoint load and design-storage checks."""
import json
import math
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

    def call(entry, params=None):
        return {"command": "plugin.run", "params": {"path": str(package), "approval": approval,
                "entry": entry, "params": params or {}}}

    def face(index, point):
        return {"type": "face", "body": "Cube", "index": index, "point": point}

    left = face(2, [0, 5, 5])
    bottom = face(5, [5, 5, 0])
    right = face(4, [10, 5, 5])
    solve = call("fieldcraft-3d", {"setup_mode": "saved", "elements_x": 6, "elements_y": 6, "elements_z": 6,
                                  "visualize": True, "deformed": True, "deformation_scale": 0})
    steps = [
        {"command": "plugin.install", "params": {"path": str(archive), "approve": {"fuel": json.loads((root / "plugin.json").read_text())["runtime"]["limits"]["fuel"]}}},
        call("add-fixture", {"name": "Left clamp", "locations": [left], "placement": "region", "fixture_type": "fixed"}),
        call("add-fixture", {"name": "Bottom roller", "locations": [bottom], "placement": "region", "fixture_type": "roller-z"}),
        call("add-force", {"name": "Side pull", "locations": [right], "placement": "region", "direction": "components",
                           "force_x_n": 100, "force_y_n": 0, "force_z_n": 0}),
        call("add-force", {"name": "Two points", "locations": [face(4, [10, 0, 10]), face(4, [10, 10, 10])],
                           "placement": "points", "direction": "components", "force_x_n": 0, "force_y_n": 0,
                           "force_z_n": -10, "distribution": "per_location"}),
        call("add-force", {"name": "Angled point", "placement": "coordinates", "point_x_mm": 10, "point_y_mm": 5,
                           "point_z_mm": 5, "direction": "angles", "force_n": 30, "azimuth_deg": 90, "elevation_deg": 0}),
        solve,
        {"command": "file.save_as", "params": {"path": str(work / "multi-load.sc")}},
        {"command": "doc.open", "params": {"path": str(work / "multi-load.sc")}},
        {"command": "storage.get", "params": {"plugin": "topology-optimization"}},
        call("add-force", {"name": "Side pull", "locations": [right], "placement": "region", "direction": "components",
                           "force_x_n": 50, "force_y_n": 0, "force_z_n": 0}),
        solve,
        call("remove-condition", {"name": "Two points"}), solve,
        call("clear-setup"),
        call("add-fixture", {"name": "Clamp", "locations": [left], "placement": "region", "fixture_type": "fixed"}),
        call("add-fixture", {"name": "Drive", "locations": [right], "placement": "region", "fixture_type": "displacement",
                             "hold_x": True, "hold_y": False, "hold_z": False, "displacement_x_mm": 0.01}),
        call("add-force", {"placement": "coordinates", "point_x_mm": 10, "point_y_mm": 5, "point_z_mm": 5,
                           "direction": "components", "force_x_n": 0, "force_y_n": 0, "force_z_n": -1}),
        solve,
        call("clear-setup"),
        call("add-fixture", {"name": "Custom clamp", "locations": [left], "placement": "region", "fixture_type": "custom",
                             "hold_x": True, "hold_y": True, "hold_z": True}),
        call("add-force", {"locations": [right], "placement": "region", "direction": "angles",
                           "force_n": 10, "azimuth_deg": 0, "elevation_deg": 0}),
        solve,
        call("add-fixture", {"name": "Normal roller", "locations": [bottom], "placement": "region", "fixture_type": "roller-normal"}),
        solve,
    ]
    script, results = work / "script.json", work / "results.json"
    script.write_text(json.dumps(steps), encoding="utf-8")
    run_test([cli, "run", str(script), "--in", str(root / "tests/fixtures/cube-10mm.json"),
                    "--quiet", "--results", "--json-out", str(results)], env=env, check=True, stdout=subprocess.DEVNULL)
    replies = json.loads(results.read_text(encoding="utf-8"))
    for index, expected in ((6, [100, 30, -20]), (11, [50, 30, -20]), (13, [50, 30, 0]), (18, [0, 0, -1]), (22, [10, 0, 0]), (24, [10, 0, 0])):
        answer = replies[index]["result"]
        for f, r, want in zip(answer["applied_force_n"], answer["reaction_force_n"], expected):
            assert math.isclose(f, want, abs_tol=1e-6), (index, answer)
            assert math.isclose(r, -want, abs_tol=1e-6), (index, answer)
        assert answer["state"] == "complete"
    assert len(replies[9]["document"]["setup"]["groups"]) == 5
    assert len(replies[11]["result"]["mapped_conditions"]) == 5
    assert replies[18]["result"]["max_displacement_mm"] >= 0.01 - 1e-8
    # Distinct sketch points on one surface are independently pickable in the GUI.
    point_steps=[steps[0],
        {"command":"sketch.create","params":{"plane":{"origin":[0,0,10],"x_dir":[1,0,0],"y_dir":[0,1,0]},"project_edges":False}},
        {"command":"sketch.point","params":{"point":[10,0],"id":"p1","connect":False}},
        {"command":"sketch.point","params":{"point":[10,10],"id":"p2","connect":False}},
        {"command":"sketch.finish","params":{}},
        call("add-fixture",{"name":"Clamp","locations":[left],"placement":"region","fixture_type":"fixed"}),
        call("add-force",{"name":"Sketch points","locations":[{"type":"external_sketch_point","sketch":2,"id":"p1"},{"type":"external_sketch_point","sketch":2,"id":"p2"}],
             "placement":"points","direction":"components","force_x_n":0,"force_y_n":0,"force_z_n":-7,"distribution":"per_location"}),
        solve,
    ]
    point_steps[0]["params"]["replace"]=True
    script.write_text(json.dumps(point_steps),encoding="utf-8")
    run_test([cli,"run",str(script),"--in",str(root/"tests/fixtures/cube-10mm.json"),"--quiet","--results","--json-out",str(results)],env=env,check=True,stdout=subprocess.DEVNULL)
    answer=json.loads(results.read_text(encoding="utf-8"))[-1]["result"]
    assert math.isclose(answer["applied_force_n"][2],-14,abs_tol=1e-6)
    assert math.isclose(answer["reaction_force_n"][2],14,abs_tol=1e-6)
    plate = json.loads((root / "tests/fieldcraft-plate.json").read_text())
    plate_steps = [point_steps[0],
        call("add-fixture", {"locations": plate["params"]["fixed_edges"], "placement": "region", "fixture_type": "fixed"}),
        call("add-force", {"locations": plate["params"]["load_edges"], "placement": "region", "direction": "angles", "force_n": 100, "azimuth_deg": -90, "elevation_deg": 0}),
        call("fieldcraft-2d", {"setup_mode": "saved", "face": plate["params"]["face"], "thickness_mm": 3, "elements_x": 16, "elements_y": 8, "visualize": True}),
        {"command":"file.save_as", "params":{"path":str(work / "plate-setup.sc")}},
    ]
    script.write_text(json.dumps(plate_steps), encoding="utf-8")
    run_test([cli, "run", str(script), "--in", str(root / "tests/fixtures/plate.sc"), "--quiet", "--results", "--json-out", str(results)], env=env, check=True, stdout=subprocess.DEVNULL)
    answer = json.loads(results.read_text(encoding="utf-8"))[-2]["result"]
    assert math.isclose(answer["applied_force_n"][1], -100, abs_tol=1e-6)
    assert math.isclose(answer["reaction_force_n"][1], 100, abs_tol=1e-6)
    plate_optimization = [point_steps[0], call("fieldcraft-2d", {"analysis_mode":"optimize", "setup_mode":"saved", "face":plate["params"]["face"],
         "thickness_mm":3, "elements_x":16, "elements_y":8, "iterations":15, "volume_fraction":0.6,
         "density_threshold":0.25, "visualize":True}),
         {"command":"file.save_as", "params":{"path":str(work / "optimized-plate.sc")}}]
    script.write_text(json.dumps(plate_optimization), encoding="utf-8")
    run_test([cli,"run",str(script),"--in",str(work / "plate-setup.sc"),"--quiet","--results","--json-out",str(results)],env=env,check=True,stdout=subprocess.DEVNULL)
    answer=json.loads(results.read_text(encoding="utf-8"))[1]["result"]
    assert answer["optimization"]["removed_cells"]>0
    assert math.isclose(answer["reaction_force_n"][1],100,abs_tol=1e-6)
    optimization_steps = [point_steps[0],
        call("fieldcraft-3d", {"analysis_mode": "optimize", "setup_mode": "saved", "elements_x": 6, "elements_y": 6, "elements_z": 6,
                               "iterations": 15, "volume_fraction": 0.7, "density_threshold": 0.5,
                               "visualize": True, "result_field": "von_mises"}),
        {"command": "file.save_as", "params": {"path": str(work / "optimized-multi.sc")}},
    ]
    script.write_text(json.dumps(optimization_steps), encoding="utf-8")
    run_test([cli, "run", str(script), "--in", str(work / "multi-load.sc"), "--quiet", "--results", "--json-out", str(results)], env=env, check=True, stdout=subprocess.DEVNULL)
    answer = json.loads(results.read_text(encoding="utf-8"))[1]["result"]
    assert len(answer["mapped_conditions"]) == 5
    assert answer["optimization"]["removed_cells"] > 0
    assert answer["elements"] == answer["optimization"]["retained_cells"]
    assert abs(answer["optimization"]["optimized_density_fraction"] - 0.7) < 1e-6
    assert all(not c["removed"] for c in answer["optimization"]["cells"] if c["protected"])
    history = answer["optimization"]["history"]
    assert answer["optimization"]["density_model_compliance_n_mm"] < history[0]["compliance_n_mm"]
    for f, r, want in zip(answer["applied_force_n"], answer["reaction_force_n"], [100, 30, -20]):
        assert math.isclose(f, want, abs_tol=1e-6)
        assert math.isclose(r, -want, abs_tol=1e-6)
    print("FieldCraft optimization: five saved conditions, protected cells, material removal, independent solid FEA and result rendering passed")
    print("Boundary setup: arbitrary side faces, two fixtures, vector/angle/multipoint forces, editing, removal, save/reopen and prescribed/custom restraints passed")
