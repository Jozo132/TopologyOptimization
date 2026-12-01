"""Run under Xvfb and the 60-second watchdog with a fresh work directory."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

app, archive, work = map(Path, sys.argv[1:])
work.mkdir(parents=True, exist_ok=True)
control = work / 'control'
control.mkdir(exist_ok=True)
runtime = work / 'runtime'
runtime.mkdir(exist_ok=True)
runtime.chmod(0o700)
with socket.socket() as s:
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
env = dict(os.environ, SOLIDCRAFT_CONTROL_DIR=str(control), XDG_DATA_HOME=str(work/'data'),
           XDG_CONFIG_HOME=str(work/'config'), XDG_CACHE_HOME=str(work/'cache'),
           XDG_RUNTIME_DIR=str(runtime), SOLIDCRAFT_SETTINGS_DIR=str(work/'settings'), LIBGL_ALWAYS_SOFTWARE="1")
deadline = time.monotonic() + 52

def remaining():
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("MVP smoke deadline")
    return left

def progress(stage, result=None):
    report = {"stage": stage, "result": result}
    (work/'progress.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)

def send(command, params):
    token = (control / f'{port}.token').read_text().strip()
    request = {'id': 1, 'method': 'engine.execute', 'params': {'command': command, 'params': params}, 'token': token}
    with socket.create_connection(('127.0.0.1', port), timeout=remaining()) as conn:
        conn.sendall((json.dumps(request) + '\n').encode())
        with conn.makefile('rb') as response:
            return json.loads(response.readline(2*1024*1024))

with (work/'app.log').open('wb') as log:
    process = subprocess.Popen([str(app.resolve()), '--control', str(port), '--new-instance', '--sample'],
                               env=env, stdout=log, stderr=log)
    try:
        token_path = control / f'{port}.token'
        while not token_path.exists():
            if process.poll() is not None:
                raise RuntimeError('SolidCraft exited during startup')
            remaining()
            time.sleep(.1)
        progress('app-ready')
        install = {'path': str(archive.resolve()), 'replace': True}
        grant = send('plugin.install', dict(install, approve={'command_groups':['gpu-compute'], 'fuel':2_000_000_000_000}))
        assert grant.get('ok'), grant
        plugin = grant['result']
        progress('installed')
        def execute(entry, params):
            result=send('plugin.run', {'path':plugin['folder'],'approval':plugin['approval'],'entry':entry,'params':params})
            progress(entry,result)
            assert result.get('ok'), result
            return result['result']['result']
        mesh = execute('prepare-mesh', {'design_body':[{'type':'body','name':'Plate'}], 'mesh_quality':'draft','element_size_mm':45,'surface_tolerance_mm':0.1})
        assert mesh['state'] == 'mesh-ready' and mesh['elements'] > 0, mesh
        faces=send('model.faces',{'body':'Plate'})
        assert faces.get('ok'),faces
        for face in faces['result']['faces']:
            if face.get('plane_normal') == [0.0,0.0,-1.0]: bottom=face
            if face.get('plane_normal') == [0.0,0.0,1.0] and abs(face['point'][2]-22)<1e-5: top=face
        pick=lambda f:{'type':'face','body':'Plate','index':f['index'],'point':f['point']}
        execute('add-fixture',{'locations':[pick(bottom)],'name':'Support','fixture_type':'fixed','placement':'region'})
        execute('add-force',{'locations':[pick(top)],'name':'Load','direction':'components','force_z_n':-100,'placement':'region'})
        result = execute('fieldcraft-3d',{'mesh_source':'prepared','visualize':False})
        assert result['state'] == 'complete' and abs(result['force_imbalance_n'][2]) < 1e-5, result
        progress('passed')
    finally:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
