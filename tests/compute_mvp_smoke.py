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
    with socket.create_connection(('127.0.0.1', port), timeout=min(remaining(), 20)) as conn:
        conn.sendall((json.dumps(request) + '\n').encode())
        with conn.makefile('rb') as response:
            return json.loads(response.readline(2*1024*1024))

with (work/'app.log').open('wb') as log:
    process = subprocess.Popen([str(app.resolve()), '--control', str(port), '--new-instance'],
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
        denied_install = send('plugin.install', dict(install, approve={'fuel': 2_000_000_000_000}))
        assert denied_install.get('ok'), denied_install
        plugin = denied_install['result']
        run = {'path': plugin['folder'], 'approval': plugin['approval'], 'entry': 'gpu-compute-demo',
               'params': {'gpu_elements': 65536, 'gpu_iterations': 32}}
        denied = send('plugin.run', run)
        assert not denied.get('ok') and 'gpu-compute' in json.dumps(denied).lower(), denied
        progress('unapproved-run-denied')
        grant = send('plugin.install', dict(install, approve={'command_groups':['gpu-compute'], 'fuel':2_000_000_000_000}))
        assert grant.get('ok'), grant
        progress('compute-approved')
        done = send('plugin.run', run)
        assert done.get('ok'), done
        outcome = done['result']['result']
        assert outcome['state'] == 'verified' and outcome['readbacks'] == 1, done
        progress('passed', outcome)
    finally:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
