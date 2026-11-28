"""Exercise the bundled installer/service with isolated user data and a local mock host."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from tools.test_timeout import run as run_test


def run(root,setup,worker,archive,work):
    work=Path(work);work.mkdir();control=work/'control';control.mkdir()
    env=dict(os.environ,XDG_DATA_HOME=str(work/'data'),XDG_CONFIG_HOME=str(work/'config'),HOME=str(work/'home'),LOCALAPPDATA=str(work/'data'),APPDATA=str(work/'roaming'),SOLIDCRAFT_CONTROL_DIR=str(control))
    if os.name=='nt':base=work/'data/TopologyOptimization'
    elif __import__('sys').platform=='darwin':base=work/'home/Library/Application Support/TopologyOptimization'
    else:base=work/'data/topology-optimization'
    token='installer-test-token-only';listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen();listener.settimeout(0.2)
    (control/'current.port').write_text(str(listener.getsockname()[1]));(control/f'{listener.getsockname()[1]}.token').write_text(token)
    calls=[];errors=[];stop=threading.Event()
    def server():
        while not stop.is_set():
            try:client,_=listener.accept()
            except socket.timeout:continue
            except OSError:return
            try:
                with client,client.makefile('rwb') as stream:
                    request=json.loads(stream.readline(2*1024*1024));assert request['token']==token
                    params=request['params'];calls.append(params);command=params['command']
                    assert command in ['plugin.list','plugin.install'],command
                    if command=='plugin.install':
                        assert params['params']['approve']['folders']==[{'name':'compute','path':str(base/'jobs'),'read':True,'write':True}]
                        assert Path(params['params']['path']).is_file()
                    stream.write((json.dumps({'id':1,'ok':True,'result':{'installed':command=='plugin.install'}})+'\n').encode());stream.flush()
            except Exception as error:errors.append(error)
    thread=threading.Thread(target=server,daemon=True);thread.start()
    try:
        run_test([setup,'--install','--isolated-test','--no-login','--no-auto-import','--device','cpu'],env=env,cwd=root)
        assert not errors,errors
        assert [c['command'] for c in calls]==['plugin.list','plugin.install'],calls
        config=json.loads((base/'current.json').read_text());release=Path(config['release'])
        installed_worker=release/('topology-worker.exe' if os.name=='nt' else 'topology-worker')
        assert hashlib.sha256(installed_worker.read_bytes()).digest()==hashlib.sha256(Path(worker).read_bytes()).digest()
        assert (release/'topology-optimization.zip').read_bytes()==Path(archive).read_bytes()
        assert (release/'topology-optimization/plugin.json').is_file()
        heartbeat=json.loads((base/'jobs/engine.json').read_text());assert heartbeat['state']=='ready'
        assert not list((work/'config').glob('autostart/*'))
        # Submit a real FEA job; the installed supervisor starts the bundled worker automatically.
        def edge(x):return {'type':'edge','a':[x,0,0],'b':[x,10,0]}
        job={'protocol':1,'job_id':'installer-smoke','source_key':'test','body':'Plate',
            'grid':{'dimension':2,'cells':[8,4,1],'origin_mm':[0,0,0],'size_mm':[20,10,1]},
            'material':{'young_mpa':70000,'poisson':0.3,'thickness_mm':1},'domain':{'type':'box'},'frame':None,'optimize':None,
            'conditions':[{'name':'clamp','locations':[edge(0)],'kind':{'type':'fixture','restraints':[{'normal':[1,0,0],'displacement_mm':0},{'normal':[0,1,0],'displacement_mm':0}]}},
            {'name':'load','locations':[edge(20)],'kind':{'type':'force','vector_n':[0,-100,0],'per_location':False}}]}
        (base/'jobs/installer-smoke.request.json').write_text(json.dumps(job))
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            path=base/'jobs/installer-smoke.status.json'
            if path.exists():
                state=json.loads(path.read_text())
                if state.get('state') in ['complete','failed','timed_out']:break
            time.sleep(.1)
        else:raise AssertionError('Managed service did not finish the small job')
        assert state['state']=='complete',state
        assert state['result']['compute_device']=='CPU'
        assert abs(state['result']['reaction_force_n'][1]-100)<1e-4
        # Stop during a longer job: retain its checkpoint and publish cancellation.
        job['job_id']='installer-stop';job['grid']['cells']=[100,100,1]
        job['optimize']={'iterations':200,'volume_fraction':0.6,'density_threshold':0.25}
        (base/'jobs/installer-stop.request.json').write_text(json.dumps(job))
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            status_file=base/'jobs/installer-stop.status.json'
            if status_file.exists() and json.loads(status_file.read_text()).get('state')=='running':break
            time.sleep(.05)
        else:raise AssertionError('The stop test never entered running state')
    finally:
        run_test([setup,'--stop'],env=env,cwd=root,check=False)
        stop.set();listener.close();thread.join(timeout=1)
    stopped=json.loads((base/'jobs/installer-stop.status.json').read_text())
    assert stopped['state']=='cancelled',stopped
    assert 'checkpoint' in stopped,stopped
    assert not (base/'jobs/engine.json').exists()
    print('Installer: bundled payload, automatic folder, authenticated host setup, managed worker startup, real FEA and clean shutdown passed')
