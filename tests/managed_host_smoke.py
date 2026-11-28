"""Verify managed installation and automatic import against an isolated installed GUI (Linux/Xvfb)."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.test_timeout import run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--app',required=True);parser.add_argument('--setup',required=True);parser.add_argument('--work',required=True,type=Path)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1];work=args.work.resolve();work.mkdir(parents=True,exist_ok=True)
    control=work/'control';control.mkdir(exist_ok=True);runtime=work/'runtime';runtime.mkdir(exist_ok=True);runtime.chmod(0o700)
    env=dict(os.environ,HOME=str(work/'home'),XDG_DATA_HOME=str(work/'data'),XDG_CONFIG_HOME=str(work/'config'),XDG_CACHE_HOME=str(work/'cache'),XDG_RUNTIME_DIR=str(runtime),SOLIDCRAFT_CONTROL_DIR=str(control),LIBGL_ALWAYS_SOFTWARE='1')
    with socket.socket() as probe:probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    deadline=time.monotonic()+45
    def remaining():
        value=deadline-time.monotonic()
        if value<=0:raise RuntimeError('Managed host test reached its 45s work deadline')
        return value
    def request(method,params):
        token=(control/f'{port}.token').read_text().strip()
        with socket.create_connection(('127.0.0.1',port),timeout=min(2,remaining())) as connection:
            connection.settimeout(min(10,remaining()));connection.sendall((json.dumps({'id':1,'method':method,'params':params,'token':token})+'\n').encode())
            with connection.makefile('rb') as reader:reply=json.loads(reader.readline(2*1024*1024))
        assert reply.get('ok'),reply
        return reply['result']
    def command(name,params=None):return request('engine.execute',{'command':name,'params':params or {}})
    log=(work/'app.log').open('w')
    app=subprocess.Popen(['xvfb-run','-a',args.app,'--control',str(port),'--new-instance'],env=env,stdout=log,stderr=log)
    try:
        while not (control/f'{port}.token').exists():
            if app.poll() is not None:raise RuntimeError('Installed GUI exited: '+(work/'app.log').read_text()[-3000:])
            remaining();time.sleep(.1)
        run([args.setup,'--install','--isolated-test','--no-login','--device','cpu'],env=env,cwd=root,seconds=min(20,remaining()))
        command('solid.box',{'corner':[0,0,0],'length':10,'width':10,'height':10,'body_name':'Cube'})
        base=work/'data/topology-optimization';config=json.loads((base/'current.json').read_text());package=Path(config['release'])/'topology-optimization'
        approval=command('plugin.inspect',{'path':str(package)})['approval']
        case=json.loads((root/'tests/fieldcraft-cube.json').read_text());params=dict(case['params'],compute_backend='auto',elements_x=6,elements_y=6,elements_z=6,visualize=True)
        reply=command('plugin.run',{'path':str(package),'approval':approval,'entry':'fieldcraft-3d','params':params});job=reply['result']['job_id']
        while True:
            remaining();state_file=base/'jobs'/f'{job}.status.json';state=json.loads(state_file.read_text())
            if state.get('state') in ['failed','timed_out','cancelled']:raise AssertionError(state)
            if state.get('state')=='complete' and (base/'jobs'/f'{job}.imported').exists():break
            time.sleep(.2)
        inspected=command('document.inspect');assert len(inspected['bodies'])>1,inspected
        assert state['result']['compute_device']=='CPU',state
        command('file.save_as',{'path':str(work/'managed-result.sc')})
        request('ui.screenshot',{'path':str(work/'managed-host.png')})
        (work/'report.json').write_text(json.dumps({'state':'passed','seconds':45-remaining(),'job_id':job,'compute_device':state['result']['compute_device'],'bodies':len(inspected['bodies']),'installed_host':'0.51.1'},indent=2))
        print('Installed GUI: managed install/permissions, Automatic queue, service solve and automatic import passed')
    finally:
        run([args.setup,'--stop'],env=env,cwd=root,seconds=5,check=False)
        app.terminate()
        try:app.wait(timeout=3)
        except subprocess.TimeoutExpired:app.kill();app.wait(timeout=2)
        log.close()

if __name__=='__main__':main()
