"""Review/build helper: no test may run beyond 60 seconds; timeout checkpoints survive cleanup."""
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time


def run(args, *, cwd=None, env=None, progress=None, check=True, stdout=None,
        seconds=60, silent=False, audit_path=None):
    if not 0 < seconds <= 60:
        raise ValueError('Test timeouts must be between 0 and 60 seconds')
    started = time.monotonic()
    progress = Path(progress or Path(cwd or '.').resolve() / 'dist/test-progress.json')
    audit = Path(audit_path or Path(cwd or '.').resolve() / 'dist/test-timeout.json')
    progress.parent.mkdir(parents=True, exist_ok=True)
    lines, out_lines, err_lines = [], [], []
    proc = subprocess.Popen(list(map(str, args)), cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=(os.name == 'posix'))
    def mark(state):
        checkpoint=None
        for line in reversed(lines):
            try:
                value=json.loads(line)
                if isinstance(value,dict):
                    checkpoint=value.get('checkpoint',value.get('progress',value));break
            except ValueError:
                pass
        data=json.dumps({'state':state,'elapsed_seconds':time.monotonic()-started,
            'timeout_seconds':seconds,'command':list(map(str,args)),
            'last_checkpoint':checkpoint,'last_output':''.join(lines)[-6000:]},indent=2)+'\n'
        progress.write_text(data)
        if state=='timed_out':
            audit.parent.mkdir(parents=True,exist_ok=True);audit.write_text(data)
    def drain(stream,target):
        try:
            for line in stream:
                lines.append(line);target.append(line)
                if not silent:print(line,end='',flush=True)
        finally:
            stream.close()
    readers=[threading.Thread(target=drain,args=(proc.stdout,out_lines),daemon=True),
             threading.Thread(target=drain,args=(proc.stderr,err_lines),daemon=True)]
    for reader in readers:reader.start()
    mark('running')
    try:
        code=proc.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        mark('timed_out')
        if os.name=='posix':os.killpg(proc.pid,signal.SIGKILL)
        else:subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5)
        proc.wait()
        for reader in readers:reader.join(timeout=1)
        raise RuntimeError(f'Test stopped after {seconds} seconds. Progress: {progress}; preserved audit: {audit}')
    for reader in readers:reader.join(timeout=1)
    mark('passed' if code==0 else 'failed')
    if code and check:raise subprocess.CalledProcessError(code,args)
    return subprocess.CompletedProcess(args,code,''.join(out_lines),''.join(err_lines))


def capture(args, **kwargs):
    return run(args,silent=True,**kwargs).stdout


if __name__=='__main__':
    import sys
    run(sys.argv[1:])
