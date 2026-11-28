"""Build the managed installer for this OS around a previously host-validated plugin ZIP."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.test_timeout import run as run_test
from tools.collect_licenses import collect
from tools.package_setup import package_setup


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plugin-zip',required=True,type=Path)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1];archive=args.plugin_zip.resolve()
    with zipfile.ZipFile(archive) as package:
        manifest=json.loads(package.read('topology-optimization/plugin.json'))
    if manifest['version']!=json.loads((root/'plugin.json').read_text())['version']:raise ValueError('Plugin version differs from the current source')
    target=Path(os.environ.get('CARGO_TARGET_DIR',root/'target')).resolve()
    collect(root)
    subprocess.run(['cargo','build','--locked','--release','--package','topology-worker'],cwd=root,check=True)
    worker=target/'release'/('topology-worker.exe' if os.name=='nt' else 'topology-worker')
    env=dict(os.environ,TOPOLOGY_SETUP_WORKER=str(worker),TOPOLOGY_SETUP_PLUGIN=str(archive))
    subprocess.run(['cargo','build','--locked','--release','--package','topology-setup'],cwd=root,env=env,check=True)
    setup=target/'release'/('topology-setup.exe' if os.name=='nt' else 'topology-setup')
    # Test compilation is bounded too; a cold cache may require another invocation.
    run_test(['cargo','test','--locked','--workspace','--release','--no-run'],cwd=root,env=env)
    run_test(['cargo','test','--locked','--workspace','--release'],cwd=root,env=env)
    sys.path.insert(0,str(root/'tests'));from installer_smoke import run as smoke
    dist=root/'dist';dist.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='companion-',dir=dist) as temporary:
        smoke(root,setup,worker,archive,Path(temporary)/'test')
        result=package_setup(root,setup,manifest['version'],Path(temporary));final=dist/result.name;shutil.move(result,final)
    (dist/f'{final.name}.sha256').write_text(f'{hashlib.sha256(final.read_bytes()).hexdigest()}  {final.name}\n')
    print('Built and verified',final)

if __name__=='__main__':main()
