"""Real-host native queue/worker/import lifecycle. Every subprocess has a hard 60s test limit."""
import json
import os
from pathlib import Path
import subprocess
import shutil
import time
from tools.test_timeout import run as run_test, capture


def run(root, archive, package, cli, worker, work):
    work=Path(work);work.mkdir();exchange=work/'exchange';exchange.mkdir()
    env=dict(os.environ,XDG_DATA_HOME=str(work/'data'),XDG_CONFIG_HOME=str(work/'config'),XDG_CACHE_HOME=str(work/'cache'),APPDATA=str(work/'data'),LOCALAPPDATA=str(work/'data'))
    approval=json.loads(capture([cli,'plugin','check',str(archive),'--json']))['approval']
    install={'command':'plugin.install','params':{'path':str(archive),'replace':True,'approve':{'fuel':500000000000,'folders':[{'name':'compute','path':str(exchange),'read':True,'write':True}]}}}
    def call(entry,params=None):return {'command':'plugin.run','params':{'path':str(package),'approval':approval,'entry':entry,'params':params or {}}}
    sequence=0
    def execute(steps,design):
        nonlocal sequence
        sequence+=1;script=work/f'script-{sequence}.json';results=work/f'results-{sequence}.json';script.write_text(json.dumps([install]+steps))
        run_test([cli,'run',str(script),'--in',str(design),'--quiet','--results','--json-out',str(results)],env=env,progress=work/'test-progress.json')
        return json.loads(results.read_text())[1:]
    def compute():
        run_test([str(worker),'--watch',str(exchange),'--once','--threads','2','--job-timeout-seconds','55'],env=env,progress=work/'worker-test-progress.json')
    (exchange/'engine.json').write_text(json.dumps({'state':'ready','updated_unix_seconds':int(time.time())}))
    case=json.loads((root/'tests/integrated-2d.json').read_text());params=dict(case['params'],backend='auto',elements_x=16,elements_y=8,iterations=12)
    queued=work/'queued-2d.sc';replies=execute([call('optimize',params),{'command':'file.save_as','params':{'path':str(queued)}}],root/'tests/fixtures/plate.sc');job=replies[0]['result']['job_id'];compute()
    state=json.loads((exchange/f'{job}.status.json').read_text());assert state['state']=='complete',state
    assert state['result']['retained_cells']<128
    assert state['result']['relative_residual']<=1e-7
    assert (exchange/f'{job}.fields.bin').read_bytes()[:8]==b'TOPOFEA\0'
    imported=work/'imported-2d.sc';replies=execute([call('native-status'),call('native-import'),{'command':'document.inspect','params':{}},{'command':'file.save_as','params':{'path':str(imported)}}],queued)
    assert replies[0]['result']['state']=='complete'
    assert len(replies[2]['bodies'])>1
    cleared=execute([call('clear-results'),{'command':'document.inspect','params':{}}],imported)
    assert len(cleared[1]['bodies'])==1
    # A separate 3D job verifies deformed displacement output.
    case3=json.loads((root/'tests/fieldcraft-cube.json').read_text());params3=dict(case3['params'],compute_backend='native',elements_x=6,elements_y=6,elements_z=6,result_field='displacement',deformed=True,deformation_scale=1000)
    queued3=work/'queued-3d.sc';r=execute([call('fieldcraft-3d',params3),{'command':'file.save_as','params':{'path':str(queued3)}}],root/'tests/fixtures/cube-10mm.json');job3=r[0]['result']['job_id'];compute()
    state=json.loads((exchange/f'{job3}.status.json').read_text());assert state['state']=='complete',state
    assert abs(state['result']['reaction_force_n'][2]-100)<1e-4
    preview=json.loads((exchange/f'{job3}.preview.json').read_text());assert preview['field']=='displacement' and preview['deformation_scale']==1000
    imported3=work/'imported-3d.sc';execute([call('native-import'),{'command':'file.save_as','params':{'path':str(imported3)}}],queued3)
    # Native 3D SIMP uses the saved multi-load setup created by the boundary checks.
    setup_design=work.parent/'boundaries'/'multi-load.sc'
    native_params={'analysis_mode':'optimize','setup_mode':'saved','compute_backend':'native',
        'elements_x':6,'elements_y':6,'elements_z':6,'iterations':12,'volume_fraction':0.7,
        'density_threshold':0.4,'visualize':True}
    saved=work/'queued-saved.sc'
    r=execute([call('fieldcraft-3d',native_params),{'command':'file.save_as','params':{'path':str(saved)}}],setup_design)
    saved_id=r[0]['result']['job_id'];compute()
    state=json.loads((exchange/f'{saved_id}.status.json').read_text());assert state['state']=='complete',state
    assert len(state['result']['mapped_conditions'])==5
    assert state['result']['retained_cells']<216
    for f,r,want in zip(state['result']['applied_force_n'],state['result']['reaction_force_n'],[100,30,-20]):
        assert abs(f-want)<1e-5 and abs(r+want)<1e-4,(f,r,want)
    imported_saved=work/'imported-saved.sc'
    execute([call('native-import'),{'command':'file.save_as','params':{'path':str(imported_saved)}}],saved)
    # Reimport is allowed after the source body's display appearance has changed.
    execute([call('native-import'),call('clear-results')],imported_saved)
    changed=work/'changed-setup.sc'
    execute([call('remove-condition',{'name':'Two points'}),{'command':'file.save_as','params':{'path':str(changed)}}],saved)
    sequence+=1;script=work/f'stale-{sequence}.json';results=work/f'stale-{sequence}-results.json'
    script.write_text(json.dumps([install,call('native-import')]))
    run_test([cli,'run',str(script),'--in',str(changed),'--quiet','--results','--allow-errors','--json-out',str(results)],env=env,check=False)
    stale=json.loads(results.read_text())
    if isinstance(stale,list):stale=stale[-1]
    assert 'error' in stale and 'changed' in json.dumps(stale).lower(),stale
    # Fresh jobs are independent; cancellation before execution never produces a completed result.
    cancelled=work/'cancelled.sc';r=execute([call('fieldcraft-3d',params3),call('native-cancel'),{'command':'file.save_as','params':{'path':str(cancelled)}}],queued3);cancel_id=r[0]['result']['job_id'];compute()
    assert json.loads((exchange/f'{cancel_id}.status.json').read_text())['state']=='cancelled'
    # Reject unsupported hostile requests without touching an external file.
    bad={'protocol':999,'job_id':'bad'};(exchange/'bad.request.json').write_text(json.dumps(bad));compute()
    assert json.loads((exchange/'bad.status.json').read_text())['state']=='failed'
    execute([call('native-clear-history')],cancelled)
    evidence=root/'dist/native-evidence';evidence.mkdir(exist_ok=True)
    for source in [imported, imported3, imported_saved]:shutil.copyfile(source,evidence/source.name)
    print('Native worker: 2D topology, 3D displacement/deformation, physical reactions, binary fields, native import/clear, cancellation and hostile requests passed')
