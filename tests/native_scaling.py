"""Optional native scaling check. Each process is capped at 60s; evidence stays in dist."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.test_timeout import run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worker',type=Path)
    parser.add_argument('--cells',type=int,default=32)
    parser.add_argument('--dimension',type=int,choices=[2,3],default=3)
    parser.add_argument('--iterations',type=int,default=20)
    parser.add_argument('--threads',type=int,default=12)
    parser.add_argument('--device',choices=['auto','cpu','gpu'],default='cpu')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    folder=root/'dist'/f'scaling-{args.dimension}d-{args.cells}-{args.iterations}-{time.time_ns()}'
    folder.mkdir(parents=True)
    def face(x):return {'type':'face','origin':[x,0,0],'x':[0,1,0],'y':[0,0,1],'polygons':[[[0,0],[10,0],[10,10],[0,10]]]}
    job={'protocol':1,'job_id':'scaling','source_key':'benchmark','body':'Cantilever',
        'grid':{'dimension':3,'cells':[args.cells]*3,'origin_mm':[0]*3,'size_mm':[30,10,10]},
        'material':{'young_mpa':70000,'poisson':0.3,'thickness_mm':1},'domain':{'type':'box'},
        'conditions':[{'name':'clamp','locations':[face(0)],'kind':{'type':'fixture','restraints':[
            {'normal':v,'displacement_mm':0} for v in [[1,0,0],[0,1,0],[0,0,1]]]}},
            {'name':'load','locations':[face(30)],'kind':{'type':'force','vector_n':[0,0,-100],'per_location':False}}],
        'optimize':{'iterations':args.iterations,'volume_fraction':0.5,'density_threshold':0.25},
        'solver':{'relative_tolerance':1e-6,'max_iterations':500},'max_memory_mib':4096,'frame':None}
    if args.dimension==2:
        job['grid'].update(dimension=2,cells=[args.cells,args.cells,1],size_mm=[100,60,3])
        job['material']['thickness_mm']=3
        job['conditions'][0]['locations']=[{'type':'edge','a':[0,0,0],'b':[0,60,0]}]
        job['conditions'][0]['kind']['restraints']=job['conditions'][0]['kind']['restraints'][:2]
        job['conditions'][1]['locations']=[{'type':'edge','a':[100,0,0],'b':[100,60,0]}]
        job['conditions'][1]['kind']['vector_n']=[0,-100,0]
        job['optimize']['volume_fraction']=0.6
    (folder/'scaling.request.json').write_text(json.dumps(job))
    started=time.monotonic()
    try:
        run([args.worker.resolve(),'--watch',folder,'--once','--threads',args.threads,'--job-timeout-seconds','55','--device',args.device],
            cwd=root,progress=folder/'test-progress.json')
        result=json.loads((folder/'scaling.status.json').read_text())
        assert result['state']=='complete',result
        summary=result['result']
        assert summary['relative_residual']<=1e-6
        assert summary['retained_cells']<args.cells**args.dimension
        assert max(map(abs,summary['force_imbalance_n']))<0.01
        report={'state':'passed','dimension':args.dimension,'cells':args.cells**args.dimension,'requested_updates':args.iterations,'threads':args.threads,'device':args.device,
            'wall_seconds':time.monotonic()-started,'worker_status':result}
    except (RuntimeError,AssertionError) as error:
        report={'state':'failed','error':str(error),'wall_seconds':time.monotonic()-started,
            'last_worker_status':json.loads((folder/'scaling.status.json').read_text()) if (folder/'scaling.status.json').exists() else None}
        (folder/'report.json').write_text(json.dumps(report,indent=2))
        raise
    (folder/'report.json').write_text(json.dumps(report,indent=2))
    print('Scaling evidence:',folder)


if __name__=='__main__':main()
