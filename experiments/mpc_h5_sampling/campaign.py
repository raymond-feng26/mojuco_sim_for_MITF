"""Predeclared complete-route sampling. Physical failures never retire the batch."""
import argparse,hashlib,json,os,random,subprocess,sys,time
from pathlib import Path
from placement_geometry import platforms_from_scene,intersections
from stage_metrics import assess
ROOT=Path(__file__).resolve().parents[2]
RELEASE=ROOT/'diagnostics/mpc_h5_light_2026-09-11/candidate_release'

def parameters(spec):
    settings=json.loads((RELEASE/'nominal_settings.json').read_text())
    settings.update(output=str(spec['output']),trial_spec=str(spec['spec']))
    args=[]
    for key,value in settings.items():
        if value is None or value is False:continue
        flag='--'+key.replace('_','-')
        if value is True:args.append(flag)
        elif isinstance(value,list):
            for item in value:args.extend([flag,str(item)])
        else:args.extend([flag,str(value)])
    return args

def declare(out,seed):
    rng=random.Random(seed);platforms=platforms_from_scene(ROOT/'diagnostics/mpc_h5_light_2026-09-11/light_side_inset_nominal_v05/scene.xml')
    cases=[];rejected=[]
    starts=[[rng.uniform(-.005,.005),rng.uniform(-.005,.005),rng.uniform(-.25,.25)] for _ in range(100)]
    for i in range(100):
        case_seed=rng.randrange(2**63);draw=random.Random(case_seed)
        placement={};physics={}
        for k in range(1,6):
            physics[str(k)]={'mass':draw.uniform(.5,1.5),'friction':draw.uniform(.5,1.5)}
            for attempt in range(10000):
                delta=[0,draw.uniform(-.05,.05),0] if k==5 else [draw.uniform(-.05,.05),draw.uniform(-.05,.05),draw.uniform(-5,5)]
                hits=intersections(k,delta,platforms)
                if not hits:break
                rejected.append(dict(case=i,placement=k,proposal=delta,hits=hits))
            else:raise RuntimeError('placement sampler exhausted')
            placement[str(k)]=delta
        cases.append(dict(case_id=f'noise_{i:03d}',seed=case_seed,group='noise',start=starts[i],placements=placement,placement_physics=physics))
        if i<20:
            cases.append(dict(case_id=f'reference_{i:03d}',seed=case_seed,group='reference',start=starts[i],placements={},placement_physics={str(k):dict(mass=1.,friction=1.) for k in range(1,6)}))
    files=list((ROOT/'experiments/mpc_h5_sampling').glob('*.py'))+list((ROOT/'experiments/go2_convex_mpc_upstream/src').rglob('*.py'))
    files+=list((ROOT/'experiments/go2_convex_mpc_upstream/models').rglob('*.xml'))+list((ROOT/'experiments/go2_convex_mpc_upstream/models').rglob('*.urdf'))
    files+=[ROOT/'go2_rl_gym/resources/robots/go2'/n for n in ('flat.xml','go2.xml')]+[ROOT/'tmp/audit_full_source_route.py',RELEASE/'nominal_settings.json']
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    manifest=dict(seed=seed,cases=cases,rejected_proposals=rejected,dependencies=hashes,
                  protocol='100 noise +20 reference; per-placement uniform mass/friction [.5,1.5], xy +/-.05m/yaw +/-5deg conditioned on static feasibility; P5 y only; common start +/-5mm/+/-.25deg. Keep every valid failure; no per-case tuning.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest

def check_sources(manifest):
    for path,digest in manifest['dependencies'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=digest:raise RuntimeError('source changed: '+path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=('zero','formal'),required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=911260501);p.add_argument('--zero-gate',type=Path)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if a.mode=='formal':
        assert a.zero_gate is not None,'provide verified interface result'
        zero=json.loads(a.zero_gate.read_text())
        assert zero.get('exact_replay') and zero.get('full_audit_pass'),'zero replay gate'
        manifest=declare(out,a.seed);cases=manifest['cases']
    else:
        manifest=None;cases=[dict(case_id='zero',group='interface',start=[0,0,0],placements={},placement_physics={str(k):dict(mass=1.,friction=1.) for k in range(1,6)})]
    results=[];live=[];pending=iter(cases);exhausted=False
    while not exhausted or live:
        while not exhausted and len(live)<a.workers:
            case=next(pending,None)
            if case is None:exhausted=True;break
            if manifest:check_sources(manifest)
            spec=out/(case['case_id']+'.json');spec.write_text(json.dumps({k:v for k,v in case.items() if k not in ('group','seed')},indent=2))
            run=out/case['case_id'];log=(out/(case['case_id']+'.log')).open('w',encoding='utf-8')
            command=[sys.executable,'-X','faulthandler','-u','-B',str(ROOT/'experiments/mpc_h5_sampling/bootstrap.py'),*parameters(dict(output=run,spec=spec))]
            (out/(case['case_id']+'_command.json')).write_text(json.dumps(command,indent=2))
            # Inherit Windows environment verbatim: explicit os.environ.copy()
            # reproducibly breaks NumPy LAPACK delay loading in this runtime.
            proc=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            live.append((case,proc,log,run,time.time()));print('START',case['case_id'],proc.pid,flush=True)
        for item in live[:]:
            case,proc,log,run,started=item
            if proc.poll() is None:continue
            log.close()
            if manifest:check_sources(manifest)
            result=dict(case_id=case['case_id'],group=case['group'],exit_code=proc.returncode,wall_seconds=time.time()-started)
            if (run/'summary.json').exists() and proc.returncode==0:
                result.update(json.loads((run/'summary.json').read_text()))
                audit=subprocess.run([sys.executable,'-B',str(ROOT/'tmp/audit_full_source_route.py'),str(run)],cwd=ROOT,capture_output=True,text=True)
                if audit.returncode:raise RuntimeError(audit.stderr)
                result['full_audit_pass']=json.loads((run/'full_source_audit.json').read_text())['nominal_full_route_pass']
                result['stages']=assess(run);result['valid_started']=True
            else:
                result.update(status='infrastructure_error',valid_started=False)
                # Preserve errors rather than silently replacing trials.
            if a.mode=='zero':
                result['exact_replay']=(run/'samples.csv').exists() and (run/'samples.csv').read_bytes()==(ROOT/'diagnostics/mpc_h5_light_2026-09-11/light_side_inset_nominal_v05/samples.csv').read_bytes()
                (out/'result.json').write_text(json.dumps(result,indent=2))
            results.append(result);live.remove(item);(out/'results.json').write_text(json.dumps(results,indent=2));print('DONE',json.dumps(result),flush=True)
        (out/'progress.json').write_text(json.dumps(dict(completed=len(results),declared=len(cases),live=[dict(case=x[0]['case_id'],pid=x[1].pid,elapsed=time.time()-x[4]) for x in live],terminal=exhausted and not live),indent=2))
        if live:time.sleep(2)

if __name__=='__main__':main()
