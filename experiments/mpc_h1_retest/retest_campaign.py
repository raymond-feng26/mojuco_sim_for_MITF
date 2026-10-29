"""Bounded H1 predeclared matched-parameter replay; inherited native environment."""
import argparse,csv,json,subprocess,sys,time,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
BASE=R/'diagnostics/mpc_h5_light_2026-09-11/candidate_release/nominal_settings.json'
def cases():
    rows=[]
    for f in sorted((R/'diagnostics/h1_v2/bridge_campaign_2026-08-04').glob('u15_p30__*.csv')):
        for r in csv.DictReader(f.open()):rows.append(dict(case_id=f.stem+'_'+r['trial_index'].zfill(3),group='legacy',old=r,source=str(f.relative_to(R))))
    assert len(rows)==840
    panel=json.loads((R/'diagnostics/mpc_h5_formal_2026-09-11/panel_001/manifest.json').read_text())
    rows += [dict(case_id='aligned_'+r['case_id'],group=r['group'],trial={k:v for k,v in r.items() if k in ('case_id','start','placements','placement_physics')}) for r in panel['cases']]
    return rows
def command(case,out,spec):
    s=json.loads(BASE.read_text());s.update(output=str(out),h1_case=str(spec),duration=30,video=case.get('video',False))
    if case['group']=='legacy':
        r=case['old'];s.update(source_prefix=False,trial_spec=None,block_mass=float(r['block_mass']),block_friction=float(r['block_friction']),arena_friction=float(r['friction']),friction_scope='global',duration=16.25)
    else:
        trial=spec.with_suffix('.trial.json');trial.write_text(json.dumps(case['trial'],indent=2));s['trial_spec']=str(trial)
    cmd=[sys.executable,'-B',str(HERE/'bootstrap.py')]
    for k,v in s.items():
        if v is None or v is False:continue
        flag='--'+k.replace('_','-')
        if v is True:cmd.append(flag)
        elif isinstance(v,list):
            for x in v:cmd.extend([flag,str(x)])
        else:cmd.extend([flag,str(v)])
    return cmd
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=4);p.add_argument('--gate',type=Path);a=p.parse_args()
    rows=cases()
    if a.smoke:
        families=['joint_mild','friction_020','side_40cm','small_light_side_40cm_mass_0p5kg','placement_10cm','block_yaw_20deg']
        rows=[next(r for r in rows if r['case_id'].startswith('u15_p30__'+name+'_')) for name in families]+[rows[840],rows[841]]
    else:
        assert a.gate and json.loads(a.gate.read_text())['approved_for_sampling'],'engineering gate required'
    a.output.mkdir(parents=True,exist_ok=False)
    deps=list(HERE.glob('*.py'))+list((R/'experiments/go2_convex_mpc_upstream/src').rglob('*.py'))+list((R/'experiments/go2_convex_mpc_upstream/models').rglob('*.xml'))+list((R/'experiments/go2_convex_mpc_upstream/models').rglob('*.urdf'))+[BASE,R/'go2_rl_gym/resources/robots/go2/flat.xml',R/'go2_rl_gym/resources/robots/go2/go2.xml']
    deps+=list((R/'diagnostics/h1_v2/bridge_campaign_2026-08-04').glob('u15_p30__*.csv'))
    hashes={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in deps}
    (a.output/'manifest.json').write_text(json.dumps(dict(cases=rows,dependencies=hashes,engineering=a.smoke,notes='Legacy: sampled inputs matched, current MPC speed .4 vs old .9; MPC initialization/safety retained. Aligned: identical H5 P1 prefix, reused parameter set, not independent evidence.'),indent=2))
    pending=iter(rows);live=[];results=[];exhausted=False
    while live or not exhausted:
        while len(live)<a.workers and not exhausted:
            case=next(pending,None)
            if case is None:exhausted=True;break
            for f,h in hashes.items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
            spec=a.output/(case['case_id']+'.json');spec.write_text(json.dumps(case,indent=2));out=a.output/case['case_id'];cmd=command(case,out,spec)
            (a.output/(case['case_id']+'_command.json')).write_text(json.dumps(cmd));log=(a.output/(case['case_id']+'.log')).open('w',encoding='utf-8')
            proc=subprocess.Popen(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT);live.append((case,out,proc,log,time.time()));print('START',case['case_id'],flush=True)
        for item in live[:]:
            c,out,proc,log,start=item
            if proc.poll() is None:
                if time.time()-start>600:proc.kill();proc.wait()
                else:continue
            for f,h in hashes.items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
            log.close();r=dict(case_id=c['case_id'],group=c['group'],exit_code=proc.returncode,wall_seconds=time.time()-start)
            if proc.returncode==0 and (out/'h1_result.json').exists():r.update(json.loads((out/'h1_result.json').read_text()));r['valid_started']=True
            else:r.update(status='infrastructure_error',valid_started=False)
            results.append(r);live.remove(item);(a.output/'results.json').write_text(json.dumps(results,indent=2));print('DONE',r['case_id'],r['status'],flush=True)
        (a.output/'progress.json').write_text(json.dumps(dict(completed=len(results),declared=len(rows),live=[dict(case=i[0]['case_id'],pid=i[2].pid,elapsed=time.time()-i[4]) for i in live],terminal=exhausted and not live)))
        if live:time.sleep(2)
    from summarize_retest import summarize
    summarize(a.output)
if __name__=='__main__':main()
