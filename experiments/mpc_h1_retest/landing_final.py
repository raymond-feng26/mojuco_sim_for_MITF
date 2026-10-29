"""Bounded final landing development and frozen paired validation."""
import argparse,csv,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'diagnostics/mpc_landing_final_2026-09-10'
def metrics(folder):
    rows=list(csv.DictReader((folder/'samples.csv').open()))
    s=json.loads((folder/'summary.json').read_text());o=json.loads((folder/'obstacle.json').read_text())
    # Fixed time window avoids rewarding a changed clearance timestamp.
    window=[r for r in rows if 3.5<=float(r['time'])<=6.]
    slips=[float(r[k+'_slip']) for r in window for k in ('FL','FR','RL','RR')]
    return dict(summary=s,obstacle=o,max_abs_y=max(abs(float(r['y'])) for r in rows),final_yaw_deg=float(rows[-1]['yaw'])*180/3.141592653589793,peak_slip=max(slips,default=0.),slip_sum_proxy=sum(slips)*.005,window_complete=s['time']>=6.)
def run(name,mode,dx,dy,out=BASE,video=False):
    folder=out/name
    cmd=[sys.executable,'-B',str(ROOT/'experiments/mpc_trot/run.py'),'--output',str(folder),'--scene','current','--speed','.4','--duration','10','--start-at','.5','--block-height','.15','--movable','--terrain-aware','--descent-fix','--lane-recovery','--solver-iterations','5000','--block-dx',str(dx),'--block-dy',str(dy),'--landing-contact',mode]
    if video:cmd+=['--video']
    with (out/f'{name}.log').open('w') as f:r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode or not (folder/'summary.json').exists():raise RuntimeError(name)
    result=dict(case=name,mode=mode,dx=dx,dy=dy,**metrics(folder))
    print(name,result['summary']['status'],'roll/pitch',result['summary']['max_roll_pitch_deg'],'slip',round(result['slip_sum_proxy'],3),flush=True)
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','validation']);p.add_argument('--candidate',choices=['hold','mask']);a=p.parse_args()
    if a.stage=='development':
        results=[]
        for mode in ('hold','mask'):
            for label,dx,dy in [('nominal',0,0),('worst',.005,.015)]:
                results.append(run(f'{mode}_{label}',mode,dx,dy))
                (BASE/'development_extra.json').write_text(json.dumps(results,indent=2))
    else:
        assert a.candidate
        out=BASE/'fresh_pairs';out.mkdir(exist_ok=False)
        cases=[(0,y) for y in (-.01875,-.00625,.00625,.01875)]+[(x,y) for x in (-.00625,.00625) for y in (-.01375,.01375)]
        names=['run.py','terrain_gait.py','terrain_descent.py','lane_recovery.py','landing_contact.py']
        sources={n:hashlib.sha256((ROOT/'experiments/mpc_trot'/n).read_bytes()).hexdigest() for n in names}
        plan=dict(candidate=a.candidate,cases=cases,sources=sources,criteria='Same obstacle crossing; endpoint |y|<=10cm and |yaw|<=5deg at10s. Slip peak and summed200Hz tangential-contact-speed integral over fixed3.5-6s, all feet; a proxy not exact slip path. Report max body angles and max lateral excursion. No tuning. No finite panel establishes a continuous tolerance.',selection='Candidate selected from bounded development only. Baseline is contact-informed descent plus delayed lane recovery, landing-contact off.')
        (out/'plan.json').write_text(json.dumps(plan,indent=2));results=[]
        for i,(dx,dy) in enumerate(cases):
            for mode in ('off',a.candidate):
                assert all(hashlib.sha256((ROOT/'experiments/mpc_trot'/n).read_bytes()).hexdigest()==h for n,h in sources.items())
                results.append(run(f'case_{i:02d}_{mode}',mode,dx,dy,out))
                (out/'results.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
