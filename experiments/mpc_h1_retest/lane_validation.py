"""Predeclared fresh pairs: contact descent vs delayed lane recovery."""
import csv,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'diagnostics/mpc_lane_2026-09-10/fresh_pairs'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(folder):
    rows=list(csv.DictReader((folder/'samples.csv').open()))
    s=json.loads((folder/'summary.json').read_text());o=json.loads((folder/'obstacle.json').read_text())
    end=rows[-1];clear=o['first_clear_time']
    descent=[r for r in rows if float(r['time'])>=3.5 and (clear is None or float(r['time'])<=clear+.5)]
    return dict(summary=s,obstacle=o,max_abs_y=max(abs(float(r['y'])) for r in rows),final_yaw_deg=float(end['yaw'])*180/3.141592653589793,
        peak_descent_contact_slip=max(float(r[k+'_slip']) for r in descent for k in ('FL','FR','RL','RR')),
        recovery_endpoint_pass=s['status']=='pass' and abs(s['position'][1])<=.1 and abs(float(end['yaw']))<=5*3.141592653589793/180)
def main():
    OUT.mkdir(parents=True,exist_ok=False)
    sources={n:sha(ROOT/'experiments/mpc_trot'/n) for n in ('run.py','terrain_gait.py','terrain_descent.py','lane_recovery.py')}
    cases=[(0,y) for y in (-.0175,-.0075,.0075,.0175)]+[(x,y) for x in (-.0075,.0075) for y in (-.0125,.0125)]
    (OUT/'plan.json').write_text(json.dumps(dict(sources=sources,cases=cases,arms=['contact','lane'],scope='Known-pose isolated block, eight fresh paired XY points. Same crossing criteria; endpoint recovery separately requires |y|<=10cm and |yaw|<=5deg at10s. Maximum excursion and landing slip reported, not hidden by endpoint recovery. No tuning on panel; no landing-brake.'),indent=2))
    results=[]
    for i,(dx,dy) in enumerate(cases):
        for arm in ('contact','lane'):
            assert all(sha(ROOT/'experiments/mpc_trot'/n)==h for n,h in sources.items())
            name=f'case_{i:02d}_{arm}';folder=OUT/name
            cmd=[sys.executable,'-B',str(ROOT/'experiments/mpc_trot/run.py'),'--output',str(folder),'--scene','current','--speed','.4','--duration','10','--start-at','.5','--block-height','.15','--movable','--terrain-aware','--descent-fix','--solver-iterations','5000','--block-dx',str(dx),'--block-dy',str(dy)]
            if arm=='lane':cmd+=['--lane-recovery']
            with (OUT/f'{name}.log').open('w') as f:r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            if r.returncode or not (folder/'summary.json').exists():raise RuntimeError(name)
            record=dict(case=i,arm=arm,dx=dx,dy=dy,**metrics(folder))
            results.append(record);(OUT/'results.json').write_text(json.dumps(results,indent=2))
            print(name,record['summary']['status'],'end_y',round(record['summary']['position'][1],3),'yaw',round(record['final_yaw_deg'],2),'endpoint',record['recovery_endpoint_pass'],flush=True)
if __name__=='__main__':main()
