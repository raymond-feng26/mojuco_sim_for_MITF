"""Frozen paired fresh-position validation; no parameter search."""
import csv,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'diagnostics/mpc_descent_2026-09-10/fresh_pairs'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    OUT.mkdir(parents=True,exist_ok=False)
    sources={n:digest(ROOT/'experiments/mpc_trot'/n) for n in ('run.py','terrain_gait.py','terrain_descent.py')}
    cases=[(0,y) for y in (-.015,-.005,.005,.015)]+[(x,y) for x in (-.005,.005) for y in (-.015,.015)]
    (OUT/'plan.json').write_text(json.dumps(dict(sources=sources,cases=cases,arms=['baseline','support'],scope='Fresh prescribed XY points paired on old/new controller; known actual block pose. Original crossing criteria unchanged; report lateral drift separately. Not a confidence interval or full-route validation.',tuning='No edits during or after panel based on its outcomes.'),indent=2))
    results=[]
    for i,(dx,dy) in enumerate(cases):
        for arm in ('baseline','support'):
            assert all(digest(ROOT/'experiments/mpc_trot'/n)==h for n,h in sources.items())
            name=f'case_{i:02d}_{arm}';folder=OUT/name
            cmd=[sys.executable,'-B',str(ROOT/'experiments/mpc_trot/run.py'),'--output',str(folder),'--scene','current','--speed','.4','--duration','10','--start-at','.5','--block-height','.15','--movable','--terrain-aware','--solver-iterations','5000','--block-dx',str(dx),'--block-dy',str(dy)]
            if arm=='support':cmd+=['--descent-fix']
            with (OUT/f'{name}.log').open('w') as f:r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            if r.returncode or not (folder/'summary.json').exists():raise RuntimeError(name)
            s=json.loads((folder/'summary.json').read_text());o=json.loads((folder/'obstacle.json').read_text())
            rows=list(csv.DictReader((folder/'samples.csv').open()))
            record=dict(case=i,arm=arm,dx=dx,dy=dy,summary=s,obstacle=o,max_abs_y=max(abs(float(row['y'])) for row in rows))
            results.append(record);(OUT/'results.json').write_text(json.dumps(results,indent=2))
            print(name,s['status'],s['failure'],'final_y',round(s['position'][1],3),flush=True)
if __name__=='__main__':main()
