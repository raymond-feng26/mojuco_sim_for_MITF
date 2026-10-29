"""Predeclared known-pose XY panel; never tunes the controller."""
import csv, hashlib, json, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'diagnostics/mpc_placement_2026-09-10'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    OUT.mkdir(exist_ok=False)
    sources={name:digest(ROOT/'experiments/mpc_trot'/name) for name in ('run.py','terrain_gait.py')}
    cases=[('nominal',0,0)]+[(f'grid_{x:+d}_{y:+d}',x/100,y/100) for x in (-1,0,1) for y in (-1,0,1) if (x,y)!=(0,0)]+[(f'axis_{x:+d}_{y:+d}',x/100,y/100) for x,y in ((-2,0),(2,0),(0,-2),(0,2))]
    plan=dict(sources=sources,cases=cases,scope='Known actual block center; upright axis-aligned planner. XY only, no perception error or robot-start perturbation. Diagnostic panel, not a statistical robustness certificate.',parameters=dict(height=.15,mass=15,speed=.4,start_at=.5,duration=10,gait_hz=3,duty=.6,solver_iterations=5000),gate='All 13 must pass before platform expansion. No tuning against this panel.',clearance='All feet > measured box rear AABB + 0.10m and loaded >1N once; remain beyond rear for >=2s; each foot previously supported on top. No fall, base collision, solver error.')
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2))
    results=[]
    for name,dx,dy in cases:
        assert all(digest(ROOT/'experiments/mpc_trot'/n)==h for n,h in sources.items())
        cmd=[sys.executable,'-B',str(ROOT/'experiments/mpc_trot/run.py'),'--output',str(OUT/name),'--scene','current','--speed','.4','--duration','10','--start-at','.5','--block-height','.15','--movable','--terrain-aware','--solver-iterations','5000','--block-dx',str(dx),'--block-dy',str(dy)]
        with (OUT/f'{name}.log').open('w') as f:r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if r.returncode or not (OUT/name/'summary.json').exists():raise RuntimeError(f'Launch failed: {name}')
        summary=json.loads((OUT/name/'summary.json').read_text());obstacle=json.loads((OUT/name/'obstacle.json').read_text())
        results.append(dict(case=name,dx=dx,dy=dy,**summary,obstacle=obstacle))
        (OUT/'results.json').write_text(json.dumps(results,indent=2))
        print(name,summary['status'],summary['failure'],summary['time'],obstacle['top_feet'],flush=True)
        if name=='nominal':
            old=list(csv.DictReader((ROOT/'diagnostics/mpc_terrain_2026-09-10/movable15_v4/samples.csv').open()))
            new=list(csv.DictReader((OUT/name/'samples.csv').open()))
            same=len(old)==len(new) and all(all(a[k]==b[k] for k in a) for a,b in zip(old,new))
            (OUT/'nominal_replay.json').write_text(json.dumps(dict(common_original_columns_identical=same,old_rows=len(old),new_rows=len(new)),indent=2))
            if not same:raise RuntimeError('Nominal physical trajectory changed; investigate before panel')

if __name__=='__main__':main()
