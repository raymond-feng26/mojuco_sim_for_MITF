"""Audit a completed source-prefix run without altering any controller snapshot."""
import csv,json,sys
from pathlib import Path
p=Path(sys.argv[1]);s=json.loads((p/'summary.json').read_text());f=json.loads((p/'full_route.json').read_text());t=json.loads((p/'turn.json').read_text())
events=t['events'];names={e['event'] for e in events};rows=list(csv.DictReader((p/'samples.csv').open()));end=float(rows[-1]['time']);tail=[r for r in rows if float(r['time'])>=end-2]
legs=('FL','FR','RL','RR');init=json.loads((p/'initialization.json').read_text())
trial=json.loads((p/'trial_spec.json').read_text()) if (p/'trial_spec.json').exists() else {}
expected_start=[a+b for a,b in zip([-1.2,.9],trial.get('start',[0.,0.,0.])[:2])]
checks=dict(runner_pass=s['status']=='pass',source_start=init['qpos'][:2]==[-1.2,.9],source_workflow=all(n in names for n in ('source_approach_complete','source_transport_complete','P1_align_complete')),P1_actual_place=any(e['event']=='place' and e.get('index')==1 and e['time']>0 for e in events),five_placements=[e['index'] for e in f['placements']]==[1,2,3,4,5],all_placement_support=all(set(f['seen'][str(i)])==set(legs) for i in range(1,6)),carry_empty=f['carried'] is None,first_descent='descend_complete' in names,high_descent='plane5_return_complete' in names,final_complete='P5_climb_plane4_complete' in names,no_base_contact=s['max_base_contact_N']==0,final_inside=all(3.15<float(r[k+'_x'])<3.95 and -2.55<float(r[k+'_y'])<-1.85 for r in tail for k in legs),final_each_foot_loaded=all(any(float(r[k+'_load'])>5 and abs(float(r[k+'_z'])-.772)<.01 for r in tail) for k in legs))
out=dict(checks=checks,nominal_full_route_pass=all(checks.values()),duration=s['time'],remaining=['Independent frozen perturbation validation','Physical carrying not modeled: original abstract transport contract'])
checks['source_start']=init['qpos'][:2]==expected_start
out['nominal_full_route_pass']=all(checks.values())
(p/'full_source_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
