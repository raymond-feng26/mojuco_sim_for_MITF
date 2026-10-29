"""Chronological measured platform-support milestones, independent of placement count."""
import csv,json
from pathlib import Path

LEGS=('FL','FR','RL','RR')
# Receiving platform bounds with 5 cm horizontal margin; physical top height.
RECEIVERS={1:(1.55,3.95,-2.55,.45,.3),2:(-1.35,.55,-3.05,-.35,.3),
           3:(-.95,.55,-3.05,-1.45,.6),4:(1.55,3.95,-2.55,.45,.3)}

def assess(path):
    path=Path(path);full=json.loads((path/'full_route.json').read_text())
    summary=json.loads((path/'summary.json').read_text())
    contact=full['contact_log'];pointer=0
    times=[0.];stage=1;since=None;last={k:-1e9 for k in LEGS}
    placements={e['index']:e['time'] for e in full['placements']}
    with (path/'samples.csv').open() as f:
        for r in csv.DictReader(f):
            if stage>4:break
            t=float(r['time'])
            while pointer+1<len(contact) and contact[pointer+1]['time']<=t:pointer+=1
            x0,x1,y0,y1,top=RECEIVERS[stage]
            if t<placements.get(stage,float('inf')):continue
            inside={k:x0<float(r[k+'_x'])<x1 and y0<float(r[k+'_y'])<y1 for k in LEGS}
            for k in LEGS:
                if inside[k] and float(r[k+'_load'])>5 and abs(float(r[k+'_z'])-(top+.022))<.01:last[k]=t
            seen=contact[pointer]['placements'].get(str(stage),[])
            ready=len(seen)==4 and all(inside.values()) and all(t-last[k]<=.4 for k in LEGS)
            if ready:
                if since is None:since=t
                if t-since>=.2-1e-8:
                    times.append(t);stage+=1;since=None;last={k:-1e9 for k in LEGS}
            else:since=None
    audit=json.loads((path/'full_source_audit.json').read_text())
    if stage==5 and audit['nominal_full_route_pass']:times.append(summary['time'])
    result=dict(completed=len(times)-1,milestone_times=times,survival=[int(k<len(times)) for k in range(6)],
                failure_before_stage=None if len(times)==6 else len(times),terminal_status=summary['status'],failure=summary['failure'],
                rule='P1-P4 all four feet crossed block and within receiving-platform 5cm margins, each measured >5N at top within preceding .4s, conditions persist .2s. P5 original full-route final continuation audit. Transit failures assigned to next incomplete stage.')
    (path/'stage_metrics.json').write_text(json.dumps(result,indent=2));return result

if __name__=='__main__':
    import sys
    for value in sys.argv[1:]:print(value,assess(value))
