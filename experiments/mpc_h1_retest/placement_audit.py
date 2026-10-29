"""Summarize the frozen placement panel without changing control settings."""
import csv,json
from pathlib import Path
from placement_panel import OUT

results=json.loads((OUT/'results.json').read_text())
audits=[]
for r in results:
    rows=list(csv.DictReader((OUT/r['case']/'samples.csv').open()))
    o=r['obstacle'];last=rows[-1]
    stage='post-clear' if o['first_clear_time'] is not None else 'four feet have touched top' if len(o['top_feet'])==4 else 'partial top support' if o['top_feet'] else 'before top support'
    initial=[1.2+r['dx'],r['dy']]
    shift=max(sum((float(row[f'block_{axis}'])-initial[i])**2 for i,axis in enumerate(('x','y')))**.5 for row in rows)
    audits.append(dict(case=r['case'],dx_cm=100*r['dx'],dy_cm=100*r['dy'],status=r['status'],failure=r['failure'],stage=stage,time=r['time'],top_feet=o['top_feet'],clear_time=o['first_clear_time'],post_clear_seconds=None if o['first_clear_time'] is None else r['time']-o['first_clear_time'],max_block_xy_shift_m=shift,final_foot_rear_margin_m=float(last['foot_rear_margin']),max_roll_pitch_deg=r['max_roll_pitch_deg'],max_base_contact_N=r['max_base_contact_N']))
(OUT/'audit.json').write_text(json.dumps(audits,indent=2))
lines=['# Frozen MPC placement panel','',f'Completed {len(results)} / 13 planned cases; {sum(r["status"]=="pass" for r in results)} passes.','',
'15 cm high, 60 x 60 cm, free/movable 15 kg block. Same controller, robot start, 0.4 m/s command and 10 s duration in every case. Actual block center is available to the foot/body planner. No perception error, yaw perturbation, platform or full H5/H6 is tested. The 13 chosen points are a diagnostic panel, not a continuous tolerance interval or estimated deployment reliability.','',
'`plan.json` was written before the first run and freezes source hashes, cases, settings and acceptance criteria. `nominal_replay.json` checks every original CSV column against the previous movable15_v4 run. Scene offsets and telemetry are new; terrain_gait.py is unchanged. Clearance now follows the measured box rear AABB + 10 cm rather than nominal world x=1.6. After clearance, all feet must remain beyond the box rear and the simulation must continue at least 2 s.','',
'| Case | dx / dy (cm) | Result | First failure / final stage | Time (s) | Top feet | Clear time (s) |',
'|---|---|---|---|---|---|---|']
for r in audits:
    lines.append(f'| {r["case"]} | {r["dx_cm"]:+g} / {r["dy_cm"]:+g} | {r["status"]} | {r["failure"] or "none"}; {r["stage"]} | {r["time"]:.3f} | {",".join(r["top_feet"])} | {r["clear_time"]} |')
lines+=['','No cases are removed or used to retune this candidate. Any failure keeps block-to-platform expansion closed. Failure categories report the first observed stopping condition, not a proven underlying mechanism.','', 'Raw settings, generated scene, source snapshots, 200 Hz samples, 1000 Hz safety checks and first top-support events are retained per case. Maximum movable-block XY motion is in audit.json. Historical data are unchanged.']
(OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(audits,indent=2))
