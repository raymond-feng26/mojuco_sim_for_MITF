import csv,json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'diagnostics/mpc_descent_2026-09-10'
def readrows(folder):return list(csv.DictReader((folder/'samples.csv').open()))
old=readrows(ROOT/'diagnostics/mpc_placement_2026-09-10/grid_+0_+1')
endpoint=readrows(OUT/'endpoint_dy1')
new=readrows(OUT/'support_dy1')
video=readrows(OUT/'support_dy1_video')
assert old==endpoint
assert new==video
first=next((float(b['time']) for a,b in zip(old,new) if a!=b),None)
refs=json.loads((OUT/'support_dy1/reference_log.json').read_text())
start=next(r for r in refs if r['descending'])
reader=imageio.get_reader(OUT/'support_dy1_video/video.mp4');frames=[];count=0
for i,frame in enumerate(reader):
    count+=1
    if i in (120,138,150,299):frames.append(frame)
reader.close()
assert len(frames)==4
imageio.imwrite(OUT/'support_dy1_video/contact_sheet.png',np.concatenate([np.concatenate(frames[:2],axis=1),np.concatenate(frames[2:],axis=1)],axis=0))
audit=dict(endpoint_only_equals_old=True,new_video_equals_headless=True,first_changed_sample_time=first,first_contact_descent_reference=start,video_frames=count,video_frame_indices=[120,138,150,299])
(OUT/'development_audit.json').write_text(json.dumps(audit,indent=2))
results=json.loads((OUT/'fresh_pairs/results.json').read_text())
lines=['# Contact-informed MPC descent development','',
'Original controller and prior 11/13 panel are retained. Optional `--descent-fix` selects terrain_descent.py; default launchers are unchanged. No learned policy, root force or live state reset. Same 3Hz/.6 diagonal trot, .4m/s command, solver and torque limits.','',
'Change: remember the last observed upward-facing support surface height of each foot (>5N normal force), retaining it through swing. After a front foot has landed beyond the rear of the block, transition COM height toward .27m plus the mean of these four heights (max .25m/s). Pitch follows front/rear surface difference over .4m span, capped .3rad and slewed at1rad/s. This uses measured simulation contacts and known geometry. It does not alter gait timing or add an actual-contact-constrained MPC force allocation.','',
'An endpoint-consistency guard was checked first: dy+1cm trajectory remained exactly identical to the old failure, so that guard did not fix this case. Contact-informed height and pitch are a combined intervention, not separate causal ablations.','',
'Development: nominal, old dy+1cm failure, old dy+2cm failure all pass10s with the contact-informed candidate. dy+1cm maximum roll23.012deg, dy+2cm22.322deg vs old >40deg. However their final y is -.985m and -.910m: physical crossing improves but route following is inadequate. Nominal final y+.308m. Crossing scoring never required a lane; report drift separately.','',
f'First changed robot sample vs baseline: {first}s. First contact-driven descent update: {start["time"]}s. New video fully decoded ({count}frames), selected descent/exit/end frames inspected separately; full CSV equals the headless development run. Video is a replay, not another validation trial.','',
'## Fresh paired validation','',
'Eight new prescribed XY positions, old/new paired, plan and source hashes frozen before execution. No tuning on these results. This is a small diagnostic panel, not a continuous reliability guarantee.','',
'| dx / dy (cm) | old | new | old / new final y (m) |','|---|---|---|---|']
for i in range(8):
    pair=[r for r in results if r['case']==i]
    if len(pair)!=2:continue
    a,b=pair
    lines.append(f'| {100*a["dx"]:+g} / {100*a["dy"]:+g} | {a["summary"]["status"]} | {b["summary"]["status"]} | {a["summary"]["position"][1]:+.3f} / {b["summary"]["position"][1]:+.3f} |')
for arm in ('baseline','support'):
    subset=[r for r in results if r['arm']==arm]
    lines+=['',f'{arm}: {sum(r["summary"]["status"]=="pass" for r in subset)}/{len(subset)} completed runs pass.']
lines+=['','No platform/H5/H6 claim. Do not replace route controller until lateral/heading recovery and new-condition validation are satisfactory. Development cases are not counted as fresh validation. Full source snapshots, settings, generated scenes, foot plans, reference logs and samples are retained.']
(OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(audit,indent=2))
