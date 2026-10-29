import csv,json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'diagnostics/mpc_platform_turn_2026-09-10'
def rows(folder):return list(csv.DictReader((folder/'samples.csv').open()))
original=rows(ROOT/'diagnostics/mpc_platform_2026-09-10/mass5kg_mpc_contact')
nominal=rows(BASE/'nominal_v1')
unchanged=all(all(a[k]==b[k] for k in a) for a,b in zip(original,nominal)) and len(nominal)>=len(original)
assert unchanged
results=[]
for name in ('nominal_v1','offset_minus5mm','offset_plus5mm'):
    folder=BASE/name
    if not (folder/'summary.json').exists():continue
    rr=rows(folder);s=json.loads((folder/'summary.json').read_text());t=json.loads((folder/'turn.json').read_text())
    active=[r for r in rr if r['turn_phase']!='ascent']
    settings=json.loads((folder/'settings.json').read_text())
    settled=min(rr,key=lambda r:abs(float(r['time'])-1.))
    result=dict(case=name,summary=s,events=t['events'],turn_complete=t['done'],final_yaw_deg=float(rr[-1]['yaw'])*180/np.pi,
        min_foot_center_edge_margin_m=min((float(r['platform_edge_margin']) for r in active),default=None),
        active_max_roll_pitch_deg=[max((abs(float(r[k]))*180/np.pi for r in active),default=0) for k in ('roll','pitch')])
    result.update(initial_seam_overlap_m=max(0.,settings.get('block_dx',0.)),block_center_at_1s=[float(settled['block_x']),float(settled['block_y'])])
    if (folder/'video.mp4').exists():
        reader=imageio.get_reader(folder/'video.mp4');count=0;frames=[]
        for i,frame in enumerate(reader):
            count+=1
            if i in (240,300,360):frames.append(frame)
            last=frame
        reader.close();frames.append(last)
        imageio.imwrite(folder/'contact_sheet.png',np.concatenate([np.concatenate(frames[:2],axis=1),np.concatenate(frames[2:],axis=1)],axis=0))
        result['decoded_frames']=count
    results.append(result)
(BASE/'audit.json').write_text(json.dumps(dict(ascent_original_columns_identical=unchanged,results=results),indent=2))
print(json.dumps(dict(ascent_original_columns_identical=unchanged,results=results),indent=2))
