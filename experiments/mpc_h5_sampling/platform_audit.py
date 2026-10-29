import csv,json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'diagnostics/mpc_platform_2026-09-10'
names=['interface15kg','interface15kg_verified','route5kg_friction3','route5kg_arena3','mass5kg_mpc_contact']
result=[]
for name in names:
    folder=BASE/name
    if not (folder/'summary.json').exists():continue
    s=json.loads((folder/'summary.json').read_text());o=json.loads((folder/'obstacle.json').read_text());p=json.loads((folder/'platform.json').read_text())
    rows=list(csv.DictReader((folder/'samples.csv').open()))
    # Inspect penetration while feet are loaded and horizontally on platform.
    loaded_z=[float(r[k+'_z']) for r in rows for k in ('FL','FR','RL','RR') if 2.<float(r['x'])<3.5 and float(r[k+'_load'])>5 and 1.6<float(r[k+'_x'])<3.9 and -2.55<float(r[k+'_y'])<.45]
    item=dict(case=name,summary=s,obstacle=o,platform=p,max_abs_y=max(abs(float(r['y'])) for r in rows),minimum_loaded_foot_center_above_platform=min(loaded_z,default=.3)-.3)
    if (folder/'video.mp4').exists():
        reader=imageio.get_reader(folder/'video.mp4');count=0;selected=[]
        for i,frame in enumerate(reader):
            count+=1
            if i in (105,135,165):selected.append(frame)
            last=frame
        reader.close();selected.append(last)
        imageio.imwrite(folder/'contact_sheet.png',np.concatenate([np.concatenate(selected[:2],axis=1),np.concatenate(selected[2:],axis=1)],axis=0))
        item['decoded_frames']=count
    result.append(item)
(BASE/'audit.json').write_text(json.dumps(result,indent=2))
for r in result:print(r['case'],r['summary']['status'],r['summary']['time'],'min loaded foot-center relative top',r['minimum_loaded_foot_center_above_platform'])
