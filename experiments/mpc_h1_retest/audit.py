import argparse,csv,json
from pathlib import Path
import numpy as np
import imageio.v2 as imageio

p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args()
rows=list(csv.DictReader((a.folder/'samples.csv').open()))
steady=[r for r in rows if float(r['time'])>=1.]
pairs={}
for pair in (('FL','RR'),('FR','RL')):
    pairs['+'.join(pair)]=sum(all(float(r[k+'_z'])>.04 and float(r[k+'_load'])<1. for k in pair) for r in steady)
result=dict(mean_vx_after_1s=float(np.mean([float(r['vx']) for r in steady])),actual_diagonal_airborne_samples=pairs,sample_rate_hz=200)
if (a.folder/'video.mp4').exists():
    reader=imageio.get_reader(a.folder/'video.mp4');count=0
    for i,frame in enumerate(reader):
        if i in (30,33,36):imageio.imwrite(a.folder/f'frame_{i}.png',frame)
        last=frame;count+=1
    reader.close();imageio.imwrite(a.folder/'frame_end.png',last);result['decoded_frames']=count
(a.folder/'audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
