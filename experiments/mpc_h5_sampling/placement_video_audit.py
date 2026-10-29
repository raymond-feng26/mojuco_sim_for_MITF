import csv,json
import imageio.v2 as imageio
import numpy as np
from placement_panel import OUT

a=OUT/'grid_+0_+1';b=OUT/'replay_grid_0_p1'
rows_a=list(csv.DictReader((a/'samples.csv').open()))
rows_b=list(csv.DictReader((b/'samples.csv').open()))
assert rows_a==rows_b,'Video replay differs'
reader=imageio.get_reader(b/'video.mp4');selected=[];count=0
for i,frame in enumerate(reader):
    count+=1
    if i in (96,120,138,149):
        selected.append(frame)
        imageio.imwrite(b/f'frame_{i:03d}.png',frame)
reader.close()
assert len(selected)==4
imageio.imwrite(b/'contact_sheet.png',np.concatenate([np.concatenate(selected[:2],axis=1),np.concatenate(selected[2:],axis=1)],axis=0))
result=dict(csv_identical=True,decoded_frames=count,selected_frame_indices=[96,120,138,149],fps=30,scope='Replay only; excluded from 13-case panel count')
(b/'video_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
