import csv,json
import imageio.v2 as imageio
import numpy as np
from landing_final import BASE,ROOT

def rows(p):return list(csv.DictReader((p/'samples.csv').open()))
assert rows(BASE/'mask_dy1')==rows(BASE/'mask_dy1_video')
reader=imageio.get_reader(BASE/'mask_dy1_video/video.mp4');frames=[];count=0
for i,frame in enumerate(reader):
    count+=1
    if i in (123,138,150,180):frames.append(frame)
reader.close();assert len(frames)==4
imageio.imwrite(BASE/'mask_dy1_video/contact_sheet.png',np.concatenate([np.concatenate(frames[:2],axis=1),np.concatenate(frames[2:],axis=1)],axis=0))
(BASE/'video_audit.json').write_text(json.dumps(dict(csv_identical=True,decoded_frames=count,frame_indices=[123,138,150,180],scope='development replay only, excluded from validation counts'),indent=2))
print('CSV identical; decoded',count,'frames')
failure=BASE/'mask_failure_video'
if failure.exists():
    assert rows(BASE/'fresh_pairs/case_06_mask')==rows(failure)
    reader=imageio.get_reader(failure/'video.mp4');count=0;early=None;last=None
    for i,frame in enumerate(reader):
        count+=1;last=frame
        if i==120:early=frame
    reader.close();assert early is not None
    imageio.imwrite(failure/'contact_sheet.png',np.concatenate([early,last],axis=1))
    (BASE/'failure_video_audit.json').write_text(json.dumps(dict(csv_identical=True,decoded_frames=count,scope='failed validation replay, excluded from trial counts'),indent=2))
    print('Failure CSV identical; decoded',count,'frames')
