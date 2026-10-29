import csv,json
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from lane_validation import ROOT,OUT,metrics
BASE=OUT.parent
def rows(p):return list(csv.DictReader((p/'samples.csv').open()))
old=rows(ROOT/'diagnostics/mpc_descent_2026-09-10/support_dy1')
control=rows(BASE/'dev_control');new=rows(BASE/'dev_delayed');video=rows(BASE/'dev_delayed_video')
assert len(old)==len(control) and all(all(a[k]==b[k] for k in a) for a,b in zip(old,control))
assert new==video
first=next(float(b['time']) for a,b in zip(control,new) if a!=b)
clear=json.loads((BASE/'dev_control/obstacle.json').read_text())['first_clear_time']
assert all(a==b for a,b in zip(control,new) if float(a['time'])<clear+.5)
reader=imageio.get_reader(BASE/'dev_delayed_video/video.mp4');frames=[];count=0
for i,frame in enumerate(reader):
    count+=1
    if i in (144,165,210,299):frames.append(frame)
reader.close();assert len(frames)==4
imageio.imwrite(BASE/'dev_delayed_video/contact_sheet.png',np.concatenate([np.concatenate(frames[:2],axis=1),np.concatenate(frames[2:],axis=1)],axis=0))
audit=dict(original_columns_identical_after_telemetry=True,new_video_csv_identical=True,pre_recovery_all_columns_identical=True,first_changed_sample_time=first,recovery_not_before=clear+.5,decoded_frames=count,frames=[144,165,210,299])
(BASE/'replay_audit.json').write_text(json.dumps(audit,indent=2))
results=json.loads((OUT/'results.json').read_text())
lines=['# Delayed lane recovery after MPC descent','',
'The original contact-informed descent remains unchanged. Optional --lane-recovery activates 0.5s after first four-foot loaded clearance beyond the measured rear +10cm. This is a clearance/time gate, not a proof the robot has fully settled. A0.5s blend requests world +X forward velocity, bounded lateral correction toward world y=0, and bounded yaw-rate toward yaw=0. Lateral request <=.15m/s, slew.3m/s²; yaw rate <=.6rad/s, slew.8rad/s². Gains and limits are in lane_recovery.py. No turns are commanded on the block. No root force/state reset/training.','',
'The old code uses current yaw as the continuing yaw reference and body-forward velocity, so a disturbed heading persists. In the dy+1cm development replay, right-rear loaded contact has a sampled tangential relative speed peak2.818m/s at4.811s with101.7N normal load; yaw is about -27deg by5s and remains near that afterwards. Contact speed is measured at the contact point with both body Jacobians, projected tangentially; 200Hz samples can miss peak transients. This identifies slip concurrent with turning, not a unique causal mechanism.','',
'## Development outcomes','',
'- Early correction during descent failed at5.133s (roll>40deg). Rejected.','- Delayed correction dy+1cm passes10s, final y=-.0224m vs-.9846m, same maximum roll23.012deg.','- Nominal delayed correction passes, final y=.0043m. Prior largest-drift case passes, final y=-.0984m vs-1.215m.','- Separate .3m/s descent braking probe fails at4.630s (roll>40deg). Rejected; --landing-brake is diagnostic only and absent from candidate/validation.','',
'Delayed correction does NOT reduce the original landing slip: every logged column before activation is identical. It repairs subsequent heading/lateral drift. Endpoint return does not erase the earlier excursion or validate a narrow route.','',
'## Fresh paired panel','',
'Eight unseen XY points, source hashes/endpoint criteria frozen in fresh_pairs/plan.json before execution. No tuning on outcomes. Same15cm movable15kg block, known actual center,3Hz/.6 trot,.4m/s nominal request,10s. Crossing status is unchanged; endpoint recovery additionally requires |y|<=.1m and |yaw|<=5deg at10s.','',
'| XY cm | crossing old/new | endpoint old/new | final y old/new m | max absolute y old/new m | final yaw old/new deg |',
'|---|---|---|---|---|---|']
for i in range(8):
    pair=[r for r in results if r['case']==i]
    if len(pair)!=2:continue
    a,b=pair
    lines.append(f'| {100*a["dx"]:+g},{100*a["dy"]:+g} | {a["summary"]["status"]}/{b["summary"]["status"]} | {a["recovery_endpoint_pass"]}/{b["recovery_endpoint_pass"]} | {a["summary"]["position"][1]:+.3f}/{b["summary"]["position"][1]:+.3f} | {a["max_abs_y"]:.3f}/{b["max_abs_y"]:.3f} | {a["final_yaw_deg"]:+.2f}/{b["final_yaw_deg"]:+.2f} |')
for arm in ('contact','lane'):
    rr=[r for r in results if r['arm']==arm]
    lines+=['',f'{arm}: crossing {sum(r["summary"]["status"]=="pass" for r in rr)}/{len(rr)}; endpoint recovery {sum(r["recovery_endpoint_pass"] for r in rr)}/{len(rr)}.']
lines+=['',f'Video: dev_delayed_video/video.mp4, {count} fully decoded frames; all CSV fields identical to headless candidate. Selected slip/recovery/end frames inspected. Replay is excluded from trial counts. First changed sample {first:.3f}s, gate {clear+.5:.3f}s.',
'','No full H5/H6, block-platform transition, perception noise or continuous placement tolerance claim. Default viewer remains original; optional lane profile is for this straight isolated-block scene only. Do not deploy as a general route controller.']
(BASE/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(audit,indent=2))
