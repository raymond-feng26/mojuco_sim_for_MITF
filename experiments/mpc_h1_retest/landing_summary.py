"""Aggregate all frozen pairs; no exclusion of failures or tuning."""
import json,statistics
from landing_final import BASE
rs=json.loads((BASE/'fresh_pairs/results.json').read_text())
result={}
for mode in ('off','mask'):
    arm=[r for r in rs if r['mode']==mode]
    result[mode]=dict(n=len(arm),crossing_pass=sum(r['summary']['status']=='pass' for r in arm),endpoint_pass=sum(r['summary']['status']=='pass' and abs(r['summary']['position'][1])<=.1 and abs(r['final_yaw_deg'])<=5 for r in arm),all_windows_complete=all(r['window_complete'] for r in arm),max_abs_y=max(r['max_abs_y'] for r in arm),max_final_abs_y=max(abs(r['summary']['position'][1]) for r in arm),max_abs_final_yaw=max(abs(r['final_yaw_deg']) for r in arm),max_roll=max(r['summary']['max_roll_pitch_deg'][0] for r in arm),max_pitch=max(r['summary']['max_roll_pitch_deg'][1] for r in arm))
    if result[mode]['all_windows_complete']:
        result[mode].update(mean_peak_slip=statistics.mean(r['peak_slip'] for r in arm),mean_slip_proxy=statistics.mean(r['slip_sum_proxy'] for r in arm))
pairs=[]
for i in range(8):
    pair=[r for r in rs if r['case'].startswith(f'case_{i:02d}_')]
    if len(pair)!=2:continue
    a,b=pair
    complete=a['window_complete'] and b['window_complete']
    pairs.append(dict(case=i,both_cross=a['summary']['status']==b['summary']['status']=='pass',window_complete=complete,peak_improved=b['peak_slip']<a['peak_slip'] if complete else None,integral_improved=b['slip_sum_proxy']<a['slip_sum_proxy'] if complete else None))
result['pairs']=pairs
(BASE/'aggregate.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
