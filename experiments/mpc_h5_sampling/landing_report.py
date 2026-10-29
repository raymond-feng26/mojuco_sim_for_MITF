import json
from landing_final import ROOT,BASE,metrics
names=['hold_dy1','mask_dy1','hold_nominal','hold_worst','mask_nominal','mask_worst']
development=[]
for name in names:
    if (BASE/name/'summary.json').exists():development.append(dict(case=name,**metrics(BASE/name)))
(BASE/'development_audit.json').write_text(json.dumps(development,indent=2))
lines=['# Final bounded landing repair','',
'Two candidates and at most six development runs, as declared in PLAN.md. No parameter sweep or subsequent retuning. Baseline = contact-informed descent plus delayed lane recovery. Original source/defaults/results retained.','',
'## Mechanism tested','',
'In baseline dy+1cm, RR begins its4.705s scheduled swing still8.27cm above ground, with a target21cm behind and23cm sideways from its current position. At4.811s it has loaded ground contact while still scheduled to swing, with2.818m/s sampled tangential slip. This is an observed contact/schedule mismatch, not a complete causal explanation of all failures.','',
'`hold`: if scheduled stance has an unfinished ground touchdown, use PD toward its last target (200N/m,20Ns/m), without swing acceleration feedforward, rather than stance-force torque on an unsupported foot. `mask`: additionally disable the pending foot in the current (first-column) MPC force constraints. Future contact columns and gait timing stay unchanged; this is a local contact correction, not a complete contact-aware predictive gait. Contact: >5N, upward normal, ground z<3cm,20ms hysteresis. Known block rear and simulator contacts are used. Joint torque limits unchanged.','',
'## Development','',
'| Candidate/case | Crossing | Roll/pitch max deg | Slip peak m/s | Sampled slip integral proxy |',
'|---|---|---|---|---|']
for r in development:
    angles=r['summary']['max_roll_pitch_deg']
    proxy=f'{r["slip_sum_proxy"]:.3f}' if r['window_complete'] else 'incomplete window; not comparable'
    lines.append(f'| {r["case"]} | {r["summary"]["status"]} | {angles[0]:.2f}/{angles[1]:.2f} | {r["peak_slip"]:.3f} | {proxy} |')
lines+=['','Slip metrics use a fixed3.5-6s window, sum all feet with >5N upward contact at200Hz. Integral is a sampled tangential relative-speed proxy, not exact contact path length. An early failed run has an incomplete window and cannot be called lower-slip.','']
if (BASE/'fresh_pairs/results.json').exists():
    results=json.loads((BASE/'fresh_pairs/results.json').read_text())
    lines+=['## Frozen fresh pairs','','| Case | Crossing old/new | Integral old/new | Peak old/new m/s | Max lateral old/new m | Max roll,pitch new deg |','|---|---|---|---|---|---|']
    for i in range(8):
        pair=[r for r in results if r['case'].startswith(f'case_{i:02d}_')]
        if len(pair)!=2:continue
        a,b=pair
        proxy=f'{a["slip_sum_proxy"]:.3f}/{b["slip_sum_proxy"]:.3f}' if a['window_complete'] and b['window_complete'] else 'incomplete; not comparable'
        lines.append(f'| {i} | {a["summary"]["status"]}/{b["summary"]["status"]} | {proxy} | {a["peak_slip"]:.3f}/{b["peak_slip"]:.3f} | {a["max_abs_y"]:.3f}/{b["max_abs_y"]:.3f} | {b["summary"]["max_roll_pitch_deg"]} |')
    for mode in ('off','mask','hold'):
        rr=[r for r in results if r['mode']==mode]
        if not rr:continue
        endpoint=sum(r['summary']['status']=='pass' and abs(r['summary']['position'][1])<=.1 and abs(r['final_yaw_deg'])<=5 for r in rr)
        lines+=['',f'{mode}: crossing {sum(r["summary"]["status"]=="pass" for r in rr)}/{len(rr)}; endpoint recovery {endpoint}/{len(rr)}.']
    (BASE/'validation_audit.json').write_text(json.dumps(results,indent=2))
lines+=['','No platform is present in these experiments; a single-block descent result cannot establish block-to-platform transfer or full H5/H6. Known block pose/contact state are privileged simulation inputs. No learning, root force, live robot reset, friction increase or block geometry change.']
(BASE/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(development,indent=2))
