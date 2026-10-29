import json,csv,collections,math
from pathlib import Path
def summarize(p):
    p=Path(p);rows=json.loads((p/'results.json').read_text());groups=collections.defaultdict(list)
    manifest=json.loads((p/'manifest.json').read_text());cases={r['case_id']:r for r in manifest['cases']}
    for r in rows:groups[r['case_id'].rsplit('_',1)[0] if r['group']=='legacy' else r['group']].append(r)
    table=[]
    for name,rs in groups.items():
        valid=[r for r in rs if r['valid_started']];n=len(valid)
        row=dict(condition=name,declared=len(rs),valid=n,infrastructure_errors=len(rs)-n,physical=sum(r.get('physical_success',False) for r in valid),continuation=sum(r.get('continuation_success',False) for r in valid),usable=sum(r.get('usable_success',False) for r in valid))
        if rs[0]['group']=='legacy':
            old=[cases[r['case_id']]['old'] for r in valid];row.update(old_physical=sum(r['success_platform']=='True' for r in old),old_usable=sum(r['usable_success']=='True' for r in old),paired_new_only=sum(r.get('usable_success',False) and o['usable_success']!='True' for r,o in zip(valid,old)),paired_old_only=sum(not r.get('usable_success',False) and o['usable_success']=='True' for r,o in zip(valid,old)))
        table.append(row)
    (p/'condition_summary.json').write_text(json.dumps(table,indent=2))
    keys=list(dict.fromkeys(k for r in table for k in r))
    with (p/'condition_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(table)
    lines=['# H1 frozen MPC retest results','','Legacy conditions match original sampled block/pose inputs; MPC speed, initialization, safety and time allowance differ. Interpret as execution-stack comparison, not solver-only causality. Aligned cases replay H5 P1 and are not new independent evidence.','', '| Condition | Valid | Physical | Continuation | Usable | Old usable |','|---|---:|---:|---:|---:|---:|']
    for r in table:lines.append(f"| {r['condition']} | {r['valid']} | {r['physical']} | {r['continuation']} | {r['usable']} | {r.get('old_usable','—')} |")
    (p/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':
    import sys
    summarize(sys.argv[1])
