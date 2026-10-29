"""Plot completed campaign counts, preserving all valid controller failures."""
import argparse,json,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def wilson(k,n):
    z=1.959963984540054;p=k/n;d=1+z*z/n
    center=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return center-h,center+h

def main():
    p=argparse.ArgumentParser();p.add_argument('campaign',type=Path);a=p.parse_args();root=a.campaign
    progress=json.loads((root/'progress.json').read_text());assert progress['terminal'],'only plot terminal campaign'
    rows=json.loads((root/'results.json').read_text());out={}
    fig,ax=plt.subplots(figsize=(8,4.8))
    for group,color in [('noise','#c65138'),('reference','#276c9b')]:
        valid=[r for r in rows if r['group']==group and r.get('valid_started')];n=len(valid)
        if not n:continue
        counts=[sum(r['stages']['survival'][k] for r in valid) for k in range(6)]
        values=[k/n for k in counts];intervals=[wilson(k,n) for k in counts]
        errors=[[max(0.,values[i]-intervals[i][0]) for i in range(6)],[max(0.,intervals[i][1]-values[i]) for i in range(6)]]
        ax.errorbar(range(6),values,yerr=errors,marker='o',capsize=4,color=color,label=f'{group}, n={n}')
        for k,(count,value) in enumerate(zip(counts,values)):ax.annotate(f'{count}/{n}',(k,value),xytext=(0,10 if group=='reference' else -18),textcoords='offset points',ha='center',color=color,fontsize=8)
        out[group]=dict(valid_n=n,counts=counts,survival=values,pointwise_95_wilson=intervals,
                        first_failure_counts={str(k):sum(r['stages']['failure_before_stage']==k for r in valid) for k in range(1,6)})
    ax.set(xticks=list(range(6)),xticklabels=['Start','P1','P2','P3','P4','P5'],ylim=(-.06,1.12),ylabel='Cumulative stage completion fraction',xlabel='Completed traversal stage',title='Full H5 execution — frozen controller')
    ax.grid(axis='y',alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(root/'stage_survival.png',dpi=200);fig.savefig(root/'stage_survival.pdf');plt.close(fig)
    out['excluded_infrastructure']=[r['case_id'] for r in rows if not r.get('valid_started')]
    (root/'stage_counts.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

if __name__=='__main__':main()
