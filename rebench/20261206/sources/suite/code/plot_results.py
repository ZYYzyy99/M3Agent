"""Static scientific figures from recorded data only."""
import json
import math
from pathlib import Path
from rebench_common import ROOT,BASE
from rebench_telemetry import nearest_rank


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    labels={'796':'VideoMME 796','830':'VideoMME 830','lvbench':'LVBench Maury','shawshank':'Shawshank'}
    data={v:json.loads((ROOT/'output/experiment_results'/('m3-rebench-20261206-'+v)/'run-001/summary.json').read_text()) for v in labels}
    target=BASE/'reports/plots';target.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(10,5.5));bottom=np.zeros(4)
    colors=['#94a3b8','#f59e0b','#2563eb','#16a34a','#ef4444','#a855f7']
    for stage,color in zip(('prepare','preprocess','memorize','reload','qa','qa_nomemory'),colors):
        values=np.array([s['outer_stage_execution_seconds'].get(stage,0)/60 for s in data.values()])
        ax.bar(list(labels.values()),values,bottom=bottom,label=stage,color=color);bottom+=values
    ax.set_ylabel('Cumulative stage execution (minutes)');ax.set_title('Formal runs: startup, I/O and retries included; nested work excluded')
    ax.legend(ncol=3,fontsize=8);ax.tick_params(axis='x',rotation=12);fig.tight_layout();fig.savefig(target/'stages.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,(video,label) in zip(axes.flat,labels.items()):
        out=ROOT/'output/experiment_results'/('m3-rebench-20261206-'+video)/'run-001'
        calls=json.loads((out/'generation_attempts.json').read_text());values=[r['seconds'] for r in calls if r.get('seconds') is not None]
        if values:
            ax.hist(values,bins=min(40,max(8,math.ceil(len(values)**.5))),color='#60a5fa',edgecolor='white')
            ax.axvline(nearest_rank(values,.5),color='#1d4ed8',label='P50 (nearest rank)');ax.axvline(nearest_rank(values,.95),color='#dc2626',linestyle='--',label='P95 (nearest rank)')
        ax.set_title(label+f' (n={len(values)})');ax.set_xlabel('Generation request seconds');ax.set_ylabel('Attempts');ax.legend(fontsize=7)
    fig.suptitle('Observed memory attempts: rejected JSON and retries included');fig.tight_layout();fig.savefig(target/'memory_calls.png',dpi=180);plt.close(fig)
    for video,label in labels.items():
        out=ROOT/'output/experiment_results'/('m3-rebench-20261206-'+video)/'run-001'
        rows=[json.loads(line) for line in (out/'resources.jsonl').read_text().splitlines() if line.strip()]
        if not rows:continue
        begin=rows[0]['monotonic_s'];fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
        def series(getter):
            x=[];y=[];prior=None
            for row in rows:
                if prior and (row['session_id']!=prior['session_id'] or row['monotonic_s']-prior['monotonic_s']>15):x.append(np.nan);y.append(np.nan)
                x.append((row['monotonic_s']-begin)/60);value=getter(row);y.append(value if value is not None else np.nan);prior=row
            return x,y
        for index,u in enumerate(data[video]['gpu_uuids']):
            name='GPU UUID ...'+u[-8:]
            x,y=series(lambda r:next((g['memory_used_mib']/1024 for g in r['gpus'] if g['uuid']==u),None));axes[0].plot(x,y,label=name+' whole device')
            x,y=series(lambda r:sum(a['used_memory_mib'] for a in r.get('gpu_processes',[]) if a['uuid']==u and a['belongs_to_model_tree'] and a['used_memory_mib'] is not None)/1024);axes[0].plot(x,y,linestyle='--',alpha=.8,label=name+' model tree')
            x,y=series(lambda r:next((g['utilization_percent'] for g in r['gpus'] if g['uuid']==u),None));axes[1].plot(x,y,label=name)
        for field,legend in [('process_tree_rss_bytes','RSS sum'),('process_tree_pss_bytes','PSS sum')]:
            x,y=series(lambda r:r[field]/2**30 if r.get(field) is not None else None);axes[2].plot(x,y,label=legend)
        axes[0].set_ylabel('GPU memory (GiB)');axes[0].set_title(label+': whole-device curves include reservation; model tree is separate')
        axes[1].set_ylabel('GPU utilization (%)');axes[2].set_ylabel('Process tree (GiB)');axes[2].set_xlabel('Minutes from first sample')
        for ax in axes:ax.legend(fontsize=7,loc='best');ax.grid(alpha=.15)
        fig.tight_layout();fig.savefig(target/('resources_'+video+'.png'),dpi=180);plt.close(fig)
    print('plots built from actual recorded samples')


if __name__=='__main__':main()
