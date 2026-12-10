import json
from pathlib import Path
from rebench_common import BASE,ROOT


def read(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return None


result={}
formal=(BASE/'formal_started.json').exists()
for name in ('preflight/current','overhead.status','secondary-acquisition','primary.status','secondary.status','queue'):
    if formal and name in ('preflight/current','overhead.status'):continue
    obj=read(BASE/(name+'.json'))
    if obj:
        if name.endswith('.status'):
            obj={k:obj.get(k) for k in ('status','stage','experiment_id','pid','exit_code','seconds','start_time_utc','end_time_utc')}
            if obj.get('experiment_id'):
                folder=ROOT/'output/runs'/obj['experiment_id']
                obj['progress']={f.stem:{k:v for k,v in read(f).items() if k in ('status','completed_clips','total_clips','nodes')} for f in folder.glob('*progress.json') if read(f)}
        result[name]=obj
calls=[]
for path in sorted((BASE/'overhead').glob('call-*.json')):
    if formal:break
    obj=read(path)
    calls.append({k:obj.get(k) for k in ('index','condition','seconds','response_sha256')})
if not formal:result['overhead_calls']=calls
print(json.dumps(result,ensure_ascii=False,indent=2))
