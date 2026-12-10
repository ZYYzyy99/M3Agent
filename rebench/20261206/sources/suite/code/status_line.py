import json
from rebench_common import BASE,ROOT,now


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}


result={'utc':now()}
for group in ('primary','secondary'):
    s=read(BASE/(group+'.status.json'))
    if not s:continue
    folder=ROOT/'output/runs'/s['experiment_id'];stage=s['stage']
    file={'prepare':'prepare_progress.json','preprocess':'preprocess_progress.json','memorize':'build_progress.json'}.get(stage)
    progress=read(folder/file) if file else {}
    result[group]=[s['experiment_id'].removeprefix('m3-rebench-20261206-'),stage,s['status'],progress.get('completed_clips'),progress.get('total_clips')]
secondary=read(BASE/'secondary-acquisition.json')
result['secondary_acquisition']=secondary.get('status')
result['queue']=[v['video']+':'+v['status'] for v in read(BASE/'queue.json').get('videos',[])]
finish=read(BASE/'finish.status.json');result['finish']=[finish.get('status'),finish.get('stage')]
result['alerts']=read(BASE/'watcher_status.json').get('alerts',[])
print(json.dumps(result,ensure_ascii=False))
