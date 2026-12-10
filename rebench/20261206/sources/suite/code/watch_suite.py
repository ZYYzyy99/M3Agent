import fcntl
import json
import os
from pathlib import Path
import time
from rebench_common import ROOT,BASE,save,now


def read(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return None


def main():
    lock=(BASE/'suite-watch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=None
    while True:
        queue=read(BASE/'queue.json')
        state={'utc':now(),'watcher_pid':os.getpid(),'queue':queue,'groups':{},'alerts':[]}
        if queue:
            for group in ('primary','secondary'):
                status=read(BASE/(group+'.status.json'))
                if not status:continue
                experiment=status['experiment_id'];folder=ROOT/'output/runs'/experiment
                info={k:status.get(k) for k in ('experiment_id','stage','status','pid','start_time_utc','exit_code')}
                info['progress']={p.stem:{k:v for k,v in obj.items() if k in ('status','completed_clips','total_clips','nodes')} for p in folder.glob('*progress.json') if (obj:=read(p))}
                if status['status']=='running':
                    proc=Path('/proc')/str(status['pid'])
                    info['child_alive']=proc.exists()
                    if not info['child_alive']:state['alerts'].append(group+': recorded running child no longer exists')
                state['groups'][group]=info
            state['status']='complete' if all(v['status']=='complete' for v in queue['videos']) else 'failed' if any(v['status']=='failed' for v in queue['videos']) else 'running'
            save(BASE/'watcher_status.json',state)
            signature=(state['status'],tuple((k,v['experiment_id'],v['stage'],v['status']) for k,v in state['groups'].items()),tuple(state['alerts']))
            if signature!=previous:print(json.dumps(state,ensure_ascii=False),flush=True);previous=signature
            if state['status']=='complete':return
        time.sleep(30)


if __name__=='__main__':main()
