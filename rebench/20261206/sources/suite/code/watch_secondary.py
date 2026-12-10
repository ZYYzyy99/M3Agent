"""User-authorized acquisition of idle 0/1; never stop any existing job."""
import fcntl
import json
import os
import subprocess
import sys
import time
from rebench_common import ROOT,BASE,CODE,GROUPS,save,now


def main():
    sys.path.insert(0,str(ROOT))
    lock=(BASE/'secondary-watch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    secondary=BASE/'secondary';runtime=secondary/'output/runtime';runtime.mkdir(parents=True,exist_ok=True)
    script=secondary/'deployment/hold_gpus.py';script.parent.mkdir(parents=True,exist_ok=True)
    source=(ROOT/'deployment/hold_gpus.py').read_text()
    old="RUNTIME=Path('/home/liangh/Project-VideoMemory/zyy/m3-agent-repro/output/runtime')"
    assert source.count(old)==1
    script.write_text(source.replace(old,'RUNTIME=Path('+repr(str(runtime))+')'))
    from run_suite import reservation
    module=reservation('secondary');gpus=GROUPS['secondary']
    while True:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
        values={v[0].strip():(int(v[1]),int(v[2])) for line in raw.splitlines() if len(v:=line.split(','))==3}
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=10)
        occupied={line.split(',')[0].strip() for line in apps.splitlines()}
        state={'utc':now(),'status':'waiting_for_idle_0_1','gpus':{u:values.get(u) for u in gpus},'watcher_pid':os.getpid()}
        own=module.holder_record()
        if own or all(u not in occupied and values.get(u,(99999,100))[0]<=512 and values[u][1]<=5 for u in gpus):
            holder=own or module.claim_idle_gpus(gpus)
            state.update(status='reserved_waiting_for_validated_formal_queue',reservation=holder)
            save(BASE/'secondary-acquisition.json',state)
            if (BASE/'formal_started.json').exists() and (BASE/'queue.json').exists():
                queue=json.loads((BASE/'queue.json').read_text())
                if any(v['status']=='pending' for v in queue['videos']):
                    with (BASE/'secondary-worker.log').open('a') as log:
                        p=subprocess.Popen([sys.executable,'-u',str(CODE/'run_suite.py'),'worker','secondary'],cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(CODE)+os.pathsep+str(ROOT)),stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                    save(BASE/'secondary-acquisition.json',{**state,'status':'worker_started','worker_pid':p.pid});return
                if all(v['status'] in ('complete','failed') for v in queue['videos']):return
        else:save(BASE/'secondary-acquisition.json',state)
        time.sleep(30)


if __name__=='__main__':main()
