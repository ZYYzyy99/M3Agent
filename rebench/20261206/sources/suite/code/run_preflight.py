import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT=Path('/home/liangh/Project-VideoMemory/zyy/m3-agent-repro')
BASE=ROOT/'output/rebench/m3-rebench-20261206'
CODE=BASE/'code'
GPUS=['GPU-d7ce969b-ef5d-46ee-0137-55f2412435cc','GPU-82cd5a7f-7a07-fd45-6081-1d6aa2191dab']


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False));temp.replace(path)


def run_stage(stage,name):
    from m3_repro.reservation import set_compute
    chosen=GPUS[:1] if stage=='preprocess' else GPUS
    set_compute(chosen,True)
    out=BASE/'preflight'/name
    session=uuid.uuid4().hex
    env=dict(os.environ,M3_REBENCH_ACTIVE='1',M3_REBENCH_CODE=str(CODE),
             PYTHONPATH=str(CODE)+os.pathsep+str(ROOT),PYTHONHASHSEED='42',
             M3_REBENCH_SUITE='m3-rebench-20261206',M3_REBENCH_EXPERIMENT='preflight-'+name,
             M3_REBENCH_SESSION=session,M3_REBENCH_VIDEO=name,M3_REBENCH_EVENTS=str(out),
             M3_GPU_UUIDS=','.join(chosen),CUDA_VISIBLE_DEVICES=','.join(chosen),TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
    start=time.perf_counter()
    status={'status':'running','stage':stage,'video':name,'session_id':session,'started_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    save(BASE/'preflight/current.json',status)
    with (out/(stage+'.'+session+'.log')).open('w') as log:
        p=subprocess.Popen([sys.executable,'-u',str(__file__),'child',stage,name],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        status['pid']=p.pid;save(BASE/'preflight/current.json',status)
        import psutil
        while p.poll() is None:
            try:
                tree=[psutil.Process(p.pid)]+psutil.Process(p.pid).children(recursive=True)
                processes=[]
                for process in tree:
                    try:
                        info=process.memory_full_info();processes.append({'pid':process.pid,'rss_bytes':info.rss,'pss_bytes':getattr(info,'pss',None)})
                    except psutil.Error:pass
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=4)
                row={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'monotonic_s':time.perf_counter(),'session_id':session,'stage':stage,'pid':p.pid,'gpus_raw':raw,'processes':processes,'scope':'process-tree RSS/PSS; whole-GPU samples include reservation; shared RSS can duplicate pages'}
                with (out/'resources.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            except Exception as exc:
                with (out/'monitoring_incomplete.txt').open('a') as f:f.write(type(exc).__name__+'\n')
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:pass
    status.update(status='complete' if p.returncode==0 else 'failed',exit_code=p.returncode,seconds=time.perf_counter()-start)
    save(out/(stage+'.status.json'),status);save(BASE/'preflight/current.json',status)
    set_compute(GPUS,False)
    if p.returncode:raise RuntimeError(stage+' failed for '+name)


def main():
    sys.path.insert(0,str(ROOT))
    if len(sys.argv)>1 and sys.argv[1]=='child':
        from m3_repro.cli import configure_process,main as cli
        configure_process()
        from rebench_telemetry import seed_all,record,CONTEXT
        seed_all()
        stage,name=sys.argv[2:]
        if stage=='memorize':
            from deployment.memory_repetition_guard import install_guard
            install_guard(record,CONTEXT,BASE/'preflight'/name/'generation_diagnostics')
        data=ROOT/'output/runs'/('m3-rebench-preflight-20261206-'+name)/'data.jsonl'
        sys.argv=['m3_repro.cli',stage,'--data-file',str(data),'--resume']
        raise SystemExit(cli())
    import fcntl
    lock=(BASE/'preflight/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    selected=sys.argv[1:] or ['796','830','lvbench','shawshank']
    for name in selected:
        for stage in ('preprocess','memorize'):
            if (BASE/'preflight'/name/(stage+'.status.json')).exists():
                old=json.loads((BASE/'preflight'/name/(stage+'.status.json')).read_text())
                if old.get('status')=='complete':continue
            run_stage(stage,name)
    save(BASE/'preflight/current.json',{'status':'all_selected_samples_complete','samples':selected})


if __name__=='__main__':main()
