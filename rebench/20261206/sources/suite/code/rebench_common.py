import datetime
import hashlib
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
GROUPS={'primary':['GPU-d7ce969b-ef5d-46ee-0137-55f2412435cc','GPU-82cd5a7f-7a07-fd45-6081-1d6aa2191dab'],
        'secondary':['GPU-e4296004-8716-2dca-8612-875d0cdf33c9','GPU-13493042-9061-84d1-d20d-27dbab70672c']}


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)


def append(path,value):
    try:
        with Path(path).open('a',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')
        return True
    except Exception as exc:
        try:(Path(path).parent/'monitoring_incomplete.txt').open('a').write(now()+' '+type(exc).__name__+'\n')
        except Exception:sys.stderr.write('MONITORING_INCOMPLETE '+type(exc).__name__+'\n')
        return False


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def environment(experiment,video,events,gpus,session=None):
    return dict(os.environ,M3_REBENCH_ACTIVE='1',M3_REBENCH_CODE=str(CODE),
                PYTHONPATH=str(CODE)+os.pathsep+str(ROOT),PYTHONHASHSEED='42',
                M3_REBENCH_SUITE='m3-rebench-20261206',M3_REBENCH_EXPERIMENT=experiment,
                M3_REBENCH_SESSION=session or uuid.uuid4().hex,M3_REBENCH_VIDEO=video,
                M3_REBENCH_EVENTS=str(events),M3_GPU_UUIDS=','.join(gpus),
                CUDA_VISIBLE_DEVICES=','.join(gpus),TOKENIZERS_PARALLELISM='false',
                HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                OPENBLAS_NUM_THREADS='4')


def sample_resources(pid,gpus,stage,session,previous):
    import psutil
    stamp=time.perf_counter();p=psutil.Process(pid);tree=[p]+p.children(recursive=True)
    processes=[]
    for proc in tree:
        try:
            info=proc.memory_full_info();cpu=proc.cpu_times();total=cpu.user+cpu.system
            old=previous.get(proc.pid)
            percent=100*(total-old[1])/(stamp-old[0]) if old and stamp>old[0] else None
            previous[proc.pid]=(stamp,total)
            processes.append({'pid':proc.pid,'ppid':proc.ppid(),'rss_bytes':info.rss,
                              'pss_bytes':getattr(info,'pss',None),'cpu_seconds':total,'cpu_percent':percent})
        except psutil.Error:pass
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=4)
    cards=[]
    for line in raw.splitlines():
        u,mem,util=[x.strip() for x in line.split(',')]
        if u in gpus:cards.append({'uuid':u,'memory_used_mib':int(mem),'utilization_percent':int(util)})
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=4)
    process_gpu=[]
    for line in apps.splitlines():
        v=[x.strip() for x in line.split(',')]
        if len(v)==3 and v[1] in gpus:
            process_gpu.append({'pid':int(v[0]),'uuid':v[1],'used_memory_mib':int(v[2]) if v[2].isdigit() else None,'belongs_to_model_tree':int(v[0]) in [q['pid'] for q in processes]})
    return {'event_id':uuid.uuid4().hex,'utc':now(),'monotonic_s':stamp,'stage':stage,
            'session_id':session,'root_pid':pid,'gpus':cards,'gpu_processes':process_gpu,
            'processes':processes,'process_tree_rss_bytes':sum(p['rss_bytes'] for p in processes),
            'process_tree_pss_bytes':sum(p['pss_bytes'] for p in processes) if all(p['pss_bytes'] is not None for p in processes) else None,
            'configured_interval_s':5,'scope':'whole-device GPU sampling; process-tree RSS/PSS; RSS can count shared pages repeatedly'}


def run_program(command,env,out,stage,gpus,status_path):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    session=env['M3_REBENCH_SESSION'];request=uuid.uuid4().hex
    log=out/(stage+'.'+session+'.log')
    begin=time.perf_counter();started=now();previous={}
    event={'event_id':uuid.uuid4().hex,'request_id':request,'span_id':request,'parent_span_id':None,'event_type':'pipeline_stage_start',
           'experiment_id':env['M3_REBENCH_EXPERIMENT'],'run_id':'run-001','session_id':session,
           'stage':stage,'start_time_utc':started,'monotonic_start_s':begin,'status':'running','log':str(log)}
    append(out/'pipeline_events.jsonl',event)
    with log.open('w') as f:
        process=subprocess.Popen(command,cwd=ROOT,env={**env,'M3_REBENCH_PARENT_SPAN_ID':request,'M3_REBENCH_STAGE':stage},stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        save(status_path,{**event,'pid':process.pid,'runner_pid':os.getpid()})
        while process.poll() is None:
            try:append(out/'resources.jsonl',sample_resources(process.pid,gpus,stage,session,previous))
            except Exception as exc:
                append(out/'sampling_errors.jsonl',{'utc':now(),'session_id':session,'stage':stage,'error_type':type(exc).__name__})
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:pass
    result={**event,'event_id':uuid.uuid4().hex,'event_type':'pipeline_stage_end',
            'pid':process.pid,'end_time_utc':now(),'seconds':time.perf_counter()-begin,
            'exit_code':process.returncode,'status':'success' if process.returncode==0 else 'failed'}
    append(out/'pipeline_events.jsonl',result);save(status_path,result)
    return result
