"""Control our verified persistent holder without releasing CUDA anchors."""
import json,os,time
from pathlib import Path
from .config import ROOT
from .checkpoints import atomic_json
RUNTIME=ROOT/'output/runtime'

def holder_record():
    p=RUNTIME/'gpu-reservation.json'
    if not p.exists():return None
    record=json.loads(p.read_text())
    proc=Path('/proc')/str(record['pid'])
    if not proc.exists():return None
    if proc.stat().st_uid!=os.getuid():raise RuntimeError('Reservation owner mismatch')
    command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
    if str(ROOT/'deployment/hold_gpus.py') not in command:raise RuntimeError('Reservation PID mismatch')
    return record

def set_compute(uuids, compute, timeout=60):
    record=holder_record()
    if record is None:raise RuntimeError('Persistent GPU holder is not running')
    control=RUNTIME/'gpu-reservation-targets.json'
    targets=json.loads(control.read_text()) if control.exists() else {u:22 for u in record['gpu_uuids']}
    for u in uuids:
        if u not in record['gpu_uuids']:raise RuntimeError('GPU outside reservation')
        targets[u]=.125 if compute else 22
    atomic_json(control,targets)
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        now=holder_record()
        if now and all(now.get('reserved_gib_by_gpu',{}).get(u)==targets[u] for u in uuids):return
        time.sleep(1)
    raise RuntimeError('Reservation resize did not acknowledge; CUDA anchors retained')


def claim_idle_gpus(uuids, timeout=60):
    """Claim one or two idle GPUs, retaining any previously claimed GPU."""
    import subprocess, sys
    record=holder_record()
    current=record['gpu_uuids'] if record else []
    wanted=list(dict.fromkeys(current+list(uuids)))
    if not 1<=len(wanted)<=2:raise RuntimeError('Reserve at most two GPUs')
    from .cli import validate_gpu_list
    additions=[u for u in wanted if u not in current]
    if additions:validate_gpu_list(additions)
    atomic_json(RUNTIME/'gpu-reservation-targets.json',{u:22 for u in wanted})
    if record is None:
        with (RUNTIME/'incremental-gpu-reservation.log').open('a') as log:
            subprocess.Popen([sys.executable,str(ROOT/'deployment/hold_gpus.py')],cwd=ROOT,
                env=dict(os.environ,M3_RESERVE_GPU_UUIDS=','.join(wanted)),
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        now=holder_record()
        if now and all(now.get('reserved_gib_by_gpu',{}).get(u)==22 for u in wanted):return now
        time.sleep(1)
    raise RuntimeError('Incremental reservation not acknowledged; existing anchors retained')


def owned_anchor_is_only_compute_user(uuid, used, utilization):
    """Allow our small verified CUDA anchor during compute handoff only."""
    import subprocess
    record=holder_record()
    if not record or utilization>5 or time.time()-record.get('updated_at_unix',0)>20:
        return False
    if record.get('reserved_gib_by_gpu',{}).get(uuid)!=.125:
        return False
    if used>int(record.get('anchor_mib_per_gpu',128))+768:
        return False
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory',
                                 '--format=csv,noheader,nounits'],text=True)
    apps=[p for row in raw.splitlines() if len(p:=[v.strip() for v in row.split(',')])==3 and p[0]==uuid]
    try:
        return bool(apps) and all(int(p[1])==record['pid'] and
                                 int(p[2])<=int(record.get('anchor_mib_per_gpu',128))+512 for p in apps)
    except ValueError:
        return False
