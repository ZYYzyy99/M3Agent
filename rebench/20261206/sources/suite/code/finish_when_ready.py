"""Watch the formal queue, then execute isolated analysis and evidence assembly."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from rebench_common import ROOT,BASE,CODE,save,now


def main():
    lock=(BASE/'finish.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    save(BASE/'finish.status.json',{'status':'waiting_for_formal_completion','pid':os.getpid(),'utc':now()})
    while True:
        queue=json.loads((BASE/'queue.json').read_text())
        if any(v['status']=='failed' for v in queue['videos']):
            save(BASE/'finish.status.json',{'status':'formal_failure_needs_attention','utc':now()});return 1
        if all(v['status']=='complete' for v in queue['videos']):break
        time.sleep(30)
    # No remaining videos: stop this run's temporary acquisition watcher, retaining any holder.
    path=BASE/'secondary-acquisition.json'
    if path.exists():
        watcher=json.loads(path.read_text()).get('watcher_pid')
        proc=Path('/proc')/str(watcher)/'cmdline'
        if watcher and proc.exists() and str(CODE/'watch_secondary.py').encode() in proc.read_bytes():
            os.kill(watcher,signal.SIGTERM)
            save(BASE/'secondary_watch_stopped.json',{'pid':watcher,'utc':now(),'reason':'formal queue complete; no new acquisition after task completion','gpu_holders_released':False})
    steps=[('offline-quality-graphs','finalize_quality_graphs.py'),('rebuild-summaries','summarize_suite.py'),
           ('independent-profiler','launch_profiler.py'),('plots','plot_results.py'),('reports','build_reports.py'),
           ('verification','final_verification.py'),('export','export_evidence.py')]
    for stage,script in steps:
        prior=BASE/(stage+'.postprocess.json')
        if prior.exists() and json.loads(prior.read_text()).get('exit_code')==0:continue
        save(BASE/'finish.status.json',{'status':'running','stage':stage,'utc':now()})
        with (BASE/(stage+'.postprocess.log')).open('w') as log:
            p=subprocess.run([sys.executable,'-u',str(CODE/script)],cwd=ROOT,
                 env=dict(os.environ,PYTHONPATH=str(CODE)+os.pathsep+str(ROOT),CUDA_VISIBLE_DEVICES=''),
                 stdout=log,stderr=subprocess.STDOUT)
        result={'stage':stage,'script':script,'exit_code':p.returncode,'utc':now()};save(prior,result)
        if p.returncode:
            save(BASE/'finish.status.json',{'status':'failed',**result});return 1
    save(BASE/'finish.status.json',{'status':'server_evidence_ready','utc':now(),'local_transfer_and_review_pending':True})
    return 0


if __name__=='__main__':raise SystemExit(main())
