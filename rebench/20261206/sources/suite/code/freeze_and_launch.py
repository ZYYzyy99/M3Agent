import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from rebench_common import ROOT,BASE,CODE,save,sha,now


def main():
    lock=(BASE/'formal-launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (BASE/'formal_started.json').exists():raise RuntimeError('Formal suite already started; inspect queue, do not duplicate')
    assert json.loads((BASE/'preflight/validation.json').read_text())['status']=='passed'
    overhead=json.loads((BASE/'overhead/summary.json').read_text())
    assert overhead['status']=='complete' and overhead['same_prompt_token_ids'] and overhead['identical_generated_json']
    assert json.loads((BASE/'validation_modules/summary.json').read_text())['status']=='passed'
    assets=json.loads((BASE/'asset_audit.json').read_text());assert assets['status']=='verified'
    tests=(BASE/'tests-final-preflight.log').read_text();assert '104 passed' in tests and 'FAILED' not in tests
    assert (BASE/'metrics_coverage.md').exists()
    sys.path.insert(0,str(ROOT))
    import run_suite
    question_files=set()
    for video in ('796','830','lvbench','shawshank'):
        _,files=run_suite.questions(video);question_files.update(files)
    paths=[p for folder in ('mmagent','m3_agent','m3_repro') for p in (ROOT/folder).rglob('*.py')]
    paths += [ROOT/'configs'/name for name in ('repro.json','processing_config.json','memory_config.json')]
    paths += list((CODE/'instrumented_sources').rglob('*.py'))
    paths += [CODE/name for name in ('rebench_telemetry.py','model_timings.py','runtime_modules.py','sitecustomize.py',
                                    'build_instrumentation.py','run_suite.py','rebench_common.py','watch_secondary.py','overlay_manifest.json')]
    paths += [ROOT/'deployment/assess_shawshank.py',ROOT/'deployment/memory_repetition_guard.py',*question_files]
    for path in paths:
        if path.suffix=='.py':compile(path.read_text(),str(path),'exec')
    freeze={'schema_version':2,'suite_id':'m3-rebench-20261206','utc':now(),'code_commit':'0e3e41939bd8a0b66d756e7b7eb8d5fe9992da5c',
            'files':{str(p):sha(p) for p in sorted(set(paths))},
            'asset_audit_sha256':sha(BASE/'asset_audit.json'),'asset_file_stat_guard':[{k:r[k] for k in ('path','bytes','mtime_ns')} for r in assets['files']],
            'question_files':{str(p):sha(p) for p in question_files},'memory_revision':assets['memory_revision'],
            'random_seed':42,'planned_video_order':['796','830','lvbench','shawshank'],'planned_full_runs_per_video':1,
            'user_amendment':'Additional GPU pair 0/1 may join when idle; one video at a time within each pair. No existing jobs stopped.',
            'preflight_graph_validation_sha256':sha(BASE/'preflight/validation.json'),'overhead_comparison_sha256':sha(BASE/'overhead/summary.json'),
            'post_comparison_diagnostics':'Following successful ABBA comparison, fail-open callback error handling, stable logical IDs, context metadata and extra ASR/voice submodule timers were finalized and tested; generation algorithms/prompts/weights/decoding were unchanged.',
            'tests_log_sha256':sha(BASE/'tests-final-preflight.log')}
    save(BASE/'frozen.json',freeze)
    save(BASE/'queue.json',{'suite_id':'m3-rebench-20261206','videos':[{'video':v,'status':'pending'} for v in freeze['planned_video_order']]})
    save(BASE/'formal_started.json',{'utc':now(),'frozen_sha256':sha(BASE/'frozen.json'),'status':'running','preflight_cache_reuse':False})
    with (BASE/'primary-worker.log').open('a') as log:
        p=subprocess.Popen([sys.executable,'-u',str(CODE/'run_suite.py'),'worker','primary'],cwd=ROOT,
             env=dict(os.environ,PYTHONPATH=str(CODE)+os.pathsep+str(ROOT)),stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    save(BASE/'primary-worker.json',{'pid':p.pid,'utc':now()})
    print(json.dumps({'status':'started','primary_worker_pid':p.pid,'frozen_sha256':sha(BASE/'frozen.json')}))


if __name__=='__main__':main()
