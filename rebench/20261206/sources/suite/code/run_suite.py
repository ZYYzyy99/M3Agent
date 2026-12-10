"""Four new experiments, bounded in-run recovery, optional second GPU pair."""
import collections
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import time
import uuid
import ast
import hashlib
from rebench_common import ROOT,BASE,CODE,GROUPS,save,append,sha,now,environment,run_program


def reservation(group):
    import m3_repro.reservation as module
    module.ROOT=ROOT if group=='primary' else BASE/'secondary'
    module.RUNTIME=module.ROOT/'output/runtime'
    module.RUNTIME.mkdir(parents=True,exist_ok=True)
    return module


def media_for(video):
    audit=json.loads((BASE/'environment_audit.json').read_text())
    return next(m for m in audit['media'] if m['video_id']==video)


def experiment_for(video):return 'm3-rebench-20261206-'+video


def folders(video):
    experiment=experiment_for(video)
    return ROOT/'output/runs'/experiment,ROOT/'output/experiment_results'/experiment/'run-001'


def verify_frozen():
    frozen=json.loads((BASE/'frozen.json').read_text())
    for path,digest in frozen['files'].items():
        if sha(path)!=digest:raise RuntimeError('Frozen file changed: '+path)
    return frozen


def snapshot(video,group):
    verify_frozen()
    from m3_repro.config import load_config,setting,secret
    cfg=load_config()
    assert setting(cfg['control'],'model')=='deepseek-flash'
    secret(cfg['control'])
    source=media_for(video)
    assert sha(source['path'])==source['sha256']
    folder,out=folders(video)
    if folder.exists() or out.exists():raise RuntimeError('Fresh experiment path already exists')
    out.mkdir(parents=True)
    models={}
    for key,path in [('memory',cfg['memory']['checkpoint']),('embedding',cfg['embedding']['checkpoint']),('whisper',cfg['asr']['whisperx']['checkpoint']),('alignment',cfg['asr']['whisperx']['alignment_checkpoint']),('diarization',cfg['asr']['whisperx']['diarization_checkpoint'])]:
        manifest=Path(path)/'m3-model-manifest.json'
        models[key]=json.loads(manifest.read_text()) if manifest.exists() else {'checkpoint':path,'revision':None,'reason':'unavailable'}
    packages={}
    for name in ('torch','transformers','numpy','qwen-omni-utils','openai','flash-attn','onnxruntime','insightface','moviepy','psutil'):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    prompt=None
    for node in ast.walk(ast.parse((ROOT/'mmagent/prompts.py').read_text())):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='prompt_generate_memory_with_ids_sft' for t in node.targets):prompt=ast.literal_eval(node.value)
    assert prompt is not None
    value={'schema_version':2,'suite_id':'m3-rebench-20261206','experiment_id':experiment_for(video),'run_id':'run-001',
           'video_id':video,'input':source,'configuration':cfg,'processing':json.loads((ROOT/'configs/processing_config.json').read_text()),
           'matching':json.loads((ROOT/'configs/memory_config.json').read_text()),'model_manifests':models,
           'frozen_sha256':sha(BASE/'frozen.json'),'prompt_file_sha256':sha(ROOT/'mmagent/prompts.py'),
           'memory_prompt_text':prompt,'memory_prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
           'gpu_group':group,'gpu_uuids':GROUPS[group],'python':sys.version,'packages':packages,
           'cpu':subprocess.check_output(['lscpu'],text=True),'physical_memory':Path('/proc/meminfo').read_text(),
           'gpu_driver':subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total','--format=csv'],text=True),
           'random_seed':42,'cpu_threads':4,'repetitions':1,'cache_policy':'fresh from original media; only this experiment checkpoints allowed after interruption',
           'measurement_windows':{'pipeline':'outer stage process runtime incl cold load, I/O and retries; waits reported separately','end_to_end':'first formal stage start through question completion','generation':'loaded model input processing through decode/synchronization; raw observed tokens include EOS','api_ttft':None,'api_ttft_reason':'not_recorded; existing non-streaming API retained, no duplicate paid suite'},
           'scheduling_amendment':'User authorized additional pair 0/1 when idle; videos can overlap across groups; one video per group; per-video device identity and overlaps retained',
           'created_at_utc':now()}
    save(out/'config.json',value)
    return value


def questions(video):
    from deployment.assess_shawshank import load_questions,prompt_for
    if video=='shawshank':
        folder=ROOT/'data/assessments/shawshank_custom_v1'
        suite=load_questions(folder/'questions.json')
        refs=json.loads((folder/'references.private.json').read_text());by={r['id']:r for r in refs['items']}
        rows=[{'id':q['id'],'type':q['type'],'prompt':prompt_for(q),'options':q.get('options'),
               'reference':by[q['id']],'time_reference':None} for q in suite['items']]
        return rows,[folder/'questions.json',folder/'references.private.json']
    if video=='lvbench':
        path=Path('/NVME2/liangh/datasets/zyy/LVBench/annotations/vHlSoxg8WHo.json')
        raw=json.loads(path.read_text())['qa']
    else:
        stem='_eJsOYC8SVU' if video=='796' else 'yG0W82PGAcQ'
        path=Path('/NVME2/liangh/datasets/zyy/Video-MME/annotations')/(stem+'.json')
        raw=json.loads(path.read_text())
    suffix='\nSelect the best answer based on the video memories. For your final Action: [Answer], Content must be only one letter: A, B, C, or D.'
    rows=[]
    for q in raw:
        prompt=q['question']+('' if video=='lvbench' else '\n'+'\n'.join(q['options']))+suffix
        rows.append({'id':'lvbench-'+q['uid'] if video=='lvbench' else q['question_id'],'type':'mcq',
                     'prompt':prompt,'options':q.get('options'),'reference':{'answer':q['answer']},'time_reference':q.get('time_reference')})
    assert len(rows)==(19 if video=='lvbench' else 3)
    return rows,[path]


def evaluate(video,no_memory=False):
    from m3_repro.control import answer_question,run_control
    from rebench_telemetry import context,timed,record
    folder,out=folders(video)
    qs,files=questions(video)
    if no_memory:qs=[q for q in qs if q['type']=='mcq']
    target=out/('qa_nomemory' if no_memory else 'qa');target.mkdir(exist_ok=True)
    save(target/'question_sources.json',{'files':{str(p):sha(p) for p in files},'planned':len(qs),'answers_supplied_to_model':False,'prompt_source':'unchanged prior assessment question/options and instructions'})
    results=[]
    for q in qs:
        dest=target/(q['id']+'.json')
        if dest.exists():
            old=json.loads(dest.read_text());assert old['prompt']==q['prompt'];results.append(old);continue
        begin=time.perf_counter();result=None;error=None
        with context(unit_id=q['id'],span_id=uuid.uuid4().hex,condition='no_memory' if no_memory else 'memory'):
            try:
                with timed('question_outer'):
                    result=run_control(q['prompt'],lambda query,clips:({},[]),rounds=5) if no_memory else answer_question(folder/'memory.pkl',q['prompt'])
            except Exception as exc:error=type(exc).__name__
            answer=result.get('answer') if result else None
            pred=None
            if q['type']=='mcq' and answer is not None:
                clean=str(answer).strip().strip('`*').strip()
                m=re.fullmatch(r'([A-D])[.)]?',clean,re.I)
                if m:pred=m.group(1).upper()
                if not pred and q['options']:
                    options=q['options'] if isinstance(q['options'],list) else [k+'. '+v for k,v in q['options'].items()]
                    for option in options:
                        if clean.casefold()==option.strip().casefold():pred=option[0].upper()
            valid=pred is not None if q['type']=='mcq' else bool(result and result.get('status')=='answered' and answer)
            trace=result.get('trace',[]) if result else []
            retrieved=set(k for step in trace for k in step.get('retrieved_memories',{}))
            row={**q,'answer':answer,'predicted':pred,'result_valid':valid,
                 'correct':pred==q['reference'].get('answer') if q['type']=='mcq' else None,
                 'grade_status':'automatic_option_comparison' if q['type']=='mcq' else 'pending_human_review',
                 'trace':result,'error_type':error,'seconds':time.perf_counter()-begin,
                 'condition':'no-memory-empty-search' if no_memory else 'memory',
                 'tools':{'Search':sum(s['action']=='Search' for s in trace),'Answer':sum(s['action']=='Answer' for s in trace),'other':sum(s['action'] not in ('Search','Answer') for s in trace),
                          'retrieved_unique_clips':sorted(retrieved),'empty_searches':sum(s['action']=='Search' and not s.get('retrieved_memories') for s in trace)}}
            save(dest,row);results.append(row)
            record('question_scored',ok=error is None,result_valid=valid,correct=row['correct'],question_type=q['type'],seconds=row['seconds'],condition=row['condition'])
    mcq=[r for r in results if r['type']=='mcq']
    save(target/'scores.json',{'planned':len(qs),'valid':sum(r['result_valid'] for r in results),'mcq_planned':len(mcq),
                             'mcq_correct':sum(r['correct'] for r in mcq),'accuracy':sum(r['correct'] for r in mcq)/len(mcq) if mcq else None,
                             'short_answer_scored':0,'short_answer_pending':sum(r['type']=='short' for r in results),
                             'ground_truth_supplied_to_model':False,'results':results})


def graph_check(video):
    from m3_repro.embeddings import ensure_graph_embedding
    import mmagent.videograph
    folder,out=folders(video);p=folder/'memory.pkl';begin=time.perf_counter()
    with p.open('rb') as f:graph=pickle.load(f)
    reload_seconds=time.perf_counter()-begin
    signature=ensure_graph_embedding(graph)
    counts=collections.Counter(n.type for n in graph.nodes.values())
    undirected=set();active=set();weights=[]
    for key,value in graph.edges.items():
        a,b=key
        weight=float(value) if isinstance(value,(int,float)) else float(value.get('weight',1)) if isinstance(value,dict) else float(getattr(value,'weight',1))
        weights.append(weight)
        if weight>0 and a in graph.nodes and b in graph.nodes:
            active.update((a,b));undirected.add(tuple(sorted((a,b))))
    vectors=collections.Counter(len(v) for n in graph.nodes.values() if n.type in ('episodic','semantic') for v in n.embeddings)
    planned=media_for(video)['actual_clips']
    graph_clips=sorted(int(c) for c in graph.text_nodes_by_clip)
    cached=sorted(int(p.name.split('_')[1]) for p in (folder/'intermediate_outputs').glob('clip_*_memories.json'))
    per_clip=[]
    for index in cached:
        value=json.loads((folder/'intermediate_outputs'/('clip_'+str(index)+'_memories.json')).read_text())
        per_clip.append({'clip_id':index,'episodic_count':len(value['episodic']),'semantic_count':len(value['semantic']),
                         'present_in_text_clip_index':index in graph_clips,'input_signature':value.get('input_signature')})
    complete=cached==list(range(planned)) and all(row['clip_id'] in graph_clips for row in per_clip if row['episodic_count']>0)
    checkpoints=[]
    for path in folder.glob('*checkpoint*'):
        if path.is_file():checkpoints.append({'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)})
    save(out/'graph_inspection.json',{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p),'reload_s':reload_seconds,
          'nodes':len(graph.nodes),'node_types':dict(counts),'directional_edge_entries':len(graph.edges),'unique_effective_undirected_edges':len(undirected),
          'effective_edge_definition':'positive weight with both endpoints present','isolated_nodes':len(graph.nodes)-len(active),
          'isolated_node_ratio':(len(graph.nodes)-len(active))/len(graph.nodes) if graph.nodes else None,
          'edge_weight_min':min(weights) if weights else None,'edge_weight_max':max(weights) if weights else None,
          'automatic_character_count':len(getattr(graph,'character_mappings',{})),'not_true_person_count':True,
          'text_vector_dimensions':dict(vectors),'embedding_signature':signature,'text_clips':graph_clips,
          'memory_cache_clips':cached,'per_clip_memories':per_clip,'planned_clips':planned,'all_clips_present':complete,'checkpoints':checkpoints,
          'build_progress':json.loads((folder/'build_progress.json').read_text())})
    if not complete:raise RuntimeError('Graph/cache full-coverage validation failed')


def child(stage,video,group):
    from m3_repro.cli import configure_process,main as cli
    configure_process();reservation(group)
    if stage in ('preprocess','memorize'):
        from m3_repro.cli import wait_for_idle_gpus
        wait_for_idle_gpus()
    from rebench_telemetry import seed_all,record,CONTEXT
    seed_all();folder,out=folders(video)
    if stage=='qa':evaluate(video);return
    if stage=='qa_nomemory':evaluate(video,True);return
    if stage=='reload':graph_check(video);return
    if stage=='memorize':
        from deployment.memory_repetition_guard import install_guard
        install_guard(record,CONTEXT,out/'generation_diagnostics')
    sys.argv=['m3_repro.cli',stage,'--resume']
    if stage=='prepare':sys.argv+=['--video',media_for(video)['path'],'--run-id',experiment_for(video),'--full-video']
    else:sys.argv+=['--data-file',str(folder/'data.jsonl')]
    raise SystemExit(cli())


def run_video(video,group):
    module=reservation(group);gpus=GROUPS[group]
    folder,out=folders(video)
    config=snapshot(video,group) if not out.exists() else json.loads((out/'config.json').read_text())
    assert config['gpu_uuids']==gpus
    video_start=now()
    try:
        for stage in ['prepare','preprocess','memorize','reload','qa']+(['qa_nomemory'] if video=='shawshank' else []):
            done=out/(stage+'.done.json')
            if done.exists() and json.loads(done.read_text())['exit_code']==0:continue
            selected=gpus[:1] if stage=='preprocess' else gpus if stage=='memorize' else []
            module.set_compute(gpus,False)
            if selected:module.set_compute(selected,True)
            for attempt in range(1,4):
                verify_frozen()
                env=environment(experiment_for(video),video,out,selected)
                env['M3_REBENCH_GROUP']=group
                result=run_program([sys.executable,'-u',str(__file__),'child',stage,video,group],env,out,stage,gpus,BASE/(group+'.status.json'))
                result['stage_attempt']=attempt;save(out/(stage+'.attempt'+str(attempt)+'.'+result['session_id']+'.json'),result)
                module.set_compute(gpus,False)
                if result['exit_code']==0:save(done,result);break
                if stage in ('qa','qa_nomemory'):raise RuntimeError(stage+' process failed; individual requests preserved, no automatic paid replay')
                if attempt==3:raise RuntimeError(stage+' failed three times; checkpoints and logs retained')
                if selected:module.set_compute(selected,True)
                time.sleep(5)
        save(out/'terminal.json',{'status':'complete','started_at_utc':video_start,'end_time_utc':now(),'group':group})
    except BaseException as exc:
        save(out/'terminal.json',{'status':'failed','error_type':type(exc).__name__,'error':str(exc),'started_at_utc':video_start,'end_time_utc':now(),'group':group})
        raise
    finally:
        module.set_compute(gpus,False)
        subprocess.run([sys.executable,str(CODE/'summarize_suite.py'),video],cwd=ROOT,env=environment(experiment_for(video),video,out,[]),check=False)


def claim_next(group):
    with (BASE/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        queue=json.loads((BASE/'queue.json').read_text())
        for item in queue['videos']:
            if item['status']=='pending':
                item.update(status='running',group=group,worker_pid=os.getpid(),claimed_at_utc=now());save(BASE/'queue.json',queue);return item['video']
    return None


def worker(group):
    lock=(BASE/(group+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while video:=claim_next(group):
        try:run_video(video,group);status='complete';error=None
        except BaseException as exc:status='failed';error=type(exc).__name__
        with (BASE/'queue.lock').open('a') as qlock:
            fcntl.flock(qlock,fcntl.LOCK_EX);queue=json.loads((BASE/'queue.json').read_text())
            next(q for q in queue['videos'] if q['video']==video).update(status=status,error_type=error,finished_at_utc=now());save(BASE/'queue.json',queue)
        if status=='failed':return 1
    return 0


def main():
    sys.path.insert(0,str(ROOT))
    mode=sys.argv[1]
    if mode=='child':return child(*sys.argv[2:])
    if mode=='worker':return worker(sys.argv[2])
    raise ValueError('Use child or worker')


if __name__=='__main__':raise SystemExit(main())
