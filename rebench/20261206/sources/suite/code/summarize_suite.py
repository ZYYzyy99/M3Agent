"""Derived statistics only. Raw append-only event files remain authoritative."""
import collections
import datetime
import json
import math
from pathlib import Path
import re
import sys
from rebench_common import ROOT,BASE,save,sha
from rebench_telemetry import merge_events,nearest_rank


def read(path,default=None):return json.loads(Path(path).read_text()) if Path(path).exists() else default


def rows(path):return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if Path(path).exists() else []


def distribution(values):
    values=[v for v in values if v is not None and math.isfinite(v)]
    return {'n':len(values),'sum':sum(values) if values else None,'p50':nearest_rank(values,.5),'p95':nearest_rank(values,.95),'algorithm':'nearest rank ceil(p*n)'}


def known_sum(events,key):
    values=[e[key] for e in events if e.get(key) is not None]
    return {'known_sum':sum(values) if values else None,'known_n':len(values),'unknown_n':len(events)-len(values),'complete':bool(events) and len(values)==len(events)}


def retrieval_quality(question,ranking_events,duration):
    reference=question.get('time_reference')
    if not reference:return {'Hit@K':None,'Recall@K':None,'MRR':None,'reason':'unavailable; no relevant-clip/time-interval labels'}
    def seconds(t):
        value=0
        for part in t.split(':'):value=value*60+int(part)
        return value
    intervals=[(seconds(a),seconds(b)) for a,b in re.findall(r'(\d{1,2}:\d{2}(?::\d{2})?)\s*[-–]\s*(\d{1,2}:\d{2}(?::\d{2})?)',reference)]
    if not intervals:return {'Hit@K':None,'Recall@K':None,'MRR':None,'reason':'unavailable; time_reference format not mapped','original':reference}
    relevant={i for i in range(math.ceil(duration/30)) if any(i*30<end and min((i+1)*30,duration)>start for start,end in intervals)}
    per_round=[];union={k:set() for k in (1,2,5)}
    for event in ranking_events:
        ranked=[int(k) for k,v in sorted(event.get('clip_scores',{}).items(),key=lambda x:float(x[1]),reverse=True)]
        reciprocal=next((1/(i+1) for i,clip in enumerate(ranked) if clip in relevant),0.)
        measures={}
        for k in union:
            chosen=set(ranked[:k]);union[k].update(chosen)
            measures[str(k)]={'hit':int(bool(chosen&relevant)),'recall':len(chosen&relevant)/len(relevant) if relevant else None}
        per_round.append({'event_id':event['event_id'],'MRR':reciprocal,'metrics_by_k':measures})
    return {'relevant_clips':sorted(relevant),'intervals_seconds':intervals,'mapping':'positive temporal overlap; source starts at zero; clip ranking deduplicated; K=1,2,5; all candidates ranked before selection threshold',
            'rounds':per_round,'multi_round_union':{str(k):{'hit':int(bool(selected&relevant)),'recall':len(selected&relevant)/len(relevant) if relevant else None} for k,selected in union.items()}}


def summarize(video):
    experiment='m3-rebench-20261206-'+video
    folder=ROOT/'output/runs'/experiment;out=ROOT/'output/experiment_results'/experiment/'run-001'
    cfg=read(out/'config.json');events=merge_events(out)
    (out/'events.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False,allow_nan=False)+'\n' for e in events))
    pipeline=[e for e in rows(out/'pipeline_events.jsonl') if e['event_type']=='pipeline_stage_end']
    terminal=read(out/'terminal.json',{'status':'running'})
    progress={stage:read(folder/name,{}) for stage,name in [('prepare','prepare_progress.json'),('preprocess','preprocess_progress.json'),('memorize','build_progress.json')]}
    duration=float(cfg['input']['ffprobe']['format']['duration']);planned=cfg['input']['actual_clips']
    completed=progress['memorize'].get('completed_clips',0)
    starts=[e for e in events if e['stage']=='memory_generation' and e.get('event_type')=='span_start']
    started={int(e.get('clip_id',e['unit_id'])) for e in starts if e.get('clip_id',e.get('unit_id')) is not None}
    failing=started-set(range(completed))
    final_failed=len(failing) if terminal['status']=='failed' else 0
    not_started=planned-completed-final_failed
    counts={'planned':planned,'successful_unique':completed,'final_failed':final_failed,'aborted':0,'not_started':not_started,
            'completion_rate':completed/planned,'final_failure_rate':final_failed/(completed+final_failed) if completed+final_failed else None,
            'conservation_pass':completed+final_failed+not_started==planned}
    memory=[e for e in events if e['stage']=='memorization_inference']
    returned=[e for e in memory if e.get('ok')]
    accepted=[e for e in events if e['stage']=='memory_decoding_accepted']
    policies=[e for e in events if e['stage']=='memory_decoding_policy']
    bycall=collections.defaultdict(list)
    for e in policies:bycall[e.get('call_id') or ('unit:'+str(e['unit_id']))].append(e)
    base_units={e['unit_id'] for e in policies if e['strategy']=='baseline'}
    base_success={e['unit_id'] for e in accepted if e['strategy']=='baseline'}
    recovery_units={e['unit_id'] for e in policies if e['strategy']!='baseline'}
    recovery_success={e['unit_id'] for e in accepted if e['strategy']!='baseline'}
    first_by_session={}
    for e in sorted(memory,key=lambda x:x['end_time_utc']):first_by_session.setdefault((e['session_id'],e['pid']),e['event_id'])
    subsets={'all_attempts':memory,'returned':returned,'failed':[e for e in memory if e.get('ok') is False],
             'baseline':[e for e in memory if e.get('strategy')=='baseline'],'recovery':[e for e in memory if e.get('strategy')!='baseline'],
             'first_after_load':[e for e in memory if e['event_id'] in first_by_session.values()],
             'resident':[e for e in memory if e['event_id'] not in first_by_session.values()]}
    accepted_requests={e.get('request_id') for e in accepted}
    subsets['schema_accepted']=[e for e in memory if e.get('request_id') in accepted_requests]
    subsets['returned_invalid_json']=[e for e in returned if e.get('request_id') not in accepted_requests]
    metrics=('seconds','ttft_request_s','ttft_model_s','tpot_s','decode_tokens_per_s','output_tokens_per_call_s')
    latency={name:{key:distribution(e.get(key) for e in subset) for key in metrics} for name,subset in subsets.items()}
    valid_tpot=[e for e in memory if e.get('observed_output_tokens',0)>=2 and e.get('t_first') is not None and e.get('t_last') is not None]
    follow_tokens=sum(e['observed_output_tokens']-1 for e in valid_tpot)
    decode_time=sum(e['t_last']-e['t_first'] for e in valid_tpot)
    api=[e for e in events if e['stage']=='control'];embedding=[e for e in events if e['stage']=='embedding']
    api_by_call=collections.Counter(e.get('call_id') for e in api)
    api_usage={key:{'known_sum':sum(e['usage'][key] for e in api if (e.get('usage') or {}).get(key) is not None),
                    'unknown_requests':sum((e.get('usage') or {}).get(key) is None for e in api)} for key in ('prompt_tokens','completion_tokens','total_tokens')}
    api_usage_conditions={condition:{'requests':len(subset),'usage':{key:known_sum([e.get('usage') or {} for e in subset],key) for key in ('prompt_tokens','completion_tokens','total_tokens')}}
                          for condition in ('memory','no_memory') if (subset:=[e for e in api if e.get('condition')==condition])}
    phases=collections.defaultdict(float)
    for e in pipeline:phases[e['stage']]+=e['seconds']
    graph=read(out/'graph_inspection.json')
    quality=read(out/'qa/scores_canonical.json') or read(out/'qa/scores.json')
    control=read(out/'qa_nomemory/scores_canonical.json') or read(out/'qa_nomemory/scores.json')
    qdetails=quality.get('results',[]) if quality else []
    evidence={q['id']:retrieval_quality(q,[e for e in events if e['stage']=='retrieval_ranking' and e.get('unit_id')==q['id']],duration) for q in qdetails}
    save(out/'retrieval_quality.json',evidence)
    resources=rows(out/'resources.jsonl');valid=[r for r in resources if r.get('gpus')];devices={}
    for device in cfg['gpu_uuids']:
        samples=[(r,next(g for g in r['gpus'] if g['uuid']==device)) for r in valid if any(g['uuid']==device for g in r['gpus'])]
        weights=[samples[i+1][0]['monotonic_s']-r['monotonic_s'] if i+1<len(samples) and samples[i+1][0]['session_id']==r['session_id'] else 0 for i,(r,g) in enumerate(samples)]
        weights=[v if 0<=v<=15 else 0 for v in weights];covered=sum(weights)
        devices[device]={'sampled_whole_card_peak_mib':max((g['memory_used_mib'] for r,g in samples),default=None),
                         'time_weighted_utilization_percent':sum(w*g['utilization_percent'] for w,(r,g) in zip(weights,samples))/covered if covered else None,
                         'covered_seconds':covered,'scope':'whole card incl holder; gaps >15s and different sessions excluded; sampled peak, not instantaneous'}
    stage_stats={}
    for stage in sorted({e['stage'] for e in events if e.get('duration_s') is not None}):
        stage_stats[stage]=distribution(e['duration_s'] for e in events if e['stage']==stage and e.get('duration_s') is not None)
    frame_stats={}
    for stage in ('preprocess','memorize'):
        unique={}
        for event in events:
            if event['stage']=='sampled_frames' and event.get('pipeline_stage')==stage:
                unique[event.get('unit_id')]=max(unique.get(event.get('unit_id'),0),event['unique_frames_in_clip'])
        frame_stats[stage]={'unique_face_sampling_frames':sum(unique.values()) if unique else None,'measured_clips':len(unique),
                            'fps':sum(unique.values())/phases[stage] if unique and phases[stage] else None,
                            'scope':'unique source clip/frame positions within this stage at the frozen face sampling rate; retries deduplicated, Qwen video encoder frames separate'}
    unknown_memory=[e for e in policies if not any(m.get('request_id')==e.get('request_id') for m in memory)]
    tokens={key:known_sum(memory,key) for key in ('input_tokens','output_tokens','total_tokens')}
    summary={'schema_version':2,'experiment_id':experiment,'run_id':'run-001','status':terminal['status'],'n_full_runs':1,
             'gpu_group':cfg['gpu_group'],'gpu_uuids':cfg['gpu_uuids'],'media_seconds':duration,'counts':counts,'progress':progress,
             'outer_stage_execution_seconds':dict(phases),'pipeline_execution_seconds':sum(phases.values()),
             'ingest_execution_seconds':sum(phases[s] for s in ('prepare','preprocess','memorize')),
             'stage_rtf':{k:v/duration for k,v in phases.items()},'ingest_rtf':sum(phases[s] for s in ('prepare','preprocess','memorize'))/duration,
             'successful_clips_per_ingest_second':completed/sum(phases[s] for s in ('prepare','preprocess','memorize')) if sum(phases[s] for s in ('prepare','preprocess','memorize')) else None,
             'module_work_distributions':stage_stats,'memory_latency':latency,'memory_local_tokens':tokens,
             'weighted_tpot_s':decode_time/follow_tokens if follow_tokens else None,'weighted_tpot_formula':'sum(t_last-t_first)/sum(N_observed-1), N_observed>=2',
             'memory_retry_count':sum(max(len(v)-1,0) for v in bycall.values()),'generation_attempts':len(policies),'returned_generation_attempts':len(returned),
             'unclosed_generation_attempts':len(unknown_memory),'unknown_attempt_usage_complete':not unknown_memory,
             'json_valid_return_rate':len(accepted)/len(returned) if returned else None,
             'base_success_rate':len(base_success)/len(base_units) if base_units else None,
             'recovery_success_rate':len(recovery_success)/len(recovery_units) if recovery_units else None,
             'api_requests':len(api),'api_failed_attempts':sum(e.get('ok') is False for e in api),'api_retries':sum(max(n-1,0) for n in api_by_call.values()),
             'api_usage':api_usage,'api_usage_by_condition':api_usage_conditions,
             'api_cost':None,'api_cost_reason':'unavailable; no actual bill or verified versioned pricing table; local tokens not billed as API',
             'asr_selected_segment_tokens':known_sum([e for e in events if e['stage']=='asr'],'whisper_segment_output_tokens'),
             'asr_token_scope':'tokens exported for selected segments across actual ASR attempts; not all beam hypotheses and not memory tokens',
             'embedding_document_tokens':known_sum([e for e in embedding if e.get('role')=='document'],'local_input_tokens'),
             'embedding_query_tokens':known_sum([e for e in embedding if e.get('role')=='query'],'local_input_tokens'),
             'memory_tokens_per_media_minute':{key:tokens[key]['known_sum']/(duration/60) if tokens[key]['known_sum'] is not None else None for key in tokens},
             'gpu_resources':devices,'process_tree_rss_sampled_peak_bytes':max((r['process_tree_rss_bytes'] for r in valid),default=None),
             'model_process_gpu_sampled_peak_mib':{u:max((sum(a['used_memory_mib'] for a in r.get('gpu_processes',[]) if a['uuid']==u and a['belongs_to_model_tree'] and a['used_memory_mib'] is not None) for r in valid),default=None) for u in cfg['gpu_uuids']},
             'non_model_process_gpu_sampled_peak_mib':{u:max((sum(a['used_memory_mib'] for a in r.get('gpu_processes',[]) if a['uuid']==u and not a['belongs_to_model_tree'] and a['used_memory_mib'] is not None) for r in valid),default=None) for u in cfg['gpu_uuids']},
             'unique_face_sampling_frame_throughput':frame_stats,
             'process_tree_pss_sampled_peak_bytes':max((r['process_tree_pss_bytes'] for r in valid if r.get('process_tree_pss_bytes') is not None),default=None),
             'resource_sampling_errors':len(rows(out/'sampling_errors.jsonl')),'monitoring_complete':not (out/'monitoring_incomplete.txt').exists() and not rows(out/'sampling_errors.jsonl'),
             'pytorch_peaks':{key:{str(i):max((e.get(key,{}).get(str(i),0) for e in memory),default=0) or None for i in range(len(cfg['gpu_uuids']))} for key in ('peak_allocated_bytes','peak_reserved_bytes')},
             'graph':graph,'quality':{k:v for k,v in quality.items() if k!='results'} if quality else None,
             'no_memory_quality':{k:v for k,v in control.items() if k!='results'} if control else None,
             'counting_note':'Nested module work is not added to outer stage time; successful units counted once; stage failures can include committed clips',
             'limitations':{'complete_run_variance':None,'speedup_vs_single_gpu':None,'ASR_WER':None,'speaker_DER':None,'face_precision_recall':None,'semantic_accuracy':None},
             'raw_event_count':len(events),'source_event_files':{p.name:sha(p) for p in out.glob('events.*.jsonl')}}
    asr_attempts=[]
    for path in (folder/'intermediate_outputs').glob('clip_*_voices_asr_diagnostics.json'):
        audit=read(path,{})
        for index,attempt in enumerate(audit.get('attempts',[]),1):
            asr_attempts.append({'source_file':str(path),'attempt':index,'audio_seconds':audit.get('audio_seconds'),
                                 'selected_segment_tokens':attempt.get('whisper_segment_output_tokens'),'status':'failed' if attempt.get('error') else 'returned',
                                 'vad_filter':attempt.get('vad_filter'),'word_timestamps':attempt.get('word_timestamps')})
    summary['asr_attempt_tokens_from_diagnostics']=known_sum(asr_attempts,'selected_segment_tokens')
    summary['asr_token_scope']='Parent exported final-result usage and diagnostic all-attempt selected-segment usage are alternative views, never added together; neither includes every beam hypothesis'
    save(out/'asr_attempts.json',asr_attempts)
    starts_by_id={e['span_id']:e for e in events if e.get('event_type')=='span_start' and e.get('span_id')}
    ended={e['span_id'] for e in events if e.get('event_type') in ('span_end','model_call_end') and e.get('span_id')}
    summary['incomplete_spans']=[{k:e.get(k) for k in ('span_id','stage','session_id','unit_id','end_time_utc')} for key,e in starts_by_id.items() if key not in ended]
    loads=[e for e in events if e['stage']=='memory_model_load']
    summary['cold_load_to_first_token']=[{'session_id':load['session_id'],'model_load_s':load.get('seconds'),
           'model_load_start_to_first_token_s':first['t_first']-(load['monotonic_s']-load['seconds']),
           'scope':'same-process monotonic model-load start through first observed token; excludes earlier Python/import/cache/identity work'}
          for load in loads if load.get('seconds') is not None
          if (first:=next((e for e in memory if e['session_id']==load['session_id'] and e['pid']==load['pid'] and e.get('t_first') is not None),None)) is not None]
    if pipeline:
        first=min(datetime.datetime.fromisoformat(e['start_time_utc']) for e in pipeline)
        last=max(datetime.datetime.fromisoformat(e['end_time_utc']) for e in pipeline)
        summary['first_stage_start_to_last_stage_end_s']=(last-first).total_seconds()
        monotonic_window=max(e['monotonic_start_s']+e['seconds'] for e in pipeline)-min(e['monotonic_start_s'] for e in pipeline)
        summary['first_stage_start_to_last_stage_end_monotonic_s']=monotonic_window
        summary['outside_stage_waits_s']=monotonic_window-sum(phases.values())
        summary['calendar_vs_monotonic_window_delta_s']=summary['first_stage_start_to_last_stage_end_s']-monotonic_window
    save(out/'summary.json',summary)
    compact=[{k:e.get(k) for k in ('event_id','session_id','unit_id','call_id','request_id','attempt','strategy','ok','seconds','input_tokens','output_tokens','ttft_request_s','ttft_model_s','tpot_s','observed_output_tokens')} for e in memory]
    save(out/'generation_attempts.json',compact)
    lines=['# '+experiment,'',f'状态：{summary["status"]}；唯一完成片段 {completed}/{planned}；完整视频运行次数 n=1。',
           f'GPU 组：{cfg["gpu_group"]}；UUID：{cfg["gpu_uuids"]}。',
           '外层阶段含加载、I/O、失败重试；模块嵌套时间不相加。', '', '|阶段|累计实际秒|RTF|','|---|---:|---:|']
    lines += [f'|{k}|{v:.3f}|{v/duration:.5f}|' for k,v in phases.items()]
    lines += ['',f'问答：{summary["quality"]}',f'无记忆对照：{summary["no_memory_quality"]}',
              f'基础成功率：{summary["base_success_rate"]}；恢复成功率：{summary["recovery_success_rate"]}；返回 JSON 有效率：{summary["json_valid_return_rate"]}。',
              f'按后续 Token 数加权的 TPOT：{summary["weighted_tpot_s"]} 秒/Token。',
              '完整逐请求分布、资源口径、已知用量与未知项见 summary.json；逐请求标识见 generation_attempts.json；原始事件可由 summarize_suite.py 重建。',
              'API 费用未知。简答待人工评审。ASR/身份/语义准确率无独立标注，不以 JSON 有效率代替。']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'video':video,'status':summary['status'],'clips':completed,'planned':planned,'api_requests':len(api)}))
    return summary


if __name__=='__main__':
    for video in sys.argv[1:] or ['796','830','lvbench','shawshank']:
        summarize(video)
