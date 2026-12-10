"""Verify actual counts, provenance and remaining metric gaps after execution."""
import json
import os
from pathlib import Path
import sys
import time
from rebench_common import ROOT,BASE,save,sha,now


def reject_constant(value):raise ValueError('Non-finite JSON constant: '+value)


def main():
    frozen=json.loads((BASE/'frozen.json').read_text());checks={};videos={}
    checks['frozen_source_hashes_unchanged']=all(sha(path)==digest for path,digest in frozen['files'].items())
    checks['audited_asset_stats_unchanged']=all(Path(r['path']).stat().st_size==r['bytes'] and Path(r['path']).stat().st_mtime_ns==r['mtime_ns'] for r in frozen['asset_file_stat_guard'])
    checks['question_source_hashes_unchanged']=all(sha(path)==digest for path,digest in frozen['question_files'].items())
    audit=json.loads((BASE/'environment_audit.json').read_text())
    checks['original_videos_sha256_unchanged']=all(sha(r['path'])==r['sha256'] for r in audit['media'])
    qplanned=qvalid=mcq=short=baseline=completed=planned=0
    summaries=[]
    for video in ('796','830','lvbench','shawshank'):
        experiment='m3-rebench-20261206-'+video
        folder=ROOT/'output/runs'/experiment;out=ROOT/'output/experiment_results'/experiment/'run-001'
        config=json.loads((out/'config.json').read_text());summary=json.loads((out/'summary.json').read_text());summaries.append(summary)
        manifest=json.loads((folder/'input_manifest.json').read_text());graph=json.loads((out/'graph_inspection.json').read_text())
        sample=json.loads((folder/'data.jsonl').read_text().strip())
        quality=json.loads((out/'qa/scores_canonical.json').read_text())
        rows=[json.loads(line) for path in out.glob('events.*.jsonl') for line in path.read_text().splitlines()]
        ids=[e['event_id'] for e in rows];canonical=[(e['stage'],e['request_id']) for e in rows if e.get('event_type')=='model_call_end' and e.get('request_id')]
        valid_tokens=[e for e in rows if e['stage']=='memorization_inference' and e.get('ok')]
        stages={e['stage'] for e in rows};cfgroot=str(folder)
        video_checks={'terminal_complete':summary['status']=='complete','counts_conserved':summary['counts']['conservation_pass'],
             'starts_from_zero_and_full_video':manifest['source_start_seconds']==0 and manifest['full_video'] is True,
             'new_run_paths_only':all(str(sample[key]).startswith(cfgroot+'/') for key in ('clip_path','intermediate_outputs','mem_path')),
             'all_clip_caches_present':graph['all_clips_present'],'graph_sha256_matches_reload_evidence':sha(folder/'memory.pkl')==graph['sha256'],
             'no_duplicate_event_ids':len(ids)==len(set(ids)),'one_canonical_end_per_physical_call':len(canonical)==len(set(canonical)),
             'returned_token_observer_checks':bool(valid_tokens) and all(e['observed_output_tokens']==e['output_tokens'] and e.get('token_observer_complete',True) and e.get('ttft_model_s') is not None for e in valid_tokens),
             'question_outputs_or_explicit_failure':all(r.get('answer') is not None or r.get('error_type') is not None or (r.get('trace') or {}).get('status')=='no_final_answer' for r in quality['results']),
             'resource_data_present':(out/'resources.jsonl').exists() and (out/'resources.jsonl').stat().st_size>0}
        videos[video]={'checks':video_checks,'planned_clips':summary['counts']['planned'],'successful_clips':summary['counts']['successful_unique'],
             'main_questions':quality['planned'],'valid_main_questions':quality['valid'],'monitoring_complete':summary['monitoring_complete'],
             'unknown_memory_attempts':summary['unclosed_generation_attempts'],'incomplete_span_count':len(summary['incomplete_spans']),
             'source_summary_sha256':sha(out/'summary.json'),'actual_returned_api_models':sorted({str(e.get('model')) for e in rows if e['stage']=='control' and e.get('ok')})}
        planned+=summary['counts']['planned'];completed+=summary['counts']['successful_unique'];qplanned+=quality['planned'];qvalid+=quality['valid'];mcq+=quality['mcq_planned'];short+=quality['short_answer_pending']
        if video=='shawshank':
            control=json.loads((out/'qa_nomemory/scores_canonical.json').read_text());baseline=control['planned']
            checks['no_memory_has_no_retrieved_content']=all(not step.get('retrieved_memories') for r in control['results'] for step in (r.get('trace') or {}).get('trace',[]))
    checks['expected_clip_counts']=planned==completed==635
    checks['expected_question_counts']=qplanned==45 and mcq==35 and short==10 and baseline==10
    checks['all_per_video_execution_checks']=all(all(item['checks'].values()) for item in videos.values())
    checks['no_invented_api_cost']=all(s['api_cost'] is None for s in summaries)
    metrics_complete=all(s['monitoring_complete'] and not s['unclosed_generation_attempts'] and not s['incomplete_spans'] for s in summaries)
    gaps={'final_graph_original_save_duration':{'value':None,'reason':'not_recorded','explanation':'Original final pickle write has no isolated formal timing span; outer stage and checkpoint/save/reload boundaries are retained.'},
          'full_graph_growth_curve':{'value':None,'reason':'not_recorded','explanation':'Final graph and current/previous checkpoints exist; full per-clip node/edge series was not appended.'},
          'pure_text_prefill_tokens_per_s':{'value':None,'reason':'not_recorded','explanation':'CUDA stream boundary intervals are not asserted to be an exact pure all-device prefill kernel window.'},
          'api_streaming_ttft':{'value':None,'reason':'not_recorded','explanation':'Non-streaming client retained; no paid repeat to obtain TTFT.'},
          'api_bill_cost':{'value':None,'reason':'unavailable'},'complete_system_flops':{'value':None,'reason':'unavailable','explanation':'Supported PyTorch operators and shape estimates do not cover all CTranslate2/ORT/VAD/CPU/remote work.'},
          'ASR_WER_speaker_DER_face_PR_semantic_accuracy':{'value':None,'reason':'unavailable','explanation':'No independent trustworthy labels.'},
          'short_answer_human_accuracy':{'value':None,'reason':'not_recorded','explanation':'10 answers pending human review.'},
          'full_run_variance_single_gpu_speedup_parallel_efficiency':{'value':None,'reason':'not_applicable','explanation':'n=1/video and no matched single-card control.'}}
    reservations={}
    for group,path in [('primary',ROOT/'output/runtime/gpu-reservation.json'),('secondary',BASE/'secondary/output/runtime/gpu-reservation.json')]:
        if not path.exists():continue
        r=json.loads(path.read_text());proc=Path('/proc')/str(r['pid'])/'cmdline'
        reservations[group]={'record':r,'live':proc.exists(),'fresh':time.time()-r.get('updated_at_unix',0)<20,
                             'project_script_verified':proc.exists() and b'hold_gpus.py' in proc.read_bytes()}
    result={'utc':now(),'execution_acceptance_pass':all(checks.values()),'all_metrics_complete':False,
            'core_raw_measurement_completeness':metrics_complete,'checks':checks,'videos':videos,
            'totals':{'planned_clips':planned,'successful_unique_clips':completed,'main_questions':qplanned,'valid_main_questions':qvalid,'main_mcq':mcq,'short_ungraded':short,'no_memory_questions':baseline},
            'metric_gaps':gaps,'gpu_reservations_at_verification':reservations,
            'formal_frozen_sha256':sha(BASE/'frozen.json'),'independent_profiler_status':json.loads((BASE/'profiler/terminal.json').read_text())['status']}
    save(BASE/'reports/verification.json',result)
    coverage=(BASE/'metrics_coverage.md').read_text()
    rows=[]
    for line in coverage.splitlines():
        if line.startswith('|') and line.endswith('|') and '未启动' in line:
            metric=line.split('|')[1]
            if '纯 Prefill' in metric:value='未测/not_recorded：保留边界，未冒称纯Prefill吞吐'
            elif 'API 流式' in metric:value='未测/not_recorded'
            elif 'API 费用' in metric:value='条件性缺测：null/unavailable'
            elif '简答、ASR' in metric:value='简答待人工；WER/DER/身份/语义无标注，未测'
            elif '图节点、边' in metric:value='最终结构/重载已核验；原始最终保存独立时长及完整增长曲线未测'
            elif '资源' in metric or 'CPU/RSS' in metric:value='已采样；完整性='+str(all(s['monitoring_complete'] for s in summaries))
            else:value='已有正式数据；来源及样本数见逐视频summary/原始事件'
            line=line.replace('未启动',value)
        if line.startswith('|FLOPs/') and '未开始' in line:line=line.replace('未开始','独立分析已执行；支持算子/理论量/未覆盖分列，不是完整系统FLOPs')
        rows.append(line)
    rows+=['','## 最终验收状态','',f'正式执行验收：{result["execution_acceptance_pass"]}；635段、45主问答与10对照的计数见verification.json。',
            f'核心原始采集完整性：{metrics_complete}。不宣称全部指标完整；最终保存独立时长、完整图增长曲线、纯Prefill吞吐等未测细项及条件性缺测已列明。',
            '原始失败/未知用量和未闭合span按实际保留；如果监控完整性为False，应以对应视频summary和sampling_errors判定缺口。']
    (BASE/'reports/metrics_coverage.md').write_text('\n'.join(rows),encoding='utf-8')
    (BASE/'metrics_coverage.md').write_text('\n'.join(rows),encoding='utf-8')
    print(json.dumps({'execution_acceptance_pass':result['execution_acceptance_pass'],'core_measurement_completeness':metrics_complete,'all_metrics_complete':False}))


if __name__=='__main__':main()
