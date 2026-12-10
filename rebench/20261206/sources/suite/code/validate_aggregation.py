import sys,pathlib,json,tempfile,os
root=pathlib.Path('/home/liangh/Project-VideoMemory/zyy/m3-agent-repro');base=root/'output/rebench/m3-rebench-20261206';sys.path.insert(0,str(base/'code'))
import summarize_suite as s
fake=base/'validation_aggregation';out=fake/'output/experiment_results/m3-rebench-20261206-796/run-001';out.mkdir(parents=True,exist_ok=True)
folder=fake/'output/runs/m3-rebench-20261206-796';folder.parent.mkdir(parents=True,exist_ok=True)
if not folder.exists():folder.symlink_to(root/'output/runs/m3-rebench-preflight-20261206-796',target_is_directory=True)
for p in (base/'preflight/796').glob('events.*.jsonl'):
 target=out/p.name
 if not target.exists():target.symlink_to(p)
(out/'config.json').write_text(json.dumps({'input':{'ffprobe':{'format':{'duration':'30'}},'actual_clips':1},'gpu_group':'primary','gpu_uuids':['GPU-d7ce969b-ef5d-46ee-0137-55f2412435cc','GPU-82cd5a7f-7a07-fd45-6081-1d6aa2191dab']}))
(out/'terminal.json').write_text(json.dumps({'status':'complete','fixture_not_formal':True}))
s.ROOT=fake
summary=s.summarize('796')
assert summary['counts']['successful_unique']==1 and summary['counts']['conservation_pass']
assert summary['memory_latency']['returned']['ttft_model_s']['n']==1
assert summary['memory_local_tokens']['output_tokens']['known_sum']==969
(base/'validation_aggregation/status.json').write_text(json.dumps({'status':'passed','source':'derived integration fixture from real preflight records; not formal results','unknown_load_attempt_preserved':summary['unclosed_generation_attempts']}))
print('aggregation integration passed')
