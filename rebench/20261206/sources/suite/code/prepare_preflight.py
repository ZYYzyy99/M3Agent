import os,sys,json,subprocess,uuid,pathlib,datetime
root=pathlib.Path('/home/liangh/Project-VideoMemory/zyy/m3-agent-repro')
base=root/'output/rebench/m3-rebench-20261206'; code=base/'code'
audit=json.loads((base/'environment_audit.json').read_text())
results=[]
for media,start in zip(audit['media'],[60,120,960,300]):
 name=media['video_id']; run='m3-rebench-preflight-20261206-'+name
 out=base/'preflight'/name;out.mkdir(parents=True,exist_ok=True)
 env=dict(os.environ,M3_REBENCH_ACTIVE='1',M3_REBENCH_CODE=str(code),PYTHONPATH=str(code)+os.pathsep+str(root),M3_REBENCH_SUITE='m3-rebench-20261206',M3_REBENCH_EXPERIMENT=run,M3_REBENCH_SESSION=uuid.uuid4().hex,M3_REBENCH_VIDEO=name,M3_REBENCH_EVENTS=str(out),CUDA_VISIBLE_DEVICES='')
 args=[sys.executable,'-m','m3_repro.cli','prepare','--video',media['path'],'--run-id',run,'--start',str(start),'--duration','30']
 with (out/'prepare.log').open('w') as f:p=subprocess.run(args,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
 result={'video_id':name,'run':run,'source_start_s':start,'duration_s':30,'stage':'prepare','exit_code':p.returncode,'full_preflight_status':'pending_gpu','formal_cache_reuse_allowed':False,'data_file':str(root/'output/runs'/run/'data.jsonl')}
 (out/'status.json').write_text(json.dumps(result,indent=2));results.append(result)
print(json.dumps(results,indent=2))
(base/'preflight/prepare_results.json').write_text(json.dumps(results,indent=2))
