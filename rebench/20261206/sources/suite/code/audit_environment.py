import json, pathlib, subprocess, hashlib, datetime, math, os
root=pathlib.Path('/home/liangh/Project-VideoMemory/zyy/m3-agent-repro')
out=root/'output/rebench/m3-rebench-20261206'
out.mkdir(parents=True,exist_ok=False)
def cmd(a):
 p=subprocess.run(a,text=True,capture_output=True);return {'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
r={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'root':str(root),'gpu':cmd(['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total,memory.used,utilization.gpu','--format=csv']),'processes':cmd(['ps','-o','pid,ppid,lstart,etime,args','-p','935065,935164,1106848,1106849,1106398,49244']),'git_status':cmd(['git','-C',str(root),'status','--short']),'commit':cmd(['git','-C',str(root),'rev-parse','HEAD']),'cpu':cmd(['lscpu']),'memory':pathlib.Path('/proc/meminfo').read_text(),'media':[],'instructions':{}}
for p in [pathlib.Path('/AGENTS.md'),*[(p/'AGENTS.md') for p in reversed(list(root.parents))],root/'AGENTS.md',*root.glob('deployment/**/AGENTS.md'),*root.glob('m3_repro/**/AGENTS.md')]:
 if p.is_file():r['instructions'][str(p)]=p.read_text()
ff='/NVME2/liangh/tools/ffmpeg/bin/ffprobe'
for name,s,n in [('796','/NVME2/liangh/datasets/zyy/Video-MME/videos/_eJsOYC8SVU.mp4',120),('830','/NVME2/liangh/datasets/zyy/Video-MME/videos/yG0W82PGAcQ.mp4',119),('lvbench','/NVME2/liangh/datasets/zyy/LVBench/videos/vHlSoxg8WHo.mp4',110),('shawshank','/NVME2/liangh/datasets/zyy/m3-agent/shawshank-1994/The.Shawshank.Redemption.1994.REMASTERED.720p.BluRay.H264.AAC-RARBG.mp4',286)]:
 p=pathlib.Path(s);m={'video_id':name,'path':s,'exists':p.is_file(),'expected_clips':n}
 if p.is_file():
  m.update(bytes=p.stat().st_size,sha256=sha(p));q=cmd([ff,'-v','error','-show_format','-show_streams','-of','json',s]);m['ffprobe']=json.loads(q['stdout']) if q['exit_code']==0 else q;m['actual_clips']=math.ceil(float(m['ffprobe']['format']['duration'])/30)
 r['media'].append(m)
r['files']={}
for folder in ('m3_repro','mmagent','m3_agent','deployment','tests','configs','data/assessments'):
 for p in (root/folder).rglob('*'):
  if p.is_file() and (p.suffix in ('.py','.md') or str(p.relative_to(root)) in ['configs/processing_config.json','configs/memory_config.json','data/assessments/shawshank_custom_v1/questions.json']):
   rel=p.relative_to(root);r['files'][str(rel)]={'sha256':sha(p),'bytes':p.stat().st_size};t=out/'before'/rel;t.parent.mkdir(parents=True,exist_ok=True);t.write_bytes(p.read_bytes())
(out/'environment_audit.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
(out/'before/git.diff').write_text(cmd(['git','-C',str(root),'diff','--','.gitignore','README.md','configs/processing_config.json','m3_agent','mmagent'])['stdout'])
print(json.dumps({'out':str(out),'media':[{k:v for k,v in m.items() if k!='ffprobe'} for m in r['media']],'instructions':r['instructions'],'snapshot_files':len(r['files'])},ensure_ascii=False))
