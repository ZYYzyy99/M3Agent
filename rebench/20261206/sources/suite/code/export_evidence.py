"""Whitelist export of small evidence, never videos, weights or pickle graphs."""
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import sys
from rebench_common import ROOT,BASE,save,sha,now


def main():
    queue=json.loads((BASE/'queue.json').read_text())
    assert all(v['status']=='complete' for v in queue['videos'])
    sys.path.insert(0,str(ROOT))
    from m3_repro.config import load_config
    load_config()  # dotenv values remain in process memory, never exported.
    secrets=[value.encode() for key,value in os.environ.items() if any(tag in key.upper() for tag in ('API_KEY','ACCESS_TOKEN','SECRET','PASSWORD')) and len(value)>=12]
    selected={}
    def add(path,name):
        path=Path(path)
        if not path.is_file() or path.name.startswith('.env') or path.suffix in ('.mp4','.wav','.pkl','.bin','.safetensors','.ckpt','.onnx','.zip'):return
        if '..' in Path(name).parts or Path(name).is_absolute():raise ValueError('Unsafe archive name')
        selected[name]=path
    for path in BASE.iterdir():
        if path.suffix in ('.json','.md','.log'):add(path,'suite/'+path.name)
    for directory in ('code','preflight','overhead','validation_modules','profiler','reports'):
        for path in (BASE/directory).rglob('*'):
            if path.suffix in ('.py','.json','.jsonl','.md','.log','.png') and '__pycache__' not in path.parts:
                add(path,'suite/'+str(path.relative_to(BASE)).replace(os.sep,'/'))
    for directory in ('m3_repro','mmagent','m3_agent'):
        for path in (BASE/'before'/directory).rglob('*.py'):add(path,'suite/before/'+str(path.relative_to(BASE/'before')).replace(os.sep,'/'))
    for rel in ('configs/processing_config.json','configs/memory_config.json','deployment/memory_repetition_guard.py','deployment/assess_shawshank.py','git.diff'):
        add(BASE/'before'/rel,'suite/before/'+rel)
    for row in json.loads((BASE/'asset_audit.json').read_text())['files']:
        path=Path(row['path'])
        if path.name in ('config.json','preprocessor_config.json','config.yaml','generation_config.json','m3-model-manifest.json'):
            add(path,'model_metadata/'+str(path).lstrip('/'))
    large=[]
    for video in ('796','830','lvbench','shawshank'):
        experiment='m3-rebench-20261206-'+video
        folder=ROOT/'output/runs'/experiment;out=ROOT/'output/experiment_results'/experiment/'run-001'
        for path in out.rglob('*'):
            if path.suffix in ('.json','.jsonl','.md','.log','.png') and path.name!='events.jsonl':
                add(path,'server_snapshot/'+str(path.relative_to(ROOT)).replace(os.sep,'/'))
        for path in folder.rglob('*'):
            if not path.is_file():continue
            if path.suffix in ('.pkl','.mp4','.wav') or path.name.endswith(('_faces.json','_voices.json')):
                large.append({'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path),'mtime_ns':path.stat().st_mtime_ns})
            if path.parent==folder and path.suffix in ('.json','.jsonl'):
                add(path,'server_snapshot/'+str(path.relative_to(ROOT)).replace(os.sep,'/'))
            if path.name.endswith(('_memories.json','_voices_asr.json','_voices_asr_diagnostics.json')):
                add(path,'server_snapshot/'+str(path.relative_to(ROOT)).replace(os.sep,'/'))
    save(BASE/'large_server_artifacts.json',{'utc':now(),'files':large,'bytes':sum(r['bytes'] for r in large),'not_downloaded':True})
    add(BASE/'large_server_artifacts.json','suite/large_server_artifacts.json')
    archive=BASE/'evidence-export.tar.gz';manifest=[]
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        for name,path in sorted(selected.items()):
            data=path.read_bytes();original_hash=hashlib.sha256(data).hexdigest();replacements=0
            if path.suffix!='.png':
                for secret in secrets:
                    n=data.count(secret)
                    if n:data=data.replace(secret,b'[REDACTED]');replacements+=n
            info=tarfile.TarInfo(name);info.size=len(data);info.mtime=int(path.stat().st_mtime)
            tar.addfile(info,io.BytesIO(data))
            manifest.append({'archive_path':name,'server_source':str(path),'source_sha256':original_hash,'export_sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),'redacted_occurrences':replacements})
        data=json.dumps({'utc':now(),'files':manifest,'videos_weights_and_pickle_graphs_exported':False},ensure_ascii=False,indent=2,allow_nan=False).encode()
        info=tarfile.TarInfo('export_manifest.json');info.size=len(data);tar.addfile(info,io.BytesIO(data))
    record={'path':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'files':len(manifest),'redacted_occurrences':sum(r['redacted_occurrences'] for r in manifest)}
    save(BASE/'export_status.json',record);print(json.dumps(record))


if __name__=='__main__':main()
