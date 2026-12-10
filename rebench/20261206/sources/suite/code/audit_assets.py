import collections
import json
import math
import struct
import sys
from pathlib import Path
from rebench_common import ROOT,BASE,sha,save,now
sys.path.insert(0,str(ROOT))
from m3_repro.config import load_config


def tensor_header(path):
    with path.open('rb') as f:
        length=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(length))
    tensors={k:v for k,v in header.items() if k!='__metadata__'}
    groups=collections.Counter()
    dtypes=collections.Counter()
    for key,v in tensors.items():
        count=math.prod(v['shape']);groups[key.split('.')[0]]+=count;dtypes[v['dtype']]+=count
    return {'checkpoint_tensor_elements':sum(groups.values()),'by_prefix':dict(groups),'stored_dtype_elements':dict(dtypes),'tensor_count':len(tensors),
            'scope':'checkpoint stored tensors; includes any buffers/constants present; not an exact trainable-parameter count'}


def main():
    cfg=load_config();old=json.loads((ROOT/'output/runtime/model_manifest.json').read_text())
    expected={r['path']:r['sha256'] for r in old.get('shards',[])+old.get('assets',[]) if r.get('sha256')}
    paths=[]
    for directory in [cfg['memory']['checkpoint'],cfg['embedding']['checkpoint'],*[cfg['asr']['whisperx'][k] for k in ('checkpoint','alignment_checkpoint','diarization_checkpoint')],str(Path(cfg['paths']['insightface_root'])/'models/buffalo_l')]:
        paths.extend(p for p in Path(directory).rglob('*') if p.is_file() and p.suffix in ('.safetensors','.bin','.ckpt','.onnx','.json','.yaml') and '.cache' not in p.parts and not p.name.endswith('.ranges.json'))
    paths.append(Path(cfg['paths']['speaker_checkpoint']))
    rows=[]
    for path in sorted(set(paths)):
        row={'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path),'mtime_ns':path.stat().st_mtime_ns}
        if str(path) in expected:
            row['matches_deployment_manifest']=row['sha256']==expected[str(path)]
            if not row['matches_deployment_manifest']:raise RuntimeError('Weight hash changed: '+str(path))
        if path.suffix=='.safetensors':row['tensors']=tensor_header(path)
        if path.suffix=='.onnx':
            import onnx
            model=onnx.load(str(path));row['onnx_initializer_elements']=sum(math.prod(t.dims) for t in model.graph.initializer)
            row['initializer_scope']='ONNX initializers including constants; not exact trainable parameter count'
        rows.append(row)
    save(BASE/'asset_audit.json',{'utc':now(),'status':'verified','files':rows,'memory_repository':old['memorization_repo'],'memory_revision':old['revision'],'deployment_model_manifest_sha256':sha(ROOT/'output/runtime/model_manifest.json')})
    print(json.dumps({'status':'verified','files':len(rows),'bytes':sum(r['bytes'] for r in rows),'all_known_deployment_hashes_match':True}))


if __name__=='__main__':main()
