import collections
import json
import os
import pickle
import sys
from rebench_common import ROOT,BASE,save,sha
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from m3_repro.embeddings import ensure_graph_embedding
from mmagent.videograph import VideoGraph


def main():
    rows=[]
    for name in ('796','830','lvbench','shawshank'):
        folder=ROOT/'output/runs'/('m3-rebench-preflight-20261206-'+name)
        out=BASE/'preflight'/name
        with (folder/'memory.pkl').open('rb') as f:graph=pickle.load(f)
        signature=ensure_graph_embedding(graph)
        events=[json.loads(l) for p in out.glob('events.*.jsonl') for l in p.read_text().splitlines()]
        inference=[e for e in events if e['stage']=='memorization_inference' and e.get('ok')]
        checks=[e for e in events if e['stage']=='token_observer_validation']
        assert inference and all(e.get('ok') for e in checks)
        assert all(e['observed_output_tokens']==e['output_tokens'] and e['ttft_model_s'] is not None and e['tpot_s'] is not None for e in inference)
        faces=json.loads((folder/'intermediate_outputs/clip_0_faces.json').read_text())
        voices=json.loads((folder/'intermediate_outputs/clip_0_voices.json').read_text())
        counts=collections.Counter(n.type for n in graph.nodes.values())
        rows.append({'video_id':name,'graph_sha256':sha(folder/'memory.pkl'),'nodes':len(graph.nodes),'types':dict(counts),
                     'embedding_signature':signature,'face_clusters':sorted(set(f['cluster_id'] for f in faces)),
                     'voice_segments':len(voices),'voice_asr':[v['asr'] for v in voices],
                     'success_attempts':len(inference),'ttft_model_s':[e['ttft_model_s'] for e in inference],
                     'tpot_s':[e['tpot_s'] for e in inference],'input_tokens':[e['input_tokens'] for e in inference],
                     'output_tokens':[e['output_tokens'] for e in inference],
                     'monitoring_incomplete':(out/'monitoring_incomplete.txt').exists()})
    save(BASE/'preflight/validation.json',{'status':'passed','rows':rows,'formal_cache_reuse':False,
         'initial_failed_load_session':'8eb4b7ef7ae04080a72ae4a41ae450ca; failed before generation; retained separately',
         'source_32_policy':'All clip IDs have baseline first in rebench v3; LVBench source interval 960–990s passed real preflight',
         'content_category_note':'voice ASR and face cluster counts retained; cluster labels are automatic, not ground-truth speaker/person annotations'})
    print(json.dumps([{k:v for k,v in r.items() if k not in ('voice_asr','embedding_signature')} for r in rows],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
