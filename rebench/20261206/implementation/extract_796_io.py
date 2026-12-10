"""Read-only extraction of a bounded real I/O example. Does not run inference."""
import base64,collections,hashlib,json,math,pickle,subprocess,sys,wave
from io import BytesIO
from pathlib import Path
ROOT=Path('/home/liangh/Project-VideoMemory/zyy/m3-agent-repro')
RUN=ROOT/'output/runs/m3-rebench-20261206-796'
RESULT=ROOT/'output/experiment_results/m3-rebench-20261206-796/run-001'
read=lambda p:json.loads(p.read_text())

def summarize(x,depth=0):
    if isinstance(x,dict):return {k:summarize(v,depth+1) for k,v in x.items()}
    if isinstance(x,list):
        if len(x)>12 and all(isinstance(v,(int,float)) for v in x):return {'length':len(x),'first_8':x[:8],'l2_norm':math.sqrt(sum(v*v for v in x))}
        if all(isinstance(v,(int,float)) for v in x):return x
        return [summarize(v,depth+1) for v in x[:2]]+([{'omitted_records':len(x)-2}] if len(x)>2 else [])
    if isinstance(x,(bytes,str)) and len(x)>500:
        return {'encoding':'base64 or long payload','encoded_characters':len(x)}
    return x

class Shell:pass
class GraphReader(pickle.Unpickler):
    def find_class(self,module,name):
        if module.endswith('videograph') and name in ('VideoGraph','VideoGraph.Node'):return Shell
        return super().find_class(module,name)

def main():
    out={'input_manifest':read(RUN/'input_manifest.json')}
    probe='/NVME2/liangh/bin/ffprobe'
    # Use the configured ffprobe rather than an assumed global executable.
    sys.path.insert(0,str(ROOT))
    from m3_repro.config import load_config
    probe=str(Path(load_config()['paths']['ffmpeg_bin'])/'ffprobe')
    out['clip_0_probe']=json.loads(subprocess.check_output([probe,'-v','error','-show_entries','format=duration,size:stream=codec_name,width,height,sample_rate,channels,avg_frame_rate','-of','json',str(RUN/'clips/0.mp4')]))
    for name in ('clip_0_faces.json','clip_0_voices.json','clip_0_voices_asr.json','clip_0_memories.json'):
        d=read(RUN/'intermediate_outputs'/name)
        out[name]={'type':type(d).__name__,'length':len(d),'example':summarize(d)}
        if name=='clip_0_faces.json':
            out[name]['keys']=list(d[0]) if isinstance(d,list) and d else list(d)
            out[name]['cluster_counts']=dict(collections.Counter(str(x['cluster_id']) for x in d))
        if name=='clip_0_voices.json':
            out[name]['keys']=list(d[0]) if d else []
            if d:
                raw=base64.b64decode(d[0]['audio_segment'])
                with wave.open(BytesIO(raw)) as w:out[name]['first_segment_audio']={'channels':w.getnchannels(),'sample_rate':w.getframerate(),'sample_width':w.getsampwidth(),'frames':w.getnframes()}
    events=[]
    for line in (RESULT/'events.2656800.jsonl').open():
        e=json.loads(line)
        if str(e.get('unit_id'))=='0' and e.get('stage') in ('memory_input_preparation','memory_forward_components','memorization_inference'):
            events.append(e)
        if str(e.get('unit_id'))=='1':break
    out['first_memory_events']=events
    with (RUN/'memory.pkl').open('rb') as f:g=GraphReader(f).load()
    out['graph_fields']=list(vars(g))
    out['final_graph_clip0_nodes']=[{'id':nid,'type':g.nodes[nid].type,'metadata':summarize(g.nodes[nid].metadata),
          'vector_count':len(g.nodes[nid].embeddings),'vector0':summarize(g.nodes[nid].embeddings[0]) if g.nodes[nid].embeddings else None}
          for nid in g.text_nodes_by_clip[0][:2]]
    out['identity_nodes']=[{'id':nid,'type':node.type,'vector_count':len(node.embeddings),
        'vector0':summarize(node.embeddings[0]) if node.embeddings else None,'metadata':summarize(node.metadata)}
        for nid,node in g.nodes.items() if node.type in ('img','voice') and nid<4]
    out['character_mapping']=summarize(g.character_mappings)
    out['clip0_final_text_nodes']=len(g.text_nodes_by_clip[0])
    out['clip0_final_text_node_types']=dict(collections.Counter(g.nodes[nid].type for nid in g.text_nodes_by_clip[0]))
    out['first_clip_edges']=[{'nodes':list(pair),'weight':weight} for pair,weight in g.edges.items() if pair[0] in g.text_nodes_by_clip[0][:2]]
    print(json.dumps(out,ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
