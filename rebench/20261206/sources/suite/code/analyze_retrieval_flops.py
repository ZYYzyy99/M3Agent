"""CPU similarity dot products from actual candidate IDs and query counts."""
import json
import os
import pickle
import sys
import numpy as np
from rebench_common import ROOT,BASE,save


def main():
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    import mmagent.videograph
    results=[]
    for video in ('796','830','lvbench','shawshank'):
        folder=ROOT/'output/runs'/('m3-rebench-20261206-'+video)
        out=ROOT/'output/experiment_results'/('m3-rebench-20261206-'+video)/'run-001'
        with (folder/'memory.pkl').open('rb') as f:graph=pickle.load(f)
        d=graph.text_embedding_signature['dimension'];attempts=[]
        for path in out.glob('events.*.jsonl'):
            for number,line in enumerate(path.read_text().splitlines(),1):
                event=json.loads(line)
                if event['stage']!='retrieval_ranking':continue
                nodes=[int(n) for n,s in event['ranked_nodes']];q=len(event['expanded_queries'])
                vectors=sum(len(graph.nodes[n].embeddings) for n in nodes)
                dtype=str(np.asarray([graph.nodes[n].embeddings for n in nodes]).dtype) if nodes else None
                attempts.append({'event_id':event['event_id'],'unit_id':event.get('unit_id'),'expanded_query_count':q,'candidate_node_count':len(nodes),
                     'candidate_vector_count':vectors,'dimension':d,'derived_numpy_candidate_dtype':dtype,
                     'dot_product_flops':2*q*vectors*d,'source_file':str(path),'source_line':number})
        results.append({'video_id':video,'calls':attempts,'dot_product_flops':sum(a['dot_product_flops'] for a in attempts)})
    save(BASE/'profiler/retrieval_dot_products.json',{'classification':'theoretical dot-product arithmetic from actual scored candidates, 1 MAC=2 FLOPs',
         'excluded':'Normalization, comparisons/reduction, sorting, graph/entity expansion, text backfill, model query encoding, Python and I/O; not complete retrieval or system FLOPs',
         'dtype_note':'Embedding model outputs FP32; NumPy containers follow the frozen existing code, which does not force a dtype. Derived candidate array dtype is recorded per call.',
         'results':results})


if __name__=='__main__':main()
