"""Offline historical-rule scoring and extended graph inspection; no API calls."""
import collections
import json
import os
import pickle
import re
import sys
from rebench_common import ROOT,BASE,save,sha


def score(video,out,condition):
    from deployment.assess_shawshank import parse_choice
    source=out/condition/'scores.json'
    if not source.exists():return
    raw=json.loads(source.read_text());results=[]
    for row in raw['results']:
        item=dict(row);answer=row.get('answer');pred=None
        if row['type']=='mcq' and (row.get('trace') or {}).get('status')=='answered':
            if video=='shawshank':pred=parse_choice(answer,row['options'])
            elif answer is not None:
                clean=str(answer).strip().strip('`*').strip();match=re.fullmatch(r'([A-D])[.)]?',clean,re.I)
                if match:pred=match.group(1).upper()
                elif video=='796':
                    for option in row['options']:
                        if clean.casefold()==option.strip().casefold():pred=option[0].upper()
        valid=pred is not None if row['type']=='mcq' else bool((row.get('trace') or {}).get('status')=='answered' and answer)
        item.update(predicted=pred,result_valid=valid,correct=pred==row['reference'].get('answer') if row['type']=='mcq' else None)
        results.append(item)
    mcq=[r for r in results if r['type']=='mcq']
    save(out/condition/'scores_canonical.json',{'planned':raw['planned'],'valid':sum(r['result_valid'] for r in results),'mcq_planned':len(mcq),
          'mcq_correct':sum(r['correct'] for r in mcq),'accuracy':sum(r['correct'] for r in mcq)/len(mcq) if mcq else None,
          'invalid_or_unanswered_mcq':sum(not r['result_valid'] for r in mcq),
          'short_answer_pending':sum(r['type']=='short' for r in results),'short_answer_scored':0,'results':results,
          'derivation':{'source_file':str(source),'source_sha256':sha(source),'scoring_code_sha256':sha(__file__),
                        'rule':'796: original letter/full-option matcher; 830 and LVBench: strict original A-D optional ASCII punctuation; Shawshank: original assess_shawshank.parse_choice; short answers pending human review',
                        'algorithm_output_changed':False,'answers_supplied_to_model':False,
                        'difference_from_ingress_parser_count':sum(a['predicted']!=b['predicted'] or a['result_valid']!=b['result_valid'] for a,b in zip(raw['results'],results))}})


def graph(video,folder,out):
    import mmagent.videograph
    with (folder/'memory.pkl').open('rb') as f:g=pickle.load(f)
    all_pairs={tuple(sorted((a,b))) for a,b in g.edges}
    positive_pairs={tuple(sorted((a,b))) for (a,b),w in g.edges.items() if w>0 and a in g.nodes and b in g.nodes}
    connected={i for pair in positive_pairs for i in pair};counts=collections.Counter(n.type for n in g.nodes.values())
    isolated=collections.Counter(n.type for i,n in g.nodes.items() if i not in connected)
    vectors=collections.Counter((n.type,len(v)) for n in g.nodes.values() for v in n.embeddings)
    containers=collections.Counter((n.type,type(v).__name__,str(v.dtype) if hasattr(v,'dtype') else None) for n in g.nodes.values() for v in n.embeddings)
    save(out/'graph_extended.json',{'directional_edge_entries':len(g.edges),'unique_undirected_relationships_all_weights':len(all_pairs),
         'unique_undirected_positive_relationships':len(positive_pairs),'isolated_positive_edge_nodes':sum(isolated.values()),
         'isolated_node_ratio':sum(isolated.values())/len(g.nodes) if g.nodes else None,'isolated_by_type':dict(isolated),'nodes_by_type':dict(counts),
         'isolated_ratio_by_type':{k:isolated[k]/v for k,v in counts.items()},'effective_edge_definition':'positive numeric weight and both endpoints present; directions deduplicated by unordered endpoint pair',
         'vector_counts_by_type_dimension':[{'node_type':k[0],'dimension':k[1],'vector_count':v} for k,v in vectors.items()],
         'vector_storage_containers':[{'node_type':k[0],'container':k[1],'explicit_dtype':k[2],'dtype_reason':'not_applicable; Python container has no explicit array dtype' if k[2] is None else None,'count':v} for k,v in containers.items()],
         'source_graph_path':str(folder/'memory.pkl'),'source_graph_sha256':sha(folder/'memory.pkl'),
         'automatic_character_count':len(g.character_mappings),'automatic_character_count_is_not_person_ground_truth':True})


def main():
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    for video in sys.argv[1:] or ('796','830','lvbench','shawshank'):
        folder=ROOT/'output/runs'/('m3-rebench-20261206-'+video)
        out=ROOT/'output/experiment_results'/('m3-rebench-20261206-'+video)/'run-001'
        terminal=json.loads((out/'terminal.json').read_text());assert terminal['status']=='complete'
        score(video,out,'qa');score(video,out,'qa_nomemory');graph(video,folder,out)
        print(json.dumps({'video':video,'offline_scoring_and_graphs':'complete'}))


if __name__=='__main__':main()
