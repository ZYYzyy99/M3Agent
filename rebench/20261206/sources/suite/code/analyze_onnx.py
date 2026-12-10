"""Shape-based ONNX Conv/Gemm/MatMul counts, separate from latency runs."""
import collections
import json
import math
from pathlib import Path
import sys
from rebench_common import ROOT,BASE,save


def count_model(path,feed):
    import onnx
    model=onnx.load(str(path))
    for value in model.graph.input:
        if value.name in feed:
            shape=feed[value.name]
            dims=value.type.tensor_type.shape.dim
            for dim,size in zip(dims,shape):dim.ClearField('dim_param');dim.dim_value=int(size)
    try:model=onnx.shape_inference.infer_shapes(model)
    except Exception as exc:return {'status':'shape_inference_failed','error_type':type(exc).__name__}
    shapes={value.name:[d.dim_value if d.HasField('dim_value') else None for d in value.type.tensor_type.shape.dim] for value in [*model.graph.input,*model.graph.value_info,*model.graph.output]}
    shapes.update({value.name:list(value.dims) for value in model.graph.initializer})
    totals=collections.Counter();covered=[];uncovered=collections.Counter();unknown=[]
    def product(shape):return math.prod(shape) if shape and all(isinstance(d,int) and d>0 for d in shape) else None
    for node in model.graph.node:
        flops=None
        if node.op_type=='Conv':
            out=shapes.get(node.output[0]);weight=shapes.get(node.input[1]);n=product(out);kernel=product(weight[1:]) if weight else None
            if n is not None and kernel is not None:flops=2*n*kernel
        elif node.op_type in ('Gemm','MatMul'):
            a=shapes.get(node.input[0]);b=shapes.get(node.input[1]);out=shapes.get(node.output[0])
            attrs={v.name:onnx.helper.get_attribute_value(v) for v in node.attribute}
            inner=a[-2] if a and node.op_type=='Gemm' and attrs.get('transA',0) else a[-1] if a else None
            n=product(out)
            if n is not None and inner is not None:flops=2*n*inner
        if flops is not None:
            totals[node.op_type]+=flops;covered.append({'node':node.name,'operator':node.op_type,'flops':flops,'input_shapes':[shapes.get(s) for s in node.input],'output_shapes':[shapes.get(s) for s in node.output]})
        else:
            uncovered[node.op_type]+=1
            if node.op_type in ('Conv','Gemm','MatMul'):unknown.append({'node':node.name,'operator':node.op_type,'inputs':[shapes.get(s) for s in node.input],'outputs':[shapes.get(s) for s in node.output]})
    return {'status':'partial_shape_analysis','convention':'1 MAC=2 FLOPs; theoretical arithmetic from actual input shapes, not ORT hardware counters',
            'supported_ops_flops':sum(totals.values()),'by_operator':dict(totals),'covered_nodes':covered,
            'uncovered_node_types':dict(uncovered),'unknown_supported_node_shapes':unknown,
            'excluded':'Bias, activation, normalization, pooling/comparison, interpolation, decoding, NMS and other unlisted operators; initializer counts are not FLOPs'}


def main():
    sys.path.insert(0,str(ROOT))
    from m3_repro.config import load_config
    cfg=load_config();model_root=Path(cfg['paths']['insightface_root'])/'models/buffalo_l'
    mapping={'detection':'det_10g.onnx','recognition':'w600k_r50.onnx','landmark_2d_106':'2d106det.onnx','landmark_3d_68':'1k3d68.onnx','genderage':'genderage.onnx'}
    # Read actual backend feeds observed during formal runs, including all attempted work.
    shapes=collections.Counter()
    for video in ('796','830','lvbench','shawshank'):
        out=ROOT/'output/experiment_results'/('m3-rebench-20261206-'+video)/'run-001'
        for path in out.glob('events.*.jsonl'):
            for line in path.read_text().splitlines():
                event=json.loads(line)
                if event['stage']=='face_onnx_forward':shapes[(video,event['model_role'],json.dumps(event['input_shapes'],sort_keys=True))]+=1
    results=[];cache={}
    for (video,role,feed_json),count in shapes.items():
        filename=mapping.get(role)
        if filename is None:results.append({'video':video,'role':role,'calls':count,'flops':None,'reason':'unavailable; unrecognized loaded model role'});continue
        key=(filename,feed_json)
        if key not in cache:cache[key]=count_model(model_root/filename,json.loads(feed_json))
        analysis=cache[key]
        results.append({'video':video,'role':role,'model':str(model_root/filename),'actual_call_count':count,'actual_feed_shapes':json.loads(feed_json),
                        'per_call_supported_ops_flops':analysis.get('supported_ops_flops'),'cumulative_supported_ops_flops':analysis['supported_ops_flops']*count if analysis.get('supported_ops_flops') is not None else None,'analysis_key':filename+'|'+feed_json})
    target=BASE/'profiler/onnx';target.mkdir(parents=True,exist_ok=True)
    save(target/'operator_analysis.json',{'analyses':{filename+'|'+feed_json:value for (filename,feed_json),value in cache.items()},'actual_formal_counts':results,
         'scope':'Only supported theoretical ONNX operators multiplied by actual formal ORT call counts; not complete face pipeline or whole-system FLOPs'})
    print(json.dumps({'shape_variants':len(cache),'formal_call_groups':len(results)}))


if __name__=='__main__':main()
