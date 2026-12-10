"""Independent representative operator analysis. Never imported by formal runs."""
import collections
import contextlib
import contextvars
import functools
import json
import math
from pathlib import Path
import sys
import time
from rebench_common import ROOT,BASE,save

PHASE=contextvars.ContextVar('profile_phase',default='unclassified')


def output_shapes(value):
    if hasattr(value,'shape'):return list(value.shape)
    if hasattr(value,'last_hidden_state'):return {'last_hidden_state':list(value.last_hidden_state.shape)}
    if isinstance(value,(tuple,list)):return [output_shapes(v) for v in value[:4]]
    if isinstance(value,dict):return {k:output_shapes(v) for k,v in value.items() if k in ('last_hidden_state','logits','embeddings')}
    return {'type':type(value).__name__}


class Collector:
    def __init__(self,out):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.profiled=set();self.calls=collections.Counter();self.attention=collections.defaultdict(lambda:collections.Counter())
        self.attention_examples={};self.active=False;self.restore=[];self.modules={}

    def attach(self,module,name):
        parameters=list(module.parameters());buffers=list(module.buffers())
        self.modules[name]={'class':type(module).__module__+'.'+type(module).__name__,
              'parameter_elements':sum(p.numel() for p in parameters),
              'requires_grad_parameter_elements':sum(p.numel() for p in parameters if p.requires_grad),
              'buffer_elements':sum(p.numel() for p in buffers),
              'parameter_dtype_elements':dict(collections.Counter({str(dtype):sum(p.numel() for p in parameters if p.dtype==dtype) for dtype in {p.dtype for p in parameters}})),
              'parameter_devices':sorted({str(p.device) for p in parameters}),
              'scope':'loaded nn.Module tensors; requires_grad describes flags, not a training run'}
        original=module.forward
        @functools.wraps(original)
        def forward(*args,**kwargs):
            shapes={k:list(v.shape) for k,v in kwargs.items() if hasattr(v,'shape')}
            shapes.update({'arg'+str(i):list(v.shape) for i,v in enumerate(args) if hasattr(v,'shape')})
            length=next((s[1] for k,s in shapes.items() if k in ('inputs_embeds','input_ids') and len(s)>=2),None)
            phase=('text_prefill' if length is not None and length>1 else 'text_decode') if name=='text' else name
            if name=='visual' and kwargs.get('grid_thw') is not None:
                grid=kwargs['grid_thw'].tolist()
                phase='visual_image' if all(row[0]==1 for row in grid) else 'visual_video'
            token=PHASE.set(phase);self.calls[phase]+=1
            try:
                if phase not in self.profiled and not self.active:
                    import torch
                    self.profiled.add(phase);self.active=True;result=None;finished=False
                    try:
                        activities=[torch.profiler.ProfilerActivity.CPU]
                        if torch.cuda.is_available():activities.append(torch.profiler.ProfilerActivity.CUDA)
                        with torch.profiler.profile(activities=activities,record_shapes=True,with_flops=True,profile_memory=False) as profiler:
                            result=original(*args,**kwargs);finished=True
                        operators=[]
                        for event in profiler.key_averages(group_by_input_shape=True):
                            operators.append({'operator':event.key,'count':event.count,'flops':int(event.flops or 0),
                                              'input_shapes':event.input_shapes,'cpu_total_us':event.cpu_time_total,
                                              'device_total_us':getattr(event,'device_time_total',None)})
                        save(self.out/(phase+'.operators.json'),{'phase':phase,'shapes':shapes,
                             'output_shapes':output_shapes(result),
                             'supported_operator_flops':sum(o['flops'] for o in operators),'operators':operators,
                             'convention':'1 MAC=2 FLOPs; PyTorch operator formulas, not hardware instruction counts',
                             'coverage':'Nonzero profiler FLOPs only. Zero does not prove zero mathematical work; FlashAttention, activations, normalization, fused kernels and non-PyTorch backends may be uncovered.'})
                    except Exception as exc:
                        save(self.out/(phase+'.profile_error.json'),{'error_type':type(exc).__name__})
                        if not finished:raise
                    finally:self.active=False
                    return result
                return original(*args,**kwargs)
            finally:PHASE.reset(token)
        module.forward=forward;self.restore.append((module,'forward',original))

    def attention_record(self,q,k,v,cu_q=None,cu_k=None,causal=False,backend='flash_attn',mask=None,window=None):
        try:
            if cu_q is not None:
                aq=cu_q.tolist();ak=cu_k.tolist()
                lengths=list(zip([b-a for a,b in zip(aq,aq[1:])],[b-a for a,b in zip(ak,ak[1:])]))
                heads=q.shape[-2];qd=q.shape[-1];vd=v.shape[-1]
            elif backend=='torch_sdpa':
                lengths=[(q.shape[-2],k.shape[-2])]*math.prod(q.shape[:-3])
                heads=q.shape[-3];qd=q.shape[-1];vd=v.shape[-1]
            else:
                lengths=[(q.shape[1],k.shape[1])]*q.shape[0]
                heads=q.shape[-2];qd=q.shape[-1];vd=v.shape[-1]
            dense=sum(a*b for a,b in lengths)
            triangular=sum(min(a,b)*(min(a,b)+1)//2+a*max(b-a,0) for a,b in lengths)
            factor=2*(qd+vd)*heads
            phase=PHASE.get();stats=self.attention[phase]
            stats['calls']+=1;stats['dense_shape_qk_av_flops']+=factor*dense
            if causal:stats['causal_effective_qk_av_flops']+=factor*triangular
            else:stats['noncausal_qk_av_flops']+=factor*dense
            if mask is not None:stats['calls_with_explicit_mask']+=1
            if window and tuple(window)!=(-1,-1):stats['calls_with_window_mask']+=1
            self.attention_examples.setdefault(phase,{'q':list(q.shape),'k':list(k.shape),'v':list(v.shape),'causal':bool(causal),
                   'backend':backend,'mask_shape':list(mask.shape) if hasattr(mask,'shape') else None,'window_size':window,
                   'sequence_lengths_first_call':lengths})
        except Exception as exc:save(self.out/'attention_error.json',{'error_type':type(exc).__name__})

    def install_attention(self,flash=False):
        import torch.nn.functional as functional
        original=functional.scaled_dot_product_attention
        @functools.wraps(original)
        def sdpa(q,k,v,*args,**kwargs):
            mask=kwargs.get('attn_mask',args[0] if args else None)
            causal=kwargs.get('is_causal',args[2] if len(args)>2 else False)
            self.attention_record(q,k,v,causal=causal,backend='torch_sdpa',mask=mask)
            return original(q,k,v,*args,**kwargs)
        functional.scaled_dot_product_attention=sdpa;self.restore.append((functional,'scaled_dot_product_attention',original))
        if not flash:return
        import importlib
        modules=[]
        for name in ('transformers.modeling_flash_attention_utils','transformers.models.qwen2_5_omni.modeling_qwen2_5_omni'):
            try:modules.append(importlib.import_module(name))
            except ImportError:pass
        for module in modules:
            for name in ('flash_attn_varlen_func','flash_attn_func'):
                fn=getattr(module,name,None)
                if not callable(fn):continue
                def wrap(fn,name):
                    @functools.wraps(fn)
                    def call(*args,**kwargs):
                        q=kwargs.get('q',args[0] if args else None);k=kwargs.get('k',args[1] if len(args)>1 else None);v=kwargs.get('v',args[2] if len(args)>2 else None)
                        if name=='flash_attn_varlen_func':
                            cq=kwargs.get('cu_seqlens_q',args[3] if len(args)>3 else None);ck=kwargs.get('cu_seqlens_k',args[4] if len(args)>4 else None)
                            causal=kwargs.get('causal',args[9] if len(args)>9 else False)
                        else:cq=ck=None;causal=kwargs.get('causal',args[5] if len(args)>5 else False)
                        self.attention_record(q,k,v,cq,ck,causal,window=kwargs.get('window_size'))
                        return fn(*args,**kwargs)
                    return call
                setattr(module,name,wrap(fn,name));self.restore.append((module,name,fn))

    def finish(self):
        save(self.out/'module_inventory.json',self.modules)
        import torch
        import importlib.metadata
        packages={}
        for name in ('torch','transformers','numpy','faster-whisper','ctranslate2','whisperx','pyannote.audio','onnxruntime','insightface','qwen-omni-utils','flash-attn'):
            try:packages[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:packages[name]=None
        save(self.out/'environment.json',{'python':sys.version,'torch_version':torch.__version__,'torch_build_cuda':torch.version.cuda,'threads':torch.get_num_threads(),'packages':packages})
        save(self.out/'attention_shape_estimates.json',{'forward_calls':dict(self.calls),'attention':{k:dict(v) for k,v in self.attention.items()},
             'examples':self.attention_examples,'scope':'Theoretical QK and AV arithmetic from actual forward shapes. Softmax, masking, rotary, dropout and tile padding excluded. Explicit/window masks are flagged; dense count is an upper shape bound there, not an assertion of hardware-executed FLOPs.'})
        for obj,name,fn in reversed(self.restore):setattr(obj,name,fn)


def messages():
    from mmagent.memory_processing_qwen import prompt_generate_memory_with_ids_sft
    from mmagent.utils.chat_qwen import generate_messages
    from actual_profile_inputs import reconstruct
    content,_=reconstruct()
    return generate_messages([{'type':'text','content':prompt_generate_memory_with_ids_sft}]+content)


def memory():
    from mmagent.utils import chat_qwen as chat
    from deployment.memory_repetition_guard import install_guard,ACTIVE
    from rebench_telemetry import record,CONTEXT
    collector=Collector(BASE/'profiler/memory');collector.install_attention(flash=True)
    install_guard(record,CONTEXT,BASE/'profiler/memory/generation_diagnostics')
    original=chat.last_token_logits;installed=False
    @contextlib.contextmanager
    def projection(head):
        nonlocal installed
        if not installed:
            for attr,name in [('visual','visual'),('audio_tower','audio'),('model','text'),('lm_head','lm_head')]:collector.attach(getattr(chat.thinker,attr),name)
            installed=True
        with original(head) as value:yield value
    chat.last_token_logits=projection
    token=ACTIVE.set({'name':'baseline','kwargs':{},'stats':{}})
    try:
        response,total=chat.get_response(messages())
        save(BASE/'profiler/memory/output.json',{'response':response,'total_tokens':total,'model_configuration':'same frozen BF16 balanced two-card FA2, batch1, sampling temperature1e-6 and max_new_tokens4096'})
    finally:ACTIVE.reset(token);collector.finish()


def embedding():
    from m3_repro.config import load_config
    import m3_repro.embedding_worker as worker
    from m3_repro.embeddings import embedding_signature
    cfg=load_config()['embedding'];sig=embedding_signature(cfg)
    memories=json.loads((ROOT/'output/runs/m3-rebench-20261206-lvbench/intermediate_outputs/clip_0_memories.json').read_text())
    texts=(memories['episodic'] or memories['semantic'])[:4]
    assert texts
    # Warm loading is isolated from representative operator measurement.
    worker.handle({'texts':texts[:1],'role':'document','signature':sig})
    cases=[('document',texts)]
    for video in ('796','830','lvbench','shawshank'):
        score=ROOT/'output/experiment_results'/('m3-rebench-20261206-'+video)/'run-001/qa/scores.json'
        if not score.exists():continue
        data=json.loads(score.read_text());query=next((step['content'] for row in data['results'] for step in (row.get('trace') or {}).get('trace',[]) if step['action']=='Search'),None)
        if query:cases.append(('query',[query]));break
    for role,actual_texts in cases:
        collector=Collector(BASE/'profiler/embedding'/role);collector.install_attention();collector.attach(worker.model,'embedding_'+role)
        try:
            result=worker.handle({'texts':actual_texts,'role':role,'signature':sig})
            save(BASE/'profiler/embedding'/role/'output.json',{'input_tokens':result['input_tokens'],'batch':len(actual_texts),'dimension':len(result['vectors'][0]),'device':'cpu','dtype':str(worker.model.dtype),'texts':actual_texts,'role':role,'source':'actual formal memories or actual formal Search query'})
        finally:collector.finish()


def voice():
    import base64
    from io import BytesIO
    import mmagent.voice_processing as voice
    sample=next(p for video in ('lvbench','796','830','shawshank') for p in sorted((ROOT/'output/runs'/('m3-rebench-20261206-'+video)/'intermediate_outputs').glob('clip_*_voices.json')) if json.loads(p.read_text()))
    rows=json.loads(sample.read_text());voice._ensure_embedding_model()
    collector=Collector(BASE/'profiler/voice');collector.attach(voice.embedding_model,'eres2netv2')
    try:
        result=voice.get_embedding(BytesIO(base64.b64decode(rows[0]['audio_segment'])))
        save(BASE/'profiler/voice/output.json',{'output_shape':list(result.shape),'source_file':str(sample),'source':'actual formal voice segment','dtype':str(next(voice.embedding_model.parameters()).dtype)})
    finally:collector.finish()


def main():
    sys.path.insert(0,str(ROOT))
    from m3_repro.cli import configure_process,select_gpus
    configure_process()
    if sys.argv[1]!='embedding':
        deadline=time.monotonic()+45
        while True:
            try:select_gpus();break
            except Exception:
                if time.monotonic()>=deadline:raise
                time.sleep(1)
    from rebench_telemetry import seed_all
    seed_all()
    {'memory':memory,'embedding':embedding,'voice':voice}[sys.argv[1]]()


if __name__=='__main__':main()
