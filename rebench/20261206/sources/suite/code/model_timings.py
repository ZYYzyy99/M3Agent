"""Lightweight top-level forward boundaries, no heavy profiler."""
import collections
import time
from rebench_telemetry import record,gap


class ModuleTimings:
    def __init__(self,thinker):
        self.thinker=thinker;self.hooks=[];self.rows=[];self.active={}

    def __enter__(self):
        import torch
        def pre(name):
            def hook(module,args,kwargs):
                try:
                    shapes={k:list(v.shape) for k,v in kwargs.items() if hasattr(v,'shape')}
                    shapes.update({'arg'+str(i):list(v.shape) for i,v in enumerate(args) if hasattr(v,'shape')})
                    length=next((s[1] for k,s in shapes.items() if k in ('inputs_embeds','input_ids') and len(s)>=2),None)
                    phase=('text_prefill' if length is not None and length>1 else 'text_decode') if name=='model' else name
                    events=[]
                    for d in range(torch.cuda.device_count()):
                        with torch.cuda.device(d):
                            e=torch.cuda.Event(enable_timing=True);e.record();events.append(e)
                    self.active[name]=(phase,time.perf_counter(),events,shapes)
                except Exception as exc:gap(exc)
            return hook
        def post(name):
            def hook(module,args,kwargs,result):
                try:
                    phase,start,events,shapes=self.active.pop(name)
                    ends=[]
                    for d in range(torch.cuda.device_count()):
                        with torch.cuda.device(d):
                            e=torch.cuda.Event(enable_timing=True);e.record();ends.append(e)
                    self.rows.append((phase,time.perf_counter()-start,events,ends,shapes))
                except Exception as exc:gap(exc)
            return hook
        for name in ('visual','audio_tower','model','lm_head'):
            module=getattr(self.thinker,name,None)
            if module is not None:
                self.hooks.extend([module.register_forward_pre_hook(pre(name),with_kwargs=True),
                                   module.register_forward_hook(post(name),with_kwargs=True)])
        return self

    def __exit__(self,*error):
        import torch
        for h in self.hooks:h.remove()
        try:
            # One final synchronization per call, no device-wide synchronization per token.
            for d in range(torch.cuda.device_count()):torch.cuda.synchronize(d)
            groups=collections.defaultdict(list)
            for row in self.rows:groups[row[0]].append(row)
            for phase,rows in groups.items():
                record('memory_forward_components',component=phase,forward_calls=len(rows),
                       cpu_submission_cumulative_s=sum(r[1] for r in rows),
                       cuda_stream_interval_cumulative_s={str(d):sum(r[2][d].elapsed_time(r[3][d])/1000 for r in rows) for d in range(torch.cuda.device_count())},
                       shape_counts=[{'shape':dict(shape),'count':count} for shape,count in collections.Counter(tuple((k,tuple(v)) for k,v in r[4].items()) for r in rows).items()],
                       timing_scope='per-device default-stream boundary intervals; nested and cross-device intervals must not be added; CPU submission is not GPU runtime')
        except Exception as exc:gap(exc)
