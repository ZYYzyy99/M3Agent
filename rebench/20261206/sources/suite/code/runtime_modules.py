"""Pyannote model and clustering observation with synchronous pipeline outputs."""
import functools
import time
from rebench_telemetry import record,gap,measured


def instrument_whisper(recognizer):
    import faster_whisper.vad as vad
    import importlib
    transcribe=importlib.import_module('faster_whisper.transcribe')
    original=vad.get_speech_timestamps
    wrapped=measured('silero_vad')(original)
    vad.get_speech_timestamps=wrapped
    if getattr(transcribe,'get_speech_timestamps',None) is original:transcribe.get_speech_timestamps=wrapped
    backend=recognizer.model
    class Backend:
        def __getattr__(self,name):return getattr(backend,name)
        def encode(self,*args,**kwargs):return self.call('whisper_encoder',backend.encode,args,kwargs)
        def generate(self,*args,**kwargs):return self.call('whisper_beam_decode',backend.generate,args,kwargs)
        def call(self,stage,fn,args,kwargs):
            start=time.perf_counter()
            result=fn(*args,**kwargs)
            try:
                import torch
                torch.cuda.synchronize()
                record(stage,ok=True,seconds=time.perf_counter()-start,
                       input_shapes=[list(a.shape) for a in args if hasattr(a,'shape')],
                       beam_size=kwargs.get('beam_size'),device='cuda',backend='CTranslate2',
                       token_scope='beam decode internal work; selected segment tokens reported separately')
            except Exception as exc:gap(exc)
            return result
    recognizer.model=Backend()


def instrument_diarizer(diarizer):
    pipeline=diarizer.model
    import torch
    seen=set()
    for name in ('_segmentation','_embedding','embedding','segmentation'):
        obj=getattr(pipeline,name,None)
        for child in (obj,getattr(obj,'model',None),getattr(obj,'model_',None)):
            if not isinstance(child,torch.nn.Module) or id(child) in seen:continue
            seen.add(id(child));original=child.forward
            @functools.wraps(original)
            def forward(*args,_original=original,_name=name,_child=child,**kwargs):
                start=time.perf_counter()
                try:return _original(*args,**kwargs)
                finally:
                    try:
                        parameters=list(_child.parameters());device=parameters[0].device if parameters else torch.device('cpu')
                        if device.type=='cuda':torch.cuda.synchronize(device)
                        record('pyannote_component_forward',component=_name,seconds=time.perf_counter()-start,
                               input_shapes=[list(a.shape) for a in args if hasattr(a,'shape')],
                               dtype=str(parameters[0].dtype) if parameters else None,device=str(device),
                               boundary='host plus component device synchronization; includes synchronization overhead')
                    except Exception as exc:gap(exc)
            child.forward=forward
    clustering=getattr(pipeline,'clustering',None)
    if clustering is not None:
        class ClusteringProxy:
            def __getattr__(self,name):return getattr(clustering,name)
            @measured('pyannote_clustering')
            def __call__(self,*args,**kwargs):return clustering(*args,**kwargs)
        # Pipeline parameter registration may enforce component types; leave unchanged if unsupported.
        try:pipeline.clustering=ClusteringProxy()
        except Exception as exc:gap(exc)
