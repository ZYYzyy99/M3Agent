"""Runs under the frozen WhisperX environment, after formal suite completion."""
import json
import os
import sys
import time
from rebench_common import ROOT,BASE,save
from profile_operators import Collector


def main():
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    os.environ.setdefault('NLTK_DATA','/home/liangh/.cache/m3-agent/nltk_data')
    from m3_repro.cli import configure_process,select_gpus
    configure_process();deadline=time.monotonic()+45
    while True:
        try:select_gpus();break
        except Exception:
            if time.monotonic()>=deadline:raise
            time.sleep(1)
    from rebench_telemetry import seed_all
    seed_all()
    import torch
    import m3_repro.whisper_worker as worker
    from rebench_common import sha
    normalized=BASE/'profiler/asr/input_actual.wav'
    provenance=json.loads((BASE/'profiler/asr/input_provenance.json').read_text())
    assert sha(normalized)==provenance['sha256'] and provenance['matched_formal_normalized_audio_sha256']
    request={'wav_path':str(normalized),
             'diagnostic_path':str(BASE/'profiler/asr/warmup_diagnostic.json')}
    worker.handle(request)
    collector=Collector(BASE/'profiler/asr');collector.install_attention();collector.attach(worker.aligner,'wav2vec2_alignment')
    pipeline=worker.diarizer.model;seen={id(worker.aligner)};found=[]
    for name in ('_segmentation','_embedding','segmentation','embedding'):
        obj=getattr(pipeline,name,None)
        for child in (obj,getattr(obj,'model',None),getattr(obj,'model_',None)):
            if isinstance(child,torch.nn.Module) and id(child) not in seen:
                seen.add(id(child));collector.attach(child,'pyannote'+name);found.append({'component':name,'class':type(child).__name__,'dtype':str(next(child.parameters()).dtype)})
    request['diagnostic_path']=str(BASE/'profiler/asr/profiled_diagnostic.json')
    try:
        result=worker.handle(request)
        save(BASE/'profiler/asr/output.json',{'segments':result['segments'],'whisper_selected_segment_tokens':result.get('whisper_segment_output_tokens'),
             'whisper_native_compute_type':getattr(worker.recognizer.model,'compute_type',None),'whisper_native_device':getattr(worker.recognizer.model,'device',None),
             'python':sys.version,'torch_version':torch.__version__,'torch_build_cuda':torch.version.cuda,
             'pyannote_models_profiled':found,'whisper_flops':None,'whisper_flops_reason':'unavailable; CTranslate2 native encoder/beam decoder not covered by PyTorch profiler; actual native call shapes/times saved in independent events',
             'CPU_clustering_flops':None,'CPU_clustering_flops_reason':'unavailable; NumPy/scikit-learn/VBx/PLDA work outside PyTorch operator profiler'})
    finally:collector.finish()


if __name__=='__main__':main()
