import base64
import json
import os
import sys
import time
from rebench_common import ROOT,BASE,save


def main():
    sys.path.insert(0,str(ROOT))
    from m3_repro.cli import configure_process,select_gpus
    configure_process()
    deadline=time.monotonic()+45
    while True:
        try:select_gpus();break
        except Exception:
            if time.monotonic()>=deadline:raise
            time.sleep(1)
    from rebench_telemetry import seed_all,context,record
    seed_all()
    from m3_repro.config import load_config
    from m3_repro.local_rpc import LocalWorker
    cfg=load_config()
    sample=ROOT/'output/runs/m3-rebench-preflight-20261206-796'
    with context(unit_id='validation-asr'):
        worker=LocalWorker(cfg['asr']['whisperx']['python'],'m3_repro.whisper_worker',cuda_visible=os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0],timeout=600)
        try:
            payload=worker.request({'wav_path':str(sample/'asr_audio/clip_0.wav'),'diagnostic_path':str(BASE/'validation_modules/asr_diagnostic.json')})
        finally:worker.close()
    from mmagent.voice_processing import get_embedding
    from io import BytesIO
    voices=json.loads((sample/'intermediate_outputs/clip_0_voices.json').read_text())
    with context(unit_id='validation-voice'):
        embedding=get_embedding(BytesIO(base64.b64decode(voices[0]['audio_segment'])))
    assert list(embedding.shape)==[192]
    from m3_repro.embeddings import encode_documents,encode_queries
    with context(unit_id='validation-embedding'):
        documents,tokens=encode_documents(['A person speaks.','A conversation takes place.'])
        queries,qtokens=encode_queries(['Who is speaking?'])
    assert len(documents)==2 and len(documents[0])==1024 and len(queries[0])==1024
    import run_suite
    original_folders=run_suite.folders;original_media=run_suite.media_for
    for video in ('796','830','lvbench','shawshank'):
        run_suite.folders=lambda v:(ROOT/'output/runs'/('m3-rebench-preflight-20261206-'+v),BASE/'preflight'/v)
        run_suite.media_for=lambda v:{**original_media(v),'actual_clips':1}
        run_suite.graph_check(video)
    save(BASE/'validation_modules/summary.json',{'status':'passed','asr_segment_count':len(payload['segments']),
         'asr_selected_segment_token_count':payload.get('whisper_segment_output_tokens'),'voice_dimension':192,
         'embedding_dimension':1024,'document_tokens':tokens,'query_tokens':qtokens,
         'preflight_graph_checks':4,'gpu_visibility':os.environ['CUDA_VISIBLE_DEVICES'],
         'same_gpu_pair_as_formal_primary':True,'paid_api_requests':0})


if __name__=='__main__':main()
