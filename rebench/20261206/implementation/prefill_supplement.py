"""Small, isolated all-device-synchronized text-prefill benchmark."""
import copy
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from rebench_common import ROOT,BASE,save,sha,now

OUT=BASE/'prefill-supplement-20261207'
VIDEOS=('796','830','lvbench','shawshank')


def reconstruct(video):
    from mmagent.utils.video_processing import process_video_clip
    from mmagent.voice_processing import process_voices
    from mmagent.face_processing import process_faces
    from mmagent.videograph import VideoGraph
    from mmagent.memory_processing_qwen import generate_video_context,prompt_generate_memory_with_ids_sft
    from mmagent.utils.chat_qwen import generate_messages
    from m3_repro.embeddings import ensure_graph_embedding
    from m3_repro.checkpoints import memory_input_signature
    folder=ROOT/'output/runs'/('m3-rebench-20261206-'+video)
    path=folder/'clips/0.mp4'
    graph=VideoGraph(**json.loads((ROOT/'configs/memory_config.json').read_text()))
    ensure_graph_embedding(graph,initialize=True)
    clip,frames,audio=process_video_clip(str(path),fps=5)
    voices=process_voices(graph,audio,clip,str(folder/'intermediate_outputs/clip_0_voices.json'))
    faces=process_faces(graph,frames,str(folder/'intermediate_outputs/clip_0_faces.json'))
    content=generate_video_context(frames,faces,voices,str(path))
    signature=memory_input_signature(content,str(path))
    expected=json.loads((folder/'intermediate_outputs/clip_0_memories.json').read_text())['input_signature']
    assert signature==expected,'Formal input signature mismatch: '+video
    provenance={'video':video,'clip_id':0,'clip_sha256':sha(path),'memory_input_signature':signature,
                'formal_input_signature_match':True,'source':'first actual formal clip, empty initial graph',
                'face_identity_count':len(faces),'voice_identity_count':len(voices)}
    return generate_messages([{'type':'text','content':prompt_generate_memory_with_ids_sft}]+content),provenance


def synchronize(torch):
    for device in range(torch.cuda.device_count()):torch.cuda.synchronize(device)


def worker():
    from m3_repro.cli import configure_process,select_gpus
    cfg=configure_process()['memory']
    deadline=time.monotonic()+45
    while True:
        try:select_gpus();break
        except Exception:
            if time.monotonic()>=deadline:raise
            time.sleep(1)
    from rebench_telemetry import seed_all
    seed_all()
    import torch
    from transformers import Qwen2_5OmniProcessor,Qwen2_5OmniThinkerForConditionalGeneration,GenerationConfig
    from qwen_omni_utils import process_mm_info
    from m3_repro.generation_memory import last_token_logits
    assert torch.cuda.device_count()==2
    source_paths=[ROOT/'output/experiment_results'/('m3-rebench-20261206-'+v)/'run-001/summary.json' for v in VIDEOS]
    source_hashes={str(p):sha(p) for p in source_paths}
    save(OUT/'status.json',{'status':'reconstructing_inputs','utc':now()})
    cases=[(v,*reconstruct(v)) for v in VIDEOS]
    model=Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(cfg['checkpoint'],torch_dtype=torch.bfloat16,
        device_map=cfg['device_map'],max_memory={i:str(cfg['max_memory_gib_per_gpu'])+'GiB' for i in range(2)},
        local_files_only=True,attn_implementation=cfg['attention_implementation']).eval()
    processor=Qwen2_5OmniProcessor.from_pretrained(cfg['checkpoint'],local_files_only=True)
    original=model.model.forward
    results=[]
    try:
        for video,messages,provenance in cases:
            save(OUT/'status.json',{'status':'running','video':video,'utc':now()})
            text=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
            audios,images,videos=process_mm_info(messages,use_audio_in_video=True)
            inputs=processor(text=text,audios=audios,images=images,videos=videos,return_tensors='pt',padding=True,use_audio_in_video=True)
            inputs=inputs.to(model.device).to(model.dtype)
            rows=[];calls=0
            def timed_forward(*args,**kwargs):
                nonlocal calls
                calls+=1
                embeds=kwargs.get('inputs_embeds')
                assert embeds is not None and embeds.shape[0]==1 and embeds.shape[1]>1
                assert kwargs.get('use_cache',True) is not False
                cache=kwargs.get('past_key_values')
                assert cache is None or cache.get_seq_length()==0,'Prefill must start with an empty KV cache'
                tokens=int(embeds.shape[1])
                mask=kwargs.get('attention_mask')
                assert mask is None or int(mask.sum().item())==tokens,'Unexpected padding'
                reference=None;result=None
                for repeat in range(4):
                    if result is not None:del result
                    replay=dict(kwargs)
                    if 'past_key_values' in kwargs:replay['past_key_values']=copy.deepcopy(cache)
                    assert replay.get('past_key_values') is None or replay['past_key_values'].get_seq_length()==0
                    synchronize(torch)
                    for device in range(2):torch.cuda.reset_peak_memory_stats(device)
                    begin=time.perf_counter_ns()
                    result=original(*args,**replay)
                    synchronize(torch)
                    seconds=(time.perf_counter_ns()-begin)/1e9
                    hidden=result.last_hidden_state
                    assert tuple(hidden.shape[:2])==(1,tokens)
                    fingerprint=hashlib.sha256(hidden[0,-1].detach().float().cpu().numpy().tobytes()).hexdigest()
                    if reference is None:reference=fingerprint
                    assert fingerprint==reference,'Repeated prefill changed final hidden state'
                    output_cache=getattr(result,'past_key_values',None)
                    assert output_cache is None or output_cache.get_seq_length()==tokens
                    row={'video':video,'clip_id':0,'repeat':repeat,'warmup':repeat==0,
                         'input_tokens':tokens,'seconds':seconds,'tokens_per_s':tokens/seconds,
                         'inputs_embeds_shape':list(embeds.shape),'inputs_embeds_dtype':str(embeds.dtype),
                         'last_hidden_state_fingerprint':fingerprint,'empty_kv_cache_before':True,
                         'output_cache_length':output_cache.get_seq_length() if output_cache is not None else None,
                         'peak_allocated_bytes':{str(d):torch.cuda.max_memory_allocated(d) for d in range(2)}}
                    rows.append(row)
                    save(OUT/(video+'.progress.json'),{'provenance':provenance,'rows':rows})
                    print(json.dumps({k:row[k] for k in ('video','repeat','warmup','input_tokens','seconds','tokens_per_s')}),flush=True)
                return result
            model.model.forward=timed_forward
            with torch.no_grad(),last_token_logits(model.lm_head):
                generated=model.generate(**inputs,generation_config=GenerationConfig(pad_token_id=151643,bos_token_id=151644,eos_token_id=151645),
                    use_audio_in_video=True,max_new_tokens=1,do_sample=True,temperature=1e-6)
            model.model.forward=original
            assert calls==1,'Expected exactly one prefill and no decode'
            measured=[r for r in rows if not r['warmup']]
            result={'provenance':provenance,'rows':rows,'n_measured':len(measured),
                    'input_tokens':measured[0]['input_tokens'],'mean_seconds':statistics.mean(r['seconds'] for r in measured),
                    'mean_tokens_per_s':statistics.mean(r['tokens_per_s'] for r in measured),
                    'weighted_tokens_per_s':sum(r['input_tokens'] for r in measured)/sum(r['seconds'] for r in measured),
                    'sample_std_seconds':statistics.stdev(r['seconds'] for r in measured)}
            save(OUT/(video+'.json'),result);results.append(result)
            del generated,inputs,audios,images,videos
            torch.cuda.empty_cache()
        all_rows=[r for result in results for r in result['rows'] if not r['warmup']]
        assert all(sha(p)==source_hashes[str(p)] for p in source_paths),'Formal summary changed'
        report={'status':'complete','utc':now(),'n_clips':4,'warmups_per_clip':1,'repeats_per_clip':3,
             'n_measured':len(all_rows),'mean_tokens_per_s':statistics.mean(r['tokens_per_s'] for r in all_rows),
             'weighted_tokens_per_s':sum(r['input_tokens'] for r in all_rows)/sum(r['seconds'] for r in all_rows),
             'boundary':'all visible CUDA devices synchronize before and after text decoder model.forward; perf_counter_ns wall time',
             'includes':'text transformer layers, KV-cache creation/update, dispatch and transfers inside decoder forward',
             'excludes':'input IO/processor, vision/audio encoders, multimodal assembly, LM head, sampling and decode',
             'not_pure_kernel_time':True,'formal_results_unchanged':True,'formal_summary_sha256':source_hashes,
             'sampling_limit':'first 30-second clip per video only; not a full-video average or independent-run variance',
             'model_config':cfg,'device_map':{k:str(v) for k,v in model.hf_device_map.items()},
             'torch_version':torch.__version__,'cuda_version':torch.version.cuda,'devices':[torch.cuda.get_device_name(d) for d in range(2)],
             'results':results}
        save(OUT/'results.json',report)
        save(OUT/'status.json',{'status':'complete','n_measured':len(all_rows),'utc':now()})
    finally:model.model.forward=original


def launch():
    from rebench_common import GROUPS,environment,run_program
    from m3_repro.reservation import set_compute
    gpus=GROUPS['primary'];OUT.mkdir(exist_ok=True)
    if (OUT/'results.json').exists():raise RuntimeError('Supplement already exists; refuse overwrite')
    env=environment('m3-prefill-supplement-20261207','four-clip-sample',OUT,gpus)
    try:
        set_compute(gpus,True)
        result=run_program([sys.executable,'-u',str(Path(__file__).resolve()),'worker'],env,OUT,'prefill',gpus,OUT/'runner.status.json')
        save(OUT/'terminal.json',result)
        if result['exit_code']!=0:raise RuntimeError('Supplement failed; inspect its isolated log')
    finally:set_compute(gpus,False)


if __name__=='__main__':
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    if len(sys.argv)>1 and sys.argv[1]=='worker':worker()
    else:launch()
