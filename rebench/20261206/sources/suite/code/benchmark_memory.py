"""Resident ABBA measurement overhead/behavior check on a real preflight clip."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid
from rebench_common import ROOT,BASE,save,now


def main():
    sys.path.insert(0,str(ROOT))
    from m3_repro.cli import configure_process,select_gpus,wait_for_idle_gpus
    configure_process()
    deadline=time.monotonic()+45
    while True:
        try:select_gpus();break
        except Exception:
            if time.monotonic()>=deadline:raise
            time.sleep(1)
    from rebench_telemetry import seed_all,record,CONTEXT,context
    from mmagent.utils import chat_qwen as chat
    from deployment.memory_repetition_guard import install_guard,ACTIVE
    install_guard(record,CONTEXT,BASE/'overhead/generation_diagnostics')
    from mmagent.utils.video_processing import process_video_clip
    from mmagent.face_processing import process_faces
    from mmagent.voice_processing import process_voices
    from mmagent.videograph import VideoGraph
    from mmagent.memory_processing_qwen import generate_video_context,prompt_generate_memory_with_ids_sft
    from m3_repro.schema import decode_memories
    sample=ROOT/'output/runs/m3-rebench-preflight-20261206-796'
    graph=VideoGraph(**json.loads((ROOT/'configs/memory_config.json').read_text()))
    video,frames,audio=process_video_clip(str(sample/'clips/0.mp4'),fps=5)
    voices=process_voices(graph,audio,video,str(sample/'intermediate_outputs/clip_0_voices.json'))
    faces=process_faces(graph,frames,str(sample/'intermediate_outputs/clip_0_faces.json'))
    content=generate_video_context(frames,faces,voices,str(sample/'clips/0.mp4'))
    messages=chat.generate_messages([{'type':'text','content':prompt_generate_memory_with_ids_sft}]+content)
    rows=[]
    for index,condition in enumerate(['warmup_on','off','on','on','off']):
        seed_all(42)
        if condition=='off':
            namespace=dict(chat.__dict__)
            original=(BASE/'before/mmagent/utils/chat_qwen.py').read_text()
            exec(compile(original,'uninstrumented_chat_qwen.py','exec'),namespace)
            namespace.update(thinker=chat.thinker,processor=chat.processor,last_token_logits=chat.last_token_logits)
            response_fn=namespace['get_response']
        else:response_fn=chat.get_response
        captured={};saved_generate=chat.thinker.generate if chat.thinker is not None else None
        # At warmup the model is not yet loaded. The instrumented observer retains its IDs.
        if saved_generate is not None:
            def capture(*args,**kwargs):
                ids=kwargs['input_ids'];captured['prompt_sha256']=hashlib.sha256(json.dumps(ids[0].tolist()).encode()).hexdigest()
                captured['input_tokens']=int(ids.shape[1]);result=saved_generate(*args,**kwargs)
                captured['output_ids']=result[0,ids.shape[1]:].tolist();return result
            chat.thinker.generate=capture
        profile={'name':'baseline','kwargs':{},'stats':{}}
        token=ACTIVE.set(profile);begin=time.perf_counter()
        try:
            with context(unit_id='overhead-796-0',call_id='overhead-'+str(index),request_id=uuid.uuid4().hex,strategy='baseline',attempt=1):
                response,total=response_fn(messages)
            episodic,semantic=decode_memories(response)
            row={'index':index,'condition':condition,'seconds':time.perf_counter()-begin,'response':response,
                 'response_sha256':hashlib.sha256(response.encode()).hexdigest(),'total_tokens':total,
                 'episodic':episodic,'semantic':semantic,'captured':captured,'utc':now()}
            rows.append(row);save(BASE/'overhead'/('call-'+str(index)+'.json'),row)
            print(json.dumps({k:row[k] for k in ('index','condition','seconds','response_sha256')}),flush=True)
        finally:
            ACTIVE.reset(token)
            if saved_generate is not None:chat.thinker.generate=saved_generate
    measured=rows[1:];off=[r['seconds'] for r in measured if r['condition']=='off'];on=[r['seconds'] for r in measured if r['condition']=='on']
    same_inputs=len({r['captured']['prompt_sha256'] for r in measured})==1
    same_output=len({r['response_sha256'] for r in measured})==1
    save(BASE/'overhead/summary.json',{'status':'complete','design':'one cold warmup then off,on,on,off; fixed seed 42; identical 30s clip, identity context, weights and baseline repetition policy',
         'off_n':len(off),'on_n':len(on),'off_mean_s':sum(off)/len(off),'on_mean_s':sum(on)/len(on),
         'relative_overhead':(sum(on)/len(on))/(sum(off)/len(off))-1,'same_prompt_token_ids':same_inputs,'identical_generated_json':same_output,
         'on_valid_json':True,'off_valid_json':True,'graph_semantics':'same episodic/semantic lists are supplied to unchanged graph update functions; actual graph validation is also performed for all four preflight runs',
         'complete_run_variance_measured':False,'rows':rows})
    if not same_inputs or not same_output:raise RuntimeError('Behavior equivalence requires investigation before formal freeze')


if __name__=='__main__':main()
