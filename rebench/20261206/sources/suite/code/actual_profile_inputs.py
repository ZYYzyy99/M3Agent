"""Reconstruct the first formal clip's identity input and verify its signature."""
import base64
import hashlib
from io import BytesIO
import json
from rebench_common import ROOT,BASE,save,sha


VIDEO='lvbench'
FOLDER=ROOT/'output/runs/m3-rebench-20261206-lvbench'


def reconstruct():
    from mmagent.utils.video_processing import process_video_clip
    from mmagent.voice_processing import process_voices
    from mmagent.face_processing import process_faces
    from mmagent.videograph import VideoGraph
    from mmagent.memory_processing_qwen import generate_video_context
    from m3_repro.embeddings import ensure_graph_embedding
    from m3_repro.checkpoints import memory_input_signature
    path=FOLDER/'clips/0.mp4'
    graph=VideoGraph(**json.loads((ROOT/'configs/memory_config.json').read_text()))
    ensure_graph_embedding(graph,initialize=True)
    video,frames,audio=process_video_clip(str(path),fps=5)
    voices=process_voices(graph,audio,video,str(FOLDER/'intermediate_outputs/clip_0_voices.json'))
    faces=process_faces(graph,frames,str(FOLDER/'intermediate_outputs/clip_0_faces.json'))
    content=generate_video_context(frames,faces,voices,str(path))
    actual=memory_input_signature(content,str(path))
    expected=json.loads((FOLDER/'intermediate_outputs/clip_0_memories.json').read_text())['input_signature']
    if actual!=expected:raise RuntimeError('Reconstructed first formal clip input does not match its recorded memory signature')
    save(BASE/'profiler/actual_input_provenance.json',{'video_id':VIDEO,'clip_id':0,'clip_path':str(path),
         'clip_sha256':sha(path),'memory_input_signature':actual,'matched_formal_memory_input_signature':True,
         'voice_identity_count':len(voices),'face_identity_count':len(faces),'source':'first clip of completed formal LVBench run; empty initial graph exactly as formal execution'})
    return content,audio


def normalized_asr_audio():
    from pydub import AudioSegment
    _,audio=reconstruct()
    value=AudioSegment.from_wav(BytesIO(base64.b64decode(audio))).set_channels(1).set_frame_rate(16000).set_sample_width(2)
    buffer=BytesIO();value.export(buffer,format='wav');data=buffer.getvalue()
    expected=json.loads((FOLDER/'intermediate_outputs/clip_0_voices_asr.json').read_text())['audio_sha256']
    if hashlib.sha256(data).hexdigest()!=expected:raise RuntimeError('ASR normalization does not match the actual formal input SHA')
    target=BASE/'profiler/asr/input_actual.wav';target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    save(BASE/'profiler/asr/input_provenance.json',{'path':str(target),'bytes':len(data),'sha256':expected,'matched_formal_normalized_audio_sha256':True,'duration_seconds':len(value)/1000})
    return target


if __name__=='__main__':
    import os,sys
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from m3_repro.cli import configure_process
    configure_process()
    normalized_asr_audio()
