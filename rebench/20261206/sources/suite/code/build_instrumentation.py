"""Build reviewed source overlays without editing deployment files."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path('/home/liangh/Project-VideoMemory/zyy/m3-agent-repro')
HERE = Path(__file__).resolve().parent
DEST = HERE/'instrumented_sources'


def replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError('Unexpected source version / replacement count: '+repr(old))
    return source.replace(old, new)


def transform(rel, source):
    if rel == 'mmagent/utils/chat_qwen.py':
        source = replace(source, 'import time\n', 'import time\nfrom rebench_telemetry import TokenObserver, timed\nfrom model_timings import ModuleTimings\n')
        source = replace(source, '    begin_inference = time.perf_counter()\n', '    begin_inference = time.perf_counter()\n    observer = TokenObserver()\n')
        source = replace(source, '    # Inference: Generation of the output text and audio\n', '''    # Complete required input transfer before the model timing boundary.
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)
    t_generate = time.perf_counter()
    record('memory_input_preparation', ok=True, seconds=t_generate-begin_inference,
           input_shapes={k:list(v.shape) for k,v in inputs.items() if hasattr(v,'shape')},
           grid_and_length_values={k:v.tolist() for k,v in inputs.items() if k in ('video_grid_thw','image_grid_thw','audio_feature_lengths','feature_attention_mask') and hasattr(v,'numel') and v.numel()<=128},
           input_tokens=int(inputs.input_ids.shape[1]))
    # Inference: Generation of the output text and audio
''')
        source = replace(source, '            with last_token_logits(thinker.lm_head) as projection:', '            with last_token_logits(thinker.lm_head) as projection, ModuleTimings(thinker):')
        source = replace(source, 'do_sample=True, temperature=temp)', 'do_sample=True, temperature=temp, streamer=observer)')
        source = replace(source, "                   error_type=type(exc).__name__)\n", "                   error_type=type(exc).__name__, **observer.metrics(begin_inference, t_generate, time.perf_counter()))\n")
        source = replace(source, "               total_tokens=token_count, output_projection=projection,", "               total_tokens=token_count, output_projection=projection,\n               **observer.metrics(begin_inference, t_generate, time.perf_counter()),")
        source = replace(source, '        token_count = len(generation[0])', '''        token_count = len(generation[0])
        returned_ids = generate_ids[0].tolist()
        if returned_ids != observer.ids:
            record('token_observer_validation', ok=False, returned_ids=returned_ids,
                   observed_ids=observer.ids, reason='streamer/returned token mismatch')
        else:
            record('token_observer_validation', ok=True, observed_tokens=len(observer.ids))''')
    elif rel == 'deployment/memory_repetition_guard.py':
        source = replace(source, "'version': 'memory-repetition-recovery-v2'", "'version': 'memory-repetition-recovery-rebench-v3'")
        source = replace(source, "'known_failed_clip_ids': ['32']", "'known_failed_clip_ids': []")
        source = replace(source, 'import contextvars\n', 'import contextvars\nfrom rebench_telemetry import CONTEXT\n')
        source = replace(source, '        last_error = None\n', "        last_error = None\n        import os\n        call_id = 'memory:' + os.environ.get('M3_REBENCH_EXPERIMENT','test') + ':' + unit\n")
        source = replace(source, "            token = ACTIVE.set(profile)\n", "            token = ACTIVE.set(profile)\n            metric_token = CONTEXT.set({**CONTEXT.get(), 'call_id':call_id, 'request_id':uuid.uuid4().hex, 'attempt':attempt, 'strategy':plan['name']})\n")
        source = replace(source, '                ACTIVE.reset(token)\n', '                ACTIVE.reset(token)\n                CONTEXT.reset(metric_token)\n')
    elif rel == 'm3_repro/local_rpc.py':
        source = replace(source, "env['PYTHONPATH'] = str(ROOT)", "env['PYTHONPATH'] = str(ROOT) + os.pathsep + os.environ['M3_REBENCH_CODE']")
        source = replace(source, "        log_path = ROOT / 'output/runtime' / (module.rsplit('.', 1)[-1] + '.log')", "        log_path = Path(os.environ['M3_REBENCH_EVENTS']) / (module.rsplit('.', 1)[-1] + '.' + str(os.getpid()) + '.log')")
        source = replace(source, "            self.process.stdin.write(json.dumps(payload, ensure_ascii=True) + '\\n')", "            from rebench_telemetry import CONTEXT\n            payload = {**payload, '_telemetry_context':CONTEXT.get()}\n            self.process.stdin.write(json.dumps(payload, ensure_ascii=True) + '\\n')")
        source = replace(source, "                result = handler(request)", "                from rebench_telemetry import context\n                with context(**request.get('_telemetry_context', {})):\n                    result = handler(request)")
    elif rel == 'm3_repro/clients.py':
        source = replace(source, 'import time\n', 'import time\nimport uuid\nfrom rebench_telemetry import context\n')
        # Keep physical attempt context active until its canonical end event.
        source = replace(source, '    for attempt in range(1, attempts + 1):', "    from rebench_telemetry import CONTEXT\n    previous = CONTEXT.get()\n    call_id = previous.get('control_call_id') or uuid.uuid4().hex\n    for attempt in range(1, attempts + 1):\n        CONTEXT.set({**previous, 'call_id':call_id, 'request_id':uuid.uuid4().hex, 'attempt':attempt})")
        source = replace(source, "            return response\n", "            CONTEXT.set(previous)\n            return response\n")
        source = replace(source, '                raise\n', '                CONTEXT.set(previous)\n                raise\n')
    elif rel == 'm3_repro/whisper_worker.py':
        source = replace(source, 'import json\n', 'import json\nfrom rebench_telemetry import timed, record\n')
        source = replace(source, "    audio = whisperx.load_audio(request['wav_path'])", "    with timed('asr_audio_decode'):\n        audio = whisperx.load_audio(request['wav_path'])")
        source = replace(source, '            decoded = list(segments)', "            with timed('whisper_transcription_consume', vad_filter=vad, beam_size=5):\n                decoded = list(segments)")
        source = replace(source, "            aligned = whisperx.align(segments, aligner, align_metadata, audio, device,\n                                    return_char_alignments=False)", "            with timed('wav2vec2_alignment'):\n                aligned = whisperx.align(segments, aligner, align_metadata, audio, device,\n                                        return_char_alignments=False)")
        source = replace(source, '            speakers = diarizer(audio)', "            with timed('pyannote_pipeline'):\n                speakers = diarizer(audio)")
        source = replace(source, '            result = whisperx.assign_word_speakers(speakers, aligned)', "            with timed('word_speaker_assignment'):\n                result = whisperx.assign_word_speakers(speakers, aligned)")
        source=replace(source,"        diarizer = DiarizationPipeline(model_name=section['diarization_checkpoint'], device=device)","        diarizer = DiarizationPipeline(model_name=section['diarization_checkpoint'], device=device)\n        from runtime_modules import instrument_diarizer, instrument_whisper\n        instrument_diarizer(diarizer)\n        instrument_whisper(recognizer)\n        record('asr_runtime_dtypes', alignment_dtype=str(next(aligner.parameters()).dtype), whisper_compute_type=section.get('compute_type','float16'), diarizer_components='see pyannote model forward records')")
    elif rel == 'm3_repro/embedding_worker.py':
        source = replace(source, 'import time\n', 'import time\nfrom rebench_telemetry import record\n')
        source = replace(source, '        token_count += int(batch.attention_mask.sum())', "        batch_begin = time.perf_counter()\n        effective = int(batch.attention_mask.sum())\n        token_count += effective")
        source = replace(source, '        vectors.extend(pooled.cpu().tolist())', "        vectors.extend(pooled.cpu().tolist())\n        record('embedding_batch', ok=True, seconds=time.perf_counter()-batch_begin, role=request['role'], text_count=int(batch.input_ids.shape[0]), effective_tokens=effective, padded_shape=list(batch.input_ids.shape), dtype=str(model.dtype), device=str(model.device))")
    elif rel == 'mmagent/face_processing.py':
        source=replace(source,'    return face_app','    from rebench_telemetry import instrument_face\n    return instrument_face(face_app)')
    elif rel == 'mmagent/retrieve.py':
        source=replace(source,'    return top_clips, clip_scores, nodes',"    from rebench_telemetry import record\n    record('retrieval_ranking',query=query,expanded_queries=queries,candidate_scope='entity_filtered' if related_nodes else 'all_text',related_entity_ids=related_nodes,ranked_nodes=[[int(n),float(s)] for n,s in nodes],clip_scores={str(k):float(v) for k,v in clip_scores.items()},selected_clips=top_clips,topk=topk,threshold=threshold)\n    return top_clips, clip_scores, nodes")
    elif rel == 'm3_repro/control.py':
        source='import os\nfrom rebench_telemetry import context as _rb_context, CONTEXT as _rb_context_var\n'+source
        source=replace(source,'        response, _ = complete(conversations)',"        call_id='control:'+os.environ.get('M3_REBENCH_EXPERIMENT','test')+':'+str(_rb_context_var.get().get('condition','memory'))+':'+str(_rb_context_var.get().get('unit_id'))+':'+str(index+1)\n        with _rb_context(round=index+1,control_call_id=call_id):\n            response, _ = complete(conversations)")
    elif rel == 'm3_repro/embeddings.py':
        source='from rebench_telemetry import logical_embedding\n'+source
        source=replace(source,'def encode(texts, *, role):','@logical_embedding\ndef encode(texts, *, role):')
    return extra_transform(rel,source)


FUNCTIONS={
 'mmagent/face_processing.py':{'_get_face_app':'face_model_access','get_face':'face_detection_and_features','cluster_face':'face_clustering'},
 'mmagent/voice_processing.py':{'_ensure_embedding_model':'voice_model_access','load_wav':'voice_audio_decode','get_audio_segments':'voice_audio_split','update_videograph':'voice_identity_matching','compute_embedding':'voice_embedding_complete'},
 'mmagent/utils/video_processing.py':{'extract_frames':'media_frame_sampling'},
 'mmagent/memory_processing_qwen.py':{'generate_video_context':'memory_context_prepare','update_video_graph':'graph_update'},
 'mmagent/videograph.py':{'search_text_nodes':'retrieval_similarity','refresh_equivalences':'character_mapping_refresh','search_img_nodes':'face_identity_search','search_voice_nodes':'voice_identity_search'},
 'm3_repro/checkpoints.py':{'atomic_json':'json_cache_write','load_memory_cache':'memory_cache_read','restore_checkpoint':'checkpoint_restore','save_checkpoint':'checkpoint_save'},
 'mmagent/utils/general.py':{'load_video_graph':'graph_load_validate'},
 'm3_repro/schema.py':{'decode_memories':'memory_json_validation'},
 'm3_agent/memorization_memory_graphs.py':{'process_segment':'memorize_clip'},
}
CALLS={
 'mmagent/voice_processing.py':{'feature_extractor':'voice_fbank','embedding_model':'voice_forward'},
 'mmagent/utils/chat_qwen.py':{'process_mm_info':'multimodal_decode','processor.apply_chat_template':'prompt_format','processor':'multimodal_processor'},
 'm3_repro/whisper_worker.py':{'recognizer.transcribe':'whisper_transcribe_frontend_vad','get_speech_timestamps':'silero_vad'},
}


def extra_transform(rel,source):
    class Instrument(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            self.generic_visit(node)
            stage=FUNCTIONS.get(rel,{}).get(node.name)
            if stage:node.decorator_list.insert(0,ast.Call(func=ast.Name(id='_rb_measured',ctx=ast.Load()),args=[ast.Constant(stage)],keywords=[]))
            return node
        def visit_Call(self,node):
            self.generic_visit(node)
            name=ast.unparse(node.func)
            stage=CALLS.get(rel,{}).get(name)
            if stage:return ast.copy_location(ast.Call(func=ast.Name(id='_rb_call',ctx=ast.Load()),args=[ast.Constant(stage),node.func,*node.args],keywords=node.keywords),node)
            if rel=='m3_repro/cli.py' and name=='subprocess.run':
                return ast.copy_location(ast.Call(func=ast.Name(id='_rb_subprocess',ctx=ast.Load()),args=[node.func,*node.args],keywords=node.keywords),node)
            return node
    if rel in FUNCTIONS or rel in CALLS or rel=='m3_repro/cli.py':
        tree=Instrument().visit(ast.parse(source));ast.fix_missing_locations(tree)
        source='from rebench_telemetry import measured as _rb_measured, measured_call as _rb_call, measured_subprocess as _rb_subprocess\n'+ast.unparse(tree)+'\n'
    if rel in ('mmagent/face_processing.py','mmagent/src/face_extraction.py'):
        source=source.replace('from concurrent.futures import ThreadPoolExecutor','from rebench_telemetry import ContextExecutor as ThreadPoolExecutor')
    return source


def main():
    manifest = {}
    for rel in ['mmagent/utils/chat_qwen.py','deployment/memory_repetition_guard.py',
                'm3_repro/local_rpc.py','m3_repro/clients.py','m3_repro/whisper_worker.py',
                'm3_repro/embedding_worker.py','mmagent/face_processing.py','mmagent/src/face_extraction.py',
                'mmagent/voice_processing.py','mmagent/utils/video_processing.py','mmagent/memory_processing_qwen.py',
                'mmagent/videograph.py','m3_repro/checkpoints.py','mmagent/utils/general.py',
                'm3_repro/schema.py','m3_repro/cli.py','mmagent/retrieve.py',
                'm3_agent/memorization_memory_graphs.py','m3_repro/control.py','m3_repro/embeddings.py']:
        path = ROOT/rel
        before = path.read_text(encoding='utf-8')
        after = transform(rel, before)
        compile(after, str(path), 'exec')
        target = DEST/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(after, encoding='utf-8')
        manifest[rel] = {'original_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                         'overlay_sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    (HERE/'overlay_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
