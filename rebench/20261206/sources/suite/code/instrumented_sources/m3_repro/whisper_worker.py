from rebench_telemetry import measured as _rb_measured, measured_call as _rb_call, measured_subprocess as _rb_subprocess
"""Local Whisper transcription, WhisperX alignment and pyannote diarization."""
from .config import ROOT, load_config
from .local_rpc import serve
from .asr_boundaries import bounded_segments, BOUNDARY_POLICY
from .asr_speakers import fill_short_speaker_gaps, exclude_unlabelled_short_segments, short_speech_consensus
from .asr import whisperx_turns, normalize_turns
from .checkpoints import atomic_json
from pathlib import Path
import time
import json
from rebench_telemetry import timed, record
recognizer = aligner = align_metadata = diarizer = None

def handle(request):
    global recognizer, aligner, align_metadata, diarizer
    import torch
    import whisperx
    from faster_whisper import WhisperModel
    from whisperx.diarize import DiarizationPipeline
    section = load_config()['asr']['whisperx']
    device = section.get('device', 'cuda')
    if recognizer is None:
        torch.set_num_threads(int(section.get('cpu_threads', 4)))
        recognizer = WhisperModel(section['checkpoint'], device=device, compute_type=section.get('compute_type', 'float16'), cpu_threads=int(section.get('cpu_threads', 4)), local_files_only=True)
        (aligner, align_metadata) = whisperx.load_align_model(language_code=section.get('language', 'en'), device=device, model_name=section['alignment_checkpoint'])
        diarizer = DiarizationPipeline(model_name=section['diarization_checkpoint'], device=device)
        from runtime_modules import instrument_diarizer, instrument_whisper
        instrument_diarizer(diarizer)
        instrument_whisper(recognizer)
        record('asr_runtime_dtypes', alignment_dtype=str(next(aligner.parameters()).dtype), whisper_compute_type=section.get('compute_type', 'float16'), diarizer_components='see pyannote model forward records')
    with timed('asr_audio_decode'):
        audio = whisperx.load_audio(request['wav_path'])
    duration = len(audio) / 16000
    audit = {'policy': BOUNDARY_POLICY, 'decode_policy': 'segment-vad/word-no-vad/word-vad-v1', 'audio_seconds': duration, 'attempts': []}

    def save_audit():
        if request.get('diagnostic_path'):
            atomic_json(Path(request['diagnostic_path']), audit)
    decode_modes = ((True, False), (False, True), (True, True))
    for (attempt_index, (vad, word_times)) in enumerate(decode_modes):
        last_attempt = attempt_index == len(decode_modes) - 1
        attempt = {'vad_filter': vad, 'word_timestamps': word_times, 'hallucination_silence_threshold': None if vad else 1.0, 'started_at_unix': time.time()}
        audit['attempts'].append(attempt)
        try:
            (segments, info) = _rb_call('whisper_transcribe_frontend_vad', recognizer.transcribe, request['wav_path'], language=section.get('language', 'en'), beam_size=5, vad_filter=vad, condition_on_previous_text=False, word_timestamps=word_times, hallucination_silence_threshold=None if vad else 1.0, clip_timestamps='0' if vad else [0.0, duration])
            with timed('whisper_transcription_consume', vad_filter=vad, beam_size=5):
                decoded = list(segments)
            segment_tokens = sum((len(s.tokens) for s in decoded))
            segments = [{'start': float(s.start), 'end': float(s.end), 'text': s.text, 'words': [{'word': word.word, 'start': float(word.start), 'end': float(word.end), 'probability': word.probability} for word in getattr(s, 'words', None) or []]} for s in decoded]
            attempt['raw_segments'] = segments
            attempt['whisper_segment_output_tokens'] = segment_tokens
            save_audit()
            if not segments and attempt_index > 0 and audit['attempts'][0].get('raw_segments'):
                from faster_whisper.vad import get_speech_timestamps, VadOptions
                detected = diarizer(audio)
                diarization = detected[['start', 'end', 'speaker']].to_dict('records')
                minimum = json.loads((ROOT / 'configs/processing_config.json').read_text())['min_duration_for_audio']
                (permitted, evidence) = short_speech_consensus(_rb_call('silero_vad', get_speech_timestamps, audio, VadOptions()), diarization, minimum)
                attempt['empty_fallback_evidence'] = evidence
                save_audit()
                if not permitted:
                    raise ValueError('Fallback lost speech that independent detectors cannot exclude under the duration cutoff')
            if not segments:
                audit['status'] = 'complete'
                save_audit()
                return {'segments': [], 'language': info.language, 'whisper_segment_output_tokens': segment_tokens, 'boundary_policy': BOUNDARY_POLICY}
            (segments, corrections) = bounded_segments(segments, duration)
            attempt['pre_alignment_corrections'] = corrections
            with timed('wav2vec2_alignment'):
                aligned = whisperx.align(segments, aligner, align_metadata, audio, device, return_char_alignments=False)
            attempt['aligned_segments'] = aligned['segments']
            save_audit()
            (aligned['segments'], corrections) = bounded_segments(aligned['segments'], duration)
            attempt['post_alignment_corrections'] = corrections
            with timed('pyannote_pipeline'):
                speakers = diarizer(audio)
            with timed('word_speaker_assignment'):
                result = whisperx.assign_word_speakers(speakers, aligned)
            evidence = speakers[['start', 'end', 'speaker']].to_dict('records') if hasattr(speakers, 'to_dict') else []
            attempt['diarization_segments'] = evidence
            attempt['speaker_segments_before_gap_fill'] = result['segments']
            save_audit()
            minimum = json.loads((ROOT / 'configs/processing_config.json').read_text())['min_duration_for_audio']
            (result['segments'], excluded) = exclude_unlabelled_short_segments(result['segments'], minimum)
            attempt['duration_filtered_unlabelled'] = excluded
            (result['segments'], changes) = fill_short_speaker_gaps(result['segments'], evidence)
            attempt['speaker_gap_corrections'] = changes
            attempt['speaker_segments'] = result['segments']
            normalize_turns(whisperx_turns(result), duration)
            audit['status'] = 'complete'
            save_audit()
            return {'segments': result['segments'], 'language': info.language, 'whisper_segment_output_tokens': sum((a.get('whisper_segment_output_tokens', 0) for a in audit['attempts'])), 'boundary_policy': BOUNDARY_POLICY, 'vad_filter': vad}
        except ValueError as exc:
            attempt['error'] = str(exc)
            audit['status'] = 'failed' if last_attempt else 'retrying'
            save_audit()
            if last_attempt:
                raise ValueError(f'WhisperX validation failed after segment-VAD, word-no-VAD and word-VAD attempts; audio={duration:.6f}: {exc}') from exc
if __name__ == '__main__':
    serve(handle)
