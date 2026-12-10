"""Turn-based ASR adapters. Speaker labels remain local to each request."""
import io
import json
import math
import os
from pathlib import Path
import time
import hashlib
import tempfile

import requests

from .config import ConfigurationError, load_config, secret, setting
from .metrics import record

_local_worker = None


def close_local_asr():
    global _local_worker
    if _local_worker is not None:
        _local_worker.close()
        _local_worker = None


def whisperx_turns(payload):
    """Split speaker changes inside ASR segments, keeping word-aligned boundaries."""
    if not isinstance(payload.get('segments'), list):
        raise ValueError('WhisperX response has no segment list')
    turns = []
    for segment in payload['segments']:
        words = segment.get('words', [])
        labels = {w.get('speaker') for w in words if w.get('speaker') is not None}
        if len(labels) <= 1 and segment.get('speaker') is not None:
            label = next(iter(labels), segment['speaker'])
            turns.append({'start': segment['start'], 'end': segment['end'],
                          'text': segment['text'], 'speaker': label})
            continue
        if not words:
            raise ValueError('Speech segment lacks speaker-aligned words')
        current = None
        for i, word in enumerate(words):
            label = word.get('speaker')
            text = word.get('word', '').strip()
            if not text:
                continue
            if label is None or 'start' not in word or 'end' not in word:
                # Untimed punctuation/numbers may join a turn only when bounded
                # by the same speaker on both sides; never guess a speaker change.
                next_label = next((w.get('speaker') for w in words[i+1:] if w.get('speaker') is not None), None)
                if current is not None and next_label == current['speaker'] and label in (None, next_label):
                    current['text'] += ' ' + text
                    continue
                raise ValueError('Ambiguous untimed word at speaker boundary')
            if current is None or current['speaker'] != label:
                current = {'start': float(word['start']), 'end': float(word['end']),
                           'text': text, 'speaker': label}
                turns.append(current)
            else:
                current['end'] = float(word['end'])
                current['text'] += ' ' + text
    return turns


def local_asr_signature():
    section = load_config()['asr']['whisperx']
    from .config import validate_local_asr
    validate_local_asr(section)
    revisions = {}
    for name in ('checkpoint', 'alignment_checkpoint', 'diarization_checkpoint'):
        folder = Path(section[name])
        manifest = folder / 'm3-model-manifest.json'
        revisions[name] = json.loads(manifest.read_text())['revision']
    return {'provider': 'whisperx', 'models': revisions,
            'language': section.get('language', 'en'), 'turn_schema_version': 1}


def local_transcribe(wav_bytes, context_key):
    global _local_worker
    from .local_rpc import LocalWorker
    from .config import ROOT
    from pydub import AudioSegment
    section = load_config()['asr']['whisperx']
    signature = local_asr_signature()
    audio = AudioSegment.from_wav(io.BytesIO(wav_bytes)).set_channels(1).set_frame_rate(16000).set_sample_width(2)
    buffer = io.BytesIO()
    audio.export(buffer, format='wav')
    normalized = buffer.getvalue()
    audio_hash = hashlib.sha256(normalized).hexdigest()
    cache = Path(context_key).with_name(Path(context_key).stem + '_asr.json')
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved['signature'] != signature or saved['audio_sha256'] != audio_hash:
            raise ValueError('ASR cache provenance mismatch; use a new run ID')
        return saved['turns']
    if _local_worker is None:
        visible = ''
        if section.get('device', 'cuda') != 'cpu':
            if os.environ.get('M3_GPU_SELECTION_VALIDATED') != '1':
                raise ConfigurationError('Select idle ASR GPU using the project CLI')
            visible = os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0]
        _local_worker = LocalWorker(section['python'], 'm3_repro.whisper_worker',
            cuda_visible=visible, timeout=section.get('timeout_seconds', 600))
    temp_dir = ROOT / 'output/runtime/asr-inputs'
    temp_dir.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()
    with tempfile.NamedTemporaryFile(suffix='.wav', dir=temp_dir) as wav:
        wav.write(normalized); wav.flush()
        payload = _local_worker.request({'wav_path': wav.name,
            'diagnostic_path': str(cache.with_name(cache.stem + '_diagnostics.json'))})
    turns = normalize_turns(whisperx_turns(payload), len(audio)/1000)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix('.partial')
    temporary.write_text(json.dumps({'signature': signature, 'audio_sha256': audio_hash,
        'turns': turns, 'boundary_policy': payload.get('boundary_policy'),
        'vad_filter': payload.get('vad_filter')}, ensure_ascii=True))
    temporary.replace(cache)
    record('asr', ok=True, provider='whisperx', seconds=time.perf_counter()-begin,
           audio_seconds=len(audio)/1000, turns=len(turns), billable_api_tokens=0,
           whisper_segment_output_tokens=payload.get('whisper_segment_output_tokens'))
    return turns


def timestamp_ms(value):
    if isinstance(value, (float, int)):
        return round(float(value) * 1000)
    minutes, seconds = value.split(':')
    seconds = float(seconds)
    if int(minutes) < 0 or not 0 <= seconds < 60:
        raise ValueError('Invalid MM:SS timestamp')
    return int(minutes) * 60000 + round(seconds * 1000)


def format_timestamp(seconds):
    ms = round(seconds * 1000)
    return f'{ms // 60000:02d}:{(ms % 60000) / 1000:06.3f}'


def normalize_turns(turns, duration):
    result = []
    for turn in turns:
        start, end = float(turn['start']), float(turn['end'])
        text = turn['text'].strip()
        if not text:
            continue
        if not all(math.isfinite(x) for x in (start, end)) or start < 0 or end <= start:
            raise ValueError('Invalid ASR turn boundaries')
        if end > duration + 0.05:
            raise ValueError(f'ASR end={end:.6f}s exceeds audio={duration:.6f}s by {end-duration:.6f}s')
        if turn.get('speaker') is None:
            raise ValueError('ASR result lacks diarization labels')
        end = min(end, duration)
        result.append({'start_time': format_timestamp(start), 'end_time': format_timestamp(end),
                       'asr': text, 'duration': end-start, 'speaker': str(turn['speaker']),
                       'start_seconds': start, 'end_seconds': end})
    return sorted(result, key=lambda x: (x['start_seconds'], x['end_seconds']))


def deepgram_turns(payload):
    data = payload.get('results')
    if not isinstance(data, dict) or not any(k in data for k in ('channels','utterances')):
        raise ValueError('Invalid Deepgram transcription response')
    utterances = data.get('utterances')
    if utterances is None:
        channels = data.get('channels', [])
        texts = [a.get('transcript', '') for c in channels for a in c.get('alternatives', [])]
        if any(t.strip() for t in texts):
            raise ValueError('Deepgram response lacks utterances; diarization required')
        return []
    turns = []
    for utterance in utterances:
        words = utterance.get('words', [])
        speakers = {w.get('speaker') for w in words}
        if len(speakers) > 1:
            current = None
            for word in words:
                speaker = word.get('speaker')
                text = word.get('punctuated_word', word.get('word', ''))
                if current is None or current['speaker'] != speaker:
                    current = {'start': word['start'], 'end': word['end'], 'text': text, 'speaker': speaker}
                    turns.append(current)
                else:
                    current['end'] = word['end']
                    current['text'] += ' ' + text
        else:
            turns.append({'start': utterance['start'], 'end': utterance['end'],
                          'text': utterance['transcript'],
                          'speaker': utterance.get('speaker', next(iter(speakers), None))})
    return turns


def fun_asr_turns(payload):
    turns = []
    if not isinstance(payload.get('transcripts'), list):
        raise ValueError('Invalid Fun-ASR transcription response')
    for transcript in payload['transcripts']:
        for sentence in transcript.get('sentences', []):
            turns.append({'start': sentence['begin_time']/1000,
                          'end': sentence['end_time']/1000, 'text': sentence['text'],
                          'speaker': sentence.get('speaker_id')})
    return turns


def transcribe_audio(wav_bytes, context_key):
    from pydub import AudioSegment
    cfg = load_config()['asr']
    provider = cfg.get('provider')
    if provider == 'whisperx':
        return local_transcribe(wav_bytes, context_key)
    if provider not in ('deepgram', 'fun_asr'):
        raise ConfigurationError('Select an ASR provider in configs/repro.json')
    section = cfg[provider]
    key = secret(section)
    audio = AudioSegment.from_wav(io.BytesIO(wav_bytes)).set_channels(1).set_frame_rate(16000).set_sample_width(2)
    duration = len(audio)/1000
    buffer = io.BytesIO()
    audio.export(buffer, format='wav')
    begin = time.perf_counter()
    session = requests.Session()
    try:
        if provider == 'deepgram':
            response = session.post(setting(section, 'base_url').rstrip('/') + '/v1/listen',
                headers={'Authorization': 'Token ' + key, 'Content-Type': 'audio/wav'},
                params={'model': section['model'], 'language': section.get('language', 'en'),
                        'diarize': 'true', 'utterances': 'true', 'punctuate': 'true'},
                data=buffer.getvalue(), timeout=(20, section.get('timeout_seconds', 120)))
            response.raise_for_status()
            payload = response.json()
            turns = deepgram_turns(payload)
            request_id = payload.get('metadata', {}).get('request_id')
        else:
            mapping_path = os.environ.get('M3_ASR_URL_MAP', '')
            if not mapping_path:
                raise ConfigurationError('Fun-ASR requires M3_ASR_URL_MAP: clip key to accessible mono WAV URL')
            mapping = json.loads(Path(mapping_path).read_text())
            clip_key = Path(context_key).stem.removesuffix('_voices')
            url = mapping.get(context_key, mapping.get(clip_key))
            if not url or not url.startswith(('https://', 'http://', 'oss://')):
                raise ConfigurationError('Missing accessible audio URL for ' + clip_key)
            base = setting(section, 'base_url').rstrip('/')
            headers = {'Authorization': 'Bearer ' + key, 'X-DashScope-Async': 'enable'}
            response = session.post(base+'/api/v1/services/audio/asr/transcription', headers=headers,
                json={'model': section['model'], 'input': {'file_urls': [url]},
                      'parameters': {'diarization_enabled': True, 'language_hints': [section.get('language', 'en')]}}, timeout=(20,60))
            response.raise_for_status()
            task_id = response.json()['output']['task_id']
            deadline = time.monotonic()+section.get('poll_timeout_seconds', 300)
            while True:
                response = session.get(base+'/api/v1/tasks/'+task_id, headers={'Authorization': 'Bearer '+key}, timeout=(20,60))
                response.raise_for_status()
                output = response.json()['output']
                if output['task_status'] == 'SUCCEEDED':
                    break
                if output['task_status'] in ('FAILED','CANCELED'):
                    raise RuntimeError('Fun-ASR task failed; task ID: '+task_id)
                if time.monotonic() > deadline:
                    raise TimeoutError('Fun-ASR polling timed out; task ID: '+task_id)
                time.sleep(3)
            result = output['results'][0]
            transcript_url = result.get('transcription_url')
            if not transcript_url:
                raise RuntimeError('Fun-ASR completed without transcription URL')
            response = session.get(transcript_url, timeout=(20,60))
            response.raise_for_status()
            turns = fun_asr_turns(response.json())
            request_id = task_id
        normalized = normalize_turns(turns, duration)
        record('asr', ok=True, provider=provider, seconds=time.perf_counter()-begin,
               audio_seconds=duration, turns=len(normalized), request_id=request_id)
        return normalized
    except Exception as exc:
        record('asr', ok=False, provider=provider, seconds=time.perf_counter()-begin,
               audio_seconds=duration, error_type=type(exc).__name__)
        raise
    finally:
        session.close()
