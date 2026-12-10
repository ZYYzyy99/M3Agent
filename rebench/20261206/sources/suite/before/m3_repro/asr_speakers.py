"""Resolve short uncovered word intervals using diarization timing evidence."""
import copy
import math


def fill_short_speaker_gaps(segments, diarization, max_gap=0.5):
    result, changes = copy.deepcopy(segments), []
    intervals = [(float(d['start']), float(d['end']), str(d['speaker'])) for d in diarization]
    for i, segment in enumerate(result):
        labels = {w.get('speaker') for w in segment.get('words', []) if w.get('speaker') is not None}
        if len(labels)<=1 and segment.get('speaker') is not None:
            continue  # Preserve the existing single-speaker segment path.
        for j, word in enumerate(segment.get('words', [])):
            if word.get('speaker') is not None or 'start' not in word or 'end' not in word:
                continue
            start, end = float(word['start']), float(word['end'])
            if not all(math.isfinite(t) for t in (start, end)) or end < start:
                raise ValueError('Cannot assign speaker to invalid word interval')
            candidates = [(max(a-end, start-b, 0.0), speaker, a, b) for a,b,speaker in intervals]
            if not candidates:
                raise ValueError('No diarization evidence for unlabeled word')
            gap = min(c[0] for c in candidates)
            nearest = [c for c in candidates if abs(c[0]-gap)<1e-6]
            labels = {c[1] for c in nearest}
            if gap > max_gap or len(labels)!=1:
                raise ValueError(f'Ambiguous speaker gap at word {i}:{j}: gap={gap}, labels={sorted(labels)}')
            speaker = next(iter(labels))
            word['speaker'] = speaker
            changes.append({'segment':i,'word':j,'text':word.get('word'), 'speaker':speaker,
                            'gap_seconds':gap,'evidence_intervals':[[c[2],c[3]] for c in nearest]})
    return result, changes


def exclude_unlabelled_short_segments(segments, min_duration):
    """Apply the existing voice-duration exclusion before requiring a label.

    Keep the original transcription in the audit trail. Never discard long
    unlabelled speech or remove already-labelled segments through this path.
    """
    kept, excluded = [], []
    for segment in copy.deepcopy(segments):
        duration=float(segment['end'])-float(segment['start'])
        labelled=segment.get('speaker') is not None or any(w.get('speaker') is not None for w in segment.get('words',[]))
        if not labelled and 0<=duration<float(min_duration):
            excluded.append({'text':segment['text'],'start':segment['start'],'end':segment['end'],
                             'duration':duration,'minimum_duration':float(min_duration),
                             'reason':'existing_min_duration_for_audio'})
        else:
            kept.append(segment)
    return kept, excluded


def short_speech_consensus(vad_chunks, diarization, min_duration, sample_rate=16000):
    """Confirm both detectors locate only speech below the existing duration cutoff.

    Use the full enclosing span, not summed voiced time, so separated words
    cannot be mistaken for one short utterance. This only resolves an empty
    alternate decode; it never creates a transcript or a speaker label.
    """
    def span(intervals):
        if not intervals:return 0.0
        values=[(float(a),float(b)) for a,b in intervals]
        if any(not all(math.isfinite(v) for v in pair) or pair[0]<0 or pair[1]<=pair[0] for pair in values):
            raise ValueError('Invalid independent speech interval')
        return max(b for a,b in values)-min(a for a,b in values)
    vad_span=span([(c['start']/sample_rate,c['end']/sample_rate) for c in vad_chunks])
    diar_span=span([(c['start'],c['end']) for c in diarization])
    evidence={'vad_enclosing_seconds':vad_span,'diarization_enclosing_seconds':diar_span,
              'minimum_duration':float(min_duration),'vad_chunks':vad_chunks,
              'diarization_segments':diarization,'reason':'existing_min_duration_for_audio'}
    return min_duration>0 and vad_span<min_duration and diar_span<min_duration,evidence
