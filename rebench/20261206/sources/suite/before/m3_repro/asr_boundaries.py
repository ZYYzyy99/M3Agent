"""Auditable bounds repair for local WhisperX only; remote ASR stays strict."""
import copy
import math

BOUNDARY_POLICY = 'whisperx-bounds-v1'
END_TOLERANCE_SECONDS = 0.2


def bounded_segments(segments, duration):
    """Repair small end overhangs; recover from fully timed words when possible.

    Never drop text, fabricate speakers or accept wholly out-of-audio turns.
    Returns copies plus an audit trail; failure triggers one different ASR attempt.
    """
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Invalid audio duration: %r' % duration)
    result, corrections = copy.deepcopy(segments), []
    for i, seg in enumerate(result):
        start, end = float(seg['start']), float(seg['end'])
        def valid(a, b):
            return all(math.isfinite(v) for v in (a, b)) and 0 <= a < b and a < duration
        if not valid(start, end):
            raise ValueError(f'Segment {i} invalid boundaries {start}:{end}; audio={duration}')
        words = [w for w in seg.get('words', []) if w.get('word', '').strip()]
        if end > duration + END_TOLERANCE_SECONDS:
            timed = all('start' in w and 'end' in w and
                        valid(float(w['start']), float(w['end'])) and
                        float(w['end']) <= duration + END_TOLERANCE_SECONDS for w in words)
            if not words or not timed:
                raise ValueError(f'Segment {i} end={end:.6f}, audio={duration:.6f}, '
                                 f'overrun={end-duration:.6f}; no complete valid word alignment')
            # Only substitute boundaries when every textual word is represented.
            import re
            tokens = lambda s: re.sub(r'\W+', '', s).casefold()
            if tokens(' '.join(w['word'] for w in words)) != tokens(seg['text']):
                raise ValueError(f'Segment {i} incomplete aligned text; refusing word recovery')
            recovered = (min(float(w['start']) for w in words),
                         max(float(w['end']) for w in words))
            corrections.append({'segment': i, 'kind': 'word_recovery',
                                'before': [start, end], 'after': list(recovered)})
            start, end = recovered
        if end > duration:
            corrections.append({'segment': i, 'kind': 'end_clamp',
                                'before': end, 'after': duration})
            end = duration
        seg['start'], seg['end'] = start, end
        for j, word in enumerate(words):
            if 'start' not in word or 'end' not in word:
                continue  # Existing speaker/text validation handles untimed words.
            a, b = float(word['start']), float(word['end'])
            if (not all(math.isfinite(v) for v in (a, b)) or
                    not 0 <= a <= b <= duration + END_TOLERANCE_SECONDS or a >= duration):
                raise ValueError(f'Segment {i} word {j} invalid {a}:{b}; audio={duration}')
            if b > duration:
                corrections.append({'segment': i, 'word': j, 'kind': 'word_end_clamp',
                                    'before': b, 'after': duration})
                word['end'] = duration
    return result, corrections
