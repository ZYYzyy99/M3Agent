"""Run-scoped recovery for malformed or looping memory generations."""
import contextvars
from rebench_telemetry import CONTEXT
import hashlib
import json
import math
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from transformers import StoppingCriteria, StoppingCriteriaList, LogitsProcessor, LogitsProcessorList, NoRepeatNGramLogitsProcessor

POLICY = {
    'version': 'memory-repetition-recovery-rebench-v3',
    'ngram_scope': 'generated_tokens_only',
    'raw_audio_enabled': True,
    'known_failed_clip_ids': [],
    'detection': {'min_span_tokens': 128, 'min_repeats': 8, 'max_period_tokens': 32, 'check_every_tokens': 8},
    'fallbacks': [
        {'name': 'anti_repeat_1', 'kwargs': {'repetition_penalty': 1.05, 'no_repeat_ngram_size': 20, 'renormalize_logits': True}},
        {'name': 'anti_repeat_2', 'kwargs': {'repetition_penalty': 1.1, 'no_repeat_ngram_size': 20, 'renormalize_logits': True, 'temperature': 0.2, 'top_p': 0.9}},
    ],
    'acceptance': 'complete JSON with the original memory schema; no output repair or audio removal',
}
ACTIVE = contextvars.ContextVar('memory_decode_strategy', default=None)


def repeated_tail(tokens, min_span=128, min_repeats=8, max_period=32):
    """Detect sustained contiguous token cycles, not ordinary repeated entities."""
    for period in range(1, max_period + 1):
        repeats = max(min_repeats, math.ceil(min_span / period))
        span = period * repeats
        if len(tokens) < span:
            continue
        block = tokens[-period:]
        if all(tokens[-span + i] == block[i % period] for i in range(span)):
            return {'period_tokens': period, 'repeats': repeats, 'span_tokens': span}
    return None


class RepetitionLoopCriteria(StoppingCriteria):
    def __init__(self, prompt_tokens, stats):
        self.prompt_tokens = prompt_tokens
        self.stats = stats

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids.shape[1] - self.prompt_tokens
        if generated < 128 or generated % 8:
            return False
        # Single-item inference is the established project policy.
        if input_ids.shape[0] != 1:
            raise ValueError('Repetition guard expects batch size one')
        start = max(self.prompt_tokens, input_ids.shape[1] - 256)
        match = repeated_tail(input_ids[0, start:].tolist())
        if match:
            self.stats.update(repetition_detected=True, generated_tokens=generated, repetition=match)
            return True
        return False


class GeneratedOnlyNoRepeatNGram(LogitsProcessor):
    def __init__(self, ngram_size, prompt_tokens):
        self.processor = NoRepeatNGramLogitsProcessor(ngram_size)
        self.prompt_tokens = prompt_tokens
    def __call__(self, input_ids, scores):
        return self.processor(input_ids[:, self.prompt_tokens:], scores)


@contextmanager
def guarded_projection(chat, original_projection, lm_head):
    active = ACTIVE.get()
    with original_projection(lm_head) as projection:
        if active is None:
            yield projection
            return
        original_generate = chat.thinker.generate
        def generate(*args, **kwargs):
            kwargs.update(active['kwargs'])
            prompt_tokens = int(kwargs['input_ids'].shape[1])
            ngram_size = kwargs.pop('no_repeat_ngram_size', 0)
            if ngram_size:
                processors = list(kwargs.get('logits_processor') or [])
                processors.append(GeneratedOnlyNoRepeatNGram(ngram_size, prompt_tokens))
                kwargs['logits_processor'] = LogitsProcessorList(processors)
                kwargs['no_repeat_ngram_size'] = 0
            criteria = list(kwargs.get('stopping_criteria') or [])
            criteria.append(RepetitionLoopCriteria(int(kwargs['input_ids'].shape[1]), active['stats']))
            kwargs['stopping_criteria'] = StoppingCriteriaList(criteria)
            return original_generate(*args, **kwargs)
        chat.thinker.generate = generate
        try:
            yield projection
        finally:
            chat.thinker.generate = original_generate


def plans_for_clip(unit_id):
    baseline = {'name': 'baseline', 'kwargs': {}}
    return POLICY['fallbacks'] if str(unit_id) in POLICY['known_failed_clip_ids'] else [baseline] + POLICY['fallbacks']


def make_memory_generator(response_fn, messages_fn, prompt, decode_fn, record, context, artifacts):
    artifacts = Path(artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)
    def generate(video_context, model_type='sft'):
        messages = messages_fn([{'type': 'text', 'content': prompt}] + video_context)
        unit = str(context.get().get('unit_id', 'unknown'))
        last_error = None
        import os
        call_id = 'memory:' + os.environ.get('M3_REBENCH_EXPERIMENT','test') + ':' + unit
        for attempt, plan in enumerate(plans_for_clip(unit), 1):
            stats = {'repetition_detected': False}
            profile = {**plan, 'stats': stats}
            token = ACTIVE.set(profile)
            metric_token = CONTEXT.set({**CONTEXT.get(), 'call_id':call_id, 'request_id':uuid.uuid4().hex, 'attempt':attempt, 'strategy':plan['name']})
            started = time.perf_counter()
            response = None
            try:
                record('memory_decoding_policy', unit_id=unit, attempt=attempt, strategy=plan['name'], decoder_overrides=plan['kwargs'], raw_audio_enabled=True, policy_version=POLICY['version'])
                response, token_count = response_fn(messages)
                if stats['repetition_detected']:
                    raise ValueError('Sustained token repetition detected; incomplete output rejected')
                memories = decode_fn(response)
            except (ValueError, TypeError) as exc:
                last_error = exc
                record('memory_schema', ok=False, unit_id=unit, attempt=attempt, strategy=plan['name'], error_type=type(exc).__name__, repetition_detected=stats['repetition_detected'])
            else:
                record('memory_decoding_accepted', ok=True, unit_id=unit, attempt=attempt, strategy=plan['name'], repetition_detected=False, seconds=time.perf_counter()-started)
                return memories
            finally:
                ACTIVE.reset(token)
                CONTEXT.reset(metric_token)
                if response is not None:
                    value = {'unit_id': unit, 'attempt': attempt, 'strategy': plan['name'], 'decoder_overrides': plan['kwargs'], 'policy_version': POLICY['version'], 'raw_audio_enabled': True, 'response': response, 'stats': stats, 'seconds': time.perf_counter()-started}
                    target = artifacts / ('clip-' + unit + '-' + uuid.uuid4().hex + '.json')
                    tmp = target.with_suffix('.partial');tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False));tmp.replace(target)
        raise ValueError('Memory generation failed all bounded decoding strategies') from last_error
    return generate


def install_guard(record, context, artifacts):
    import mmagent.memory_processing_qwen as memory
    from mmagent.utils import chat_qwen
    if getattr(memory, '_repetition_guard_installed', False):
        raise RuntimeError('Repetition guard was already installed in this process')
    original_projection = chat_qwen.last_token_logits
    @contextmanager
    def projection(lm_head):
        with guarded_projection(chat_qwen, original_projection, lm_head) as value:
            yield value
    chat_qwen.last_token_logits = projection
    memory.generate_all_memories = make_memory_generator(
        memory.get_response, memory.generate_messages,
        memory.prompt_generate_memory_with_ids_sft, memory.decode_memories,
        record, context, artifacts,
    )
    memory._repetition_guard_installed = True
    return POLICY
