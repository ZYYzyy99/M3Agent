"""Run-scoped, fail-open telemetry; no model imports or credentials."""
import contextlib
import contextvars
import datetime
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid
import functools
from concurrent.futures import ThreadPoolExecutor as BaseExecutor

CONTEXT = contextvars.ContextVar('rebench_context', default={})
LOCK = threading.Lock()


class ContextExecutor(BaseExecutor):
    def submit(self, fn, /, *args, **kwargs):
        ctx=contextvars.copy_context()
        return super().submit(ctx.run, fn, *args, **kwargs)


def measured(stage):
    def decorate(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            with timed(stage):
                result=fn(*args, **kwargs)
                if stage=='memory_cache_read':record('memory_cache_access',cache_hit=result is not None)
                if stage=='checkpoint_restore':record('checkpoint_reuse',completed_clips_reused=int(result[1])+1)
                if stage=='media_frame_sampling':record('sampled_frames',unique_frames_in_clip=len(result),sampling_fps=kwargs.get('sample_fps'))
                return result
        return wrapped
    return decorate


def measured_call(stage,fn,*args,**kwargs):
    with timed(stage):
        result=fn(*args,**kwargs)
        if stage=='voice_forward':
            import torch
            if isinstance(result,torch.Tensor) and result.is_cuda:torch.cuda.synchronize(result.device)
            record('voice_forward_shape',input_shapes=[list(a.shape) for a in args if hasattr(a,'shape')],output_shape=list(result.shape),dtype=str(result.dtype),device=str(result.device))
        return result


def measured_subprocess(fn,*args,**kwargs):
    command=args[0] if args else kwargs.get('args',[])
    stage='video_reencode' if '-c:v' in command else 'audio_export'
    with timed(stage):
        return fn(*args,**kwargs)


def instrument_face(app):
    try:
        for name,model in app.models.items():
            session=model.session
            if getattr(session,'_rebench_instrumented',False):continue
            original=session.run
            def run(outputs,feed,*args,_original=original,_name=name,_session=session,**kwargs):
                started=time.perf_counter()
                try:return _original(outputs,feed,*args,**kwargs)
                finally:
                    record('face_onnx_forward',model_role=_name,seconds=time.perf_counter()-started,
                           input_shapes={k:list(v.shape) for k,v in feed.items()},
                           providers=_session.get_providers(),device='cpu',
                           intra_op_threads=_session.get_session_options().intra_op_num_threads,
                           inter_op_threads=_session.get_session_options().inter_op_num_threads)
            session.run=run;session._rebench_instrumented=True
    except Exception as exc:gap(exc)
    return app


def seed_all(seed=42):
    import random
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(4)
    record('random_state',seed=seed,torch_threads=torch.get_num_threads(),
           deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
           cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
           cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark,
           cudnn_deterministic=torch.backends.cudnn.deterministic,
           residual_nondeterminism='GPU kernels, multithread face completion order, API generation and network scheduling')


def logical_embedding(fn):
    @functools.wraps(fn)
    def wrapped(texts,*,role):
        import hashlib
        digest=hashlib.sha256(json.dumps(list(texts),ensure_ascii=False).encode()).hexdigest()
        call='embedding:'+os.environ.get('M3_REBENCH_EXPERIMENT','test')+':'+str(CONTEXT.get().get('unit_id'))+':'+role+':'+digest
        with context(call_id=call,request_id=uuid.uuid4().hex):return fn(texts,role=role)
    return wrapped


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def gap(error):
    try:
        with (Path(os.environ['M3_REBENCH_EVENTS']) / 'monitoring_incomplete.txt').open('a', encoding='utf-8') as f:
            f.write(now() + ' ' + type(error).__name__ + '\n')
    except Exception:
        pass


def record(stage, **fields):
    try:
        out = Path(os.environ['M3_REBENCH_EVENTS'])
        ctx = CONTEXT.get()
        end = datetime.datetime.now(datetime.timezone.utc)
        duration = fields.get('seconds')
        item = dict(schema_version=2, event_id=uuid.uuid4().hex,
                    suite_id=os.environ['M3_REBENCH_SUITE'],
                    experiment_id=os.environ['M3_REBENCH_EXPERIMENT'], run_id='run-001',
                    session_id=os.environ['M3_REBENCH_SESSION'], pid=os.getpid(),
                    video_id=os.environ.get('M3_REBENCH_VIDEO'), timezone='Asia/Shanghai',
                    pipeline_stage=os.environ.get('M3_REBENCH_STAGE'),
                    unit_id=fields.get('clip_id', ctx.get('unit_id')),
                    span_id=ctx.get('span_id'), parent_span_id=ctx.get('parent_span_id'),
                    call_id=ctx.get('call_id'), request_id=ctx.get('request_id'),
                    attempt=ctx.get('attempt'), strategy=ctx.get('strategy'),
                    round=ctx.get('round'),
                    condition=ctx.get('condition'),
                    stage=stage, event_type='observation', end_time_utc=end.isoformat(),
                    monotonic_s=time.perf_counter(), duration_s=duration,
                    status='success' if fields.get('ok') is True else 'failed' if fields.get('ok') is False else 'observed')
        item.update(fields)
        if duration is not None:
            item['start_time_utc'] = (end-datetime.timedelta(seconds=duration)).isoformat()
        # API server identifiers are separate from physical-attempt identifiers.
        if stage == 'control' and fields.get('request_id'):
            item['provider_request_id'] = fields['request_id']
            item['request_id'] = ctx.get('request_id') or uuid.uuid4().hex
        if stage in ('control', 'memorization_inference', 'embedding', 'asr') and fields.get('event_type') != 'span_start':
            item['event_type'] = 'model_call_end'
            item['request_id'] = item.get('request_id') or uuid.uuid4().hex
            item['call_id'] = item.get('call_id') or uuid.uuid4().hex
            if stage=='asr' and not ctx.get('call_id'):
                item['call_id']='asr:'+os.environ['M3_REBENCH_EXPERIMENT']+':'+str(item['unit_id'])
            item['api_cost'] = None
            item['api_cost_reason'] = 'unavailable' if stage == 'control' else 'not_applicable'
        payload = json.dumps(item, ensure_ascii=False, allow_nan=False)+'\n'
        out.mkdir(parents=True, exist_ok=True)
        with LOCK, (out / ('events.'+str(os.getpid())+'.jsonl')).open('a', encoding='utf-8') as f:
            f.write(payload)
    except Exception as exc:
        gap(exc)


@contextlib.contextmanager
def context(**fields):
    token = CONTEXT.set({**CONTEXT.get(), **fields})
    try:
        yield
    finally:
        CONTEXT.reset(token)


@contextlib.contextmanager
def timed(stage, **fields):
    outer = CONTEXT.get()
    span = uuid.uuid4().hex
    start = time.perf_counter()
    record(stage, event_type='span_start', span_id=span, parent_span_id=outer.get('span_id'), **fields)
    with context(span_id=span, parent_span_id=outer.get('span_id'),
                 unit_id=str(fields['clip_id']) if 'clip_id' in fields else outer.get('unit_id')):
        try:
            yield
        except BaseException as exc:
            record(stage, event_type='span_end', ok=False, seconds=time.perf_counter()-start,
                   error_type=type(exc).__name__, **fields)
            raise
        else:
            record(stage, event_type='span_end', ok=True, seconds=time.perf_counter()-start, **fields)


class TokenObserver:
    """Transformers streamer: first put is prompt; later puts contain raw tokens.

    Host .tolist() makes token availability observable and adds D2H/callback overhead.
    No per-token device-wide synchronize. Count includes any observed EOS.
    """
    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.prompt_seen = False
        self.prompt_ids = []
        self.ids = []
        self.times = []
        self.ended = False
        self.observation_failed = False

    def put(self, value):
        try:
            values = value.tolist()
            if values and isinstance(values[0], list):
                if len(values) != 1:raise ValueError('TokenObserver requires batch 1')
                values = values[0]
            if not self.prompt_seen:
                self.prompt_seen = True
                self.prompt_ids = values
                return
            stamp = self.clock()
            self.ids.extend(values)
            self.times.extend([stamp]*len(values))
        except Exception as exc:
            self.prompt_seen=True
            self.observation_failed=True
            gap(exc)

    def end(self):
        self.ended = True

    def metrics(self, request, generate, returned):
        n = len(self.ids)
        first = self.times[0] if n and not self.observation_failed else None
        last = self.times[-1] if n and not self.observation_failed else None
        decode = last-first if n >= 2 and first is not None and last is not None else None
        return dict(t_request=request, t_generate=generate, t_first=first, t_last=last,
                    t_return=returned, observed_output_tokens=n, output_token_ids=self.ids,
                    ttft_request_s=first-request if first is not None else None,
                    ttft_model_s=first-generate if first is not None else None,
                    tpot_s=decode/(n-1) if decode is not None else None,
                    decode_tokens_per_s=(n-1)/decode if decode is not None and decode > 0 else None,
                    output_tokens_per_call_s=n/(returned-request) if returned > request and n and not self.observation_failed else None,
                    token_observer_complete=not self.observation_failed,
                    eos_included_if_observed=True, token_observer_ended=self.ended,
                    token_timing_scope='host token availability; prompt excluded; callback and D2H overhead included')


def nearest_rank(values, p):
    values = sorted(v for v in values if v is not None and math.isfinite(v))
    return values[math.ceil(p*len(values))-1] if values else None


def merge_events(directory):
    events = {}
    for path in sorted(Path(directory).glob('events.*.jsonl')):
        with path.open(encoding='utf-8') as f:
            for line_no, line in enumerate(f, 1):
                item = json.loads(line)
                key = item['event_id']
                if key in events and events[key] != item:
                    raise ValueError('Conflicting event_id: '+key)
                events[key] = item
    result = sorted(events.values(), key=lambda x:(x['end_time_utc'], x['event_id']))
    ends = set()
    for event in result:
        if event.get('event_type') == 'model_call_end' and event.get('request_id'):
            key = (event['stage'], event['request_id'])
            if key in ends:
                raise ValueError('Duplicate canonical model end: '+str(key))
            ends.add(key)
    return result
