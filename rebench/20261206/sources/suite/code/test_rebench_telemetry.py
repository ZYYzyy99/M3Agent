import json
import multiprocessing
import os
from pathlib import Path
import pytest
import rebench_telemetry as t


class Tensor:
    def __init__(self, values): self.values=values
    def tolist(self): return self.values


def test_prompt_eos_ttft_tpot_boundaries():
    stamps=iter([12.0, 12.5, 13.0])
    observer=t.TokenObserver(clock=lambda:next(stamps))
    observer.put(Tensor([[100,101,102]]))
    for token in (7,8,151645): observer.put(Tensor([token]))
    observer.end()
    m=observer.metrics(10.0,11.0,14.0)
    assert observer.prompt_ids==[100,101,102]
    assert m['output_token_ids']==[7,8,151645]
    assert m['observed_output_tokens']==3
    assert m['ttft_request_s']==2.0 and m['ttft_model_s']==1.0
    assert m['tpot_s']==0.5 and m['decode_tokens_per_s']==2.0


def test_no_or_one_generated_token_has_no_tpot():
    o=t.TokenObserver(clock=lambda:2.0);o.put(Tensor([[1,2]]))
    assert o.metrics(0,1,3)['ttft_model_s'] is None
    o.put(Tensor([151645]))
    assert o.metrics(0,1,3)['tpot_s'] is None


@pytest.fixture
def env(tmp_path,monkeypatch):
    for key,value in {'M3_REBENCH_EVENTS':str(tmp_path),'M3_REBENCH_SUITE':'test-suite',
                      'M3_REBENCH_EXPERIMENT':'test-exp','M3_REBENCH_SESSION':'test-session'}.items():
        monkeypatch.setenv(key,value)
    return tmp_path


def test_nested_failure_unknown_usage_and_context_restoration(env):
    with t.context(unit_id='32',call_id='logical',request_id='attempt1'):
        with pytest.raises(ValueError):
            with t.timed('outer'):
                with t.timed('inner'):
                    t.record('memorization_inference',ok=False,output_tokens=None)
                    raise ValueError('synthetic')
    rows=t.merge_events(env)
    ends=[x for x in rows if x['event_type']=='span_end']
    assert len(ends)==2 and all(x['status']=='failed' for x in ends)
    inner=next(x for x in ends if x['stage']=='inner')
    outer=next(x for x in ends if x['stage']=='outer')
    assert inner['parent_span_id']==outer['span_id']
    model=next(x for x in rows if x['stage']=='memorization_inference')
    assert model['output_tokens'] is None and model['unit_id']=='32'
    assert t.CONTEXT.get()=={}


def write_many(n):
    for i in range(n):t.record('concurrency',index=i)


def test_multiprocess_files_and_merge_dedup(env):
    processes=[multiprocessing.Process(target=write_many,args=(100,)) for _ in range(3)]
    for p in processes:p.start()
    for p in processes:p.join();assert p.exitcode==0
    assert len(t.merge_events(env))==300
    source=next(env.glob('events.*.jsonl'))
    (env/'events.copy.jsonl').write_bytes(source.read_bytes())
    assert len(t.merge_events(env))==300


def test_monitoring_io_failure_does_not_change_business(env,monkeypatch):
    def broken(*args,**kwargs):raise OSError('synthetic write failure')
    monkeypatch.setattr(Path,'open',broken)
    value=0
    with t.timed('business'):
        t.record('memory',ok=True)
        value=42
    assert value==42


def test_strict_json_rejects_nonfinite_and_marks_gap(env):
    t.record('bad',seconds=float('nan'))
    assert not list(env.glob('events.*.jsonl'))
    assert (env/'monitoring_incomplete.txt').exists()


def test_new_guard_always_tries_baseline_including_32():
    from deployment.memory_repetition_guard import plans_for_clip,POLICY
    assert POLICY['version']=='memory-repetition-recovery-rebench-v3'
    assert POLICY['known_failed_clip_ids']==[]
    for clip in ('0','32','109','285'):
        assert [x['name'] for x in plans_for_clip(clip)]==['baseline','anti_repeat_1','anti_repeat_2']


def test_nearest_rank():
    assert t.nearest_rank([1,2,3,4],.5)==2
    assert t.nearest_rank([1,2,3,4],.95)==4
    assert t.nearest_rank([],.95) is None


def test_model_span_start_is_not_counted_as_end(env):
    with t.timed('asr'):
        pass
    rows=t.merge_events(env)
    assert len([x for x in rows if x['event_type']=='span_start'])==1
    ends=[x for x in rows if x['event_type']=='model_call_end']
    assert len(ends)==1 and ends[0]['call_id'] and ends[0]['request_id']


def test_observer_failure_is_fail_open_and_latency_is_unknown(env):
    class Broken:
        def tolist(self):raise OSError('synthetic callback failure')
    o=t.TokenObserver();o.put(Broken());o.put(Tensor([7]));o.end()
    metrics=o.metrics(0,1,3)
    assert not metrics['token_observer_complete']
    assert metrics['ttft_model_s'] is None and metrics['tpot_s'] is None
    assert (env/'monitoring_incomplete.txt').exists()


def test_thread_context_is_forwarded(env):
    with t.context(unit_id='thread-unit'):
        with t.ContextExecutor(max_workers=2) as executor:
            list(executor.map(lambda i:t.record('thread',index=i),range(12)))
    assert all(r['unit_id']=='thread-unit' for r in t.merge_events(env))


def test_embedding_logical_id_stays_stable_but_requests_are_distinct(env):
    @t.logical_embedding
    def encode(texts,*,role):t.record('embedding',ok=True,role=role,local_input_tokens=3)
    with t.context(unit_id='clip-1'):
        encode(['hello'],role='document');encode(['hello'],role='document')
    rows=t.merge_events(env)
    assert rows[0]['call_id']==rows[1]['call_id']
    assert rows[0]['request_id']!=rows[1]['request_id']


def test_api_retry_ids_and_unknown_failed_usage(env,monkeypatch):
    from types import SimpleNamespace
    import m3_repro.clients as clients
    monkeypatch.setattr(clients.time,'sleep',lambda n:None)
    counter=[]
    class Retryable(Exception):status_code=429
    def operation():
        counter.append(1)
        if len(counter)==1:raise Retryable()
        return SimpleNamespace(model='deepseek-flash',id='provider-id',system_fingerprint=None,usage=SimpleNamespace(model_dump=lambda:{'prompt_tokens':7,'completion_tokens':3,'total_tokens':10}))
    with t.context(unit_id='question-1',control_call_id='stable-control'):
        clients.request_with_retry('control',{'max_attempts':3,'model':'deepseek-flash'},operation)
        assert t.CONTEXT.get()['unit_id']=='question-1'
    rows=t.merge_events(env)
    assert len(rows)==2 and all(r['call_id']=='stable-control' for r in rows)
    assert rows[0]['request_id']!=rows[1]['request_id']
    failed=next(r for r in rows if not r['ok']);success=next(r for r in rows if r['ok'])
    assert failed.get('usage') is None and success['usage']['total_tokens']==10
    assert success['provider_request_id']=='provider-id'
