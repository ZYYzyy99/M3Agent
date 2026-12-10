"""Theoretical major text-decoder arithmetic from all actual formal attempts."""
import json
from pathlib import Path
import sys
from rebench_common import ROOT,BASE,save,sha


def main():
    path=Path('/NVME2/liangh/models/M3-Agent-Memorization/config.json')
    config=json.loads(path.read_text())['text_config']
    assert not config['use_sliding_window']
    h=config['hidden_size'];intermediate=config['intermediate_size'];layers=config['num_hidden_layers']
    qheads=config['num_attention_heads'];kvheads=config['num_key_value_heads'];head_dim=h//qheads;vocab=config['vocab_size']
    # Q/K/V/O projections and three gated-MLP matrices, MAC=2 FLOPs.
    linear_per_position=4*h*h+4*h*(kvheads*head_dim)+6*h*intermediate
    all_results=[]
    for video in ('796','830','lvbench','shawshank'):
        folder=ROOT/'output/experiment_results'/('m3-rebench-20261206-'+video)/'run-001'
        attempts=[]
        for source in sorted(folder.glob('events.*.jsonl')):
            for line_number,line in enumerate(source.read_text().splitlines(),1):
                e=json.loads(line)
                if e['stage']!='memorization_inference':continue
                n=e.get('input_tokens');m=e.get('output_tokens')
                partial=m is None
                if partial:m=e.get('observed_output_tokens')
                if n is None or m is None or m<1:
                    attempts.append({'event_id':e['event_id'],'request_id':e.get('request_id'),'unit_id':e.get('unit_id'),'major_text_flops':None,'reason':'unavailable; complete input or at least one completed output step is unknown','source':str(source),'line':line_number});continue
                decode_steps=m-1
                parts={'prefill_linear':layers*n*linear_per_position,
                       'prefill_causal_qk_av':layers*2*h*n*(n+1),
                       'decode_linear':layers*decode_steps*linear_per_position,
                       'decode_qk_av':layers*4*h*(decode_steps*n+decode_steps*(decode_steps+1)//2),
                       'last_position_lm_head':m*2*h*vocab}
                attempts.append({'event_id':e['event_id'],'request_id':e.get('request_id'),'unit_id':e.get('unit_id'),
                     'input_tokens':n,'output_steps':m,'parts':parts,'major_text_flops':sum(parts.values()),
                     'scope':'known completed-step lower bound; unfinished work omitted' if partial else 'theoretical major operations for returned generation attempt, including rejected JSON/recovery',
                     'partial_lower_bound':partial,'source':str(source),'line':line_number})
        complete=[r for r in attempts if r.get('major_text_flops') is not None and not r.get('partial_lower_bound')]
        partial=[r for r in attempts if r.get('major_text_flops') is not None and r.get('partial_lower_bound')]
        all_results.append({'video_id':video,'attempts':attempts,'known_complete_attempts':len(complete),
              'known_complete_major_text_flops':sum(r['major_text_flops'] for r in complete) if complete else None,
              'failed_partial_major_ops_lower_bound':sum(r['major_text_flops'] for r in partial) if partial else None,
              'unknown_attempts':sum(r.get('major_text_flops') is None for r in attempts),
              'whole_memory_model_flops':None,'whole_memory_model_flops_reason':'not_applicable; this file covers text major operations only, not audio/vision or all elementwise/fused work'})
    save(BASE/'profiler/text_major_ops.json',{'classification':'theoretical shape/count estimate, not measured hardware FLOPs',
          'model_config_path':str(path),'model_config_sha256':sha(path),'text_config':config,
          'convention':'1 MAC=2 FLOPs; batch1; GQA head dimensions from actual config; two-device sharding counted once',
          'linear_flops_per_layer_position':linear_per_position,
          'formulas':{'prefill_linear':'layers*N*(4*H^2+4*H*KV_heads*head_dim+6*H*intermediate)',
                      'prefill_causal_attention':'layers*2*H*N*(N+1)',
                      'decode_linear':'layers*(M-1)*(4*H^2+4*H*KV_heads*head_dim+6*H*intermediate)',
                      'decode_attention':'layers*4*H*((M-1)*N+(M-1)*M/2)',
                      'lm_head':'M*2*H*vocab; frozen last-position projection, never N*vocab per prefill'},
          'excluded':'Audio/vision encoders, biases, nonlinear activations, normalization, RoPE, softmax/masks, memory/I/O and hardware tile padding; incomplete failed attempts remain unknown or lower bounds',
          'results':all_results})


if __name__=='__main__':main()
