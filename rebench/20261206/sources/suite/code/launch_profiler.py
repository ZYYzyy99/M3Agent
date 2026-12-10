"""Separate post-suite analysis, with its own tokens, resources and time logs."""
import json
import sys
from rebench_common import ROOT,BASE,CODE,GROUPS,environment,run_program,save


def main():
    queue=json.loads((BASE/'queue.json').read_text())
    assert all(v['status']=='complete' for v in queue['videos']),'Heavy analysis must follow all formal video runs'
    sys.path.insert(0,str(ROOT))
    from m3_repro.config import load_config
    from m3_repro.reservation import set_compute
    cfg=load_config();gpus=GROUPS['primary'];out=BASE/'profiler';out.mkdir(exist_ok=True)
    tasks=[('prepare-inputs',sys.executable,CODE/'actual_profile_inputs.py',[]),
           ('memory',sys.executable,CODE/'profile_operators.py',gpus),
           ('voice',sys.executable,CODE/'profile_operators.py',gpus[:1]),
           ('asr',cfg['asr']['whisperx']['python'],CODE/'profile_asr.py',gpus[:1]),
           ('embedding',cfg['embedding']['python'],CODE/'profile_operators.py',[]),
           ('onnx',sys.executable,CODE/'analyze_onnx.py',[]),
           ('text-major-ops',sys.executable,CODE/'analyze_text_flops.py',[]),
           ('retrieval-dot-products',sys.executable,CODE/'analyze_retrieval_flops.py',[])]
    results=[]
    try:
        for name,python,script,selected in tasks:
            prior=out/(name+'.terminal.json')
            if prior.exists() and json.loads(prior.read_text())['exit_code']==0:
                results.append(json.loads(prior.read_text()));continue
            set_compute(gpus,False)
            if selected:set_compute(selected,True)
            command=[python,'-u',str(script)]+([name] if script.name=='profile_operators.py' else [])
            env=environment('m3-rebench-profiler-'+name,'representative-796',out,selected)
            result=run_program(command,env,out,'profiler-'+name,gpus,BASE/'profiler.status.json')
            results.append(result);save(prior,result)
            set_compute(gpus,False)
        save(out/'terminal.json',{'status':'complete' if all(r['exit_code']==0 for r in results) else 'partial_with_errors','results':results,
             'excluded_from_formal_costs':True,'convention':'1 MAC=2 FLOPs; operator analysis and theoretical shape estimates are separate from timed performance'})
    finally:set_compute(gpus,False)


if __name__=='__main__':main()
