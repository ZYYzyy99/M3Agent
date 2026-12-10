import sys
from rebench_common import ROOT,BASE,CODE,GROUPS,environment,run_program,save
sys.path.insert(0,str(ROOT))
from m3_repro.reservation import set_compute
out=BASE/'overhead';out.mkdir(exist_ok=True)
gpus=GROUPS['primary'];set_compute(gpus,True)
try:
    result=run_program([sys.executable,'-u',str(CODE/'benchmark_memory.py')],
                       environment('preflight-overhead','796',out,gpus),out,'overhead',gpus,BASE/'overhead.status.json')
    save(out/'terminal.json',result)
finally:set_compute(gpus,False)
