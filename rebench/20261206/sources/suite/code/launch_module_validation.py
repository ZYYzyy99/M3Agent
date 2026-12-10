import sys
from rebench_common import ROOT,BASE,CODE,GROUPS,environment,run_program,save
sys.path.insert(0,str(ROOT))
from m3_repro.reservation import set_compute
out=BASE/'validation_modules';out.mkdir(exist_ok=True)
gpus=GROUPS['primary'];set_compute(gpus[:1],True)
try:
    result=run_program([sys.executable,'-u',str(CODE/'validate_modules.py')],environment('preflight-modules','796',out,gpus[:1]),out,'module_validation',gpus,BASE/'module-validation.status.json')
    save(out/'terminal.json',result)
finally:set_compute(gpus,False)
