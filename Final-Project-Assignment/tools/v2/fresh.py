from train import *
import evaluate_step3_5 as legacy
import eval_step6 as ev
import hashlib
legacy.RUN=R
legacy.FRESH=R/'fresh_venv'
exe=legacy.FRESH/'Scripts/python.exe'
if sys.argv[1]=='setup':
    legacy.prepare_fresh()
    legacy.logged('fresh_check.log',[exe,'-m','pip','check'])
else:
    out=R/'fresh_output'
    ev.run_worker(D/'testsets/raw_test_realistic.csv',out,python=exe)
    result={}
    for file in ['predictions.csv','ioc_report.json']:
        same=(out/file).read_bytes()==(R/'final_raw/realistic'/file).read_bytes()
        result[file]=dict(equal=same,sha256=hashlib.sha256((out/file).read_bytes()).hexdigest())
        assert same
    save('fresh_compare.json',result)
    print(result)
