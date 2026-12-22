from pathlib import Path
import sys,json,hashlib
F=Path(__file__).resolve().parents[2]
R=F/'runs/m2_switch'
S=F/'StudentTemplates'
sys.path[:0]=[str(S),str(F/'tools')]
import evaluate_step3_5 as legacy
legacy.RUN=R
legacy.FRESH=R/'fresh_venv'
exe=legacy.FRESH/'Scripts/python.exe'
if sys.argv[1]=='setup':
    legacy.prepare_fresh()
    legacy.logged('fresh_check.log',[exe,'-m','pip','check'])
else:
    out=R/'fresh_output'
    legacy.logged('fresh_run.log',[exe,'-B',S/'main.py','--input',F/'data/v2/testsets/raw_test_realistic.csv',
                  '--policies',F/'policy.yaml','--output',out],cwd=S)
    checks={}
    for file in ('predictions.csv','ioc_report.json'):
        data=(out/file).read_bytes()
        assert data==(R/'replay_raw/realistic'/file).read_bytes()
        checks[file]=hashlib.sha256(data).hexdigest()
    assert not json.loads((out/'run_metadata.json').read_text())['extra_files']
    (R/'fresh_equal.json').write_text(json.dumps(checks,indent=2))
    print(checks)
