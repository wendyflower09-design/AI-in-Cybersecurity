"""Verify the final Path import repair against the original replay artifacts."""
import verify as v
import subprocess
v.guard()
R=v.R
old=v.load(R/'frozen_m2.json')
assert [k for k,h in v.hashes(v.S).items() if h!=old[k]]==['binaryClassification.py']
v.save('pre_import_fix.json',old)
v.units()
v.validation()
for dom,prefix in [('course','k30'),('raw','raw')]:
    args=[a for c in v.CASES for a in ('--'+c,v.D/f'testsets/{prefix}_test_{c}.csv')]
    out=R/('confirmed_'+dom)
    v.invoke(['benchmark.py',*args,'--policies',v.POL,'--output',out],out.name+'.log')
    for case in v.CASES:
        prior=R/('replay_'+dom)/case
        v.compare(out/case,v.M/f'final_mc_{dom}'/case)
        assert all(v.sha(out/case/f)==v.sha(prior/f) for f in ['predictions.csv','ioc_report.json'])
        print(dom,case,'identical',flush=True)
for name in ['raw_val_balanced','k30_val','all_deny','boundary']:
    path=v.D/(name+'.csv') if 'val' in name else (R/'all_deny.csv' if name=='all_deny' else v.F/'runs/step4/boundary.csv')
    n=v.official(path,'confirmed_'+name)
    out=R/('official_confirmed_'+name)
    assert all(v.sha(out/f)==v.sha(R/name/f) for f in ['predictions.csv','ioc_report.json'])
    print(name,n,'identical',flush=True)
v.guard()
