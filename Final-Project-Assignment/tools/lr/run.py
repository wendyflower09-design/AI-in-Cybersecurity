from train import *
import subprocess,re
import eval_step6 as ev
worker=Path(__file__).with_name('worker.py')
roots={'lr':P,'v2':S,'rf':RF}
domains={'course':'k30','raw':'raw'}
def guard():
    verify()
    assert {p.name:sha(p) for p in P.iterdir()}==loadj('frozen_lr.json')
def invoke(folder,cmd,log):
    with log.open('x',encoding='utf8') as stream:
        subprocess.run([sys.executable,*cmd],cwd=folder,stdout=stream,stderr=subprocess.STDOUT,check=True)
def source(prefix,case):
    return D/f'testsets/{prefix}_test_{case}.csv'
def bench():
    for dom,pre in domains.items():
        for model,root in roots.items():
            path=R/f'final_{model}_{dom}'
            args=[arg for case in ev.CASES for arg in ('--'+case,source(pre,case))]
            invoke(root,['benchmark.py',*args,'--policies',F/'policy.yaml','--output',path],path.with_suffix('.log'))
            for case in ev.CASES:
                out=path/case
                assert not loadj(out/'run_metadata.json')['extra_files']
                if model=='v2':
                    assert (out/'predictions.csv').read_bytes()==(V/('final_'+dom)/case/'predictions.csv').read_bytes()
                if model=='rf':
                    assert (out/'predictions.csv').read_bytes()==(Q/('final_rf_'+dom)/case/'predictions.csv').read_bytes()
            print(path,flush=True)
def timing():
    rows=[]
    for i in range(3):
        for model,root in roots.items():
            out=R/f'timing_{i}_{model}'
            invoke(root,[worker,'time',source('raw','realistic'),out],out.with_suffix('.log'))
            for file in ('predictions.csv','ioc_report.json'):
                assert sha(out/file)==sha(R/f'final_{model}_raw/realistic'/file)
            t=loadj(out/'run_metadata.json')['timings_seconds']
            rows.append(dict(model=model,trial=i+1,**t,inference=t['binary']+t['multiclass'],pps=20000/t['total'],**loadj(out/'profile.json')))
    pd.DataFrame(rows).to_csv(R/'timings.csv',index=False)
def checks():
    counts={}
    for dom,pre in domains.items():
        for case in ev.CASES:
            out=R/f'final_lr_{dom}'/case
            log=R/f'check_{dom}_{case}.log'
            invoke(P,[worker,'check',source(pre,case),out],log)
            txt=log.read_text(encoding='utf8')
            matches=re.findall(r'(\d+) of (\d+) correct',txt)
            assert len(matches)==6 and all(a==b for a,b in matches) and '(0 extra)' in txt
            counts[dom+'_'+case]=int(matches[0][0])
    save('checks.json',counts)
if __name__=='__main__':
    guard()
    for op in sys.argv[1:]:
        dict(bench=bench,timing=timing,checks=checks)[op]()
        guard()
