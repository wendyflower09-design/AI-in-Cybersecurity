# Adapted from runs/conflict/final.py and proof.py
from train import *
import subprocess,re
sys.path.insert(0,str(F/'tools'))
import eval_step6 as ev
cases=ev.CASES
tests={d+'_'+c:D/f'testsets/{pre}_test_{c}.csv' for d,pre in [('course','k30'),('raw','raw')] for c in cases}
def build(rule,q):
    root=R/('pipe_'+rule)
    if not root.exists():
        shutil.copytree(S,root)
        assert sha(modelpath(q['name']))==q['sha256']
        shutil.copyfile(modelpath(q['name']),root/M)
        f=root/'multiClassClassification.py'
        f.write_bytes(f.read_bytes().replace(b'ATTACK_THRESHOLD = 0.95',f"ATTACK_THRESHOLD = {q['threshold']}".encode()))
    assert sha(root/M)==q['sha256']
    for p in S.glob('*.py'):
        assert (root/p.name).read_bytes()==p.read_bytes().replace(b'ATTACK_THRESHOLD = 0.95',f"ATTACK_THRESHOLD = {q['threshold']}".encode())
    return root
def invoke(root,args,log):
    if (R/log).exists():
        assert (R/(log+'.ok')).exists()
        return
    with (R/log).open('x',encoding='utf8') as f:
        subprocess.run([sys.executable,*args],cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True)
    (R/(log+'.ok')).touch()
def compare(out,key,q):
    assert not load(out/'run_metadata.json')['extra_files']
    pred=pd.read_csv(out/'predictions.csv',keep_default_na=False).set_index('packet_id')
    bad=sum(i['stix']['objects'][1]['category']!=pred.at[i['stix']['objects'][0]['packet_index'],'attack_cat_pred'] for i in load(out/'ioc_report.json') if i['verdict']=='drop')
    assert not bad
    return dict(category_mismatch=bad)

def official(root,source,out):
    log=out.name+'_'+out.parent.name+'_check.log'
    invoke(root,[F/'tools/ttl/worker.py','check',source,out],log)
    txt=(R/log).read_text(encoding='utf8')
    counts=re.findall(r'(\d+) of (\d+) correct',txt)
    assert len(counts)==6 and all(x==y for x,y in counts) and '(0 extra)' in txt
    return int(counts[0][0])
def test():
    guard()
    lock=load('locked.json')
    assert lock['grid']==sha(R/'grid_val.csv') and lock['protocol']==sha(R/'protocol.md')


    final={};timings=[]
    for rule,q in lock['models'].items():
        root=build(rule,q)
        final[rule]={}
        for dom in ('course','raw'):
            path=R/f'final_{rule}_{dom}'
            args=[a for c in cases for a in ('--'+c,tests[dom+'_'+c])]
            invoke(root,['benchmark.py',*args,'--policies',F/'policy.yaml','--output',path],path.name+'.log')
            rows={}
            for c in cases:
                key=dom+'_'+c
                out=path/c
                result=compare(out,key,q)
                result.update(ev.score(tests[key],out))
                result['official']=official(root,tests[key],out)
                prior=F/'runs/m2_switch'/('replay_'+dom)/c
                if rule=='T0':
                    assert all(sha(out/f)==sha(prior/f) for f in ['predictions.csv','ioc_report.json'])
                    result['byte_equal_to_m2']=True
                rows[c]=result
            score=ev.weighted(rows)
            assert f"Estimated detection score: {score['detection']:.2f} / 60" in path.with_suffix('.log').read_text(encoding='utf8')
            final[rule][dom]=dict(**score,cases=rows)
            save('finalists_test.json',final)
            print(rule,dom,score,flush=True)
    for trial in range(1,4):
        for rule in final:
            root=R/('pipe_'+rule)
            out=R/f'time_{rule}_{trial}'
            invoke(root,[F/'tools/ttl/worker.py','time',tests['raw_realistic'],out],out.name+'.log')
            assert all(sha(out/f)==sha(R/f'final_{rule}_raw/realistic'/f) for f in ['predictions.csv','ioc_report.json'])
            meta=load(out/'run_metadata.json')
            assert not meta['extra_files']
            t=meta['timings_seconds']
            timings.append(dict(rule=rule,trial=trial,**t,pps=20000/t['total'],**load(out/'profile.json'),model_bytes=sum(p.stat().st_size for p in root.glob('*.joblib'))))
            pd.DataFrame(timings).to_csv(R/'timings.csv',index=False)
    med=pd.DataFrame(timings).groupby('rule').median().drop(columns='trial')
    med.to_csv(R/'efficiency_medians.csv')
    print(med.T)
    guard()
if __name__=='__main__':test()
