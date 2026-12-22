from pathlib import Path
import sys,subprocess,json,hashlib,ast,re,csv
import numpy as np
import pandas as pd
F=Path(__file__).resolve().parents[2]
R=F/'runs/m2_switch'
M=F/'runs/mc_only'
S=F/'StudentTemplates'
B=R/'backup_A'
D=F/'data/v2'
POL=F/'policy.yaml'
MODEL='xh3119_multiClassClassification_lgbm.joblib'
CASES=('normal','attack','realistic')
COLS=['packet_id','policy_decision','violated_policy','policy_reason','attack_cat_pred','multiclass_confidence','multiclass_action','final_action']
sys.path.insert(0,str(S))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hashes(folder):return {p.name:sha(p) for p in folder.iterdir()}
def load(p):return json.loads(p.read_text(encoding='utf8'))
def save(name,obj):(R/name).write_text(json.dumps(obj,indent=2),encoding='utf8')
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False,low_memory=False)
def contract(src):
    tree=ast.parse(src)
    return ast.get_docstring(tree),[(i.name,ast.dump(i.args),ast.unparse(i.returns) if i.returns else '') for i in tree.body if isinstance(i,ast.FunctionDef)]
def guard():
    a=hashes(B)
    assert a==load(F/'runs/v2/frozen.json')==load(R/'backup_A.json')
    b=hashes(S)
    assert set(a)-set(b)=={'xh3119_binaryClassification_lgbm.joblib'} and not set(b)-set(a)
    assert b[MODEL]=='2ca8aeee47047ae0bb0e3f728469a8cd0aa52b4ce39a95c7247b95bb2d99d172'
    assert b['multiClassClassification.py']==sha(M/'pipeline_mc/multiClassClassification.py')
    assert {k for k in b if a[k]!=b[k]}=={'binaryClassification.py','multiClassClassification.py','main.py','warmUp.py'}
    for p in S.glob('*.py'):
        old=(B/p.name).read_bytes();new=p.read_bytes()
        assert contract(old)==contract(new)
        assert old.partition(b'if __name__ == "__main__":')[1:]==new.partition(b'if __name__ == "__main__":')[1:]
        if p.name=='main.py':
            assert old.split(b'# ============================== STUDENT CONFIG')[0]==new.split(b'# ============================== STUDENT CONFIG')[0]
            assert old.split(b'END STUDENT CONFIG')[1]==new.split(b'END STUDENT CONFIG')[1]
    return b
def invoke(args,log,folder=S):
    with (R/log).open('x',encoding='utf8') as stream:
        subprocess.run([sys.executable,*args],cwd=folder,stdout=stream,stderr=subprocess.STDOUT,check=True)
def metadata(out):
    m=load(out/'run_metadata.json')
    assert m['extra_files']==[] and [i['file'] for i in m['model_files']]==[MODEL]
    assert m['pipeline_order']==['policy','multiclass','binary'] and m['warm_up'] and m['skip_classification_for_denied']
    return m
def compare(out,prior):
    meta=metadata(out)
    a,b=[read(folder/'predictions.csv') for folder in (out,prior)]
    assert len(a)==len(b)==meta['packets'] and a.packet_id.is_unique
    diff={c:int((a[c]!=b[c]).sum()) for c in COLS}
    assert not any(diff.values()),diff
    assert (out/'ioc_report.json').read_bytes()==(prior/'ioc_report.json').read_bytes()
    use=a.policy_decision!='DENY'
    assert (a.binary_action==a.multiclass_action).all() and a.binary_confidence.eq('').all()
    assert (a.binary_pred[use].astype(int)==(a.attack_cat_pred[use]!='Normal')).all()
    assert a.binary_pred[~use].eq('').all() and a.final_action[~use].eq('DENY').all()
    return dict(n=len(a),denied=int((~use).sum()),changed_pred=int((a.binary_pred!=b.binary_pred).sum()),
                changed_action=int((a.binary_action!=b.binary_action).sum()),conflicts=0,ioc_equal=True,
                binary_ms=round(meta['timings_seconds']['binary']*1000),**diff)
def official(src,name):
    out=R/('official_'+name)
    invoke(['generateIOCReport.py','--input',src,'--policies',POL,'--output',out],out.name+'.log')
    txt=out.with_suffix('.log').read_text(encoding='utf8')
    matches=re.findall(r'(\d+) of (\d+) correct',txt)
    assert len(matches)==6 and all(a==b for a,b in matches) and '(0 extra)' in txt
    metadata(out)
    return int(matches[0][0])
def units():
    import binaryClassification as binary
    x=pd.DataFrame({'packet_id':[12,3,99]},index=[2,9,1])
    prev=pd.DataFrame({'packet_id':[99,12,3],'attack_cat_pred':['Normal','Generic','Normal']})
    def call(frame):
        return binary.classify_binary(x,{'stage_results':{'multiclass':frame}})
    out=call(prev)
    assert out.binary_pred.tolist()==[1,0,0] and out.binary_confidence.isna().all() and out.packet_id.tolist()==[12,3,99]
    errors=[]
    for data in [None,prev.iloc[1:],pd.concat([prev,prev])]:
        try:call(data)
        except ValueError as e:errors.append(str(e))
        else:raise AssertionError('missing exception')
    save('id_checks.json',dict(shuffled=True,errors=errors))
def counted():
    import main
    from sklearn.pipeline import Pipeline
    original=Pipeline.predict_proba
    calls=[]
    def wrapped(self,x,*args,**kw):
        calls.append([len(self.classes_),len(x)])
        return original(self,x,*args,**kw)
    Pipeline.predict_proba=wrapped
    result={}
    edge=F/'runs/step4/boundary.csv'
    deny_path=R/'all_deny.csv'
    for name,path in [('raw_val_balanced',D/'raw_val_balanced.csv'),('k30_val',D/'k30_val.csv'),('boundary',edge),('all_deny',deny_path)]:
        calls.clear()
        out=R/name
        assert main.main(['--input',str(path),'--policies',str(POL),'--output',str(out)])==0
        meta=metadata(out)
        pred=read(out/'predictions.csv')
        deny=pred.policy_decision.eq('DENY')
        live=int((~deny).sum())
        assert calls==([[9,live]] if live else [])
        assert pred.binary_action.equals(pred.multiclass_action)
        assert len(load(out/'ioc_report.json'))==int(pred.final_action.ne('PERMIT').sum())
        if name=='boundary':
            sample=read(edge)[deny].reset_index(drop=True)
            assert len(sample)>0
            sample['packet_id']=np.arange(len(sample))
            sample.to_csv(deny_path,index=False)
        if name=='all_deny':assert not live and pred.final_action.eq('DENY').all()
        result[name]=dict(n=len(pred),predict_proba=len(calls),scored=live,binary_ms=round(meta['timings_seconds']['binary']*1000))
    save('counts.json',result)
def validation():
    from generateIOCReport import _IMPACT_COVERAGE
    frames=[];checks={}
    for domain,name in [('raw','raw_val_balanced'),('course','k30_val')]:
        out=R/name
        checks[name]=compare(out,M/('check_'+name))
        df=pd.read_csv(D/(name+'.csv'),usecols=['Label','attack_cat','verdict','packet_id'])
        pred=read(out/'predictions.csv')
        assert df.packet_id.equals(pred.packet_id.astype(int))
        df['domain']=domain
        df['pred']=pred.attack_cat_pred
        df['actual']=pred.final_action
        frames.append(df)
    v=pd.concat(frames,ignore_index=True)
    truth=v.attack_cat.to_numpy()
    deny=v.verdict.eq('DENY').to_numpy()
    # Reuse the original nested scorer verbatim with its validation arrays.
    def score(pred):
        drop=~deny&(pred!='Normal')
        act=np.where(deny,'DENY',np.where(drop,'DROP','PERMIT'))
        credit=deny.astype(float)
        hit=drop&(v.verdict=='DROP').to_numpy()
        covered=np.array([a in _IMPACT_COVERAGE.get(b,(b,)) for a,b in zip(truth,pred)])
        credit+=hit*(.5*(truth==pred)+.5*covered)
        union=drop|(v.verdict!='PERMIT').to_numpy()
        right=act==v.verdict.to_numpy()
        s={}
        for dom in ('raw','course'):
            det=ioc=0.
            for label,dw,iw in [(0,42,18.5),(1,18,11.5)]:
                m=((v.domain==dom)&(v.Label==label)).to_numpy()
                det+=dw*right[m].mean()
                ioc+=iw*(credit[m].sum()/union[m].sum() if union[m].any() else 1.)
            s[dom+'_det']=det;s[dom+'_ioc']=ioc
        for k in ('det','ioc'):s[k]=.3*s['raw_'+k]+.7*s['course_'+k]
        s['objective']=s['det']+s['ioc']
        return s,act
    score,actions=score(v.pred.to_numpy())
    assert np.array_equal(actions,v.actual)
    q=next(x for x in csv.DictReader((M/'experiments.csv').open(encoding='utf8')) if x['id']=='M2_0.95')
    assert all(float(q[k])==val for k,val in score.items()),score
    save('validation.json',dict(scores=score,checks=checks))
    print(score)
def bench():
    rows=[]
    for domain,prefix,target in [('course','k30','55.36'),('raw','raw','57.80')]:
        out=R/('replay_'+domain)
        args=[arg for c in CASES for arg in ('--'+c,D/f'testsets/{prefix}_test_{c}.csv')]
        invoke(['benchmark.py',*args,'--policies',POL,'--output',out],out.name+'.log')
        expected=f'Estimated detection score: {target} / 60'
        for log in [out.with_suffix('.log'),M/f'final_mc_{domain}.log']:
            assert expected in log.read_text(encoding='utf8')
        for case in CASES:
            rows.append(dict(domain=domain,case=case,**compare(out/case,M/f'final_mc_{domain}'/case)))
    pd.DataFrame(rows).to_csv(R/'equivalence.csv',index=False)
def checks():
    values={}
    for name,path,ref in [('k30_val',D/'k30_val.csv',R/'k30_val'),('boundary',F/'runs/step4/boundary.csv',R/'boundary'),('all_deny',R/'all_deny.csv',R/'all_deny')]+[(pre+'_'+c,D/f'testsets/{pre}_test_{c}.csv',R/('replay_'+dom)/c) for dom,pre in [('course','k30'),('raw','raw')] for c in CASES]:
        values[name]=official(path,name)
        assert all(sha(ref/f)==sha(R/('official_'+name)/f) for f in ['predictions.csv','ioc_report.json'])
        print(name,values[name],flush=True)
        save('official.json',values)
def timing():
    src=D/'testsets/raw_test_realistic.csv'
    rows=[]
    for trial in range(1,4):
        for model,root,prior in [('M2',S,R/'replay_raw/realistic'),('A',B,F/'runs/v2/final_raw/realistic'),('placeholder',M/'pipeline_mc',M/'final_mc_raw/realistic')]:
            out=R/f'time_{trial}_{model}'
            invoke([Path(__file__).with_name('worker.py').resolve(),'time',src,out],out.name+'.log',root)
            assert all(sha(prior/f)==sha(out/f) for f in ['predictions.csv','ioc_report.json'])
            m=load(out/'run_metadata.json')
            assert not m['extra_files']
            t=m['timings_seconds']
            rows.append(dict(model=model,trial=trial,**t,pps=20000/t['total'],**load(out/'profile.json')))
            pd.DataFrame(rows).to_csv(R/'timings.csv',index=False)
            print(model,trial,t,flush=True)
if __name__=='__main__':
    guard()
    for mode in sys.argv[1:]:
        dict(units=units,counted=counted,validation=validation,bench=bench,checks=checks,timing=timing)[mode]()
        guard()
