import sys, json, hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[2]
V=F/'runs/v2'
R=F/'runs/rf'
P=R/'pipeline_rf'
D=F/'data/v2'
sys.path.insert(0,str(F/'tools'))
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import sklearn

def read(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False,low_memory=False)
def save(name,obj):
    (R/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
def loadj(name):
    return json.loads((R/name).read_text(encoding='utf-8-sig'))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    assert sha(R/'protocol.md')==(R/'protocol.sha256').read_text(encoding='utf-8-sig').strip().lower()
    assert {p.name:sha(p) for p in S.iterdir()}==loadj(V/'frozen.json')

from train_domain_models import make_pipeline
from build_domain_training import matched_attack_weights
import joblib, time, io
import checkPolicy, features

S=F/'StudentTemplates'
names=['raw_val_balanced','k30_val']
files=['xh3119_binaryClassification_rf.joblib','xh3119_multiClassClassification_rf.joblib']
def inputs(df):
    return df.drop(columns=['verdict','Label','attack_cat'])
def train():
    verify()
    assert not (R/'frozen_rf.json').exists()
    assert sklearn.__version__=='1.9.1'
    probe=RandomForestClassifier(random_state=42).fit([[1.],[np.nan],[2.],[3.]],[0,1,1,0])
    save('nan.json',dict(version=sklearn.__version__,prob=probe.predict_proba([[np.nan]]).tolist()))
    raw=read(D/'raw_train_balanced.csv')
    k=read(D/'k30_fit.csv')
    w=pd.Series(1.,index=raw.index)
    a=raw[raw.Label=='1']
    aw,diag=matched_attack_weights(a,k)
    w.loc[a.index]=aw
    save('adaptation.json',diag)
    vals=[]
    for j,name in enumerate(names):
        path=D/(name+'.csv')
        frame=pd.read_csv(path,low_memory=False)
        frame['domain']=j
        vals.append(frame)
    val=pd.concat(vals,ignore_index=True)
    vx=inputs(val).drop(columns=['domain'])
    vx.packet_id=np.arange(len(vx))
    deny=checkPolicy.check_policy(vx,{'policies':checkPolicy.load_policies(F/'policy.yaml')}).policy_decision.eq('DENY')
    assert np.array_equal(deny,val.verdict=='DENY')
    val[['domain','Label','attack_cat','verdict']].to_csv(R/'validation.csv',index=False)
    candidates=json.loads((R/'protocol.md').read_text(encoding='utf-8-sig').splitlines()[2])
    weight=5
    for name,(trees,depth,minimum) in zip('ABCDEFGH',candidates,strict=True):
        root=R/name
        root.mkdir(exist_ok=True)
        data=pd.concat([raw,k],ignore_index=True) if weight else raw
        weights=pd.Series(np.r_[w,np.full(len(k),weight)] if weight else np.ones(len(raw)))
        weights*=weights.sum()/(2*weights.groupby(data.Label).transform('sum'))
        params=dict(n_estimators=trees,max_depth=depth,min_samples_leaf=minimum,max_features="sqrt",n_jobs=4,random_state=42)
        info=dict(course=weight,params=params,ttl=True,base=weights.groupby(data.Label).sum().to_dict())
        for target,file in zip(['Label','attack_cat'],files):
            y=data[target]
            eff=weights.copy()
            if target=='Label': y=y.astype(int)
            else: eff*=y.map(np.sqrt(len(y)/(9*y.value_counts())).clip(upper=8))
            start=time.perf_counter()
            model=make_pipeline({},True).set_params(classifier=RandomForestClassifier(**params))
            model.fit(inputs(data),y,classifier__sample_weight=eff.to_numpy())
            fit=time.perf_counter()-start
            buf=io.BytesIO()
            joblib.dump(model,buf,compress=3)
            (root/file).write_bytes(buf.getvalue())
            info[target]=dict(size=buf.tell(),fit=fit,seconds=time.perf_counter()-start)
            prob=model.set_params(classifier__n_jobs=1).predict_proba(vx)
            np.save(root/(target+'.npy'),prob)
            if target=='attack_cat': info['classes']=model.classes_.tolist()
        save(name+'/info.json',info)
        print(name,info,flush=True)
if __name__=='__main__':train()
