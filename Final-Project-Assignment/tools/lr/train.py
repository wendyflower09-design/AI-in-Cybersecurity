import sys, json, hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[2]
V=F/'runs/v2'
R=F/'runs/lr'
P=R/'pipeline_lr'
D=F/'data/v2'
sys.path.insert(0,str(F/'tools'))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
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

    assert {p.name:sha(p) for p in RF.iterdir()}==loadj(Q/'frozen_rf.json')
Q=F/'runs/rf'
RF=Q/'pipeline_rf'
import warnings, time, io, joblib
from sklearn.exceptions import ConvergenceWarning
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,FunctionTransformer,StandardScaler
from build_domain_training import matched_attack_weights
sys.path.insert(0,str(P))
import checkPolicy,features
PROTOCOL=(R/'protocol.md').read_text(encoding='utf-8-sig').splitlines()
def pipeline(C,log):
    heavy=PROTOCOL[4].split()
    rest=[k for k in features.NUMERIC_COLUMNS if k not in heavy]
    assert len(heavy)+len(rest)==40
    def numeric(transform):
        steps=[('median',SimpleImputer(strategy='median',add_indicator=True))]
        if transform:
            steps.extend([('clip',FunctionTransformer(np.clip,kw_args={'a_min':0,'a_max':None},feature_names_out='one-to-one')),
                          ('log',FunctionTransformer(np.log1p,feature_names_out='one-to-one'))])
        return Pipeline(steps+[('scale',StandardScaler())])
    columns=ColumnTransformer([
        ('cat',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=20,sparse_output=False),list(features.CATEGORICAL_COLUMNS)),
        ('heavy',numeric(log),heavy),('other',numeric(False),rest)])
    return Pipeline([('features',FunctionTransformer(features.build_features)),('columns',columns),
                     ('classifier',LogisticRegression(C=C,max_iter=2000,solver='lbfgs',random_state=42))])

S=F/'StudentTemplates'
names=['raw_val_balanced','k30_val']
files=['xh3119_binaryClassification_logreg.joblib','xh3119_multiClassClassification_logreg.joblib']
def inputs(df):
    return df.drop(columns=['verdict','Label','attack_cat'])
def train():
    verify()
    assert not (R/'frozen_lr.json').exists()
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
    weight=5
    for name,(C,log) in zip('ABCDEFGH',json.loads(PROTOCOL[2]),strict=True):
        root=R/name
        root.mkdir(exist_ok=True)
        data=pd.concat([raw,k],ignore_index=True) if weight else raw
        weights=pd.Series(np.r_[w,np.full(len(k),weight)] if weight else np.ones(len(raw)))
        weights*=weights.sum()/(2*weights.groupby(data.Label).transform('sum'))
        params=dict(C=C,log=log)
        info=dict(course=weight,params=params,base=weights.groupby(data.Label).sum().to_dict())
        for target,file in zip(['Label','attack_cat'],files):
            y=data[target]
            eff=weights.copy()
            if target=='Label': y=y.astype(int)
            else: eff*=y.map(np.sqrt(len(y)/(9*y.value_counts())).clip(upper=8))
            start=time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model=pipeline(C,log).fit(inputs(data),y,classifier__sample_weight=eff.to_numpy())
            fit=time.perf_counter()-start
            it=int(model[-1].n_iter_[0])
            converged=not any(issubclass(item.category,ConvergenceWarning) for item in caught)
            buf=io.BytesIO()
            joblib.dump(model,buf,compress=3)
            (root/file).write_bytes(buf.getvalue())
            info[target]=dict(size=buf.tell(),seconds=time.perf_counter()-start,fit=fit,iterations=it,converged=converged,warnings=[str(x.message) for x in caught])
            print(name,target,info[target],flush=True)
            prob=model.predict_proba(vx)
            np.save(root/(target+'.npy'),prob)
            if target=='attack_cat': info['classes']=model.classes_.tolist()
        save(name+'/info.json',info)
        print(name,info,flush=True)
if __name__=='__main__':train()
