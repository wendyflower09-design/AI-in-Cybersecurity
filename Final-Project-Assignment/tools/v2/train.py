from split import *
from train_domain_models import make_pipeline
from build_domain_training import matched_attack_weights
import joblib, time, io
import checkPolicy, features
from sklearn.model_selection import StratifiedGroupKFold
S=F/'StudentTemplates'
names=['raw_val_balanced','k30_val']
files=['xh3119_binaryClassification_lgbm.joblib','xh3119_multiClassClassification_lgbm.joblib']
def inputs(df):
    return df.drop(columns=['verdict','Label','attack_cat'])
def train():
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
        g=key(read(path),json.loads((R/'keys.json').read_text())['loose'])
        f=StratifiedGroupKFold(2,shuffle=True,random_state=42)
        first,second=next(f.split(frame,frame.attack_cat,g))
        assert not g.iloc[first].isin(g.iloc[second]).any()
        frame['fold']=np.isin(np.arange(len(frame)),second).astype(int)
        frame['domain']=j
        vals.append(frame)
    val=pd.concat(vals,ignore_index=True)
    vx=inputs(val).drop(columns=['domain','fold'])
    vx.packet_id=np.arange(len(vx))
    deny=checkPolicy.check_policy(vx,{'policies':checkPolicy.load_policies(F/'policy.yaml')}).policy_decision.eq('DENY')
    assert np.array_equal(deny,val.verdict=='DENY')
    val[['domain','fold','Label','attack_cat','verdict']].to_csv(R/'validation.csv',index=False)
    for name,weight,trees,leaves,depth,lr in [
        ('A',0,180,47,8,.075),('B',5,180,47,8,.075),('C',5,180,47,8,.075),
        ('D',3,180,47,8,.075),('E',7,180,47,8,.075),('F',5,140,31,7,.09),
        ('G',5,210,55,9,.067)]:
        root=R/name
        root.mkdir(exist_ok=True)
        data=pd.concat([raw,k],ignore_index=True) if weight else raw
        weights=pd.Series(np.r_[w,np.full(len(k),weight)] if weight else np.ones(len(raw)))
        weights*=weights.sum()/(2*weights.groupby(data.Label).transform('sum'))
        params=dict(n_estimators=trees,num_leaves=leaves,max_depth=depth,learning_rate=lr,min_child_samples=30)
        info=dict(course=weight,params=params,ttl=name!='C',base=weights.groupby(data.Label).sum().to_dict())
        for target,file in zip(['Label','attack_cat'],files):
            y=data[target]
            eff=weights.copy()
            if target=='Label': y=y.astype(int)
            else: eff*=y.map(np.sqrt(len(y)/(9*y.value_counts())).clip(upper=8))
            start=time.perf_counter()
            model=make_pipeline(params,name!='C').fit(inputs(data),y,classifier__sample_weight=eff.to_numpy(),
                            classifier__categorical_feature=list(features.CATEGORICAL_COLUMNS))
            buf=io.BytesIO()
            joblib.dump(model,buf,compress=3)
            assert buf.tell()<=12000000
            (root/file).write_bytes(buf.getvalue())
            info[target]=dict(size=buf.tell(),seconds=time.perf_counter()-start)
            prob=model.predict_proba(vx)
            np.save(root/(target+'.npy'),prob)
            if target=='attack_cat': info['classes']=model.classes_.tolist()
        save(name+'/info.json',info)
        print(name,info,flush=True)
if __name__=='__main__':train()
