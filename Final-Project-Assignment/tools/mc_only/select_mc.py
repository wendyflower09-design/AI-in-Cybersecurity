from common import *
from generateIOCReport import _IMPACT_COVERAGE
import multiClassClassification as multi
import checkPolicy
def evaluate():
    verify()
    assert not (R/'frozen_mc.json').exists()
    model=multi.load_model()
    classes=model.classes_
    normal=np.flatnonzero(classes=='Normal').item()
    val=[]
    for domain,src in [('raw','raw_val_balanced'),('course','k30_val')]:
        x=pd.read_csv(D/(src+'.csv'),low_memory=False)
        v=x[['packet_id','Label','attack_cat','verdict']].copy()
        x=x.drop(columns=['Label','attack_cat','verdict'])
        policy=checkPolicy.check_policy(x,{'policies':checkPolicy.load_policies(F/'policy.yaml')})
        deny=policy.policy_decision.eq('DENY').to_numpy()
        assert np.array_equal(deny,v.verdict=='DENY')
        prob=np.zeros((len(x),9))
        prob[~deny]=model.predict_proba(x.loc[~deny])
        top=prob.argmax(1)
        v['argmax']=np.where(deny,'',classes[top])
        v['score']=1-prob[:,normal]
        idx=np.flatnonzero(classes!='Normal')
        attack=idx[prob[:,idx].argmax(1)]
        v['attack']=classes[attack]
        v['p_attack_cat']=prob[np.arange(len(x)),attack]
        v['p_normal']=prob[:,normal]
        a=read(V/('check_'+src)/'predictions.csv')
        assert np.array_equal(a.packet_id.astype(int),x.packet_id)
        v['A']=a.final_action
        v['binary']=a.binary_action
        v['linked']=a.attack_cat_pred
        assert np.array_equal(v.A=='DENY',deny)
        assert np.array_equal(v.linked,np.where(v.binary=='DROP',v.attack,v.argmax))
        v['domain']=domain
        val.append(v)
    v=pd.concat(val,ignore_index=True)
    truth=v.attack_cat.to_numpy()
    deny=v.verdict.eq('DENY').to_numpy()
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
    baseline,action=score(np.where(v.A=='DROP',v.linked,'Normal'))
    assert np.array_equal(action,v.A)
    assert abs(baseline['objective']-loadj(V/'selection.json')['result']['objective'])<1e-8
    save('validation_A.json',baseline)
    size=(P/MC).stat().st_size
    rows=[]
    for t in [None,*np.arange(50,96,5)/100]:
        pred=v.argmax.to_numpy() if t is None else np.where(v.score>=t,v.attack,'Normal')
        s,_=score(pred)
        rows.append(dict(id='M1' if t is None else f'M2_{t:.2f}',change='argmax' if t is None else f't={t:.2f}',
                         binary=None,override=None,**s,efficiency=size,adopted=False,reason='M2 网格内得分较低',train_seconds=0,file_sizes=size))
    df=pd.DataFrame(rows)
    best=df.iloc[1:].objective.idxmax()
    win=0 if df.loc[best,'objective']-df.loc[0,'objective']<.2 else best
    df.loc[0,'reason']='九类直接选最大值'
    df.loc[best,'reason']='M2 最佳阈值'
    df.loc[win,'adopted']=True
    df.loc[win,'reason']+='，按协议入选'
    df.to_csv(R/'experiments.csv',index=False)
    print(df.round(5).to_string(index=False))
    t=None if win==0 else float(df.loc[win,'id'][3:])
    save('selection.json',dict(rule='M1' if t is None else 'M2',threshold=t))
    pred=v.argmax.to_numpy() if t is None else np.where(v.score>=t,v.attack,'Normal')
    v['M']=score(pred)[1]
    v['M_category']=np.where(deny,'',pred)
    v['confidence']=np.where(pred=='Normal',v.p_normal,v.p_attack_cat)
    v.to_csv(R/'validation.csv',index=False)
    diff=v[v.M!=v.A]
    diff.groupby(['domain','A','M','Label','attack_cat']).size().rename('count').to_csv(R/'disagreements.csv')
    link=[]
    for dom,g in v.groupby('domain'):
        link.append(dict(domain=dom,packets=len(g),denied=int((g.A=='DENY').sum()),
          binary_drop=int((g.binary=='DROP').sum()),forced_changes=int((g.linked!=g.argmax).sum()),
          override=int(((g.binary=='PERMIT')&(g.A=='DROP')).sum()),different=int((g.M!=g.A).sum()),
          A_only=int(((g.M!=g.A)&(g.A==g.verdict)).sum()),M_only=int(((g.M!=g.A)&(g.M==g.verdict)).sum())))
    pd.DataFrame(link).to_csv(R/'linkage.csv',index=False)
if __name__=='__main__':evaluate()

