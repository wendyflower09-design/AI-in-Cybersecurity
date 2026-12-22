from train import *
from generateIOCReport import _IMPACT_COVERAGE
df,x=validation()
deny=df.verdict.eq('DENY').to_numpy()
y=df.Label.eq(1).to_numpy()
truth=df.attack_cat.to_numpy()
classes=joblib.load(S/M).classes_
def prob(n):return np.load(modelpath(n).parent/'validation.npy')
def predict(n,t):
    p=prob(n)
    a=classes!='Normal'
    drop=~deny&(1-p[:,~a].ravel()>=t)
    return np.where(drop,classes[a][p[:,a].argmax(1)],'Normal'),drop
def score(n,t):
    cat,drop=predict(n,t)
    hit=cat==truth
    covered=hit.copy()
    for c,others in _IMPACT_COVERAGE.items():covered|=(cat==c)&np.isin(truth,others)
    credit=deny.astype(float)+drop*y*(.5*hit+.5*covered)
    union=deny|drop|y
    right=deny|(drop==y)
    a=dict(name=n,threshold=t,**info[n])
    for d in ('raw','course'):
        m=df.domain.eq(d).to_numpy()
        u=m&~y;b=m&y
        a[d+'_det']=42*right[u].mean()+18*right[b].mean()
        a[d+'_ioc']=18.5*credit[u].sum()/union[u].sum()+11.5*credit[b].sum()/union[b].sum()
    a['objective']=sum(w*(a[d+'_det']+a[d+'_ioc']) for d,w in [('raw',.3),('course',.7)])
    return a
def best(g):
    return g.assign(distance=(g.threshold-.95).abs()).sort_values(['objective','model_bytes','distance'],ascending=[False,True,True]).iloc[0]
if __name__=='__main__':
    guard()
    info=load('training.json')
    assert len(info)==10
    rows=[]
    for name in info:
        group=[score(name,t) for t in ([.95] if name=='T0' else [.8,.85,.9,.93,.95,.97,.98,.99])]
        if best(pd.DataFrame(group)).threshold in (.8,.99):group.append(score(name,.995))
        rows.extend(group)
    g=pd.DataFrame(rows)
    assert abs(g.objective[0]-79.9329683535387)<1e-10
    g['delta']=g.objective-g.objective[0]
    g.to_csv(R/'grid_val.csv',index=False)
    top=pd.DataFrame([best(s) for _,s in g.groupby('variant')])
    top.to_csv(R/'best.csv',index=False)
    print(top.drop(columns='sha256').to_string(index=False))
    win=best(g[g.variant.isin(['T1','T2'])])
    save('locked.json',dict(protocol=sha(R/'protocol.md'),grid=sha(R/'grid_val.csv'),models={r['variant']:r for r in [top.iloc[0].to_dict(),win.to_dict()]}))
    p,q=prob('T0'),prob('T0r')
    save('repro.json',dict(max_abs=float(abs(p-q).max()),rows=int((p!=q).any(1).sum()),categories=int((predict('T0',.95)[0]!=predict('T0r',.95)[0]).sum()),actions=int((predict('T0',.95)[1]!=predict('T0r',.95)[1]).sum())))

