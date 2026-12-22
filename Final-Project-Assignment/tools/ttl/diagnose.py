from select_ttl import *
from sklearn.metrics import precision_recall_fscore_support
guard()
b=joblib.load(S/M)['classifier'].booster_
g=pd.DataFrame(dict(feature=b.feature_name(),gain=b.feature_importance('gain'))).sort_values('gain',ascending=False)
g['rank']=np.arange(1,len(g)+1)
g['share_pct']=100*g.gain/g.gain.sum()
g['ttl']=g.feature.isin(features.TTL_COLUMNS)
g.to_csv(R/'importance.csv',index=False)
print(g[g.ttl])
top=pd.read_csv(R/'best.csv').set_index('variant')
t=top.loc['T1']
p0,d0=predict('T0',.95)
p1,d1=predict(t['name'],t.threshold)
slices=[];cats=[];diff=[]
for domain in ('raw','course','all'):
    m=(df.domain==domain).to_numpy() if domain!='all' else np.ones(len(df),bool)
    a=m&(d0!=d1)
    diff.append(dict(domain=domain,changed=a.sum(),normal=(a&~y).sum(),attack=(a&y).sum(),new_fp=(a&~y&d1).sum(),fixed_fp=(a&~y&d0).sum(),new_fn=(a&y&d0).sum(),fixed_fn=(a&y&d1).sum()))
    bins=[31,254,62,29,0]
    for v in [*bins,'other','total']:
        mask=m&(df.sttl.eq(v) if v in bins else ~df.sttl.isin(bins) if v=='other' else True)
        u=mask&~y;z=mask&y
        r=dict(domain=domain,sttl=v,normal=u.sum(),attack=z.sum())
        for n,d in [('T0',d0),('T1',d1)]:
            for kind,den,num in [('fp',u,d),('fn',z,~deny&~d)]:
                r[n+'_'+kind]=int((num&den).sum())
                r[n+'_'+kind+'r']=num[den].mean() if den.any() else np.nan
        slices.append(r)
    k=m&~deny
    labels=classes[classes!='Normal']
    block=pd.DataFrame(dict(domain=domain,category=labels))
    for n,p in [('T0',p0),('T1',p1)]:
        _,block[n+'_recall'],block[n+'_f1'],block['support']=precision_recall_fscore_support(truth[k],p[k],labels=labels,zero_division=0)
    for metric in ('recall','f1'):block['delta_'+metric]=block['T1_'+metric]-block['T0_'+metric]
    cats.append(block)
pd.concat(cats).to_csv(R/'per_class.csv',index=False)
pd.DataFrame(slices).to_csv(R/'ttl_slices.csv',index=False)
pd.DataFrame(diff).to_csv(R/'disagreement.csv',index=False)
print(pd.DataFrame(diff))

