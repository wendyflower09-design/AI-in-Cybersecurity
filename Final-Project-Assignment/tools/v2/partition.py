from split import *
removed=set(pd.read_csv(R/'column_audit.csv').query('different > 0').column)
from itertools import combinations
def take(groups,cats,n,custom=None):
    quotas=proportional_counts(cats.astype(str).value_counts().sort_index(),n)
    if custom:
        quotas.loc['Normal']=custom
        quotas.update(proportional_counts(cats[cats!='Normal'].astype(str).value_counts().sort_index(),n-custom))
    sizes=pd.DataFrame(dict(g=groups,c=cats)).groupby('g',sort=False).agg(c=('c','first'),s=('c','size'))
    picked=[]
    for c,q in quotas.items():
        part=sizes[sizes.c==c].sample(frac=1,random_state=42)
        used=part.s.cumsum()<=q
        gap=q-int(part.s[used].sum())
        extra=part.index[(~used)&part.s.eq(1)][:gap]
        picked.extend(part.index[used]);picked.extend(extra)
        if len(extra)<gap:
            print('indivisible',c,gap-len(extra))
    return groups.index[groups.isin(picked)]
def distribution(name,y):
    stats[name]=y.attack_cat.astype(str).value_counts().to_dict()|{'total':len(y)}
def emit(name,y):
    distribution(name,y)
    z=y[k.columns].sample(frac=1,random_state=42).reset_index(drop=True)
    z['packet_id']=np.arange(len(z))
    z.to_csv((D/'testsets' if '_test_' in name else D)/(name+'.csv'),index=False)
def draw(y,n,m):
    q=proportional_counts(y.attack_cat.astype(str).value_counts().sort_index(),n,m)
    z=pd.concat([y[y.attack_cat==a].sample(b,random_state=42) for a,b in q.items()])
    assert z.attack_cat.astype(str).value_counts().min()>=m
    return z
def partition(y,g,prefix):
    course=prefix=='k30'
    t=take(g,y.attack_cat,round(len(y)*(.25 if course else .2)),3753 if course else None)
    left=y.index.difference(t)
    v=take(g.loc[left],y.attack_cat.loc[left],round(len(y)*(.25 if course else .1)),3750 if course else None)
    train=left.difference(v)
    for part,ids in zip(['fit' if course else 'train','val','test'],[train,v,t]):
        name=prefix+'_'+part
        pools[name]=ids
        z=y.loc[ids]
        distribution(name,z)
        if course: emit(name,z)
        a=z[z.Label=='1'];n=z[z.Label=='0']
        if part!='test':
            if not course: emit(name+'_balanced',pd.concat([a,n.sample(len(a),random_state=42)]))
        else:
            if course:
                assert len(n)%9==0
                one=two=n
            else:
                one=n.sample(10000,random_state=42)
                two=n.loc[~g.loc[n.index].isin(g.loc[one.index])].sample(18000,random_state=42)
                normal.extend([one.index,two.index])
            emit(name+'_normal',one);emit(name+'_attack',a)
            emit(name+'_realistic',pd.concat([two,draw(a,len(two)//9,1 if course else 10)]))
if __name__=='__main__':
    x,k=load()
    exact=[c for c in k if c not in EXCLUDED]
    loose=[c for c in exact if c not in removed]
    save('keys.json',dict(exact=exact,loose=loose))
    stats={};pools={};normal=[];audit_result={}
    distribution('raw_full',x);distribution('course',k)
    for label,cols in [('exact',exact),('loose',loose)]:
        a,b=key(x,cols),key(k,cols)
        mask=a.isin(b)
        distribution(label+'_raw',x[mask]);distribution(label+'_course',k[b.isin(a)])
        print(label,stats[label+'_raw'],stats[label+'_course'],flush=True)
        if label=='exact': assert stats['exact_course']['total']==2922
        for path in (F/'data/testsets').glob('*.csv'):
            z=read(path)
            distribution(label+'_'+path.stem,z[key(z,cols).isin(b)])
            distribution('old_'+path.stem,z)
        audit_result[label]=(a,b)
    partition(k,b,'k30')
    partition(x[~mask],a[~mask],'raw')
    save('counts.json',stats)
    pd.DataFrame(stats).T.fillna(0).astype(int).to_csv(R/'counts.csv')
    checks={}
    for label,(a,b) in audit_result.items():
        ids={p:pd.Index((a if p.startswith('raw') else b).loc[i].unique()) for p,i in pools.items()}
        checks[label]={p+'/'+q:len(ids[p].intersection(ids[q])) for p,q in combinations(ids,2)}
        checks[label]['normal/realistic']=int(a.loc[normal[0]].isin(a.loc[normal[1]]).sum())
    save('leakage_audit.json',checks)
    assert not any(v for d in checks.values() for v in d.values())
    np.savez_compressed(R/'pool_indices.npz',**pools)
    print('checks passed')

