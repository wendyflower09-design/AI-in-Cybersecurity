from train import *
def loadj(name):return json.loads((R/name).read_text())
v=pd.read_csv(R/'validation.csv')
domains=v.domain.to_numpy()
label=v.Label.to_numpy()
deny=v.verdict.eq('DENY').to_numpy()
assert np.array_equal(v.verdict=='DROP',(label==1)&~deny)
classes=np.array(loadj('A/info.json')['classes'])
truth=classes.searchsorted(v.attack_cat.to_numpy())
normal=list(classes).index('Normal')
def predict(name,w):
    assert classes.tolist()==loadj(name+'/info.json')['classes']
    binary=np.load(R/name/'Label.npy')[:,1]
    prob=np.load(R/name/'attack_cat.npy')*w
    top=prob.argmax(1)
    conf=prob.max(1)/prob.sum(1)
    prob[:,normal]=-1
    return binary,top,conf,prob.argmax(1)
def score(p,t,o,mask=True,cov={}):
    binary,top,conf,attack=p
    drop=~deny & ((binary>=t)|((top!=normal)&(conf>=o)))
    hit=attack==truth
    covered=hit.copy()
    for cat,others in cov.items():
        covered|=(attack==classes.searchsorted(cat))&np.isin(truth,classes.searchsorted(others))
    credit=deny.astype(float)+drop*label*(.5*hit+.5*covered)
    union=deny|drop|(label==1)
    right=deny|(drop==label)
    res=dict(binary=t,override=o)
    for i,n in enumerate(['raw','course']):
        m=(domains==i)&mask
        u=m&(label==0);a=m&(label==1)
        res[n+'_det']=42*right[u].mean()+18*right[a].mean()
        res[n+'_ioc']=18.5*credit[u].sum()/union[u].sum()+11.5*credit[a].sum()/union[a].sum()
    res['det']=.3*res['raw_det']+.7*res['course_det']
    res['ioc']=.3*res['raw_ioc']+.7*res['course_ioc']
    res['objective']=res['det']+res['ioc']
    return res
def grid(name,w,tag,cov={}):
    p=predict(name,w)
    r=np.arange(50,96,5)/100
    df=pd.DataFrame([score(p,t,o,cov=cov) for t in r for o in [*r,2.]])
    df.to_csv(R/(tag+'_grid.csv'),index=False)
    return df.loc[df.objective.idxmax()].to_dict()
def coverage(p,s,tag):
    b,top,c,att=p
    drop=~deny&((b>=s['binary'])|((top!=normal)&(c>=s['override'])))
    cm=pd.crosstab(classes[att[drop]],classes[truth[drop]])
    cm.to_csv(R/(tag+'_confusion.csv'))
    result={}
    for cat,row in cm.iterrows():
        others=[k for k in row.index if k!=cat and row[k]>=.2*row.sum()]
        if others:result[cat]=[cat]+others
    return result
def search():
    unit=np.ones(9)
    rows=[]
    for name in 'ABCDEFG':
        info=loadj(name+'/info.json')
        rows.append(dict(id=name,bytes=sum(info[c]['size'] for c in ['Label','attack_cat']),**grid(name,unit,name)))
    bench=pd.DataFrame(rows)
    bench.to_csv(R/'training.csv',index=False)
    print(bench.round(4).to_string(index=False))
    best=bench[bench.objective>bench.objective.max()-.2].sort_values('bytes').iloc[0]
    name=best.id
    t,o=best.binary,best.override
    proposals=[];log=[];folds=[]
    for f in [0,1]:
        fit=v.fold.to_numpy()==f
        w=unit.copy()
        for step in range(2):
            for i,cat in enumerate(classes):
                if i==normal: continue
                tries=[]
                for h in [w[i],.6,.8,1.,1.25,1.55,2.]:
                    a=w.copy();a[i]=h
                    result=score(predict(name,a),t,o,fit)
                    log.append(dict(fold=f,step=step,cat=cat,h=h,**result))
                    tries.append((result['objective'],a))
                w=max(tries,key=lambda x:x[0])[1]
        old=score(predict(name,unit),t,o,~fit)
        new=score(predict(name,w),t,o,~fit)
        folds.append(dict(fit=f,old=old,new=new,weights=w.tolist()))
        proposals.append(w)
    pd.DataFrame(log).to_csv(R/'weight_search.csv',index=False)
    save('folds.json',folds)
    mix=np.sqrt(proposals[0]*proposals[1])
    reweighted=grid(name,mix,'weighted')
    accept=all(i['new']['objective']>i['old']['objective'] for i in folds) and reweighted['objective']>best.objective
    w=mix if accept else unit
    p=predict(name,w)
    s=reweighted if accept else grid(name,w,'neutral')
    cov=coverage(p,s,'initial')
    for i in range(6):
        result=grid(name,w,'final',cov)
        revised=coverage(p,result,'final')
        if cov==revised:break
        cov=revised
    assert cov==revised and i<5
    b,top,c,att=p
    out=dict(name=name,accept=accept,weighted=reweighted,weights=dict(zip(classes,w)),coverage=cov,result=result,
             forced=[int(((domains==j)&~deny&(b>=result['binary'])&(top==normal)).sum()) for j in [0,1]])
    save('selection.json',out)
    print(out)
if __name__=='__main__':search()
