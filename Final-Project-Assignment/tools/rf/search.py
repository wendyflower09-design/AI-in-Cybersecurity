from train import *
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
