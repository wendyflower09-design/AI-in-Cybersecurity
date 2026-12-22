from run import *
from math import comb
from decimal import Decimal
def mcnemar(d):
    a,b=int((d==1).sum()),int((d==-1).sum())
    n=a+b
    return a,b,min(Decimal(1),Decimal(2*sum(comb(n,i) for i in range(min(a,b)+1)))/Decimal(1<<n))
def summarize():
    scores=[];recalls=[];pairs=[];summary=[]
    for dom,pre in domains.items():
        joined={k:[] for k in ['v2']}
        agg={k:{} for k in roots}
        for case,points in zip(ev.CASES,[15,15,30]):
            path=source(pre,case)
            x=read(path)
            keys=pd.util.hash_pandas_object(x.drop(columns='packet_id'),index=False)
            ix=pd.MultiIndex.from_arrays([keys,keys.groupby(keys).cumcount(),x.Label])
            correct={}
            for model in roots:
                out=R/f'final_{model}_{dom}'/case
                r=ev.score(path,out)
                agg[model][case]=r
                pred=read(out/'predictions.csv')
                assert pred.packet_id.equals(x.packet_id)
                correct[model]=(x.verdict==pred.final_action).astype(int)
                assert (pred.final_action=='DENY').equals(x.verdict=='DENY')
                fp=int(((x.verdict=='PERMIT')&(pred.final_action=='DROP')).sum())
                fn=int(((x.verdict=='DROP')&(pred.final_action=='PERMIT')).sum())
                assert fp+fn==len(x)-r['correct']
                scores.append(dict(domain=dom,case=case,model=model,fp=fp,fn=fn,correct=r['correct'],n=len(x),accuracy=r['accuracy'],
                    ioc=r['ioc'],exact=r['drop_category_correct'],drop=r['drop'],cat_acc=r['drop_category_correct']/r['drop'] if r['drop'] else None))
                if case!='normal':
                    for cat,ids in x[x.Label=='1'].groupby('attack_cat').groups.items():
                        sub=pred.loc[ids]
                        recall=sub.final_action.isin(['DENY','DROP']).mean()
                        can=sub.final_action!='DENY'
                        exact=(sub.final_action=='DROP')&(sub.attack_cat_pred==cat)
                        recalls.append(dict(domain=dom,case=case,category=cat,model=model,n=len(ids),recall=recall,
                            action_acc=correct[model].loc[ids].mean(),category_recall=exact.sum()/can.sum() if can.any() else None))
            for other in joined:
                delta=correct['mc']-correct[other]
                a,b,p=mcnemar(delta)
                pairs.append(dict(domain=dom,case=case,other=other,mc_only=a,other_only=b,p=p))
                joined[other].append(pd.Series(delta.to_numpy(),index=ix,name=case))
        for other in joined:
            both=pd.concat(joined[other],axis=1)
            assert both.nunique(axis=1).max()==1
            a,b,p=mcnemar(both.mean(axis=1))
            pairs.append(dict(domain=dom,case='unique',other=other,mc_only=a,other_only=b,p=p))
            weights=np.array([15,15,30])/both.count().to_numpy()
            contribution=both.fillna(0).to_numpy()@weights
            draws=np.zeros(1000)
            rng=np.random.default_rng(42)
            strata=both.notna().to_numpy()@np.array([1,2,4])+both.index.get_level_values(2).astype(int).to_numpy()*8
            for s in np.unique(strata):
                vals,cnt=np.unique(contribution[strata==s],return_counts=True)
                draws+=rng.multinomial(cnt.sum(),cnt/cnt.sum(),1000)@vals
            pd.DataFrame({'difference':draws}).to_csv(R/f'bootstrap_{dom}_{other}.csv',index=False)
            lo,hi=np.quantile(draws,[.025,.975])
            res={k:ev.weighted(z) for k,z in agg.items()}
            diff=res['mc']['detection']-res[other]['detection']
            assert np.isclose(contribution.sum(),diff)
            summary.append(dict(domain=dom,unique=len(both),other=other,mc_det=res['mc']['detection'],other_det=res[other]['detection'],
               mc_ioc=res['mc']['ioc'],other_ioc=res[other]['ioc'],difference=diff,lo=lo,hi=hi))
    for name,rows in [('scores',scores),('recall',recalls),('pairs',pairs),('summary',summary)]:
        pd.DataFrame(rows).to_csv(R/(name+'.csv'),index=False)
if __name__=='__main__':
    guard()
    summarize()
