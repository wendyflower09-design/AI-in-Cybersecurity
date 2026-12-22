from search import *
import ast,shutil,re,subprocess
from generateIOCReport import _IMPACT_COVERAGE
from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_curve,auc,confusion_matrix,f1_score,brier_score_loss

def choose():
    rows=[]
    for name in 'ABCDEFGH':
        info=loadj(name+'/info.json')
        p=info['params']
        sizes=[(R/name/f).stat().st_size for f in files]
        result=grid(name,np.ones(9),name,_IMPACT_COVERAGE)
        rows.append(dict(id=name,change='/'.join(str(p[k]) for k in ('C','log')),
            **result,efficiency=sum(sizes),adopted=False,reason='不可提交' if max(sizes)>12000000 else '',
            train_seconds=sum(info[t]['fit'] for t in ['Label','attack_cat']),file_sizes='/'.join(map(str,sizes)),
            converged=all(info[k]['converged'] for k in ('Label','attack_cat')),
            iterations='/'.join(str(info[k]['iterations']) for k in ('Label','attack_cat'))))
    df=pd.DataFrame(rows)
    best=df[df.reason==''].objective.max()
    ix=df[(df.reason=='')&(df.objective>best-.2)].sort_values(['efficiency','objective'],ascending=[True,False]).index[0]
    df.loc[ix,'adopted']=True
    df.loc[df.reason=='','reason']=np.where(df.loc[df.reason=='','objective']>best-.2,'同档更大','距最佳 ≥0.2')
    df.loc[ix,'reason']='同档最小'
    df.to_csv(R/'experiments.csv',index=False)
    print(df.round(4).to_string(index=False))
    return df.iloc[ix]
def metrics(name):
    rows=[]
    for model,root in [('lr',R/name)]:
        assert loadj(root/'info.json')['classes']==classes.tolist()
        b=np.load(root/'Label.npy')[:,1]
        pred=classes[np.load(root/'attack_cat.npy').argmax(1)]
        for j,domain in enumerate(['raw','course']):
            m=domains==j
            a=m&(label==1)
            y=v.attack_cat.to_numpy()[a]
            pr,rec,_=precision_recall_curve(label[m],b[m])
            cats=classes[classes!='Normal']
            f=f1_score(y,pred[a],labels=cats,average=None,zero_division=0)
            cm=confusion_matrix(y,pred[a],labels=classes)
            pd.DataFrame(cm,index=classes,columns=classes).to_csv(R/f'cm_{domain}_{model}.csv')
            rows.append(dict(domain=domain,model=model,ROC=roc_auc_score(label[m],b[m]),
                PR=auc(rec,pr),AP=average_precision_score(label[m],b[m]),Brier=brier_score_loss(label[m],b[m]),
                macro=f.mean(),**dict(zip(cats,f))))
    pd.concat([pd.DataFrame(rows),pd.read_csv(Q/'metrics.csv')],ignore_index=True).to_csv(R/'metrics.csv',index=False)
    model=joblib.load(R/name/files[0])
    coef=pd.DataFrame(dict(feature=model['columns'].get_feature_names_out(),coef=model[-1].coef_[0]))
    coef['abs']=coef.coef.abs()
    coef.sort_values('abs',ascending=False).to_csv(R/'coefficients.csv',index=False)

def deploy(q):
    for f in files:shutil.copyfile(R/q.id/f,P/f)
    for filename in ('binaryClassification.py','multiClassClassification.py','main.py'):
        old=(S/filename).read_text(encoding='utf8')
        src=old.replace('_lgbm.joblib','_logreg.joblib').replace('BINARY_THRESHOLD = 0.95',f'BINARY_THRESHOLD = {q.binary:.2f}')
        if filename=='main.py':
            src=src.replace('MULTICLASS_OVERRIDE_THRESHOLD = 0.95',f'MULTICLASS_OVERRIDE_THRESHOLD = {q.override:.2f}')
            desc=f'LR validation detection {q.raw_det:.3f}/60 raw, {q.course_det:.3f}/60 course, {q.det:.3f}/60 combined. IOC proxy {q.ioc:.3f}/30.'
            src=src[:src.index('    "V2 validation')]+f'    "{desc}"\n'+src[src.index(')\n\n\ndef resolve_conflict'):]
            if q.override>1:
                src=src[:src.index('    f"For packets')]+f'    "Follow binary at {q.binary:.2f} on policy-allowed packets. Override disabled. {desc}"\n'+src[src.index(')\n\n\ndef resolve_conflict'):]
            assert src.split('MULTICLASS_OVERRIDE_THRESHOLD =')[0]==old.split('MULTICLASS_OVERRIDE_THRESHOLD =')[0]
            assert src.split('def resolve_conflict')[1]==old.split('def resolve_conflict')[1]
        def contract(z):
            tree=ast.parse(z)
            return ast.get_docstring(tree),[(i.name,ast.dump(i.args),ast.get_docstring(i)) for i in tree.body if isinstance(i,ast.FunctionDef)]
        assert contract(old)==contract(src)
        assert old.split('if __name__ == "__main__":')[-1]==src.split('if __name__ == "__main__":')[-1]
        (P/filename).write_bytes(src.replace('\n','\r\n' if b'\r\n' in (S/filename).read_bytes() else '\n').encode())
    for f in P.iterdir():
        if f.name not in [*files,'binaryClassification.py','multiClassClassification.py','main.py']:assert sha(f)==sha(S/f.name)
def validate():
    q=pd.read_csv(R/'experiments.csv').query('adopted').iloc[0]
    out=R/'check_k30_val'
    with (R/'validation.log').open('w',encoding='utf8') as log:
        subprocess.run([sys.executable,'generateIOCReport.py','--input',D/'k30_val.csv','--policies',F/'policy.yaml','--output',out],cwd=P,stdout=log,stderr=subprocess.STDOUT,check=True)
    text=(R/'validation.log').read_text(encoding='utf8')
    matches=re.findall(r'(\d+) of (\d+) correct',text)
    assert len(matches)==6 and all(a==b for a,b in matches) and '(0 extra)' in text
    b,top,c,att=predict(q.id,np.ones(9))
    drop=(b>=q.binary)|((top!=normal)&(c>=q.override))
    df=pd.read_csv(out/'predictions.csv').sort_values('packet_id')
    assert np.array_equal(df.final_action,np.where(deny,'DENY',np.where(drop,'DROP','PERMIT'))[domains==1])
    assert np.array_equal(df.attack_cat_pred[df.final_action=='DROP'],classes[att[(domains==1)&~deny&drop]])
    assert not loadj(out/'run_metadata.json')['extra_files']
    save('frozen_lr.json',{p.name:sha(p) for p in P.iterdir()})
if __name__=='__main__':
    verify()
    assert not (R/'frozen_lr.json').exists()
    assert all(sha(V/'F'/f.name)==sha(f) for f in S.glob('*.joblib'))
    assert loadj('adaptation.json')==loadj(V/'adaptation.json')
    q=choose()
    metrics(q.id)
    deploy(q)
    validate()
