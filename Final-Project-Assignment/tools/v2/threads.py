from search import *
s=loadj('selection.json')
models=[joblib.load(R/s['name']/file) for file in files]
x=pd.concat([inputs(pd.read_csv(D/(name+'.csv'),low_memory=False)) for name in names],ignore_index=True).loc[~deny]
rows=[]
for n in [1,2,4]:
    for model in models:model.set_params(classifier__n_jobs=n)
    for trial in range(4):
        start=time.perf_counter();cpu=time.process_time()
        probs=[model.predict_proba(x) for model in models]
        sec=time.perf_counter()-start;used=time.process_time()-cpu
        for target,p in zip(['Label','attack_cat'],probs):
            np.testing.assert_allclose(p,np.load(R/s['name']/(target+'.npy'))[~deny],atol=1e-12,rtol=0)
        if trial:rows.append(dict(threads=n,trial=trial,pps=len(x)/sec,cpu=used,wall=sec,pct=100*used/sec))
df=pd.DataFrame(rows)
df.to_csv(R/'threads.csv',index=False)
print(df.groupby('threads').median())
