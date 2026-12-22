"""Adapted from tools/v2/train.py F, tools/v2/split.py and tools/train_domain_models.py."""
from pathlib import Path
import sys,hashlib,json,time,shutil
import pandas as pd,numpy as np,joblib
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer,OrdinalEncoder
F=Path(__file__).resolve().parents[2]
R=F/'runs/ttl'
S=F/'StudentTemplates'
D=F/'data/v2'
M='xh3119_multiClassClassification_lgbm.joblib'
sys.path.insert(0,str(S))
import features,checkPolicy
from generateIOCReport import _IMPACT_COVERAGE
SEED,TRAIN_THREADS=42,4
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(R/n).write_text(json.dumps(x,indent=2,ensure_ascii=False,default=int),encoding='utf8')
def load(n):return json.loads((R/n).read_text(encoding='utf8'))
def guard():
    assert sha(R/'protocol.md')==(R/'protocol.sha256').read_text().strip().lower()
    assert {p.name:sha(p) for p in S.iterdir()}==pd.read_csv(R/'before.csv').set_index('file').before.to_dict()==load(F/'runs/m2_switch/frozen_m2.json')
def read(p):return pd.read_csv(D/(p+'.csv'),dtype=str,keep_default_na=False,low_memory=False)
def inputs(df):return df.drop(columns=['verdict','Label','attack_cat'])
def partial_ttl(x):return features.build_features(x).drop(columns=['sttl','dttl'])
def modelpath(name):return R/'models'/name/M
def validation():
    df=pd.concat([pd.read_csv(D/(n+'.csv'),low_memory=False).assign(domain=d) for d,n in [('raw','raw_val_balanced'),('course','k30_val')]],ignore_index=True)
    x=inputs(df).drop(columns='domain')
    x.packet_id=np.arange(len(x))
    deny=checkPolicy.check_policy(x,{'policies':checkPolicy.load_policies(F/'policy.yaml')}).policy_decision.eq('DENY')
    assert np.array_equal(deny,df.verdict=='DENY')
    return df,x
# Copied from tools/build_domain_training.py as used by tools/v2/train.py


NORMAL_STRATA = ["sttl", "ct_state_ttl"]
ATTACK_STRATA = [*NORMAL_STRATA, "proto"]
WEIGHT = "_raw_weight"
ORIGIN = "_domain"


def strata(frame, columns, supported):
    key = frame[columns].agg("|".join, axis=1)
    return key.where(key.isin(supported), "other")


def support(course, columns, minimum):
    sizes = course[columns].value_counts()
    return {"|".join(pair) for pair, count in sizes.items() if count >= minimum}
def matched_attack_weights(raw, course):
    weights = pd.Series(1.0, index=raw.index)
    diagnostics = {}
    for category, rows in raw.groupby("attack_cat"):
        target = course.loc[course["attack_cat"].eq(category)]
        common = support(target, ATTACK_STRATA, 8)
        original = strata(rows, ATTACK_STRATA, common)
        shifted = strata(target, ATTACK_STRATA, common)
        observed = original.value_counts(normalize=True)
        desired = shifted.value_counts(normalize=True).reindex(observed.index, fill_value=0)
        # Shrink towards the raw distribution and cap ratios to limit variance.
        ratios = (.35 + .65 * desired / observed).clip(.35, 4.0)
        adjusted = original.map(ratios)
        weights.loc[rows.index] = adjusted / adjusted.mean()
        diagnostics[category] = {"strata": len(observed), "min_weight": float(weights.loc[rows.index].min()),
                                 "max_weight": float(weights.loc[rows.index].max()),
                                 "effective_count": float(weights.loc[rows.index].sum())}
    return weights, diagnostics
# Copied from tools/train_domain_models.py

def make_pipeline(parameters, include_ttl):
    numbers = [col for col in features.NUMERIC_COLUMNS
               if include_ttl or col not in features.TTL_COLUMNS]
    transformer = ColumnTransformer([
        ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         list(features.CATEGORICAL_COLUMNS)),
        ("numbers", "passthrough", numbers),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    classifier = LGBMClassifier(**parameters, random_state=SEED, n_jobs=TRAIN_THREADS,
                                verbosity=-1, deterministic=True, force_col_wise=True)
    return Pipeline([
        ("features", FunctionTransformer(features.build_features, kw_args={"include_ttl": include_ttl})),
        ("columns", transformer), ("classifier", classifier),
    ])
def run():
    guard()
    raw,k=read('raw_train_balanced'),read('k30_fit')
    w=pd.Series(1.,index=raw.index)
    a=raw[raw.Label=='1']
    aw,diag=matched_attack_weights(a,k)
    w.loc[a.index]=aw
    save('adaptation.json',diag)
    assert diag==load(F/'runs/v2/adaptation.json')
    data=pd.concat([raw,k],ignore_index=True)
    weights=pd.Series(np.r_[w,np.full(len(k),5)])
    weights*=weights.sum()/(2*weights.groupby(data.Label).transform('sum'))
    y=data.attack_cat
    eff=weights.copy()
    eff*=y.map(np.sqrt(len(y)/(9*y.value_counts())).clip(upper=8))
    val,vx=validation()
    print(len(raw),len(k),len(val),flush=True)
    info={}
    for variant,trees,leaves in [('T0',140,31),('T0r',140,31)]+[(v,t,l) for v in ('T1','T2') for t in (140,200) for l in (31,47)]:
        name=variant if variant.startswith('T0') else f'{variant}_{trees}_{leaves}'
        file=modelpath(name)
        file.parent.mkdir(exist_ok=True)
        params=dict(n_estimators=trees,num_leaves=leaves,max_depth=7,learning_rate=.09,min_child_samples=30)
        seconds=0.
        if variant=='T0':shutil.copyfile(S/M,file)
        elif not file.exists():
            m=make_pipeline(params,variant!='T1')
            if variant=='T2':
                m.steps[0]=('features',FunctionTransformer(partial_ttl))
                m['columns'].transformers[1][2][:]=[c for c in features.NUMERIC_COLUMNS if c not in ('sttl','dttl')]
            start=time.perf_counter()
            m.fit(inputs(data),y,classifier__sample_weight=eff.to_numpy(),classifier__categorical_feature=list(features.CATEGORICAL_COLUMNS))
            seconds=time.perf_counter()-start
            if variant=='T2':
                m.set_params(classifier__n_jobs=1)
                ref=m.predict_proba(vx)
                m.steps[0]=('features',FunctionTransformer(features.build_features,kw_args={'include_ttl':True}))
            joblib.dump(m,file,compress=3)
        else:seconds=load('training.json')[name]['seconds']
        m=joblib.load(file).set_params(classifier__n_jobs=1)
        p=m.predict_proba(vx)
        if variant=='T2':assert np.array_equal(p,ref)
        assert file.stat().st_size<=12000000
        cols=m['classifier'].booster_.feature_name()
        assert set(cols)&set(features.TTL_COLUMNS)==({'ct_state_ttl'} if variant=='T2' else set() if variant=='T1' else set(features.TTL_COLUMNS))
        np.save(file.parent/'validation.npy',p)
        info[name]=dict(variant=variant,**params,seconds=seconds,model_bytes=file.stat().st_size,sha256=sha(file),features=len(cols))
        save('training.json',info)
        print(name,info[name],flush=True)
    guard()
if __name__=='__main__':run()
