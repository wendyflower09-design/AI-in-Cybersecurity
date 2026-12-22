from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object
F=Path(__file__).resolve().parents[2]
R=F/'runs/v2'
D=F/'data/v2'
sys.path.insert(0,str(F/'tools'))
from make_splits import EXCLUDED, proportional_counts
K=F/'UNSW_NB15_final_project_30k.csv'
RAW=F/'data/processed/unsw_clean_full.csv'
def read(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False,low_memory=False)
def key(x,cols):
    return hash_pandas_object(x[cols],index=False)
def save(name,obj):
    (R/name).write_text(json.dumps(obj,indent=2,default=int))
def audit(x,k):
    cols=[c for c in k if c not in EXCLUDED]
    core='proto state sbytes dbytes Spkts Dpkts stcpb dtcpb sloss dloss service swin dwin smeansz dmeansz attack_cat Label'.split()
    a,b=key(x,core),key(k,core)
    ids=a[~a.duplicated(False)]
    pair=pd.Series(ids.index,index=ids.values).reindex(b.values).reset_index(drop=True).dropna().astype(int)
    print('core pairs',len(pair),flush=True)
    rows=[]
    for c in x:
        row=dict(column=c)
        for name,frame in [('raw',x),('course',k)]:
            if c not in frame: continue
            freq=frame[c].value_counts()
            row[name+'_unique']=len(freq)
            row[name+'_top']=str(freq.head(4).to_dict())
            row[name+'_blank']=sum(int(freq.get(v,0)) for v in ('',' ','  '))
            row[name+'_examples']=str(list(frame[c].head(3)))
            row[name+'_decimal']=int(freq[freq.index.astype(str).str.contains(r'\.')].sum())
        if c in k:
            left=x[c].iloc[pair].astype(str).to_numpy()
            right=k[c].iloc[pair.index].to_numpy()
            diff=left!=right
            row.update(paired=len(pair),different=int(diff.sum()),changes=str(list(zip(left[diff][:3],right[diff][:3]))))
        rows.append(row)
    table=pd.DataFrame(rows)
    table.to_csv(R/'column_audit.csv',index=False)
    print(table.query('different>0')[['column','different','changes']].to_string(index=False),flush=True)
    return cols
def load():
    return read(RAW).astype('category'),read(K)
if __name__=='__main__':
    x,k=load()
    audit(x,k)

