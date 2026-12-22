from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
F=Path(__file__).resolve().parents[2]
R=F/'runs/mc_only'
P=R/'pipeline_mc'
S=F/'StudentTemplates'
V=F/'runs/v2'
D=F/'data/v2'
MC='xh3119_multiClassClassification_lgbm.joblib'
sys.path.insert(0,str(F/'tools'))
sys.path.insert(0,str(P))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def loadj(p):return (json.loads((R/p).read_text(encoding='utf-8-sig')))
def save(p,data):(R/p).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False)
def hashes(folder):return {p.name:sha(p) for p in folder.iterdir()}
def verify():
    assert sha(R/'protocol.md')==(R/'protocol.sha256').read_text(encoding='utf-8-sig').strip().lower()
    assert hashes(S)==loadj(V/'frozen.json')
    for name in ('rf','lr'):
        root=F/'runs'/name
        assert hashes(root/('pipeline_'+name))==loadj(root/f'frozen_{name}.json')
    assert sha(P/MC)==sha(S/MC) and len(list(P.glob('*.joblib')))==1
