from common import *
import ast,subprocess,re
def signature(src):
    tree=ast.parse(src)
    return ast.get_docstring(tree),[(i.name,ast.dump(i.args),ast.unparse(i.returns) if i.returns else '',ast.get_docstring(i)) for i in tree.body if isinstance(i,ast.FunctionDef)]
def deploy():
    verify()
    assert not (R/'frozen_mc.json').exists()
    t=loadj('selection.json')['threshold']
    assert t==.95
    for f in S.glob('*.py'):
        old=f.read_text(encoding='utf8')
        s=old
        if f.name=='binaryClassification.py':
            s=s[:s.index('    preds = np.empty')]+'''    preds = np.zeros(len(packets), dtype=np.int64)
    confidence = np.full(len(packets), np.nan)

'''+s[s.index('    return pd.DataFrame({'):]
        elif f.name=='warmUp.py':
            s=s.replace('    context["binary_model"] = load_binary_model()\n','')
        elif f.name=='multiClassClassification.py':
            s=s.replace('# Neither proposal pair passed both validation folds. Use equal weights.\n_CATEGORY_WEIGHTS = {}',f'ATTACK_THRESHOLD = {t:.2f}')
            s=s[:s.index('        probabilities *=')]+'''        normal = np.flatnonzero(model.classes_ == "Normal").item()
        mask = 1.0 - probabilities[:, normal] >= ATTACK_THRESHOLD
        best = np.full(len(packets), normal, dtype=np.int64)
        if mask.any():
            attacks = np.flatnonzero(model.classes_ != "Normal")
            best[mask] = attacks[probabilities[mask][:, attacks].argmax(axis=1)]
        preds = model.classes_[best]
        confidence = probabilities[np.arange(len(packets)), best]
'''+s[s.index('\n    return pd.DataFrame({',s.index('        probabilities *=')):]
        elif f.name=='main.py':
            s=s[:s.index('MULTICLASS_OVERRIDE_THRESHOLD =')]+'''CONFLICT_RULE_DESCRIPTION = (
    "After policy, follow multiclass alone. Drop when 1 - P(Normal) is at least "
    f"{multiClassClassification.ATTACK_THRESHOLD:.2f}, assigning the most probable attack "
    "category. Otherwise permit as Normal. Binary is a placeholder."
)
'''+s[s.index('\n\ndef resolve_conflict'):]
            s=s[:s.index('    if (binary_action ==')]+'''    return multiclass_action
'''+s[s.index('\n\n# ============================ END STUDENT CONFIG'):]
            assert old.split('MULTICLASS_OVERRIDE_THRESHOLD =')[0]==s.split('CONFLICT_RULE_DESCRIPTION =')[0]
            assert old.split('END STUDENT CONFIG')[1]==s.split('END STUDENT CONFIG')[1]
        if s!=old:
            assert signature(s)==signature(old)
            assert s.partition('if __name__ == "__main__":')[2]==old.partition('if __name__ == "__main__":')[2]
            (P/f.name).write_bytes(s.replace('\n','\r\n' if b'\r\n' in f.read_bytes() else '\n').encode())
    assert {f.name for f in P.iterdir() if sha(f)!=sha(S/f.name)}=={'main.py','binaryClassification.py','warmUp.py','multiClassClassification.py'}
    assert len(hashes(P))==11
def test():
    expected=read(R/'validation.csv')
    for dom,src in [('course','k30_val'),('raw','raw_val_balanced')]:
        out=R/('check_'+src)
        log=out.with_suffix('.log')
        with log.open('x',encoding='utf8') as stream:
            subprocess.run([sys.executable,'generateIOCReport.py','--input',D/(src+'.csv'),'--policies',F/'policy.yaml','--output',out],cwd=P,stdout=stream,stderr=subprocess.STDOUT,check=True)
        text=log.read_text(encoding='utf8')
        matches=re.findall(r'(\d+) of (\d+) correct',text)
        assert len(matches)==6 and all(a==b for a,b in matches) and '(0 extra)' in text
        exp=expected[expected.domain==dom].reset_index(drop=True)
        df=read(out/'predictions.csv')
        assert df.packet_id.equals(exp.packet_id) and df.final_action.equals(exp.M) and df.attack_cat_pred.equals(exp.M_category)
        use=df.final_action!='DENY'
        assert (df.binary_pred[use].astype(float)==0).all() and df.binary_confidence.eq('').all()
        np.testing.assert_allclose(df.multiclass_confidence[use].astype(float),exp.confidence[use].astype(float),atol=1e-12,rtol=0)
        meta=loadj(out/'run_metadata.json')
        assert not meta['extra_files'] and [x['file'] for x in meta['model_files']]==[MC]
        print(dom,matches[0])
    verify()
    save('frozen_mc.json',hashes(P))
if __name__=='__main__':
    deploy()
    test()
