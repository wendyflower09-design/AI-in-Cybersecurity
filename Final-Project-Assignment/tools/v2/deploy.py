from search import *
import re,shutil,pprint,hashlib,ast
import eval_step6 as ev
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def hashes():return {p.name:sha(p) for p in S.iterdir() if p.is_file()}
def original(file):return (R/'backup_v1'/file).read_text(encoding='utf8')
def deploy():
    assert not (R/'frozen.json').exists()
    s=loadj('selection.json');q=s['result']
    assert not s['accept'] and q['override']<=1
    jobs=int(pd.read_csv(R/'threads.csv').groupby('threads').cpu.median().idxmin())
    for file in files:shutil.copyfile(R/s['name']/file,S/file)
    b=original('binaryClassification.py').replace('classifier__n_jobs=2',f'classifier__n_jobs={jobs}')
    b=re.sub('BINARY_THRESHOLD = [0-9.]+',f"BINARY_THRESHOLD = {q['binary']}",b)
    m=original('multiClassClassification.py').replace('classifier__n_jobs=2',f'classifier__n_jobs={jobs}')
    m=m[:m.index('# Geometric')]+"""# Neither proposal pair passed both validation folds. Use equal weights.
_CATEGORY_WEIGHTS = {}
"""+m[m.index('\n\n\ndef load_model'):]
    g=original('generateIOCReport.py')
    assert s['coverage']=={'Analysis':['Analysis','Backdoor','Exploits'],'Backdoor':['Backdoor','Analysis','Exploits'],'Worms':['Worms','Exploits']}
    g=g.replace('the host may be under remote control, or the traffic may be probing, service exploitation, or malformed input that disrupts service','remote control or service exploitation could compromise the host, while probes may reveal weaknesses').replace('injected code could run on the destination, or malformed input could crash its service','injected code could run on the destination and compromise the service')
    g=g.replace('("Backdoor", "Analysis", "Exploits", "Fuzzers")','("Backdoor", "Analysis", "Exploits")').replace('    "Shellcode": ("Shellcode", "Fuzzers"),\n','')
    main=original('main.py')
    main=main.replace('MULTICLASS_OVERRIDE_THRESHOLD = 0.65',f"MULTICLASS_OVERRIDE_THRESHOLD = {q['override']}")
    main=main[:main.index('    "return DROP. The multiclass')]+f'''    "return DROP. Confidence is the normalized multiclass score with equal class weights. "
    "V2 validation detection was {q['raw_det']:.3f}/60 raw and {q['course_det']:.3f}/60 course, "
    "or {q['det']:.3f}/60 combined. The combined IOC proxy was {q['ioc']:.3f}/30."
'''+main[main.index(')\n\n\ndef resolve_conflict'):]
    for name,src in [('main',main),('generateIOCReport',g),('multiClassClassification',m),('binaryClassification',b)]:
        file=name+'.py'
        old=original(file)
        assert old.split('if __name__ == "__main__":')[-1]==src.split('if __name__ == "__main__":')[-1]
        def contract(code):
            tree=ast.parse(code)
            return ast.get_docstring(tree),[(f.name,ast.unparse(f.args),ast.unparse(f.returns) if f.returns else '') for f in tree.body if isinstance(f,ast.FunctionDef)]
        assert contract(old)==contract(src)
        if name=='main':
            assert old.split('# ============================== STUDENT CONFIG')[0]==src.split('# ============================== STUDENT CONFIG')[0]
            assert old.split('# ============================ END STUDENT CONFIG')[1]==src.split('# ============================ END STUDENT CONFIG')[1]
        path=S/file
        path.write_bytes(src.replace('\n','\r\n' if b'\r\n' in path.read_bytes() else '\n').encode())
def verify():
    s=loadj('selection.json');q=s['result']
    import generateIOCReport as ioc
    assert {k:list(v) for k,v in ioc._IMPACT_COVERAGE.items()}==s['coverage']
    b,top,c,att=predict(s['name'],np.ones(9))
    drop=~deny&((b>=q['binary'])|((top!=normal)&(c>=q['override'])))
    for j,name in enumerate(names):
        path=D/(name+'.csv');out=R/('check_'+name)
        print(name,ev.official(path,out,R/(name+'.log')))
        pred=pd.read_csv(out/'predictions.csv').sort_values('packet_id')
        mask=domains==j
        assert np.array_equal(pred.final_action,np.where(deny,'DENY',np.where(drop,'DROP','PERMIT'))[mask])
        assert np.array_equal(pred.attack_cat_pred[pred.final_action=='DROP'],classes[att[mask&drop]])
        assert all(20<=len(e['stix']['objects'][1]['summary'].split())<=65 for e in ev.read(out/'ioc_report.json') if e['verdict']=='drop')
        print(ev.score(path,out))
if __name__=='__main__':
    if sys.argv[1]=='deploy':deploy()
    else:verify()
