from deploy import *
import subprocess,ctypes,threading,runpy,os
from ctypes import wintypes as wt
class Counters(ctypes.Structure):
    _fields_=[('cb',wt.DWORD),('faults',wt.DWORD),('peak',ctypes.c_size_t),('rest',ctypes.c_size_t*7)]
memory=ctypes.WinDLL('psapi').GetProcessMemoryInfo
memory.argtypes=[wt.HANDLE,ctypes.POINTER(Counters),wt.DWORD]
times=ctypes.WinDLL('kernel32').GetProcessTimes
times.argtypes=[wt.HANDLE]+[ctypes.POINTER(ctypes.c_ulonglong)]*4
class Monitor(subprocess.Popen):
    def communicate(self,*a,**kw):
        start=time.perf_counter()
        peak=0
        end=threading.Event()
        def sample():
            nonlocal peak
            m=Counters();m.cb=ctypes.sizeof(m)
            while not end.wait(.005):
                if memory(int(self._handle),ctypes.byref(m),m.cb):peak=max(peak,m.peak)
        thread=threading.Thread(target=sample,daemon=True);thread.start()
        try:result=super().communicate(*a,**kw)
        finally:end.set();thread.join()
        wall=time.perf_counter()-start
        ticks=[ctypes.c_ulonglong() for i in range(4)]
        ok=times(int(self._handle),*[ctypes.byref(t) for t in ticks])
        cpu=sum(t.value for t in ticks[2:])/1e7
        if '--output' in self.args:
            p=Path(self.args[self.args.index('--output')+1])
            save(str(p/'resources.json'),dict(wall=wall,cpu=cpu,pct=cpu*100/wall,peak=peak))
        else:print(wall,cpu,peak);assert ok and cpu and peak
        return result
def freeze():
    assert not (R/'frozen.json').exists()
    old={Path(r.Path).name:r.Hash.lower() for r in pd.read_csv(R/'original.csv').itertuples()}
    now=hashes()
    assert set(old)==set(now) and len(now)==len(list(S.iterdir()))
    for file in now:
        bak=R/'backup_v1'/file
        assert sha(bak if bak.exists() else S/file)==old[file]
    assert sha(R/'protocol.md')==pd.read_csv(R/'protocol_hash.csv').Hash.iloc[0].lower()
    assert all(not any(x.values()) for x in loadj('leakage_audit.json').values())
    assert all(sha(S/f)==sha(R/loadj('selection.json')['name']/f) for f in files)
    save('frozen.json',now)
def bench(domain,prefix):
    assert hashes()==loadj('frozen.json')
    path=R/('final_'+domain)
    assert not path.exists()
    args=[x for case in ev.CASES for x in ('--'+case,D/f'testsets/{prefix}_test_{case}.csv')]
    ev.invoke([sys.executable,Path(__file__).resolve(),'measure',*args,'--policies',F/'policy.yaml','--output',path],R/(path.name+'.log'))
def check():
    assert hashes()==loadj('frozen.json')
    for domain,prefix in [('raw','raw'),('course','k30')]:
        rows={}
        for case in ev.CASES:
            path=D/f'testsets/{prefix}_test_{case}.csv'
            out=R/('final_'+domain)/case
            n=ev.official(path,out,R/f'{prefix}_{case}.log',replay=True)
            row=ev.score(path,out);rows[case]=row
            meta=ev.read(out/'run_metadata.json')
            assert meta['extra_files']==[] and {m['file'] for m in meta['model_files']}==set(files)
            pred=pd.read_csv(out/'predictions.csv').sort_values('packet_id')
            truth=pd.read_csv(path)
            confusion=pd.crosstab(truth.verdict,pred.final_action)
            confusion.to_csv(out/'actions.csv')
            lengths=[len(e['stix']['objects'][1]['summary'].split()) for e in ev.read(out/'ioc_report.json') if e['verdict']=='drop']
            assert all(20<=i<=65 for i in lengths)
            row.update(checked=n,times=meta['timings_seconds'],resources=ev.read(out/'resources.json'),
                       lengths=[min(lengths),np.median(lengths),max(lengths)] if lengths else [])
        print(domain,ev.weighted(rows))
        save(domain+'.json',dict(rows=rows,**ev.weighted(rows)))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='measure':
        sys.argv=['benchmark.py',*sys.argv[2:]]
        subprocess.Popen=Monitor
        runpy.run_path(str(S/'benchmark.py'),run_name='__main__')
    elif mode=='dry':
        subprocess.Popen=Monitor
        subprocess.run([sys.executable,'-c','import pandas'],capture_output=True,check=True)
    elif mode=='run':
        freeze()
        bench('raw','raw')
        bench('course','k30')
        check()
    elif mode=='check':check()
