"""Measure in-process resource usage, or check completed artifacts without new inference."""
import sys,time,json
from pathlib import Path
base=Path(__file__).resolve().parents[2]
root=Path.cwd()
sys.path.insert(0,str(base/'tools'))
sys.path.insert(0,str(root))
mode,source,out=sys.argv[1:]
out=Path(out)
if mode=='check':
    import main,runpy
    assert Path(main.__file__).parent==root and Path(main.generateIOCReport.__file__).parent==root
    args=['--input',source,'--policies',str(base/'policy.yaml'),'--output',str(out)]
    meta=json.loads((out/'run_metadata.json').read_text(encoding='utf8'))
    assert Path(meta['input'])==Path(source) and not meta['extra_files']
    def completed(argv):
        assert argv==args
        return 0
    main.main=completed
    sys.argv=[str(root/'generateIOCReport.py'),*args]
    runpy.run_path(sys.argv[0],run_name='__main__')
else:
    start=time.perf_counter()
    cpu=time.process_time()
    import main
    assert Path(main.__file__).parent==root
    assert main.main(['--input',source,'--policies',str(base/'policy.yaml'),'--output',str(out)])==0
    wall=time.perf_counter()-start
    cpu=time.process_time()-cpu
    # Query Windows directly, before importing any evaluation libraries.
    import ctypes as c
    class Memory(c.Structure):
        _fields_=[('cb',c.c_ulong),('faults',c.c_ulong),('peak',c.c_size_t),('rest',c.c_size_t*7)]
    mem=Memory()
    mem.cb=c.sizeof(mem)
    kernel=c.WinDLL('kernel32')
    kernel.GetCurrentProcess.restype=c.c_void_p
    query=c.WinDLL('psapi').GetProcessMemoryInfo
    query.argtypes=[c.c_void_p,c.POINTER(Memory),c.c_ulong]
    assert query(kernel.GetCurrentProcess(),c.byref(mem),mem.cb)
    (out/'profile.json').write_text(json.dumps(dict(wall=wall,cpu=cpu,pct=100*cpu/wall,MiB=mem.peak/2**20)))
