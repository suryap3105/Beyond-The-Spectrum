"""Offline entry point for V10.1C and V10.2C. Run from the local project."""
from pathlib import Path
import os,sys,hashlib,json,subprocess,tempfile,platform
from importlib.metadata import version
P=Path(__file__).resolve().parent;ROOT=P.parent;MANIFEST=P/'reproduction.json'
STEPS=['fetch_c.py catalogues alerts','revise_c.py','irsa_c.py','registry_c.py','extra_c.py','registry_c.py extended',
       'refit_c.py','recovery_c.py','xref_c.py','assess_c.py','strength_c.py','streams_c.py','times_c.py','schedule_c.py','compare_c.py','audit_c.py']
def call(name):
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/'sct-v10-numba'))
    subprocess.run([sys.executable,'-B','-u',str(P/name.split()[0]),*name.split()[1:]],check=True,cwd=ROOT,env=env)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def files():
    study=[p for p in P.rglob('*') if p.is_file() and p!=MANIFEST and '__pycache__' not in p.parts]
    parents=[ROOT/'v101_102b/reproduction.json']
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(study+parents)}
def verify():
    record=json.loads(MANIFEST.read_text())['sha256']
    current=files()
    for k in set(current)|set(record):
        if current.get(k)!=record.get(k):raise ValueError('Study file changed '+k)
    print('Verified',len(record),'digests for V10.1C and V10.2C',flush=True)
    call('../v101_102b/run.py')
def main():
    mode=sys.argv[1] if len(sys.argv)>1 else 'verify'
    if mode in ['verify','audit']:
        verify()
        if mode=='audit':call('audit_c.py')
    elif mode=='rebuild':
        if MANIFEST.exists() or (P/'results').exists():raise FileExistsError('Rebuild in a new working copy')
        call('../v101_102b/run.py')
        for name in STEPS:call(name)
    elif mode=='seal':
        if MANIFEST.exists():raise FileExistsError('Study already sealed')
        call('audit_c.py')
        record=dict(python=platform.python_version(),packages={k:version(k) for k in ['numpy','scipy','pandas','astropy','joblib','numba','lightgbm','scikit-learn','requests']},sha256=files())
        with MANIFEST.open('x') as fp:json.dump(record,fp,indent=2)
        verify()
    else:raise ValueError(mode)
if __name__=='__main__':main()
