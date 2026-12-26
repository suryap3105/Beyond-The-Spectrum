"""Offline entry point for V10.1B and V10.2B. Run from the local project."""
from pathlib import Path
import os,sys,hashlib,json,subprocess,tempfile,platform
from importlib.metadata import version
P=Path(__file__).resolve().parent;ROOT=P.parent;MANIFEST=P/'reproduction.json'
STEPS=['archive_b.py','records_b.py','log_b.py','screen_b.py','lookup_b.py','extra_b.py','fields_b.py','admit_b.py','depth_b.py','measure_b.py','attempt_b.py','fit_b.py','assess_b.py','joint_b.py','release_b.py','frontier_b.py','audit_b.py']
def call(name):
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/'sct-v10-numba'))
    subprocess.run([sys.executable,'-B','-u',str(P/name)],check=True,cwd=ROOT,env=env)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def files():
    study=[p for p in P.rglob('*') if p.is_file() and p!=MANIFEST and '__pycache__' not in p.parts]
    parents=[ROOT/name for name in ['v101_102a/reproduction.json','v101/results/broker_screen.csv','v101/sources/intake.csv',
        'v101_102r/sources/frame.csv','v101/sources/bts_screen.csv','v101s/sources/ngp.fits','v101s/sources/sgp.fits',
        'v101s/sources/additional/bts_all.csv','v10/inputs/identity_records.csv.gz']]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(study+parents)}
def verify():
    record=json.loads(MANIFEST.read_text())['sha256']
    for k,v in record.items():
        if sha(ROOT/k)!=v:raise ValueError('Study file changed '+k)
    print('Verified',len(record),'digests for V10.1B and V10.2B',flush=True)
    call('../v101_102a/run.py')
def main():
    mode=sys.argv[1] if len(sys.argv)>1 else 'verify'
    if mode in ['verify','audit']:
        verify()
        if mode=='audit':call('audit_b.py')
    elif mode=='rebuild':
        if MANIFEST.exists() or (P/'results').exists():raise FileExistsError('Rebuild in a new working copy')
        call('../v101_102a/run.py')
        for name in STEPS:call(name)
    elif mode=='seal':
        if MANIFEST.exists():raise FileExistsError('Study already sealed')
        call('audit_b.py')
        record=dict(python=platform.python_version(),packages={k:version(k) for k in ['numpy','scipy','pandas','astropy','joblib','numba','lightgbm','scikit-learn','requests']},sha256=files())
        with MANIFEST.open('x') as fp:json.dump(record,fp,indent=2)
        verify()
    else:raise ValueError(mode)
if __name__=='__main__':main()
